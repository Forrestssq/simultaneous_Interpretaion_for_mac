#!/usr/bin/env python3
"""同声传译 TUI：whisper-stream 实时英文转录 + 可选 Ollama 离线翻译。

按键（less 风格）：
  j/k 下/上滚一行   d/u 下/上滚半屏   g/G 顶部/底部（G 恢复自动跟随）
  /pattern 查找     n/N 下一个/上一个匹配
  t 切换翻译        :q 退出并保存英文原文 txt
"""

import atexit
import curses
import json
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime

WHISPER_STREAM = os.path.expanduser("~/whisper.cpp/build/bin/whisper-stream")
MODEL = os.path.expanduser("~/whisper.cpp/models/ggml-medium.bin")
RNNOISE_MODEL = os.path.expanduser("~/whisper.cpp/models/cb.rnnn")
AUDIODEVS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audiodevs")
BLACKHOLE_UID = "BlackHole2ch_UID"
BLACKHOLE_NAME = "BlackHole 2ch"
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen3:4b-instruct"
# 本机请求不走系统代理（HTTP_PROXY 会劫持 localhost 导致超时）
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STEP_MS = 3000
LENGTH_MS = 10000
THREADS = 8

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
ANNOTATION_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*")  # [music] (car engine) *sigh*


def clean_text(chunk):
    """去掉 ANSI 序列和 [noise]/(noise) 标注，返回纯文本。"""
    t = ANSI_RE.sub("", chunk)
    t = ANNOTATION_RE.sub(" ", t)
    return " ".join(t.split())


def list_capture_devices():
    """短暂启动 whisper-stream，解析其打印的采集设备列表。"""
    proc = subprocess.Popen(
        [WHISPER_STREAM, "-m", MODEL, "-t", "1", "-c", "0"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    devices = []
    deadline = time.time() + 10
    try:
        while time.time() < deadline:
            line = proc.stderr.readline()
            if not line:
                break
            m = re.search(r"Capture device #(\d+): '(.*)'", line)
            if m:
                devices.append((int(m.group(1)), m.group(2)))
            elif devices and "attempt to open" in line:
                break
    finally:
        proc.kill()
        proc.wait()
    return devices


def default_device_index(devices):
    for i, (_, name) in enumerate(devices):
        if "macbook" in name.lower() or "built-in" in name.lower() or "内建" in name:
            return i
    return 0


# ---------- 降噪链（RNNoise → BlackHole） ----------

def denoise_available():
    """降噪依赖：ffmpeg、RNNoise 模型、audiodevs、BlackHole 设备。"""
    import shutil
    if not (shutil.which("ffmpeg") and os.path.exists(RNNOISE_MODEL)
            and os.path.exists(AUDIODEVS)):
        return False
    return blackhole_atb_index() is not None


def blackhole_atb_index():
    """BlackHole 在 CoreAudio 设备表中的序号（= ffmpeg audiotoolbox 输出序号）。
    audiodevs 同时会把 BlackHole 音量置满、取消静音。"""
    try:
        out = subprocess.run([AUDIODEVS], capture_output=True, text=True,
                             timeout=10).stdout
    except Exception:
        return None
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) == 3 and parts[2] == BLACKHOLE_UID:
            return int(parts[0])
    return None


def avfoundation_index(mic_name):
    """按名称查麦克风的 avfoundation 音频设备序号。"""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-f", "avfoundation",
         "-list_devices", "true", "-i", ""],
        capture_output=True, text=True, timeout=15).stderr
    audio_sec = False
    fallback = None
    for line in out.splitlines():
        if "audio devices" in line:
            audio_sec = True
            continue
        if not audio_sec:
            continue
        m = re.search(r"\[(\d+)\]\s+(.*)$", line)
        if not m:
            continue
        idx, name = int(m.group(1)), m.group(2).strip()
        if name == mic_name:
            return idx
        if mic_name in name or name in mic_name:
            fallback = idx
    return fallback


def start_denoise_chain(mic_name):
    """麦克风 → 高通/RNNoise/AGC → BlackHole。
    必须拆成两个 ffmpeg 进程：avfoundation 输入和 audiotoolbox 输出在同一
    进程会抢 CoreAudio runloop，输出几乎全是静音。返回 (采集进程, 播放进程)。"""
    mic_idx = avfoundation_index(mic_name)
    atb_idx = blackhole_atb_index()
    if mic_idx is None or atb_idx is None:
        raise RuntimeError(f"找不到设备：mic={mic_idx} blackhole={atb_idx}")
    afilter = ("aformat=sample_rates=48000:channel_layouts=mono,"
               "highpass=f=80,"
               f"arnndn=m={RNNOISE_MODEL}:mix=1,"
               "dynaudnorm=f=300:g=11:p=0.9,alimiter=limit=0.95")
    cap = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-f", "avfoundation", "-i", f":{mic_idx}",
         "-af", afilter, "-f", "s16le", "-ar", "48000", "-ac", "1", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    play = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-f", "s16le", "-ar", "48000", "-ac", "1", "-i", "-",
         "-ac", "2", "-f", "audiotoolbox",
         "-audio_device_index", str(atb_idx), "-"],
        stdin=cap.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cap.stdout.close()  # 让 SIGPIPE 传递
    return cap, play


def ollama_warmup():
    """异步加载模型进显存，让第一句翻译不用等冷启动。"""
    def _w():
        try:
            payload = json.dumps({"model": OLLAMA_MODEL, "keep_alive": "30m"}).encode()
            req = urllib.request.Request(
                OLLAMA_URL + "/api/generate", data=payload,
                headers={"Content-Type": "application/json"})
            _OPENER.open(req, timeout=300)
        except Exception:
            pass
    threading.Thread(target=_w, daemon=True).start()


def ollama_alive():
    try:
        _OPENER.open(OLLAMA_URL + "/api/tags", timeout=2)
        return True
    except Exception:
        return False


def translate(text):
    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system",
             "content": "你是翻译引擎。把用户输入的英文翻译成中文，只输出译文，"
                        "不要任何解释。"},
            {"role": "user", "content": text},
        ],
        "stream": False,
        "keep_alive": "30m",
        "options": {"temperature": 0.2},
    }).encode()
    req = urllib.request.Request(
        OLLAMA_URL + "/api/chat", data=payload,
        headers={"Content-Type": "application/json"},
    )
    with _OPENER.open(req, timeout=60) as r:
        resp = json.loads(r.read())
    out = resp.get("message", {}).get("content", "").strip()
    out = re.sub(r"(?:<think>)?.*?</think>", "", out, count=1, flags=re.S).strip()
    return out


class App:
    def __init__(self):
        self.segments = []      # [{"en": str, "zh": str|None}]
        self.lock = threading.Lock()
        self.pending = ""       # 当前未确定的实时文本
        self.trans_on = False
        self.trans_q = queue.Queue()
        self.trans_status = ""
        self.follow = True
        self.scroll = 0
        self.search = ""
        self.status_msg = ""
        self.stop = threading.Event()
        self.proc = None
        self.denoise_procs = ()
        self.denoise_on = False
        self.mic_name = ""
        self.saved_path = None

    # ---------- whisper ----------
    def start_whisper(self, dev_id):
        self.proc = subprocess.Popen(
            [WHISPER_STREAM, "-m", MODEL, "-l", "en", "-t", str(THREADS),
             "--step", str(STEP_MS), "--length", str(LENGTH_MS),
             "-c", str(dev_id)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        """whisper-stream 每个窗口(~length ms)输出一行，行内用 ESC[2K\\r 反复
        重写，最后一次重写才是该窗口的最终文本；行以 \\n 结束表示窗口确定。
        逐字节读，\\r 更新 pending，\\n 提交。"""
        fd = self.proc.stdout  # 二进制流，避免 universal newlines 吃掉 \r
        buf = bytearray()
        while not self.stop.is_set():
            ch = fd.read(1)
            if not ch:
                break
            if ch == b"\r":
                text = clean_text(buf.decode("utf-8", "replace"))
                buf.clear()
                if text and "Start speaking" not in text:
                    with self.lock:
                        self.pending = text
            elif ch == b"\n":
                self._commit(buf.decode("utf-8", "replace"))
                buf.clear()
            else:
                buf += ch
        self._commit(buf.decode("utf-8", "replace"))

    # 噪声环境下 whisper 的典型幻觉（字幕体等）
    HALLUCINATION_RE = re.compile(
        r"^(thanks?\s+for\s+watching|please\s+(like\s+and\s+)?subscribe"
        r"|subtitles?\s+by|copyright|www\.|so\s*,?\s*$|you\s*\.?$)",
        re.IGNORECASE)

    def _commit(self, chunk):
        text = clean_text(chunk)
        with self.lock:
            self.pending = ""
        if not text or "Start speaking" in chunk:
            return
        if self.HALLUCINATION_RE.match(text):
            return
        with self.lock:
            # 噪声下 whisper 会整窗重复上一句，跳过完全相同的相邻段
            if self.segments and self.segments[-1]["en"] == text:
                return
        seg = {"en": text, "zh": None}
        with self.lock:
            self.segments.append(seg)
        if self.trans_on:
            self.trans_q.put(seg)

    # ---------- 翻译 ----------
    def start_translator(self):
        threading.Thread(target=self._translator, daemon=True).start()

    def _translator(self):
        while not self.stop.is_set():
            try:
                seg = self.trans_q.get(timeout=0.3)
            except queue.Empty:
                continue
            if not self.trans_on:
                continue
            self.trans_status = "翻译中…"
            try:
                seg["zh"] = translate(seg["en"])
            except Exception as e:
                seg["zh"] = f"[翻译失败: {e}]"
            self.trans_status = ""

    def toggle_translation(self):
        if not self.trans_on:
            if not ollama_alive():
                self.status_msg = f"Ollama 未运行（{OLLAMA_URL}），请先 ollama serve"
                return
            self.trans_on = True
            ollama_warmup()
            with self.lock:
                for seg in self.segments:
                    if seg["zh"] is None:
                        self.trans_q.put(seg)
            self.status_msg = "翻译已开启"
        else:
            self.trans_on = False
            self.status_msg = "翻译已关闭"

    # ---------- 保存 ----------
    def save(self):
        if self.saved_path:
            return self.saved_path
        with self.lock:
            texts = [s["en"] for s in self.segments]
            if self.pending:
                texts.append(self.pending)
        if not texts:
            return None
        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "transcript_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".txt")
        with open(path, "w") as f:
            f.write("\n".join(texts) + "\n")
        self.saved_path = path
        return path

    def shutdown(self):
        self.stop.set()
        for p in (self.proc, *self.denoise_procs):
            if p and p.poll() is None:
                p.terminate()


# ---------- 渲染 ----------

def wrap(text, width):
    """按显示宽度折行（粗略处理中文双宽）。"""
    lines, cur, w = [], "", 0
    for ch in text:
        cw = 2 if ord(ch) > 0x2E7F else 1
        if w + cw > width:
            lines.append(cur)
            cur, w = ch, cw
        else:
            cur += ch
            w += cw
    if cur:
        lines.append(cur)
    return lines or [""]


def build_lines(app, width):
    """返回 [(text, attr_key, seg_idx)] 供绘制。"""
    out = []
    with app.lock:
        segs = list(app.segments)
        pending = app.pending
    for i, seg in enumerate(segs):
        for l in wrap(seg["en"], width - 1):
            out.append((l, "en", i))
        if app.trans_on or seg["zh"]:
            zh = seg["zh"]
            if zh:
                for l in wrap(zh, width - 5):
                    out.append(("    " + l, "zh", i))
            elif app.trans_on:
                out.append(("    …", "zh", i))
        out.append(("", "en", i))
    if pending:
        for l in wrap(pending, width - 1):
            out.append((l, "pending", -1))
    return out


def run_tui(stdscr, app):
    curses.curs_set(0)
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_CYAN, -1)    # 中文
    curses.init_pair(2, curses.COLOR_YELLOW, -1)  # pending
    curses.init_pair(3, curses.COLOR_BLACK, curses.COLOR_WHITE)  # 顶栏
    curses.init_pair(4, curses.COLOR_BLACK, curses.COLOR_YELLOW)  # 搜索高亮
    attrs = {"en": 0, "zh": curses.color_pair(1), "pending": curses.color_pair(2)}
    stdscr.nodelay(True)
    stdscr.timeout(150)

    while True:
        h, w = stdscr.getmaxyx()
        body_h = h - 2
        lines = build_lines(app, w)
        max_scroll = max(0, len(lines) - body_h)
        if app.follow:
            app.scroll = max_scroll
        app.scroll = max(0, min(app.scroll, max_scroll))

        stdscr.erase()
        # 顶栏
        trans = f"翻译:{'开' if app.trans_on else '关'}({OLLAMA_MODEL})"
        dn = "  降噪:开" if app.denoise_on else ""
        top = (f" 同声传译  麦克风:{app.mic_name}{dn}  模型:medium  {trans}"
               f"  {app.trans_status}")
        stdscr.addnstr(0, 0, top.ljust(w - 1), w - 1, curses.color_pair(3))
        # 主体
        for row in range(body_h):
            idx = app.scroll + row
            if idx >= len(lines):
                break
            text, kind, _ = lines[idx]
            attr = attrs[kind]
            try:
                if app.search and app.search.lower() in text.lower():
                    # 高亮匹配部分
                    lo = text.lower()
                    pat = app.search.lower()
                    x, start = 0, 0
                    while True:
                        p = lo.find(pat, start)
                        if p < 0:
                            stdscr.addnstr(1 + row, x, text[start:], w - 1 - x, attr)
                            break
                        stdscr.addnstr(1 + row, x, text[start:p], w - 1 - x, attr)
                        x += sum(2 if ord(c) > 0x2E7F else 1 for c in text[start:p])
                        stdscr.addnstr(1 + row, x, text[p:p + len(pat)], w - 1 - x,
                                       curses.color_pair(4))
                        x += sum(2 if ord(c) > 0x2E7F else 1
                                 for c in text[p:p + len(pat)])
                        start = p + len(pat)
                else:
                    stdscr.addnstr(1 + row, 0, text, w - 1, attr)
            except curses.error:
                pass
        # 降噪链健康检查
        if app.denoise_on and any(p.poll() is not None for p in app.denoise_procs):
            app.status_msg = "⚠ 降噪进程已退出，麦克风信号中断！建议 :q 重启"
        # 底栏
        pos = "END" if app.scroll >= max_scroll else f"{app.scroll}/{max_scroll}"
        bottom = app.status_msg or \
            f" j/k/d/u/g/G 滚动  /查找 n/N  t 翻译  :q 退出保存   [{pos}]"
        try:
            stdscr.addnstr(h - 1, 0, bottom, w - 1, curses.A_DIM)
        except curses.error:
            pass
        stdscr.refresh()

        try:
            ch = stdscr.getch()
        except KeyboardInterrupt:
            return
        if ch == -1:
            continue
        app.status_msg = ""
        half = max(1, body_h // 2)
        if ch in (ord("j"), curses.KEY_DOWN):
            app.scroll += 1
            app.follow = app.scroll >= max_scroll
        elif ch in (ord("k"), curses.KEY_UP):
            app.scroll -= 1
            app.follow = False
        elif ch == ord("d"):
            app.scroll += half
            app.follow = app.scroll >= max_scroll
        elif ch == ord("u"):
            app.scroll -= half
            app.follow = False
        elif ch == ord("g"):
            app.scroll = 0
            app.follow = False
        elif ch == ord("G"):
            app.scroll = max_scroll
            app.follow = True
        elif ch == ord("t"):
            app.toggle_translation()
        elif ch == ord("/"):
            pat = prompt(stdscr, "/")
            if pat is not None:
                app.search = pat
                jump_match(app, lines, forward=True)
        elif ch == ord("n") and app.search:
            jump_match(app, lines, forward=True)
        elif ch == ord("N") and app.search:
            jump_match(app, lines, forward=False)
        elif ch == ord(":"):
            cmd = prompt(stdscr, ":")
            if cmd in ("q", "q!", "wq", "x"):
                return
            elif cmd:
                app.status_msg = f"未知命令: :{cmd}"
        elif ch == 3:  # Ctrl-C
            return


def prompt(stdscr, prefix):
    """底栏输入一行；Esc 取消，返回 None。"""
    h, w = stdscr.getmaxyx()
    curses.curs_set(1)
    stdscr.nodelay(False)
    buf = ""
    try:
        while True:
            stdscr.addnstr(h - 1, 0, (prefix + buf).ljust(w - 1), w - 1)
            stdscr.move(h - 1, min(len(prefix + buf), w - 2))
            stdscr.refresh()
            ch = stdscr.getch()
            if ch in (10, 13):
                return buf
            if ch == 27:
                return None
            if ch in (curses.KEY_BACKSPACE, 127, 8):
                if buf:
                    buf = buf[:-1]
                else:
                    return None
            elif 32 <= ch < 127:
                buf += chr(ch)
    finally:
        curses.curs_set(0)
        stdscr.nodelay(True)
        stdscr.timeout(150)


def jump_match(app, lines, forward):
    pat = app.search.lower()
    n = len(lines)
    if not n:
        return
    idxs = range(app.scroll + 1, n) if forward else range(app.scroll - 1, -1, -1)
    for i in idxs:
        if pat in lines[i][0].lower():
            app.scroll = i
            app.follow = False
            app.status_msg = f"匹配于第 {i} 行"
            return
    app.status_msg = f"未找到{'下' if forward else '上'}一个: {app.search}"


def pick_device(stdscr, devices, default_i, denoise_ok):
    """返回 (设备, 降噪开关) 或 None。"""
    curses.curs_set(0)
    curses.use_default_colors()
    sel = default_i
    denoise = denoise_ok  # 依赖齐全时默认开
    while True:
        stdscr.erase()
        stdscr.addstr(0, 0, "选择麦克风（j/k 移动，回车确认，默认 Mac 内建麦克风）：",
                      curses.A_BOLD)
        row = 2
        for i, (did, name) in enumerate(devices):
            marker = "» " if i == sel else "  "
            attr = curses.A_REVERSE if i == sel else 0
            stdscr.addnstr(row, 0, f"{marker}[{did}] {name}",
                           stdscr.getmaxyx()[1] - 1, attr)
            row += 1
        row += 1
        if denoise_ok:
            state = "开" if denoise else "关"
            stdscr.addnstr(row, 0, f"  [n] 降噪(RNNoise)：{state}"
                           "   —— 现场噪音大时建议开启",
                           stdscr.getmaxyx()[1] - 1, curses.A_DIM)
        else:
            stdscr.addnstr(row, 0, "  降噪不可用（需 ffmpeg + BlackHole + cb.rnnn）",
                           stdscr.getmaxyx()[1] - 1, curses.A_DIM)
        stdscr.refresh()
        ch = stdscr.getch()
        if ch in (ord("j"), curses.KEY_DOWN):
            sel = (sel + 1) % len(devices)
        elif ch in (ord("k"), curses.KEY_UP):
            sel = (sel - 1) % len(devices)
        elif ch == ord("n") and denoise_ok:
            denoise = not denoise
        elif ch in (10, 13):
            return devices[sel], denoise
        elif ch in (ord("q"), 3, 27):
            return None


def main():
    for path, what in ((WHISPER_STREAM, "whisper-stream（先编译）"),
                       (MODEL, "whisper 模型")):
        if not os.path.exists(path):
            sys.exit(f"错误：找不到 {what}: {path}")

    print("正在检测麦克风…")
    devices = list_capture_devices()
    if not devices:
        sys.exit("错误：未检测到麦克风（检查系统设置里终端的麦克风权限）")

    app = App()
    atexit.register(app.save)  # 崩溃兜底
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    denoise_ok = denoise_available()

    def _run(stdscr):
        picked = pick_device(stdscr, devices, default_device_index(devices),
                             denoise_ok)
        if picked is None:
            return False
        (dev_id, mic_name), denoise = picked
        app.mic_name = mic_name
        if denoise:
            # 降噪链把干净人声灌进 BlackHole，whisper 改听 BlackHole
            bh = next((d for d, n in devices if n == BLACKHOLE_NAME), None)
            if bh is None:
                raise RuntimeError("SDL 设备列表里没有 BlackHole")
            app.denoise_procs = start_denoise_chain(mic_name)
            app.denoise_on = True
            dev_id = bh
        app.start_whisper(dev_id)
        app.start_translator()
        run_tui(stdscr, app)
        return True

    started = curses.wrapper(_run)
    app.shutdown()
    if started:
        path = app.save()
        print(f"英文原文已保存：{path}" if path else "无转录内容，未保存。")


if __name__ == "__main__":
    main()
