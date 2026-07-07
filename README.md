# 同声传译 TUI

whisper.cpp 实时英文转录 + 可选 Ollama 本地翻译（英→中），全程离线。

## 运行

```bash
python3 interpret.py
```

启动后先选麦克风（默认选中 MacBook 内建麦克风，直接回车即可），之后开始实时转录。

选麦克风界面还有 **[n] 降噪开关**（依赖齐全时默认开）：开启后音频走
`麦克风 → 高通滤波 → RNNoise 神经网络降噪 → 自动增益 → BlackHole 虚拟设备 → whisper`，
适合现场讲课等噪音大、讲者距离远的场景；安静环境可以按 `n` 关掉少一层处理。

## 按键（less 风格）

| 键 | 功能 |
|---|---|
| `j` / `k` | 下 / 上滚一行 |
| `d` / `u` | 下 / 上滚半屏 |
| `g` / `G` | 顶部 / 底部（`G` 恢复自动跟随最新内容） |
| `/文本` | 查找（回车确认，黄底高亮） |
| `n` / `N` | 下一个 / 上一个匹配 |
| `t` | 开关翻译 |
| `:q` | 退出并保存英文原文 txt |

退出时英文原文保存为本目录下 `transcript_YYYYMMDD_HHMMSS.txt`。

## 依赖与安装

### 必需：whisper.cpp 实时转录

```bash
git clone https://github.com/ggml-org/whisper.cpp ~/whisper.cpp
cd ~/whisper.cpp
sh ./models/download-ggml-model.sh medium
brew install sdl2
cmake -B build -DWHISPER_SDL2=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j --target whisper-stream
```

产物：`~/whisper.cpp/build/bin/whisper-stream` + `~/whisper.cpp/models/ggml-medium.bin`。

### 可选：Ollama 本地翻译（英→中）

```bash
brew install ollama   # 或从 ollama.com 下载
ollama serve &        # 已跑就跳过
ollama pull qwen3:4b-instruct
```

注意用 `qwen3:4b-instruct`（非思考版），`qwen3:4b` 默认思考模式会导致每句翻译几十秒。

### 可选：现场降噪（噪音大的讲课/会议场景）

```bash
brew install ffmpeg blackhole-2ch
curl -sL -o ~/whisper.cpp/models/cb.rnnn \
  "https://cdn.jsdelivr.net/gh/GregorR/rnnoise-models@master/conjoined-burgers-2018-08-28/cb.rnnn"
swiftc -O -o audiodevs audiodevs.swift   # 在本项目目录下执行
```

装完 BlackHole 后需要在「系统设置 → 隐私与安全性 → 麦克风」里允许终端/Python 访问麦克风一次。

以上三者都不是必需——降噪不可用时选麦克风界面会提示，翻译不可用按 `t` 会报错提示但不影响转录。

### Python

标准库即可，无第三方依赖，Python 3.8+ 均可（实测于 3.11）。

模型/参数在 `interpret.py` 顶部常量里改：`MODEL`（whisper 模型）、`OLLAMA_MODEL`（翻译模型）、`STEP_MS`/`LENGTH_MS`（转录窗口）。
