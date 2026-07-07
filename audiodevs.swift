// 列出 CoreAudio 设备（index|name|UID），并把 BlackHole 音量置满、取消静音
import CoreAudio
var addr = AudioObjectPropertyAddress(mSelector: kAudioHardwarePropertyDevices, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
var size: UInt32 = 0
AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size)
var ids = [AudioDeviceID](repeating: 0, count: Int(size)/MemoryLayout<AudioDeviceID>.size)
AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &ids)
for (i, id) in ids.enumerated() {
    func getStr(_ sel: AudioObjectPropertySelector) -> String {
        var a = AudioObjectPropertyAddress(mSelector: sel, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
        var v: CFString = "" as CFString
        var s = UInt32(MemoryLayout<CFString>.size)
        _ = withUnsafeMutablePointer(to: &v) { AudioObjectGetPropertyData(id, &a, 0, nil, &s, $0) }
        return v as String
    }
    let name = getStr(kAudioObjectPropertyName)
    let uid = getStr(kAudioDevicePropertyDeviceUID)
    print("\(i)|\(name)|\(uid)")
    if uid == "BlackHole2ch_UID" {
        for scope in [kAudioDevicePropertyScopeOutput, kAudioDevicePropertyScopeInput] {
            var vAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyVolumeScalar, mScope: scope, mElement: 0)
            var vol: Float32 = 1.0
            if AudioObjectHasProperty(id, &vAddr) {
                AudioObjectSetPropertyData(id, &vAddr, 0, nil, 4, &vol)
            }
            var mAddr = AudioObjectPropertyAddress(mSelector: kAudioDevicePropertyMute, mScope: scope, mElement: 0)
            var mute: UInt32 = 0
            if AudioObjectHasProperty(id, &mAddr) {
                AudioObjectSetPropertyData(id, &mAddr, 0, nil, 4, &mute)
            }
        }
    }
}
