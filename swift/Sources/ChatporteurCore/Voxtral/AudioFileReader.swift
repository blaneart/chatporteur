import AudioToolbox
import Foundation

/// Decodes any audio file macOS can read to 16 kHz mono samples.
public enum AudioFileReader {
    public static func samples(path: String) throws -> [Float] {
        var file: ExtAudioFileRef?
        guard FileManager.default.fileExists(atPath: path) else { throw VoxtralError.audio("\(path) does not exist") }
        guard ExtAudioFileOpenURL(URL(fileURLWithPath: path) as CFURL, &file) == noErr, let file else {
            throw VoxtralError.audio("\((path as NSString).lastPathComponent) is not an audio file macOS can read")
        }
        defer { ExtAudioFileDispose(file) }
        var format = AudioStreamBasicDescription(
            mSampleRate: Double(VoxtralConfig.sampleRate), mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked, mBytesPerPacket: 4, mFramesPerPacket: 1,
            mBytesPerFrame: 4, mChannelsPerFrame: 1, mBitsPerChannel: 32, mReserved: 0)
        let size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        guard ExtAudioFileSetProperty(file, kExtAudioFileProperty_ClientDataFormat, size, &format) == noErr else {
            throw VoxtralError.audio("cannot convert \((path as NSString).lastPathComponent) to 16 kHz mono")
        }
        var out: [Float] = []
        var chunk = [Float](repeating: 0, count: 1 << 16)
        while true {
            var frames = UInt32(chunk.count)
            let status = chunk.withUnsafeMutableBytes { raw in
                var list = AudioBufferList(mNumberBuffers: 1, mBuffers: AudioBuffer(
                    mNumberChannels: 1, mDataByteSize: UInt32(raw.count), mData: raw.baseAddress))
                return ExtAudioFileRead(file, &frames, &list)
            }
            guard status == noErr else { throw VoxtralError.audio("reading \((path as NSString).lastPathComponent) failed (\(status))") }
            if frames == 0 { return out }
            out += chunk[0..<Int(frames)]
        }
    }
}
