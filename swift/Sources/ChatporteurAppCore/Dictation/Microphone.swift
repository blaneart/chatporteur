import AVFoundation
import ChatporteurCore
import Foundation

/// Where dictated audio comes from. Tests replace the microphone.
@MainActor
public protocol DictationAudioSource: AnyObject {
    /// Starts recording. `onSamples` gets 16 kHz mono audio on a background thread, `onInterruption` a reason to stop.
    func start(onSamples: @escaping @Sendable ([Float]) -> Void, onInterruption: @escaping @MainActor () -> Void) async throws
    /// After this returns, `onSamples` isn't called again.
    func stop()
}

struct DictationError: LocalizedError {
    let errorDescription: String?
    init(_ message: String) { errorDescription = message }
}

@MainActor
final class Microphone: DictationAudioSource {
    private var engine: AVAudioEngine?
    private var observer: (any NSObjectProtocol)?

    func start(onSamples: @escaping @Sendable ([Float]) -> Void, onInterruption: @escaping @MainActor () -> Void) async throws {
        guard await AVCaptureDevice.requestAccess(for: .audio) else {
            throw DictationError("Chatporteur can't use the microphone. Allow it in System Settings → Privacy & Security → Microphone.")
        }
        try Task.checkCancellation()
        let engine = AVAudioEngine(), input = engine.inputNode, format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw DictationError("No microphone is connected.") }
        let resampler = try Resampler(from: format)
        // The tap runs on an audio thread, so its closure must not belong to the main actor.
        let tap: @Sendable (AVAudioPCMBuffer, AVAudioTime) -> Void = { buffer, _ in
            let samples = resampler.convert(buffer)
            if !samples.isEmpty { onSamples(samples) }
        }
        input.installTap(onBus: 0, bufferSize: 4096, format: format, block: tap)
        engine.prepare()
        do { try engine.start() } catch {
            input.removeTap(onBus: 0)
            throw DictationError("The microphone could not start: \(error.localizedDescription)")
        }
        // The input device was unplugged or changed.
        observer = NotificationCenter.default.addObserver(forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main) { _ in
            MainActor.assumeIsolated { onInterruption() }
        }
        self.engine = engine
    }

    func stop() {
        if let observer { NotificationCenter.default.removeObserver(observer) }
        observer = nil
        engine?.inputNode.removeTap(onBus: 0)
        engine?.stop()
        engine = nil
    }
}

/// Converts microphone buffers to 16 kHz mono. Used by one audio thread at a time.
final class Resampler: @unchecked Sendable {
    private let converter: AVAudioConverter
    private let output: AVAudioFormat

    init(from input: AVAudioFormat) throws {
        guard let output = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(VoxtralConfig.sampleRate),
                                         channels: 1, interleaved: false),
              let converter = AVAudioConverter(from: input, to: output) else {
            throw DictationError("This microphone's audio format isn't supported.")
        }
        self.converter = converter
        self.output = output
    }

    func convert(_ buffer: AVAudioPCMBuffer) -> [Float] {
        let ratio = output.sampleRate / buffer.format.sampleRate
        guard let out = AVAudioPCMBuffer(pcmFormat: output, frameCapacity: AVAudioFrameCount(Double(buffer.frameLength) * ratio) + 64) else { return [] }
        nonisolated(unsafe) var next: AVAudioPCMBuffer? = buffer
        converter.convert(to: out, error: nil) { _, status in
            // "No data now" keeps the filter's state for the next buffer.
            status.pointee = next == nil ? .noDataNow : .haveData
            defer { next = nil }
            return next
        }
        guard let data = out.floatChannelData else { return [] }
        return Array(UnsafeBufferPointer(start: data[0], count: Int(out.frameLength)))
    }
}
