import ChatporteurCore
import Foundation

/// Keeps Voxtral loaded between dictations and decides when it has to wait for the chat model.
final class SpeechHost: @unchecked Sendable {
    /// Voxtral's weights, caches and scratch memory.
    static let voxtralBytes = Int(3.4 * Double(1 << 30))
    /// Room for the chat model's growing context and for other apps. A careful guess: only a 48 GB Mac was measured.
    static let marginBytes = 6 << 30

    private let lock = NSLock()
    private var loaded: (url: URL, engine: VoxtralEngine)?
    private weak var chat: MistralEngine?

    /// The chat model that uses the GPU now, or nil.
    func setChatEngine(_ engine: MistralEngine?) { lock.withLock { chat = engine } }

    func transcriber(model: URL) throws -> any SpeechTranscriber {
        let engine = try lock.withLock {
            if let loaded, loaded.url == model { return loaded.engine }
            let engine = try VoxtralEngine(directory: model.path)
            loaded = (model, engine)
            return engine
        }
        // Half a second more delay than Mistral's advice for live use. It made about 10% fewer word errors.
        return try VoxtralStream(engine: engine, delayMilliseconds: 960)
    }

    func unload() { lock.withLock { loaded = nil } }

    func takeTurn(_ body: () -> Void) {
        let (engine, speech) = lock.withLock { (chat, loaded?.engine.weightBytes ?? 0) }
        guard let engine else { return body() }
        let device = engine.context.device
        if Self.fitsTogether(allocated: device.currentAllocatedSize - speech, limit: Int(device.recommendedMaxWorkingSetSize)) {
            body()
        } else {
            engine.withExclusiveGPU(body)
        }
    }

    /// Whether the chat model, which has `allocated` bytes, can work while Voxtral does. When they don't fit, a long chat
    /// fails for lack of GPU memory.
    static func fitsTogether(allocated: Int, limit: Int) -> Bool { allocated + voxtralBytes + marginBytes <= limit }
}
