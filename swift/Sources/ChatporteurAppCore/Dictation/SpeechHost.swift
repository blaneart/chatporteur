import ChatporteurCore
import Foundation

/// Loads Voxtral, decides when it has to wait for the chat model and keeps the chat model in memory meanwhile.
final class SpeechHost: @unchecked Sendable {
    /// Voxtral's weights, caches and scratch memory.
    static let voxtralBytes = Int(3.4 * Double(1 << 30))
    /// Room for the chat model's growing context and for other apps. A careful guess: only a 48 GB Mac was measured.
    static let marginBytes = 6 << 30

    private let lock = NSLock()
    private var loaded: (url: URL, engine: VoxtralEngine)?
    private weak var chat: MistralEngine?
    private let keeper = MemoryKeeper()

    /// The chat model that uses the GPU now, or nil.
    func setChatEngine(_ engine: MistralEngine?) {
        lock.withLock { chat = engine }
        keeper.setEngine(engine)
    }

    func dictationStarted() { keeper.setDictating(true) }

    /// Loading Voxtral again takes a second or two. Leaving it loaded beside a model that barely fits makes macOS move
    /// that model out during the next pause.
    func dictationEnded() {
        keeper.setDictating(false)
        let (engine, speech) = lock.withLock { (chat, loaded?.engine.weightBytes ?? 0) }
        guard let device = engine?.context.device,
              !Self.fitsTogether(allocated: device.currentAllocatedSize - speech, limit: Int(device.recommendedMaxWorkingSetSize))
        else { return }
        unload()
        keeper.protectWholeModel()
    }

    /// How much of the chat model has to give way, so that the rest and Voxtral stay 1 GiB below the GPU's limit.
    static func roomNeeded(allocated: Int, limit: Int) -> Int { max(0, allocated + voxtralBytes + (1 << 30) - limit) }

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
        let allocated = device.currentAllocatedSize - speech, limit = Int(device.recommendedMaxWorkingSetSize)
        if Self.fitsTogether(allocated: allocated, limit: limit) {
            body()
        } else {
            engine.withExclusiveGPU {
                // Cancelled while it waited for a reply. `protectWholeModel` may have run already, so don't make room again.
                guard keeper.isDictating else { return }
                engine.makeRoom(bytes: Self.roomNeeded(allocated: allocated, limit: limit))
                // Bring back what macOS moved out before Voxtral starts. Otherwise both models fight over the memory for up to a minute.
                engine.keepInMemory()
                body()
            }
        }
    }

    /// Whether the chat model, which has `allocated` bytes, can work while Voxtral does. When they don't fit, a long chat
    /// fails for lack of GPU memory.
    static func fitsTogether(allocated: Int, limit: Int) -> Bool { allocated + voxtralBytes + marginBytes <= limit }
}
