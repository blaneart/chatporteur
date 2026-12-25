import ChatporteurCore
import Foundation

/// Loads Voxtral, decides when it has to wait for the chat model and keeps the chat model in memory meanwhile.
final class SpeechHost: @unchecked Sendable {
    /// Voxtral's weights, caches and scratch memory.
    static let voxtralBytes = Int(3.4 * Double(1 << 30))
    /// Room for the chat model's growing context and for other apps. A careful guess: only a 48 GB Mac was measured.
    static let marginBytes = 6 << 30

    /// Delay for files. Nobody waits for the next word, so the model can hear more before it writes it.
    static let fileDelay = 2400

    /// Held while Voxtral loads. `lock` isn't, because the main thread takes it.
    private let loading = NSLock()
    private let lock = NSLock()
    /// Recordings being transcribed now: a dictation, and audio from API clients.
    private var users = 0
    private var loaded: (url: URL, engine: VoxtralEngine)?
    private weak var chat: MistralEngine?
    private let keeper = MemoryKeeper()

    /// The chat model that uses the GPU now, or nil.
    func setChatEngine(_ engine: MistralEngine?) {
        lock.withLock { chat = engine }
        keeper.setEngine(engine)
    }

    /// Call before the first `takeTurn` of a recording, and `ended` after its last.
    func started() {
        lock.withLock {
            users += 1
            keeper.setDictating(true)
        }
    }

    /// Loading Voxtral again takes a second or two. Leaving it loaded beside a model that barely fits makes macOS move
    /// that model out during the next pause.
    func ended() {
        let (last, engine, speech) = lock.withLock {
            users = max(0, users - 1)
            if users == 0 { keeper.setDictating(false) }
            return (users == 0, chat, loaded?.engine.weightBytes ?? 0)
        }
        guard last, let device = engine?.context.device,
              !Self.fitsTogether(allocated: device.currentAllocatedSize - speech, limit: Int(device.recommendedMaxWorkingSetSize))
        else { return }
        unload()
        keeper.protectWholeModel()
    }

    /// How much of the chat model has to give way, so that the rest and Voxtral stay 1 GiB below the GPU's limit.
    static func roomNeeded(allocated: Int, limit: Int) -> Int { max(0, allocated + voxtralBytes + (1 << 30) - limit) }

    /// The delay for dictation is half a second more than Mistral's advice for live use. It made about 10% fewer word errors.
    func transcriber(model: URL, delay: Int = 960) throws -> any SpeechTranscriber {
        let engine = try loading.withLock {
            if let engine = lock.withLock({ loaded?.url == model ? loaded?.engine : nil }) { return engine }
            let engine = try VoxtralEngine(directory: model.path)
            // If the recording was cancelled meanwhile, nobody would unload it.
            lock.withLock { if users > 0 { loaded = (model, engine) } }
            return engine
        }
        return try VoxtralStream(engine: engine, delayMilliseconds: delay)
    }

    /// Transcribes an audio file in short turns, so that a chat or a dictation can get in between.
    /// Throws `CancellationError` soon after `isCancelled` turns true.
    func transcribe(file: URL, isCancelled: () -> Bool, make: () throws -> any SpeechTranscriber) throws -> String {
        started()
        defer { ended() }
        var transcriber: (any SpeechTranscriber)?, text = ""
        func turn(_ samples: [Float]?) throws {
            if isCancelled() { throw CancellationError() }
            var result = Result<String, any Error>.success("")
            takeTurn {
                result = Result {
                    let t = try transcriber ?? make()
                    transcriber = t
                    return try samples.map { try t.feed($0) } ?? t.finish()
                }
            }
            text += try result.get()
            // The lock on the chat model isn't fair. Without a pause, this loop could take it again and again.
            Thread.sleep(forTimeInterval: 0.005)
        }
        try AudioFileReader.read(path: file.path, count: DictationWorker.samplesPerTurn) { try turn($0); return true }
        guard transcriber != nil else { throw VoxtralError.audio("the recording is empty") }
        try turn(nil)
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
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
                // The recording was cancelled while it waited for a reply. `protectWholeModel` may have run already, so don't make room again.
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
