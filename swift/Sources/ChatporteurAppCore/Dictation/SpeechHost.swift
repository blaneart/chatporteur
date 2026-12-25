import ChatporteurCore
import Foundation

/// One set of speech weights, shared by the streams for individual recordings.
protocol SpeechModel: AnyObject, Sendable {
    var weightBytes: Int { get }
    func stream(delay: Int) throws -> any SpeechTranscriber
}

extension VoxtralEngine: SpeechModel {
    func stream(delay: Int) throws -> any SpeechTranscriber {
        try VoxtralStream(engine: self, delayMilliseconds: delay)
    }
}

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
    private let lock = NSCondition()
    private var loadingChat = false
    /// Recordings being transcribed now: a dictation, and audio from API clients.
    private var users = 0
    /// Cancelling a dictation ends the recording even if its last GPU turn hasn't returned yet.
    private var turns = 0
    private var loaded: (url: URL, engine: any SpeechModel)?
    private weak var chat: MistralEngine?
    private let keeper = MemoryKeeper()

    /// The chat model that uses the GPU now, or nil.
    func setChatEngine(_ engine: MistralEngine?) {
        lock.withLock { chat = engine }
        keeper.setEngine(engine)
    }

    var hasRecordings: Bool { lock.withLock { users > 0 } }

    /// Wait for existing streams to finish, then release cached speech weights before allocating
    /// the chat model. Recordings begun during the load wait on their worker queues.
    func beginChatLoad() async throws {
        while !lock.withLock({
            guard !loadingChat, users == 0, turns == 0 else { return false }
            loadingChat = true
            return true
        }) {
            try await Task.sleep(for: .milliseconds(50))
        }
        unload()
    }

    func endChatLoad() {
        lock.withLock {
            loadingChat = false
            lock.broadcast()
        }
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
    func transcriber(model: URL, delay: Int = 960,
                     load: (URL) throws -> any SpeechModel = { try VoxtralEngine(directory: $0.path) }) throws -> any SpeechTranscriber {
        let engine = try loading.withLock {
            if let engine = lock.withLock({ loaded?.url == model ? loaded?.engine : nil }) { return engine }
            let engine = try load(model)
            // If the recording was cancelled meanwhile, nobody would unload it.
            lock.withLock { if users > 0 { loaded = (model, engine) } }
            return engine
        }
        return try engine.stream(delay: delay)
    }

    /// Transcribes an audio file in short turns, so that a chat or a dictation can get in between.
    /// Throws `CancellationError` soon after `isCancelled` turns true.
    func transcribe(file: URL, isCancelled: () -> Bool, make: () throws -> any SpeechTranscriber) throws -> String {
        started()
        var transcriber: (any SpeechTranscriber)?, text = ""
        defer { transcriber = nil; ended() }
        func turn(_ samples: [Float]?) throws {
            var result = Result<String, any Error>.success("")
            try takeTurn(isCancelled: isCancelled) {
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

    func unload() {
        // Release potentially large Metal buffers outside the lock taken by the main thread.
        let previous = lock.withLock { defer { loaded = nil }; return loaded }
        withExtendedLifetime(previous) {}
    }

    func takeTurn(_ body: () -> Void) {
        try? takeTurn(isCancelled: { false }, body)
    }

    private func takeTurn(isCancelled: () -> Bool, _ body: () -> Void) throws {
        let (engine, speech) = try lock.withLock {
            while loadingChat {
                if isCancelled() { throw CancellationError() }
                _ = lock.wait(until: Date(timeIntervalSinceNow: 0.1))
            }
            if isCancelled() { throw CancellationError() }
            turns += 1
            return (chat, loaded?.engine.weightBytes ?? 0)
        }
        defer { lock.withLock { turns -= 1 } }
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
