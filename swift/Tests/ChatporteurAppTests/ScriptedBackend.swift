import Foundation
import ChatporteurCore
import XCTest
@testable import ChatporteurAppCore

/// Backend whose replies the test writes: each request waits until the test yields events and finishes it.
final class ScriptedBackend: InferenceBackend, @unchecked Sendable {
    typealias Reply = AsyncThrowingStream<InferenceEvent, Error>.Continuation
    private let lock = NSLock()
    private var _requests: [InferenceRequest] = []
    private var _replies: [Reply] = []
    private var _prepared: [InferenceRequest] = []
    private var _preparedImages: [[ImageInput]] = []
    private var _cancelledPreparations = 0
    /// Next turns the app asked to prepare. Each one runs until it is cancelled.
    var prepared: [InferenceRequest] { lock.withLock { _prepared } }
    /// The attached images that go with each of them.
    var preparedImages: [[ImageInput]] { lock.withLock { _preparedImages } }
    var cancelledPreparations: Int { lock.withLock { _cancelledPreparations } }
    private var _keptRetryStates = 0
    var keptRetryStates: Int { lock.withLock { _keptRetryStates } }
    private var _appliedLoRAs: [(path: String?, scale: Float)] = []
    var appliedLoRAs: [(path: String?, scale: Float)] { lock.withLock { _appliedLoRAs } }
    var applyLoRAError: Error?
    private var _holdsLoRA = false
    /// While true, applying an adapter doesn't finish.
    var holdsLoRA: Bool {
        get { lock.withLock { _holdsLoRA } }
        set { lock.withLock { _holdsLoRA = newValue } }
    }
    let supportsVision: Bool
    /// Lets the app start its API server. The replies in the app still come from the test.
    var engine: MistralEngine?
    var requests: [InferenceRequest] { lock.withLock { _requests } }
    var replies: [Reply] { lock.withLock { _replies } }

    init(supportsVision: Bool = false) { self.supportsVision = supportsVision }

    func load(_ config: BackendConfiguration) async throws -> BackendInfo {
        BackendInfo(modelName: "scripted", hasMTP: false, detail: "", supportsVision: supportsVision)
    }
    func unload() async {}
    func loadedEngine() async -> (engine: MistralEngine, modelName: String)? { engine.map { ($0, "scripted") } }
    private var _answersNow = 0
    var answersNow: Int { lock.withLock { _answersNow } }
    func answerNow() { lock.withLock { _answersNow += 1 } }
    func keepRetryState() { lock.withLock { _keptRetryStates += 1 } }
    func applyLoRA(path: String?, scale: Float) async throws -> LoadedLoRASummary? {
        while holdsLoRA { try? await Task.sleep(for: .milliseconds(5)) }
        if let err = applyLoRAError { throw err }
        lock.withLock { _appliedLoRAs.append((path, scale)) }
        guard path != nil else { return nil }
        return LoadedLoRASummary(rank: 24, alpha: 48, matchedCount: 32, skippedCount: 0,
                                 totalBytes: 16_000_000, fingerprint: "deadbeef")
    }
    func prepareNextTurn(_ request: InferenceRequest, images: [ImageInput]) async {
        lock.withLock { _prepared.append(request); _preparedImages.append(images) }
        while !Task.isCancelled { try? await Task.sleep(for: .seconds(60)) }
        lock.withLock { _cancelledPreparations += 1 }
    }
    func stream(_ request: InferenceRequest) async -> AsyncThrowingStream<InferenceEvent, Error> {
        AsyncThrowingStream { c in
            lock.withLock { _requests.append(request); _replies.append(c) }
        }
    }
}

struct ScriptedError: Error, LocalizedError { var errorDescription: String? { "the engine failed" } }

/// An `AppState` in a temporary folder, talking to `ScriptedBackend`s.
@MainActor
final class ScriptedApp {
    let state: AppState
    private let suite = "ScriptedApp.\(UUID().uuidString)"
    private let dir: URL
    private(set) var backends: [ScriptedBackend] = []
    var backend: ScriptedBackend { backends.last! }
    /// Called with each new backend before the app uses it.
    var onNewBackend: (ScriptedBackend) -> Void = { _ in }

    init(supportsVision: Bool = false, engine: MistralEngine? = nil, adapters: AdapterDownloads? = nil) {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        final class Box { weak var app: ScriptedApp? }
        let box = Box()
        state = AppState(store: ConversationStore(directory: dir.appendingPathComponent("chats")),
                         defaults: UserDefaults(suiteName: suite)!, sampleMemory: false,
                         adapters: adapters,
                         diskSessionCacheDirectory: dir.appendingPathComponent("sessions")) {
            let b = ScriptedBackend(supportsVision: supportsVision)
            b.engine = engine
            box.app?.backends.append(b)
            box.app?.onNewBackend(b)
            return b
        }
        box.app = self
        state.modelPath = dir.path
        state.preparationDelay = .zero
    }

    func close() {
        try? FileManager.default.removeItem(at: dir)
        UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
    }

    func load() async throws {
        state.load()
        try await until("the model is loaded") { self.state.loadState.isReady }
    }

    func until(_ what: String, file: StaticString = #filePath, line: UInt = #line, _ done: () -> Bool) async throws {
        for _ in 0..<600 where !done() { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(done(), "waited in vain until \(what)", file: file, line: line)
    }

    /// Wait for request number `n` (from 1) and return its reply.
    func reply(_ n: Int, file: StaticString = #filePath, line: UInt = #line) async throws -> ScriptedBackend.Reply {
        try await until("request \(n) arrives", file: file, line: line) { self.backend.replies.count >= n }
        return try XCTUnwrap(backend.replies.count >= n ? backend.replies[n - 1] : nil, file: file, line: line)
    }

    /// Answer request number `n` with `text` and wait until the app has taken it in.
    func answer(_ n: Int, _ text: String, reasoning: String = "", reason: FinishReason = .eos,
                file: StaticString = #filePath, line: UInt = #line) async throws {
        let r = try await reply(n, file: file, line: line)
        if !reasoning.isEmpty { r.yield(.reasoning(reasoning)) }
        r.yield(.content(text))
        r.yield(.finished(TurnMetrics(generatedTokens: 5, promptTokens: 10), reason))
        r.finish()
        try await until("reply \(n) has landed", file: file, line: line) {
            self.state.conversations.contains { $0.messages.contains { $0.role == .assistant && $0.content == text && $0.metrics != nil } }
        }
    }
}
