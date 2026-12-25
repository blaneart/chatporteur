import AVFoundation
import ChatporteurCore
import XCTest
@testable import ChatporteurAppCore

/// A microphone the test speaks into.
@MainActor
private final class ScriptedMicrophone: DictationAudioSource {
    private(set) var isRecording = false
    var error: Error?
    private var samples: (@Sendable ([Float]) -> Void)?
    private(set) var interrupt: (@MainActor () -> Void)?
    func start(onSamples: @escaping @Sendable ([Float]) -> Void, onInterruption: @escaping @MainActor () -> Void) async throws {
        if let error { throw error }
        samples = onSamples; interrupt = onInterruption; isRecording = true
    }
    func stop() { isRecording = false }
    func speak(_ value: Float, count: Int = 100) { samples?([Float](repeating: value, count: count)) }
}

/// Writes " w<n>" for every piece of audio, where n is its first sample.
private final class ScriptedTranscriber: SpeechTranscriber, @unchecked Sendable {
    let log: Log
    final class Log: @unchecked Sendable {
        private let lock = NSLock()
        let processed = DispatchSemaphore(value: 0)
        private var _pieces: [Int] = []
        private var _failure: Error?
        var pieces: [Int] { lock.withLock { _pieces } }
        var failure: Error? { get { lock.withLock { _failure } } set { lock.withLock { _failure = newValue } } }
        func add(_ n: Int) {
            lock.withLock { _pieces.append(n) }
            processed.signal()
        }
    }
    init(_ log: Log) { self.log = log }
    func feed(_ s: [Float]) throws -> String {
        if let f = log.failure { throw f }
        log.add(s.count)
        return " w\(Int(s[0]))"
    }
    func finish() throws -> String { "." }
}

@MainActor
final class DictationTests: XCTestCase {
    private var root: URL!
    private var suite: String!
    private var defaults: UserDefaults!
    private var mic: ScriptedMicrophone!
    private let log = ScriptedTranscriber.Log()
    private var backend: ScriptedBackend!

    override func setUp() async throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("dictation-\(UUID().uuidString)")
        suite = root.lastPathComponent
        defaults = UserDefaults(suiteName: suite)
        mic = ScriptedMicrophone()
        let model = root.appendingPathComponent("models/voxtral-mini-4b-realtime")
        try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
        try Data([1]).write(to: model.appendingPathComponent("model.safetensors"))
    }
    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: root)
        defaults.removePersistentDomain(forName: suite)
    }

    private func app(enabled: Bool = true, supportsVision: Bool = false) -> AppState {
        let log = log, backend = ScriptedBackend(supportsVision: supportsVision)
        self.backend = backend
        let state = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats")), defaults: defaults,
                             sampleMemory: false, downloads: ModelDownloads(root: root.appendingPathComponent("models")),
                             dictation: Dictation(source: mic) { _ in ScriptedTranscriber(log) },
                             diskSessionCacheDirectory: root.appendingPathComponent("sessions")) { backend }
        state.modelPath = root.path
        state.preparationDelay = .zero
        if enabled { state.dictationEnabled = true }
        return state
    }

    private func until(_ what: String, line: UInt = #line, _ done: () -> Bool) async throws {
        for _ in 0..<600 where !done() { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(done(), "waited in vain until \(what)", line: line)
    }

    private func listen(_ s: AppState) async throws {
        s.toggleDictation()
        try await until("it listens") { s.dictation.phase == .listening }
    }

    func testVoxtralIsOffUntilTheUserTurnsItOn() async throws {
        let s = app(enabled: false)
        XCTAssertFalse(s.dictationEnabled)
        XCTAssertFalse(s.showsMicrophone, "installed files alone don't turn it on")
        s.toggleDictation()
        XCTAssertEqual(s.dictation.phase, .idle)
        s.dictationEnabled = true
        XCTAssertTrue(s.showsMicrophone)
        XCTAssertTrue(app(enabled: false).dictationEnabled, "the choice is remembered")
        s.dictationEnabled = false
        XCTAssertTrue(s.voxtral.isInstalled, "turning it off keeps the files")
        s.removeVoxtralFiles()
        XCTAssertFalse(s.voxtral.isInstalled)
        s.dictationEnabled = true
        XCTAssertFalse(s.showsMicrophone, "nothing to dictate with")
    }

    func testTypesWhatIsSaidAndNeverSendsIt() async throws {
        let s = app()
        s.composerText = "Note:"
        try await listen(s)
        XCTAssertTrue(mic.isRecording)
        mic.speak(1)
        try await until("the first word is there") { s.composerText == "Note: w1" }
        s.composerText += "\n"
        mic.speak(2)
        try await until("the second word is there") { s.composerText == "Note: w1\nw2" }
        s.toggleDictation()
        XCTAssertFalse(mic.isRecording, "recording stops at once")
        try await until("it ends") { s.dictation.phase == .idle }
        XCTAssertEqual(s.composerText, "Note: w1\nw2.")
        XCTAssertTrue(s.conversations.isEmpty)
        XCTAssertNil(s.dictationStatus)
    }

    func testChatLoadWaitsForDictationAndCanBeCancelled() async throws {
        let s = app()
        defer { s.shutdown() }
        try await listen(s)
        mic.speak(1)
        try await until("the first word is there") { s.composerText == "w1" }
        for cancel in [true, false] {
            s.load()
            try await until("the load waits for the microphone") {
                s.loadState == .loading("Waiting for transcription to finish…")
            }
            if cancel {
                s.cancelLoad()
                try await until("only the load is cancelled") { s.loadState == .idle }
                XCTAssertTrue(mic.isRecording)
            } else {
                s.toggleDictation()
                try await until("the chat model loads after dictation") { s.loadState.isReady }
                XCTAssertEqual(s.composerText, "w1.")
            }
        }
    }

    func testSendingEndsTheDictationAndIncludesTheLastWords() async throws {
        let s = app()
        s.load()
        try await until("the model is loaded") { s.loadState.isReady }
        try await listen(s)
        mic.speak(1)
        try await until("a word is there") { s.composerText == "w1" }
        mic.speak(2)
        s.sendComposer()
        try await until("the message is sent") { !self.backend.requests.isEmpty }
        XCTAssertEqual(s.conversations.first?.messages.first?.content, "w1 w2.")
        XCTAssertEqual(s.composerText, "")
        XCTAssertFalse(mic.isRecording)
    }

    func testHidingComposerStopsRecording() async throws {
        let s = app()
        defer { s.shutdown() }
        s.apiServerEnabled = true
        try await listen(s)
        s.openWardrobe()
        XCTAssertFalse(mic.isRecording)
        XCTAssertEqual(s.dictation.phase, .idle)
        s.toggleDictation()  // The keyboard shortcut must not record in Adapters.
        XCTAssertEqual(s.dictation.phase, .idle)
        s.showChat()
        try await listen(s)
        XCTAssertFalse(s.quitsWithLastWindow)
        s.composerDidDisappear()
        XCTAssertFalse(mic.isRecording)
        XCTAssertEqual(s.dictation.phase, .idle)
    }

    func testDictatedSendStaysInOriginalChat() async throws {
        let s = app(supportsVision: true)
        defer { s.shutdown() }
        s.load()
        try await until("model loaded") { s.loadState.isReady }
        let a = s.newConversation()
        s.send("first message")
        try await until("first reply starts") { self.backend.requests.count == 1 }
        let b = s.newConversation()
        XCTAssertNotEqual(a, b)
        s.select(a)
        let image = PendingImageAttachment(input: ImageInput(data: Data([1])), width: 1, height: 1, displayName: "A")
        s.pendingAttachments = [image]
        try await listen(s)
        mic.speak(1)
        try await until("first word") { s.composerText == "w1" }
        mic.speak(2)
        s.sendComposer()
        XCTAssertEqual(s.dictation.phase, .finishing)
        s.select(b)
        s.composerText = "draft B"
        s.clearPendingAttachments()
        try await until("final words received") { s.dictation.phase == .idle }
        XCTAssertEqual(s.queuedMessages(in: a).map(\.text), ["w1 w2."])
        XCTAssertEqual(s.queuedMessages(in: a).first?.attachments, [image])
        XCTAssertTrue(s.queuedMessages(in: b).isEmpty)
        XCTAssertEqual(s.selectedConversationID, b)
        XCTAssertEqual(s.composerText, "draft B")
    }

    func testDisablingDictationCancelsPendingSend() async throws {
        let s = app()
        defer { s.shutdown() }
        s.load()
        try await until("model loaded") { s.loadState.isReady }
        try await listen(s)
        mic.speak(5)
        try await until("first word") { s.composerText == "w5" }
        s.sendComposer()
        XCTAssertEqual(s.dictation.phase, .finishing)
        s.dictationEnabled = false
        XCTAssertEqual(s.dictation.phase, .idle)
        XCTAssertFalse(s.isGenerating)
        XCTAssertTrue(s.queuedMessages.isEmpty)
        XCTAssertTrue(backend.requests.isEmpty)
        XCTAssertEqual(s.composerText, "w5")
        XCTAssertTrue(s.canSend)
    }

    func testCancelledRecordingCannotWriteIntoNextDraft() async throws {
        let s = app()
        defer { s.shutdown() }
        try await listen(s)
        let oldInterruption = mic.interrupt
        mic.speak(7)
        // Cancel after the worker has processed the samples, before the main actor can receive the text.
        XCTAssertEqual(log.processed.wait(timeout: .now() + 2), .success)
        s.dictationEnabled = false
        s.composerText = "New"
        s.dictationEnabled = true
        try await listen(s)
        oldInterruption?()
        XCTAssertEqual(s.dictation.phase, .listening)
        mic.speak(8)
        s.toggleDictation()
        try await until("new recording finishes") { s.dictation.phase == .idle }
        XCTAssertEqual(s.composerText, "New w8.")
    }

    func testDictationInterruptsThePreparationAndStartsItAgain() async throws {
        let s = app()
        s.load()
        try await until("the model is loaded") { s.loadState.isReady }
        s.send("hi")
        try await until("the request arrives") { self.backend.replies.count == 1 }
        // Dictating during the reply: the preparation after it has to wait.
        try await listen(s)
        XCTAssertNotNil(s.dictationStatus)
        backend.replies[0].yield(.content("hello"))
        backend.replies[0].yield(.finished(TurnMetrics(generatedTokens: 1, promptTokens: 1), .eos))
        backend.replies[0].finish()
        try await until("the reply ends") { !s.isGenerating }
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(backend.prepared.count, 0)
        s.toggleDictation()
        try await until("the next turn is prepared") { self.backend.prepared.count == 1 }
        // Dictating while it prepares interrupts it.
        try await listen(s)
        try await until("the preparation stops") { self.backend.cancelledPreparations == 1 }
        s.toggleDictation()
        try await until("it is prepared again") { self.backend.prepared.count == 2 }
        s.shutdown()
    }

    func testReportsProblems() async throws {
        let s = app()
        mic.error = DictationError("No microphone is connected.")
        s.toggleDictation()
        try await until("it ends") { s.dictation.phase == .idle }
        XCTAssertEqual(s.errorBanner, "No microphone is connected.")

        mic.error = nil
        log.failure = ScriptedError()
        try await listen(s)
        XCTAssertNil(s.errorBanner)
        mic.speak(1)
        try await until("the failure ends it") { s.dictation.phase == .idle }
        XCTAssertEqual(s.errorBanner, "Dictation failed: the engine failed")
        XCTAssertFalse(mic.isRecording)

        // An unplugged microphone keeps what was said.
        log.failure = nil
        try await listen(s)
        mic.speak(3)
        mic.interrupt?()
        try await until("it ends") { s.dictation.phase == .idle }
        XCTAssertEqual(s.composerText, "w3.")
    }

    func testRecordsWhileItWaitsForTheGPU() async throws {
        let gate = DispatchSemaphore(value: 0), done = expectation(description: "ended"), log = log
        final class Text: @unchecked Sendable { let lock = NSLock(); var value = "" }
        let text = Text()
        let worker = DictationWorker(turn: { body in gate.wait(); body(); gate.signal() }, make: { ScriptedTranscriber(log) },
                                     onText: { t in text.lock.withLock { text.value += t } }, onEnd: { XCTAssertNil($0); done.fulfill() })
        for i in 1...50 { worker.push([Float](repeating: Float(i), count: 1600)) }   // 5 s
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(log.pieces, [], "nothing runs during a reply")
        gate.signal()
        worker.finish()
        worker.push([9])   // too late
        await fulfillment(of: [done], timeout: 5)
        XCTAssertEqual(log.pieces.reduce(0, +), 80_000, "no audio is lost")
        XCTAssertLessThanOrEqual(log.pieces.max()!, DictationWorker.samplesPerTurn, "the backlog is worked off in pieces")
        XCTAssertTrue(text.value.hasPrefix(" w1") && text.value.hasSuffix("."))
    }

    func testCancelledWorkDoesNothing() async throws {
        let gate = DispatchSemaphore(value: 0), log = log
        let worker = DictationWorker(turn: { body in gate.wait(); body(); gate.signal() }, make: { ScriptedTranscriber(log) },
                                     onText: { _ in XCTFail("text after cancelling") }, onEnd: { _ in XCTFail("ended after cancelling") })
        worker.push([1, 2, 3])
        try await Task.sleep(for: .milliseconds(20))
        worker.cancel()
        gate.signal()
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(log.pieces, [])
    }

    func testTakesTurnsOnlyWhenMemoryIsTight() {
        let gib = 1 << 30
        XCTAssertFalse(SpeechHost.fitsTogether(allocated: 35 * gib, limit: 37 * gib), "Nano on a 48 GB Mac")
        XCTAssertTrue(SpeechHost.fitsTogether(allocated: 35 * gib, limit: 48 * gib), "Nano on a 64 GB Mac")
        XCTAssertEqual(Double(SpeechHost.roomNeeded(allocated: 35 * gib, limit: 37 * gib)) / Double(gib), 2.4, accuracy: 0.01)
        XCTAssertEqual(SpeechHost.roomNeeded(allocated: 20 * gib, limit: 37 * gib), 0)
    }

    func testResamplesMicrophoneBuffersWithoutGaps() throws {
        let format = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 2)!, r = try Resampler(from: format)
        var out: [Float] = []
        for part in 0..<20 {
            let b = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 4096)!
            b.frameLength = 4096
            for c in 0..<2 { for i in 0..<4096 { b.floatChannelData![c][i] = Float(0.5 * sin(2 * .pi * 440 * Double(part * 4096 + i) / 48_000)) } }
            out += r.convert(b)
        }
        XCTAssertEqual(Double(out.count), 20 * 4096 / 3.0, accuracy: 200)
        // A steady tone has no jumps at the seams between buffers.
        let steps = zip(out[500...], out[501...]).map { abs($0 - $1) }
        XCTAssertLessThan(steps.max()!, Float(0.5 * 2 * .pi * 440 / 16_000) * 1.1)
        XCTAssertGreaterThan(out[500...].max()!, 0.45)
    }

    // MARK: Installing

    func testInstallsAfterAnInterruptedDownload() async throws {
        let folder = root.appendingPathComponent("install")
        nonisolated(unsafe) var fail = true
        var installer = VoxtralInstaller(root: folder)
        installer.fetch = { file, url, progress in
            progress(file.size)
            if file.name == "tekken.json" && fail { throw InstallError("offline") }
            try Data(repeating: 1, count: file.size).write(to: url)
        }
        let files = [("params.json", 3), ("tekken.json", 4)].map {
            CheckpointFile(VoxtralInstaller.repository, revision: "r", $0.0, $0.1, "")
        }
        XCTAssertEqual(files[0].url.absoluteString, "https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602/resolve/r/params.json")
        let d = VoxtralDownload(installer: installer)
        d.start(files: files, availableBytes: 1 << 30)
        try await until("it ends") { !d.isActive }
        XCTAssertEqual(d.error, "Free at least 12 more GiB on this disk to install Voxtral.")
        d.start(files: files, availableBytes: 100 << 30)
        try await until("it ends") { !d.isActive }
        XCTAssertEqual(d.error, "offline")
        XCTAssertTrue(d.canResume)
        fail = false
        d.start(files: files, availableBytes: 100 << 30)
        try await until("it ends") { !d.isActive }
        XCTAssertNotNil(d.error, "these files aren't a model")
        XCTAssertFalse(d.isInstalled)
        d.discardPartial()
        XCTAssertFalse(d.canResume)
    }

    func testChatModelIsProtectedWhileInUse() {
        XCTAssertTrue(MemoryKeeper.protects(dictating: true, lastUse: -.infinity, now: 1_000), "nothing said yet")
        XCTAssertTrue(MemoryKeeper.protects(dictating: false, lastUse: 1_000, now: 1_100))
        XCTAssertFalse(MemoryKeeper.protects(dictating: false, lastUse: 1_000, now: 1_200), "other apps get the memory back")
        XCTAssertFalse(MemoryKeeper.protects(dictating: false, lastUse: -.infinity, now: 1_000), "loaded but never used")
    }
}
