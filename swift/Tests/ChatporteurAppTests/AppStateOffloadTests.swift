import CoreGraphics
import Foundation
import ChatporteurCore
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import ChatporteurAppCore

final class MockBackend: InferenceBackend, @unchecked Sendable {
    private let lock = NSLock()
    private var _loads = 0, _unloads = 0
    private var _requests: [InferenceRequest] = []
    var loads: Int { lock.withLock { _loads } }
    var unloads: Int { lock.withLock { _unloads } }
    var requests: [InferenceRequest] { lock.withLock { _requests } }
    init() {}
    func load(_ config: BackendConfiguration) async throws -> BackendInfo {
        lock.withLock { _loads += 1 }
        return BackendInfo(modelName: "mock", hasMTP: false, detail: "mock", isDemo: config.demoMode)
    }
    func unload() async { lock.withLock { _unloads += 1 } }
    func stream(_ request: InferenceRequest) async -> AsyncThrowingStream<InferenceEvent, Error> {
        lock.withLock { _requests.append(request) }
        return AsyncThrowingStream { $0.finish() }
    }
}

@MainActor
final class AppStateOffloadTests: XCTestCase {
    var created: [MockBackend] = []

    func makeState(suite: String = "AppStateOffloadTests.\(UUID().uuidString)", memoryGiB: Double = 48) -> AppState {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        let s = AppState(store: ConversationStore(directory: dir), defaults: UserDefaults(suiteName: suite)!,
                         sampleMemory: false, systemMemoryGiB: memoryGiB) { [unowned self] in
            let b = MockBackend(); self.created.append(b); return b
        }
        s.nativeDemoMode = true
        return s
    }

    func loadAndWait(_ s: AppState) async throws {
        s.load()
        for _ in 0..<200 where !s.loadState.isReady { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(s.loadState.isReady)
    }

    func testSwitchPreservesPerModelSettingsAndReplyIdentity() async throws {
        let suite = "AppStateOffloadTests.switch.\(UUID().uuidString)"
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let s = makeState(suite: suite)
        s.nativeDemoMode = false
        s.modelPath = "/tmp/nano-\(suite)"
        s.packedExpertsPath = "/tmp/packed-\(suite)"
        s.ramBudgetGB = 12
        try await loadAndWait(s)
        s.send("First")
        s.selectModel(.flash)
        XCTAssertEqual(s.selectedModel, .nano, "Busy models cannot be replaced")
        for _ in 0..<200 where s.isGenerating { try await Task.sleep(for: .milliseconds(5)) }

        s.selectModel(.flash)
        XCTAssertEqual(s.loadState, .idle)
        XCTAssertTrue(s.needsModelFolder)
        XCTAssertTrue(s.packedExpertsPath.isEmpty)
        s.load()
        guard case .failed = s.loadState else { return XCTFail("Flash needs its own folder") }
        s.modelPath = "/tmp/flash-\(suite)"
        s.ramBudgetGB = 24
        try await loadAndWait(s)
        XCTAssertEqual(created.first?.unloads, 1)
        s.send("Second")
        for _ in 0..<200 where s.isGenerating { try await Task.sleep(for: .milliseconds(5)) }
        await s.unload().value

        let reopened = makeState(suite: suite)
        XCTAssertEqual(reopened.selectedModel, .flash)
        XCTAssertEqual(reopened.modelPath, "/tmp/flash-\(suite)")
        XCTAssertEqual(reopened.ramBudgetGB, 24)
        reopened.selectModel(.nano)
        XCTAssertEqual(reopened.modelPath, "/tmp/nano-\(suite)")
        XCTAssertEqual(reopened.packedExpertsPath, "/tmp/packed-\(suite)")
        XCTAssertEqual(reopened.ramBudgetGB, 12)
        XCTAssertEqual(reopened.selectedConversation?.messages.compactMap(\.model), [.nano, .flash])
    }

    func testSamplingAndAPIServerChangesKeepModelLoaded() async throws {
        let s = makeState()
        try await loadAndWait(s)
        s.temperature = 0.7
        s.maxTokens = 99
        s.reasoningEffort = .high
        s.speculativeEnabled.toggle()
        s.systemPrompt = "be brief"
        s.apiServerEnabled.toggle()
        s.apiServerPort = 8799
        try await Task.sleep(for: .milliseconds(20))
        XCTAssertTrue(s.loadState.isReady)
        XCTAssertEqual(created.last?.unloads, 0)
        XCTAssertFalse(s.needsReload)
    }

    func testRuntimeChangesOffloadModel() async throws {
        let mutations: [(String, (AppState) -> Void)] = [
            ("nativeDemoMode", { $0.nativeDemoMode = false }),
            ("modelPath", { $0.modelPath = "/tmp/other-model" }),
            ("packedExpertsPath", { $0.packedExpertsPath = "/tmp/packed" }),
            ("useNVMeStreaming", { $0.useNVMeStreaming = true }),
        ]
        for (name, mutate) in mutations {
            created = []
            let s = makeState()
            try await loadAndWait(s)
            let b = try XCTUnwrap(created.last)
            mutate(s)
            XCTAssertEqual(s.loadState, .idle, name)
            XCTAssertNil(s.loadedConfiguration, name)
            await s.unload().value
            XCTAssertEqual(b.unloads, 1, "\(name) did not unload the backend")
        }
    }

    func testRAMSliderMarksNeedsReloadWithoutUnloading() async throws {
        let tmp = NSTemporaryDirectory() + "mfapp-ram-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: tmp) }
        try writeStubPack(to: tmp)

        let s = makeState()
        s.nativeDemoMode = false
        s.modelPath = tmp
        s.packedExpertsPath = tmp
        s.useNVMeStreaming = true
        try await loadAndWait(s)
        s.ramBudgetGB += 4
        XCTAssertTrue(s.loadState.isReady)
        XCTAssertTrue(s.needsReload)
    }

    func testReloadUnloadsOldBackendBeforeLoadingNew() async throws {
        let s = makeState()
        try await loadAndWait(s)
        let old = try XCTUnwrap(created.last)
        s.unload()
        try await loadAndWait(s)
        XCTAssertEqual(old.unloads, 1)
        XCTAssertEqual(created.count, 2)
    }

    func testZeroLossOptimizationTogglesNeverUnloadAndPersist() async throws {
        let suite = "AppStateOffloadTests.opt.\(UUID().uuidString)"
        let s = makeState(suite: suite)
        XCTAssertEqual(s.optimizations, .allOn, "all six default on")
        try await loadAndWait(s)
        let b = try XCTUnwrap(created.last)
        let toggles: [(String, (AppState) -> Void)] = [
            ("fastDraftHead", { $0.fastDraftHead.toggle() }),
            ("fastMoEKernel", { $0.fastMoEKernel.toggle() }),
            ("usePLD", { $0.usePLD.toggle() }),
            ("adaptiveMTP", { $0.adaptiveMTP.toggle() }),
            ("lowLatencyScheduling", { $0.lowLatencyScheduling.toggle() }),
            ("usePrefixCache", { $0.usePrefixCache.toggle() }),
        ]
        for (name, t) in toggles {
            t(s)
            XCTAssertTrue(s.loadState.isReady, "\(name) off must keep the model loaded")
            XCTAssertFalse(s.needsReload, name)
        }
        XCTAssertEqual(s.optimizations, .allOff)
        try await Task.sleep(for: .milliseconds(20))
        XCTAssertTrue(s.loadState.isReady)
        XCTAssertEqual(b.unloads, 0, "toggling optimizations never unloads")
        XCTAssertEqual(b.loads, 1)
        XCTAssertEqual(created.count, 1, "no new backend was created")

        // persisted across launches (same defaults suite)
        let restored = makeState(suite: suite)
        XCTAssertEqual(restored.optimizations, .allOff)
        restored.usePLD = true
        restored.fastMoEKernel = true
        XCTAssertEqual(makeState(suite: suite).optimizations,
                       ZeroLossOptimizations(fastDraftHead: false, fastMoEKernel: true, usePLD: true, adaptiveMTP: false,
                                             lowLatencyScheduling: false, usePrefixCache: false))

        // The Eagle-2 Tree MTP toggle defaults off, persists, and never unloads
        XCTAssertFalse(s.treeMTP)
        s.treeMTP = true
        XCTAssertTrue(s.loadState.isReady)
        XCTAssertFalse(s.needsReload)
        XCTAssertEqual(b.unloads, 0)
        let restoredOpt = makeState(suite: suite)
        XCTAssertTrue(restoredOpt.treeMTP)
        s.treeMTP = false

        // An earlier version may have saved Flash Turbo as on. Upgrading returns that user to standard Flash.
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defaults.set(true, forKey: "opt.flashTurbo")
        let upgraded = makeState(suite: suite)
        XCTAssertNil(defaults.object(forKey: "opt.flashTurbo"))
        upgraded.selectModel(.flash)
        var routed = GenerationOptions()
        upgraded.optimizations.apply(to: &routed)
        XCTAssertEqual(routed.routerTopP, 1)
        XCTAssertEqual(routed.expertCacheBias, 0)
        XCTAssertFalse(routed.fastHalfMath)

        // toggled back on: still loaded, and the next request carries the live toggles
        s.optimizations = .allOn
        XCTAssertTrue(s.loadState.isReady)
        s.fastDraftHead = false
        s.send("hi")
        for _ in 0..<200 where s.isGenerating || b.requests.isEmpty { try await Task.sleep(for: .milliseconds(5)) }
        let req = try XCTUnwrap(b.requests.last)
        XCTAssertEqual(req.optimizations, ZeroLossOptimizations(fastDraftHead: false))
        XCTAssertTrue(s.loadState.isReady)
        XCTAssertEqual(b.unloads, 0)
    }

    func testAutoCollapseReasoningDefaultsOffPersistsAndNeverUnloads() async throws {
        let suite = "AppStateOffloadTests.collapse.\(UUID().uuidString)"
        let s = makeState(suite: suite)
        XCTAssertFalse(s.autoCollapseReasoning, "reasoning stays visible by default")
        XCTAssertTrue(s.usePrefixCache, "prefix cache defaults on")
        try await loadAndWait(s)
        let b = try XCTUnwrap(created.last)
        s.autoCollapseReasoning = true
        s.usePrefixCache = false
        try await Task.sleep(for: .milliseconds(20))
        XCTAssertTrue(s.loadState.isReady)
        XCTAssertFalse(s.needsReload)
        XCTAssertEqual(b.unloads, 0, "UI / prefix-cache toggles never offload the model")
        XCTAssertEqual(UserDefaults(suiteName: suite)!.object(forKey: "ui.autoCollapseReasoning") as? Bool, true)
        let restored = makeState(suite: suite)
        XCTAssertTrue(restored.autoCollapseReasoning, "persisted across launches")
        XCTAssertFalse(restored.usePrefixCache)
        restored.autoCollapseReasoning = false
        XCTAssertFalse(makeState(suite: suite).autoCollapseReasoning)
        // the live toggle reaches the next request
        s.send("hi")
        for _ in 0..<200 where s.isGenerating || b.requests.isEmpty { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(b.requests.last?.optimizations.usePrefixCache, false)
        XCTAssertTrue(s.loadState.isReady)
        XCTAssertEqual(b.unloads, 0)
    }

    func testMaxContextPersistsPerModelMarksNeedsReloadAndClampsMaxTokens() async throws {
        let suite = "AppStateOffloadTests.ctx.\(UUID().uuidString)"
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let s = makeState(suite: suite)
        XCTAssertEqual(s.maxContext, 131_072, "resident Nano only pays for the context it uses")
        XCTAssertEqual(makeState(memoryGiB: 32).maxContext, 32_768, "streamed Nano reserves its context up front")
        s.maxContext = 32_768
        XCTAssertEqual(s.backendConfiguration.maxContext, 32_768)
        try await loadAndWait(s)
        let b = try XCTUnwrap(created.last)

        s.maxContext = 65_536
        XCTAssertTrue(s.loadState.isReady, "changing context marks stale without unloading")
        XCTAssertTrue(s.needsReload)
        XCTAssertEqual(b.unloads, 0)
        XCTAssertEqual(s.backendConfiguration.maxContext, 65_536)

        s.maxTokens = 49_152
        s.maxContext = 16_384
        XCTAssertEqual(s.maxTokens, 16_384, "lowering maxContext clamps maxTokens")

        await s.unload().value
        s.selectModel(.flash)
        XCTAssertEqual(s.maxContext, 32_768, "Flash keeps its own default maxContext")
        s.maxContext = 65_536

        let reopened = makeState(suite: suite)
        XCTAssertEqual(reopened.selectedModel, .flash)
        XCTAssertEqual(reopened.maxContext, 65_536)
        reopened.selectModel(.nano)
        XCTAssertEqual(reopened.maxContext, 16_384)
    }

    func testContextWindowGoesUpToTheModelsLimitAndSaysWhenMemoryIsShort() throws {
        let suite = "AppStateOffloadTests.ctxmax.\(UUID().uuidString)"
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        XCTAssertEqual(AppState.contextWindowOptions.last, MistralModelConfig().maxPositionEmbeddings)
        let s = makeState(suite: suite)
        XCTAssertTrue(AppState.contextWindowOptions.contains(s.maxContext), "the default is one of the choices")
        s.maxContext = 1_048_576
        XCTAssertEqual(s.backendConfiguration.maxContext, 1_048_576)
        XCTAssertEqual(makeState(suite: suite).maxContext, 1_048_576)

        XCTAssertEqual([8_192, 131_072, 1_048_576, 4_000].map(AppState.contextLabel), ["8k", "128k", "1M", "4000"])
        XCTAssertNil(AppState.contextMemoryWarning(chosen: 65_536, fits: 131_072))
        XCTAssertNil(AppState.contextMemoryWarning(chosen: 131_072, fits: 131_072))
        XCTAssertTrue(try XCTUnwrap(AppState.contextMemoryWarning(chosen: 1_048_576, fits: 131_072)).contains("128k"))
        let memory = AppState.limitNote(.contextFull, maxTokens: 1, contextLimit: 1_048_576, fits: 130_992)
        XCTAssertTrue(try XCTUnwrap(memory).contains("GPU memory"))
        XCTAssertFalse(try XCTUnwrap(memory).contains("larger context"), "a larger window would not help")
    }

    func testSamplingControlsPersistNeverUnloadAndReachRequest() async throws {
        let suite = "AppStateOffloadTests.sampling.\(UUID().uuidString)"
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let s = makeState(suite: suite)
        XCTAssertEqual(s.topP, 0.95, accuracy: 1e-9)
        XCTAssertEqual(s.repetitionPenalty, 1.0, accuracy: 1e-9)
        XCTAssertTrue(s.loopBreaker)
        try await loadAndWait(s)
        let b = try XCTUnwrap(created.last)

        s.temperature = 0.45
        s.topP = 0.85
        s.repetitionPenalty = 1.12
        s.loopBreaker = false
        XCTAssertTrue(s.loadState.isReady)
        XCTAssertFalse(s.needsReload)
        XCTAssertEqual(b.unloads, 0)

        s.send("hi")
        for _ in 0..<200 where s.isGenerating || b.requests.isEmpty { try await Task.sleep(for: .milliseconds(5)) }
        let req = try XCTUnwrap(b.requests.last)
        XCTAssertEqual(req.temperature, 0.45, accuracy: 1e-9)
        XCTAssertEqual(req.topP, 0.85, accuracy: 1e-9)
        XCTAssertEqual(req.repetitionPenalty, 1.12, accuracy: 1e-9)
        XCTAssertFalse(req.loopBreaker)

        let reopened = makeState(suite: suite)
        XCTAssertEqual(reopened.topP, 0.85, accuracy: 1e-9)
        XCTAssertEqual(reopened.repetitionPenalty, 1.12, accuracy: 1e-9)
        XCTAssertFalse(reopened.loopBreaker)
    }

    func testContextWindowUsageTracksDraftStreamingAndActiveLimit() async throws {
        final class ControlledStreamBackend: InferenceBackend, @unchecked Sendable {
            var continuation: AsyncThrowingStream<InferenceEvent, Error>.Continuation?
            func load(_ config: BackendConfiguration) async throws -> BackendInfo {
                BackendInfo(modelName: "nemochonk-nano-oq2e", hasMTP: true, detail: "mock",
                            isDemo: config.demoMode, supportsVision: true)
            }
            func unload() async {}
            func stream(_ request: InferenceRequest) async -> AsyncThrowingStream<InferenceEvent, Error> {
                AsyncThrowingStream { c in self.continuation = c }
            }
        }

        let suite = "AppStateOffloadTests.ctxUsage.\(UUID().uuidString)"
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        defer {
            try? FileManager.default.removeItem(at: dir)
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
        }
        let backend = ControlledStreamBackend()
        let s = AppState(store: ConversationStore(directory: dir), defaults: UserDefaults(suiteName: suite)!,
                         sampleMemory: false) { backend }
        s.nativeDemoMode = false
        s.modelPath = dir.path
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        s.maxContext = 16_384

        // Empty chat starts at 0 used tokens.
        XCTAssertEqual(s.contextUsage.usedTokens, 0)
        XCTAssertEqual(s.contextUsage.conversationTokens, 0)
        XCTAssertEqual(s.contextUsage.draftTokens, 0)
        XCTAssertEqual(s.contextUsage.limitTokens, 16_384)
        XCTAssertTrue(s.contextUsage.isExact)

        // Whitespace alone does not count as a sendable draft; real text updates draftTokens live.
        s.composerText = "   \n  "
        XCTAssertEqual(s.contextUsage.draftTokens, 0)
        s.composerText = "Explain how mixture-of-experts streaming keeps RAM bounded."
        XCTAssertGreaterThan(s.contextUsage.draftTokens, 10)
        XCTAssertEqual(s.contextUsage.usedTokens, s.contextUsage.draftTokens)
        XCTAssertFalse(s.contextUsage.isExact, "unloaded offline count is marked approximate")

        try await loadAndWait(s)
        XCTAssertEqual(s.activeContextLimit, 16_384)
        s.maxContext = 65_536
        XCTAssertTrue(s.needsReload)
        XCTAssertEqual(s.activeContextLimit, 16_384, "active limit reflects loaded KV allocation until reload")
        XCTAssertEqual(s.contextUsage.limitTokens, 16_384)

        // Start streaming turn and emit live telemetry.
        s.sendComposer()
        for _ in 0..<100 where backend.continuation == nil { try await Task.sleep(for: .milliseconds(5)) }
        let cont = try XCTUnwrap(backend.continuation)
        cont.yield(.reasoning("Let me think carefully through every layer and cache tier. "))
        cont.yield(.metrics(TurnMetrics(decodeTokensPerSecond: 50, ttftMilliseconds: 40,
                                        generatedTokens: 45, promptTokens: 120, isEstimate: true)))
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertTrue(s.isGenerating)
        XCTAssertEqual(s.contextUsage.conversationTokens, 165)
        XCTAssertTrue(s.contextUsage.isExact)

        // Finish turn with both reasoning and answer: peak includes reasoning, retained history drops past reasoning.
        cont.yield(.content("Only active experts reside in hot GPU slots."))
        cont.yield(.finished(TurnMetrics(decodeTokensPerSecond: 55, ttftMilliseconds: 40,
                                         generatedTokens: 300, promptTokens: 120, isEstimate: false)))
        cont.finish()
        for _ in 0..<100 where s.isGenerating { try await Task.sleep(for: .milliseconds(5)) }

        let after = s.contextUsage
        XCTAssertEqual(after.lastTurnPeakTokens, 420)
        XCTAssertGreaterThan(after.conversationTokens, 120)
        XCTAssertLessThan(after.conversationTokens, 420)

        // Overflow detection when usage exceeds active limit.
        s.composerText = String(repeating: "context window token overflow check ", count: 2_000)
        XCTAssertTrue(s.contextUsage.isOverflow)
        XCTAssertEqual(s.contextUsage.clampedFraction, 1.0, accuracy: 1e-9)
    }

    func testContextWindowUsageMatchesRealTekkenTokenizerMultimodalChat() throws {
        guard FileManager.default.fileExists(atPath: testNanoModelDirectory + "/tokenizer.json") else {
            throw XCTSkip("real Nano checkpoint not present")
        }
        let cfg = try MistralModelConfig.load(path: testNanoModelDirectory)
        let tok = try TekkenTokenizer(modelDirectory: testNanoModelDirectory)

        func makePNG(w: Int, h: Int) -> Data {
            var rgba = [UInt8](repeating: 200, count: w * h * 4)
            let cs = CGColorSpace(name: CGColorSpace.sRGB)!
            let ctx = CGContext(data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            let cg = ctx.makeImage()!
            let out = NSMutableData()
            let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil)!
            CGImageDestinationAddImage(dest, cg, nil)
            XCTAssertTrue(CGImageDestinationFinalize(dest))
            return out as Data
        }

        let suite = "AppStateOffloadTests.ctxExact.\(UUID().uuidString)"
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        defer {
            try? FileManager.default.removeItem(at: dir)
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
        }
        let store = ConversationStore(directory: dir)
        let s = AppState(store: store, defaults: UserDefaults(suiteName: suite)!, sampleMemory: false) { MockBackend() }
        s.nativeDemoMode = false
        s.modelPath = testNanoModelDirectory
        s.reasoningEffort = .max
        s.systemPrompt = ""

        // 1. Empty chat + unsent draft
        s.composerText = "Write an actor in Swift 6"
        let u1 = s.computeContextUsage(tokenizer: tok, config: cfg)
        XCTAssertTrue(u1.isExact)
        XCTAssertEqual(u1.conversationTokens, 0)
        XCTAssertEqual(u1.usedTokens,
                       tok.encodeChat([.user("Write an actor in Swift 6")], reasoningEffort: .max).count)

        // 2. System prompt + unsent draft
        s.systemPrompt = "Be concise and accurate."
        let u2 = s.computeContextUsage(tokenizer: tok, config: cfg)
        XCTAssertEqual(u2.usedTokens,
                       tok.encodeChat([.system("Be concise and accurate."),
                                       .user("Write an actor in Swift 6")], reasoningEffort: .max).count)

        // 3. Multi-turn multimodal history + unsent multimodal follow-up draft
        let png1 = makePNG(w: 56, h: 28)
        let img1 = ImageInput(data: png1, mimeType: "image/png")
        let savedAtt = try store.saveAttachment(data: png1, mimeType: "image/png", width: 56, height: 28, displayName: "a.png")
        var rec = try store.create()
        rec.append(ChatMessage(role: .user, content: "Describe this strip", attachments: [savedAtt]))
        rec.append(ChatMessage(role: .assistant, content: "It is a gray rectangle.",
                               reasoning: "Checking aspect ratio 2:1, merged grid 1x2.",
                               metrics: TurnMetrics(generatedTokens: 42, promptTokens: 30)))
        try store.save(rec)

        let s2 = AppState(store: store, defaults: UserDefaults(suiteName: suite)!, sampleMemory: false) { MockBackend() }
        s2.nativeDemoMode = false
        s2.modelPath = testNanoModelDirectory
        s2.reasoningEffort = .high
        s2.systemPrompt = "Be concise and accurate."
        let png2 = makePNG(w: 56, h: 56)
        let img2 = ImageInput(data: png2, mimeType: "image/png")
        XCTAssertTrue(s2.addPendingImage(data: png2, mimeType: "image/png", displayName: "b.png"))
        s2.composerText = "Now compare with the square image."

        let u3 = s2.computeContextUsage(tokenizer: tok, config: cfg)
        let expectedHistory = try tok.encodeMultimodalChat(
            [.system("Be concise and accurate."),
             .user("Describe this strip", images: [img1]),
             .assistant("It is a gray rectangle.")],
            config: cfg, reasoningEffort: .high
        ).tokens.count
        let expectedWithDraft = try tok.encodeMultimodalChat(
            [.system("Be concise and accurate."),
             .user("Describe this strip", images: [img1]),
             .assistant("It is a gray rectangle."),
             .user("Now compare with the square image.", images: [img2])],
            config: cfg, reasoningEffort: .high
        ).tokens.count

        XCTAssertTrue(u3.isExact)
        XCTAssertEqual(u3.conversationTokens, expectedHistory)
        XCTAssertEqual(u3.usedTokens, expectedWithDraft)
        XCTAssertEqual(u3.lastTurnPeakTokens, 72)
    }

    func testDiskSessionCacheDefaultsPersistenceClampingAndLiveUpdate() async throws {
        let suite = "AppStateOffloadTests.diskCache.\(UUID().uuidString)"
        let storeDir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        let cacheDir = FileManager.default.temporaryDirectory.appendingPathComponent(suite + ".cache", isDirectory: true)
        defer {
            try? FileManager.default.removeItem(at: storeDir)
            try? FileManager.default.removeItem(at: cacheDir)
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
        }

        func make() -> AppState {
            let s = AppState(store: ConversationStore(directory: storeDir),
                             defaults: UserDefaults(suiteName: suite)!,
                             sampleMemory: false,
                             diskSessionCacheDirectory: cacheDir) { [unowned self] in
                let b = MockBackend(); self.created.append(b); return b
            }
            s.nativeDemoMode = true
            return s
        }

        let s = make()
        XCTAssertFalse(s.diskSessionCacheEnabled, "disk session cache defaults off for privacy")
        XCTAssertEqual(s.diskSessionCacheGB, 8, accuracy: 1e-9)
        XCTAssertFalse(s.backendConfiguration.diskSessionCacheEnabled)
        XCTAssertEqual(s.backendConfiguration.diskSessionCacheMaxBytes, 8 * 1_073_741_824)

        try await loadAndWait(s)
        let b = try XCTUnwrap(created.last)

        s.diskSessionCacheEnabled = true
        s.diskSessionCacheGB = 64 // clamped to 32 GB
        XCTAssertEqual(s.diskSessionCacheGB, 32, accuracy: 1e-9)
        XCTAssertEqual(s.backendConfiguration.diskSessionCacheMaxBytes, 32 * 1_073_741_824)
        XCTAssertTrue(s.loadState.isReady, "disk cache toggle must not unload model")
        XCTAssertFalse(s.needsReload, "disk cache toggle applies live without reload")
        XCTAssertEqual(b.unloads, 0)

        s.diskSessionCacheGB = 0.5 // clamped to 2 GB
        XCTAssertEqual(s.diskSessionCacheGB, 2, accuracy: 1e-9)
        XCTAssertFalse(s.needsReload)

        s.diskSessionCacheGB = 12
        let reopened = make()
        XCTAssertTrue(reopened.diskSessionCacheEnabled)
        XCTAssertEqual(reopened.diskSessionCacheGB, 12, accuracy: 1e-9)
        XCTAssertTrue(reopened.backendConfiguration.diskSessionCacheEnabled)
        XCTAssertEqual(reopened.backendConfiguration.diskSessionCacheMaxBytes, 12 * 1_073_741_824)

        reopened.diskSessionCacheEnabled = false
        XCTAssertFalse(make().diskSessionCacheEnabled)
    }

    func testClearDiskSessionCacheEmptiesDirectoryAndResetsCounters() async throws {
        let suite = "AppStateOffloadTests.diskClear.\(UUID().uuidString)"
        let storeDir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        let cacheDir = FileManager.default.temporaryDirectory.appendingPathComponent(suite + ".cache", isDirectory: true)
        defer {
            try? FileManager.default.removeItem(at: storeDir)
            try? FileManager.default.removeItem(at: cacheDir)
            UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
        }

        let payload = Data(repeating: 0xAB, count: 4096)
        try FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        let entryFile = cacheDir.appendingPathComponent("entry1.m5session")
        try payload.write(to: entryFile)
        let manifest = """
        {"version":1,"clock":1,"entries":[{"id":"entry1","checksum":1,"kind":"session","tokenCount":16,"mtpAligned":false,"mediaSpans":[],"prefixDigest":42,"byteCount":\(payload.count),"lastUsed":1}]}
        """
        try Data(manifest.utf8).write(to: cacheDir.appendingPathComponent("manifest.json"))

        let s = AppState(store: ConversationStore(directory: storeDir),
                         defaults: UserDefaults(suiteName: suite)!,
                         sampleMemory: false,
                         diskSessionCacheDirectory: cacheDir) { MockBackend() }
        XCTAssertEqual(s.diskSessionCacheEntries, 1)
        XCTAssertEqual(s.diskSessionCacheBytes, payload.count)

        await s.clearDiskSessionCache().value
        XCTAssertEqual(s.diskSessionCacheEntries, 0)
        XCTAssertEqual(s.diskSessionCacheBytes, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: entryFile.path))
        XCTAssertEqual(DiskSessionStore.currentUsage(directory: cacheDir).entries, 0)
        XCTAssertEqual(DiskSessionStore.currentUsage(directory: cacheDir).bytes, 0)
    }

    func testMetricsMapsPrefixCacheSourceAndTurnMetricsDecodesLegacyJSON() throws {
        var t = TelemetrySnapshot()
        t.promptTokens = 100
        t.cachedPrefixTokens = 64
        t.prefixCacheSource = "disk"
        let disk = NativeMetalInferenceClient.metrics(t, final: true)
        XCTAssertEqual(disk.prefixCacheSource, "disk")
        XCTAssertEqual(try JSONDecoder().decode(TurnMetrics.self, from: JSONEncoder().encode(disk)), disk)

        t.prefixCacheSource = ""
        let cold = NativeMetalInferenceClient.metrics(t, final: true)
        XCTAssertNil(cold.prefixCacheSource)

        let legacy = #"{"decodeTokensPerSecond":10,"ttftMilliseconds":5,"tokensPerRound":1,"generatedTokens":4,"promptTokens":8,"isEstimate":false}"#
        let decoded = try JSONDecoder().decode(TurnMetrics.self, from: Data(legacy.utf8))
        XCTAssertNil(decoded.prefixCacheSource)
    }
}
