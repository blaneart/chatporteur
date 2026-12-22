import Foundation
import ChatporteurCore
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

    func makeState(suite: String = "AppStateOffloadTests.\(UUID().uuidString)") -> AppState {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        let s = AppState(store: ConversationStore(directory: dir), defaults: UserDefaults(suiteName: suite)!,
                         sampleMemory: false) { [unowned self] in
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
        try Data(#"{"version":1,"layers":{}}"#.utf8).write(to: URL(fileURLWithPath: tmp + "/manifest.json"))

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
        XCTAssertEqual(s.maxContext, 32_768)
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
}
