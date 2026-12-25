import Foundation
import ChatporteurCore
import XCTest
@testable import ChatporteurAppCore

@MainActor
final class NVMeStreamingAppTests: XCTestCase {
    var created: [MockBackend] = []
    var tmp: String = ""

    override func setUp() async throws {
        tmp = NSTemporaryDirectory() + "mfapp-nvme-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: tmp, withIntermediateDirectories: true)
    }

    override func tearDown() async throws { try? FileManager.default.removeItem(atPath: tmp) }

    func makeState() -> AppState {
        let suite = "NVMeStreamingAppTests.\(UUID().uuidString)"
        let s = AppState(store: ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv")),
                         defaults: UserDefaults(suiteName: suite)!, sampleMemory: false) { [unowned self] in
            let b = MockBackend(); self.created.append(b); return b
        }
        s.nativeDemoMode = false
        s.modelPath = tmp + "/model"
        s.packedExpertsPath = tmp + "/packed"
        return s
    }

    /// Tiny synthetic checkpoint (`model.safetensors` + `config.json`) with 3 MoE layers.
    func writeModel() throws -> MistralModelConfig {
        let cfg = MistralModelConfig.synthetic(pattern: "M-M*EME*E", hidden: 256, vocab: 512, experts: 64, topK: 4)
        let store = try SyntheticCheckpoint.build(config: cfg, context: try MetalContext.shared(), seed: 3)
        try FileManager.default.createDirectory(atPath: tmp + "/model", withIntermediateDirectories: true)
        try store.writeSafetensors(path: tmp + "/model/model.safetensors", dataStartModulo: 1)
        try JSONEncoder().encode(cfg).write(to: URL(fileURLWithPath: tmp + "/model/config.json"))
        return cfg
    }

    func loadAndWait(_ s: AppState) async throws {
        s.load()
        for _ in 0..<400 where !s.loadState.isReady { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(s.loadState.isReady, "\(s.loadState)")
    }

    func testCancelReachesARealLoad() async throws {
        _ = try writeModel()
        let client = NativeMetalInferenceClient(), config = BackendConfiguration(modelPath: tmp + "/model")
        let load = Task { () async throws -> Void in
            withUnsafeCurrentTask { $0?.cancel() }
            _ = try await client.load(config)
        }
        do { try await load.value; XCTFail("the load finished") } catch { XCTAssertTrue(error is CancellationError, "\(error)") }
        let engine = await client.loadedEngine()
        XCTAssertNil(engine)
        _ = try await client.load(config)   // the same files still load afterwards
        await client.unload()
    }

    func testCancelButtonStopsTheLoadAndAllowsAnother() async throws {
        final class SlowBackend: InferenceBackend, @unchecked Sendable {
            func load(_ config: BackendConfiguration) async throws -> BackendInfo {
                try await Task.sleep(for: .seconds(60))
                return BackendInfo(modelName: "slow", hasMTP: false, detail: "", isDemo: false)
            }
            func unload() async {}
            func stream(_ request: InferenceRequest) async -> AsyncThrowingStream<InferenceEvent, Error> { .init { $0.finish() } }
        }
        let suite = "NVMeStreamingAppTests.\(UUID().uuidString)"
        let s = AppState(store: ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv")),
                         defaults: UserDefaults(suiteName: suite)!, sampleMemory: false) { SlowBackend() }
        s.nativeDemoMode = true
        s.cancelLoad()
        XCTAssertEqual(s.loadState, .idle, "nothing to cancel")
        for _ in 0..<2 {
            s.load()
            XCTAssertFalse(s.isCancellingLoad)
            try await Task.sleep(for: .milliseconds(20))
            s.cancelLoad()
            XCTAssertEqual(s.loadState, .loading("Cancelling…"), "the button answers at once")
            for _ in 0..<400 where s.loadState != .idle { try await Task.sleep(for: .milliseconds(5)) }
            XCTAssertEqual(s.loadState, .idle)
            XCTAssertNil(s.errorBanner)
        }
    }

    func testToggleStreamingOffloadsActiveModel() async throws {
        let s = makeState()
        s.nativeDemoMode = true
        try await loadAndWait(s)
        let b = try XCTUnwrap(created.last)
        s.useNVMeStreaming = true
        XCTAssertEqual(s.loadState, .idle)
        XCTAssertNil(s.loadedConfiguration)
        await s.unload().value
        XCTAssertEqual(b.unloads, 1)
        XCTAssertTrue(s.isStreamingActive)
        s.useNVMeStreaming = false
        XCTAssertFalse(s.isStreamingActive, "resident mode hides the NVMe HUD tiles")
    }

    func testBackendConfigurationPassesPackedOnlyWhenStreamingAndPacked() throws {
        let s = makeState()
        s.ramBudgetGB = 18
        XCTAssertNil(s.backendConfiguration.packedExpertsPath)
        XCTAssertNil(s.backendConfiguration.ramBudgetGB)
        s.useNVMeStreaming = true
        XCTAssertNil(s.backendConfiguration.packedExpertsPath, "no manifest yet")
        XCTAssertNotNil(s.nvmeLoadBlocker)
        try PackedManifest(layers: [:]).save(directory: tmp + "/packed")
        XCTAssertNil(s.backendConfiguration.packedExpertsPath, "a cancelled repack is not a pack")
        XCTAssertFalse(s.nvmeStreamingReady)
        XCTAssertNotNil(s.nvmeLoadBlocker)
        try writeStubPack(to: tmp + "/packed")
        XCTAssertEqual(s.backendConfiguration.packedExpertsPath, tmp + "/packed")
        XCTAssertEqual(s.backendConfiguration.ramBudgetGB, 18)
        XCTAssertNil(s.nvmeLoadBlocker)
        s.useNVMeStreaming = false
        XCTAssertNil(s.backendConfiguration.packedExpertsPath)
        XCTAssertNil(s.backendConfiguration.ramBudgetGB)
    }

    func testLoadWithoutPackedExpertsShowsGuidance() async throws {
        let s = makeState()
        s.useNVMeStreaming = true
        s.load()
        guard case .failed(let msg) = s.loadState else { return XCTFail("\(s.loadState)") }
        XCTAssertTrue(msg.contains("Pack Experts"))
        XCTAssertTrue(created.isEmpty, "no backend is created")
    }

    func testDefaultPackedDirectoryIsApplicationSupport() {
        let s = makeState()
        s.packedExpertsPath = ""
        XCTAssertEqual(s.resolvedPackedExpertsPath, AppStoragePaths.root.appendingPathComponent("packed/model").path)
    }

    /// The app must not approve a budget the engine rejects: both plan `sharedColdSlots` staging slots for oQh2 packs.
    func testOqh2BudgetCheckMatchesEnginePlan() throws {
        let cfg = try writeModel()
        let dir = tmp + "/packed"
        var m = try PackedExperts.packCheckpoint(modelDirectory: tmp + "/model", to: dir)
        for k in m.layers.keys { m.layers[k]!.mode = "oqh2" }
        try m.save(directory: dir)
        let nonStreamed = try PackedExperts.nonStreamedBytes(in: tmp + "/model", streamedLayers: m.layerIndices)
        let headroom = PackedExperts.headroomBytes(forKVCacheBytes: cfg.kvCacheBytes(maxContext: 512, includeMTP: cfg.mtp != nil, maxRows: 32),
                                                   chunkBytes: cfg.streamedChunkBytes)
        let records = m.layers.values.map(\.recordBytes)
        let minimum = nonStreamed + headroom + PackedExperts.sharedColdSlots(config: cfg) * records.max()! + 16 * records.reduce(0, +)
        for (bytes, fits) in [(minimum, true), (minimum - 1, false)] {
            let gib = Double(bytes) / 1_073_741_824
            let st = AppState.probePackedCache(modelPath: tmp + "/model", directory: dir, ramBudgetGB: gib, scope: .all, maxContext: 512)
            XCTAssertEqual(st.budgetFeasible, fits)
        }
    }

    func testPackStatusProbeAndSafeDelete() async throws {
        let cfg = try writeModel()
        let s = makeState()
        s.useNVMeStreaming = true
        s.nvmePackScope = .half
        await s.refreshPackedCacheStatus().value
        var st = try XCTUnwrap(s.packedCacheStatus)
        XCTAssertEqual(st.totalMoELayerCount, 3)
        XCTAssertEqual(st.packedLayerCount, 0)
        XCTAssertGreaterThan(st.estimatedFullBytes, 0)
        XCTAssertGreaterThan(st.freeDiskBytes, 0)
        XCTAssertGreaterThanOrEqual(st.suggestedHotSlots, 16)
        XCTAssertGreaterThan(st.estimatedFootprintBytes, Int64(PackedExperts.defaultHeadroomBytes))

        let task = try XCTUnwrap(s.startPackingExperts())
        XCTAssertTrue(s.isPacking)
        XCTAssertNotNil(s.nvmeLoadBlocker)
        await task.value
        XCTAssertEqual(s.packState, .idle)
        st = try XCTUnwrap(s.packedCacheStatus)
        XCTAssertEqual(st.packedLayerCount, 2, "half of 3 MoE layers")
        XCTAssertEqual(st.packedBytes, st.estimatedFullBytes / 3 * 2)
        XCTAssertEqual(st.directory, tmp + "/packed")
        XCTAssertLessThanOrEqual(st.suggestedHotSlots, cfg.nRoutedExperts)
        XCTAssertTrue(s.nvmeStreamingReady)
        XCTAssertNil(s.nvmeLoadBlocker)
        try await loadAndWait(s)
        XCTAssertEqual(s.loadedConfiguration?.packedExpertsPath, tmp + "/packed")

        // a foreign file in the cache folder and the model checkpoint must survive deletion
        try Data("keep".utf8).write(to: URL(fileURLWithPath: tmp + "/packed/notes.txt"))
        try Data("keep".utf8).write(to: URL(fileURLWithPath: tmp + "/packed/layer_99.bin"))
        let alias = URL(fileURLWithPath: tmp + "/packed-alias")
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: URL(fileURLWithPath: tmp + "/packed"))
        s.packedExpertsPath = alias.path
        await s.deletePackedCache().value
        XCTAssertEqual(s.loadState, .idle, "a model streaming from the deleted cache is unloaded")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: tmp + "/packed").sorted(), ["layer_99.bin", "notes.txt"])
        XCTAssertTrue(FileManager.default.fileExists(atPath: tmp + "/model/model.safetensors"))
        XCTAssertTrue(FileManager.default.fileExists(atPath: tmp + "/model/config.json"))
        XCTAssertEqual(s.packedCacheStatus?.packedLayerCount, 0)
        XCTAssertNil(s.backendConfiguration.packedExpertsPath)
    }

    func testCancelPackingReturnsToIdle() async throws {
        _ = try writeModel()
        let s = makeState()
        s.nvmePackScope = .all
        let task = try XCTUnwrap(s.startPackingExperts())
        s.cancelPackingExperts()
        await task.value
        XCTAssertEqual(s.packState, .idle)
        let files = (try? FileManager.default.contentsOfDirectory(atPath: tmp + "/packed")) ?? []
        XCTAssertFalse(files.contains { $0.hasSuffix(".tmp") })
    }

    func testPackFailureIsReported() async throws {
        let s = makeState()   // no checkpoint on disk
        XCTAssertNil(s.startPackingExperts())
        guard case .failed = s.packState else { return XCTFail("\(s.packState)") }
    }

    func testDeletePackedCacheFailsClosedForMissingModel() async throws {
        let s = makeState()
        let cache = URL(fileURLWithPath: tmp + "/packed")
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        try Data("preserve".utf8).write(to: cache.appendingPathComponent("layer_0.bin"))
        await s.deletePackedCache().value
        XCTAssertEqual(try Data(contentsOf: cache.appendingPathComponent("layer_0.bin")), Data("preserve".utf8))
        XCTAssertNotNil(s.errorBanner)
    }

    func testDeletePackedCacheProtectsEmbeddedFlashWhenDetectionFails() async throws {
        let s = makeState()
        let model = URL(fileURLWithPath: tmp + "/model")
        try FileManager.default.createDirectory(at: model.appendingPathComponent("packed_experts"), withIntermediateDirectories: true)
        try Data("preserve".utf8).write(to: model.appendingPathComponent("packed_experts/layer_0.bin"))
        // A malformed/incomplete source makes MoE detection fail. The embedded
        // pack may still be the only copy of the experts, so deletion must stop.
        s.modelPath = model.path
        s.packedExpertsPath = model.appendingPathComponent("packed_experts").path
        await s.deletePackedCache().value
        XCTAssertEqual(try Data(contentsOf: model.appendingPathComponent("packed_experts/layer_0.bin")), Data("preserve".utf8))
        XCTAssertNotNil(s.errorBanner)
    }

    func testScopeLayers() {
        let all = Array(0..<28)
        XCTAssertEqual(NVMePackScope.quick4.layers(from: all).count, 4)
        XCTAssertEqual(NVMePackScope.half.layers(from: all).count, 14)
        XCTAssertEqual(NVMePackScope.all.layers(from: all).count, 28)
        XCTAssertEqual(NVMePackScope.all.label(totalLayers: 28), "All 28")
        XCTAssertEqual(NVMePackScope.half.label(totalLayers: 28), "14 layers")
    }

    func testStreamingSettingsPersist() {
        let suite = "NVMeStreamingAppTests.persist.\(UUID().uuidString)"
        let d = UserDefaults(suiteName: suite)!
        let store = ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv"))
        let a = AppState(store: store, defaults: d, sampleMemory: false)
        a.useNVMeStreaming = true
        a.nvmePackScope = .all
        a.ramBudgetGB = 20
        let b = AppState(store: store, defaults: d, sampleMemory: false)
        XCTAssertTrue(b.useNVMeStreaming)
        XCTAssertEqual(b.nvmePackScope, .all)
        XCTAssertEqual(b.ramBudgetGB, 20)
    }

    func testNativeStreamingStatsArePerLayer() {
        var t = TelemetrySnapshot()
        var c = CacheMetrics()
        c.hits = 30; c.misses = 10; c.slots = 4 * 128
        t.expertCache = c
        t.streamedBytes = 4_000_000
        t.streamedGBps = 2
        let s = NativeMetalInferenceClient.streaming(t, totalExperts: 512, layers: 4, coldSlots: 80)
        XCTAssertEqual(s?.hotSlots, 128)
        XCTAssertEqual(s?.layers, 4)
        XCTAssertEqual(s?.hitRate ?? 0, 0.75, accuracy: 1e-9)
        XCTAssertEqual(s?.ioMs ?? 0, 2, accuracy: 1e-9)
    }

    private func wait(for semaphore: DispatchSemaphore) async {
        await withCheckedContinuation { c in DispatchQueue.global().async { semaphore.wait(); c.resume() } }
    }

    /// Load with a custom folder, save, change settings while a reply is running, clear the cache and switch it off.
    func testDiskSessionCacheFollowsTheAppsFolderAndNeverBlocksIt() async throws {
        _ = try writeModel()
        let cache = URL(fileURLWithPath: tmp + "/sessions", isDirectory: true)
        let suite = "NVMeStreamingAppTests.\(UUID().uuidString)"
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let backend = NativeMetalInferenceClient()
        let s = AppState(store: ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv")),
                         defaults: UserDefaults(suiteName: suite)!, sampleMemory: false,
                         diskSessionCacheDirectory: cache) { backend }
        s.nativeDemoMode = false
        s.modelPath = tmp + "/model"
        s.diskSessionCacheEnabled = true
        try await loadAndWait(s)
        let loaded = await backend.loadedEngine()
        let engine = try XCTUnwrap(loaded).engine
        var o = GenerationOptions(maxTokens: 2)
        o.stopOnEOS = false
        let options = o
        for first in [10, 60] { _ = try engine.generateTokens(prompt: Array(first..<(first + 20)), options: options) }
        // The save finishes in the background. No turn or click asks for a refresh.
        for _ in 0..<400 where s.diskSessionCacheEntries == 0 { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(s.diskSessionCacheEntries, 1)
        func files() throws -> [String] {
            try FileManager.default.contentsOfDirectory(atPath: cache.path).filter { $0.hasSuffix(".m5state") }
        }
        XCTAssertEqual(try files().count, 1)

        let busy = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0), done = DispatchSemaphore(value: 0)
        Thread.detachNewThread {
            var waited = false
            _ = try? engine.generateTokens(prompt: Array(100..<120), options: options) { _ in
                if !waited { waited = true; busy.signal(); release.wait() }
            }
            done.signal()
        }
        await wait(for: busy)
        let start = ContinuousClock.now
        for gb in 3...30 { s.diskSessionCacheGB = Double(gb) }
        XCTAssertLessThan(ContinuousClock.now - start, .milliseconds(200))
        await s.diskCacheWork?.value
        XCTAssertEqual(engine.hotSessionStats.diskMaxBytes, 30 * 1_073_741_824, "applied while the reply is still running")
        // The running reply displaced the second chat, which was saved too.
        XCTAssertEqual(s.diskSessionCacheEntries, 2)
        s.diskSessionCacheEnabled = false
        await s.diskCacheWork?.value
        XCTAssertFalse(engine.hotSessionStats.diskEnabled)
        XCTAssertEqual(s.diskSessionCacheEntries, 0, "switching it off deletes the files")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: cache.path), ["manifest.json"])
        release.signal()
        await wait(for: done)
        XCTAssertEqual(try files(), [])
        await s.unload().value
    }

    /// The slider shows and sets the limit of the folder, which `serve` can change too.
    func testDiskLimitIsTheFoldersLimit() async throws {
        _ = try writeModel()
        let cache = URL(fileURLWithPath: tmp + "/sessions", isDirectory: true), gib = 1_073_741_824
        let suite = "NVMeStreamingAppTests.\(UUID().uuidString)"
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let backend = NativeMetalInferenceClient()
        func makeState() -> AppState {
            let s = AppState(store: ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv")),
                             defaults: UserDefaults(suiteName: suite)!, sampleMemory: false,
                             diskSessionCacheDirectory: cache) { backend }
            s.nativeDemoMode = false
            s.modelPath = tmp + "/model"
            return s
        }
        // A folder without a limit gets the app's.
        let s = makeState()
        s.diskSessionCacheGB = 6
        await s.diskCacheWork?.value
        s.diskSessionCacheEnabled = true
        try await loadAndWait(s)
        await s.diskCacheWork?.value
        XCTAssertEqual(DiskSessionStore.sharedLimit(in: cache), 6 * gib)

        let serve = DiskSessionStore(directory: cache, maxBytes: 8 * gib, keepsSharedLimit: true)
        XCTAssertEqual(serve.maxBytes, 6 * gib)
        for other in [20.0, 64, 0.5] {   // also outside the slider's range
            serve.setMaxBytes(Int(other * Double(gib)))
            serve.flush()
            s.refreshDiskSessionCacheUsage()
            XCTAssertEqual(s.diskSessionCacheGB, other)
            await s.diskCacheWork?.value
            XCTAssertEqual(serve.maxBytes, Int(other * Double(gib)), "showing a limit doesn't change it")
        }
        s.diskSessionCacheGB = 5
        XCTAssertEqual(s.diskSessionCacheGB, 5)
        s.refreshDiskSessionCacheUsage()
        XCTAssertEqual(s.diskSessionCacheGB, 5, "a change on its way is not taken back")
        await s.diskCacheWork?.value
        XCTAssertEqual(serve.maxBytes, 5 * gib)
        await s.unload().value

        // Without a model, with the cache off, and at the next launch.
        s.diskSessionCacheGB = 9
        await s.diskCacheWork?.value
        XCTAssertEqual(serve.maxBytes, 9 * gib)
        s.diskSessionCacheEnabled = false
        await s.diskCacheWork?.value
        XCTAssertEqual(serve.maxBytes, 9 * gib)
        serve.setMaxBytes(12 * gib)
        serve.flush()
        XCTAssertEqual(makeState().diskSessionCacheGB, 12)
    }

    /// Deleting a chat deletes its sessions, with a model loaded or not, and a launch cleans up after an early quit.
    func testDeletingAChatDeletesItsSavedSessions() async throws {
        _ = try writeModel()
        let cache = URL(fileURLWithPath: tmp + "/sessions", isDirectory: true)
        let suite = "NVMeStreamingAppTests.\(UUID().uuidString)"
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let conversations = ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv"))
        let chats = try (0..<4).map { try conversations.create(title: "chat \($0)").id }
        let backend = NativeMetalInferenceClient()
        func makeState() -> AppState {
            let s = AppState(store: conversations, defaults: UserDefaults(suiteName: suite)!, sampleMemory: false,
                             diskSessionCacheDirectory: cache) { backend }
            s.nativeDemoMode = false
            s.modelPath = tmp + "/model"
            return s
        }
        let s = makeState()
        s.diskSessionCacheEnabled = true
        try await loadAndWait(s)
        let loaded = await backend.loadedEngine()
        let engine = try XCTUnwrap(loaded).engine
        for (i, owner) in (chats.map(\.uuidString) + [nil]).enumerated() {
            var o = GenerationOptions(maxTokens: 2)
            o.stopOnEOS = false
            o.sessionOwner = owner
            _ = try engine.generateTokens(prompt: Array((10 + 40 * i)..<(30 + 40 * i)), options: o)
        }
        func waitForEntries(_ n: Int) async throws {
            for _ in 0..<400 where s.diskSessionCacheEntries != n { try await Task.sleep(for: .milliseconds(5)) }
            XCTAssertEqual(s.diskSessionCacheEntries, n)
        }
        try await waitForEntries(4)
        s.delete(chats[0])
        await s.diskCacheWork?.value
        XCTAssertEqual(s.diskSessionCacheEntries, 3)
        await s.unload().value
        s.delete(chats[1])
        await s.diskCacheWork?.value
        XCTAssertEqual(s.diskSessionCacheEntries, 2)

        // The chat is gone, but its sessions are not: the app quit in between.
        try conversations.delete(id: chats[2])
        let relaunched = makeState()
        relaunched.pruneDiskSessionCache()
        await relaunched.diskCacheWork?.value
        XCTAssertEqual(relaunched.diskSessionCacheEntries, 1)
        XCTAssertEqual(relaunched.conversations.map(\.id), [chats[3]])
    }

    /// Files can exist while the cache is off, from `serve` for example. The app still shows them and offers to clear them.
    func testDiskSessionUsageStaysVisibleWhileTheCacheIsOff() async throws {
        _ = try writeModel()
        let cache = URL(fileURLWithPath: tmp + "/sessions", isDirectory: true)
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        try Data(count: 4096).write(to: cache.appendingPathComponent("old.m5session"))
        let suite = "NVMeStreamingAppTests.\(UUID().uuidString)"
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let s = AppState(store: ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv")),
                         defaults: UserDefaults(suiteName: suite)!,
                         sampleMemory: false, diskSessionCacheDirectory: cache)
        s.nativeDemoMode = false
        s.modelPath = tmp + "/model"
        try await loadAndWait(s)
        XCTAssertFalse(s.diskSessionCacheEnabled)
        s.refreshDiskSessionCacheUsage()
        XCTAssertEqual(s.diskSessionCacheEntries, 1)
        XCTAssertEqual(s.diskSessionCacheBytes, 4096)
        await s.clearDiskSessionCache().value
        XCTAssertEqual(s.diskSessionCacheBytes, 0)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: cache.path), ["manifest.json"])
        await s.unload().value
    }

    /// A failed load clears its memory before it ends. A load started meanwhile must stay cancellable.
    @MainActor
    func testALoadStartedWhileAFailedOneEndsCanBeCancelled() async throws {
        final class FailingBackend: InferenceBackend, @unchecked Sendable {
            let fails: Bool
            init(fails: Bool) { self.fails = fails }
            func load(_ config: BackendConfiguration) async throws -> BackendInfo {
                if fails { throw ScriptedError() }
                try await Task.sleep(for: .seconds(60))
                throw ScriptedError()
            }
            func unload() async { if fails { try? await Task.sleep(for: .milliseconds(100)) } }
            func stream(_ request: InferenceRequest) async -> AsyncThrowingStream<InferenceEvent, Error> { .init { $0.finish() } }
        }
        var created = 0
        let s = AppState(store: ConversationStore(directory: URL(fileURLWithPath: tmp + "/conv")),
                         defaults: UserDefaults(suiteName: "NVMeStreamingAppTests.\(UUID().uuidString)")!, sampleMemory: false) {
            created += 1
            return FailingBackend(fails: created == 1)
        }
        s.nativeDemoMode = true
        s.load()
        for _ in 0..<500 { if case .failed = s.loadState { break }; try await Task.sleep(for: .milliseconds(1)) }
        guard case .failed = s.loadState else { return XCTFail("the first load fails") }
        s.load()
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertTrue(s.loadState.isLoading)
        s.cancelLoad()
        for _ in 0..<500 where s.loadState != .idle { try await Task.sleep(for: .milliseconds(2)) }
        XCTAssertEqual(s.loadState, .idle)
    }
}
