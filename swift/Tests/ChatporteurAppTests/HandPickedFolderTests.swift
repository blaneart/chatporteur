import Foundation
import XCTest
@testable import ChatporteurAppCore
@testable import ChatporteurCore

/// Model folders set with Browse or the path field, which both write `modelPath`.
@MainActor
final class HandPickedFolderTests: XCTestCase {
    private var suite = ""
    private var dir = URL(fileURLWithPath: "/")
    private var defaults: UserDefaults { UserDefaults(suiteName: suite)! }
    private var model: String { dir.appendingPathComponent("model").path }

    override func setUp() async throws {
        suite = "HandPickedFolderTests.\(UUID().uuidString)"
        dir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        try FileManager.default.createDirectory(atPath: model, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: dir)
        defaults.removePersistentDomain(forName: suite)
    }

    private func makeState(gpuSafeBudgetGiB: Double = 40) -> AppState {
        AppState(store: ConversationStore(directory: dir.appendingPathComponent("chats")), defaults: defaults,
                 sampleMemory: false, downloads: ModelDownloads(root: dir.appendingPathComponent("downloads")),
                 systemMemoryGiB: 48, gpuSafeBudgetGiB: gpuSafeBudgetGiB,
                 diskSessionCacheDirectory: dir.appendingPathComponent("sessions"),
                 packedRoot: dir) { NativeMetalInferenceClient() }
    }

    /// A small checkpoint with its experts packed inside the folder. Without `keepingExperts`, the pack has the only
    /// copy, as in Flash's folder.
    private func writeModel(keepingExperts: Bool) throws {
        let cfg = MistralModelConfig.synthetic(pattern: "M-M*EME*E", hidden: 256, vocab: 512, experts: 64, topK: 4)
        let store = try SyntheticCheckpoint.build(config: cfg, context: try MetalContext.shared(), seed: 3)
        let weights = model + "/model.safetensors"
        try store.writeSafetensors(path: weights)
        try JSONEncoder().encode(cfg).write(to: URL(fileURLWithPath: model + "/config.json"))
        let manifest = try PackedExperts.packCheckpoint(modelDirectory: model, to: model + "/packed_experts")
        guard !keepingExperts else { return }
        let packed = PackedExperts.streamedTensorNames(manifest)
        let trunk = store.entries.filter { !packed.contains($0.key) }.sorted { $0.key < $1.key }
        XCTAssertLessThan(trunk.count, store.entries.count)
        try FileManager.default.removeItem(atPath: weights)
        try SafetensorsWriter.write(trunk.map { name, e in
            .init(name: "language_model." + name, dtype: e.dtype, shape: e.shape,
                  data: Data(bytes: e.buffer.contents(), count: e.shape.reduce(1, *) * e.dtype.byteSize))
        }, to: weights)
    }

    private func load(_ s: AppState, timeout: Duration = .seconds(20)) async throws {
        s.load()
        let deadline = ContinuousClock.now + timeout
        while s.loadState.isLoading, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(10)) }
    }

    func testAFolderThatNeedsStreamingGetsTheDownloadersSettings() async throws {
        try writeModel(keepingExperts: false)
        let s = makeState()
        s.selectModel(.flash)
        s.packedExpertsPath = dir.appendingPathComponent("elsewhere").path
        XCTAssertFalse(s.useNVMeStreaming)
        s.modelPath = model
        XCTAssertTrue(s.useNVMeStreaming)
        XCTAssertEqual(s.ramBudgetGB, 32)
        XCTAssertEqual(s.backendConfiguration.packedExpertsPath, model + "/packed_experts")
        XCTAssertNil(s.nvmeLoadBlocker)
        try await load(s)
        XCTAssertTrue(s.loadState.isReady, "\(s.loadState)")
        XCTAssertNil(s.errorBanner)
        await s.unload().value

        // The next launch keeps what the user changes afterwards.
        s.ramBudgetGB = 20
        let next = makeState()
        XCTAssertEqual(next.modelPath, model)
        XCTAssertTrue(next.useNVMeStreaming)
        XCTAssertEqual(next.ramBudgetGB, 20)
    }

    func testTheBudgetStaysWithinWhatTheGPUCanUse() throws {
        try writeModel(keepingExperts: false)
        let s = makeState(gpuSafeBudgetGiB: 18)
        s.modelPath = model
        XCTAssertTrue(s.useNVMeStreaming)
        XCTAssertEqual(s.ramBudgetGB, 18)
    }

    /// Earlier versions saved such a folder with streaming off.
    func testChoosingTheSameFolderAgainTurnsStreamingOn() throws {
        try writeModel(keepingExperts: false)
        let s = makeState()
        s.modelPath = model
        s.useNVMeStreaming = false
        s.modelPath = model
        XCTAssertTrue(s.useNVMeStreaming)
        s.ramBudgetGB = 20
        s.modelPath = model
        XCTAssertEqual(s.ramBudgetGB, 20, "nothing was wrong, so nothing changes")
    }

    func testAFolderThatAlsoRunsWithoutStreamingKeepsTheUsersSettings() throws {
        try writeModel(keepingExperts: true)
        let custom = dir.appendingPathComponent("elsewhere").path
        for streaming in [false, true] {
            let s = makeState()
            s.modelPath = ""
            s.useNVMeStreaming = streaming
            s.ramBudgetGB = 14
            s.packedExpertsPath = custom
            s.modelPath = model
            XCTAssertEqual(s.useNVMeStreaming, streaming)
            XCTAssertEqual(s.ramBudgetGB, 14)
            XCTAssertEqual(s.packedExpertsPath, custom)
        }
    }

    func testAnUnfinishedFolderChangesNothing() throws {
        try writeStubPack(to: model + "/packed_experts")   // a pack, but no weights next to it
        let s = makeState()
        s.modelPath = model
        XCTAssertFalse(s.useNVMeStreaming)
        XCTAssertEqual(s.ramBudgetGB, 16)
    }

    func testAFailedLoadSaysWhatIsWrong() async throws {
        try writeModel(keepingExperts: false)
        let s = makeState()
        s.modelPath = model
        s.useNVMeStreaming = false
        try await load(s)
        let banner = try XCTUnwrap(s.errorBanner)
        XCTAssertTrue(banner.hasPrefix("missing tensor model.layers."), banner)
        XCTAssertEqual(s.loadState, .failed(banner))
    }

    /// The app shows `localizedDescription`, which is only "error 2" unless the type is a `LocalizedError`.
    func testEngineErrorsAreReadable() {
        let errors: [any Error & CustomStringConvertible] = [
            SafetensorsError.io("x"), SafetensorsError.badHeader("x"), SafetensorsError.missingTensor("x"), SafetensorsError.dtype("x"),
            TokenizerError.load("x"), SessionFileError.badMagic, SessionFileError.corrupt("x"), PackCancelled(), APIRequestError("x"),
            MetalError.commandBuffer("x"), LoRAError.invalidTensor("x"), VoxtralError.audio("x"), VisionImageError.fetchFailed("x"),
            LocalServerError.socketFailed("x"), PackedExperts.InfeasibleRAMBudget(budgetGiB: 10),
            PackedExperts.DamagedPack(packDirectory: "x", reason: "y"),
        ]
        for e in errors { XCTAssertEqual(e.localizedDescription, e.description) }
    }

    /// `CHATPORTEUR_REAL_MODEL_TESTS=1 lockf -k ~/.cache/mistral-fast/gpu.lock swift test --filter testRealFlash`
    func testRealFlashLoadsAfterBeingPickedByHand() async throws {
        guard ProcessInfo.processInfo.environment["CHATPORTEUR_REAL_MODEL_TESTS"] == "1",
              AppState.hasCheckpoint(at: testFlashModelDirectory) else {
            throw XCTSkip("set CHATPORTEUR_REAL_MODEL_TESTS=1 (needs \(testFlashModelDirectory))")
        }
        let s = makeState(gpuSafeBudgetGiB: MemorySampler.gpuSafeBudgetGiB)
        s.selectModel(.flash)
        XCTAssertFalse(s.useNVMeStreaming)
        let start = ContinuousClock.now
        s.modelPath = testFlashModelDirectory
        print("picking the folder took \(ContinuousClock.now - start)")
        XCTAssertTrue(s.useNVMeStreaming)
        XCTAssertEqual(s.ramBudgetGB, max(10, min(32, s.gpuSafeBudgetGiB)))
        try await load(s, timeout: .seconds(300))
        XCTAssertTrue(s.loadState.isReady, "\(s.loadState)")
        XCTAssertNil(s.errorBanner)
        XCTAssertEqual(s.streamingMetrics?.enabled, true)
        print("Flash: \(s.loadState), budget \(s.ramBudgetGB) GB, loaded after \(ContinuousClock.now - start)")
        await s.unload().value
    }
}
