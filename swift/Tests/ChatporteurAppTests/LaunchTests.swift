import Foundation
import XCTest
@testable import ChatporteurAppCore

/// Loading the last used model at launch, and staying alive without a window.
@MainActor
final class LaunchTests: XCTestCase {
    private var suite = ""
    private var dir = URL(fileURLWithPath: "/")
    private var created: [MockBackend] = []
    private var defaults: UserDefaults { UserDefaults(suiteName: suite)! }

    override func setUp() async throws {
        suite = "LaunchTests.\(UUID().uuidString)"
        dir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        try FileManager.default.createDirectory(at: checkpoint, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: checkpoint.appendingPathComponent("config.json"))
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: dir)
        defaults.removePersistentDomain(forName: suite)
    }

    private var checkpoint: URL { dir.appendingPathComponent("model") }

    private func launch() -> AppState {
        AppState(store: ConversationStore(directory: dir.appendingPathComponent("chats")), defaults: defaults,
                 sampleMemory: false, diskSessionCacheDirectory: dir.appendingPathComponent("sessions")) { [unowned self] in
            let b = MockBackend(); self.created.append(b); return b
        }
    }

    private func waitUntilReady(_ s: AppState) async throws {
        for _ in 0..<400 where !s.loadState.isReady { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(s.loadState.isReady)
    }

    func testLaunchLoadsTheLastUsedModelOnce() async throws {
        let first = launch()
        first.modelPath = checkpoint.path
        first.load()
        try await waitUntilReady(first)

        let second = launch()
        XCTAssertEqual(second.loadState, .idle, "creating the state loads nothing by itself")
        second.loadLastUsedModel()
        try await waitUntilReady(second)
        XCTAssertEqual(second.loadedConfiguration?.modelPath, checkpoint.path)
        for _ in 0..<200 where defaults.bool(forKey: "autoLoad.running") { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertFalse(defaults.bool(forKey: "autoLoad.running"))

        // A model unloaded by hand stays unloaded, for example when the window is opened again.
        await second.unload().value
        second.loadLastUsedModel()
        XCTAssertEqual(second.loadState, .idle)
        XCTAssertEqual(created.count, 2)
    }

    func testLaunchStaysQuietWithoutAModelToLoad() throws {
        let fresh = launch()
        fresh.loadLastUsedModel()
        XCTAssertEqual(fresh.loadState, .idle, "nothing was used before")

        launch().modelPath = checkpoint.path
        try FileManager.default.removeItem(at: checkpoint)
        let missing = launch()
        missing.loadLastUsedModel()
        XCTAssertEqual(missing.loadState, .idle)
        XCTAssertNil(missing.errorBanner)

        launch().useNVMeStreaming = true
        try FileManager.default.createDirectory(at: checkpoint, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: checkpoint.appendingPathComponent("config.json"))
        let unpacked = launch()
        unpacked.packedExpertsPath = dir.appendingPathComponent("no-pack").path
        unpacked.loadLastUsedModel()
        XCTAssertEqual(unpacked.loadState, .idle, "streaming is on, but its packed experts are gone")

        launch().useNVMeStreaming = false
        let demo = launch()
        demo.nativeDemoMode = true
        demo.loadLastUsedModel()
        XCTAssertEqual(demo.loadState, .idle)
        XCTAssertEqual(created.count, 0)
    }

    func testClosingTheWindowQuitsOnlyWithoutTheAPIServer() {
        let s = launch()
        XCTAssertTrue(s.quitsWithLastWindow)
        s.apiServerEnabled = true
        XCTAssertFalse(s.quitsWithLastWindow)
        XCTAssertFalse(launch().quitsWithLastWindow, "also after a restart")
        s.apiServerEnabled = false
        XCTAssertTrue(s.quitsWithLastWindow)
    }

    func testLaunchAfterACrashDuringTheLoadWaitsForTheUser() async throws {
        launch().modelPath = checkpoint.path
        defaults.set(true, forKey: "autoLoad.running")   // left behind by a process that died
        let s = launch()
        s.loadLastUsedModel()
        XCTAssertEqual(s.loadState, .idle)

        let quit = launch()
        quit.loadLastUsedModel()
        XCTAssertTrue(quit.loadState.isLoading, "one skipped launch is enough")
        quit.shutdown()
        XCTAssertFalse(defaults.bool(forKey: "autoLoad.running"), "quitting during the load is not a crash")
    }
}
