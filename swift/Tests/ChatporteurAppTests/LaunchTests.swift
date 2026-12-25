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
        try writeCheckpoint(checkpoint)
        defaults.set(true, forKey: "load.atLaunch")
    }

    private func writeCheckpoint(_ url: URL) throws {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        for name in ["config.json", "model.safetensors"] { try Data("{}".utf8).write(to: url.appendingPathComponent(name)) }
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: dir)
        defaults.removePersistentDomain(forName: suite)
    }

    private var checkpoint: URL { dir.appendingPathComponent("model") }

    private func launch(memoryGiB: Double = 48) -> AppState {
        AppState(store: ConversationStore(directory: dir.appendingPathComponent("chats")), defaults: defaults,
                 sampleMemory: false, downloads: ModelDownloads(root: dir.appendingPathComponent("models")), systemMemoryGiB: memoryGiB, diskSessionCacheDirectory: dir.appendingPathComponent("sessions")) { [unowned self] in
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

    func testTheFirstMessageLoadsTheModelByDefault() async throws {
        defaults.removeObject(forKey: "load.atLaunch")
        let first = launch()
        XCTAssertFalse(first.loadsModelAtLaunch)
        first.composerText = "hello"
        XCTAssertFalse(launch().canSend, "nothing typed")
        first.modelPath = checkpoint.path

        let s = launch()
        s.loadLastUsedModel()
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(s.loadState, .idle, "opening the app loads nothing")
        XCTAssertEqual(created.count, 0)
        s.composerText = "hello"
        XCTAssertTrue(s.canSend)
        s.sendComposer()
        XCTAssertTrue(s.loadState.isLoading)
        XCTAssertEqual(s.queuedMessages.map(\.text), ["hello"], "it waits for the model")
        XCTAssertEqual(s.composerText, "")
        try await waitUntilReady(s)
        for _ in 0..<200 where created[0].requests.isEmpty { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(created.map(\.requests.count), [1])
        XCTAssertTrue(s.queuedMessages.isEmpty)
        XCTAssertEqual(s.selectedConversation?.messages.first?.content, "hello")

        s.loadsModelAtLaunch = true
        XCTAssertTrue(launch().loadsModelAtLaunch)
        let none = launch()
        none.modelPath = ""
        none.composerText = "hello"
        XCTAssertFalse(none.canSend, "there is no model to load")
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
        try writeCheckpoint(checkpoint)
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

    /// Flash was used last, with its experts streamed from the SSD, and then deleted.
    func testLaunchWithoutTheFlashCheckpoint() async throws {
        let flash = dir.appendingPathComponent("flash")
        let old = launch()
        old.modelPath = dir.appendingPathComponent("no-nano").path
        old.selectModel(.flash)
        old.modelPath = flash.path
        old.useNVMeStreaming = true
        old.ramBudgetGB = 24

        let alone = launch()
        alone.loadLastUsedModel()
        XCTAssertEqual(alone.loadState, .idle, "Nano is not installed either")
        XCTAssertEqual(alone.selectedModel, .flash)
        XCTAssertNil(alone.errorBanner)

        defaults.set(checkpoint.path, forKey: "modelPath")   // Nano's
        let small = launch(memoryGiB: 16)
        small.loadLastUsedModel()
        XCTAssertEqual(small.loadState, .idle, "Nano doesn't fit in this Mac's memory")
        XCTAssertEqual(small.selectedModel, .flash)

        let s = launch()
        s.loadLastUsedModel()
        try await waitUntilReady(s)
        XCTAssertEqual(s.selectedModel, .nano)
        XCTAssertEqual(s.loadedConfiguration?.modelPath, checkpoint.path)
        XCTAssertNil(s.errorBanner)
        await s.unload().value
        s.selectModel(.flash)
        XCTAssertEqual(s.modelPath, flash.path, "Flash keeps its settings")
        XCTAssertEqual(s.ramBudgetGB, 24)

        // With its checkpoint in place Flash is loaded as before.
        try writeCheckpoint(flash)
        try writeStubPack(to: flash.path)
        let back = launch()
        back.packedExpertsPath = flash.path
        back.loadLastUsedModel()
        try await waitUntilReady(back)
        XCTAssertEqual(back.selectedModel, .flash)
    }

    func testAHalfDeletedCheckpointCountsAsMissing() throws {
        XCTAssertTrue(AppState.hasCheckpoint(at: checkpoint.path))
        let index = checkpoint.appendingPathComponent("model.safetensors.index.json")
        try Data(#"{"weight_map":{"a":"model.safetensors","b":"model-2.safetensors"}}"#.utf8).write(to: index)
        XCTAssertFalse(AppState.hasCheckpoint(at: checkpoint.path))
        launch().modelPath = checkpoint.path
        let s = launch()
        s.loadLastUsedModel()
        XCTAssertEqual(s.loadState, .idle)
        XCTAssertNil(s.errorBanner)

        try FileManager.default.removeItem(at: index)
        try FileManager.default.removeItem(at: checkpoint.appendingPathComponent("model.safetensors"))
        XCTAssertFalse(AppState.hasCheckpoint(at: checkpoint.path))
        XCTAssertFalse(AppState.hasCheckpoint(at: ""))
        if FileManager.default.fileExists(atPath: testNanoModelDirectory) {
            XCTAssertTrue(AppState.hasCheckpoint(at: testNanoModelDirectory), "the real one")
        }
    }

    func testSavedDownloadMissingTokenizerIsNeitherLoadedNorAdvertised() throws {
        let folder = dir.appendingPathComponent("models").appendingPathComponent(ChatModel.nano.folder)
        try writeCheckpoint(folder)
        try Data(#"{"weight_map":{"a":"model.safetensors"}}"#.utf8)
            .write(to: folder.appendingPathComponent("model.safetensors.index.json"))
        let first = launch()
        first.modelPath = folder.path
        first.apiServerPort = 0
        first.apiServerEnabled = true
        first.shutdown()

        let s = launch()
        defer { s.shutdown() }
        s.loadLastUsedModel()
        XCTAssertEqual(s.loadState, .idle)
        XCTAssertNil(s.apiBaseURL)
        XCTAssertNotNil(s.downloads.incomplete[.nano])
        s.apiServerEnabled = false
        s.apiServerEnabled = true
        XCTAssertNil(s.apiBaseURL, "even an explicit request to serve must check the saved download")
        XCTAssertTrue(created.isEmpty)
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

    func testMenuBarIconFollowsTheAPIServer() {
        let s = launch()
        XCTAssertFalse(s.isMenuBarIconVisible, "nothing to show without the server")
        s.apiServerEnabled = true
        XCTAssertTrue(s.isMenuBarIconVisible)
        XCTAssertEqual(s.apiServerSummary, "Waiting for a model")

        // The window is closed and the server is turned off from the menu.
        s.runsInMenuBar = true
        s.apiServerEnabled = false
        XCTAssertTrue(s.isMenuBarIconVisible, "it is the only way back into the app")
        XCTAssertEqual(s.apiServerSummary, "Server is off")
        XCTAssertFalse(s.quitsWithLastWindow, "closing the menu must not quit the app")
        s.runsInMenuBar = false
        XCTAssertFalse(s.isMenuBarIconVisible)
        XCTAssertTrue(s.quitsWithLastWindow)

        s.apiServerEnabled = true
        s.showsMenuBarIcon = false
        XCTAssertFalse(s.isMenuBarIconVisible)
        XCTAssertFalse(launch().showsMenuBarIcon, "also after a restart")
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
