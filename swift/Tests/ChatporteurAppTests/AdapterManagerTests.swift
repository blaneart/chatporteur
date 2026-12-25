import ChatporteurCore
import CryptoKit
import Foundation
import Synchronization
import XCTest
@testable import ChatporteurAppCore

/// A made-up commit.
private func commit(_ digit: Character) -> String { String(repeating: digit, count: 40) }
private func sha256(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }

private final class AdapterMockProtocol: URLProtocol, @unchecked Sendable {
    enum Reply {
        case http(Int, Data)
        case stalled(Data)
        case timeout
    }
    private static let current = Mutex<(@Sendable (URLRequest) -> Reply)?>(nil)
    static var handler: (@Sendable (URLRequest) -> Reply)? {
        get { current.withLock { $0 } }
        set { current.withLock { $0 = newValue } }
    }

    /// Newest commit of every repository and the version of the adapter's files in it. Nil if Hugging Face doesn't show it.
    static let newest = Mutex<(commit: Character, files: Character)?>(("0", "0"))
    static let layouts = Mutex<[LoRAFileLayout]>([.peft, .alternate])

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}
    override func startLoading() {
        if request.url!.path.hasPrefix("/api/models/") {
            var status = 401, body = #"{"error":"Invalid username or password."}"#
            if let newest = Self.newest.withLock({ $0 }) {
                let names = Self.layouts.withLock { $0.flatMap { [$0.rawValue, $0.configName] } }
                let files = Set(names + ["README.md"]).map {
                    #"{"rfilename":"\#($0)","blobId":"\#(commit($0 == "README.md" ? newest.commit : newest.files))"}"#
                }
                (status, body) = (200, #"{"sha":"\#(commit(newest.commit))","siblings":[\#(files.joined(separator: ","))]}"#)
            }
            send(status, Data(body.utf8), length: body.utf8.count)
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        switch Self.handler?(request) ?? .http(404, Data()) {
        case .timeout:
            client?.urlProtocol(self, didFailWithError: URLError(.timedOut))
        case .stalled(let chunk):
            send(200, chunk, length: chunk.count * 2)
        case .http(let code, let body):
            send(code, body, length: body.count)
            client?.urlProtocolDidFinishLoading(self)
        }
    }

    private func send(_ code: Int, _ body: Data, length: Int) {
        let response = HTTPURLResponse(url: request.url!, statusCode: code, httpVersion: nil,
                                       headerFields: ["Content-Length": "\(length)"])!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: body)
    }
}

@MainActor
final class AdapterManagerTests: XCTestCase {
    private var root: URL!

    override func setUp() async throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("adapters-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        AdapterMockProtocol.handler = nil
        AdapterMockProtocol.newest.withLock { $0 = ("0", "0") }
        AdapterMockProtocol.layouts.withLock { $0 = [.peft, .alternate] }
        try? FileManager.default.removeItem(at: root)
    }

    private func makeDownloads(catalog: [LoRAAdapterDescriptor] = LoRACatalog.builtIn) -> AdapterDownloads {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [AdapterMockProtocol.self]
        return AdapterDownloads(root: root, catalog: catalog, configuration: config)
    }

    private func makeValidSafetensors(for model: ChatModel = .nano, layout: LoRAFileLayout = .peft) throws -> Data {
        let tmp = root.appendingPathComponent("tmp-\(UUID().uuidString).safetensors")
        let config = model.adapterModelConfig
        let base = layout == .nemo ? "model.language_model.layers.5.self_attn.k_proj" : "layers.3.self_attn.k_proj"
        let rank = 16
        func matrix(_ suffix: String, _ rows: Int, _ columns: Int) -> SafetensorsWriter.Entry {
            let shape = layout == .mlx ? [columns, rows] : [rows, columns]
            return .init(name: base + suffix, dtype: .bf16, shape: shape, data: Data(count: 2 * rows * columns))
        }
        try SafetensorsWriter.write([
            matrix(layout == .mlx ? ".lora_a" : ".lora_A", rank, config.hiddenSize),
            matrix(layout == .mlx ? ".lora_b" : ".lora_B", config.headDim, rank),
        ], to: tmp.path)
        let data = try Data(contentsOf: tmp)
        try? FileManager.default.removeItem(at: tmp)
        return data
    }

    /// An adapter without a pin, as the user adds them, so a test can make up its files.
    private func unpinned(_ name: String) -> LoRAAdapterDescriptor {
        LoRAAdapterDescriptor(id: name, name: name, tagline: "", model: .nano, repoID: "owner/\(name)")
    }

    func testAdapterDownloadValidationAndFallback() async throws {
        let validWeights = try makeValidSafetensors()
        let downloads = makeDownloads()

        // 1. Primary adapter_model.safetensors + adapter_config.json
        AdapterMockProtocol.handler = { req in
            if req.url!.lastPathComponent == "adapter_config.json" { return .http(200, Data(#"{"r":16,"lora_alpha":32}"#.utf8)) }
            if req.url!.lastPathComponent == "adapter_model.safetensors" { return .http(200, validWeights) }
            return .http(404, Data())
        }
        let complete = unpinned("complete")
        var installedCalled = false
        downloads.download(complete) { installedCalled = true }
        for _ in 0..<400 where downloads.activeDownloadID != nil { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(installedCalled)
        XCTAssertTrue(downloads.isInstalled(complete))
        XCTAssertNil(downloads.errors[complete.id])

        // 2. Fallback to adapter_weights.safetensors when adapter_model.safetensors is 404
        AdapterMockProtocol.handler = { req in
            if req.url!.lastPathComponent == "adapter_weights.safetensors" { return .http(200, validWeights) }
            return .http(404, Data())
        }
        let otherName = unpinned("other-file-name")
        downloads.download(otherName)
        for _ in 0..<400 where downloads.activeDownloadID != nil { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(downloads.isInstalled(otherName))

        // 3. Invalid HTML/corrupt weights rejected and not published
        AdapterMockProtocol.handler = { _ in .http(200, Data("<html>not safetensors</html>".utf8)) }
        let corrupt = unpinned("corrupt")
        downloads.download(corrupt)
        for _ in 0..<400 where downloads.activeDownloadID != nil { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertFalse(downloads.isInstalled(corrupt))
        XCTAssertNotNil(downloads.errors[corrupt.id])

        // 4. Delete removes installed folder
        downloads.delete(complete)
        XCTAssertFalse(downloads.isInstalled(complete))

        // 5. Repo ID validation blocks traversal
        XCTAssertThrowsError(try AdapterDownloads.validateRepoID("../evil/repo"))
        XCTAssertThrowsError(try AdapterDownloads.validateRepoID("not-a-repo"))
        XCTAssertEqual(try AdapterDownloads.validateRepoID("owner/my-lora"), "owner/my-lora")
    }

    func testCatalogAdaptersArePinned() throws {
        for adapter in LoRACatalog.builtIn {
            let pin = try XCTUnwrap(adapter.pin, adapter.id)
            XCTAssertNotNil(pin.revision.wholeMatch(of: /[0-9a-f]{40}/), adapter.id)
            XCTAssertNotNil(pin.config.wholeMatch(of: /[0-9a-f]{64}/), adapter.id)
            XCTAssertNotNil(pin.weights.wholeMatch(of: /[0-9a-f]{64}/), adapter.id)
        }
    }

    func testNeMoCatalogPinUsesOriginalFiles() async throws {
        let weights = try makeValidSafetensors(layout: .nemo)
        let config = Data(#"{"r":16,"alpha":32}"#.utf8)
        var adapter = try XCTUnwrap(LoRACatalog.builtIn.first { $0.pin?.layout == .nemo })
        adapter.pin = AdapterPin(revision: commit("a"), config: sha256(config), weights: sha256(weights), layout: .nemo)
        let downloads = makeDownloads(catalog: [adapter])
        AdapterMockProtocol.handler = { request in
            guard let url = request.url, url.path.contains(commit("a")) else { return .http(404, Data()) }
            switch url.lastPathComponent {
            case "lora_config.json": return .http(200, config)
            case "lora_adapter.safetensors": return .http(200, weights)
            default: return .http(404, Data())
            }
        }
        downloads.download(adapter)
        try await finish(downloads)
        let folder = try XCTUnwrap(downloads.installedURL(for: adapter))
        XCTAssertEqual(try Data(contentsOf: folder.appendingPathComponent("lora_adapter.safetensors")), weights)
        await downloads.compareWithPins()
        XCTAssertTrue(downloads.updates.isEmpty)
        try Data("{}".utf8).write(to: folder.appendingPathComponent("lora_config.json"))
        await downloads.compareWithPins()
        XCTAssertEqual(downloads.updates, [adapter.id])
    }

    func testConvertedFormatsValidateBeforeImportOrReplacement() async throws {
        let downloads = makeDownloads()
        for layout in [LoRAFileLayout.nemo, .mlx] {
            AdapterMockProtocol.layouts.withLock { $0 = [layout] }
            let config = Data((layout == .nemo ? #"{"r":16,"alpha":32}"#
                               : #"{"lora_parameters":{"rank":16,"scale":1.5}}"#).utf8)
            let weights = try makeValidSafetensors(layout: layout)
            AdapterMockProtocol.handler = { request in
                switch request.url!.lastPathComponent {
                case layout.configName: return .http(200, config)
                case layout.rawValue: return .http(200, weights)
                default: return .http(404, Data())
                }
            }
            let adapter = try downloads.addCustomHuggingFace(repoID: "owner/\(layout)", model: .nano)
            try await finish(downloads)
            let folder = try XCTUnwrap(downloads.installedURL(for: adapter))
            let installed = try XCTUnwrap(downloads.adapter(id: adapter.id)?.installedFiles)
            XCTAssertTrue(installed.contains(layout.rawValue))
            XCTAssertTrue(installed.contains(layout.configName))
            XCTAssertThrowsError(try downloads.importLocalFolder(folder, model: .flash))
            let incompatible = try makeValidSafetensors(for: .flash, layout: layout)
            AdapterMockProtocol.handler = { request in
                request.url!.pathExtension == "json" ? .http(200, config) : .http(200, incompatible)
            }
            downloads.download(adapter)
            try await finish(downloads)
            XCTAssertNotNil(downloads.errors[adapter.id])
            XCTAssertEqual(try Data(contentsOf: folder.appendingPathComponent(layout.rawValue)), weights)
            XCTAssertNoThrow(try downloads.importLocalFolder(folder, model: .nano))
        }
    }

    func testPinnedAdapterInstallsOnlyTheFilesItWasPinnedTo() async throws {
        let weights = try makeValidSafetensors(), config = Data(#"{"r":16,"lora_alpha":32}"#.utf8)
        // Files the author could have uploaded since: just as valid, but not what was pinned.
        let otherConfig = Data(#"{"r":16,"lora_alpha":64}"#.utf8)
        var otherWeights = weights
        otherWeights[otherWeights.count - 1] ^= 1
        XCTAssertEqual(otherWeights.count, weights.count)

        let revision = String(repeating: "1a", count: 20)
        var adapter = unpinned("pinned")
        adapter.subpath = "lora"
        adapter.pin = AdapterPin(revision: revision, config: sha256(config), weights: sha256(weights))
        let downloads = makeDownloads()
        let paths = Mutex<[String]>([])
        func download(config: Data?, weights: Data) async throws {
            AdapterMockProtocol.handler = { request in
                let url = request.url!
                paths.withLock { $0.append(url.path) }
                switch url.lastPathComponent {
                case "adapter_config.json": return config.map { .http(200, $0) } ?? .http(404, Data())
                case "adapter_model.safetensors": return .http(200, weights)
                default: return .http(404, Data())
                }
            }
            downloads.download(adapter)
            for _ in 0..<400 where downloads.activeDownloadID != nil { try await Task.sleep(for: .milliseconds(5)) }
        }

        for (what, config, weights) in [("other weights", config, otherWeights), ("other config", otherConfig, weights),
                                        ("no config", nil, weights)] as [(String, Data?, Data)] {
            try await download(config: config, weights: weights)
            XCTAssertNotNil(downloads.errors[adapter.id], what)
            XCTAssertFalse(downloads.isInstalled(adapter), what)
        }
        try await download(config: config, weights: weights)
        XCTAssertNil(downloads.errors[adapter.id])
        XCTAssertTrue(downloads.isInstalled(adapter))
        XCTAssertEqual(Set(paths.withLock { $0 }.map { ($0 as NSString).deletingLastPathComponent }),
                       ["/owner/pinned/resolve/\(revision)/lora"])

        // A changed download leaves the installed copy alone.
        try await download(config: config, weights: otherWeights)
        XCTAssertNotNil(downloads.errors[adapter.id])
        let installed = try XCTUnwrap(downloads.installedURL(for: adapter)).appendingPathComponent("adapter_model.safetensors")
        XCTAssertEqual(try Data(contentsOf: installed), weights)
    }

    func testDownloadProgressAndCancellation() async throws {
        let downloads = makeDownloads()
        let adapter = unpinned("slow")
        let chunk = Data(repeating: 1, count: 256 * 1024)
        AdapterMockProtocol.handler = { req in
            if req.url!.pathExtension == "json" { return .http(404, Data()) }
            return .stalled(chunk)
        }
        downloads.download(adapter)
        for _ in 0..<200 where downloads.progress?.received == 0 { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(downloads.progress?.received, chunk.count)
        XCTAssertEqual(downloads.progress?.fraction, 0.5)
        downloads.cancelDownload()
        for _ in 0..<200 where downloads.activeDownloadID != nil { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertNil(downloads.activeDownloadID)
        XCTAssertNil(downloads.progress)
        XCTAssertNil(downloads.errors[adapter.id])
        XCTAssertFalse(downloads.isInstalled(adapter))
        XCTAssertTrue(try FileManager.default.contentsOfDirectory(atPath: root.path).isEmpty)
    }

    func testTimeoutRetriesWeightsAndLeavesSelectionAlone() async throws {
        let downloads = makeDownloads()
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        try await app.load()
        let adapter = try downloads.addCustomHuggingFace(repoID: "owner/flaky", model: .nano, autoDownload: false)
        let validWeights = try makeValidSafetensors()
        let attempts = Mutex(0)
        AdapterMockProtocol.handler = { req in
            if req.url!.pathExtension == "json" { return .http(404, Data()) }
            return attempts.withLock { count in
                count += 1
                return count == 1 ? .timeout : .http(200, validWeights)
            }
        }

        app.state.openWardrobe()
        app.state.selectAdapter(adapter)
        XCTAssertNil(downloads.activeDownloadID, "Equip must never start a download")
        downloads.download(adapter)
        try await app.until("download finished after retry") { downloads.activeDownloadID == nil }
        XCTAssertEqual(attempts.withLock { $0 }, 2)
        XCTAssertTrue(downloads.installedIDs.contains(adapter.id))
        XCTAssertNil(downloads.errors[adapter.id])
        XCTAssertNil(app.state.activeAdapter)
        XCTAssertTrue(app.backend.appliedLoRAs.isEmpty)
        XCTAssertEqual(app.state.activeTab, .wardrobe)

        app.state.selectAdapter(adapter)
        try await app.until("adapter applied") { app.backend.appliedLoRAs.count == 1 }
        XCTAssertEqual(app.state.activeAdapter?.id, adapter.id)

        let flashWeights = try makeValidSafetensors(for: .flash)
        AdapterMockProtocol.handler = { request in
            request.url!.pathExtension == "json" ? .http(404, Data()) : .http(200, flashWeights)
        }
        let custom = try downloads.addCustomHuggingFace(repoID: "owner/other-adapter", model: .flash)
        try await app.until("custom adapter downloaded") { downloads.activeDownloadID == nil }
        XCTAssertTrue(downloads.installedIDs.contains(custom.id))
        XCTAssertEqual(app.state.selectedModel, .nano)
        XCTAssertEqual(app.state.activeAdapter?.id, adapter.id)
        XCTAssertEqual(app.backend.appliedLoRAs.count, 1)
    }

    func testModelTabsReturnToChatWithoutReloadingCurrentModel() async throws {
        let app = ScriptedApp(adapters: makeDownloads())
        defer { app.close() }
        try await app.load()
        let backend = app.backend
        app.state.send("hello")
        let conversation = app.state.selectedConversationID
        app.state.openWardrobe()
        app.state.showChat(for: .flash)
        XCTAssertEqual(app.state.activeTab, .wardrobe)
        XCTAssertEqual(app.state.selectedModel, .nano)
        app.state.showChat(for: .nano)
        XCTAssertEqual(app.state.activeTab, .chat)
        XCTAssertEqual(app.state.selectedConversationID, conversation)
        XCTAssertTrue(app.backend === backend)
        try await app.answer(1, "hi")
        app.state.openWardrobe()
        app.state.showChat(for: .flash)
        XCTAssertEqual(app.state.activeTab, .chat)
        XCTAssertEqual(app.state.selectedModel, .flash)
    }

    func testFailedEquipKeepsPreviousAdapterAndDoesNotRedownload() async throws {
        let downloads = makeDownloads()
        let weights = try makeValidSafetensors()
        AdapterMockProtocol.handler = { request in
            request.url!.pathExtension == "json" ? .http(404, Data()) : .http(200, weights)
        }
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        try await app.load()
        let first = try downloads.addCustomHuggingFace(repoID: "owner/first", model: .nano)
        try await app.until("first download") { downloads.activeDownloadID == nil }
        app.state.selectAdapter(first)
        try await app.until("first adapter applied") { app.state.activeLoRASummary != nil }
        let second = try downloads.addCustomHuggingFace(repoID: "owner/second", model: .nano)
        try await app.until("second download") { downloads.activeDownloadID == nil }
        XCTAssertEqual(app.state.activeAdapter?.id, first.id)

        app.backend.applyLoRAError = ScriptedError()
        app.state.selectAdapter(second)
        try await app.until("failed equip") { !app.state.isApplyingAdapter }
        XCTAssertEqual(app.state.activeAdapter?.id, first.id)
        XCTAssertNotNil(app.state.activeLoRASummary)
        XCTAssertTrue(app.state.errorBanner?.contains(second.name) == true)
        XCTAssertTrue(downloads.isInstalled(second))
        XCTAssertNil(downloads.activeDownloadID)
    }

    func testAppStateAdapterSelectionPersistenceAndMessageTagging() async throws {
        let validWeights = try makeValidSafetensors()
        let downloads = AdapterDownloads(root: root)
        let localDir = root.appendingPathComponent("local-lora")
        try FileManager.default.createDirectory(at: localDir, withIntermediateDirectories: true)
        try validWeights.write(to: localDir.appendingPathComponent("adapter_model.safetensors"))

        let imported = try downloads.importLocalFolder(localDir, model: .nano, name: "Wizard Test", costume: .wizard)
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        try await app.load()

        let loadedBackend = app.backend
        XCTAssertEqual(app.state.activeTabbyCostume, .none)

        // Hot-swap adapter without unloading/reloading the backend
        app.state.selectAdapter(imported)
        try await app.until("LoRA applied") { !app.state.isApplyingAdapter && loadedBackend.appliedLoRAs.count == 1 }
        XCTAssertTrue(app.backend === loadedBackend, "Selecting a LoRA must not reload the model")
        XCTAssertEqual(app.state.activeTabbyCostume, .wizard)
        XCTAssertEqual(loadedBackend.appliedLoRAs.first?.path, localDir.standardizedFileURL.path)

        // Assistant message gets stamped with adapter metadata + costume
        app.state.send("hi")
        try await app.answer(1, "hello from wizard")
        let assistantMsg = try XCTUnwrap(app.state.selectedConversation?.messages.last(where: { $0.role == .assistant }))
        XCTAssertEqual(assistantMsg.adapterID, imported.id)
        XCTAssertEqual(assistantMsg.adapterName, "Wizard Test")
        XCTAssertEqual(assistantMsg.adapterCostume, .wizard)

        // Switching to Flash clears Nano's active costume; switching back restores it
        app.state.selectModel(.flash)
        XCTAssertNil(app.state.activeAdapter)
        XCTAssertEqual(app.state.activeTabbyCostume, .none)
        app.state.selectModel(.nano)
        XCTAssertEqual(app.state.activeAdapter?.id, imported.id)
        XCTAssertEqual(app.state.activeTabbyCostume, .wizard)

        // Turning off clears LoRA cleanly
        try await app.load()
        app.state.selectAdapter(nil)
        try await app.until("LoRA cleared") { !app.state.isApplyingAdapter && app.backend.appliedLoRAs.last?.path == nil }
        XCTAssertEqual(app.state.activeTabbyCostume, .none)

        // Whole-tab navigation switches cleanly between Adapters and Chat
        XCTAssertEqual(app.state.activeTab, .chat)
        app.state.openWardrobe()
        XCTAssertEqual(app.state.activeTab, .wardrobe)
        let convID = app.state.newConversation()
        XCTAssertEqual(app.state.activeTab, .chat)
        app.state.openWardrobe()
        app.state.select(convID)
        XCTAssertEqual(app.state.activeTab, .chat)
    }

    private func importAdapter(into downloads: AdapterDownloads) throws -> LoRAAdapterDescriptor {
        let folder = root.appendingPathComponent("my-lora")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try makeValidSafetensors().write(to: folder.appendingPathComponent("adapter_model.safetensors"))
        return try downloads.importLocalFolder(folder, model: .nano)
    }

    func testEquipChecksChangedLocalFilesEvenBeforeModelLoad() throws {
        let downloads = makeDownloads()
        let adapter = try importAdapter(into: downloads)
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        let folder = try XCTUnwrap(downloads.installedURL(for: adapter))
        try makeValidSafetensors(for: .flash).write(to: folder.appendingPathComponent("adapter_model.safetensors"))
        app.state.selectAdapter(adapter)
        XCTAssertNil(app.state.activeAdapter)
        XCTAssertTrue(app.state.errorBanner?.contains(adapter.name) == true)
    }

    /// A turn prepared with another adapter or strength is of no use, and preparing it keeps the engine busy.
    func testAdapterChangesInterruptNextTurnPreparation() async throws {
        let downloads = makeDownloads()
        let adapter = try importAdapter(into: downloads)
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        try await app.load()
        let changes: [(name: String, make: () -> Void)] = [
            ("equipping", { app.state.selectAdapter(adapter) }),
            ("another strength", { app.state.adapterScale = 0.5 }),
            ("unequipping", { app.state.selectAdapter(nil) }),
        ]
        for (i, change) in changes.enumerated() {
            app.state.send("Q\(i)")
            try await app.answer(i + 1, "a\(i)")
            try await app.until("the next turn is prepared") { app.backend.prepared.count == i + 1 }
            change.make()
            try await app.until("\(change.name) interrupts it") { app.backend.cancelledPreparations == i + 1 }
            try await app.until("\(change.name) is done") { !app.state.isApplyingAdapter }
        }
    }

    func testStrengthSliderDoesNotWaitForABusyEngine() async throws {
        let downloads = makeDownloads()
        let adapter = try importAdapter(into: downloads)
        let engine = try makeTinyEngine()
        let app = ScriptedApp(engine: engine, adapters: downloads)
        defer { app.close() }
        try await app.load()
        app.state.selectAdapter(adapter)
        try await app.until("the adapter is equipped") { app.state.activeLoRASummary != nil && !app.state.isApplyingAdapter }

        // An API client's reply, which lasts until the slider has moved, or 3 seconds if that waits for it.
        let busy = Mutex(false), goOn = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            _ = try? engine.generateTokens(prompt: [1, 2, 3], options: GenerationOptions(maxTokens: 4), isCancelled: {
                let first = busy.withLock { was in defer { was = true }; return !was }
                if first { _ = goOn.wait(timeout: .now() + 3) }
                return false
            })
        }
        try await app.until("the engine is busy") { busy.withLock { $0 } }
        let start = ContinuousClock.now
        app.state.adapterScale = 0.5
        XCTAssertLessThan(ContinuousClock.now - start, .seconds(1))
        goOn.signal()
    }

    // MARK: Updates

    /// Serve commits "a" and "c" of every repository with the same files, and "b" with other weights.
    private func serveTwoVersions() throws -> (config: Data, old: Data, new: Data) {
        let config = Data(#"{"r":16,"lora_alpha":32}"#.utf8), old = try makeValidSafetensors()
        var new = old
        new[new.count - 1] ^= 1
        AdapterMockProtocol.handler = { [new] request in
            let url = request.url!, isNew = url.path.contains(commit("b"))
            guard isNew || url.path.contains(commit("a")) || url.path.contains(commit("c")) else { return .http(404, Data()) }
            switch url.lastPathComponent {
            case "adapter_config.json": return .http(200, config)
            case "adapter_model.safetensors": return .http(200, isNew ? new : old)
            default: return .http(404, Data())
            }
        }
        AdapterMockProtocol.newest.withLock { $0 = ("a", "a") }
        return (config, old, new)
    }

    private func finish(_ downloads: AdapterDownloads) async throws {
        for _ in 0..<400 where downloads.activeDownloadID != nil { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertNil(downloads.activeDownloadID)
    }

    private func installedWeights(_ adapter: LoRAAdapterDescriptor, _ downloads: AdapterDownloads) throws -> Data {
        try Data(contentsOf: XCTUnwrap(downloads.installedURL(for: adapter)).appendingPathComponent("adapter_model.safetensors"))
    }

    func testCatalogAdapterOffersAnUpdateWhenItsPinHasMoved() async throws {
        let (config, old, new) = try serveTwoVersions()
        func catalog(_ revision: Character, _ weights: Data) -> [LoRAAdapterDescriptor] {
            var adapter = unpinned("pinned")
            adapter.isBuiltIn = true
            adapter.pin = AdapterPin(revision: commit(revision), config: sha256(config), weights: sha256(weights))
            return [adapter]
        }
        let before = makeDownloads(catalog: catalog("a", old))
        await before.compareWithPins()
        XCTAssertTrue(before.updates.isEmpty, "it isn't installed")
        before.download(before.allAdapters[0])
        try await finish(before)
        await before.compareWithPins()
        XCTAssertTrue(before.updates.isEmpty, "it is the pinned version")

        // The next release of the app pins a newer version.
        let after = makeDownloads(catalog: catalog("b", new)), adapter = after.allAdapters[0]
        await after.compareWithPins()
        XCTAssertEqual(after.updates, [adapter.id])
        XCTAssertEqual(try installedWeights(adapter, after), old, "nothing changes until the user updates it")
        after.download(adapter)
        try await finish(after)
        XCTAssertTrue(after.updates.isEmpty)
        XCTAssertEqual(try installedWeights(adapter, after), new)
        await after.compareWithPins()
        XCTAssertTrue(after.updates.isEmpty)
    }

    func testAddedAdaptersAreCheckedForNewVersionsOnRequest() async throws {
        let (_, old, new) = try serveTwoVersions()
        let first = makeDownloads()
        XCTAssertFalse(first.canCheckForUpdates)
        let added = try first.addCustomHuggingFace(repoID: "owner/added", model: .nano)
        try await finish(first)
        XCTAssertTrue(first.isInstalled(added))
        XCTAssertTrue(first.canCheckForUpdates)
        await first.checkForUpdates()
        XCTAssertEqual(first.updateCheck, .done)
        XCTAssertTrue(first.updates.isEmpty)

        // An edited description isn't an update.
        AdapterMockProtocol.newest.withLock { $0 = ("c", "a") }
        await first.checkForUpdates()
        XCTAssertTrue(first.updates.isEmpty)

        // New weights are. The app remembers which ones it has after a restart.
        AdapterMockProtocol.newest.withLock { $0 = ("b", "b") }
        let downloads = makeDownloads()
        await downloads.compareWithPins()
        XCTAssertTrue(downloads.updates.isEmpty, "it only asks Hugging Face when told to")
        await downloads.checkForUpdates()
        XCTAssertEqual(downloads.updates, [added.id])
        XCTAssertEqual(try installedWeights(added, downloads), old)
        downloads.download(try XCTUnwrap(downloads.adapter(id: added.id)))
        try await finish(downloads)
        XCTAssertTrue(downloads.updates.isEmpty)
        XCTAssertEqual(try installedWeights(added, downloads), new)
        await downloads.checkForUpdates()
        XCTAssertTrue(downloads.updates.isEmpty)

        // A repository that is gone doesn't look like an update.
        AdapterMockProtocol.newest.withLock { $0 = nil }
        await downloads.checkForUpdates()
        guard case .failed(let message) = downloads.updateCheck else { return XCTFail("\(downloads.updateCheck)") }
        XCTAssertTrue(message.contains("owner/added"), message)
        XCTAssertTrue(downloads.updates.isEmpty)
        XCTAssertTrue(downloads.isInstalled(added))
    }

    func testUpdatingTheEquippedAdapterWaitsForTheReply() async throws {
        _ = try serveTwoVersions()
        let downloads = makeDownloads()
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        try await app.load()
        let equipped = try downloads.addCustomHuggingFace(repoID: "owner/equipped", model: .nano)
        try await finish(downloads)
        let other = try downloads.addCustomHuggingFace(repoID: "owner/other", model: .nano)
        try await finish(downloads)
        app.state.selectAdapter(equipped)
        try await app.until("it is equipped") { app.backend.appliedLoRAs.count == 1 && !app.state.isApplyingAdapter }
        AdapterMockProtocol.newest.withLock { $0 = ("b", "b") }

        app.state.updateAdapter(other)
        try await finish(downloads)
        XCTAssertEqual(app.backend.appliedLoRAs.count, 1, "the model doesn't use that one")

        app.state.send("Q1")
        _ = try await app.reply(1)
        app.state.updateAdapter(equipped)
        try await finish(downloads)
        app.state.send("Q2")
        XCTAssertEqual(app.backend.appliedLoRAs.count, 1, "a reply isn't changed halfway")
        app.backend.holdsLoRA = true
        try await app.answer(1, "a1")
        try await app.until("the model gets the new weights") { app.state.isApplyingAdapter }
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(app.backend.requests.count, 1, "the next message waits for them")
        app.backend.holdsLoRA = false
        _ = try await app.reply(2)
        XCTAssertEqual(app.backend.appliedLoRAs.count, 2)
        XCTAssertEqual(app.state.activeAdapter?.id, equipped.id)
        XCTAssertNotNil(app.state.activeLoRASummary)
    }

    func testAnAdapterThatFailsAtLoadHoldsTheQueue() async throws {
        let downloads = makeDownloads()
        let adapter = try importAdapter(into: downloads)
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        app.state.selectAdapter(adapter)
        XCTAssertEqual(app.state.activeAdapter?.id, adapter.id)
        app.onNewBackend = { $0.applyLoRAError = ScriptedError() }

        app.state.send("hi")   // loads the model
        try await app.until("the model is loaded") { app.state.loadState.isReady }
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(app.backend.requests.isEmpty, "the message was meant for the adapter")
        XCTAssertEqual(app.state.queuedMessages.map(\.text), ["hi"])
        XCTAssertTrue(app.state.isQueueHeld)
        XCTAssertTrue(app.state.errorBanner?.contains(adapter.name) == true)
        XCTAssertNil(app.state.activeAdapter)
        app.state.sendQueuedNow()
        _ = try await app.reply(1)
    }

    func testAnAdapterWhoseFolderIsGoneAtLoadHoldsTheQueue() async throws {
        let downloads = makeDownloads()
        let adapter = try importAdapter(into: downloads)
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        app.state.selectAdapter(adapter)
        try FileManager.default.removeItem(at: try XCTUnwrap(downloads.installedURL(for: adapter)))

        app.state.send("hi")   // loads the model
        try await app.until("the model is loaded") { app.state.loadState.isReady }
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertTrue(app.backend.requests.isEmpty)
        XCTAssertTrue(app.state.isQueueHeld)
        XCTAssertTrue(app.state.errorBanner?.contains(adapter.name) == true)
        app.state.sendQueuedNow()
        try await app.answer(1, "hello")
        XCTAssertNil(app.state.selectedConversation?.messages.last?.adapterID, "the base model wrote it")
    }

    private func launch(defaults: UserDefaults, backend: ScriptedBackend = ScriptedBackend()) -> AppState {
        AppState(store: ConversationStore(directory: root.appendingPathComponent("chats")), defaults: defaults,
                 sampleMemory: false, adapters: makeDownloads(),
                 diskSessionCacheDirectory: root.appendingPathComponent("sessions")) { backend }
    }

    func testAnAdapterMissingAtRelaunchHoldsTheFirstMessage() async throws {
        let suite = root.lastPathComponent, defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let first = launch(defaults: defaults)
        first.modelPath = root.path
        let adapter = try importAdapter(into: first.adapters)
        first.selectAdapter(adapter)
        first.shutdown()
        try FileManager.default.removeItem(at: try XCTUnwrap(first.adapters.installedURL(for: adapter)))

        let backend = ScriptedBackend()
        let app = launch(defaults: defaults, backend: backend)
        defer { app.shutdown() }
        XCTAssertFalse(app.adapters.installedIDs.contains(adapter.id))
        XCTAssertEqual(app.activeAdapter?.id, adapter.id)
        app.send("hi")
        for _ in 0..<400 where !app.loadState.isReady { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(app.loadState.isReady)
        XCTAssertTrue(backend.requests.isEmpty)
        XCTAssertTrue(app.isQueueHeld)
        XCTAssertEqual(app.queuedMessages.map(\.text), ["hi"])
        XCTAssertTrue(app.errorBanner?.contains(adapter.name) == true)
        XCTAssertNil(app.activeAdapter)
        XCTAssertNil(launch(defaults: defaults).activeAdapter, "the failed adapter was cleared")
    }

    func testAnUnavailableAdapterCanBeUnequippedBeforeLoad() throws {
        let suite = root.lastPathComponent, defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let first = launch(defaults: defaults)
        let adapter = try importAdapter(into: first.adapters)
        first.selectAdapter(adapter)
        first.shutdown()
        let folder = try XCTUnwrap(first.adapters.installedURL(for: adapter))
        let offline = root.appendingPathComponent("offline")
        try FileManager.default.moveItem(at: folder, to: offline)

        let app = launch(defaults: defaults)
        XCTAssertEqual(app.activeAdapter?.id, adapter.id)
        app.selectAdapter(nil)
        app.shutdown()
        try FileManager.default.moveItem(at: offline, to: folder)
        XCTAssertNil(launch(defaults: defaults).activeAdapter)
    }

    func testCancellingWhileTheAdapterLoads() async throws {
        let downloads = makeDownloads()
        let adapter = try importAdapter(into: downloads)
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        app.state.selectAdapter(adapter)
        for error in [nil, ScriptedError()] {
            app.onNewBackend = { $0.holdsLoRA = true; $0.applyLoRAError = error }
            let before = app.backends.count
            app.state.load()
            try await app.until("the load begins") { app.backends.count > before }
            try await Task.sleep(for: .milliseconds(30))
            XCTAssertTrue(app.state.loadState.isLoading, "it waits for the adapter")
            app.state.cancelLoad()
            app.backend.holdsLoRA = false
            try await app.until("the load is cancelled") { app.state.loadState == .idle }
            try await Task.sleep(for: .milliseconds(30))
            XCTAssertEqual(app.state.loadState, .idle)
            XCTAssertNil(app.state.activeLoRASummary)
            XCTAssertEqual(app.state.activeAdapter?.id, adapter.id, "the selection stays for the next load")
        }
    }

    func testMessagesSentWhileEquippingWaitForTheAdapter() async throws {
        let downloads = makeDownloads()
        let adapter = try importAdapter(into: downloads)
        let app = ScriptedApp(adapters: downloads)
        defer { app.close() }
        try await app.load()
        app.backend.holdsLoRA = true
        app.state.selectAdapter(adapter)
        app.state.send("hi")
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertFalse(app.state.isGenerating)
        XCTAssertTrue(app.backend.requests.isEmpty)
        app.backend.holdsLoRA = false
        try await app.answer(1, "hello")
        XCTAssertEqual(app.backend.appliedLoRAs.count, 1)
        XCTAssertEqual(app.state.selectedConversation?.messages.last?.adapterID, adapter.id)

        // If it can't be applied, a message meant for it stays with the user, next to the error.
        app.backend.applyLoRAError = ScriptedError()
        app.state.selectAdapter(nil)
        app.state.send("and now?")
        try await app.until("it fails") { !app.state.isApplyingAdapter }
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(app.backend.requests.count, 1)
        XCTAssertEqual(app.state.queuedMessages.map(\.text), ["and now?"])
        XCTAssertNotNil(app.state.errorBanner)
        XCTAssertEqual(app.state.activeAdapter?.id, adapter.id)
        app.state.sendQueuedNow()
        _ = try await app.reply(2)
    }
}
