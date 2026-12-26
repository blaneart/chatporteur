@testable import ChatporteurCore
import CryptoKit
import Foundation
import XCTest
@testable import ChatporteurAppCore

private final class FixtureProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func stopLoading() {}
    override func startLoading() {
        let url = request.url!
        if url.lastPathComponent == "stall" { return }
        if url.lastPathComponent.hasPrefix("large") {
            // 100 bytes counting up. "large-whole" ignores the range.
            let bounds = request.value(forHTTPHeaderField: "Range")!.dropFirst("bytes=".count).split(separator: "-").map { Int($0)! }
            let whole = url.lastPathComponent == "large-whole"
            let response = HTTPURLResponse(url: url, statusCode: whole ? 200 : 206, httpVersion: nil,
                                           headerFields: whole ? nil : ["Content-Range": "bytes \(bounds[0])-\(bounds[1])/100"])!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: Data(whole ? 0...99 : UInt8(bounds[0])...UInt8(bounds[1])))
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        let partial = request.value(forHTTPHeaderField: "Range") == "bytes=3-" && url.lastPathComponent != "full"
        let range = url.lastPathComponent == "invalid" ? "bytes 2-5/6" : "bytes 3-5/6"
        let response = HTTPURLResponse(url: url, statusCode: partial ? 206 : 200, httpVersion: nil,
                                       headerFields: partial ? ["Content-Range": range] : nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data((partial ? "def" : "abcdef").utf8))
        client?.urlProtocolDidFinishLoading(self)
    }
}

@MainActor
final class ModelDownloadTests: XCTestCase {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let digest = "bef57ec7f53a6d40beb640a780a639c83bc29ac8a9816f1fc6c5c6dcd93c4721"

    override func setUp() async throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }
    override func tearDown() async throws { try? FileManager.default.removeItem(at: root) }

    func testResumedAndIgnoredRange() async throws {
        for name in ["resume", "full"] {
            let config = URLSessionConfiguration.ephemeral
            config.protocolClasses = [FixtureProtocol.self]
            let target = root.appendingPathComponent(name)
            try Data("abc".utf8).write(to: target.appendingPathExtension("part"))
            try await CheckpointTransfer.fetch(.init(.nano, name, 6, digest), to: target, configuration: config) { _ in }
            XCTAssertEqual(try Data(contentsOf: target), Data("abcdef".utf8))
        }
    }

    func testAPartOfALargerFileIsFetchedAndResumed() async throws {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [FixtureProtocol.self]
        let wanted = Data(40...59), repository = URL(string: "https://huggingface.co/a/b")!
        let sha = SHA256.hash(data: wanted).map { String(format: "%02x", $0) }.joined()
        let target = root.appendingPathComponent("part-1")
        func part(_ name: String) -> CheckpointFile {
            CheckpointFile(repository, revision: "r", name, part: "part-1", from: 40, size: 20, of: 100, sha)
        }
        try await CheckpointTransfer.fetch(part("large"), to: target, configuration: config) { _ in }
        XCTAssertEqual(try Data(contentsOf: target), wanted)
        try FileManager.default.removeItem(at: target)
        try wanted.prefix(7).write(to: target.appendingPathExtension("part"))
        do {
            try await CheckpointTransfer.fetch(part("large-whole"), to: target, configuration: config) { _ in }
            XCTFail("took the start of the file for the part")
        } catch { XCTAssertEqual(target.appendingPathExtension("part").byteCount, 7) }
        try await CheckpointTransfer.fetch(part("large"), to: target, configuration: config) { _ in }
        XCTAssertEqual(try Data(contentsOf: target), wanted)
    }

    func testImageSupportIsAddedToFlash() async throws {
        let folder = root.appendingPathComponent("flash")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try Data(#"{"model_type":"mistral_large5"}"#.utf8).write(to: folder.appendingPathComponent("config.json"))
        nonisolated(unsafe) var offline = true
        var hasFolder = false
        let vision = FlashVisionDownload { url in
            var installer = FlashVisionInstaller(folder: url)
            installer.fetch = { file, url, progress in
                if file.name == "part-2" && offline { throw InstallError("offline") }
                try Data(repeating: 1, count: file.size).write(to: url)
                progress(file.size)
            }
            installer.convert = { parts, output in
                try parts.reduce(Data()) { try $0 + Data(contentsOf: $1) }.write(to: output)
            }
            return installer
        }
        let parts = [3, 4].enumerated().map {
            CheckpointFile(FlashVisionInstaller.repository, revision: "r", "f", part: "part-\($0 + 1)", from: 0, size: $1, of: 9, "")
        }
        func run(gib: Int = 100) async throws {
            vision.start(parts: parts, availableBytes: gib << 30)
            for _ in 0..<500 where vision.isActive { try await Task.sleep(for: .milliseconds(2)) }
            XCTAssertFalse(vision.isActive)
        }
        vision.folder = { hasFolder ? folder : nil }
        try await run()
        XCTAssertFalse(vision.hasFlash)
        XCTAssertNil(vision.error, "without Flash there is nothing to do")
        hasFolder = true
        try await run(gib: 5)
        XCTAssertEqual(vision.error, "Free at least 2 more GiB on this disk to add images to Flash.")
        XCTAssertFalse(vision.canResume)
        try await run()
        XCTAssertEqual(vision.error, "offline")
        XCTAssertTrue(vision.canResume)
        XCTAssertFalse(MistralModelConfig.directorySupportsVision(folder.path))
        offline = false
        try await run()
        XCTAssertNil(vision.error)
        XCTAssertTrue(vision.isInstalled)
        XCTAssertFalse(vision.canResume)
        XCTAssertEqual(Set(try FileManager.default.contentsOfDirectory(atPath: folder.path)),
                       ["config.json", "vision.safetensors", "vision_config.json"])
        XCTAssertEqual(folder.appendingPathComponent("vision.safetensors").byteCount, 7)
        XCTAssertEqual(try MistralModelConfig.load(path: folder.path).vision?.numHiddenLayers, 30)
    }

    func testTheMainWindowShowsRunningDownloads() async throws {
        let folder = root.appendingPathComponent("flash")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for name in ["config.json", "a.safetensors"] { try Data("{}".utf8).write(to: folder.appendingPathComponent(name)) }
        let vision = FlashVisionDownload { url in
            var installer = FlashVisionInstaller(folder: url)
            installer.fetch = { file, _, progress in progress(file.size / 4); try await Task.sleep(for: .seconds(60)) }
            return installer
        }
        let suite = "ModelDownloadTests.\(UUID().uuidString)"
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let s = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats")), defaults: UserDefaults(suiteName: suite)!,
                         sampleMemory: false, downloads: ModelDownloads(root: root.appendingPathComponent("models")), flashVision: vision)
        s.selectModel(.flash)
        s.modelPath = folder.path
        XCTAssertNil(s.runningDownload)
        XCTAssertFalse(s.hasPausedDownload)
        vision.start(parts: [CheckpointFile(FlashVisionInstaller.repository, revision: "r", "f", part: "p", from: 0, size: 100, of: 200, "")],
                     availableBytes: 100 << 30)
        XCTAssertEqual(s.runningDownload?.progress.fraction, 0, "it shows at once")
        for _ in 0..<500 where s.runningDownload?.progress.fraction != 0.25 { try await Task.sleep(for: .milliseconds(2)) }
        XCTAssertEqual(s.runningDownload?.progress.fraction, 0.25)
        XCTAssertEqual(s.runningDownload?.name, "Images")
        vision.pause()
        for _ in 0..<500 where vision.isActive { try await Task.sleep(for: .milliseconds(2)) }
        XCTAssertNil(s.runningDownload)
        XCTAssertTrue(s.hasPausedDownload)
        XCTAssertFalse(s.readyDownloadNames.contains("Images"))
    }

    /// Downloads 3.2 GiB. Set CHATPORTEUR_VISION_DOWNLOAD to a folder with room for twice that.
    func testRealImageSupport() async throws {
        guard let path = ProcessInfo.processInfo.environment["CHATPORTEUR_VISION_DOWNLOAD"] else {
            throw XCTSkip("CHATPORTEUR_VISION_DOWNLOAD is not set")
        }
        let folder = URL(fileURLWithPath: path)
        try Data("{}".utf8).write(to: folder.appendingPathComponent("config.json"))
        try await FlashVisionInstaller(folder: folder).install { _ in }
        // What scripts/download_flash_vision.py on the `dev` branch writes.
        XCTAssertEqual(try CheckpointTransfer.digest(folder.appendingPathComponent("vision.safetensors")),
                       "d3f1fd1f651fbeba8187b14d27a648fe658197a32d2abe342bb8cc54e33f0b45")
    }

    func testADamagedFileIsReplaced() async throws {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [FixtureProtocol.self]
        let target = root.appendingPathComponent("full")
        try Data("ab".utf8).write(to: target)
        try await CheckpointTransfer.fetch(.init(.nano, "full", 6, digest), to: target, configuration: config) { _ in }
        XCTAssertEqual(try Data(contentsOf: target), Data("abcdef".utf8))
    }

    func testBadRangeAndDigestDoNotPublish() async throws {
        for name in ["invalid", "corrupt"] {
            let config = URLSessionConfiguration.ephemeral
            config.protocolClasses = [FixtureProtocol.self]
            let target = root.appendingPathComponent(name)
            let partial = target.appendingPathExtension("part")
            try Data("abc".utf8).write(to: partial)
            let file = CheckpointFile(.nano, name, 6, name == "invalid" ? digest : "wrong")
            do {
                try await CheckpointTransfer.fetch(file, to: target, configuration: config) { _ in }
                XCTFail("Accepted invalid transfer")
            } catch {
                XCTAssertFalse(FileManager.default.fileExists(atPath: target.path))
                XCTAssertEqual(partial.byteCount, name == "invalid" ? 3 : 0)
            }
        }
    }

    func testCancelKeepsPartialAndDiscardPreservesOtherModels() async throws {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [FixtureProtocol.self]
        let nano = CheckpointInstaller(model: .nano, root: root)
        let flash = CheckpointInstaller(model: .flash, root: root)
        for folder in [nano.stage, flash.stage, flash.destination] {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        }
        let target = nano.stage.appendingPathComponent("stall")
        let partial = target.appendingPathExtension("part")
        try Data("abc".utf8).write(to: partial)
        let transfer = Task {
            try await CheckpointTransfer.fetch(.init(.nano, "stall", 6, digest), to: target, configuration: config) { _ in }
        }
        try await Task.sleep(for: .milliseconds(50))
        transfer.cancel()
        do {
            try await transfer.value
            XCTFail("Cancelled transfer completed")
        } catch { XCTAssertEqual(partial.byteCount, 3) }
        let downloads = ModelDownloads(root: root)
        XCTAssertEqual(downloads.resumable, [.nano, .flash])
        downloads.discardPartial(.nano)
        XCTAssertEqual(downloads.resumable, [.flash])
        XCTAssertTrue(FileManager.default.fileExists(atPath: flash.destination.path))
    }

    func testCatalogAndSpaceCheck() throws {
        XCTAssertEqual(ChatModel.nano.requiredGiB(systemMemoryGiB: 24), 67)
        XCTAssertEqual(ChatModel.nano.requiredGiB(systemMemoryGiB: 48), 40)
        XCTAssertEqual(ChatModel.flash.requiredGiB(systemMemoryGiB: 48), 110)
        for model in ChatModel.allCases {
            let item = CheckpointInstaller(model: model, root: root)
            XCTAssertThrowsError(try item.checkSpace(available: 1024))
            XCTAssertNoThrow(try item.checkSpace(available: model.requiredGiB << 30))
            XCTAssertEqual(model.files.filter { $0.name.hasSuffix(".safetensors") }.count, model == .nano ? 8 : 40)
            XCTAssertEqual(Set(model.files.map(\.name)).count, model.files.count)
            XCTAssertTrue(model.files.allSatisfy { $0.sha256.count == 64 && $0.size > 0 && $0.url.path.contains($0.source!.revision) })
            XCTAssertEqual(model.files.first { $0.name == "tokenizer.json" }?.source, .nano)
        }
    }

    func testInstallNanoFromPartialFiles() async throws {
        let item = CheckpointInstaller(model: .nano, root: root)
        let payload = item.stage.appendingPathComponent("payload")
        try FileManager.default.createDirectory(at: payload, withIntermediateDirectories: true)
        var files: [CheckpointFile] = []
        for (name, value) in ["config.json": "{}", "tokenizer.json": "{}", "weights.safetensors": "abc",
                              "model.safetensors.index.json": #"{"weight_map":{"a":"weights.safetensors"}}"#] {
            let file = payload.appendingPathComponent(name + ".part")
            try Data(value.utf8).write(to: file)
            files.append(.init(.nano, name, file.byteCount, try CheckpointTransfer.digest(file)))
        }
        try await item.install(files: files, availableBytes: ChatModel.nano.requiredGiB << 30) { _ in }
        XCTAssertTrue(item.installed)
        XCTAssertFalse(item.hasPartial)
        XCTAssertNoThrow(try item.validate(item.destination))
    }

    func testMissingFilesPreventLoadAndCanBeRestored() throws {
        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let folder = try installStub(.nano)
        let app = makeApp(suite)
        defer { app.shutdown() }
        let downloads = app.downloads
        downloads.isPresented = true
        for name in ["config.json", "tokenizer.json", "model.safetensors", "model.safetensors.index.json"] {
            XCTAssertEqual(downloads.installed[.nano]?.path, folder.path)
            XCTAssertTrue(app.readyDownloadNames.contains(ChatModel.nano.label))
            let file = folder.appendingPathComponent(name)
            let contents = try Data(contentsOf: file)
            try FileManager.default.removeItem(at: file)
            app.loadDownloadedModel(.nano)   // removed after the sheet was opened
            XCTAssertTrue(downloads.isPresented)
            XCTAssertEqual(app.loadState, .idle)
            XCTAssertNil(downloads.installed[.nano])
            XCTAssertNotNil(downloads.incomplete[.nano])
            XCTAssertFalse(app.readyDownloadNames.contains(ChatModel.nano.label))
            try contents.write(to: file)
            downloads.refresh()
            XCTAssertNil(downloads.incomplete[.nano])
        }
    }

    func testIncompleteDestinationNeverCountsAsSuccessOrGetsOverwritten() async throws {
        let item = CheckpointInstaller(model: .nano, root: root)
        let folder = try installStub(.nano)
        let downloads = ModelDownloads(root: root)
        let shard = folder.appendingPathComponent("model.safetensors")
        try Data().write(to: shard)
        downloads.isPresented = true
        XCTAssertNil(downloads.installed[.nano])
        XCTAssertNotNil(downloads.incomplete[.nano])
        do {
            try await item.install(files: []) { _ in }
            XCTFail("Accepted an empty shard")
        } catch { XCTAssertEqual(error.localizedDescription, item.incompleteMessage) }
        XCTAssertTrue(FileManager.default.fileExists(atPath: shard.path))
        XCTAssertFalse(item.hasPartial)
        try FileManager.default.moveItem(at: folder, to: root.appendingPathComponent("saved"))
        downloads.refresh()
        XCTAssertNil(downloads.incomplete[.nano])
        XCTAssertNil(downloads.installed[.nano])
    }

    func testNanoRejectsTruncatedCatalogShard() throws {
        let folder = try installStub(.nano)
        let shard = try XCTUnwrap(ChatModel.nano.files.first { $0.name.hasSuffix(".safetensors") })
        try Data(count: 12).write(to: folder.appendingPathComponent(shard.name))
        try JSONSerialization.data(withJSONObject: ["weight_map": ["a": shard.name]])
            .write(to: folder.appendingPathComponent("model.safetensors.index.json"))
        XCTAssertFalse(CheckpointInstaller(model: .nano, root: root).installed)
    }

    func testFlashRequiresCompletePackedExperts() throws {
        let folder = try installStub(.flash)
        let packed = folder.appendingPathComponent("packed_experts")
        let downloads = ModelDownloads(root: root)
        XCTAssertEqual(downloads.installed[.flash]?.path, folder.path)
        var manifest = try PackedManifest.load(directory: packed.path)
        let layer = try XCTUnwrap(manifest.layer(11))
        let file = packed.appendingPathComponent(layer.file)
        try Data(count: layer.fileBytes - 1).write(to: file)
        XCTAssertNil(downloads.installedURL(.flash))
        try FileManager.default.removeItem(at: file)
        XCTAssertNil(downloads.installedURL(.flash))
        try Data(count: layer.fileBytes).write(to: file)
        XCTAssertNotNil(downloads.installedURL(.flash))
        manifest.layers["11"] = nil
        try manifest.save(directory: packed.path)
        XCTAssertNil(downloads.installedURL(.flash))
        try FileManager.default.removeItem(at: packed)
        XCTAssertNil(downloads.installedURL(.flash))
        XCTAssertNotNil(downloads.incomplete[.flash])
    }

    func testFlashSplitShardsAndResume() async throws {
        let item = CheckpointInstaller(model: .flash, root: root)
        let payload = item.stage.appendingPathComponent("payload")
        try FileManager.default.createDirectory(at: payload, withIntermediateDirectories: true)
        for name in ["config.json", "tokenizer.json"] {
            try Data("{}".utf8).write(to: payload.appendingPathComponent(name))
        }
        var files: [CheckpointFile] = []
        var map: [String: String] = [:]
        for half in 1...2 {
            let prefix = "model.layers.11.mlp.experts.w\(half)."
            let name = "part\(half).safetensors"
            let partial = item.stage.appendingPathComponent(name + ".part")
            let scales: [UInt16] = [0, 0x3800, 0x3f80, 0, 0x3800, 0x3f80, 0x3800, 0]
            let entries: [SafetensorsWriter.Entry] = [
                .init(name: prefix + "weight", dtype: .u32, shape: [2, 4, 1], data: Data(0..<32)),
                .init(name: prefix + "rscale", dtype: .bf16, shape: [2, 4], data: scales.withUnsafeBytes { Data($0) }),
                .init(name: prefix + "oqh_signs", dtype: .bf16, shape: [1], data: Data([0, 1]))
            ]
            for e in entries { map[e.name] = name }
            try SafetensorsWriter.write(entries, to: partial.path, dataStartModulo: 1)
            files.append(.init(.flash, name, partial.byteCount, try CheckpointTransfer.digest(partial)))
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": map])
            .write(to: item.stage.appendingPathComponent("model.safetensors.index.json"))
        // Force a failure after processing the first half, then resume from disk.
        let second = files[1]
        files[1] = .init(.flash, second.name, second.size, "wrong")
        let part = item.stage.appendingPathComponent(second.name + ".part")
        let saved = try Data(contentsOf: part)
        do {
            try await item.install(files: files, expectedLayers: 1, availableBytes: 110 << 30) { _ in }
            XCTFail("Accepted bad checksum")
        } catch { XCTAssertFalse(item.installed) }
        XCTAssertGreaterThan(payload.appendingPathComponent("resident-01.safetensors").byteCount, 0)
        files[1] = second
        try saved.write(to: part)
        try await item.install(files: files, expectedLayers: 1, availableBytes: 110 << 30) { _ in }
        XCTAssertFalse(item.hasPartial)
        let packed = item.destination.appendingPathComponent("packed_experts")
        let layer = try XCTUnwrap(PackedManifest.load(directory: packed.path).layer(11))
        let bytes = try Data(contentsOf: packed.appendingPathComponent(layer.file))
        XCTAssertEqual(layer.fileBytes, bytes.count)
        let indices = try XCTUnwrap(layer.segment("w1.row_idx")).offset
        XCTAssertEqual(Array(bytes[indices..<(indices + 6)]), [1, 0, 2, 0, 255, 255])
        let weights = try XCTUnwrap(layer.segment("w1.weight")).offset
        XCTAssertEqual(Array(bytes[weights..<(weights + 8)]), Array(4..<12))
        let reader = try SafetensorsReader(path: item.destination.path)
        XCTAssertEqual(reader.tensorNames.count, 2)
        XCTAssertTrue(reader.tensorNames.allSatisfy { $0.hasSuffix("oqh_signs") })
    }

    func testLoadDownloadedFlashAndSwitchBack() async throws {
        let downloads = ModelDownloads(root: root)
        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let state = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats")),
                             defaults: UserDefaults(suiteName: suite)!, sampleMemory: false, downloads: downloads,
                             systemMemoryGiB: 48, gpuSafeBudgetGiB: 34) {
            MockBackend()
        }
        defer { state.shutdown() }
        state.apiServerEnabled = false
        for model in [ChatModel.flash, .nano] {
            let folder = try installStub(model)
            let packed = folder.appendingPathComponent("packed_experts")
            downloads.isPresented = true
            state.loadDownloadedModel(model)
            for _ in 0..<100 where state.loadState.isLoading { try await Task.sleep(for: .milliseconds(5)) }
            XCTAssertTrue(state.loadState.isReady)
            XCTAssertFalse(downloads.isPresented)
            XCTAssertEqual(state.modelPath, folder.path)
            XCTAssertEqual(state.loadedConfiguration?.packedExpertsPath, model == .flash ? packed.path : nil)
            XCTAssertEqual(state.loadedConfiguration?.ramBudgetGB, model == .flash ? min(32, state.gpuSafeBudgetGiB) : nil)
        }
    }

    func testMemoryGuidanceAcrossHardwareTiers() {
        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }

        let mac16 = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats16")),
                             defaults: UserDefaults(suiteName: suite)!, sampleMemory: false,
                             downloads: ModelDownloads(root: root),
                             systemMemoryGiB: 16, gpuSafeBudgetGiB: 12) { MockBackend() }
        defer { mac16.shutdown() }
        XCTAssertFalse(mac16.nanoFitsResident)
        let nano16 = mac16.memoryGuidance(for: .nano)
        XCTAssertNotNil(nano16)
        XCTAssertEqual(nano16?.isWarning, true)
        XCTAssertTrue(nano16?.message.contains("16 GB") == true)
        XCTAssertTrue(nano16?.message.contains("Stream experts from SSD (LFRU)") == true)
        let flash16 = mac16.memoryGuidance(for: .flash)
        XCTAssertNotNil(flash16)
        XCTAssertEqual(flash16?.isWarning, true)
        XCTAssertTrue(flash16?.message.contains("12 GiB") == true)

        let mac32 = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats32")),
                             defaults: UserDefaults(suiteName: suite)!, sampleMemory: false,
                             downloads: ModelDownloads(root: root),
                             systemMemoryGiB: 32, gpuSafeBudgetGiB: 22) { MockBackend() }
        defer { mac32.shutdown() }
        XCTAssertFalse(mac32.nanoFitsResident)
        let nano32 = mac32.memoryGuidance(for: .nano)
        XCTAssertNotNil(nano32)
        XCTAssertEqual(nano32?.isWarning, true)
        XCTAssertTrue(nano32?.message.contains("32 GB") == true)
        let flash32 = mac32.memoryGuidance(for: .flash)
        XCTAssertNotNil(flash32)
        XCTAssertEqual(flash32?.isWarning, false)
        XCTAssertTrue(flash32?.message.contains("87.8 GiB") == true)

        let mac48 = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats48")),
                             defaults: UserDefaults(suiteName: suite)!, sampleMemory: false,
                             downloads: ModelDownloads(root: root),
                             systemMemoryGiB: 48, gpuSafeBudgetGiB: 34) { MockBackend() }
        defer { mac48.shutdown() }
        XCTAssertTrue(mac48.nanoFitsResident)
        XCTAssertNil(mac48.memoryGuidance(for: .nano))
        XCTAssertNil(mac48.memoryGuidance(for: .flash))
    }

    func testLoadDownloadedNanoGuardrailOnLowRAMMac() async throws {
        let downloads = ModelDownloads(root: root)
        let folder = try installStub(.nano)

        // 32 GB Mac without packed experts: switch to SSD streaming, do not attempt resident load.
        let lowSuite = UUID().uuidString
        defer { UserDefaults(suiteName: lowSuite)?.removePersistentDomain(forName: lowSuite) }
        let lowRAM = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats-low")),
                              defaults: UserDefaults(suiteName: lowSuite)!, sampleMemory: false, downloads: downloads,
                              systemMemoryGiB: 32, gpuSafeBudgetGiB: 22, packedRoot: root) { MockBackend() }
        defer { lowRAM.shutdown() }
        lowRAM.apiServerEnabled = false
        lowRAM.isInspectorVisible = false
        downloads.isPresented = true
        lowRAM.loadDownloadedModel(.nano)
        XCTAssertEqual(lowRAM.selectedModel, .nano)
        XCTAssertEqual(lowRAM.modelPath, folder.path)
        XCTAssertTrue(lowRAM.useNVMeStreaming)
        XCTAssertEqual(lowRAM.nvmePackScope, .all)
        XCTAssertLessThanOrEqual(lowRAM.ramBudgetGB, lowRAM.gpuSafeBudgetGiB)
        XCTAssertEqual(lowRAM.ramBudgetGB, 22)
        XCTAssertFalse(downloads.isPresented)
        XCTAssertTrue(lowRAM.isInspectorVisible)
        XCTAssertEqual(lowRAM.loadState, .idle)
        XCTAssertFalse(lowRAM.nvmeStreamingReady)
        XCTAssertNotNil(lowRAM.nvmeLoadBlocker)

        // 48 GB Mac: load resident as before.
        let highSuite = UUID().uuidString
        defer { UserDefaults(suiteName: highSuite)?.removePersistentDomain(forName: highSuite) }
        let highRAM = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats-high")),
                               defaults: UserDefaults(suiteName: highSuite)!, sampleMemory: false, downloads: downloads,
                               systemMemoryGiB: 48, gpuSafeBudgetGiB: 34) { MockBackend() }
        defer { highRAM.shutdown() }
        highRAM.apiServerEnabled = false
        downloads.isPresented = true
        highRAM.loadDownloadedModel(.nano)
        for _ in 0..<100 where highRAM.loadState.isLoading { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(highRAM.loadState.isReady)
        XCTAssertFalse(highRAM.useNVMeStreaming)
        XCTAssertNil(highRAM.loadedConfiguration?.packedExpertsPath)
        XCTAssertFalse(downloads.isPresented)
    }

    func testLoadDownloadedFlashClampsRAMBudget() async throws {
        let downloads = ModelDownloads(root: root)
        _ = try installStub(.flash)

        let suite24 = UUID().uuidString
        defer { UserDefaults(suiteName: suite24)?.removePersistentDomain(forName: suite24) }
        let mac24 = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats-f24")),
                             defaults: UserDefaults(suiteName: suite24)!, sampleMemory: false, downloads: downloads,
                             systemMemoryGiB: 24, gpuSafeBudgetGiB: 16) { MockBackend() }
        defer { mac24.shutdown() }
        mac24.apiServerEnabled = false
        mac24.loadDownloadedModel(.flash)
        for _ in 0..<100 where mac24.loadState.isLoading { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(mac24.loadState.isReady)
        XCTAssertTrue(mac24.useNVMeStreaming)
        XCTAssertEqual(mac24.ramBudgetGB, 16)
        XCTAssertEqual(mac24.loadedConfiguration?.ramBudgetGB, 16)

        let suite64 = UUID().uuidString
        defer { UserDefaults(suiteName: suite64)?.removePersistentDomain(forName: suite64) }
        let mac64 = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats-f64")),
                             defaults: UserDefaults(suiteName: suite64)!, sampleMemory: false, downloads: downloads,
                             systemMemoryGiB: 64, gpuSafeBudgetGiB: 46) { MockBackend() }
        defer { mac64.shutdown() }
        mac64.apiServerEnabled = false
        mac64.loadDownloadedModel(.flash)
        for _ in 0..<100 where mac64.loadState.isLoading { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(mac64.loadState.isReady)
        XCTAssertTrue(mac64.useNVMeStreaming)
        XCTAssertEqual(mac64.ramBudgetGB, 32)
        XCTAssertEqual(mac64.loadedConfiguration?.ramBudgetGB, 32)
    }

    func testPublishedMetadata() async throws {
        guard ProcessInfo.processInfo.environment["CHATPORTEUR_TEST_DOWNLOAD"] == "1" else {
            throw XCTSkip("Opt in to download metadata and tokenizer from Hugging Face")
        }
        var names = Set<URL>()
        for file in ChatModel.allCases.flatMap(\.files) where !file.name.hasSuffix(".safetensors") {
            guard names.insert(file.url).inserted else { continue }
            let target = root.appendingPathComponent(file.source!.rawValue + "-" + file.name)
            try await CheckpointTransfer.fetch(file, to: target) { _ in }
            XCTAssertEqual(target.byteCount, file.size)
            if file.name == "tokenizer.json" {
                let partial = target.appendingPathExtension("part")
                try FileManager.default.moveItem(at: target, to: partial)
                let handle = try FileHandle(forWritingTo: partial)
                try handle.truncate(atOffset: UInt64(file.size - 1048576))
                try handle.close()
                try await CheckpointTransfer.fetch(file, to: target) { _ in }
                XCTAssertEqual(target.byteCount, file.size)
            }
        }

        // Keep the published Flash tensor names and shard boundaries, with tiny
        // synthetic values. Exercise the full 40-shard install without 106 GiB of I/O.
        let installer = CheckpointInstaller(model: .flash, root: root)
        let payload = installer.stage.appendingPathComponent("payload")
        try FileManager.default.createDirectory(at: payload, withIntermediateDirectories: true)
        for (remote, local) in [("nano-tokenizer.json", "tokenizer.json"), ("flash-config.json", "config.json")] {
            try FileManager.default.moveItem(at: root.appendingPathComponent(remote), to: payload.appendingPathComponent(local))
        }
        let source = root.appendingPathComponent("flash-model.safetensors.index.json")
        let data = try Data(contentsOf: source)
        try data.write(to: installer.stage.appendingPathComponent("model.safetensors.index.json"))
        let index = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let map = try XCTUnwrap(index["weight_map"] as? [String: String])
        var files: [CheckpointFile] = []
        for shard in ChatModel.flash.files where shard.name.hasSuffix(".safetensors") {
            let url = installer.stage.appendingPathComponent(shard.name + ".part")
            let entries = map.filter { $0.value == shard.name }.keys.map { name -> SafetensorsWriter.Entry in
                if name.hasSuffix(".weight") {
                    return .init(name: name, dtype: .u32, shape: [1, 16, 1], data: Data(count: 64))
                }
                return .init(name: name, dtype: .bf16, shape: [1, 16], data: Data(repeating: 0x3f, count: 32))
            }
            try SafetensorsWriter.write(entries, to: url.path)
            files.append(.init(.flash, shard.name, url.byteCount, try CheckpointTransfer.digest(url)))
        }
        try await installer.install(files: files, availableBytes: 110 << 30) { _ in }
        XCTAssertTrue(installer.installed)
        XCTAssertFalse(installer.hasPartial)
    }

    // MARK: Nano's original weights

    nonisolated private static func finishStub(_ folder: URL) throws {
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data("{}".utf8).write(to: folder.appendingPathComponent(name))
        }
        try Data(#"{"weight_map":{"a":"model.safetensors"}}"#.utf8).write(to: folder.appendingPathComponent("model.safetensors.index.json"))
    }

    /// Mistral's files are taken apart one by one, and none is kept.
    func testInstallOriginalNanoFromPartialFiles() async throws {
        let item = CheckpointInstaller(.nanoOriginal, root: root)
        try FileManager.default.createDirectory(at: item.stage.appendingPathComponent("payload"), withIntermediateDirectories: true)
        let shards: [[SafetensorsWriter.Entry]] = [
            [.init(name: "layers.0.attention_norm.weight", dtype: .bf16, shape: [4], data: Data(repeating: 1, count: 8)),
             .init(name: "layers.0.experts.0.w1.weight", dtype: .u8, shape: [32, 16], data: Data(repeating: 2, count: 512)),
             .init(name: "layers.0.experts.0.w1.weight_scale", dtype: .u8, shape: [32, 1], data: Data(repeating: 3, count: 32))],
            [.init(name: "layers.0.experts.0.w2.weight", dtype: .u8, shape: [32, 16], data: Data(repeating: 4, count: 512)),
             .init(name: "layers.0.experts.0.w2.weight_scale", dtype: .u8, shape: [32, 1], data: Data(repeating: 5, count: 32)),
             .init(name: "norm.weight", dtype: .bf16, shape: [4], data: Data(repeating: 6, count: 8))],
        ]
        var map: [String: String] = [:], files: [CheckpointFile] = []
        func add(_ name: String, in folder: URL, _ write: (URL) throws -> Void) throws {
            let part = folder.appendingPathComponent(name + ".part")
            try write(part)
            files.append(.init(item.checkpoint.repository, revision: "r", name, part.byteCount, try CheckpointTransfer.digest(part)))
        }
        for (i, shard) in shards.enumerated() { for e in shard { map[e.name] = "consolidated-\(i).safetensors" } }
        try add("consolidated.safetensors.index.json", in: item.stage) {
            try JSONSerialization.data(withJSONObject: ["weight_map": map]).write(to: $0)
        }
        for (i, shard) in shards.enumerated() {
            try add("consolidated-\(i).safetensors", in: item.stage) { try SafetensorsWriter.write(shard, to: $0.path) }
        }
        nonisolated(unsafe) var failing = true
        func install() async throws {
            try await item.install(files: files, expectedLayers: 1, availableBytes: 80 << 30, finishOriginal: { index, rest, folder in
                XCTAssertEqual(index.lastPathComponent, "consolidated.safetensors.index.json")
                XCTAssertEqual(try rest.map { try SafetensorsReader(path: $0.path).tensorNames }, [["layers.0.attention_norm.weight"], ["norm.weight"]])
                for i in 0..<2 {
                    XCTAssertFalse(FileManager.default.fileExists(atPath: item.stage.appendingPathComponent("consolidated-\(i).safetensors").path))
                }
                try Self.finishStub(folder)
                guard !failing else { throw InstallError("stopped") }
                let packed = folder.appendingPathComponent("packed_experts"), file = packed.appendingPathComponent("layer_00.bin")
                XCTAssertEqual(try Data(contentsOf: file).prefix(1088),
                               Data(repeating: 2, count: 512) + Data(repeating: 3, count: 32) + Data(repeating: 4, count: 512) + Data(repeating: 5, count: 32))
                let layer = PackedLayer(layerIdx: 0, file: "layer_00.bin", numExperts: 1, recordBytes: 4096, payloadBytes: 1088, mode: "mxfp4",
                                        bits: 4, groupSize: 32, inputDims: 32, hiddenDims: 32, segments: [])
                try PackedManifest(layers: [0: layer]).save(directory: packed.path)
            }) { _ in }
        }
        // Stopped at the very end: the second attempt has nothing left to download.
        do { try await install(); XCTFail("ignored the error") } catch {}
        XCTAssertTrue(item.hasPartial)
        failing = false
        try await install()
        XCTAssertFalse(item.hasPartial)
        XCTAssertNoThrow(try item.validate(item.destination, expectedLayers: 1))
        XCTAssertFalse(item.installed, "28 layers are expected")
        XCTAssertThrowsError(try item.checkSpace(available: 79 << 30))
    }

    /// Downloads and installs the real 59 GiB into the folder `CHATPORTEUR_ORIGINAL_NANO`. Running it again resumes.
    func testRealOriginalNano() async throws {
        guard let folder = ProcessInfo.processInfo.environment["CHATPORTEUR_ORIGINAL_NANO"] else {
            throw XCTSkip("CHATPORTEUR_ORIGINAL_NANO is not set")
        }
        let item = CheckpointInstaller(.nanoOriginal, root: URL(fileURLWithPath: folder))
        nonisolated(unsafe) var last = ""
        try await item.install(files: item.checkpoint.files) { p in
            let line = "\(p.message) \(p.received >> 30)/\(p.total >> 30) GiB"
            if line != last { last = line; print(Date(), line); fflush(stdout) }
        }
        XCTAssertTrue(item.installed)
        XCTAssertFalse(item.hasPartial)
    }

    private func installOriginalStub() throws -> URL {
        let folder = CheckpointInstaller(.nanoOriginal, root: root).destination, packed = folder.appendingPathComponent("packed_experts")
        try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
        try Self.finishStub(folder)
        var layers = [Int: PackedLayer]()
        for i in 0..<28 {
            let layer = PackedLayer(layerIdx: i, file: "layer_\(i).bin", numExperts: 1, recordBytes: 4096, payloadBytes: 4096, mode: "mxfp4",
                                    bits: 4, groupSize: 32, inputDims: 64, hiddenDims: 64, segments: [])
            try Data(count: layer.fileBytes).write(to: packed.appendingPathComponent(layer.file))
            layers[i] = layer
        }
        try PackedManifest(layers: layers).save(directory: packed.path)
        return folder
    }

    func testTheToggleChoosesWhichNanoIsOfferedAndLoaded() async throws {
        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let usual = try installStub(.nano), original = try installOriginalStub()
        let app = makeApp(suite)
        defer { app.shutdown() }
        let downloads = app.downloads
        func load() async throws {
            app.loadDownloadedModel(.nano)
            for _ in 0..<100 where app.loadState.isLoading { try await Task.sleep(for: .milliseconds(5)) }
            XCTAssertTrue(app.loadState.isReady)
        }
        XCTAssertFalse(downloads.offersOriginalNano)
        XCTAssertEqual(downloads.installed[.nano]?.path, usual.path)
        try await load()
        XCTAssertFalse(app.useNVMeStreaming)

        downloads.offerOriginalNano(true)
        XCTAssertEqual(downloads.checkpoint(for: .nano), .nanoOriginal)
        XCTAssertEqual(downloads.checkpoint(for: .flash), .flash)
        XCTAssertEqual(downloads.installed[.nano]?.path, original.path)
        XCTAssertEqual(app.modelPath, usual.path, "the toggle alone changes nothing that is loaded")
        XCTAssertNil(app.memoryGuidance(for: .nano))
        try await load()
        XCTAssertEqual(app.modelPath, original.path)
        XCTAssertTrue(app.useNVMeStreaming, "even on a Mac that keeps the 2-bit Nano in memory")
        XCTAssertEqual(app.ramBudgetGB, 32)
        XCTAssertEqual(app.loadedConfiguration?.packedExpertsPath, original.appendingPathComponent("packed_experts").path)

        // The next launch goes on with the original weights, whatever the toggle says later.
        app.loadsModelAtLaunch = true
        let next = makeApp(suite)
        defer { next.shutdown() }
        XCTAssertTrue(next.downloads.offersOriginalNano)
        next.downloads.offerOriginalNano(false)
        next.loadLastUsedModel()
        for _ in 0..<100 where next.loadState.isLoading { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(next.modelPath, original.path)
        XCTAssertTrue(next.loadState.isReady)
        next.loadDownloadedModel(.nano)
        XCTAssertEqual(next.modelPath, usual.path)
        XCTAssertFalse(next.useNVMeStreaming)
    }

    func testTheOriginalWeightsAreOfferedWhenOnlyTheyAreHere() throws {
        XCTAssertFalse(ModelDownloads(root: root).offersOriginalNano)
        let item = CheckpointInstaller(.nanoOriginal, root: root)
        try FileManager.default.createDirectory(at: item.stage, withIntermediateDirectories: true)
        let paused = ModelDownloads(root: root)
        XCTAssertTrue(paused.offersOriginalNano)
        XCTAssertEqual(paused.resumable, [.nano])
        paused.discardPartial(.nano)
        XCTAssertFalse(item.hasPartial)
        _ = try installOriginalStub()
        XCTAssertNotNil(ModelDownloads(root: root).installed[.nano])
        _ = try installStub(.nano)
        XCTAssertFalse(ModelDownloads(root: root).offersOriginalNano)

        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let small = makeApp(suite, memoryGiB: 24)
        defer { small.shutdown() }
        small.downloads.offerOriginalNano(true)
        XCTAssertTrue(try XCTUnwrap(small.memoryGuidance(for: .nano)).message.contains("too little"))
    }

    func testTheOriginalCatalog() {
        let c = Checkpoint.nanoOriginal
        XCTAssertEqual(c.downloadGiB, 59)
        XCTAssertEqual(c.files.filter { $0.name.hasSuffix(".safetensors") }.count, 4)
        XCTAssertEqual(Set(c.files.map(\.name)).count, c.files.count)
        XCTAssertTrue(c.files.allSatisfy { $0.sha256.count == 64 && $0.size > 0 })
        XCTAssertTrue(c.files.filter { $0.name.hasPrefix("consolidated") }.allSatisfy { $0.url.path.contains(c.revision) })
        XCTAssertEqual(Set(Checkpoint.allCases.map(\.folder)).count, 3)
    }

    private func installStub(_ model: ChatModel) throws -> URL {
        let folder = CheckpointInstaller(model: model, root: root).destination
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            try Data("{}".utf8).write(to: folder.appendingPathComponent(name))
        }
        try Data(#"{"weight_map":{"a":"model.safetensors"}}"#.utf8)
            .write(to: folder.appendingPathComponent("model.safetensors.index.json"))
        if model == .flash {
            let packed = folder.appendingPathComponent("packed_experts")
            try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
            var layers = [Int: PackedLayer]()
            for i in 0..<36 {
                let layer = PackedLayer(layerIdx: i, file: "layer_\(i).bin", numExperts: 1, recordBytes: 4096,
                                        payloadBytes: 4096, mode: "oqh2", bits: 2, groupSize: 64,
                                        inputDims: 64, hiddenDims: 64, segments: [])
                try Data(count: layer.fileBytes).write(to: packed.appendingPathComponent(layer.file))
                layers[i] = layer
            }
            try PackedManifest(layers: layers).save(directory: packed.path)
        }
        return folder
    }

    private func makeApp(_ suite: String, memoryGiB: Double = 48) -> AppState {
        let app = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats-\(suite)")),
                           defaults: UserDefaults(suiteName: suite)!, sampleMemory: false,
                           downloads: ModelDownloads(root: root), systemMemoryGiB: memoryGiB,
                           gpuSafeBudgetGiB: memoryGiB * 0.7, packedRoot: root) { MockBackend() }
        app.apiServerEnabled = false
        return app
    }

    /// Streaming and the context window can be set before the first load, and Load keeps what was chosen.
    func testAFinishedDownloadSetsTheFolderAndLoadKeepsTheSettings() async throws {
        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let app = makeApp(suite)
        defer { app.shutdown() }
        XCTAssertTrue(app.needsModelFolder)
        let folder = try installStub(.nano)
        app.downloads.onInstalled?(.nano)
        XCTAssertEqual(app.modelPath, folder.path)
        XCTAssertFalse(app.useNVMeStreaming)
        XCTAssertEqual(app.setupStage, .downloaded(.nano), "the guide still offers Load")
        XCTAssertEqual(app.loadState, .idle)

        app.useNVMeStreaming = true
        app.maxContext = 16_384
        app.loadDownloadedModel(.nano)
        XCTAssertTrue(app.useNVMeStreaming, "Load must not turn streaming off again")
        XCTAssertFalse(app.loadState.isLoading, "no packed experts yet")
        XCTAssertEqual(app.setupStage, .downloaded(.nano))

        try writeStubPack(to: app.resolvedPackedExpertsPath)
        app.loadDownloadedModel(.nano)
        for _ in 0..<200 where app.loadState.isLoading { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertTrue(app.loadState.isReady)
        XCTAssertEqual(app.loadedConfiguration?.maxContext, 16_384)
        XCTAssertNotNil(app.loadedConfiguration?.packedExpertsPath)
        XCTAssertNil(app.setupStage)
        await app.unload().value
        XCTAssertNil(app.setupStage, "the setup is over after the first load")
    }

    func testTheSetupContinuesAfterARelaunch() throws {
        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let folder = try installStub(.nano)
        for _ in 0..<2 {
            let app = makeApp(suite)
            defer { app.shutdown() }
            app.loadLastUsedModel()
            XCTAssertEqual(app.modelPath, folder.path)
            XCTAssertEqual(app.setupStage, .downloaded(.nano))
            XCTAssertEqual(app.loadState, .idle)
        }
    }

    /// A message loads the model too, so a Mac that is too small for Nano must stream from the start.
    func testASmallMacStreamsADownloadedNanoFromTheStart() throws {
        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let app = makeApp(suite, memoryGiB: 24)
        defer { app.shutdown() }
        _ = try installStub(.nano)
        app.downloads.onInstalled?(.nano)
        XCTAssertTrue(app.useNVMeStreaming)
        XCTAssertEqual(app.nvmePackScope, .all)
        XCTAssertLessThanOrEqual(app.ramBudgetGB, app.gpuSafeBudgetGiB)
        XCTAssertFalse(app.acceptsMessages, "nothing is packed yet")

        app.useNVMeStreaming = false
        app.loadDownloadedModel(.nano)
        XCTAssertTrue(app.useNVMeStreaming)
        XCTAssertEqual(app.loadState, .idle)
    }

    func testADownloadNeverReplacesAChosenFolderOrTheSelectedModel() throws {
        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        let app = makeApp(suite)
        defer { app.shutdown() }
        _ = try installStub(.flash)
        app.downloads.onInstalled?(.flash)
        XCTAssertEqual(app.selectedModel, .nano)
        XCTAssertTrue(app.needsModelFolder)
        app.modelPath = "/somewhere"
        _ = try installStub(.nano)
        app.downloads.onInstalled?(.nano)
        XCTAssertEqual(app.modelPath, "/somewhere")
        XCTAssertNil(app.setupStage)
    }

    /// The welcome screen follows the download from the first click to Load Model.
    func testSetupStageFollowsTheDownload() throws {
        let suite = UUID().uuidString
        defer { UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite) }
        func stage() -> SetupStage? {
            let app = AppState(store: ConversationStore(directory: root.appendingPathComponent("chats-setup")),
                               defaults: UserDefaults(suiteName: suite)!, sampleMemory: false,
                               downloads: ModelDownloads(root: root), systemMemoryGiB: 48, gpuSafeBudgetGiB: 34,
                               packedRoot: root) { MockBackend() }
            defer { app.shutdown() }
            return app.setupStage
        }
        XCTAssertEqual(stage(), .chooseModel)
        let nano = CheckpointInstaller(model: .nano, root: root)
        try FileManager.default.createDirectory(at: nano.stage, withIntermediateDirectories: true)
        XCTAssertEqual(stage(), .paused(.nano))
        try FileManager.default.createDirectory(at: nano.destination, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: nano.destination.appendingPathComponent("model.safetensors.index.json"))
        guard case .failed(.nano, _) = stage() else { return XCTFail("An index alone is not a checkpoint") }
        _ = try installStub(.nano)
        XCTAssertEqual(stage(), .downloaded(.nano))
        UserDefaults(suiteName: suite)!.set("/somewhere", forKey: "modelPath")
        XCTAssertNil(stage(), "a chosen folder ends the setup")
    }

    func testDownloadFacts() {
        XCTAssertEqual(ChatModel.nano.downloadGiB, 36)
        XCTAssertEqual(ChatModel.nano.downloadTime, "about 1 hour at 100 Mbit/s")
        XCTAssertEqual(ChatModel.flash.downloadTime, "about 2.5 hours at 100 Mbit/s")
        XCTAssertNotNil(ModelDownloads(root: root.appendingPathComponent("not/there/yet")).freeGiB)
    }

    func testLegacySettingsAreCopiedOnceAndNeverOverwrite() {
        let suite = UUID().uuidString, defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        defaults.set(8_192, forKey: "maxContext")
        LegacySettings.copyIfNeeded(["maxContext": 65_536, "dictation.enabled": true], to: defaults)
        XCTAssertEqual(defaults.integer(forKey: "maxContext"), 8_192)
        XCTAssertTrue(defaults.bool(forKey: "dictation.enabled"))
        defaults.removeObject(forKey: "dictation.enabled")
        LegacySettings.copyIfNeeded(["dictation.enabled": true], to: defaults)
        XCTAssertFalse(defaults.bool(forKey: "dictation.enabled"), "only the first launch copies")
    }
}
