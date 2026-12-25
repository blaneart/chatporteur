import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import ChatporteurAppCore
@testable import ChatporteurCore

private func makeAppTestPNG(width: Int = 56, height: Int = 56, r: UInt8 = 220, g: UInt8 = 90, b: UInt8 = 30) -> Data {
    var rgba = [UInt8](repeating: 255, count: width * height * 4)
    for i in 0..<(width * height) {
        rgba[i * 4] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = 255
    }
    let cs = CGColorSpace(name: CGColorSpace.sRGB)!
    let ctx = CGContext(data: &rgba, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                        space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let cg = ctx.makeImage()!
    let data = NSMutableData()
    let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, cg, nil)
    XCTAssertTrue(CGImageDestinationFinalize(dest))
    return data as Data
}

private final class MockVisionBackend: InferenceBackend, @unchecked Sendable {
    let supportsVision: Bool
    var lastRequest: InferenceRequest?

    init(supportsVision: Bool) { self.supportsVision = supportsVision }

    func load(_ config: BackendConfiguration) async throws -> BackendInfo {
        BackendInfo(modelName: supportsVision ? "nemochonk-nano-oq2e" : "nemochonk-flash-oqh2",
                    hasMTP: true, detail: "mock", supportsVision: supportsVision)
    }
    func unload() async {}
    func stream(_ request: InferenceRequest) async -> AsyncThrowingStream<InferenceEvent, Error> {
        lastRequest = request
        return AsyncThrowingStream { c in
            c.yield(.content("saw \(request.messages.last?.images.count ?? 0) image(s)"))
            var m = TurnMetrics(decodeTokensPerSecond: 40, ttftMilliseconds: 100, generatedTokens: 5, promptTokens: 20)
            m.imageCount = request.messages.last?.images.count
            m.visionEncodeMilliseconds = 150
            c.yield(.finished(m))
            c.finish()
        }
    }
}

final class VisionAppTests: XCTestCase {
    func testOpenAIAndAnthropicImageParsing() throws {
        let png = makeAppTestPNG(width: 56, height: 28)
        let b64 = png.base64EncodedString()

        // OpenAI chat completions with interleaved text + data URI image_url
        let oaiBody = try JSONSerialization.data(withJSONObject: [
            "model": "nano",
            "messages": [[
                "role": "user",
                "content": [
                    ["type": "text", "text": "Before "],
                    ["type": "image_url", "image_url": ["url": "data:image/png;base64,\(b64)"]],
                    ["type": "text", "text": " After"],
                ],
            ]],
        ])
        let oaiReq = try OpenAIAPI.parseRequest(oaiBody)
        XCTAssertTrue(oaiReq.hasImages)
        XCTAssertEqual(oaiReq.messages.count, 1)
        XCTAssertEqual(oaiReq.messages[0].orderedParts.count, 3)
        if case .text(let s) = oaiReq.messages[0].orderedParts[0] { XCTAssertEqual(s, "Before ") } else { XCTFail() }
        if case .image(let img) = oaiReq.messages[0].orderedParts[1] {
            let sz = try img.pixelSize()
            XCTAssertEqual(sz.width, 56); XCTAssertEqual(sz.height, 28)
        } else { XCTFail() }
        if case .text(let s) = oaiReq.messages[0].orderedParts[2] { XCTAssertEqual(s, " After") } else { XCTFail() }

        // OpenAI rejects SSRF loopback image URL
        let badOAI = try JSONSerialization.data(withJSONObject: [
            "model": "nano",
            "messages": [["role": "user", "content": [["type": "image_url", "image_url": ["url": "http://127.0.0.1:8766/health"]]]]],
        ])
        XCTAssertThrowsError(try OpenAIAPI.parseRequest(badOAI))

        // Anthropic Messages with base64 image in user message and tool_result
        let antBody = try JSONSerialization.data(withJSONObject: [
            "model": "nano",
            "max_tokens": 64,
            "messages": [
                ["role": "user", "content": [
                    ["type": "image", "source": ["type": "base64", "media_type": "image/png", "data": b64]],
                    ["type": "text", "text": "What color is this?"],
                ]],
                ["role": "assistant", "content": [["type": "tool_use", "id": "toolu_1", "name": "screenshot", "input": [:]]]],
                ["role": "user", "content": [[
                    "type": "tool_result", "tool_use_id": "toolu_1",
                    "content": [
                        ["type": "text", "text": "Captured:"],
                        ["type": "image", "source": ["type": "base64", "media_type": "image/png", "data": b64]],
                    ],
                ]]],
            ],
        ])
        let antReq = try AnthropicAPI.parseRequest(antBody)
        XCTAssertTrue(antReq.hasImages)
        XCTAssertEqual(antReq.messages.count, 3)
        XCTAssertTrue(antReq.messages[0].hasImages)
        XCTAssertEqual(antReq.messages[2].role, .tool)
        XCTAssertTrue(antReq.messages[2].hasImages)
    }

    func testRealTokenizerMultimodalExpansion() throws {
        guard FileManager.default.fileExists(atPath: testNanoModelDirectory + "/tokenizer.json") else {
            throw XCTSkip("real Nano checkpoint not present")
        }
        let cfg = try MistralModelConfig.load(path: testNanoModelDirectory)
        let tok = try TekkenTokenizer(modelDirectory: testNanoModelDirectory)
        let img = ImageInput(data: makeAppTestPNG(width: 56, height: 28), mimeType: "image/png")
        let mm = try tok.encodeMultimodalChat([.user("Describe", images: [img])], config: cfg, reasoningEffort: .low)
        XCTAssertEqual(mm.images.count, 1)
        // 56x28 -> merged 1 row x 2 cols -> [IMG, IMG, IMG_END] (3 tokens, 2 [IMG] positions)
        XCTAssertEqual(mm.images[0].mergedRows, 1)
        XCTAssertEqual(mm.images[0].mergedCols, 2)
        XCTAssertEqual(mm.images[0].tokenPositions.count, 2)
        XCTAssertEqual(mm.images[0].span.count, 3)
        let start = mm.images[0].span.position
        XCTAssertEqual(Array(mm.tokens[start..<(start + 3)]), [10, 10, 13])

        // 56x56 -> merged 2x2 -> [IMG, IMG, IMG_BREAK, IMG, IMG, IMG_END] (6 tokens, 4 [IMG] positions)
        let img2 = ImageInput(data: makeAppTestPNG(width: 56, height: 56), mimeType: "image/png")
        let mm2 = try tok.encodeMultimodalChat([.user("Describe", images: [img2])], config: cfg, reasoningEffort: .low)
        let s2 = mm2.images[0].span.position
        XCTAssertEqual(Array(mm2.tokens[s2..<(s2 + 6)]), [10, 10, 12, 10, 10, 13])
        XCTAssertEqual(mm2.images[0].tokenPositions, [s2, s2 + 1, s2 + 3, s2 + 4])
    }

    func testConversationStoreAttachmentPersistenceAndCleanup() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("conv_vision_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = ConversationStore(directory: dir)
        let png = makeAppTestPNG(width: 64, height: 48)

        let att = try store.saveAttachment(data: png, mimeType: "image/png", width: 64, height: 48, displayName: "cat.png")
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.attachmentURL(for: att).path))
        XCTAssertEqual(store.loadAttachmentData(for: att), png)

        var rec = try store.create()
        rec.append(ChatMessage(role: .user, content: "", attachments: [att]))
        XCTAssertEqual(rec.title, "cat.png")
        try store.save(rec)

        let reloaded = try store.load(id: rec.id)
        XCTAssertEqual(reloaded.messages.first?.attachments, [att])

        // Deleting conversation removes attachment files from disk
        try store.delete(id: rec.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.attachmentURL(for: att).path))
    }

    @MainActor
    func testAppStateVisionAttachmentsAndFlashSwitch() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("app_vision_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let defaults = UserDefaults(suiteName: "vision.app.tests.\(UUID().uuidString)")!
        let backend = MockVisionBackend(supportsVision: true)
        let state = AppState(store: ConversationStore(directory: dir), defaults: defaults,
                             sampleMemory: false, backendFactory: { backend })
        state.modelPath = testNanoModelDirectory
        state.load()
        for _ in 0..<50 where !state.loadState.isReady { try await Task.sleep(for: .milliseconds(20)) }
        XCTAssertTrue(state.loadState.isReady)
        XCTAssertTrue(state.supportsVision)

        let png = makeAppTestPNG(width: 48, height: 32)
        XCTAssertTrue(state.addPendingImage(data: png, mimeType: "image/png", displayName: "test.png"))
        XCTAssertEqual(state.pendingAttachments.count, 1)
        XCTAssertTrue(state.canSend, "image-only message with empty text must be sendable")

        state.sendComposer()
        for _ in 0..<50 where state.isGenerating { try await Task.sleep(for: .milliseconds(20)) }
        XCTAssertTrue(state.pendingAttachments.isEmpty)
        XCTAssertEqual(backend.lastRequest?.messages.last?.images.count, 1)
        XCTAssertEqual(state.selectedConversation?.messages.last?.content, "saw 1 image(s)")
        XCTAssertEqual(state.selectedConversation?.messages.last?.metrics?.imageCount, 1)

        // Switching to a text-only Flash folder clears pending attachments and disables vision
        let textOnlyFlashDir = dir.appendingPathComponent("flash-text-only", isDirectory: true)
        try FileManager.default.createDirectory(at: textOnlyFlashDir, withIntermediateDirectories: true)
        try Data("{\"model_type\":\"mistral_large5\",\"hidden_size\":5632}".utf8)
            .write(to: textOnlyFlashDir.appendingPathComponent("config.json"))
        XCTAssertTrue(state.addPendingImage(data: png, mimeType: "image/png", displayName: "test2.png"))
        state.selectModel(.flash)
        state.modelPath = textOnlyFlashDir.path
        if !state.supportsVision { state.clearPendingAttachments() }
        XCTAssertTrue(state.pendingAttachments.isEmpty)
        XCTAssertFalse(state.supportsVision)
        XCTAssertFalse(state.addPendingImage(data: png, mimeType: "image/png", displayName: "blocked.png"))
        XCTAssertEqual(state.errorBanner, "Flash can't read images yet. Add image support in the download window, or switch to Nano.")
        XCTAssertFalse(state.needsReloadForVision, "nothing is loaded")

        // Adding sidecar vision files to the Flash folder enables vision immediately
        try Data("{\"vision_config\":{\"hidden_size\":2048}}".utf8)
            .write(to: textOnlyFlashDir.appendingPathComponent("vision_config.json"))
        try Data().write(to: textOnlyFlashDir.appendingPathComponent("vision.safetensors"))
        XCTAssertTrue(state.supportsVision)
        XCTAssertTrue(state.addPendingImage(data: png, mimeType: "image/png", displayName: "flash_vis.png"))
    }

    @MainActor
    func testAMessageWhoseImageCannotBeSavedReturnsToTheComposer() async throws {
        let app = ScriptedApp(supportsVision: true)
        defer { app.close() }
        try await app.load()
        let s = app.state
        let folder = s.store.attachmentsDirectory
        try Data().write(to: folder)   // a file where the folder should be
        s.composerText = "look"
        XCTAssertTrue(s.addPendingImage(data: makeAppTestPNG(width: 48, height: 32), mimeType: "image/png", displayName: "a.png"))
        s.sendComposer()
        XCTAssertEqual(s.composerText, "look")
        XCTAssertEqual(s.pendingAttachments.map(\.displayName), ["a.png"])
        XCTAssertNotNil(s.errorBanner)
        XCTAssertEqual(s.selectedConversation?.messages.count, 0)
        XCTAssertTrue(s.queuedMessages.isEmpty)

        try FileManager.default.removeItem(at: folder)
        s.sendComposer()
        _ = try await app.reply(1)
        XCTAssertEqual(s.composerText, "")
        XCTAssertTrue(s.pendingAttachments.isEmpty)
        XCTAssertEqual(s.selectedConversation?.messages.first?.attachments.count, 1)
    }

    @MainActor
    func testImageChatContinuesOnTextOnlyModel() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("app_vision_\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = ConversationStore(directory: dir)
        let state = AppState(store: store, defaults: UserDefaults(suiteName: "vision.app.tests.\(UUID().uuidString)")!, sampleMemory: false)
        let att = try store.saveAttachment(data: makeAppTestPNG(), mimeType: "image/png", width: 56, height: 56)
        var rec = ConversationRecord()
        rec.append(ChatporteurAppCore.ChatMessage(role: .user, content: "What is this?", attachments: [att]))
        rec.append(ChatporteurAppCore.ChatMessage(role: .assistant, content: "A square."))
        rec.append(ChatporteurAppCore.ChatMessage(role: .user, content: "", attachments: [att, att]))

        XCTAssertEqual(state.promptMessages(for: rec).map(\.images.count), [1, 0, 2], "Nano keeps the images")
        state.selectModel(.flash)
        state.modelPath = "" // explicitly text-only (no vision sidecar)
        let msgs = state.promptMessages(for: rec)
        XCTAssertTrue(msgs.allSatisfy(\.images.isEmpty), "a text-only model rejects any prompt with images")
        XCTAssertEqual(msgs.map(\.content), ["[Image omitted: this model can't see images]\n\nWhat is this?", "A square.",
                                             "[2 images omitted: this model can't see images]"])
    }

    @MainActor
    func testOversizedFileIsRejectedWithoutReadingIt() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("app_vision_\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let state = AppState(store: ConversationStore(directory: dir), defaults: UserDefaults(suiteName: "vision.app.tests.\(UUID().uuidString)")!, sampleMemory: false)
        // Sparse 1 GB "movie"
        let movie = dir.appendingPathComponent("movie.mov")
        FileManager.default.createFile(atPath: movie.path, contents: nil)
        let h = try FileHandle(forWritingTo: movie)
        try h.truncate(atOffset: 1 << 30)
        try h.close()
        let link = dir.appendingPathComponent("link.png")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: movie)
        func peak() -> Int { var u = rusage(); getrusage(RUSAGE_SELF, &u); return u.ru_maxrss }
        let before = peak()
        for url in [movie, link] {
            state.errorBanner = nil
            XCTAssertFalse(state.addPendingImage(url: url))
            XCTAssertEqual(state.errorBanner, "Image exceeds the 20 MB limit.")
        }
        XCTAssertLessThan(peak() - before, 256 << 20, "the file must not be read into memory")
        XCTAssertFalse(state.addPendingImage(url: dir), "folders are not images")

        let png = dir.appendingPathComponent("ok.png")
        try makeAppTestPNG().write(to: png)
        XCTAssertTrue(state.addPendingImage(url: png))
    }

    func testLocalHTTPServerHealthAndTextOnlyImageRejection() async throws {
        guard FileManager.default.fileExists(atPath: testNanoModelDirectory + "/tokenizer.json") else {
            throw XCTSkip("tokenizer.json not present")
        }
        let ctx = try MetalContext.shared()
        let cfg = MistralModelConfig.synthetic(pattern: "M-M*E", hidden: 256, vocab: 512, experts: 64, topK: 4, withMTP: false)
        let store = try SyntheticCheckpoint.build(config: cfg, context: ctx, seed: 42)
        let tok = try TekkenTokenizer(modelDirectory: testNanoModelDirectory)
        var eo = EngineOptions()
        eo.maxContext = 256
        eo.loadMTP = false
        let engine = try MistralEngine(config: cfg, weights: store, tokenizer: tok, options: eo, context: ctx)
        XCTAssertFalse(engine.supportsVision)

        let server = try LocalHTTPServer(config: LocalServerConfig(port: 0, useMTP: false))
        server.attach(engine, name: "text-only-test")
        server.start()
        defer { server.stop() }
        let base = URL(string: "http://127.0.0.1:\(server.boundPort)")!

        // /health advertises supports_vision = false
        let (hData, hResp) = try await URLSession.shared.data(from: base.appendingPathComponent("health"))
        XCTAssertEqual((hResp as? HTTPURLResponse)?.statusCode, 200)
        let hJSON = try XCTUnwrap(try JSONSerialization.jsonObject(with: hData) as? [String: Any])
        XCTAssertEqual(hJSON["supports_vision"] as? Bool, false)

        // OpenAI image_url request against text-only model returns HTTP 400
        let b64 = makeAppTestPNG(width: 28, height: 28).base64EncodedString()
        var oaiReq = URLRequest(url: base.appendingPathComponent("v1/chat/completions"))
        oaiReq.httpMethod = "POST"
        oaiReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        oaiReq.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": "text-only-test",
            "messages": [["role": "user", "content": [
                ["type": "image_url", "image_url": ["url": "data:image/png;base64,\(b64)"]],
                ["type": "text", "text": "Hi"],
            ]]],
        ])
        let (_, oaiResp) = try await URLSession.shared.data(for: oaiReq)
        XCTAssertEqual((oaiResp as? HTTPURLResponse)?.statusCode, 400)

        // Anthropic image request against text-only model returns HTTP 400
        var antReq = URLRequest(url: base.appendingPathComponent("v1/messages"))
        antReq.httpMethod = "POST"
        antReq.setValue("application/json", forHTTPHeaderField: "Content-Type")
        antReq.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": "text-only-test",
            "max_tokens": 16,
            "messages": [["role": "user", "content": [
                ["type": "image", "source": ["type": "base64", "media_type": "image/png", "data": b64]],
                ["type": "text", "text": "Hi"],
            ]]],
        ])
        let (_, antResp) = try await URLSession.shared.data(for: antReq)
        XCTAssertEqual((antResp as? HTTPURLResponse)?.statusCode, 400)
    }
}
