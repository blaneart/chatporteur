import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import ChatporteurAppCore
@testable import ChatporteurCore

/// The finished answer is processed in the background, so the next message starts sooner.
@MainActor
final class NextTurnTests: XCTestCase {
    private var tmp = ""

    override func setUp() async throws { tmp = NSTemporaryDirectory() + "NextTurn-\(UUID().uuidString)" }
    override func tearDown() async throws { try? FileManager.default.removeItem(atPath: tmp) }

    // MARK: The prepared tokens

    private func png(_ w: Int, _ h: Int) -> ImageInput {
        let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        let out = NSMutableData()
        let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
        CGImageDestinationFinalize(dest)
        return ImageInput(data: out as Data, mimeType: "image/png")
    }

    /// With the real tokenizer: the known part of the next prompt is a true prefix of that prompt, whatever the user writes.
    func testKnownPrefixIsAPrefixOfEveryNextPrompt() throws {
        guard FileManager.default.fileExists(atPath: testNanoModelDirectory + "/tokenizer.json") else {
            throw XCTSkip("real Nano checkpoint not present (set CHATPORTEUR_NANO)")
        }
        let cfg = try MistralModelConfig.load(path: testNanoModelDirectory)
        let tok = try TekkenTokenizer(modelDirectory: testNanoModelDirectory)
        let answers = ["Yes.", "Ends in a newline\n", "```swift\nlet x = 1\n```", "naïve café 日本語 🧑‍🚀", "a [INST] b </s>", "1. one\n2. two  "]
        let next = ["ok", " leading space", "\nnewline", "`", "日本", "🚀", "[/INST]", ".", "s", "2"]
        for system in [nil, "Be brief."] {
            for (i, answer) in answers.enumerated() {
                var history: [PromptMessage] = system.map { [PromptMessage(role: .system, content: $0)] } ?? []
                history += [PromptMessage(role: .user, content: "First", images: i % 2 == 0 ? [] : [png(56, 28)]),
                            PromptMessage(role: .assistant, content: "One"),
                            PromptMessage(role: .user, content: "Second"),
                            PromptMessage(role: .assistant, content: answer)]
                var o = GenerationOptions(reasoningEffort: .max)
                let known = try NativeMetalInferenceClient.knownPrefix(ofTurnAfter: history, tokenizer: tok, config: cfg, options: &o)
                XCTAssertEqual(known.tokens.last, tok.tokenId("[INST]"))
                for (j, text) in next.enumerated() {
                    let chat = (history + [PromptMessage(role: .user, content: text, images: j == 0 ? [png(28, 28)] : [])])
                        .map { m -> ChatporteurCore.ChatMessage in
                            switch m.role {
                            case .system: return .system(m.content)
                            case .user: return .user(m.content, images: m.images)
                            case .assistant: return .assistant(m.content)
                            }
                        }
                    let full = try tok.encodeMultimodalChat(chat, config: cfg, reasoningEffort: .max)
                    XCTAssertTrue(full.tokens.starts(with: known.tokens), "\(answer) + \(text)")
                    XCTAssertGreaterThan(full.tokens.count, known.tokens.count)
                    XCTAssertTrue(MediaSpan.prefixMatches(known.mediaSpans, length: known.tokens.count, in: full.mediaSpans))
                }
            }
        }
    }

    func testPreparedLengthEndsAtARegularChunk() {
        func length(_ n: Int, image: (Int, Int)? = nil) -> Int {
            let images = image.map { [ScheduledImage(image: ImageInput(data: Data(), mimeType: nil),
                                                     span: MediaSpan(position: $0.0, count: $0.1, digest: 1), mergedRows: 1,
                                                     mergedCols: 1, tokenPositions: [])] } ?? []
            return NativeMetalInferenceClient.preparedLength(MultimodalPrompt(tokens: Array(repeating: 1, count: n), images: images),
                                                             chunk: 32)
        }
        XCTAssertEqual([1, 32, 33, 64, 65, 100].map { length($0) }, [0, 0, 32, 32, 64, 96])
        XCTAssertEqual(length(100, image: (70, 28)), 64, "never inside an image")
        XCTAssertEqual(length(100, image: (10, 20)), 96)
    }

    // MARK: On a real (tiny) engine

    private static let config = MistralModelConfig.synthetic(pattern: "M-M*E", hidden: 256, vocab: 512, experts: 64, topK: 4)
    private static let weights = Result { try SyntheticCheckpoint.build(config: config, context: try MetalContext.shared(), seed: 7) }

    /// Engines on shared weights, which take most of the time to make.
    private func makeEngine(_ tokenizer: TekkenTokenizer) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 2_048
        o.pinResidency = false
        return try MistralEngine(config: Self.config, weights: try Self.weights.get(), tokenizer: tokenizer, options: o,
                                 context: try MetalContext.shared())
    }

    private struct Reply: Equatable { var text = "", cached = 0, source: String? }

    private final class Chat: Sendable {
        let client: NativeMetalInferenceClient
        let engine: MistralEngine
        let id = UUID()
        init(_ engine: MistralEngine) { self.engine = engine; client = NativeMetalInferenceClient(engine: engine, modelName: "tiny") }

        func run(_ messages: [PromptMessage], in chat: UUID? = nil, maxTokens: Int = 24) async throws -> Reply {
            var out = Reply()
            for try await ev in await client.stream(request(messages, in: chat, maxTokens: maxTokens)) {
                switch ev {
                case .reasoning(let s), .content(let s): out.text += s
                case .finished(let m, _): out.cached = m.cachedPrefixTokens ?? 0; out.source = m.prefixCacheSource
                default: break
                }
            }
            return out
        }
        func request(_ messages: [PromptMessage], in chat: UUID? = nil, maxTokens: Int = 24) -> InferenceRequest {
            InferenceRequest(messages: messages, maxTokens: maxTokens, conversationID: chat ?? id)
        }
    }

    private let question = [PromptMessage(role: .user, content: "Please explain something that takes a while to explain.")]
    private let answer = String(repeating: "This is the answer. ", count: 12) + "Done."
    private var finished: [PromptMessage] { question + [PromptMessage(role: .assistant, content: answer)] }
    private var followUp: [PromptMessage] { finished + [PromptMessage(role: .user, content: "And then?")] }

    /// A chat whose first reply (some reasoning, then `answer`) has just ended.
    private func afterFirstReply() async throws -> Chat {
        let tok = try makeSyntheticTokenizer(in: tmp)
        let c = Chat(try makeEngine(tok))
        c.engine.testReply = tok.encode("[THINK]" + String(repeating: "hmm ", count: 30) + "[/THINK]" + answer) + [tok.eosTokenId]
        let r = try await c.run(question, maxTokens: 1_000)
        XCTAssertTrue(r.text.hasSuffix(answer))
        c.engine.testReply = []
        return c
    }

    func testTheNextMessageReadsLessAndGetsTheSameReply() async throws {
        let plain = try await afterFirstReply(), prepared = try await afterFirstReply()
        let anchor = try XCTUnwrap(prepared.engine.sessionPool.rewindTokens)
        await prepared.client.prepareNextTurn(prepared.request(finished))
        XCTAssertEqual(prepared.engine.liveTokens.count % 32, 0)
        XCTAssertGreaterThan(prepared.engine.liveTokens.count, 200)
        XCTAssertEqual(prepared.engine.sessionPool.rewindTokens, anchor, "the snapshot for Retry is still there")

        let slow = try await plain.run(followUp), fast = try await prepared.run(followUp)
        XCTAssertEqual(fast.text, slow.text)
        XCTAssertEqual(fast.source, "live")
        XCTAssertGreaterThan(fast.cached, slow.cached + 200)
        // The state itself is the same too, and not only the words that came out of it.
        XCTAssertEqual(prepared.engine.liveTokens, plain.engine.liveTokens)
        for layer in try zip(stateBlobs(plain.engine), stateBlobs(prepared.engine)).enumerated() {
            XCTAssertEqual(layer.element.0, layer.element.1, "state buffer \(layer.offset)")
        }
    }

    /// Trunk state after the last request, without the draft layer's (which only affects speed).
    private func stateBlobs(_ e: MistralEngine) throws -> [Data] {
        try e.captureSnapshot(kind: .session, tokens: e.liveTokens, mtpAligned: false).blobs
    }

    func testRetryIsNoSlowerAfterPreparing() async throws {
        let plain = try await afterFirstReply(), prepared = try await afterFirstReply()
        await prepared.client.prepareNextTurn(prepared.request(finished))
        var (slow, fast) = (try await plain.run(question), try await prepared.run(question))
        XCTAssertEqual(fast.text, slow.text)
        XCTAssertGreaterThan(slow.cached, 40)
        XCTAssertEqual(fast.cached, slow.cached)

        // Another chat, or an API client, takes a turn in between.
        for api in [false, true] {
            let plain = try await afterFirstReply(), prepared = try await afterFirstReply()
            await prepared.client.prepareNextTurn(prepared.request(finished))
            let other = [PromptMessage(role: .user, content: "Something entirely different, and long enough to be saved.")]
            for c in [plain, prepared] {
                if api {
                    c.client.keepRetryState()
                    let tokens = c.engine.tokenizer!.encodeChat([.user(other[0].content)])
                    _ = try c.engine.generateTokens(prompt: tokens, options: GenerationOptions(maxTokens: 8))
                } else {
                    _ = try await c.run(other, in: UUID())
                }
            }
            (slow, fast) = (try await plain.run(question), try await prepared.run(question))
            XCTAssertGreaterThan(slow.cached, 40, "api=\(api)")
            XCTAssertEqual(fast.cached, slow.cached, "api=\(api)")
            XCTAssertEqual(fast.text, slow.text, "api=\(api)")
        }
    }

    func testCancellingLeavesAUsableState() async throws {
        let plain = try await afterFirstReply()
        let expected = try await plain.run(followUp).text
        for delay in [0, 1, 4, 10] {
            let c = try await afterFirstReply()
            let request = c.request(finished)
            let task = Task { await c.client.prepareNextTurn(request) }
            try await Task.sleep(for: .milliseconds(delay))
            task.cancel()
            let r = try await c.run(followUp)   // doesn't wait for the task: the engine takes one request at a time
            XCTAssertEqual(r.text, expected, "cancelled after \(delay) ms")
            await task.value
        }
    }

    func testNothingToPrepare() async throws {
        let c = try await afterFirstReply()
        let live = c.engine.liveTokens
        // A one-word answer ends before the next chunk does.
        await c.client.prepareNextTurn(c.request(question + [PromptMessage(role: .assistant, content: "No")]))
        XCTAssertEqual(c.engine.liveTokens, live)
        var off = c.request(finished)
        off.optimizations.usePrefixCache = false
        await c.client.prepareNextTurn(off)
        XCTAssertEqual(c.engine.liveTokens, live, "without the prefix cache nothing could be reused")
    }

    // MARK: When the app prepares

    func testTheAppPreparesAfterANormalReplyOnly() async throws {
        let app = ScriptedApp(); defer { app.close() }
        let s = app.state
        try await app.load()
        s.systemPrompt = "Be brief."
        s.send("Q1")
        s.send("Q2")
        try await app.answer(1, "a1", reasoning: "thinking")
        _ = try await app.reply(2)
        XCTAssertEqual(app.backend.prepared.count, 0, "the queued message goes first")
        try await app.answer(2, "a2", reasoning: "thinking")
        try await app.until("the next turn is prepared") { app.backend.prepared.count == 1 }
        XCTAssertFalse(s.isGenerating, "it doesn't look like a reply")
        XCTAssertNil(s.streamingMessageID)
        let messages = s.selectedConversation?.messages, metrics = s.liveMetrics

        // It is what the next request will contain, with the same settings.
        s.send("Q3")
        try await app.until("the new message interrupts it") { app.backend.cancelledPreparations == 1 }
        XCTAssertEqual(messages, s.selectedConversation.map { Array($0.messages.prefix(4)) }, "it changed no message")
        XCTAssertEqual(metrics?.generatedTokens, 5)
        _ = try await app.reply(3)
        var next = app.backend.requests[2]
        XCTAssertEqual(next.messages.removeLast(), PromptMessage(role: .user, content: "Q3"))
        XCTAssertEqual(app.backend.prepared[0], next)
        XCTAssertFalse(next.messages.contains { $0.content.contains("thinking") })

        // Not after an error or a stop.
        app.backend.replies[2].finish(throwing: ScriptedError())
        try await app.until("the reply fails") { !s.isGenerating }
        s.regenerate()
        _ = try await app.reply(4)
        s.stop()
        try await app.until("the reply stops") { !s.isGenerating }
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(app.backend.prepared.count, 1)

        // Retry, another model, unloading and deleting the chat interrupt it as well.
        for (n, interrupt) in [{ s.regenerate() }, { s.load() }, { s.unload() }, { s.delete(s.selectedConversationID!) },
                               { s.shutdown() }].enumerated() {
            if !s.loadState.isReady { try await app.load() }
            let b = app.backend, before = b.cancelledPreparations, asked = b.requests.count
            s.send("again \(n)")
            try await app.answer(asked + 1, "fine \(n)")
            try await app.until("the next turn is prepared") { b.prepared.count == b.cancelledPreparations + 1 }
            interrupt()
            try await app.until("interruption \(n) works") { b.cancelledPreparations == before + 1 }
            if s.isGenerating { s.stop() }
            try await app.until("the app is idle") { !s.isGenerating && !s.loadState.isLoading }
        }
    }

    func testSwitchingChatsKeepsPreparing() async throws {
        let app = ScriptedApp(); defer { app.close() }
        try await app.load()
        app.state.send("Q1")
        try await app.answer(1, "a1")
        try await app.until("the next turn is prepared") { app.backend.prepared.count == 1 }
        let other = app.state.newConversation()
        app.state.delete(other)
        try await Task.sleep(for: .milliseconds(20))
        XCTAssertEqual(app.backend.cancelledPreparations, 0)
    }

    func testAPIRequestsGoFirst() async throws {
        let engine = try makeTinyEngine(tokenizer: makeSyntheticTokenizer(in: tmp))
        let app = ScriptedApp(engine: engine); defer { app.close() }
        app.state.apiServerPort = 0
        app.state.apiServerEnabled = true
        try await app.load()
        defer { app.state.shutdown() }
        let base = try XCTUnwrap(app.state.apiBaseURL)
        func post() async throws {
            var r = URLRequest(url: URL(string: base + "/v1/chat/completions")!)
            r.httpMethod = "POST"
            r.httpBody = Data(#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#.utf8)
            let (_, response) = try await URLSession.shared.data(for: r)
            XCTAssertEqual((response as? HTTPURLResponse)?.statusCode, 200)
        }
        app.state.send("Q1")
        try await app.answer(1, "a1")
        try await app.until("the next turn is prepared") { app.backend.prepared.count == 1 }
        _ = try await URLSession.shared.data(from: URL(string: base + "/health")!)
        XCTAssertEqual(app.backend.cancelledPreparations, 0, "asking for the status is not a request to the model")
        try await post()
        try await app.until("the API request interrupts it") { app.backend.cancelledPreparations == 1 }
        XCTAssertEqual(app.backend.keptRetryStates, 1)

        // A client that was active during the reply has the model to itself afterwards.
        app.state.send("Q2")
        _ = try await app.reply(2)
        try await post()
        try await app.answer(2, "a2")
        try await app.until("the reply ends") { !app.state.isGenerating }
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(app.backend.prepared.count, 1)
    }
}
