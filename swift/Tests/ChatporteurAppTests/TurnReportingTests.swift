import Foundation
@testable import ChatporteurCore
import XCTest
@testable import ChatporteurAppCore

/// What the app shows about a running and a finished reply: prompt progress and why the reply ended.
@MainActor
final class TurnReportingTests: XCTestCase {
    func testPromptProgressReachesTheAppAndGoesAway() async throws {
        let app = ScriptedApp(); defer { app.close() }
        try await app.load()
        app.state.send("long prompt")
        let r = try await app.reply(1)
        XCTAssertNil(app.state.promptProgress)
        r.yield(.promptProgress(processed: 1_000, total: 5_000))   // from the cache
        r.yield(.promptProgress(processed: 3_000, total: 5_000))
        try await app.until("the progress arrives") { app.state.promptProgress?.processed == 3_000 }
        let p = try XCTUnwrap(app.state.promptProgress)
        XCTAssertEqual(p, PromptProgress(processed: 3_000, total: 5_000, cached: 1_000))
        XCTAssertEqual(p.fraction, 0.5, accuracy: 1e-9)
        XCTAssertTrue(p.isWorthShowing)
        XCTAssertFalse(PromptProgress(processed: 4_990, total: 5_000, cached: 4_900).isWorthShowing, "mostly cached")
        XCTAssertEqual(PromptProgress(processed: 9, total: 9, cached: 9).fraction, 1)

        r.yield(.promptProgress(processed: 5_000, total: 5_000))
        try await app.until("the reply begins") { app.state.promptProgress == nil }

        // Stopping in the middle of a prompt leaves nothing behind.
        r.yield(.promptProgress(processed: 3_000, total: 5_000))
        try await app.until("the progress arrives") { app.state.promptProgress != nil }
        app.state.stop()
        try await app.until("the reply ends") { !app.state.isGenerating }
        XCTAssertNil(app.state.promptProgress)
        XCTAssertEqual(app.state.selectedConversation?.messages.last?.note, "Stopped")
    }

    func testRepliesCutOffByALimitSaySo() async throws {
        let app = ScriptedApp(); defer { app.close() }
        app.state.maxTokens = 777
        app.state.maxContext = 8_192
        try await app.load()
        func note(_ n: Int, _ reason: FinishReason) async throws -> String? {
            app.state.send("question \(n)")
            try await app.answer(n, "answer \(n)", reason: reason)
            try await app.until("reply \(n) ends") { !app.state.isGenerating }
            return app.state.selectedConversation?.messages.last?.note
        }
        let eos = try await note(1, .eos), tools = try await note(2, .toolCalls)
        XCTAssertNil(eos)
        XCTAssertNil(tools)
        let limit = try await note(3, .maxTokens)
        XCTAssertTrue(try XCTUnwrap(limit).contains("777 tokens per reply"), limit ?? "")
        let full = try await note(4, .contextFull)
        XCTAssertTrue(try XCTUnwrap(full).contains("context window"), full ?? "")
        // The note is for the user. The model never sees it.
        app.state.send("last")
        _ = try await app.reply(5)
        XCTAssertFalse(app.backend.requests[4].messages.contains { $0.content.contains("Cut off") })
    }

    /// The same two events from a real engine, through the client the app uses.
    func testTheEngineReportsProgressAndTheReason() async throws {
        let dir = NSTemporaryDirectory() + "TurnReporting-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: dir) }
        let client = NativeMetalInferenceClient(engine: try makeTinyEngine(tokenizer: makeSyntheticTokenizer(in: dir)),
                                                modelName: "tiny")
        func run(_ text: String, maxTokens: Int) async throws -> (progress: [Int], total: Int, reason: FinishReason?) {
            var progress: [Int] = [], total = 0, reason: FinishReason?
            let r = InferenceRequest(messages: [PromptMessage(role: .user, content: text)], loopBreaker: false,
                                     maxTokens: maxTokens)
            for try await ev in await client.stream(r) {
                switch ev {
                case .promptProgress(let done, let all): progress.append(done); total = all
                case .finished(_, let why): reason = why
                default: break
                }
            }
            return (progress, total, reason)
        }
        // The random model may end its turn at any token, so script its replies.
        let engine = await client.loadedEngine()!.engine
        engine.testReply = [100]
        let short = try await run(String(repeating: "a", count: 100), maxTokens: 1)
        XCTAssertEqual(short.progress.first, 0)
        XCTAssertEqual(short.progress.last, short.total)
        XCTAssertGreaterThan(short.progress.count, 2, "the start, each chunk and the end")
        XCTAssertEqual(short.progress, short.progress.sorted())
        XCTAssertEqual(short.reason, .maxTokens)
        // This context holds 256 tokens.
        engine.testReply = Array(repeating: 100, count: 256)
        let full = try await run(String(repeating: "b", count: 150), maxTokens: 4_096)
        XCTAssertEqual(full.reason, .contextFull)
    }
}
