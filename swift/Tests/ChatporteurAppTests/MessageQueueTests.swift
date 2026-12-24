import Foundation
import ChatporteurCore
import XCTest
@testable import ChatporteurAppCore

/// Switching chats during a reply, and messages sent while the model is busy.
@MainActor
final class MessageQueueTests: XCTestCase {
    private var app: ScriptedApp!
    private var s: AppState { app.state }

    override func setUp() async throws {
        app = ScriptedApp()
        try await app.load()
    }

    override func tearDown() async throws { app.close(); app = nil }

    private func texts(_ id: UUID) -> [String] {
        s.conversations.first { $0.id == id }?.messages.map(\.content) ?? []
    }

    /// Start a reply in a new chat and return the chat.
    private func begin(_ text: String, request n: Int = 1) async throws -> UUID {
        let id = s.newConversation()
        s.send(text)
        _ = try await app.reply(n)
        return id
    }

    func testAReplyLandsInTheChatItStartedIn() async throws {
        let a = try await begin("question A")
        app.backend.replies[0].yield(.content("half "))
        let b = s.newConversation()
        XCTAssertNotEqual(a, b)
        XCTAssertEqual(s.selectedConversationID, b)
        XCTAssertTrue(s.isGenerating)
        XCTAssertFalse(s.isAnsweringSelectedChat)
        s.composerText = "draft"
        XCTAssertLessThan(s.contextUsage.usedTokens, 40, "chat B is empty, whatever chat A is doing")
        s.composerText = ""

        s.select(a)
        XCTAssertTrue(s.isAnsweringSelectedChat)
        s.select(b)
        app.backend.replies[0].yield(.content("and half"))
        app.backend.replies[0].yield(.finished(TurnMetrics(generatedTokens: 4, promptTokens: 9)))
        app.backend.replies[0].finish()
        try await app.until("the reply ends") { !s.isGenerating }
        XCTAssertEqual(texts(a), ["question A", "half and half"])
        XCTAssertEqual(texts(b), [])
        XCTAssertEqual(s.selectedConversationID, b, "a finished reply doesn't change the open chat")
        XCTAssertEqual(try s.store.load(id: a).messages.map(\.content), ["question A", "half and half"], "also on disk")
    }

    func testExamplePromptsReasonLittleAndLeaveTheSettingAlone() async throws {
        XCTAssertEqual(s.reasoningEffort, .high, "the default")
        s.useStarter(s.starterPrompts[0])
        let first = try await app.reply(1)
        XCTAssertEqual(app.backend.requests.last?.skipsReasoning, true)
        XCTAssertEqual(s.reasoningEffort, .high)

        // A second example waits its turn, and still has its own effort when it is sent.
        s.useStarter(s.starterPrompts[1])
        XCTAssertEqual(s.queuedMessages.map(\.reasoning), [.effort(.low)])
        first.yield(.content("answer"))
        first.finish()
        let second = try await app.reply(2)
        XCTAssertEqual(app.backend.requests.last?.skipsReasoning, false)
        XCTAssertEqual(app.backend.requests.last?.reasoningEffort, .low)
        second.yield(.content("answer"))
        second.finish()
        try await app.until("the reply ends") { !s.isGenerating }

        s.send("my own question")
        let third = try await app.reply(3)
        XCTAssertEqual(app.backend.requests.last?.skipsReasoning, false, "typed messages use the setting")
        XCTAssertEqual(app.backend.requests.last?.reasoningEffort, .high)
        third.yield(.content("answer"))
        third.finish()
        try await app.until("the reply ends") { !s.isGenerating }

        s.regenerate()
        _ = try await app.reply(4)
        XCTAssertEqual(app.backend.requests.last?.skipsReasoning, false, "so does Retry")
        XCTAssertEqual(app.backend.requests.last?.reasoningEffort, .high)
    }

    func testAnswerNowIsOfferedWhileTheOpenChatIsReasoning() async throws {
        let a = try await begin("question A")
        XCTAssertFalse(s.canAnswerNow, "nothing to end yet")
        app.backend.replies[0].yield(.reasoning("Let me check. "))
        try await app.until("the reasoning arrives") { s.canAnswerNow }
        _ = s.newConversation()
        XCTAssertFalse(s.canAnswerNow, "another chat is open")
        s.select(a)

        s.answerNow()
        XCTAssertEqual(app.backend.answersNow, 1)
        XCTAssertFalse(s.canAnswerNow, "asked once")
        s.answerNow()
        XCTAssertEqual(app.backend.answersNow, 1)
        app.backend.replies[0].yield(.content("answer"))
        app.backend.replies[0].finish()
        try await app.until("the reply ends") { !s.isGenerating }
        XCTAssertEqual(texts(a), ["question A", "answer"])

        s.send("again")
        let second = try await app.reply(2)
        second.yield(.reasoning("Hmm. "))
        try await app.until("the next reply can be hurried too") { s.canAnswerNow }
        try await Task.sleep(for: .milliseconds(50))   // the app shows new text at most 30 times a second
        second.yield(.content("yes"))
        try await app.until("the answer has begun") { !s.canAnswerNow }
        second.finish()
        try await app.until("the reply ends") { !s.isGenerating }
    }

    func testMessagesGoOutInOrderWhenRepliesEnd() async throws {
        let a = try await begin("A1")
        s.composerText = "A2"
        XCTAssertTrue(s.canSend)
        s.sendComposer()
        XCTAssertEqual(s.composerText, "")
        let b = s.newConversation()
        s.send("B1")
        XCTAssertNotEqual(s.newConversation(), b, "a chat with a waiting message is not empty")
        s.select(a)
        s.send("A3")
        XCTAssertEqual(s.queuedMessages.map(\.text), ["A2", "B1", "A3"])
        XCTAssertEqual(s.queuedMessages(in: b).map(\.text), ["B1"])
        XCTAssertEqual(texts(a), ["A1", ""], "waiting messages are not part of the chat yet")
        XCTAssertEqual(app.backend.requests.count, 1)

        s.cancelQueued(try XCTUnwrap(s.queuedMessages.last).id)
        try await app.answer(1, "a1")
        try await app.answer(2, "a2")
        try await app.answer(3, "b1")
        try await app.until("everything is answered") { !s.isGenerating }
        XCTAssertEqual(texts(a), ["A1", "a1", "A2", "a2"])
        XCTAssertEqual(texts(b), ["B1", "b1"])
        XCTAssertEqual(app.backend.requests[1].messages.map(\.content), ["A1", "a1", "A2"], "sent with the finished answer")
        XCTAssertEqual(app.backend.requests[2].conversationID, b)
        XCTAssertEqual(app.backend.requests.count, 3)
        XCTAssertTrue(s.queuedMessages.isEmpty)
    }

    func testStopSendsTheNextMessage() async throws {
        let a = try await begin("A1")
        app.backend.replies[0].yield(.content("partial"))
        try await app.until("text arrives") { texts(a).last == "partial" }
        s.send("A2")
        s.stop()
        try await app.answer(2, "a2")
        try await app.until("the reply ends") { !s.isGenerating }
        XCTAssertEqual(texts(a), ["A1", "partial", "A2", "a2"])
        XCTAssertEqual(s.conversations[0].messages[1].note, "Stopped")
    }

    func testAnErrorHoldsTheQueue() async throws {
        let a = try await begin("A1")
        s.send("A2")
        let b = s.newConversation()
        s.send("B1")
        app.backend.replies[0].finish(throwing: ScriptedError())
        try await app.until("the reply fails") { !s.isGenerating }
        XCTAssertTrue(s.isQueueHeld)
        XCTAssertEqual(s.queuedMessages.map(\.text), ["A2", "B1"], "nothing is lost")
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertEqual(app.backend.requests.count, 1, "nothing is sent on its own")

        // The next message in a chat goes behind those already waiting there, and gets them going.
        s.send("B2")
        XCTAssertFalse(s.isQueueHeld)
        try await app.answer(2, "b1")
        try await app.answer(3, "a2")
        try await app.answer(4, "b2")
        try await app.until("everything is answered") { !s.isGenerating }
        XCTAssertEqual(texts(a), ["A1", "", "A2", "a2"])
        XCTAssertEqual(texts(b), ["B1", "b1", "B2", "b2"])

        // Without waiting messages a failed reply holds nothing.
        s.send("B3")
        try await app.reply(5).finish(throwing: ScriptedError())
        try await app.until("the reply fails") { !s.isGenerating }
        XCTAssertFalse(s.isQueueHeld)
    }

    func testSendNowReleasesAHeldQueue() async throws {
        let a = try await begin("A1")
        s.send("A2")
        app.backend.replies[0].finish(throwing: ScriptedError())
        try await app.until("the reply fails") { !s.isGenerating }
        s.sendQueuedNow()
        try await app.answer(2, "a2")
        XCTAssertEqual(texts(a).suffix(2), ["A2", "a2"])
    }

    func testDeletingAChatDropsItsMessagesAndGoesOn() async throws {
        let a = try await begin("A1")
        s.send("A2")
        let b = s.newConversation()
        s.send("B1")
        // Deleting a chat that isn't open stops its reply too.
        s.delete(a)
        XCTAssertEqual(s.queuedMessages.map(\.text), ["B1"])
        try await app.answer(2, "b1")
        try await app.until("the reply ends") { !s.isGenerating }
        XCTAssertEqual(texts(b), ["B1", "b1"])
        XCTAssertFalse(s.conversations.contains { $0.id == a })
        XCTAssertThrowsError(try s.store.load(id: a), "the stopped reply doesn't bring the file back")

        // Deleting another chat leaves the running reply alone.
        s.send("B2")
        _ = try await app.reply(3)
        let c = s.newConversation()
        s.delete(c)
        XCTAssertTrue(s.isGenerating)
        try await app.answer(3, "b2")
        XCTAssertEqual(texts(b).last, "b2")
    }

    func testUnloadingKeepsTheQueueForTheNextModel() async throws {
        let a = try await begin("A1")
        s.send("A2")
        await s.unload().value
        try await app.until("the reply ends") { !s.isGenerating }
        XCTAssertEqual(s.queuedMessages.map(\.text), ["A2"])
        XCTAssertFalse(s.isQueueHeld)
        XCTAssertFalse(s.canSend)

        try await app.load()
        XCTAssertEqual(app.backends.count, 2)
        try await app.answer(1, "a2")   // the first request of the new model
        XCTAssertEqual(texts(a).suffix(2), ["A2", "a2"])

        // Reloading in the middle of a reply, for example for a larger context.
        try await app.until("the reply ends") { !s.isGenerating }
        s.send("A3")
        _ = try await app.reply(2)
        s.send("A4")
        try await app.load()
        XCTAssertEqual(app.backends.count, 3)
        try await app.answer(1, "a4")
        XCTAssertEqual(texts(a).suffix(2), ["A4", "a4"])
    }

    func testImagesWaitForAModelThatCanSeeThem() async throws {
        _ = try await begin("A1")
        let png = try XCTUnwrap(Data(base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="))
        s.send("look", attachments: [PendingImageAttachment(input: ImageInput(data: png, mimeType: "image/png"),
                                                            width: 1, height: 1, displayName: "dot")])
        try await app.answer(1, "a1")
        try await app.until("the reply ends") { !s.isGenerating }
        XCTAssertEqual(s.queuedMessages.map(\.text), ["look"], "this model has no vision, so the message is kept")
        XCTAssertTrue(s.isQueueHeld)
        XCTAssertNotNil(s.errorBanner)
        XCTAssertEqual(app.backend.requests.count, 1)
    }
}
