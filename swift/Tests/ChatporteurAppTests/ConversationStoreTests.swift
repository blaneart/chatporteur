import Foundation
import XCTest
@testable import ChatporteurAppCore

final class ConversationStoreTests: XCTestCase {
    var dir: URL!

    override func setUpWithError() throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("mf-conv-\(UUID().uuidString)", isDirectory: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: dir)
    }

    func testStorageRootPreservesExistingInstalls() throws {
        let current = dir.appendingPathComponent("Chatporteur", isDirectory: true)
        let legacy = dir.appendingPathComponent("MistralFast", isDirectory: true)
        XCTAssertEqual(AppStoragePaths.root(in: dir), current)
        try FileManager.default.createDirectory(at: legacy, withIntermediateDirectories: true)
        XCTAssertEqual(AppStoragePaths.root(in: dir), legacy)
        try FileManager.default.createDirectory(at: current, withIntermediateDirectories: true)
        XCTAssertEqual(AppStoragePaths.root(in: dir), current)
    }

    func testCreateSaveReload() throws {
        let store = ConversationStore(directory: dir)
        var rec = try store.create()
        XCTAssertEqual(rec.title, ConversationRecord.defaultTitle)
        XCTAssertTrue(rec.isAutoTitled)
        rec.append(ChatMessage(role: .user, content: "Hello there"))
        let metrics = TurnMetrics(decodeTokensPerSecond: 64.2, ttftMilliseconds: 38, tokensPerRound: 2.8,
                                  acceptanceRate: 0.71, generatedTokens: 128, promptTokens: 20, reasoningSeconds: 1.5)
        rec.append(ChatMessage(role: .assistant, content: "Hi!", reasoning: "greet back", metrics: metrics))
        try store.save(rec)

        let reloaded = ConversationStore(directory: dir).loadAll()
        XCTAssertEqual(reloaded.count, 1)
        XCTAssertEqual(reloaded[0], rec)
        XCTAssertEqual(reloaded[0].messages[1].metrics?.summary, "64.2 tok/s · 38 ms TTFT · 2.8 tok/rnd · 128 tok")
        XCTAssertEqual(reloaded[0].subtitle, "2 messages")
        XCTAssertEqual(try store.load(id: rec.id).messages.count, 2)
    }

    func testAutoTitleFromFirstUserMessage() throws {
        var rec = ConversationRecord()
        rec.append(ChatMessage(role: .user, content: "\n\n  ## Explain   mixture-of-experts\nrouting please"))
        XCTAssertEqual(rec.title, "Explain mixture-of-experts")
        rec.append(ChatMessage(role: .user, content: "Second question"))
        XCTAssertEqual(rec.title, "Explain mixture-of-experts", "only the first user message names the chat")

        let long = ConversationRecord.autoTitle(from: String(repeating: "word ", count: 40))
        XCTAssertTrue(long.hasSuffix("…"))
        XCTAssertLessThanOrEqual(long.count, 49)
        XCTAssertEqual(ConversationRecord.autoTitle(from: "   \n "), ConversationRecord.defaultTitle)
    }

    func testRenameDisablesAutoTitle() throws {
        let store = ConversationStore(directory: dir)
        let rec = try store.create()
        let renamed = try store.rename(id: rec.id, to: "  Kernel notes ")
        XCTAssertEqual(renamed.title, "Kernel notes")
        XCTAssertFalse(renamed.isAutoTitled)
        var reloaded = try store.load(id: rec.id)
        reloaded.append(ChatMessage(role: .user, content: "Should not retitle"))
        XCTAssertEqual(reloaded.title, "Kernel notes")
    }

    func testSearchAndDelete() throws {
        let store = ConversationStore(directory: dir)
        var a = try store.create(title: "Metal kernels")
        a.append(ChatMessage(role: .user, content: "How fast is the GDP recurrence?"))
        try store.save(a)
        var b = try store.create(title: "Poetry")
        b.append(ChatMessage(role: .user, content: "Write a haiku about fieldfares"))
        try store.save(b)

        XCTAssertEqual(store.search("metal").map(\.id), [a.id])
        XCTAssertEqual(store.search("HAIKU").map(\.id), [b.id], "search covers message bodies, case-insensitively")
        XCTAssertEqual(store.search("").count, 2)
        XCTAssertTrue(store.search("nonexistent").isEmpty)

        try store.delete(id: a.id)
        XCTAssertEqual(store.loadAll().map(\.id), [b.id])
        XCTAssertThrowsError(try store.load(id: a.id))
    }

    func testCorruptFilesAreSkippedAndSortedByRecency() throws {
        let store = ConversationStore(directory: dir)
        let old = try store.create(title: "old", now: Date(timeIntervalSince1970: 1000))
        let new = try store.create(title: "new", now: Date(timeIntervalSince1970: 2000))
        try Data("{not json".utf8).write(to: dir.appendingPathComponent("broken.json"))
        XCTAssertEqual(store.loadAll().map(\.id), [new.id, old.id])
    }

    func testDateGrouping() {
        let cal = Calendar(identifier: .gregorian)
        let now = cal.date(from: DateComponents(year: 2026, month: 12, day: 20, hour: 15))!
        XCTAssertEqual(ConversationGroup.of(now.addingTimeInterval(-3600), now: now, calendar: cal), .today)
        XCTAssertEqual(ConversationGroup.of(now.addingTimeInterval(-86400), now: now, calendar: cal), .yesterday)
        XCTAssertEqual(ConversationGroup.of(now.addingTimeInterval(-86400 * 5), now: now, calendar: cal), .earlier)
    }

    @MainActor
    func testAppStateConversationLifecycle() throws {
        let defaults = UserDefaults(suiteName: "mf-test-\(UUID().uuidString)")!
        let state = AppState(store: ConversationStore(directory: dir), defaults: defaults, sampleMemory: false)
        XCTAssertTrue(state.conversations.isEmpty)
        let id = state.newConversation()
        XCTAssertEqual(state.newConversation(), id, "an empty chat is reused instead of piling up")
        state.rename(id, to: "Renamed")
        XCTAssertEqual(state.selectedConversation?.title, "Renamed")
        state.delete(id)
        XCTAssertNil(state.selectedConversationID)
        XCTAssertTrue(ConversationStore(directory: dir).loadAll().isEmpty)

        state.apiServerPort = 8799
        XCTAssertEqual(state.reasoningEffort, .high, "the models' documented default")
        state.reasoningEffort = .max
        func reopened() -> AppState {
            AppState(store: ConversationStore(directory: dir), defaults: defaults, sampleMemory: false)
        }
        XCTAssertEqual(reopened().apiServerPort, 8799)
        XCTAssertEqual(reopened().reasoningEffort, .max)
        // Settings saved by versions that offered Off and Med.
        for (old, new) in [("none", ReasoningEffortLevel.low), ("medium", .high)] {
            defaults.set(old, forKey: "reasoningEffort")
            XCTAssertEqual(reopened().reasoningEffort, new, old)
        }
    }
}
