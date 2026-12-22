import Foundation
import XCTest
@testable import ChatporteurCore

/// HotSession prefix cache: every cached path (live in-place, pool restore, rewind, `.m5session` file) must
/// reproduce a cold full prefill token-for-token, with MTP off and on.
final class HotSessionTests: XCTestCase {
    static let cfg = EngineTests.cfg
    static let store = EngineTests.store

    func makeEngine(maxRows: Int = 32, slots: Int = 3, mtp: Bool = true,
                    tokenizer: TekkenTokenizer? = nil,
                    checkpointMilestones: [Int] = [4_096, 16_384, 32_768],
                    kvPageRows: Int = 2_048,
                    diskCacheDir: String? = nil,
                    diskCacheMaxBytes: Int = 64 * 1024 * 1024) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 512
        o.maxBatchRows = maxRows
        o.lmHeadPasses = 4
        o.pinResidency = false
        o.sessionSlots = slots
        o.loadMTP = mtp
        o.checkpointMilestones = checkpointMilestones
        o.kvPageRows = kvPageRows
        o.diskSessionCacheEnabled = diskCacheDir != nil
        o.diskSessionCacheDirectory = diskCacheDir
        o.diskSessionCacheMaxBytes = diskCacheMaxBytes
        return try MistralEngine(config: Self.cfg, weights: Self.store, tokenizer: tokenizer, options: o, context: TS.ctx)
    }

    func makeThinkTokenizer(thinkStartId: Int, thinkEndId: Int) throws -> TekkenTokenizer {
        let dir = NSTemporaryDirectory() + "m5tok-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        var added: [[String: Any]] = [
            ["id": 1, "content": "<s>", "special": true],
            ["id": 2, "content": "</s>", "special": true],
            ["id": thinkStartId, "content": "[THINK]", "special": true],
        ]
        if thinkEndId != thinkStartId {
            added.append(["id": thinkEndId, "content": "[/THINK]", "special": true])
        }
        // Minimal byte-level vocab covering ASCII so `encode`/`systemPrefixTokenCount` work cleanly too.
        var vocab: [String: Int] = ["<s>": 1, "</s>": 2]
        var nextId = 40
        for (b, ch) in TekkenTokenizer.byteEncoder.enumerated() where b >= 32 && b < 127 {
            let s = String(ch)
            while nextId == thinkStartId || nextId == thinkEndId { nextId += 1 }
            vocab[s] = nextId
            nextId += 1
        }
        let json: [String: Any] = [
            "model": ["type": "BPE", "vocab": vocab, "merges": []],
            "added_tokens": added,
        ]
        let path = dir + "/tokenizer.json"
        let data = try JSONSerialization.data(withJSONObject: json)
        try data.write(to: URL(fileURLWithPath: path))
        return try TekkenTokenizer(tokenizerJSON: path)
    }

    func opts(_ n: Int, mtp: Bool, cache: Bool = true) -> GenerationOptions {
        var o = GenerationOptions(maxTokens: n, useMTP: mtp)
        o.stopOnEOS = false
        o.usePrefixCache = cache
        return o
    }

    func gen(_ e: MistralEngine, _ prompt: [Int], _ n: Int, mtp: Bool, cache: Bool = true) throws -> ([Int], TelemetrySnapshot) {
        let r = try e.generateTokens(prompt: prompt, options: opts(n, mtp: mtp, cache: cache))
        return (r.tokens, r.telemetry)
    }

    /// Reference: a fresh engine, cache off (full cold prefill from token 0).
    lazy var coldEngine: MistralEngine = try! makeEngine()
    func cold(_ prompt: [Int], _ n: Int, mtp: Bool) throws -> [Int] { try gen(coldEngine, prompt, n, mtp: mtp, cache: false).0 }

    func prompt(_ seed: Int, _ n: Int) -> [Int] { (0..<n).map { ($0 * 53 + seed * 97 + 11) % 512 } }

    // MARK: pool logic (no GPU)

    func snap(_ t: [Int], _ kind: SessionSnapshot.Kind = .session, mtp: Bool = true) -> SessionSnapshot {
        SessionSnapshot(kind: kind, tokens: t, mtpPosition: mtp ? t.count : 0, mtpAligned: mtp, blobs: [Data(count: 4)])
    }

    func testPoolByteLimitDropsOldestSessionsFirst() {
        func big(_ t: [Int], _ kind: SessionSnapshot.Kind = .session) -> SessionSnapshot {
            SessionSnapshot(kind: kind, tokens: t, mtpPosition: 0, mtpAligned: false, blobs: [Data(count: 1000 - t.count * 8)])
        }
        let p = HotSessionPool(maxSessionSlots: 3, maxBytes: 2_500)
        p.insert(big([1])); p.insert(big([2])); p.insert(big([3]))
        XCTAssertEqual(p.slotTokens, [[3], [2]], "three would be 3,000 bytes")
        p.insert(big([4, 4], .rewind))
        XCTAssertEqual(p.slotTokens, [[3]])
        XCTAssertEqual(p.rewindTokens, [4, 4])
        XCTAssertEqual(p.stats.bytes, 2_000)

        let tiny = HotSessionPool(maxSessionSlots: 3, maxBytes: 10)
        tiny.insert(big([4, 4], .rewind))
        XCTAssertEqual(tiny.rewindTokens, [4, 4], "the newest snapshot is kept even when it alone is over the limit")
        tiny.insert(big([5]))
        XCTAssertEqual(tiny.slotTokens, [[5]])
        XCTAssertNil(tiny.rewindTokens)
    }

    func testPoolExactStrictPrefixLRUAndSupersede() {
        let p = HotSessionPool(maxSessionSlots: 3)
        p.insert(snap([1, 2, 3]))
        p.insert(snap([1, 2, 3, 4, 5]))            // supersedes [1,2,3] (same conversation, longer)
        XCTAssertEqual(p.slotTokens, [[1, 2, 3, 4, 5]])
        XCTAssertNil(p.bestMatch(for: [1, 2, 3, 4, 5], requireMTP: false), "equal length is not a strict prefix")
        XCTAssertNil(p.bestMatch(for: [1, 2, 9, 4, 5, 6], requireMTP: false), "no partial matches: GDP state cannot rewind")
        XCTAssertEqual(p.bestMatch(for: [1, 2, 3, 4, 5, 6], requireMTP: true)?.tokens, [1, 2, 3, 4, 5])
        p.insert(snap([7, 8], mtp: false))
        XCTAssertNil(p.bestMatch(for: [7, 8, 9], requireMTP: true), "MTP-unaligned snapshot cannot seed an MTP request")
        XCTAssertNotNil(p.bestMatch(for: [7, 8, 9], requireMTP: false))
        p.insert(snap([20, 21]))
        _ = p.bestMatch(for: [1, 2, 3, 4, 5, 0], requireMTP: false)   // touch -> MRU
        p.insert(snap([30, 31]))                                      // evicts the LRU ([7, 8])
        XCTAssertEqual(Set(p.slotTokens), Set([[1, 2, 3, 4, 5], [20, 21], [30, 31]]))
        p.insert(snap([1, 2], .rewind))
        XCTAssertEqual(p.rewindTokens, [1, 2])
        XCTAssertEqual(p.bestMatch(for: [1, 2, 3, 4, 5, 6], requireMTP: false)?.tokens, [1, 2, 3, 4, 5], "longest wins")
        XCTAssertEqual(p.bestMatch(for: [1, 2, 7], requireMTP: false)?.kind, .rewind)
        XCTAssertEqual(p.stats.sessionSlots, 3)
        XCTAssertTrue(p.stats.hasRewindSlot)
    }

    func testSessionFileCodecRoundTripAndChecks() throws {
        let s = SessionSnapshot(kind: .session, tokens: [5, 6, 7], mtpPosition: 2, mtpAligned: true,
                                blobs: [Data([1, 2, 3, 4]), Data(), Data([9])])
        let d = SessionFile.encode(s, checksum: 42)
        let back = try SessionFile.decode(d, checksum: 42)
        XCTAssertEqual(back.tokens, s.tokens)
        XCTAssertEqual(back.mtpPosition, 2)
        XCTAssertTrue(back.mtpAligned)
        XCTAssertEqual(back.blobs, s.blobs)
        XCTAssertThrowsError(try SessionFile.decode(d, checksum: 43)) { XCTAssertTrue("\($0)".contains("different model")) }
        XCTAssertThrowsError(try SessionFile.decode(d.dropLast(), checksum: 42))
        var bad = d; bad[0] = 0
        XCTAssertThrowsError(try SessionFile.decode(bad, checksum: 42)) { XCTAssertTrue("\($0)".contains("not a .m5session")) }
    }

    // MARK: engine parity

    /// Same committed tokens -> the MTP layer's KV rows (and position) equal the cold engine's: every row j was fed
    /// with (hidden_j, token_{j+1}) exactly once, in order.
    func assertMTPCacheMatches(_ hot: MistralEngine, _ ref: MistralEngine, _ msg: String,
                               file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(hot.liveTokens, ref.liveTokens, "\(msg): same committed tokens", file: file, line: line)
        XCTAssertEqual(hot.mtpPosition, ref.mtpPosition, "\(msg): MTP position", file: file, line: line)
        guard let a = hot.mtp?.mqa, let b = ref.mtp?.mqa, hot.mtpPosition == ref.mtpPosition else { return }
        let n = hot.mtpPosition * Self.cfg.headDim
        XCTAssertGreaterThan(n, 0)
        TS.assertClose(TS.read(BufferRef(a.kCache), n), TS.read(BufferRef(b.kCache), n), rtol: 1e-3, atol: 1e-4,
                       "\(msg): MTP K cache", file: file, line: line)
        TS.assertClose(TS.read(BufferRef(a.vCache), hot.mtpPosition * Self.cfg.vHeadDim),
                       TS.read(BufferRef(b.vCache), hot.mtpPosition * Self.cfg.vHeadDim), rtol: 1e-3, atol: 1e-4,
                       "\(msg): MTP V cache", file: file, line: line)
    }

    /// Turn 1 -> turn 2 (= turn 1 prompt + its committed answer + a new user message): live in-place resume
    /// prefills only the suffix and matches cold token-for-token; MTP off and on.
    func testTurn2LiveSuffixPrefillMatchesCold() throws {
        for mtp in [false, true] {
            let e = try makeEngine()
            let p1 = prompt(1, 21)
            let (a1, t1) = try gen(e, p1, 20, mtp: mtp)
            XCTAssertEqual(t1.cachedPrefixTokens, 0)
            XCTAssertEqual(a1, try cold(p1, 20, mtp: mtp), "turn 1 MTP=\(mtp)")
            XCTAssertEqual(e.liveTokens.count, e.position)
            XCTAssertTrue(e.liveTokens.starts(with: p1))
            // the next prompt continues exactly what is in the live state (as a chat template would)
            let p2 = e.liveTokens + [3, 77, 401, 9, 12, 250, 4]
            let (a2, t2) = try gen(e, p2, 24, mtp: mtp)
            XCTAssertEqual(t2.prefixCacheSource, "live", "MTP=\(mtp)")
            XCTAssertEqual(t2.cachedPrefixTokens, p2.count - 7)
            let (c2, ct2) = try gen(coldEngine, p2, 24, mtp: mtp, cache: false)
            XCTAssertEqual(a2, c2, "turn 2 live resume MTP=\(mtp)")
            if mtp {
                // MTP KV aligned with the trunk: the resumed drafts are the cold drafts (same rounds / acceptance)
                XCTAssertGreaterThan(t2.mtpRounds, 0)
                XCTAssertEqual(t2.mtpDrafted, ct2.mtpDrafted, "MTP drafts identical to cold")
                XCTAssertEqual(t2.mtpAccepted, ct2.mtpAccepted, "MTP acceptance identical to cold")
                assertMTPCacheMatches(e, coldEngine, "turn 2")
            }
            // turn 3 on top of turn 2
            let p3 = e.liveTokens + [5, 6]
            let (a3, t3) = try gen(e, p3, 12, mtp: mtp)
            XCTAssertEqual(t3.cachedPrefixTokens, p3.count - 2)
            XCTAssertEqual(a3, try cold(p3, 12, mtp: mtp), "turn 3 MTP=\(mtp)")
        }
    }

    /// Turn 2 whose history differs from the live state (e.g. reasoning dropped): the rewind snapshot of turn 1's
    /// prompt seeds it; Retry of the same prompt re-prefills only the final chunk.
    func testRewindSnapshotRetryAndEditedHistoryMatchCold() throws {
        for mtp in [false, true] {
            let e = try makeEngine()
            let p1 = prompt(2, 29)
            let (a1, _) = try gen(e, p1, 16, mtp: mtp)
            XCTAssertEqual(e.sessionPool.rewindTokens, Array(p1[..<24]), "rewind = before the last 8-row chunk")
            let (retry, tr) = try gen(e, p1, 16, mtp: mtp)
            XCTAssertEqual(tr.prefixCacheSource, "pool")
            XCTAssertEqual(tr.cachedPrefixTokens, 24)
            XCTAssertEqual(retry, a1, "Retry == first answer MTP=\(mtp)")
            XCTAssertEqual(retry, try cold(p1, 16, mtp: mtp))
            let p2 = p1 + Array(a1.prefix(5)) + [2, 3, 99]    // history != live state (only part of the answer kept)
            let (a2, t2) = try gen(e, p2, 16, mtp: mtp)
            XCTAssertGreaterThanOrEqual(t2.cachedPrefixTokens, 24)
            XCTAssertEqual(a2, try cold(p2, 16, mtp: mtp), "edited-history turn 2 MTP=\(mtp)")
        }
        // MTP alignment: a rewind captured without MTP cannot seed an MTP request (falls back to cold, still exact)
        let e = try makeEngine()
        let p = prompt(3, 21)
        _ = try gen(e, p, 8, mtp: false)
        let (b, t) = try gen(e, p, 8, mtp: true)
        XCTAssertEqual(t.cachedPrefixTokens, 0)
        XCTAssertEqual(b, try cold(p, 8, mtp: true))
    }

    /// Three interleaved conversations: switching back restores each one's pool snapshot (LRU of 3) exactly.
    func testMultiChatLRUSwitchMatchesCold() throws {
        for mtp in [false, true] {
            let e = try makeEngine(slots: 3)
            var histories: [[Int]] = []
            for c in 0..<3 {
                _ = try gen(e, prompt(10 + c, 19 + c), 10, mtp: mtp)
                histories.append(e.liveTokens)
            }
            for round in 0..<2 {
                for c in [0, 2, 1] {
                    let p = histories[c] + [7 + c, 300 + round, 4]
                    let (a, t) = try gen(e, p, 10, mtp: mtp)
                    XCTAssertEqual(t.cachedPrefixTokens, histories[c].count, "chat \(c) round \(round) MTP=\(mtp)")
                    XCTAssertEqual(t.prefixCacheSource, "pool")
                    XCTAssertEqual(a, try cold(p, 10, mtp: mtp), "chat \(c) round \(round) MTP=\(mtp)")
                    if mtp { assertMTPCacheMatches(e, coldEngine, "chat \(c) round \(round)") }
                    histories[c] = e.liveTokens
                }
            }
            XCTAssertEqual(e.hotSessionStats.sessionSlots, 3)
            XCTAssertGreaterThan(e.hotSessionStats.poolHits, 0)
            // a 4th conversation evicts the least recently used one (chat 0 after the c = 0, 2, 1 order)
            _ = try gen(e, prompt(40, 17), 6, mtp: mtp)
            _ = try gen(e, prompt(41, 17), 6, mtp: mtp)   // displaces chat 4's live state into the pool
            let (_, t0) = try gen(e, histories[0] + [1, 2], 6, mtp: mtp)
            XCTAssertLessThan(t0.cachedPrefixTokens, histories[0].count, "LRU chat was evicted")
        }
    }

    /// `.m5session` save -> fresh engine load -> turn 2 matches cold; mismatched engines are rejected.
    func testSessionFileSaveLoadRoundTripMatchesCold() throws {
        let dir = NSTemporaryDirectory() + "m5session-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        for mtp in [false, true] {
            let path = dir + "/chat-\(mtp).m5session"
            let e = try makeEngine()
            XCTAssertThrowsError(try e.saveSession(to: path), "nothing to save yet")
            _ = try gen(e, prompt(5, 23), 14, mtp: mtp)
            let hist = e.liveTokens
            try e.saveSession(to: path)
            XCTAssertTrue(FileManager.default.fileExists(atPath: path))
            let f = try makeEngine()
            XCTAssertEqual(try f.loadSession(from: path), hist)
            XCTAssertEqual(f.position, hist.count)
            let p2 = hist + [8, 9, 10, 11]
            let (a, t) = try gen(f, p2, 16, mtp: mtp)
            XCTAssertEqual(t.prefixCacheSource, "live")
            XCTAssertEqual(t.cachedPrefixTokens, hist.count)
            XCTAssertEqual(a, try cold(p2, 16, mtp: mtp), ".m5session round trip MTP=\(mtp)")
            if mtp { assertMTPCacheMatches(f, coldEngine, ".m5session") }
            // engine without an MTP layer has a different checksum
            let noMTP = try makeEngine(mtp: false)
            XCTAssertThrowsError(try noMTP.loadSession(from: path)) { XCTAssertTrue("\($0)".contains("different model"), "\($0)") }
            XCTAssertEqual(noMTP.position, 0)
        }
    }

    func testSwitchingRouterDoesNotReuseLiveOrPooledState() throws {
        let engine = try makeEngine()
        let first = prompt(2, 20)
        var turbo = opts(5, mtp: false)
        turbo.promptExpertFloor = 5
        _ = try engine.generateTokens(prompt: first, options: turbo)
        let otherChat = engine.liveTokens + [11]
        _ = try engine.generateTokens(prompt: prompt(3, 21), options: turbo)
        let continued = engine.liveTokens + [17]
        let (_, live) = try gen(engine, continued, 4, mtp: false)
        XCTAssertEqual(live.cachedPrefixTokens, 0)
        let (_, pooled) = try gen(engine, otherChat, 4, mtp: false)
        XCTAssertEqual(pooled.cachedPrefixTokens, 0)
        let (_, same) = try gen(engine, engine.liveTokens + [9], 4, mtp: false)
        XCTAssertGreaterThan(same.cachedPrefixTokens, 0)
    }

    /// Turbo generates with fewer experts than it reads the prompt with, so the next turn must prefill the reply again.
    func testTurboNextTurnMatchesAColdStart() throws {
        for mtp in [false, true] {
            var turbo = opts(14, mtp: mtp)
            turbo.applyFlashTurbo()
            turbo.routerTopP = 0.4; turbo.routerMinK = 1
            XCTAssertTrue(turbo.decodeRoutingDiffersFromPrompt)
            let e = try makeEngine()
            let first = prompt(5, 23)
            let reply = try e.generateTokens(prompt: first, options: turbo).tokens
            let second = first + reply + [8, 9, 10, 11]
            let (hot, t) = try e.generateTokens(prompt: second, options: turbo)
            XCTAssertEqual(t.prefixCacheSource, "pool", "resume from the prompt snapshot, not the generated state")
            XCTAssertGreaterThan(t.cachedPrefixTokens, 0)
            XCTAssertLessThan(t.cachedPrefixTokens, first.count)
            turbo.usePrefixCache = false
            XCTAssertEqual(hot, try makeEngine().generateTokens(prompt: second, options: turbo).tokens, "MTP=\(mtp)")
        }
    }

    /// Toggling the cache off is a clean cold path; sampling (MTP off) also resumes exactly.
    func testCacheToggleAndSampling() throws {
        let e = try makeEngine()
        let p = prompt(6, 21)
        _ = try gen(e, p, 8, mtp: true)
        let pOff = e.liveTokens + [1]
        let (a, t) = try gen(e, pOff, 8, mtp: true, cache: false)
        XCTAssertEqual(t.cachedPrefixTokens, 0)
        XCTAssertEqual(t.prefixCacheSource, "")
        XCTAssertEqual(a, try cold(pOff, 8, mtp: true))
        var o = GenerationOptions(maxTokens: 10, temperature: 0.8, topP: 0.9, seed: 99, useMTP: true)
        o.stopOnEOS = false
        let p2 = e.liveTokens + [42, 43]
        let hot = try e.generateTokens(prompt: p2, options: o)
        XCTAssertGreaterThan(hot.telemetry.cachedPrefixTokens, 0)
        o.usePrefixCache = false
        XCTAssertEqual(hot.tokens, try coldEngine.generateTokens(prompt: p2, options: o).tokens, "sampled turn 2 == cold")
    }

    // MARK: Phase 2: checkpoints, paged KV sharing, [THINK] anchor retention

    func testPoolCheckpointsEvictionHookAndTieBreak() {
        var evicted: [(SessionSnapshot.Kind, [Int])] = []
        let p = HotSessionPool(maxSessionSlots: 2, maxCheckpointSlots: 2, maxBytes: 10_000)
        p.onEvict = { evicted.append(($0.kind, $0.tokens)) }

        // Rewind replacement must not fire onEvict.
        p.insert(snap([1, 2], .rewind))
        p.insert(snap([1, 2, 3], .rewind))
        XCTAssertTrue(evicted.isEmpty)

        // Longer .session must never remove .checkpoint, and supersede must not fire onEvict.
        p.insert(snap([1, 2, 3], .checkpoint))
        p.insert(snap([1, 2, 3], .session))
        p.insert(snap([1, 2, 3, 4], .session))
        XCTAssertEqual(p.checkpointTokens, [[1, 2, 3]])
        XCTAssertEqual(p.slotTokens, [[1, 2, 3, 4]])
        XCTAssertTrue(evicted.isEmpty)

        // Tie-break prefers .session > .checkpoint > .rewind.
        p.insert(snap([10, 11], .rewind))
        p.insert(snap([10, 11], .checkpoint))
        XCTAssertEqual(p.bestMatch(for: [10, 11, 12], requireMTP: false)?.kind, .checkpoint)
        p.insert(snap([10, 11], .session))
        XCTAssertEqual(p.bestMatch(for: [10, 11, 12], requireMTP: false)?.kind, .session)

        // longestPrefixForSharing includes equal length.
        XCTAssertEqual(p.longestPrefixForSharing(of: [10, 11])?.tokens, [10, 11])
        XCTAssertEqual(p.longestPrefixForSharing(of: [10, 11])?.kind, .session)

        // Slot-cap eviction fires onEvict for .session and .checkpoint.
        p.insert(snap([20, 21], .session)) // evicts [1, 2, 3, 4] (LRU session)
        XCTAssertEqual(evicted.count, 1)
        XCTAssertEqual(evicted[0].0, .session)
        XCTAssertEqual(evicted[0].1, [1, 2, 3, 4])

        p.insert(snap([30, 31], .checkpoint)) // evicts [1, 2, 3] (LRU checkpoint)
        XCTAssertEqual(evicted.count, 2)
        XCTAssertEqual(evicted[1].0, .checkpoint)
        XCTAssertEqual(evicted[1].1, [1, 2, 3])
        XCTAssertEqual(p.stats.checkpointSlots, 2)
        XCTAssertEqual(p.stats.maxCheckpointSlots, 2)

        // Byte-cap eviction fires onEvict across sessions and checkpoints (oldest first).
        let sharedPage = SnapshotPage(data: Data(count: 100))
        let bp = HotSessionPool(maxSessionSlots: 4, maxCheckpointSlots: 4, maxBytes: 260)
        var byteEvicted: [[Int]] = []
        bp.onEvict = { byteEvicted.append($0.tokens) }
        bp.insert(SessionSnapshot(kind: .checkpoint, tokens: [1], mtpPosition: 0, mtpAligned: false,
                                  pagedBlobs: [SnapshotBlob(pages: [sharedPage])])) // 108 B
        bp.insert(SessionSnapshot(kind: .session, tokens: [2], mtpPosition: 0, mtpAligned: false,
                                  pagedBlobs: [SnapshotBlob(pages: [sharedPage, SnapshotPage(data: Data(count: 100))])])) // +108 B = 216 B
        XCTAssertTrue(byteEvicted.isEmpty)
        bp.insert(SessionSnapshot(kind: .session, tokens: [3], mtpPosition: 0, mtpAligned: false,
                                  pagedBlobs: [SnapshotBlob(pages: [SnapshotPage(data: Data(count: 100))])])) // +108 B = 324 > 260; dropping [1] alone keeps sharedPage via [2] (316 B), so [2] is also evicted
        XCTAssertEqual(byteEvicted, [[1], [2]])
        XCTAssertEqual(bp.stats.bytes, 108)

        // removeAll must not fire onEvict.
        evicted.removeAll()
        p.removeAll()
        XCTAssertTrue(evicted.isEmpty)
        XCTAssertEqual(p.stats.sessionSlots, 0)
        XCTAssertEqual(p.stats.checkpointSlots, 0)

        // maxCheckpointSlots == 0 ignores checkpoint inserts.
        let noCP = HotSessionPool(maxSessionSlots: 2, maxCheckpointSlots: 0)
        noCP.insert(snap([1, 2], .checkpoint))
        XCTAssertEqual(noCP.stats.checkpointSlots, 0)
    }

    func testMultiPageSnapshotBlobFileRoundTrip() throws {
        let p1 = SnapshotPage(data: Data([1, 2, 3]))
        let p2 = SnapshotPage(data: Data([4, 5]))
        let s = SessionSnapshot(kind: .checkpoint, tokens: [10, 11, 12], mtpPosition: 2, mtpAligned: true,
                                pagedBlobs: [SnapshotBlob(pages: [p1, p2]), SnapshotBlob(pages: [])])
        let encoded = SessionFile.encode(s, checksum: 99)
        let decoded = try SessionFile.decode(encoded, checksum: 99)
        XCTAssertEqual(decoded.blobs, [Data([1, 2, 3, 4, 5]), Data()])
        XCTAssertEqual(decoded.tokens, s.tokens)
        XCTAssertEqual(decoded.mtpPosition, 2)
        XCTAssertTrue(decoded.mtpAligned)
    }

    func testSystemPrefixTokenCountMatchesEncodeChat() throws {
        let dir = NSTemporaryDirectory() + "m5sys-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        var added: [[String: Any]] = []
        let specials = ["<s>", "</s>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]",
                        "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"]
        var vocab: [String: Int] = [:]
        for (idx, sp) in specials.enumerated() {
            let id = idx + 1
            vocab[sp] = id
            added.append(["id": id, "content": sp, "special": true])
        }
        var nextId = 20
        for (b, ch) in TekkenTokenizer.byteEncoder.enumerated() where b >= 32 && b < 127 {
            vocab[String(ch)] = nextId
            nextId += 1
        }
        let path = dir + "/tokenizer.json"
        try JSONSerialization.data(withJSONObject: [
            "model": ["type": "BPE", "vocab": vocab, "merges": []],
            "added_tokens": added,
        ]).write(to: URL(fileURLWithPath: path))
        let tok = try TekkenTokenizer(tokenizerJSON: path)

        XCTAssertNil(tok.systemPrefixTokenCount([.user("hello")]))
        XCTAssertNil(tok.systemPrefixTokenCount([.system("only sys")]))

        let tools = #"[{"type":"function","function":{"name":"f"}}]"#
        for (msgs, tj) in [
            ([ChatMessage.system("You are concise."), .user("Hi!")], nil as String?),
            ([ChatMessage.user("Use tool")], tools),
            ([ChatMessage.system("Sys"), .user("Hi")], tools),
        ] {
            let full = tok.encodeChat(msgs, reasoningEffort: .medium, toolsJSON: tj)
            let count = try XCTUnwrap(tok.systemPrefixTokenCount(msgs, reasoningEffort: .medium, toolsJSON: tj))
            let instId = try XCTUnwrap(tok.tokenId("[INST]"))
            XCTAssertEqual(full[count], instId, "prefix boundary must sit right before first [INST]")
            XCTAssertGreaterThan(count, 0)
        }
    }

    /// Chat A emits `[THINK]` + reasoning + answer -> Chat B overwrites `.rewind` -> Chat A Turn 2 (reasoning stripped)
    /// must still hit Chat A's promoted pre-`[THINK]` `.session` anchor and match cold bit-exact.
    func testThinkChatSwitchRetainsPromptAnchorAndMatchesCold() throws {
        for mtp in [false, true] {
            let pA = prompt(50, 29) // lastStart = 24
            let a1 = try cold(pA, 16, mtp: mtp)
            let thinkStart = a1[0]
            let thinkEnd = a1.dropFirst().first { $0 != thinkStart } ?? (thinkStart == 99 ? 100 : 99)
            let tok = try makeThinkTokenizer(thinkStartId: thinkStart, thinkEndId: thinkEnd)
            let e = try makeEngine(slots: 3, mtp: mtp, tokenizer: tok)

            // Turn 1 of Chat A: emits [THINK] (first token == thinkStart).
            let (gotA1, _) = try gen(e, pA, 16, mtp: mtp)
            XCTAssertEqual(gotA1, a1)
            XCTAssertTrue(e.sessionPool.slotTokens.contains(Array(pA[..<24])),
                          "pre-[THINK] anchor must be promoted to .session (MTP=\(mtp))")

            // Client keeping reasoning still hits live state directly.
            let pKeep = e.liveTokens + [7, 8]
            let (gotKeep, tKeep) = try gen(e, pKeep, 8, mtp: mtp)
            XCTAssertEqual(tKeep.prefixCacheSource, "live", "MTP=\(mtp)")
            XCTAssertEqual(gotKeep, try cold(pKeep, 8, mtp: mtp))

            // Now run Chat A again so liveTokens contains [THINK], then switch to Chat B (overwrites .rewind).
            let e2 = try makeEngine(slots: 3, mtp: mtp, tokenizer: tok)
            let (rA1, _) = try gen(e2, pA, 16, mtp: mtp)
            XCTAssertEqual(rA1, a1)
            let pB = prompt(51, 21)
            _ = try gen(e2, pB, 8, mtp: mtp)
            XCTAssertEqual(e2.sessionPool.rewindTokens, Array(pB[..<16]), "Chat B must overwrite .rewind")

            // Chat A Turn 2 with reasoning stripped: must hit retained anchor in pool and match cold bit-exact.
            let pA2 = pA + Array(a1.dropFirst(4)) + [9, 10, 11]
            let (gotA2, tA2) = try gen(e2, pA2, 12, mtp: mtp)
            XCTAssertEqual(tA2.prefixCacheSource, "pool", "MTP=\(mtp)")
            XCTAssertGreaterThanOrEqual(tA2.cachedPrefixTokens, pA.count - 8, "MTP=\(mtp)")
            XCTAssertEqual(gotA2, try cold(pA2, 12, mtp: mtp), "Chat A turn 2 after [THINK] switch MTP=\(mtp)")
        }
    }

    /// Two chats sharing a system prompt prefix captured via `checkpointPositions`: the second chat hits `.checkpoint`
    /// even after the first chat completes and displaces into a longer `.session`, and matches cold bit-exact even
    /// when the very next token after `sysLen` diverges.
    func testSharedSystemPromptCheckpointHit() throws {
        for mtp in [false, true] {
            let e = try makeEngine(slots: 3, mtp: mtp)
            let sysLen = 19 // intentionally not a multiple of 8 or chunkRows
            let sys = prompt(70, sysLen)
            let pA = sys + [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112]
            let pB = sys + [201, 202, 203, 204, 205, 206, 207, 208, 209, 210]

            var o = opts(10, mtp: mtp)
            o.checkpointPositions = [sysLen]
            _ = try e.generateTokens(prompt: pA, options: o)

            // Displace pA into a longer .session via an unrelated chat; checkpoint must survive.
            _ = try gen(e, prompt(71, 20), 6, mtp: mtp)
            XCTAssertEqual(e.hotSessionStats.checkpointSlots, 1, "MTP=\(mtp)")
            XCTAssertEqual(e.sessionPool.checkpointTokens, [sys], "MTP=\(mtp)")

            let (gotB, tB) = try gen(e, pB, 10, mtp: mtp)
            XCTAssertEqual(tB.prefixCacheSource, "pool", "MTP=\(mtp)")
            XCTAssertEqual(tB.cachedPrefixTokens, sysLen, "MTP=\(mtp)")
            XCTAssertEqual(gotB, try cold(pB, 10, mtp: mtp), "shared system checkpoint parity MTP=\(mtp)")
        }
    }

    /// With `kvPageRows = 8` and `checkpointMilestones = [16, 32]`, a 48-token prompt saves checkpoints that survive
    /// a longer `.session`, share immutable `SnapshotPage`s, and deduplicate pooled RAM bytes.
    func testPagedKVSharingDeduplicatesRAMAcrossCheckpoints() throws {
        for mtp in [false, true] {
            let e = try makeEngine(slots: 3, mtp: mtp, checkpointMilestones: [16, 32], kvPageRows: 8)
            let p = prompt(90, 48)
            _ = try gen(e, p, 8, mtp: mtp)
            let fullHist = e.liveTokens
            // Switch to unrelated chat so `fullHist` is captured as a `.session` sharing pages with checkpoints.
            _ = try gen(e, prompt(91, 12), 6, mtp: mtp)

            let cp16 = try XCTUnwrap(e.sessionPool.bestMatch(for: Array(p[..<16]) + [333], requireMTP: mtp))
            let cp32 = try XCTUnwrap(e.sessionPool.bestMatch(for: Array(p[..<32]) + [333], requireMTP: mtp))
            let sess = try XCTUnwrap(e.sessionPool.bestMatch(for: fullHist + [333], requireMTP: mtp))
            XCTAssertEqual(cp16.kind, .checkpoint)
            XCTAssertEqual(cp16.tokens.count, 16)
            XCTAssertEqual(cp32.kind, .checkpoint)
            XCTAssertEqual(cp32.tokens.count, 32)
            XCTAssertEqual(sess.kind, .session)

            XCTAssertFalse(cp16.sharedPageIDs.intersection(cp32.sharedPageIDs).isEmpty,
                           "checkpoint 16 and 32 must share KV pages (MTP=\(mtp))")
            XCTAssertFalse(cp32.sharedPageIDs.intersection(sess.sharedPageIDs).isEmpty,
                           "checkpoint 32 and session must share KV pages (MTP=\(mtp))")

            let rewindTokens = try XCTUnwrap(e.sessionPool.rewindTokens)
            let rewind = try XCTUnwrap(e.sessionPool.rewindSnapshot(matching: rewindTokens[...],
                                                                    mediaSpans: e.sessionPool.rewindMediaSpans ?? []))
            let standaloneSum = cp16.byteCount + cp32.byteCount + sess.byteCount + rewind.byteCount
            let statsBytes = e.sessionPool.stats.bytes
            XCTAssertLessThan(statsBytes, standaloneSum,
                              "deduplicated pool bytes must be strictly less than standalone snapshot sum (MTP=\(mtp))")

            // Restoring each interior checkpoint on a divergent suffix matches cold bit-exact.
            let div16 = Array(p[..<16]) + [401, 402, 403, 404, 405]
            let (a16, t16) = try gen(e, div16, 8, mtp: mtp)
            XCTAssertEqual(t16.prefixCacheSource, "pool")
            XCTAssertEqual(t16.cachedPrefixTokens, 16)
            XCTAssertEqual(a16, try cold(div16, 8, mtp: mtp), "checkpoint 16 parity MTP=\(mtp)")

            let div32 = Array(p[..<32]) + [411, 412, 413, 414, 415]
            let (a32, t32) = try gen(e, div32, 8, mtp: mtp)
            XCTAssertEqual(t32.prefixCacheSource, "pool")
            XCTAssertEqual(t32.cachedPrefixTokens, 32)
            XCTAssertEqual(a32, try cold(div32, 8, mtp: mtp), "checkpoint 32 parity MTP=\(mtp)")
        }
    }

    // MARK: Phase 3: PrefixStateProfile checksums and bounded DiskSessionStore

    private func tempDiskDir(_ prefix: String = "m5disk") throws -> URL {
        let url = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    func testPrefixStateProfileMismatchRejectsSessionFileAndDiskCache() throws {
        let dir = try tempDiskDir("m5prof")
        let filesDir = try tempDiskDir("m5prof-files")
        defer {
            try? FileManager.default.removeItem(at: dir)
            try? FileManager.default.removeItem(at: filesDir)
        }

        var baseline = opts(10, mtp: false)
        baseline.fastMoEKernel = false
        var floor5 = opts(10, mtp: false)
        floor5.promptExpertFloor = 5
        var halfMath = opts(10, mtp: false)
        halfMath.fastHalfMath = true
        let opt = opts(10, mtp: false)

        // Ensure canonicalKey is distinct for every modified profile (and stable across repeat calls).
        XCTAssertEqual(PrefixStateProfile(opt).canonicalKey, PrefixStateProfile(opt).canonicalKey)
        XCTAssertNotEqual(PrefixStateProfile(opt).canonicalKey, PrefixStateProfile(baseline).canonicalKey)
        XCTAssertNotEqual(PrefixStateProfile(opt).canonicalKey, PrefixStateProfile(floor5).canonicalKey)
        XCTAssertNotEqual(PrefixStateProfile(opt).canonicalKey, PrefixStateProfile(halfMath).canonicalKey)

        let p = prompt(120, 24)
        let e = try makeEngine(slots: 1, mtp: false, diskCacheDir: dir.path)
        XCTAssertNotEqual(e.sessionChecksum(for: PrefixStateProfile(opt)),
                          e.sessionChecksum(for: PrefixStateProfile(baseline)))
        XCTAssertNotEqual(e.sessionChecksum(for: PrefixStateProfile(opt)),
                          e.sessionChecksum(for: PrefixStateProfile(floor5)))

        // 1. Save .m5session (outside DiskSessionStore dir so orphan cleanup keeps it) & persist to disk under baseline.
        _ = try e.generateTokens(prompt: p, options: baseline)
        let baseHist = e.liveTokens
        let baseFile = filesDir.appendingPathComponent("baseline.m5session").path
        try e.saveSession(to: baseFile)
        _ = try e.generateTokens(prompt: prompt(121, 18), options: baseline)
        e.diskSessionStore?.flush()

        // 2. Save .m5session & persist to disk under floor5 (promptExpertFloor = 5).
        _ = try e.generateTokens(prompt: p, options: floor5)
        let floorFile = filesDir.appendingPathComponent("floor5.m5session").path
        try e.saveSession(to: floorFile)
        _ = try e.generateTokens(prompt: prompt(122, 18), options: floor5)
        e.diskSessionStore?.flush()

        XCTAssertGreaterThanOrEqual(e.hotSessionStats.diskEntries, 2)

        // 3. Fresh opt engine rejects both .m5session files with configMismatch and misses DiskSessionStore cleanly.
        let fresh = try makeEngine(slots: 1, mtp: false, diskCacheDir: dir.path)
        for file in [baseFile, floorFile] {
            XCTAssertThrowsError(try fresh.loadSession(from: file)) { err in
                if case SessionFileError.configMismatch = err {} else {
                    XCTFail("expected configMismatch, got \(err)")
                }
            }
            XCTAssertThrowsError(try fresh.loadSession(from: file, profile: PrefixStateProfile(opt))) { err in
                if case SessionFileError.configMismatch = err {} else {
                    XCTFail("expected configMismatch, got \(err)")
                }
            }
        }

        let (_, telOpt) = try fresh.generateTokens(prompt: baseHist + [7, 8], options: opt)
        XCTAssertEqual(telOpt.cachedPrefixTokens, 0)
        XCTAssertEqual(telOpt.prefixCacheSource, "")
        XCTAssertEqual(fresh.hotSessionStats.diskHits, 0)

        // 4. Loading baseline file with explicit baseline profile succeeds, and a subsequent opt request invalidates cleanly.
        XCTAssertEqual(try fresh.loadSession(from: baseFile, profile: PrefixStateProfile(baseline)), baseHist)
        let (_, telAfterLoad) = try fresh.generateTokens(prompt: baseHist + [9, 10], options: opt)
        XCTAssertEqual(telAfterLoad.cachedPrefixTokens, 0)
        XCTAssertEqual(telAfterLoad.prefixCacheSource, "")
    }

    func testDiskSessionStoreEvictionReloadAndBitExactParity() throws {
        for mtp in [false, true] {
            let dir = try tempDiskDir("m5evict-\(mtp)")
            defer { try? FileManager.default.removeItem(at: dir) }

            let e1 = try makeEngine(slots: 1, mtp: mtp, diskCacheDir: dir.path)
            let pA = prompt(200, 23)
            _ = try gen(e1, pA, 12, mtp: mtp)
            let histA = e1.liveTokens

            // Displace Chat A to RAM pool, then evict Chat A from RAM pool via Chat C.
            _ = try gen(e1, prompt(201, 20), 8, mtp: mtp)
            _ = try gen(e1, prompt(202, 20), 8, mtp: mtp)
            e1.diskSessionStore?.flush()

            XCTAssertFalse(e1.sessionPool.slotTokens.contains(histA), "Chat A must be evicted from RAM pool (MTP=\(mtp))")
            XCTAssertGreaterThan(e1.hotSessionStats.diskEntries, 0)

            // Same engine hits disk after RAM eviction and matches cold bit-exact.
            let pA2 = histA + [13, 14, 15]
            let (got1, tel1) = try gen(e1, pA2, 14, mtp: mtp)
            XCTAssertEqual(tel1.prefixCacheSource, "disk", "MTP=\(mtp)")
            XCTAssertEqual(tel1.cachedPrefixTokens, histA.count, "MTP=\(mtp)")
            XCTAssertEqual(got1, try cold(pA2, 14, mtp: mtp), "evicted disk hit parity MTP=\(mtp)")
            XCTAssertEqual(e1.hotSessionStats.diskHits, 1)
            XCTAssertEqual(e1.hotSessionStats.hits, e1.hotSessionStats.liveHits + e1.hotSessionStats.poolHits + e1.hotSessionStats.diskHits)

            // Fresh Engine 2 pointing at the same directory also hits disk and matches cold bit-exact.
            let e2 = try makeEngine(slots: 1, mtp: mtp, diskCacheDir: dir.path)
            let pA3 = histA + [21, 22, 23]
            let (got2, tel2) = try gen(e2, pA3, 14, mtp: mtp)
            XCTAssertEqual(tel2.prefixCacheSource, "disk", "fresh engine MTP=\(mtp)")
            XCTAssertEqual(tel2.cachedPrefixTokens, histA.count, "fresh engine MTP=\(mtp)")
            XCTAssertEqual(got2, try cold(pA3, 14, mtp: mtp), "fresh engine disk hit parity MTP=\(mtp)")
            if mtp { assertMTPCacheMatches(e2, coldEngine, "disk reload") }
            XCTAssertTrue(e2.hotSessionStats.diskEnabled)
            XCTAssertEqual(e2.hotSessionStats.diskHits, 1)
        }
    }

    func testDiskSessionStoreLRUCapAndClear() throws {
        let dir = try tempDiskDir("m5lru")
        defer { try? FileManager.default.removeItem(at: dir) }

        func makeSnap(_ tok: [Int], payloadBytes: Int) -> SessionSnapshot {
            SessionSnapshot(kind: .session, tokens: tok, mtpPosition: 0, mtpAligned: false,
                            blobs: [Data(repeating: UInt8(tok[0] & 0xff), count: payloadBytes)])
        }

        let s1 = makeSnap([1, 2, 3], payloadBytes: 200)
        let encodedSize = SessionFile.encode(s1, checksum: 7).count
        let maxBytes = encodedSize * 2 + 10
        let store = DiskSessionStore(directory: dir, maxBytes: maxBytes)

        // Verify POSIX 0700 directory permissions.
        let dirAttrs = try FileManager.default.attributesOfItem(atPath: dir.path)
        XCTAssertEqual((dirAttrs[.posixPermissions] as? NSNumber)?.intValue, 0o700)

        let s2 = makeSnap([4, 5, 6], payloadBytes: 200)
        let s3 = makeSnap([7, 8, 9], payloadBytes: 200)
        store.saveAsync(s1, checksum: 7)
        store.flush()
        store.saveAsync(s2, checksum: 7)
        store.flush()
        // Touch s1 so s2 becomes the oldest LRU victim.
        XCTAssertNotNil(store.bestMatch(for: [1, 2, 3, 99], checksum: 7, requireMTP: false))
        store.saveAsync(s3, checksum: 7)
        store.flush()

        XCTAssertEqual(store.stats.entries, 2)
        XCTAssertLessThanOrEqual(store.stats.bytes, maxBytes)
        XCTAssertEqual(DiskSessionStore.currentUsage(directory: dir).entries, 2)
        XCTAssertNotNil(store.bestMatch(for: [1, 2, 3, 99], checksum: 7, requireMTP: false), "MRU s1 must remain")
        XCTAssertNil(store.bestMatch(for: [4, 5, 6, 99], checksum: 7, requireMTP: false), "LRU s2 must be evicted")
        XCTAssertNotNil(store.bestMatch(for: [7, 8, 9, 99], checksum: 7, requireMTP: false), "new s3 must remain")

        // Verify POSIX 0600 permissions on manifest.json and .m5session files.
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        let sessionFiles = files.filter { $0.pathExtension == "m5session" }
        XCTAssertEqual(sessionFiles.count, 2)
        for file in sessionFiles + [dir.appendingPathComponent("manifest.json")] {
            let attrs = try FileManager.default.attributesOfItem(atPath: file.path)
            XCTAssertEqual((attrs[.posixPermissions] as? NSNumber)?.intValue, 0o600, "mode 0600 on \(file.lastPathComponent)")
        }

        // Reconfigure live on an engine and clear via clearDiskSessionCache().
        let e = try makeEngine(slots: 1, mtp: false)
        XCTAssertFalse(e.hotSessionStats.diskEnabled)
        e.configureDiskSessionCache(enabled: true, maxBytes: maxBytes, directory: dir.path)
        XCTAssertTrue(e.hotSessionStats.diskEnabled)
        XCTAssertEqual(e.hotSessionStats.diskEntries, 2)
        e.clearDiskSessionCache()
        XCTAssertEqual(e.hotSessionStats.diskEntries, 0)
        XCTAssertEqual(e.hotSessionStats.diskBytes, 0)
        XCTAssertEqual(DiskSessionStore.currentUsage(directory: dir).entries, 0)
        XCTAssertEqual(DiskSessionStore.currentUsage(directory: dir).bytes, 0)
        let remaining = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        XCTAssertTrue(remaining.filter { $0.pathExtension == "m5session" || $0.lastPathComponent == "manifest.json" }.isEmpty)

        // Disable live without reloading weights.
        e.configureDiskSessionCache(enabled: false, maxBytes: maxBytes, directory: dir.path)
        XCTAssertFalse(e.hotSessionStats.diskEnabled)
    }

    func testDiskSessionStoreReusesCorruptManifestSafely() throws {
        let dir = try tempDiskDir("m5corrupt")
        defer { try? FileManager.default.removeItem(at: dir) }

        let manifestURL = dir.appendingPathComponent("manifest.json")
        let orphanURL = dir.appendingPathComponent("orphan-entry.m5session")
        try Data("{not valid json!!!".utf8).write(to: manifestURL)
        try Data([0xde, 0xad, 0xbe, 0xef]).write(to: orphanURL)

        let store = DiskSessionStore(directory: dir, maxBytes: 1024 * 1024)
        XCTAssertEqual(store.stats.entries, 0)
        XCTAssertEqual(store.stats.bytes, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: orphanURL.path), "orphan .m5session must be deleted")
        XCTAssertNil(store.bestMatch(for: [1, 2, 3], checksum: 1, requireMTP: false))

        // Store must remain fully usable after recovery.
        let s = SessionSnapshot(kind: .session, tokens: [10, 11, 12], mtpPosition: 0, mtpAligned: false,
                                blobs: [Data([1, 2, 3, 4])])
        store.saveAsync(s, checksum: 123)
        store.flush()
        XCTAssertEqual(store.stats.entries, 1)
        XCTAssertEqual(store.bestMatch(for: [10, 11, 12, 13], checksum: 123, requireMTP: false)?.tokens, [10, 11, 12])
    }
}
