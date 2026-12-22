import Foundation
import XCTest
@testable import ChatporteurCore

/// HotSession prefix cache: every cached path (live in-place, pool restore, rewind, `.m5session` file) must
/// reproduce a cold full prefill token-for-token, with MTP off and on.
final class HotSessionTests: XCTestCase {
    static let cfg = EngineTests.cfg
    static let store = EngineTests.store

    func makeEngine(maxRows: Int = 32, slots: Int = 3, mtp: Bool = true) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 512
        o.maxBatchRows = maxRows
        o.lmHeadPasses = 4
        o.pinResidency = false
        o.sessionSlots = slots
        o.loadMTP = mtp
        return try MistralEngine(config: Self.cfg, weights: Self.store, options: o, context: TS.ctx)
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
}
