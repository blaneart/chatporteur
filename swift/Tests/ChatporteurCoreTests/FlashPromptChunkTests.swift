import Foundation
import XCTest
@testable import ChatporteurCore

/// Flash's experts come from the SSD, so a long prompt chunk reads each one once instead of once per 32 tokens. The chunk
/// size must not change a bit of the result, and neither may where the experts come from.
final class FlashPromptChunkTests: XCTestCase {
    private static let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("flash-chunks-\(UUID().uuidString)")
    private static let made = Result { () throws -> String in
        var c = MistralModelConfig.synthetic(pattern: "M-M*EME*E", hidden: 256, vocab: 512, experts: 64, topK: 10)
        c.numAttentionHeads = 16
        c.headDim = 256; c.vHeadDim = 256
        c.moeLatentSize = 256; c.moeIntermediateSize = 512
        c.routerBiasSpace = "logit"
        c.indexTopk = 2_048; c.indexNHeads = 8; c.indexHeadDim = 128
        c.mtp?.shortcutMoE = false
        c.mtp?.dsaTopK = 2_048; c.mtp?.dsaHeads = 8; c.mtp?.dsaHeadDim = 128
        c.indexTopkPattern = []
        c.finalize()
        return try FlashFixture(config: c, context: TS.ctx, at: tmp).pack()
    }

    override class func tearDown() { try? FileManager.default.removeItem(at: tmp) }

    private func makeEngine(chunk: Int, streamed: Bool, pairs: Bool = false, milestones: [Int]? = nil) throws -> MistralEngine {
        let pack = try Self.made.get()
        var o = EngineOptions()
        o.maxContext = 4_096
        o.prefillChunkRows = chunk; o.streamedPrefillChunkRows = chunk
        o.lmHeadPasses = 4
        o.pairPromptChunks = pairs
        if let milestones { o.checkpointMilestones = milestones }
        o.pinResidency = false
        if streamed { o.packedExpertsDirectory = pack; o.hotSlots = 16; o.coldSlots = 12 }   // several waves per chunk
        let e = try MistralEngine.load(modelDirectory: Self.tmp.path, options: o, context: TS.ctx)
        XCTAssertEqual(e.chunkRows, chunk)
        XCTAssertEqual(e.streamedLayerCount > 0, streamed)
        return e
    }

    private func tokens(_ n: Int, seed: UInt64) -> [Int] {
        var r = SplitMix64(seed: seed)
        return (0..<n).map { _ in Int(r.next() % 512) }
    }

    private func check(chunk: Int, streamed: Bool) throws {
        let short = try makeEngine(chunk: 32, streamed: false), long = try makeEngine(chunk: chunk, streamed: streamed)
        for n in [chunk - 1, chunk, chunk + 37, 2_048 + chunk / 2 + 5] {
            let ids = tokens(n, seed: UInt64(n))
            short.reset(); long.reset()
            XCTAssertEqual(try short.forwardArgmax(ids), try long.forwardArgmax(ids), "chunk \(chunk), \(n) tokens")
            PromptChunkTests.assertSameState(long, short, lastRows: (PromptChunkTests.lastRow(long, n), PromptChunkTests.lastRow(short, n)),
                                             "chunk \(chunk), \(n) tokens")
        }
    }

    func testResidentChunksLeaveTheSameState() throws { for chunk in [96, 256, 512] { try check(chunk: chunk, streamed: false) } }
    func testStreamedChunksOf32And96LeaveTheSameState() throws { for chunk in [32, 96] { try check(chunk: chunk, streamed: true) } }
    func testStreamedChunksOf256LeaveTheSameState() throws { try check(chunk: 256, streamed: true) }
    func testStreamedChunksOf512LeaveTheSameState() throws { try check(chunk: 512, streamed: true) }
    func testStreamedChunksOf1024LeaveTheSameState() throws { try check(chunk: 1_024, streamed: true) }

    func testRepliesMatchAndLongChunksReadLess() throws {
        let short = try makeEngine(chunk: 32, streamed: true), long = try makeEngine(chunk: 256, streamed: true)
        let resident = try makeEngine(chunk: 32, streamed: false), ids = tokens(600, seed: 9)
        for overlap in [true, false] {
            for mtp in [true, false] {
                var o = GenerationOptions(maxTokens: 24, useMTP: mtp)
                o.stopOnEOS = false
                o.usePrefixCache = false
                o.asyncExpertOverlap = overlap
                let want = try resident.generateTokens(prompt: ids, options: o).tokens
                let a = try short.generateTokens(prompt: ids, options: o), b = try long.generateTokens(prompt: ids, options: o)
                XCTAssertEqual(a.tokens, want, "32, overlap \(overlap), draft layer \(mtp)")
                XCTAssertEqual(b.tokens, want, "256, overlap \(overlap), draft layer \(mtp)")
                XCTAssertLessThan(b.telemetry.streamedBytes, a.telemetry.streamedBytes / 2)
            }
        }
    }

    /// Stop has to work inside a chunk, which takes many seconds on the real model. The state goes back to the chunk's start.
    func testStoppingInsideAChunkKeepsTheChunksBefore() throws {
        let ids = tokens(600, seed: 12)
        for mtp in [true, false] {
            var o = GenerationOptions(maxTokens: 16, useMTP: mtp)
            o.stopOnEOS = false
            let cold = try makeEngine(chunk: 256, streamed: true).generateTokens(prompt: ids, options: o).tokens
            for (stopAt, kept) in [(3, 0), (256 + 100, 256), (512 + 10, 512)] {
                let e = try makeEngine(chunk: 256, streamed: true)
                var processed = 0, reports: [Int] = [], finish: FinishReason?
                let r = try e.generateTokens(prompt: ids, options: o, isCancelled: { processed >= stopAt }) {
                    if case .promptProgress(let n, _) = $0 { processed = n; reports.append(n) }
                    if case .finished(let f, _) = $0 { finish = f }
                }
                XCTAssertEqual(finish, .cancelled)
                XCTAssertEqual(r.tokens, [])
                XCTAssertEqual(reports, reports.sorted(), "progress never goes back")
                XCTAssertEqual(e.liveTokens, Array(ids[..<kept]), "stopped at \(stopAt)")
                let again = try e.generateTokens(prompt: ids, options: o)
                XCTAssertEqual(again.telemetry.cachedPrefixTokens, kept)
                XCTAssertEqual(again.tokens, cold, "draft layer \(mtp), stopped at \(stopAt)")
            }
        }
    }

    /// Turbo reads the prompt with every expert too, so its replies don't depend on the chunk size either. The older preset
    /// that drafts from memory only has to get through a long prompt.
    func testTurboTakesLongChunks() throws {
        let ids = tokens(600, seed: 15)
        var turbo = GenerationOptions(maxTokens: 12, useMTP: true)
        turbo.applyFlashTurbo()
        turbo.stopOnEOS = false
        turbo.usePrefixCache = false
        let a = try makeEngine(chunk: 32, streamed: true).generateTokens(prompt: ids, options: turbo).tokens
        XCTAssertEqual(try makeEngine(chunk: 256, streamed: true).generateTokens(prompt: ids, options: turbo).tokens, a)
        var resident = turbo
        resident.applyResidentTurbo()
        let e = try makeEngine(chunk: 256, streamed: true)
        for _ in 0..<2 { XCTAssertEqual(try e.generateTokens(prompt: ids, options: resident).tokens.count, 12) }
    }

    // MARK: Two chunks at once

    /// Flash reads in pairs unless told otherwise, and the memory plan counts exactly what that allocates.
    func testPairsAreTheDefaultAndCounted() throws {
        XCTAssertTrue(EngineOptions().pairPromptChunks)
        for chunk in [96, 256] {
            let e = try makeEngine(chunk: chunk, streamed: true, pairs: true)
            let own = Mirror(reflecting: e.scratch).children.compactMap { $0.value as? MTLBuffer }
            let extra = Mirror(reflecting: try XCTUnwrap(e.pairScratch)).children.compactMap { $0.value as? MTLBuffer }
                .filter { b in !own.contains { $0 === b } }
            XCTAssertEqual(extra.reduce(0) { $0 + $1.length }, e.config.chunkPairBytes(rows: chunk), "chunk \(chunk)")
        }
        XCTAssertNil(try makeEngine(chunk: 32, streamed: true, pairs: true).pairScratch, "nothing to pair")
        XCTAssertNil(try makeEngine(chunk: 256, streamed: false, pairs: true).pairScratch, "nothing to read")
        let c = try makeEngine(chunk: 32, streamed: true).config
        XCTAssertEqual(c.chunkPairBytes(rows: 32), 0)
        XCTAssertEqual(c.streamedChunkBytes, c.longChunkBytes(rows: 1_024) + c.chunkPairBytes(rows: 1_024))
    }

    /// A pair leaves the bits that its two chunks leave one after the other, and reads less. The lengths give one pair,
    /// a pair with a short second chunk, pairs on both sides of the 2,048 sparse-attention rows, and no pair at all.
    func testPairsLeaveTheSameState() throws {
        let one = try makeEngine(chunk: 256, streamed: true), two = try makeEngine(chunk: 256, streamed: true, pairs: true)
        for mtp in [true, false] {
            var o = GenerationOptions(maxTokens: 1, useMTP: mtp)
            o.stopOnEOS = false
            o.usePrefixCache = false
            for n in [250, 300, 536, 600, 2_570] {
                one.reset(); two.reset()
                let ids = tokens(n, seed: UInt64(n))
                let a = try one.generateTokens(prompt: ids, options: o), b = try two.generateTokens(prompt: ids, options: o)
                XCTAssertEqual(a.tokens, b.tokens, "\(n) tokens, draft layer \(mtp)")
                let last = PromptChunkTests.lastRow(one, n)
                PromptChunkTests.assertSameState(two, one, lastRows: (last, last), "\(n) tokens, draft layer \(mtp)")
                if n >= 536 { XCTAssertLessThan(b.telemetry.streamedBytes, a.telemetry.streamedBytes, "\(n) tokens") }
            }
        }
    }

    /// Checkpoints, the snapshot for Retry, and the next turn work as without pairs. A checkpoint can end a pair but not
    /// fall inside one.
    func testPairsKeepSnapshotsAndReplies() throws {
        for milestones in [[512], [256], [768]] {
            let one = try makeEngine(chunk: 256, streamed: true, milestones: milestones)
            let two = try makeEngine(chunk: 256, streamed: true, pairs: true, milestones: milestones)
            for overlap in [true, false] {
                var o = GenerationOptions(maxTokens: 16, useMTP: true)
                o.stopOnEOS = false
                o.asyncExpertOverlap = overlap   // pairs need it, so this must fall back to single chunks
                let ids = tokens(1_100, seed: 31), edited = Array(ids[..<800]) + tokens(300, seed: 32)
                for (what, prompt) in [("first", ids), ("retry", ids), ("edited", edited), ("longer", ids + tokens(700, seed: 33))] {
                    let a = try one.generateTokens(prompt: prompt, options: o), b = try two.generateTokens(prompt: prompt, options: o)
                    XCTAssertEqual(a.tokens, b.tokens, "\(what), checkpoint \(milestones), overlap \(overlap)")
                    XCTAssertEqual(a.telemetry.cachedPrefixTokens, b.telemetry.cachedPrefixTokens, "\(what), checkpoint \(milestones)")
                }
            }
        }
    }

    /// Stopping inside a pair goes back to its start, and the next request gives the usual reply.
    func testStoppingInsideAPairGoesBackToItsStart() throws {
        let ids = tokens(1_200, seed: 41)
        for mtp in [true, false] {
            var o = GenerationOptions(maxTokens: 16, useMTP: mtp)
            o.stopOnEOS = false
            let cold = try makeEngine(chunk: 256, streamed: true).generateTokens(prompt: ids, options: o).tokens
            for (stopAt, kept) in [(3, 0), (400, 0), (512 + 300, 512)] {
                let e = try makeEngine(chunk: 256, streamed: true, pairs: true)
                var processed = 0, reports: [Int] = []
                _ = try e.generateTokens(prompt: ids, options: o, isCancelled: { processed >= stopAt }) {
                    if case .promptProgress(let n, _) = $0 { processed = n; reports.append(n) }
                }
                XCTAssertEqual(reports, reports.sorted())
                XCTAssertEqual(e.liveTokens, Array(ids[..<kept]), "stopped at \(stopAt)")
                let again = try e.generateTokens(prompt: ids, options: o)
                XCTAssertEqual(again.telemetry.cachedPrefixTokens, kept)
                XCTAssertEqual(again.tokens, cold, "draft layer \(mtp), stopped at \(stopAt)")
            }
        }
    }
}
