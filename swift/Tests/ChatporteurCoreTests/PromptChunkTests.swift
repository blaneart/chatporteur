import Foundation
import XCTest
@testable import ChatporteurCore

/// Longer prompt chunks must leave the same state as 32-token ones, apart from the last-bit differences between batch sizes.
final class PromptChunkTests: XCTestCase {
    static let longer = [96]

    /// Nano's attention, indexer and expert shapes at a small width, so the prompts take the same kernels as the real model.
    static let cfg: MistralModelConfig = {
        var c = MistralModelConfig.synthetic(pattern: "M-M*EME*E", hidden: 256, vocab: 512, experts: 64, topK: 10)
        c.numAttentionHeads = 16
        c.headDim = 256; c.vHeadDim = 256
        c.indexTopk = 2_048; c.indexNHeads = 4; c.indexHeadDim = 128
        c.mtp?.dsaTopK = 2_048; c.mtp?.dsaHeads = 4; c.mtp?.dsaHeadDim = 128
        c.indexTopkPattern = []
        c.finalize()
        return c
    }()
    static let store: MemoryWeightStore = try! SyntheticCheckpoint.build(config: cfg, context: TS.ctx, seed: 21)

    private func makeEngine(chunk: Int) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 4_096
        o.prefillChunkRows = chunk
        o.lmHeadPasses = 4
        o.pinResidency = false
        let e = try MistralEngine(config: Self.cfg, weights: Self.store, options: o, context: TS.ctx)
        XCTAssertEqual(e.chunkRows, chunk)
        return e
    }

    private func tokens(_ n: Int, seed: UInt64 = 1) -> [Int] {
        var r = SplitMix64(seed: seed)
        return (0..<n).map { _ in Int(r.next() % 512) }
    }

    private func floats(_ b: MTLBuffer, _ n: Int) -> [Float] { TS.read(BufferRef(b), n) }

    /// Everything the next token reads: caches, recurrent states and the last hidden row.
    private func state(_ e: MistralEngine, lastRow: Int) -> [(name: String, values: [Float])] {
        let c = Self.cfg, n = e.position, D = c.hiddenSize
        var out = [("hidden", Array(floats(e.scratch.hidden, (lastRow + 1) * D).suffix(D)))]
        for (i, l) in e.layers.enumerated() {
            if let g = l.gdp {
                out.append(("layer \(i) state", floats(g.state, g.state.length / 4)))
                out.append(("layer \(i) conv", floats(g.convState, g.convState.length / 4)))
            }
            if let a = l.mqa {
                out.append(("layer \(i) keys", floats(a.kCache, n * c.headDim)))
                out.append(("layer \(i) values", floats(a.vCache, n * c.vHeadDim)))
                if let ix = a.indexer { out.append(("layer \(i) indexer", floats(ix.keyCache, n * ix.dim))) }
            }
        }
        return out
    }

    private func assertSameState(_ a: MistralEngine, _ b: MistralEngine, lastRows: (Int, Int), _ what: String) {
        for (x, y) in zip(state(a, lastRow: lastRows.0), state(b, lastRow: lastRows.1)) {
            let largest = y.values.reduce(0) { max($0, abs($1)) }
            let worst = zip(x.values, y.values).reduce(0) { max($0, abs($1.0 - $1.1)) }
            XCTAssertTrue(x.values.allSatisfy(\.isFinite), "\(what) \(x.name)")
            // This model's 8- and 32-token chunks already differ by up to 4e-6 of the largest value.
            XCTAssertLessThanOrEqual(worst, 4e-6 * max(1, largest), "\(what) \(x.name): largest value \(largest)")
        }
    }

    func testLongerChunksLeaveTheSameState() throws {
        let short = try makeEngine(chunk: 32)
        for chunk in Self.longer {
            let long = try makeEngine(chunk: chunk)
            // One short of, exactly and one past a chunk, odd remainders, and both sides of the 2,048 sparse-attention rows.
            for n in [chunk - 1, chunk, chunk + 1, 2 * chunk + 37, 2_047, 2_049, 2_048 + chunk / 2, 2_048 + chunk + 5] {
                let ids = tokens(n, seed: UInt64(n))
                short.reset(); long.reset()
                let a = try short.forwardArgmax(ids), b = try long.forwardArgmax(ids)
                XCTAssertEqual(a, b, "chunk \(chunk), \(n) tokens")
                assertSameState(long, short, lastRows: ((n - 1) % chunk, (n - 1) % 32), "chunk \(chunk), \(n) tokens")
            }
        }
    }

    /// A cached prefix can end anywhere, so a chunk needn't start at a multiple of its size when it crosses the threshold.
    func testChunkCrossingTheSparseThresholdFromAnOddStart() throws {
        let short = try makeEngine(chunk: 32)
        for chunk in Self.longer {
            let long = try makeEngine(chunk: chunk)
            for start in [2_047, 2_048 - 13, 2_048 - chunk + 1] {
                let ids = tokens(start + chunk, seed: UInt64(start))
                for e in [short, long] {
                    e.reset()
                    _ = try e.forwardArgmax(Array(ids[..<start]))
                }
                let a = try short.forwardArgmax(Array(ids[start...])), b = try long.forwardArgmax(Array(ids[start...]))
                XCTAssertEqual(a, b, "chunk \(chunk) from \(start)")
                assertSameState(long, short, lastRows: (chunk - 1, (chunk - 1) % 32), "chunk \(chunk) from \(start)")
            }
        }
    }

    func testRepliesMatchWithAndWithoutTheDraftLayer() throws {
        let short = try makeEngine(chunk: 32)
        for chunk in Self.longer {
            let long = try makeEngine(chunk: chunk)
            for n in [chunk + 3, 2 * chunk, 2_048 + 3 * chunk / 2] {
                for (mtp, cache) in [(false, false), (true, false), (true, true)] {
                    var o = GenerationOptions(maxTokens: 24, useMTP: mtp)
                    o.stopOnEOS = false
                    o.usePrefixCache = cache
                    let ids = tokens(n, seed: UInt64(7 * n))
                    let a = try short.generateTokens(prompt: ids, options: o), b = try long.generateTokens(prompt: ids, options: o)
                    XCTAssertEqual(a.tokens, b.tokens, "chunk \(chunk), \(n) tokens, draft layer \(mtp), cache \(cache)")
                    XCTAssertEqual(a.telemetry.mtpAccepted, b.telemetry.mtpAccepted, "chunk \(chunk), \(n) tokens")
                }
            }
        }
    }

    /// Only the prompt gets longer chunks. Verify blocks, and what is sized by them, stay at 32 rows.
    func testLongerChunksKeepVerifyBlocksAt32Rows() throws {
        let e = try makeEngine(chunk: 96)
        XCTAssertEqual(e.maxRows, 32)
        XCTAssertEqual(e.scratch.idxScores.length, 32 * 4_096 * 4)
        var o = EngineOptions()
        o.maxContext = 256; o.maxBatchRows = 8; o.lmHeadPasses = 4; o.pinResidency = false
        let small = try MistralEngine(config: EngineTests.cfg, weights: EngineTests.store, options: o, context: TS.ctx)
        XCTAssertEqual(small.chunkRows, 8, "a small batch size also limits the prompt chunk")
    }

    /// A reply stopped after one token leaves the whole last chunk's draft rows pending, which a snapshot has to hold.
    func testPendingDraftRowsOfALongChunkSurviveASnapshot() throws {
        var one = GenerationOptions(maxTokens: 1, useMTP: true)
        one.stopOnEOS = false
        one.usePrefixCache = false
        var more = one
        more.maxTokens = 16
        more.usePrefixCache = true
        let e = try makeEngine(chunk: 96), ids = tokens(90, seed: 5)
        let first = try e.generateTokens(prompt: ids, options: one).tokens
        let pending = e.position - e.mtpPosition
        XCTAssertGreaterThan(pending, 32)
        let next = e.liveTokens + first + tokens(9, seed: 6)
        _ = try e.generateTokens(prompt: tokens(40, seed: 8), options: more)   // moves the first chat to the pool
        let resumed = try e.generateTokens(prompt: next, options: more)
        XCTAssertGreaterThanOrEqual(resumed.telemetry.cachedPrefixTokens, 88)
        let fresh = try makeEngine(chunk: 96).generateTokens(prompt: next, options: more)
        XCTAssertEqual(resumed.tokens, fresh.tokens)
    }
}
