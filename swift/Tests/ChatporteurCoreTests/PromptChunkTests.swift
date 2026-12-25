import Foundation
import XCTest
@testable import ChatporteurCore

/// Prompt chunks of several 32-token blocks must leave exactly the state that reading the blocks one by one leaves.
final class PromptChunkTests: XCTestCase {
    static let longer = [96, 256, 512]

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

    /// The memory plan for streamed experts relies on this formula.
    func testLongChunkBytesMatchTheBuffers() throws {
        func allocated(_ chunk: Int) throws -> Int {
            Mirror(reflecting: try makeEngine(chunk: chunk).scratch).children.reduce(0) { $0 + (($1.value as? MTLBuffer)?.length ?? 0) }
        }
        XCTAssertEqual(try allocated(256) - allocated(128), Self.cfg.longChunkBytes(rows: 256) - Self.cfg.longChunkBytes(rows: 128))
        XCTAssertEqual(Self.cfg.longChunkBytes(rows: 32), 0)
    }

    private func tokens(_ n: Int, seed: UInt64 = 1) -> [Int] {
        var r = SplitMix64(seed: seed)
        return (0..<n).map { _ in Int(r.next() % 512) }
    }

    static func floats(_ b: MTLBuffer, _ n: Int) -> [Float] { TS.read(BufferRef(b), n) }

    /// The first `n` rows as floats. FP8 rows are widened byte by byte, because their words aren't meaningful floats.
    static func cacheRows(_ b: ContextRowBuffer, _ n: Int) -> [Float] {
        guard b.rowBytes == FP8Cache.kvRowBytes || b.rowBytes == FP8Cache.indexerRowBytes else { return floats(b.buffer, n * b.rowBytes / 4) }
        let p = b.buffer.contents().bindMemory(to: UInt8.self, capacity: n * b.rowBytes)
        return (0..<n * b.rowBytes).map { Float(p[$0]) }
    }

    /// Everything the next token reads: caches, recurrent states and the last hidden row.
    static func state(_ e: MistralEngine, lastRow: Int) -> [(name: String, values: [Float])] {
        let n = e.position, D = e.config.hiddenSize
        var out = [("hidden", Array(floats(e.scratch.hidden, (lastRow + 1) * D).suffix(D)))]
        for (i, l) in e.layers.enumerated() {
            if let g = l.gdp {
                out.append(("layer \(i) state", floats(g.state, g.state.length / 4)))
                out.append(("layer \(i) conv", floats(g.convState, g.convState.length / 4)))
            }
            if let a = l.mqa {
                for b in a.rowBuffers { out.append(("layer \(i) \(b.label)", cacheRows(b, n))) }
            }
        }
        return out
    }

    static func assertSameState(_ a: MistralEngine, _ b: MistralEngine, lastRows: (Int, Int), _ what: String) {
        for (x, y) in zip(state(a, lastRow: lastRows.0), state(b, lastRow: lastRows.1)) {
            XCTAssertTrue(x.values.allSatisfy(\.isFinite), "\(what) \(x.name)")
            XCTAssertTrue(x.values.elementsEqual(y.values) { $0.bitPattern == $1.bitPattern }, "\(what) \(x.name)")
        }
    }

    /// Row of the last token in the engine's buffers after reading `n` tokens from an empty state.
    static func lastRow(_ e: MistralEngine, _ n: Int) -> Int {
        var i = 0
        while true {
            let end = e.chunkEnd(from: i, limit: n, chunk: e.chunkRows)
            if end == n { return end - i - 1 }
            i = end
        }
    }

    func testChunksEndAtWholeBlocks() throws {
        func ends(_ start: Int, _ limit: Int, chunk: Int) -> [Int] {
            var out: [Int] = [], i = start
            while i < limit { i = e.chunkEnd(from: i, limit: limit, chunk: chunk); out.append(i) }
            return out
        }
        let e = try makeEngine(chunk: 256)
        XCTAssertEqual(ends(0, 600, chunk: 256), [256, 512, 576, 600])
        XCTAssertEqual(ends(40, 600, chunk: 256), [64, 256, 512, 576, 600], "a cached prefix can end inside a block")
        XCTAssertEqual(ends(40, 60, chunk: 256), [60])
        XCTAssertEqual(ends(0, 100, chunk: 32), [32, 64, 96, 100])
        XCTAssertEqual(ends(3, 20, chunk: 8), [8, 16, 20])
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
                Self.assertSameState(long, short, lastRows: (Self.lastRow(long, n), Self.lastRow(short, n)), "chunk \(chunk), \(n) tokens")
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
                Self.assertSameState(long, short, lastRows: (Self.lastRow(long, chunk), Self.lastRow(short, chunk)), "chunk \(chunk) from \(start)")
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
        let e = try makeEngine(chunk: 96), ids = tokens(96, seed: 5)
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
