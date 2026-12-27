import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

/// Numerical parity & M4 Pro micro-benchmarks for the Metal 3 non-NAX prefill and MXFP4 kernels
/// (`indexer_scores_tiled`, `mqa_sparse_sdpa_sg`, `affine_qmm_{q8,q4}_sg`, `dense_qmm_bf16_sg`,
/// `mxfp4_relu2_w1_fast`, `mxfp4_w2_wsum_fast`).
final class Metal3PrefillTests: XCTestCase {
    let ctx = TS.ctx

    func testTiledIndexerMatchesScalarAndBenchmarks() throws {
        let H = 4, D = 128
        let ws: Float = 1 / Float(H * D).squareRoot()
        let shapes: [(qLen: Int, kvLen: Int, qPad: Int, kvPad: Int, wPad: Int)] = [
            (1, 64, 0, 0, 0),
            (8, 129, 16, 8, 2),
            (32, 256, 0, 0, 0),
            (37, 513, 8, 4, 1),
        ]
        for (idx, s) in shapes.enumerated() {
            let qStride = H * D + s.qPad
            let kvStride = D + s.kvPad
            let wStride = H + s.wPad
            let q = TS.buf(TS.randn(s.qLen * qStride, amp: 1.0, seed: UInt64(100 + idx)))
            let kc = TS.buf(TS.randn(s.kvLen * kvStride, amp: 1.0, seed: UInt64(200 + idx)))
            let w = TS.buf(TS.randn(s.qLen * wStride, amp: 1.0, seed: UInt64(300 + idx)))
            let outRef = TS.zeros(s.qLen * s.kvLen)
            let outFast = TS.zeros(s.qLen * s.kvLen)
            let p = IndexerParams(nHeads: UInt32(H), headDim: UInt32(D), kvLen: UInt32(s.kvLen), qLen: UInt32(s.qLen),
                                  kvStride: UInt32(kvStride), qStride: UInt32(qStride), wStride: UInt32(wStride), wScale: ws)
            try ctx.run { e in
                try e.indexerScores(q: q, keys: kc, weights: w, out: outRef, params: p)
                try e.indexerScoresTiled(q: q, keys: kc, weights: w, out: outFast, params: p)
            }
            let a = TS.read(outFast, s.qLen * s.kvLen)
            let b = TS.read(outRef, s.qLen * s.kvLen)
            let qOff = s.kvLen - s.qLen
            var maxErr: Float = 0
            for t in 0..<s.qLen {
                for j in 0..<s.kvLen {
                    let k = t * s.kvLen + j
                    if j > qOff + t {
                        XCTAssertEqual(a[k], -Float.infinity, "masked (\(s.qLen)x\(s.kvLen)) t=\(t) j=\(j)")
                        XCTAssertEqual(b[k], -Float.infinity)
                    } else {
                        maxErr = max(maxErr, abs(a[k] - b[k]))
                    }
                }
            }
            XCTAssertLessThan(maxErr, 2e-4, "tiled indexer parity (\(s.qLen)x\(s.kvLen)) maxErr=\(maxErr)")
        }

        // Micro-benchmark: qLen=32, kvLen=4096 (NemoChonk DSA shape)
        let M = 32, N = 4096
        let q = TS.buf(TS.randn(M * H * D, amp: 0.5, seed: 401))
        let kc = TS.buf(TS.randn(N * D, amp: 0.5, seed: 402))
        let w = TS.buf(TS.randn(M * H, amp: 0.5, seed: 403))
        let out = TS.zeros(M * N)
        let p = IndexerParams(nHeads: UInt32(H), headDim: UInt32(D), kvLen: UInt32(N), qLen: UInt32(M),
                              kvStride: UInt32(D), qStride: UInt32(H * D), wStride: UInt32(H), wScale: ws)
        let iters = 5
        _ = try ctx.run { e in try e.indexerScores(q: q, keys: kc, weights: w, out: out, params: p) }
        _ = try ctx.run { e in try e.indexerScoresTiled(q: q, keys: kc, weights: w, out: out, params: p) }
        let tScalar = try ctx.run { e in for _ in 0..<iters { try e.indexerScores(q: q, keys: kc, weights: w, out: out, params: p) } } * 1000 / Double(iters)
        let tTiled = try ctx.run { e in for _ in 0..<iters { try e.indexerScoresTiled(q: q, keys: kc, weights: w, out: out, params: p) } } * 1000 / Double(iters)
        print(String(format: "[BENCH] indexer_scores (M=32, N=4096): scalar %.3f ms vs tiled %.3f ms (%.2fx)", tScalar, tTiled, tScalar / max(tTiled, 1e-6)))
        XCTAssertLessThan(tTiled, tScalar, "tiled Metal 3 indexer should beat scalar")
    }

    func testIndexerScoresSmallTMatchesReference() throws {
        let D = 128
        for H in [4, 8] {
            let ws: Float = 1 / (Float(D).squareRoot() * Float(H).squareRoot())
            for kvLen in [63, 256, 4097] {
                for T in [1, 2, 4, 7] {
                    for treeSplit in [0, 3] {
                        let seedBase = UInt64(H * 100_000 + kvLen * 10 + T * 3 + treeSplit)
                        let q = TS.buf(TS.randn(T * H * D, amp: 1.0, seed: seedBase + 1))
                        let kc = TS.buf(TS.randn(kvLen * D, amp: 1.0, seed: seedBase + 2))
                        let w = TS.buf(TS.randn(T * H, amp: 1.0, seed: seedBase + 3))
                        let outRef = TS.zeros(T * kvLen)
                        let outSmall = TS.zeros(T * kvLen)
                        let p = IndexerParams(nHeads: UInt32(H), headDim: UInt32(D), kvLen: UInt32(kvLen), qLen: UInt32(T),
                                              kvStride: UInt32(D), qStride: UInt32(H * D), wStride: UInt32(H),
                                              wScale: ws, treeSplit: UInt32(treeSplit))
                        try ctx.run { e in
                            try e.indexerScores(q: q, keys: kc, weights: w, out: outRef, params: p)
                            try e.indexerScoresSmallT(q: q, keys: kc, weights: w, out: outSmall, params: p)
                        }
                        let ref = TS.read(outRef, T * kvLen)
                        let got = TS.read(outSmall, T * kvLen)
                        let b0 = kvLen - T
                        for t in 0..<T {
                            let qPos = b0 + t
                            for j in 0..<kvLen {
                                let k = t * kvLen + j
                                let masked = (j > qPos) || (treeSplit > 0 && t >= treeSplit && j > b0 && j < b0 + treeSplit)
                                if masked {
                                    XCTAssertEqual(got[k], -Float.infinity,
                                                   "small_t masked H=\(H) K=\(kvLen) T=\(T) split=\(treeSplit) t=\(t) j=\(j)")
                                    XCTAssertEqual(ref[k], -Float.infinity)
                                }
                            }
                        }
                        XCTAssertEqual(got.map(\.bitPattern), ref.map(\.bitPattern),
                                       "small_t must be bit-exact H=\(H) K=\(kvLen) T=\(T) split=\(treeSplit)")
                    }
                }
            }
        }
    }

    /// The engine scores blocks of 1-7 rows with one kernel and longer ones with another. A token must select the same
    /// keys whichever block it lands in, or speculative and serial decoding drift apart.
    func testIndexerKernelsAgreeBitForBitAcrossRowCounts() throws {
        let D = 128, K = 3000
        for H in [1, 4, 6, 8] {
            let kc = TS.buf(TS.randn(K * D, amp: 1, seed: UInt64(900 + H)))
            for T in [1, 6, 7, 8, 9, 32] {
                let q = TS.buf(TS.randn(T * H * D, amp: 1, seed: UInt64(910 + H * 40 + T)))
                let w = TS.buf(TS.randn(T * H, amp: 1, seed: UInt64(920 + H * 40 + T)))
                let p = IndexerParams(nHeads: UInt32(H), headDim: UInt32(D), kvLen: UInt32(K), qLen: UInt32(T),
                                      kvStride: UInt32(D), qStride: UInt32(H * D), wStride: UInt32(H),
                                      wScale: 1 / (Float(D).squareRoot() * Float(H).squareRoot()))
                let ref = TS.zeros(T * K), fast = TS.zeros(T * K)
                try ctx.run { e in
                    try e.indexerScores(q: q, keys: kc, weights: w, out: ref, params: p)
                    if T < 8 {
                        try e.indexerScoresSmallT(q: q, keys: kc, weights: w, out: fast, params: p)
                    } else {
                        try e.indexerScoresTiled(q: q, keys: kc, weights: w, out: fast, params: p)
                    }
                }
                XCTAssertEqual(TS.read(fast, T * K).map(\.bitPattern), TS.read(ref, T * K).map(\.bitPattern), "H=\(H) T=\(T)")
            }
        }
    }

    /// Two keys tie at the top-k cutoff in the reference order, but not if heads 1 and 5 are added together first.
    func testSmallTIndexerSelectsTheReferenceKeyOnATie() throws {
        let dim = 128, heads = 8, count = 4096, topK = 2048
        var q = [Float](repeating: 0, count: heads * dim)
        for h in 0..<heads { q[h * dim + h] = 1 }
        var keys = [Float](repeating: 0, count: count * dim)
        for j in 0..<(topK - 1) { keys[j * dim] = 2 }
        keys[(topK - 1) * dim] = 1
        keys[topK * dim] = 1
        keys[topK * dim + 1] = 0x1.8p-25
        keys[topK * dim + 5] = 0x1.8p-25
        let query = TS.buf(q), kc = TS.buf(keys), weights = TS.buf([Float](repeating: 32, count: heads))
        let scalar = TS.zeros(count), fast = TS.zeros(count), a = TS.zeros(topK), b = TS.zeros(topK)
        let p = IndexerParams(nHeads: UInt32(heads), headDim: UInt32(dim), kvLen: UInt32(count), qLen: 1,
                              kvStride: UInt32(dim), qStride: UInt32(heads * dim), wStride: UInt32(heads),
                              wScale: 1 / (Float(dim).squareRoot() * Float(heads).squareRoot()))
        try ctx.run { e in
            try e.indexerScores(q: query, keys: kc, weights: weights, out: scalar, params: p)
            try e.indexerScoresSmallT(q: query, keys: kc, weights: weights, out: fast, params: p)
            try e.indexerTopKRadix(scores: scalar, outSel: a, rows: 1, kvLen: count, topK: topK)
            try e.indexerTopKRadix(scores: fast, outSel: b, rows: 1, kvLen: count, topK: topK)
        }
        XCTAssertEqual(TS.readI32(b, topK), TS.readI32(a, topK))
    }

    func testSimdgroupSparseAndDenseMQAMatchesScalarAndBenchmarks() throws {
        let H = 16, D = 256
        let qStride = H * D + 2 * D // matches real QKV packed row stride
        let scale: Float = 1 / Float(D).squareRoot()
        let cases: [(qLen: Int, kvLen: Int, nSel: Int)] = [
            (1, 37, 0),      // dense causal, non-multiple of 16
            (7, 130, 0),     // dense causal multi-row
            (32, 256, 0),    // dense causal full chunk
            (5, 200, 32),    // sparse exact top-k
            (19, 300, 73),   // sparse non-multiple of 16 with invalid/future entries
        ]
        for (idx, c) in cases.enumerated() {
            let q = TS.buf(TS.randn(c.qLen * qStride, amp: 0.7, seed: UInt64(500 + idx)))
            let kc = TS.buf(TS.randn(c.kvLen * D, amp: 0.7, seed: UInt64(600 + idx)))
            let vc = TS.buf(TS.randn(c.kvLen * D, amp: 0.7, seed: UInt64(700 + idx)))
            var selRef: BufferRef? = nil
            if c.nSel > 0 {
                var r = SplitMix64(seed: UInt64(800 + idx))
                var sel = [Int32](repeating: 0, count: c.qLen * c.nSel)
                for t in 0..<c.qLen {
                    let qPos = c.kvLen - c.qLen + t
                    for j in 0..<c.nSel {
                        if j == 0 { sel[t * c.nSel + j] = Int32(min(qPos, 0)) }
                        else if j % 17 == 1 { sel[t * c.nSel + j] = -1 }
                        else if j % 19 == 2 { sel[t * c.nSel + j] = Int32(qPos + 5) }
                        else { sel[t * c.nSel + j] = Int32(r.next() % UInt64(max(1, qPos + 1))) }
                    }
                }
                selRef = TS.bufI32(sel)
            }
            let outRef = TS.zeros(c.qLen * H * D)
            let outFast = TS.zeros(c.qLen * H * D)
            let p = SDPAParams(nHeads: UInt32(H), headDim: UInt32(D), kvLen: UInt32(c.kvLen), qLen: UInt32(c.qLen),
                               nSel: UInt32(c.nSel), scale: scale, qStride: UInt32(qStride),
                               outStride: UInt32(H * D), kvStride: UInt32(D))
            try ctx.run { e in
                try e.mqaSDPA(q: q, keys: kc, values: vc, selected: selRef, out: outRef, params: p)
                try e.mqaSDPASimdgroup(q: q, keys: kc, values: vc, selected: selRef, out: outFast, params: p)
            }
            TS.assertClose(TS.read(outFast, c.qLen * H * D), TS.read(outRef, c.qLen * H * D),
                           rtol: 2e-4, atol: 2e-4, "mqa_sg q=\(c.qLen) kv=\(c.kvLen) sel=\(c.nSel)")
        }

        // Micro-benchmark: qLen=32, kvLen=4096, nSel=2048 (NemoChonk sparse MQA prefill)
        let M = 32, N = 4096, NS = 2048
        let q = TS.buf(TS.randn(M * qStride, amp: 0.5, seed: 851))
        let kc = TS.buf(TS.randn(N * D, amp: 0.5, seed: 852))
        let vc = TS.buf(TS.randn(N * D, amp: 0.5, seed: 853))
        var sel = [Int32](repeating: 0, count: M * NS)
        for t in 0..<M { for j in 0..<NS { sel[t * NS + j] = Int32(j * 2) } }
        let selBuf = TS.bufI32(sel)
        let out = TS.zeros(M * H * D)
        let p = SDPAParams(nHeads: UInt32(H), headDim: UInt32(D), kvLen: UInt32(N), qLen: UInt32(M),
                           nSel: UInt32(NS), scale: scale, qStride: UInt32(qStride),
                           outStride: UInt32(H * D), kvStride: UInt32(D))
        let iters = 5
        _ = try ctx.run { e in try e.mqaSDPA(q: q, keys: kc, values: vc, selected: selBuf, out: out, params: p) }
        _ = try ctx.run { e in try e.mqaSDPASimdgroup(q: q, keys: kc, values: vc, selected: selBuf, out: out, params: p) }
        let tScalar = try ctx.run { e in for _ in 0..<iters { try e.mqaSDPA(q: q, keys: kc, values: vc, selected: selBuf, out: out, params: p) } } * 1000 / Double(iters)
        let tSG = try ctx.run { e in for _ in 0..<iters { try e.mqaSDPASimdgroup(q: q, keys: kc, values: vc, selected: selBuf, out: out, params: p) } } * 1000 / Double(iters)
        print(String(format: "[BENCH] mqa_sparse_sdpa (M=32, top-2048/4096, 16x256): scalar %.3f ms vs sg %.3f ms (%.2fx)", tScalar, tSG, tScalar / max(tSG, 1e-6)))
        XCTAssertLessThan(tSG, tScalar, "simdgroup Metal 3 MQA should beat scalar")
    }

    func testSimdgroupPrefillQMMMatchesQMVAndBenchmarks() throws {
        // Test Q8, Q4, and BF16 with non-multiple-of-32 rows and outDim, plus accumulate=true
        for (idx, shape) in [(M: 8, K: 256, N: 128), (M: 19, K: 320, N: 141), (M: 32, K: 512, N: 256)].enumerated() {
            let x = TS.randn(shape.M * shape.K, amp: 0.7, seed: UInt64(900 + idx))
            let xBuf = TS.buf(x)
            let base = TS.randn(shape.M * shape.N, amp: 0.3, seed: UInt64(950 + idx))

            for bits in [8, 4] {
                let mat = TS.AffineMat(rows: shape.N, cols: shape.K, bits: bits, amp: 0.1, seed: UInt64(1000 + idx * 10 + bits))
                let w = TS.bufU32(mat.words), s = TS.bufU16(mat.scales), b = TS.bufU16(mat.biases)
                for acc in [false, true] {
                    let outRef = acc ? TS.buf(base) : TS.zeros(shape.M * shape.N)
                    let outSG = acc ? TS.buf(base) : TS.zeros(shape.M * shape.N)
                    try ctx.run { e in
                        var r = 0
                        while r < shape.M {
                            let m = min(4, shape.M - r)
                            try e.affineQMV(bits: bits, x: xBuf.advanced(byBytes: r * shape.K * 4),
                                            weight: w, scales: s, biases: b,
                                            out: outRef.advanced(byBytes: r * shape.N * 4),
                                            rows: m, inDim: shape.K, outDim: shape.N, accumulate: acc)
                            r += m
                        }
                        try e.affineQMM(bits: bits, x: xBuf, weight: w, scales: s, biases: b, out: outSG,
                                        rows: shape.M, inDim: shape.K, outDim: shape.N, accumulate: acc)
                    }
                    TS.assertClose(TS.read(outSG, shape.M * shape.N), TS.read(outRef, shape.M * shape.N),
                                   rtol: 2e-4, atol: 2e-4, "qmm_q\(bits) M=\(shape.M) acc=\(acc)")
                }
            }

            // BF16 dense
            let wF = TS.randn(shape.N * shape.K, amp: 0.1, seed: UInt64(1100 + idx))
            let wBF = TS.bufU16(wF.map(BF16.fromFloat))
            let outRef = TS.buf(base), outSG = TS.buf(base)
            try ctx.run { e in
                var r = 0
                while r < shape.M {
                    let m = min(4, shape.M - r)
                    try e.denseBF16(x: xBuf.advanced(byBytes: r * shape.K * 4), weight: wBF,
                                    out: outRef.advanced(byBytes: r * shape.N * 4),
                                    rows: m, inDim: shape.K, outDim: shape.N, accumulate: true)
                    r += m
                }
                try e.denseQMMBF16(x: xBuf, weight: wBF, out: outSG, rows: shape.M, inDim: shape.K, outDim: shape.N,
                                   accumulate: true)
            }
            TS.assertClose(TS.read(outSG, shape.M * shape.N), TS.read(outRef, shape.M * shape.N),
                           rtol: 2e-4, atol: 2e-4, "qmm_bf16 M=\(shape.M)")
        }

        // Micro-benchmark: real NemoChonk wqkvg Q8 (32 x 3072 -> 32 x 18432, ~58 MB weight buffer)
        let M = 32, K = 3072, N = 18432
        let wBuf = try ctx.makeBuffer(length: N * K)
        let sBuf = try ctx.makeBuffer(length: N * (K / 64) * 2)
        let bBuf = try ctx.makeBuffer(length: N * (K / 64) * 2)
        let xBuf = TS.buf(TS.randn(M * K, amp: 0.5, seed: 1201))
        let out = TS.zeros(M * N)
        let w = BufferRef(wBuf), s = BufferRef(sBuf), b = BufferRef(bBuf)
        let iters = 5
        _ = try ctx.run { e in try e.affineQMM(bits: 8, x: xBuf, weight: w, scales: s, biases: b, out: out, rows: M, inDim: K, outDim: N) }
        let tQMV = try ctx.run { e in
            for _ in 0..<iters {
                for r in stride(from: 0, to: M, by: 4) {
                    try e.affineQMV(bits: 8, x: xBuf.advanced(byBytes: r * K * 4), weight: w, scales: s, biases: b,
                                    out: out.advanced(byBytes: r * N * 4), rows: 4, inDim: K, outDim: N, fast: true)
                }
            }
        } * 1000 / Double(iters)
        let tQMM = try ctx.run { e in
            for _ in 0..<iters {
                try e.affineQMM(bits: 8, x: xBuf, weight: w, scales: s, biases: b, out: out, rows: M, inDim: K, outDim: N)
            }
        } * 1000 / Double(iters)
        print(String(format: "[BENCH] affine_q8 prefill (M=32, 3072->18432): 8xM4-QMV %.3f ms vs SG-QMM %.3f ms (%.2fx)", tQMV, tQMM, tQMV / max(tQMM, 1e-6)))
        XCTAssertLessThan(tQMM, tQMV, "Metal 3 simdgroup_matrix QMM should beat repeated M=4 QMV")
    }

    /// GPU milliseconds of one run, the best of three.
    private func ms(_ body: (KernelEncoder) throws -> Void) throws -> Double {
        _ = try ctx.run(body)
        return try (0..<5).map { _ in try ctx.run(body) * 1000 }.min()!
    }

    /// Slot lists of a prompt chunk: a few experts are used far more than the others, as in real prompts.
    private func routes(rows: Int, topK: Int, experts: Int, seed: UInt64) -> (ids: [Int32], scores: [Float]) {
        var r = SplitMix64(seed: seed)
        var ids: [Int32] = [], scores: [Float] = []
        for _ in 0..<rows {
            var row: [Int32] = []
            while row.count < topK {
                let u = r.uniform(), e = Int32(u * u * u * Float(experts))
                if !row.contains(e) { row.append(e) }
            }
            ids += row
            scores += row.map { _ in r.uniform() < 0.05 ? 0 : 0.1 + r.uniform() }
        }
        return (ids, scores)
    }

    func testExpertTilesMatchPerSlotKernels() throws {
        let E = 40, L = 128, I = 192, K = 10
        let m1 = TS.AffineMat(rows: I, cols: L, bits: 2, experts: E, amp: 0.2, seed: 31).gpu
        let m2 = TS.AffineMat(rows: L, cols: I, bits: 2, experts: E, amp: 0.05, seed: 32).gpu
        for T in [1, 3, 33, 130, 512] {
            var (ids, scores) = routes(rows: T, topK: K, experts: E, seed: UInt64(T))
            if T == 33 { ids[7] = -1; scores[7] = 0 }
            let x = TS.buf(TS.randn(T * L, amp: 0.8, seed: UInt64(40 + T))), idx = TS.bufI32(ids), sco = TS.buf(scores)
            let h = TS.zeros(T * K * I), hRef = TS.zeros(T * K * I), part = TS.zeros(T * K * L), partRef = TS.zeros(T * K * L)
            let table = MoETileTable.carve(try ctx.makeBuffer(length: MoETileTable.byteCount(maxSlots: T * K)), maxSlots: T * K)
            try ctx.run { e in
                try e.moeExpertTiles(indices: idx, scores: sco, table: table, nSlots: T * K, experts: E, latentDim: L, hiddenDim: I)
                try e.affine2Tiles(w1: true, x: x, weight: m1.0, scales: m1.1, biases: m1.2, out: h, inDim: L, outDim: I, topK: K,
                                   limit: 16, wStride: I * L / 16, sStride: I * L / 64, table: table)
                try e.affine2W1Fast(x: x, weight: m1.0, scales: m1.1, biases: m1.2, indices: idx, scores: sco, out: hRef, inDim: L,
                                    outDim: I, topK: K, nTok: T, limit: 16, wStride: I * L / 16, sStride: I * L / 64, table: nil)
                try e.affine2Tiles(w1: false, x: hRef, weight: m2.0, scales: m2.1, biases: m2.2, out: part, inDim: I, outDim: L,
                                   topK: K, limit: 0, wStride: I * L / 16, sStride: I * L / 64, table: table)
                try e.affine2W2Fast(h: hRef, weight: m2.0, scales: m2.1, biases: m2.2, indices: idx, scores: sco, part: partRef,
                                    inDim: I, outDim: L, topK: K, nTok: T, wStride: I * L / 16, sStride: I * L / 64, table: nil)
            }
            TS.assertClose(TS.read(h, T * K * I), TS.read(hRef, T * K * I), rtol: 1e-5, atol: 1e-5, "W1 T=\(T)")
            TS.assertClose(TS.read(part, T * K * L), TS.read(partRef, T * K * L), rtol: 1e-5, atol: 1e-5, "W2 T=\(T)")
        }
    }

    /// Weights are exact in both kernels, so only the order of the additions differs.
    func testMXFP4ExpertTilesMatchPerSlotKernels() throws {
        let E = 40, L = 96, I = 192, K = 10   // 96: a last step of fewer than 128 inputs
        var r = SplitMix64(seed: 78)
        func words(_ n: Int) -> BufferRef { TS.bufU32((0..<n).map { _ in UInt32(truncatingIfNeeded: r.next()) }) }
        func scales(_ n: Int, _ e: Int) -> BufferRef { TS.bufU8((0..<n).map { _ in UInt8(e + Int(r.next() % 4)) }) }
        let w1 = words(E * I * L / 8), s1 = scales(E * I * L / 32, 121), w2 = words(E * L * I / 8), s2 = scales(E * L * I / 32, 118)
        for T in [1, 3, 33, 130, 512] {
            var (ids, scores) = routes(rows: T, topK: K, experts: E, seed: UInt64(T))
            if T == 33 { ids[7] = -1; scores[7] = 0 }
            let x = TS.buf(TS.randn(T * L, amp: 0.8, seed: UInt64(40 + T))), idx = TS.bufI32(ids), sco = TS.buf(scores)
            let h = TS.zeros(T * K * I), hRef = TS.zeros(T * K * I), part = TS.zeros(T * K * L), ones = TS.buf([Float](repeating: 1, count: L))
            let sum = TS.zeros(T * L), sumRef = TS.zeros(T * L), normed = TS.zeros(T * L)
            let table = MoETileTable.carve(try ctx.makeBuffer(length: MoETileTable.byteCount(maxSlots: T * K)), maxSlots: T * K)
            try ctx.run { e in
                try e.moeExpertTiles(indices: idx, scores: sco, table: table, nSlots: T * K, experts: E, latentDim: L, hiddenDim: I)
                try e.mxfp4Tiles(w1: true, x: x, weight: w1, scales: s1, out: h, inDim: L, outDim: I, topK: K, limit: 16,
                                 wStride: I * L / 8, sStride: I * L / 32, table: table)
                try e.mxfp4ReLU2W1Fast(x: x, weight: w1, scales: s1, indices: idx, scores: sco, out: hRef, inDim: L, outDim: I,
                                       topK: K, nTok: T, limit: 16, wStride: I * L / 8, sStride: I * L / 32)
                try e.mxfp4Tiles(w1: false, x: hRef, weight: w2, scales: s2, out: part, inDim: I, outDim: L, topK: K, limit: 0,
                                 wStride: I * L / 8, sStride: I * L / 32, table: table)
                try e.moeWSumRMSNorm(part: part, scores: sco, weight: ones, raw: sum, out: normed, rows: T, dim: L, topK: K, eps: 1e-5)
                try e.mxfp4W2WeightedSumFast(h: hRef, weight: w2, scales: s2, indices: idx, scores: sco, out: sumRef, inDim: I,
                                             outDim: L, topK: K, nTok: T, wStride: I * L / 8, sStride: I * L / 32)
            }
            TS.assertClose(TS.read(h, T * K * I), TS.read(hRef, T * K * I), rtol: 1e-5, atol: 2e-5, "W1 T=\(T)")
            TS.assertClose(TS.read(sum, T * L), TS.read(sumRef, T * L), rtol: 1e-5, atol: 1e-4, "W2 T=\(T)")
        }
    }

    /// Hot and staged experts, dead rows, and pruned experts with padded rows, against the kernels for one slot at a time.
    func testOqh2ExpertTilesMatchPerSlotKernels() throws {
        let E = 40, hot = 25, L = 256, I = 512, K = 10, limit: Float = 16
        var r = SplitMix64(seed: 77)
        func words(_ n: Int) -> BufferRef { TS.bufU32((0..<n).map { _ in UInt32(truncatingIfNeeded: r.next()) }) }
        func scales(_ n: Int, dead: Bool) -> [UInt16] {
            (0..<n).map { _ in BF16.fromFloat(dead && r.uniform() < 0.3 ? 1e-8 : 0.005 + 0.02 * r.uniform()) }
        }
        for pruned in [false, true] {
            let R = pruned ? 304 : I   // not a multiple of 64, like Flash's pruned layers
            let w1 = words(E * R * L / 16), rs1 = TS.bufU16(scales(E * R, dead: true))
            let w2 = words(E * L * I / 16), rs2 = TS.bufU16(scales(E * L, dead: false))
            var kept: [UInt16] = []
            for e in 0..<E { kept += (0..<R).map { $0 < R - e ? UInt16($0 * 5 / 3) : 0xFFFF } }
            let rowIdx = pruned ? TS.bufU16(kept) : nil
            func cold(_ b: BufferRef, _ bytesPerExpert: Int) -> BufferRef { b.advanced(byBytes: hot * bytesPerExpert) }
            for T in [1, 33, 130, 512] {
                var (ids, scores) = routes(rows: T, topK: K, experts: E, seed: UInt64(T))
                if T == 33 { ids[7] = -1; scores[7] = 0 }
                let x = TS.buf(TS.randn(T * L, amp: 0.8, seed: UInt64(40 + T))), idx = TS.bufI32(ids), sco = TS.buf(scores)
                let h = TS.zeros(T * K * I), hRef = TS.zeros(T * K * I), part = TS.zeros(T * K * L), partRef = TS.zeros(T * K * L)
                let table = MoETileTable.carve(try ctx.makeBuffer(length: MoETileTable.byteCount(maxSlots: T * K)), maxSlots: T * K)
                try ctx.run { e in
                    try e.moeExpertTiles(indices: idx, scores: sco, table: table, nSlots: T * K, experts: E, latentDim: L, hiddenDim: R)
                    try e.oqh2Tiles(w1: true, x: x, weight: w1, rscale: rs1, rowIdx: rowIdx, out: h, inDim: L, outDim: I, rows: R, topK: K,
                                    limit: limit, wStride: R * L / 16, rsStride: R, idxStride: R, hotSlots: hot,
                                    coldWeight: cold(w1, R * L / 4), coldRscale: cold(rs1, R * 2), coldRowIdx: rowIdx.map { cold($0, R * 2) },
                                    coldWStride: R * L / 16, coldRSStride: R, coldIdxStride: R, table: table)
                    try e.oqh2W1Fast(x: x, weight: w1, rscale: rs1, rowIdx: rowIdx, indices: idx, scores: sco, out: hRef, inDim: L,
                                     outDim: I, packedRows: R, topK: K, nTok: T, limit: limit, wStride: R * L / 16, rsStride: R,
                                     idxStride: R, table: nil)
                    try e.oqh2Tiles(w1: false, x: hRef, weight: w2, rscale: rs2, rowIdx: nil, out: part, inDim: I, outDim: L, rows: L, topK: K,
                                    limit: 0, wStride: I * L / 16, rsStride: L, idxStride: 0, hotSlots: hot,
                                    coldWeight: cold(w2, I * L / 4), coldRscale: cold(rs2, L * 2), coldWStride: I * L / 16,
                                    coldRSStride: L, table: table)
                    try e.oqh2W2Fast(h: hRef, weight: w2, rscale: rs2, indices: idx, scores: sco, part: partRef, inDim: I, outDim: L,
                                     topK: K, nTok: T, wStride: I * L / 16, rsStride: L, table: nil)
                }
                TS.assertClose(TS.read(h, T * K * I), TS.read(hRef, T * K * I), rtol: 1e-5, atol: 1e-5, "W1 T=\(T) pruned=\(pruned)")
                TS.assertClose(TS.read(part, T * K * L), TS.read(partRef, T * K * L), rtol: 1e-5, atol: 1e-5, "W2 T=\(T) pruned=\(pruned)")
                XCTAssertTrue(TS.read(hRef, T * K * I).contains { $0 > 0 }, "the comparison needs live rows")
            }
        }
    }

    func testBenchmarkExpertTiles() throws {
        let E = 512, L = 768, I = 4096, K = 10
        let w1 = BufferRef(try ctx.makeBuffer(length: E * I * L / 4)), w2 = BufferRef(try ctx.makeBuffer(length: E * I * L / 4))
        let sc = BufferRef(try ctx.makeBuffer(length: E * I * L / 32))
        var grouped = Double.infinity   // best ms per token of the kernels that take up to 1,024 slots
        for T in [32, 96, 256, 512] {
            let (ids, scores) = routes(rows: T, topK: K, experts: E, seed: 5)
            let x = TS.buf(TS.randn(T * L, amp: 0.8, seed: 6)), idx = TS.bufI32(ids), sco = TS.buf(scores)
            let h = TS.zeros(T * K * I), part = TS.zeros(T * K * L)
            let tiles = MoETileTable.carve(try ctx.makeBuffer(length: MoETileTable.byteCount(maxSlots: T * K)), maxSlots: T * K)
            let new = try ms { e in
                try e.moeExpertTiles(indices: idx, scores: sco, table: tiles, nSlots: T * K, experts: E, latentDim: L, hiddenDim: I)
                try e.affine2Tiles(w1: true, x: x, weight: w1, scales: sc, biases: sc, out: h, inDim: L, outDim: I, topK: K, limit: 16,
                                   wStride: I * L / 16, sStride: I * L / 64, table: tiles)
                try e.affine2Tiles(w1: false, x: h, weight: w2, scales: sc, biases: sc, out: part, inDim: I, outDim: L, topK: K, limit: 0,
                                   wStride: I * L / 16, sStride: I * L / 64, table: tiles)
            }
            guard T * K <= 1_024 else {
                print(String(format: "[BENCH] experts T=%d: tiles %.2f ms (%.2f per 32 tokens, grouped %.2f)", T, new, new * 32 / Double(T), grouped * 32))
                continue
            }
            let groups = MoEGroupTable.carve(try ctx.makeBuffer(length: MoEGroupTable.byteCount(maxSlots: T * K, maxTok: T)), maxSlots: T * K, maxTok: T)
            let old = try ms { base in
                var e = base; e.useTiledQMM = true
                try e.moeExpertGroup(indices: idx, scores: sco, table: groups, nSlots: T * K, nTok: T)
                try e.affine2W1Fast(x: x, weight: w1, scales: sc, biases: sc, indices: idx, scores: sco, out: h, inDim: L, outDim: I,
                                    topK: K, nTok: T, limit: 16, wStride: I * L / 16, sStride: I * L / 64, table: groups)
                try e.affine2W2Fast(h: h, weight: w2, scales: sc, biases: sc, indices: idx, scores: sco, part: part, inDim: I, outDim: L,
                                    topK: K, nTok: T, wStride: I * L / 16, sStride: I * L / 64, table: groups)
            }
            grouped = min(grouped, old / Double(T))
            print(String(format: "[BENCH] experts T=%d: grouped %.2f ms, tiles %.2f ms", T, old, new))
        }
    }

    func testFastMXFP4MoEMatchesScalarAndBenchmarks() throws {
        // Test parity on E=12, L=768, I=1024, K=10, T=4 (includes zero score slot)
        let E = 12, L = 768, I = 1024, K = 10, T = 4
        var rng = SplitMix64(seed: 1301)
        var w1 = [UInt32](repeating: 0, count: E * I * L / 8)
        var s1 = [UInt8](repeating: 0, count: E * I * L / 32)
        var w2 = [UInt32](repeating: 0, count: E * L * I / 8)
        var s2 = [UInt8](repeating: 0, count: E * L * I / 32)
        for i in 0..<w1.count { w1[i] = UInt32(truncatingIfNeeded: rng.next()) }
        for i in 0..<s1.count { s1[i] = UInt8(120 + (rng.next() % 10)) }
        for i in 0..<w2.count { w2[i] = UInt32(truncatingIfNeeded: rng.next()) }
        for i in 0..<s2.count { s2[i] = UInt8(120 + (rng.next() % 10)) }

        var ids = [Int32](repeating: 0, count: T * K)
        var sc = [Float](repeating: 0, count: T * K)
        for t in 0..<T {
            for k in 0..<K {
                ids[t * K + k] = Int32((t * 3 + k) % E)
                sc[t * K + k] = (t == 1 && k == 3) ? 0.0 : (0.1 + 0.05 * Float(k))
            }
        }
        let x = TS.buf(TS.randn(T * L, amp: 0.5, seed: 1302))
        let w1B = TS.bufU32(w1), s1B = TS.bufU8(s1), w2B = TS.bufU32(w2), s2B = TS.bufU8(s2)
        let idxB = TS.bufI32(ids), scB = TS.buf(sc)
        let hRef = TS.zeros(T * K * I), hFast = TS.zeros(T * K * I)
        let oRef = TS.zeros(T * L), oFast = TS.zeros(T * L)
        let w1S = I * L / 8, s1S = I * L / 32, w2S = L * I / 8, s2S = L * I / 32

        try ctx.run { e in
            try e.mxfp4ReLU2W1(x: x, weight: w1B, scales: s1B, indices: idxB, scores: scB, out: hRef,
                               inDim: L, outDim: I, topK: K, nTok: T, limit: 16, wStride: w1S, sStride: s1S)
            try e.mxfp4W2WeightedSum(h: hRef, weight: w2B, scales: s2B, indices: idxB, scores: scB, out: oRef,
                                     inDim: I, outDim: L, topK: K, nTok: T, wStride: w2S, sStride: s2S)
            try e.mxfp4ReLU2W1Fast(x: x, weight: w1B, scales: s1B, indices: idxB, scores: scB, out: hFast,
                                   inDim: L, outDim: I, topK: K, nTok: T, limit: 16, wStride: w1S, sStride: s1S)
            // Feed identical hRef to isolate W2 kernel parity (W1's clamped ReLU^2 has values up to 256)
            try e.mxfp4W2WeightedSumFast(h: hRef, weight: w2B, scales: s2B, indices: idxB, scores: scB, out: oFast,
                                         inDim: I, outDim: L, topK: K, nTok: T, wStride: w2S, sStride: s2S)
        }
        TS.assertClose(TS.read(hFast, T * K * I), TS.read(hRef, T * K * I), rtol: 2e-4, atol: 2e-4, "mxfp4_w1_fast")
        TS.assertClose(TS.read(oFast, T * L), TS.read(oRef, T * L), rtol: 2e-4, atol: 2e-4, "mxfp4_w2_fast")

        // Micro-benchmark on real NemoChonk MTP shape (L=768, I=4096, K=10, T=1, E=12 -> ~38 MB total)
        let Ireal = 4096
        let w1R = try ctx.makeBuffer(length: E * Ireal * L / 2)
        let s1R = try ctx.makeBuffer(length: E * Ireal * L / 32)
        let w2R = try ctx.makeBuffer(length: E * L * Ireal / 2)
        let s2R = try ctx.makeBuffer(length: E * L * Ireal / 32)
        let hR = TS.zeros(K * Ireal), oR = TS.zeros(L)
        let rw1 = BufferRef(w1R), rs1 = BufferRef(s1R), rw2 = BufferRef(w2R), rs2 = BufferRef(s2R)
        let rw1S = Ireal * L / 8, rs1S = Ireal * L / 32, rw2S = L * Ireal / 8, rs2S = L * Ireal / 32
        let iters = 10
        _ = try ctx.run { e in
            try e.mxfp4ReLU2W1Fast(x: x, weight: rw1, scales: rs1, indices: idxB, scores: scB, out: hR,
                                   inDim: L, outDim: Ireal, topK: K, nTok: 1, limit: 16, wStride: rw1S, sStride: rs1S)
            try e.mxfp4W2WeightedSumFast(h: hR, weight: rw2, scales: rs2, indices: idxB, scores: scB, out: oR,
                                         inDim: Ireal, outDim: L, topK: K, nTok: 1, wStride: rw2S, sStride: rs2S)
        }
        let tOrig = try ctx.run { e in
            for _ in 0..<iters {
                try e.mxfp4ReLU2W1(x: x, weight: rw1, scales: rs1, indices: idxB, scores: scB, out: hR,
                                   inDim: L, outDim: Ireal, topK: K, nTok: 1, limit: 16, wStride: rw1S, sStride: rs1S)
                try e.mxfp4W2WeightedSum(h: hR, weight: rw2, scales: rs2, indices: idxB, scores: scB, out: oR,
                                         inDim: Ireal, outDim: L, topK: K, nTok: 1, wStride: rw2S, sStride: rs2S)
            }
        } * 1000 / Double(iters)
        let tFast = try ctx.run { e in
            for _ in 0..<iters {
                try e.mxfp4ReLU2W1Fast(x: x, weight: rw1, scales: rs1, indices: idxB, scores: scB, out: hR,
                                       inDim: L, outDim: Ireal, topK: K, nTok: 1, limit: 16, wStride: rw1S, sStride: rs1S)
                try e.mxfp4W2WeightedSumFast(h: hR, weight: rw2, scales: rs2, indices: idxB, scores: scB, out: oR,
                                             inDim: Ireal, outDim: L, topK: K, nTok: 1, wStride: rw2S, sStride: rs2S)
            }
        } * 1000 / Double(iters)
        print(String(format: "[BENCH] mxfp4 MoE W1+W2 (T=1, 768->4096->768, top-10): orig %.3f ms vs fast %.3f ms (%.2fx)", tOrig, tFast, tOrig / max(tFast, 1e-6)))
        XCTAssertGreaterThan(tOrig, 0)
        XCTAssertGreaterThan(tFast, 0)
    }
}
