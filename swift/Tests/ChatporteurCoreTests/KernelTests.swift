import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

/// Every Metal kernel in `MistralShaders.metal` vs a CPU Float32/Float64 reference.
final class KernelTests: XCTestCase {
    let ctx = TS.ctx

    func testLibraryCompilesAllKernels() throws {
        let names = ctx.functionNames.filter { !$0.hasPrefix("fp8_") }   // FP8CacheShaders.metal: see FP8CacheTests
        XCTAssertEqual(names.count, 214, "kernel count in MistralShaders.metal (4 BF16 lm_head + 72 original + 26 decode fast-path + 7 Metal 3 prefill/MXFP4 + 6 oQh2 + 59 fast/AMX/shortlist/block-router/tree + 9 Pixtral vision (attention in 4 head sizes) + 3 exact FP32 AMX kernels + 12 certified lm_head kernels + 3 long-ctx top-K/split-K MQA + 4 Nano AMX Q8/affine2 & FP16 moeH + 1 8-bit top2 tree rescore + 1 small-T coalesced indexer + 2 BF16 LoRA kernels + 5 expert tiles)")
        for n in names { XCTAssertNoThrow(try ctx.pipeline(n), n) }
    }

    // MARK: wide residuals

    func testWideReadRMSAndDualRead() throws {
        let R = 3, S = 3, D = 3072
        let st = TS.randn(R * S * D, seed: 1), l1 = TS.randn(S, seed: 2), l2 = TS.randn(S, seed: 3)
        let w1 = TS.randn(D, amp: 0.5, seed: 4).map { $0 + 1 }, w2 = TS.randn(D, amp: 0.5, seed: 5).map { $0 + 1 }
        let o = TS.zeros(R * D), o1 = TS.zeros(R * D), o2 = TS.zeros(R * D)
        try ctx.run { e in
            try e.wideReadRMS(streams: TS.buf(st), readLogit: TS.buf(l1), weight: TS.buf(w1), out: o, rows: R, streamsCount: S, dim: D, eps: 1e-5)
            try e.wideRead2RMS(streams: TS.buf(st), readLogit1: TS.buf(l1), weight1: TS.buf(w1), readLogit2: TS.buf(l2),
                               weight2: TS.buf(w2), out1: o1, out2: o2, rows: R, streamsCount: S, dim: D, eps: 1e-5)
        }
        var ref1: [Float] = [], ref2: [Float] = []
        for r in 0..<R {
            var m1 = [Float](repeating: 0, count: D), m2 = m1
            for s in 0..<S {
                for c in 0..<D {
                    m1[c] += TS.sigmoid(l1[s]) * st[(r * S + s) * D + c]
                    m2[c] += TS.sigmoid(l2[s]) * st[(r * S + s) * D + c]
                }
            }
            ref1 += TS.rms(m1, w1, eps: 1e-5); ref2 += TS.rms(m2, w2, eps: 1e-5)
        }
        TS.assertClose(TS.read(o, R * D), ref1, "wide_read_rms")
        TS.assertClose(TS.read(o1, R * D), ref1, "wide_read2_rms out1")
        TS.assertClose(TS.read(o2, R * D), ref2, "wide_read2_rms out2")
    }

    func testWideWriteAndBroadcast() throws {
        let R = 2, S = 3, D = 512
        let h = TS.randn(R * D, seed: 7), u = TS.randn(R * D, seed: 8), wl = TS.randn(S, seed: 9), rl = TS.randn(S, seed: 10)
        let st = TS.zeros(R * S * D)
        try ctx.run { e in
            try e.broadcastStreams(h: TS.buf(h), streams: st, rows: R, streamsCount: S, dim: D)
            try e.wideWrite(streams: st, update: TS.buf(u), writeLogit: TS.buf(wl), retentionLogit: TS.buf(rl), rows: R,
                            streamsCount: S, dim: D, maxForget: 0.1)
        }
        var ref = [Float](repeating: 0, count: R * S * D)
        for r in 0..<R { for s in 0..<S { for c in 0..<D {
            let w = 2 * TS.sigmoid(wl[s]), ret = 1 - 0.1 * TS.sigmoid(-rl[s])
            ref[(r * S + s) * D + c] = u[r * D + c] * w + h[r * D + c] * ret
        } } }
        TS.assertClose(TS.read(st, R * S * D), ref, "wide_write")
    }

    // MARK: norms / activations

    func testRMSNormLayerNormGated64() throws {
        let R = 3, D = 768
        let x = TS.randn(R * D, amp: 2, seed: 11), w = TS.randn(D, seed: 12), b = TS.randn(D, seed: 13)
        let g = TS.randn(R * D, amp: 3, seed: 14)
        let o1 = TS.zeros(R * D), o2 = TS.zeros(R * D), o3 = TS.zeros(R * D)
        try ctx.run { e in
            try e.rmsNorm(x: TS.buf(x), weight: TS.buf(w), out: o1, rows: R, dim: D, eps: 1e-5)
            try e.layerNorm(x: TS.buf(x), weight: TS.buf(w), bias: TS.buf(b), out: o2, rows: R, dim: D, eps: 1e-6)
            try e.rmsNormGated64(x: TS.buf(x), gate: TS.buf(g), weight: TS.buf(w), out: o3, rows: R, groups: D / 64, eps: 1e-5,
                                 xStride: D, gateStride: D, outStride: D)
        }
        var r1: [Float] = [], r2: [Float] = [], r3: [Float] = []
        for r in 0..<R {
            let row = Array(x[(r * D)..<((r + 1) * D)])
            r1 += TS.rms(row, w, eps: 1e-5)
            let mean = row.reduce(0, +) / Float(D)
            let v = row.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(D)
            r2 += (0..<D).map { (row[$0] - mean) / (v + 1e-6).squareRoot() * w[$0] + b[$0] }
            for grp in 0..<(D / 64) {
                let vals = (0..<64).map { row[grp * 64 + $0] * TS.silu(g[r * D + grp * 64 + $0]) }
                r3 += TS.rms(vals, Array(w[(grp * 64)..<(grp * 64 + 64)]), eps: 1e-5)
            }
        }
        TS.assertClose(TS.read(o1, R * D), r1, "rms_norm")
        TS.assertClose(TS.read(o2, R * D), r2, "layer_norm")
        TS.assertClose(TS.read(o3, R * D), r3, "rms_norm_gated_64")
    }

    func testClampedReLU2AddCopyRows() throws {
        let n = 5000
        let x = TS.randn(n, amp: 40, seed: 15), y = TS.randn(n, seed: 16)
        let o = TS.zeros(n), s = TS.zeros(n), c = TS.zeros(64 * 3)
        try ctx.run { e in
            try e.clampedReLU2(x: TS.buf(x), out: o, count: n, clamp: 16)
            try e.add(a: TS.buf(x), b: TS.buf(y), out: s, count: n)
            try e.copyRows(src: TS.buf(x), dst: c, rows: 3, cols: 64, srcStride: 100, dstStride: 64)
        }
        TS.assertClose(TS.read(o, n), x.map { TS.relu2c($0, 16) }, "clamped_relu2")
        TS.assertClose(TS.read(s, n), zip(x, y).map(+), "add_f32")
        TS.assertClose(TS.read(c, 192), (0..<192).map { x[($0 / 64) * 100 + $0 % 64] }, "copy_rows")
    }

    // MARK: router

    func cpuRouter(_ l: [Float], bias: [Float]?, E: Int, K: Int, sigmoid: Bool, scale: Float,
                   topP: Float = 1, minK: Int = 0) -> ([Int32], [Float]) {
        var s: [Float]
        if sigmoid { s = l.map(TS.sigmoid) } else {
            let m = l.max()!; let ex = l.map { expf($0 - m) }; let z = ex.reduce(0, +); s = ex.map { $0 / z }
        }
        let key = (0..<E).map { s[$0] + (bias?[$0] ?? 0) }
        let order = (0..<E).sorted { key[$0] > key[$1] || (key[$0] == key[$1] && $0 < $1) }.prefix(K)
        let sel = order.map { s[$0] }
        var denom = sel.reduce(0, +)
        var w = sel
        if topP < 0.9999 {
            var cum: Float = 0
            for r in 0..<K {
                let keep = r < minK || cum < topP
                cum += sel[r] / denom
                if !keep { w[r] = 0 }
            }
            denom = w.reduce(0, +)
        }
        return (order.map { Int32($0) }, w.map { $0 / denom * scale })
    }

    func testRouter512Top10AndVariants() throws {
        for (E, K, sig, topP) in [(512, 10, true, Float(1)), (256, 8, false, Float(1)), (64, 4, true, Float(1)),
                                  (512, 10, true, Float(0.5))] {
            let R = 3
            let l = TS.randn(R * E, amp: 3, seed: UInt64(E + K)), bias = TS.randn(E, amp: 0.05, seed: 17)
            let ids = TS.zeros(R * K), w = TS.zeros(R * K)
            try ctx.run { e in
                try e.routerTopK(logits: TS.buf(l), bias: TS.buf(bias), outIds: ids, outWeights: w, rows: R, numExperts: E, topK: K,
                                 scale: 3.16, sigmoid: sig, biasOnLogits: false, normTopK: true, topP: topP, minK: 2)
            }
            let gi = TS.readI32(ids, R * K), gw = TS.read(w, R * K)
            for r in 0..<R {
                let (ri, rw) = cpuRouter(Array(l[(r * E)..<((r + 1) * E)]), bias: bias, E: E, K: K, sigmoid: sig, scale: 3.16,
                                         topP: topP, minK: 2)
                XCTAssertEqual(Array(gi[(r * K)..<((r + 1) * K)]), ri, "router ids E=\(E) row \(r)")
                TS.assertClose(Array(gw[(r * K)..<((r + 1) * K)]), rw, "router weights E=\(E) p=\(topP)")
            }
        }
    }

    // MARK: MoE

    func testAffine2MoEW1W2() throws {
        let E = 16, L = 256, I = 512, K = 4, T = 2
        let w1 = TS.AffineMat(rows: I, cols: L, bits: 2, experts: E, amp: 0.2, seed: 21)
        let w2 = TS.AffineMat(rows: L, cols: I, bits: 2, experts: E, amp: 0.05, seed: 22)
        let x = TS.randn(T * L, seed: 23)
        let ids: [Int32] = [3, 7, 0, 15, 7, 2, 9, 3]
        let sc: [Float] = [0.5, 0.25, 0, 0.75, 0.3, 0.3, 0.2, 0.1]
        let h = TS.zeros(T * K * I), o = TS.zeros(T * L)
        let (a1, b1, c1) = w1.gpu, (a2, b2, c2) = w2.gpu
        try ctx.run { e in
            try e.affine2ReLU2W1(x: TS.buf(x), weight: a1, scales: b1, biases: c1, indices: TS.bufI32(ids), scores: TS.buf(sc), out: h,
                                 inDim: L, outDim: I, topK: K, nTok: T, limit: 16, wStride: I * L / 16, sStride: I * L / 64)
            try e.affine2W2WeightedSum(h: h, weight: a2, scales: b2, biases: c2, indices: TS.bufI32(ids), scores: TS.buf(sc), out: o,
                                       inDim: I, outDim: L, topK: K, nTok: T, wStride: L * I / 16, sStride: L * I / 64)
        }
        let gh = TS.read(h, T * K * I)
        var refOut = [Float](repeating: 0, count: T * L)
        for t in 0..<T {
            for k in 0..<K {
                let slot = t * K + k
                guard sc[slot] != 0 else { continue }
                let e = Int(ids[slot])
                let hv = TS.matvec(w1.dequant(expert: e), rows: I, cols: L, Array(x[(t * L)..<((t + 1) * L)])).map { TS.relu2c($0, 16) }
                TS.assertClose(Array(gh[(slot * I)..<((slot + 1) * I)]), hv, rtol: 3e-3, atol: 1e-3, "affine2 W1 slot \(slot)")
                let ov = TS.matvec(w2.dequant(expert: e), rows: L, cols: I, hv)
                for c in 0..<L { refOut[t * L + c] += sc[slot] * ov[c] }
            }
        }
        TS.assertClose(TS.read(o, T * L), refOut, rtol: 3e-3, atol: 2e-3, "affine2 W2 weighted sum")
    }

    func testMXFP4MoEW1W2() throws {
        let E = 8, L = 128, I = 256, K = 3, T = 2
        var r = SplitMix64(seed: 31)
        let w1 = (0..<(E * I * L / 8)).map { _ in UInt32(truncatingIfNeeded: r.next()) }
        let s1 = (0..<(E * I * L / 32)).map { _ in UInt8(120 + r.next() % 4) }
        let w2 = (0..<(E * L * I / 8)).map { _ in UInt32(truncatingIfNeeded: r.next()) }
        let s2 = (0..<(E * L * I / 32)).map { _ in UInt8(118 + r.next() % 4) }
        let x = TS.randn(T * L, seed: 32)
        let ids: [Int32] = [1, 5, 7, 2, 2, 0]
        let sc: [Float] = [0.4, 0.4, 0.2, 0.6, 0, 0.4]
        let h = TS.zeros(T * K * I), o = TS.zeros(T * L)
        try ctx.run { e in
            try e.mxfp4ReLU2W1(x: TS.buf(x), weight: TS.bufU32(w1), scales: TS.bufU8(s1), indices: TS.bufI32(ids), scores: TS.buf(sc),
                               out: h, inDim: L, outDim: I, topK: K, nTok: T, limit: 16, wStride: I * L / 8, sStride: I * L / 32)
            try e.mxfp4W2WeightedSum(h: h, weight: TS.bufU32(w2), scales: TS.bufU8(s2), indices: TS.bufI32(ids), scores: TS.buf(sc),
                                     out: o, inDim: I, outDim: L, topK: K, nTok: T, wStride: L * I / 8, sStride: L * I / 32)
        }
        func deq(_ w: [UInt32], _ s: [UInt8], e: Int, rows: Int, cols: Int) -> [Float] {
            var out = [Float](repeating: 0, count: rows * cols)
            for rr in 0..<rows { for c in 0..<cols {
                let word = w[(e * rows + rr) * cols / 8 + c / 8]
                let nib = Int((word >> UInt32((c % 8) * 4)) & 15)
                out[rr * cols + c] = QuantPack.fp4LUT[nib] * QuantPack.e8m0(s[(e * rows + rr) * cols / 32 + c / 32])
            } }
            return out
        }
        var refOut = [Float](repeating: 0, count: T * L)
        let gh = TS.read(h, T * K * I)
        for t in 0..<T { for k in 0..<K {
            let slot = t * K + k
            guard sc[slot] != 0 else { continue }
            let e = Int(ids[slot])
            let hv = TS.matvec(deq(w1, s1, e: e, rows: I, cols: L), rows: I, cols: L, Array(x[(t * L)..<((t + 1) * L)])).map { TS.relu2c($0, 16) }
            TS.assertClose(Array(gh[(slot * I)..<((slot + 1) * I)]), hv, rtol: 3e-3, atol: 1e-3, "mxfp4 W1 slot \(slot)")
            let ov = TS.matvec(deq(w2, s2, e: e, rows: L, cols: I), rows: L, cols: I, hv)
            for c in 0..<L { refOut[t * L + c] += sc[slot] * ov[c] }
        } }
        TS.assertClose(TS.read(o, T * L), refOut, rtol: 3e-3, atol: 2e-3, "mxfp4 W2 weighted sum")
    }

    // MARK: dense projections

    func testAffineQMV4_6_8AllRowCounts() throws {
        let O = 75, IN = 512
        for bits in [4, 6, 8] {
            let m = TS.AffineMat(rows: O, cols: IN, bits: bits, amp: 0.1, seed: UInt64(40 + bits))
            let deq = m.dequant()
            let (w, s, b) = m.gpu
            for M in [1, 2, 3, 5, 8] {
                let x = TS.randn(M * IN, seed: UInt64(M))
                let o = TS.zeros(M * O)
                let acc = TS.randn(M * O, seed: 99)
                let oa = TS.buf(acc)
                try ctx.run { e in
                    try e.affineQMV(bits: bits, x: TS.buf(x), weight: w, scales: s, biases: b, out: o, rows: M, inDim: IN, outDim: O)
                    try e.affineQMV(bits: bits, x: TS.buf(x), weight: w, scales: s, biases: b, out: oa, rows: M, inDim: IN, outDim: O,
                                    accumulate: true)
                }
                var ref: [Float] = []
                for r in 0..<M { ref += TS.matvec(deq, rows: O, cols: IN, Array(x[(r * IN)..<((r + 1) * IN)])) }
                TS.assertClose(TS.read(o, M * O), ref, "q\(bits) M=\(M)")
                TS.assertClose(TS.read(oa, M * O), zip(ref, acc).map(+), "q\(bits) M=\(M) accumulate")
            }
        }
    }

    func testDenseBF16AndEmbeddings() throws {
        let O = 37, IN = 256, M = 3
        let wf = TS.randn(O * IN, amp: 0.2, seed: 50)
        let wb = wf.map(BF16.fromFloat)
        let x = TS.randn(M * IN, seed: 51)
        let o = TS.zeros(M * O)
        let V = 50, D = 128
        let emb = TS.AffineMat(rows: V, cols: D, bits: 8, amp: 1, seed: 52)
        let embF = TS.randn(V * D, seed: 53).map(BF16.fromFloat)
        let toks: [Int32] = [3, 49, 0, 17]
        let eo = TS.zeros(4 * D), eo2 = TS.zeros(4 * D)
        let (ew, es, eb) = emb.gpu
        try ctx.run { e in
            try e.denseBF16(x: TS.buf(x), weight: TS.bufU16(wb), out: o, rows: M, inDim: IN, outDim: O)
            try e.embedAffine(tokens: TS.bufI32(toks), weight: ew, scales: es, biases: eb, out: eo, nTokens: 4, dim: D, bits: 8, groupSize: 64)
            try e.embedBF16(tokens: TS.bufI32(toks), weight: TS.bufU16(embF), out: eo2, nTokens: 4, dim: D)
        }
        let wr = wb.map(BF16.toFloat)
        var ref: [Float] = []
        for r in 0..<M { ref += TS.matvec(wr, rows: O, cols: IN, Array(x[(r * IN)..<((r + 1) * IN)])) }
        TS.assertClose(TS.read(o, M * O), ref, "dense_matvec_bf16")
        let deq = emb.dequant()
        TS.assertClose(TS.read(eo, 4 * D), toks.flatMap { t in (0..<D).map { deq[Int(t) * D + $0] } }, "embed_affine")
        TS.assertClose(TS.read(eo2, 4 * D), toks.flatMap { t in (0..<D).map { BF16.toFloat(embF[Int(t) * D + $0]) } }, "embed_bf16")
    }

    // MARK: lm_head

    func testLMHeadTwoStageArgmaxAndProb() throws {
        let V = 3001, D = 256
        for bits in [4, 6, 8] {
            let m = TS.AffineMat(rows: V, cols: D, bits: bits, amp: 0.3, seed: UInt64(60 + bits))
            let deq = m.dequant()
            let (w, s, b) = m.gpu
            for M in 1...4 {
                let x = TS.randn(M * D, seed: UInt64(70 + M))
                let parts = KernelEncoder.lmHeadPartitions(vocab: V, bits: bits, m: max(2, M), passes: 4) * 4 + 64
                let pm = TS.zeros(parts), pi = TS.zeros(parts), ps = TS.zeros(parts), oi = TS.zeros(M), op = TS.zeros(M)
                try ctx.run { e in
                    let n = try e.lmHeadStage1(bits: bits, x: TS.buf(x), weight: w, scales: s, biases: b, partMax: pm, partIdx: pi,
                                               partSum: ps, rows: M, inDim: D, vocab: V, passes: 4, computeProb: true)
                    try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oi, outProb: op, rows: M, nParts: n, computeProb: true)
                }
                let gi = TS.readI32(oi, M), gp = TS.read(op, M)
                for r in 0..<M {
                    let logits = TS.matvec(deq, rows: V, cols: D, Array(x[(r * D)..<((r + 1) * D)]))
                    let mx = logits.max()!
                    let arg = logits.firstIndex(of: mx)!
                    let z = logits.reduce(0) { $0 + Double(expf($1 - mx)) }
                    // ties within fp tolerance: accept any index whose logit equals the max to 1e-4
                    XCTAssertTrue(Int(gi[r]) == arg || abs(logits[Int(gi[r])] - mx) < 1e-4, "q\(bits) M=\(M) row \(r): \(gi[r]) vs \(arg)")
                    XCTAssertEqual(gp[r], Float(1 / z), accuracy: 2e-3 * Float(1 / z) + 1e-6, "q\(bits) prob")
                }
            }
        }
    }

    /// Mistral's original weights have a BF16 head.
    func testBF16LMHeadArgmaxAndProb() throws {
        for (V, D) in [(3001, 256), (512, 96), (17, 8)] {
            let stored = TS.randn(V * D, amp: 0.3, seed: 90).map(BF16.fromFloat), w = stored.map(BF16.toFloat)
            for M in 1...4 {
                let x = TS.randn(M * D, seed: UInt64(91 + M)), parts = M * (V / 64 + 1)
                let pm = TS.zeros(parts), pi = TS.zeros(parts), ps = TS.zeros(parts), oi = TS.zeros(M), op = TS.zeros(M)
                try ctx.run { e in
                    let n = try e.lmHeadStage1BF16(x: TS.buf(x), weight: TS.bufU16(stored), partMax: pm, partIdx: pi, partSum: ps,
                                                   rows: M, inDim: D, vocab: V, passes: 4, computeProb: true)
                    XCTAssertLessThanOrEqual(n * M, parts)
                    try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oi, outProb: op, rows: M, nParts: n, computeProb: true)
                }
                let gi = TS.readI32(oi, M), gp = TS.read(op, M)
                for r in 0..<M {
                    let logits = TS.matvec(w, rows: V, cols: D, Array(x[(r * D)..<((r + 1) * D)])), mx = logits.max()!
                    let z = logits.reduce(0) { $0 + Double(expf($1 - mx)) }
                    XCTAssertLessThan(abs(logits[Int(gi[r])] - mx), 1e-4, "\(V)x\(D) M=\(M) row \(r)")
                    XCTAssertEqual(gp[r], Float(1 / z), accuracy: 2e-3 * Float(1 / z) + 1e-6)
                }
            }
        }
    }

    // MARK: GDP

    func testGDPConv1dSiLU() throws {
        let C = 96, T = 5, K = 4, xs = 100
        let w = TS.randn(C * K, amp: 0.5, seed: 80), st0 = TS.randn((K - 1) * C, seed: 81), x = TS.randn(T * xs, seed: 82)
        let st = TS.buf(st0), o = TS.zeros(T * C)
        try ctx.run { e in
            try e.gdpConv1dSiLU(convState: st, x: TS.buf(x), weight: TS.buf(w), out: o, channels: C, seqLen: T, kernelSize: K,
                                xStride: xs, outStride: C)
        }
        var full: [[Float]] = (0..<(K - 1)).map { Array(st0[($0 * C)..<(($0 + 1) * C)]) }
        for t in 0..<T { full.append(Array(x[(t * xs)..<(t * xs + C)])) }
        var ref: [Float] = []
        for t in 0..<T { for c in 0..<C {
            var a: Float = 0
            for k in 0..<K { a += w[c * K + k] * full[t + k][c] }
            ref.append(TS.silu(a))
        } }
        TS.assertClose(TS.read(o, T * C), ref, "gdp_conv1d_silu")
        TS.assertClose(TS.read(st, (K - 1) * C), Array(full.suffix(K - 1).joined()), "conv state update")
    }

    func testGDPHouseholder3Recurrence() throws {
        for DK in [32, 64, 128] {
            let HV = 3, DV = 16, H = 3, T = 3
            let qD = HV * DK, kD = HV * H * DK, vD = HV * H * DV, C = qD + kD + vD, DB = HV * (1 + H)
            let qkv = TS.randn(T * C, seed: UInt64(90 + DK)), db = TS.randn(T * DB, seed: 91)
            let aLog = TS.randn(HV, amp: 0.5, seed: 92), dtb = TS.randn(HV, amp: 0.5, seed: 93)
            let s0 = TS.randn(HV * DV * DK, amp: 0.2, seed: 94)
            let st = TS.buf(s0), y = TS.zeros(T * HV * DV), hist = TS.zeros(T * HV * DV * DK)
            let p = GDPParams(seqLen: UInt32(T), nHeads: UInt32(HV), dv: UInt32(DV), hSteps: UInt32(H), qkvStride: UInt32(C), qOff: 0,
                              kOff: UInt32(qD), vOff: UInt32(qD + kD), dbStride: UInt32(DB), yStride: UInt32(HV * DV),
                              storeHistory: 1, hasLowerBound: 0, lowerBound: 0)
            try ctx.run { e in
                try e.gdpRecurrence(qkv: TS.buf(qkv), decayBeta: TS.buf(db), aLog: TS.buf(aLog), dtBias: TS.buf(dtb), state: st, y: y,
                                    history: hist, params: p, dk: DK)
            }
            var S = s0.map(Double.init)
            var yRef = [Float](repeating: 0, count: T * HV * DV)
            var hRef: [Float] = []
            for t in 0..<T {
                for h in 0..<HV {
                    let xg = Double(db[t * DB + h] + dtb[h])
                    let sp = max(xg, 0) + log(1 + exp(-abs(xg)))
                    let g = exp(-exp(Double(aLog[h])) * sp)
                    for i in 0..<(DV * DK) { S[h * DV * DK + i] *= g }
                    for m in 0..<H {
                        var k = (0..<DK).map { Double(qkv[t * C + qD + (h * H + m) * DK + $0]) }
                        let kn = 1 / (k.reduce(0) { $0 + $1 * $1 } + 1e-6).squareRoot()
                        k = k.map { $0 * kn }
                        let beta = 1 / (1 + exp(-Double(db[t * DB + HV + h * H + m])))
                        for v in 0..<DV {
                            var pred = 0.0
                            for j in 0..<DK { pred += S[(h * DV + v) * DK + j] * k[j] }
                            let vv = Double(qkv[t * C + qD + kD + (h * H + m) * DV + v])
                            let d = beta * (vv - pred)
                            for j in 0..<DK { S[(h * DV + v) * DK + j] += d * k[j] }
                        }
                    }
                    var q = (0..<DK).map { Double(qkv[t * C + h * DK + $0]) }
                    let qn = 1 / (q.reduce(0) { $0 + $1 * $1 } + 1e-6).squareRoot() / Double(DK).squareRoot()
                    q = q.map { $0 * qn }
                    for v in 0..<DV {
                        var a = 0.0
                        for j in 0..<DK { a += S[(h * DV + v) * DK + j] * q[j] }
                        yRef[t * HV * DV + h * DV + v] = Float(a)
                    }
                }
                hRef += S.map(Float.init)
            }
            TS.assertClose(TS.read(y, T * HV * DV), yRef, rtol: 3e-3, atol: 3e-4, "gdp y dk=\(DK)")
            TS.assertClose(TS.read(st, HV * DV * DK), S.map(Float.init), rtol: 3e-3, atol: 3e-4, "gdp state dk=\(DK)")
            TS.assertClose(TS.read(hist, T * HV * DV * DK), hRef, rtol: 3e-3, atol: 3e-4, "gdp history dk=\(DK)")
        }
    }

    // MARK: attention

    func cpuSDPA(q: [Float], k: [Float], v: [Float], H: Int, HD: Int, kvLen: Int, qLen: Int, sel: [Int32]?, nSel: Int) -> [Float] {
        var out = [Float](repeating: 0, count: qLen * H * HD)
        let scale = 1 / Float(HD).squareRoot()
        for t in 0..<qLen {
            let qp = kvLen - qLen + t
            let keys: [Int] = sel.map { s in (0..<nSel).map { Int(s[t * nSel + $0]) }.filter { $0 >= 0 && $0 <= qp } } ?? Array(0...qp)
            for h in 0..<H {
                let scores = keys.map { j in (0..<HD).reduce(Float(0)) { $0 + q[t * H * HD + h * HD + $1] * k[j * HD + $1] } * scale }
                guard let m = scores.max() else { continue }
                let p = scores.map { expf($0 - m) }
                let z = p.reduce(0, +)
                for d in 0..<HD {
                    out[t * H * HD + h * HD + d] = zip(keys, p).reduce(Float(0)) { $0 + $1.1 * v[$1.0 * HD + d] } / z
                }
            }
        }
        return out
    }

    func testMQASDPADenseAndSparse() throws {
        let H = 4, HD = 64, KV = 40, QL = 3, NS = 9
        let q = TS.randn(QL * H * HD, seed: 100), k = TS.randn(KV * HD, seed: 101), v = TS.randn(KV * HD, seed: 102)
        var r = SplitMix64(seed: 103)
        let sel = (0..<(QL * NS)).map { _ in Int32(r.next() % UInt64(KV + 3)) - 1 }
        let o1 = TS.zeros(QL * H * HD), o2 = TS.zeros(QL * H * HD)
        func params(_ n: Int) -> SDPAParams {
            SDPAParams(nHeads: UInt32(H), headDim: UInt32(HD), kvLen: UInt32(KV), qLen: UInt32(QL), nSel: UInt32(n),
                       scale: 1 / Float(HD).squareRoot(), qStride: UInt32(H * HD), outStride: UInt32(H * HD), kvStride: UInt32(HD))
        }
        try ctx.run { e in
            try e.mqaSDPA(q: TS.buf(q), keys: TS.buf(k), values: TS.buf(v), selected: nil, out: o1, params: params(0))
            try e.mqaSDPA(q: TS.buf(q), keys: TS.buf(k), values: TS.buf(v), selected: TS.bufI32(sel), out: o2, params: params(NS))
        }
        TS.assertClose(TS.read(o1, QL * H * HD), cpuSDPA(q: q, k: k, v: v, H: H, HD: HD, kvLen: KV, qLen: QL, sel: nil, nSel: 0), "dense sdpa")
        TS.assertClose(TS.read(o2, QL * H * HD), cpuSDPA(q: q, k: k, v: v, H: H, HD: HD, kvLen: KV, qLen: QL, sel: sel, nSel: NS), "sparse sdpa")
    }

    func testIndexerScores() throws {
        let NH = 4, HD = 128, KV = 33, QL = 2
        let q = TS.randn(QL * NH * HD, seed: 110), k = TS.randn(KV * HD, seed: 111), w = TS.randn(QL * NH, seed: 112)
        let o = TS.zeros(QL * KV)
        try ctx.run { e in
            try e.indexerScores(q: TS.buf(q), keys: TS.buf(k), weights: TS.buf(w), out: o,
                                params: IndexerParams(nHeads: UInt32(NH), headDim: UInt32(HD), kvLen: UInt32(KV), qLen: UInt32(QL),
                                                      kvStride: UInt32(HD), qStride: UInt32(NH * HD), wStride: UInt32(NH), wScale: 0.0442))
        }
        let g = TS.read(o, QL * KV)
        for t in 0..<QL { for j in 0..<KV {
            let qp = KV - QL + t
            if j > qp { XCTAssertEqual(g[t * KV + j], -.infinity); continue }
            var sc: Float = 0
            for h in 0..<NH {
                let d = (0..<HD).reduce(Float(0)) { $0 + q[t * NH * HD + h * HD + $1] * k[j * HD + $1] }
                sc += max(d, 0) * w[t * NH + h] * 0.0442
            }
            XCTAssertEqual(g[t * KV + j], sc, accuracy: 1e-3 * max(1, abs(sc)))
        } }
    }
}
