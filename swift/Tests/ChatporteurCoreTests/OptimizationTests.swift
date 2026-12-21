import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

/// The five zero-loss optimizations: kernel parity, lazy draft head lifecycle, PLD drafter semantics, wide verify
/// and adaptive MTP parity vs serial greedy decoding.
final class FastKernelTests: XCTestCase {
    let ctx = TS.ctx

    // MARK: fast MoE

    struct MoECase {
        let E = 16, L = 256, I = 512, K = 4
        let w1: TS.AffineMat, w2: TS.AffineMat
        let normW: [Float]
        init() {
            w1 = TS.AffineMat(rows: 512, cols: 256, bits: 2, experts: 16, amp: 0.2, seed: 121)
            w2 = TS.AffineMat(rows: 256, cols: 512, bits: 2, experts: 16, amp: 0.05, seed: 122)
            normW = TS.randn(256, amp: 0.3, seed: 123).map { $0 + 1 }
        }
    }

    /// Routing for T tokens with heavy cross-token expert sharing, one zero-score (top-p) slot per 5 tokens.
    func routing(T: Int, K: Int, E: Int, seed: UInt64) -> ([Int32], [Float]) {
        var r = SplitMix64(seed: seed)
        let pool: [Int32] = [3, 7, 11, 0, 5, 9]
        var ids: [Int32] = [], sc: [Float] = []
        for t in 0..<T {
            var used = Set<Int32>()
            while used.count < K {
                let e = r.uniform() < 0.6 ? pool[Int(r.next() % UInt64(pool.count))] : Int32(r.next() % UInt64(E))
                if used.insert(e).inserted { ids.append(e); sc.append(0.1 + r.uniform()) }
            }
            if t % 5 == 2 { sc[t * K + 1] = 0 }
        }
        return (ids, sc)
    }

    /// Run fast MoE (W1 + W2 + fused weighted sum / RMSNorm) for T tokens; returns (h, raw, normed).
    func runFast(_ c: MoECase, x: [Float], ids: [Int32], sc: [Float], T: Int) throws -> ([Float], [Float], [Float]) {
        let h = TS.zeros(T * c.K * c.I), part = TS.zeros(T * c.K * c.L), raw = TS.zeros(T * c.L), out = TS.zeros(T * c.L)
        let tb = try ctx.makeBuffer(length: MoEGroupTable.byteCount(maxSlots: T * c.K, maxTok: T))
        let table = MoEGroupTable.carve(tb, maxSlots: T * c.K, maxTok: T)
        let (a1, b1, c1) = c.w1.gpu, (a2, b2, c2) = c.w2.gpu
        let ib = TS.bufI32(ids), sb = TS.buf(sc)
        try ctx.run { e in
            if T > 1 { try e.moeExpertGroup(indices: ib, scores: sb, table: table, nSlots: T * c.K, nTok: T) }
            try e.affine2W1Fast(x: TS.buf(x), weight: a1, scales: b1, biases: c1, indices: ib, scores: sb, out: h, inDim: c.L,
                                outDim: c.I, topK: c.K, nTok: T, limit: 16, wStride: c.I * c.L / 16, sStride: c.I * c.L / 64,
                                table: T > 1 ? table : nil)
            try e.affine2W2Fast(h: h, weight: a2, scales: b2, biases: c2, indices: ib, scores: sb, part: part, inDim: c.I,
                                outDim: c.L, topK: c.K, nTok: T, wStride: c.L * c.I / 16, sStride: c.L * c.I / 64,
                                table: T > 1 ? table : nil)
            try e.moeWSumRMSNorm(part: part, scores: sb, weight: TS.buf(c.normW), raw: raw, out: out, rows: T, dim: c.L,
                                 topK: c.K, eps: 1e-5)
        }
        return (TS.read(h, T * c.K * c.I), TS.read(raw, T * c.L), TS.read(out, T * c.L))
    }

    func testFastMoEMatchesOriginalCPUAndIsTokenIndependent() throws {
        let c = MoECase()
        for T in [1, 4, 16] {
            let x = TS.randn(T * c.L, seed: UInt64(200 + T))
            let (ids, sc) = routing(T: T, K: c.K, E: c.E, seed: UInt64(T))
            let (fh, fraw, fnorm) = try runFast(c, x: x, ids: ids, sc: sc, T: T)
            // original kernels
            let h = TS.zeros(T * c.K * c.I), o = TS.zeros(T * c.L)
            let (a1, b1, c1) = c.w1.gpu, (a2, b2, c2) = c.w2.gpu
            try ctx.run { e in
                try e.affine2ReLU2W1(x: TS.buf(x), weight: a1, scales: b1, biases: c1, indices: TS.bufI32(ids), scores: TS.buf(sc),
                                     out: h, inDim: c.L, outDim: c.I, topK: c.K, nTok: T, limit: 16, wStride: c.I * c.L / 16,
                                     sStride: c.I * c.L / 64)
                try e.affine2W2WeightedSum(h: h, weight: a2, scales: b2, biases: c2, indices: TS.bufI32(ids), scores: TS.buf(sc),
                                           out: o, inDim: c.I, outDim: c.L, topK: c.K, nTok: T, wStride: c.L * c.I / 16,
                                           sStride: c.L * c.I / 64)
            }
            let oh = TS.read(h, T * c.K * c.I), oo = TS.read(o, T * c.L)
            var refOut = [Float](repeating: 0, count: T * c.L)
            for slot in 0..<(T * c.K) where sc[slot] != 0 {
                let t = slot / c.K, e = Int(ids[slot])
                let range = (slot * c.I)..<((slot + 1) * c.I)
                TS.assertClose(Array(fh[range]), Array(oh[range]), rtol: 1e-5, atol: 1e-6, "T=\(T) fast vs original W1 slot \(slot)")
                let hv = TS.matvec(c.w1.dequant(expert: e), rows: c.I, cols: c.L, Array(x[(t * c.L)..<((t + 1) * c.L)]))
                    .map { TS.relu2c($0, 16) }
                TS.assertClose(Array(fh[range]), hv, rtol: 3e-3, atol: 1e-3, "T=\(T) fast W1 vs CPU slot \(slot)")
                let ov = TS.matvec(c.w2.dequant(expert: e), rows: c.L, cols: c.I, hv)
                for j in 0..<c.L { refOut[t * c.L + j] += sc[slot] * ov[j] }
            }
            TS.assertClose(fraw, oo, rtol: 1e-4, atol: 1e-5, "T=\(T) fast vs original W2 weighted sum")
            TS.assertClose(fraw, refOut, rtol: 3e-3, atol: 2e-3, "T=\(T) fast W2 vs CPU")
            for t in 0..<T {
                let row = Array(fraw[(t * c.L)..<((t + 1) * c.L)])
                TS.assertClose(Array(fnorm[(t * c.L)..<((t + 1) * c.L)]), TS.rms(row, c.normW, eps: 1e-5), rtol: 1e-5, atol: 1e-6,
                               "T=\(T) fused RMSNorm")
            }
            // Token independence: every token of the grouped block is bit-identical to running it alone (T = 1).
            if T > 1 {
                for t in 0..<T {
                    let x1 = Array(x[(t * c.L)..<((t + 1) * c.L)])
                    let ids1 = Array(ids[(t * c.K)..<((t + 1) * c.K)]), sc1 = Array(sc[(t * c.K)..<((t + 1) * c.K)])
                    let (_, r1, n1) = try runFast(c, x: x1, ids: ids1, sc: sc1, T: 1)
                    XCTAssertEqual(r1.map(\.bitPattern), fraw[(t * c.L)..<((t + 1) * c.L)].map(\.bitPattern), "T=\(T) token \(t) raw")
                    XCTAssertEqual(n1.map(\.bitPattern), fnorm[(t * c.L)..<((t + 1) * c.L)].map(\.bitPattern), "T=\(T) token \(t) normed")
                }
            }
        }
    }

    func testMoEExpertGroupTable() throws {
        let T = 5, K = 3
        let ids: [Int32] = [4, 9, 1, 9, 4, 2, 7, 1, 9, 4, 0, 2, 3, 9, 8]
        var sc = [Float](repeating: 1, count: T * K)
        sc[5] = 0   // dropped (top-p) slot: expert 2 at slot 5 must not appear; slot 11 keeps expert 2
        let tb = try ctx.makeBuffer(length: MoEGroupTable.byteCount(maxSlots: T * K, maxTok: T))
        let table = MoEGroupTable.carve(tb, maxSlots: T * K, maxTok: T)
        try ctx.run { e in try e.moeExpertGroup(indices: TS.bufI32(ids), scores: TS.buf(sc), table: table, nSlots: T * K, nTok: T) }
        let n = Int(TS.readI32(table.header, 1)[0])
        var expect: [(Int32, [Int32])] = []
        for (s, e) in ids.enumerated() where sc[s] != 0 {
            if let i = expect.firstIndex(where: { $0.0 == e }) { expect[i].1.append(Int32(s)) } else { expect.append((e, [Int32(s)])) }
        }
        XCTAssertEqual(n, expect.count)
        let ge = TS.readI32(table.expert, n), gc = TS.readI32(table.count, n), gm = TS.readI32(table.members, n * T)
        for u in 0..<n {
            XCTAssertEqual(ge[u], expect[u].0, "unique \(u) expert (first-occurrence order)")
            XCTAssertEqual(Int(gc[u]), expect[u].1.count)
            XCTAssertEqual(Array(gm[(u * T)..<(u * T + Int(gc[u]))]), expect[u].1, "members in slot order")
        }
    }

    // MARK: fast multi-row dense / lm_head (bit-exact with the originals for every M)

    func testFastMultiRowQMVAndLMHeadAreBitExact() throws {
        let O = 75, IN = 512
        let m = TS.AffineMat(rows: O, cols: IN, bits: 8, amp: 0.1, seed: 140)
        let (w, s, b) = m.gpu
        for M in 2...8 {
            let x = TS.randn(M * IN, seed: UInt64(141 + M))
            let o1 = TS.zeros(M * O), o2 = TS.zeros(M * O)
            try ctx.run { e in
                try e.affineQMV(bits: 8, x: TS.buf(x), weight: w, scales: s, biases: b, out: o1, rows: M, inDim: IN, outDim: O)
                try e.affineQMV(bits: 8, x: TS.buf(x), weight: w, scales: s, biases: b, out: o2, rows: M, inDim: IN, outDim: O, fast: true)
            }
            XCTAssertEqual(TS.read(o1, M * O).map(\.bitPattern), TS.read(o2, M * O).map(\.bitPattern), "fast qmv q8 M=\(M)")
            // and each row equals the M = 1 kernel
            for r in 0..<M {
                let o = TS.zeros(O)
                try ctx.run { e in
                    try e.affineQMV(bits: 8, x: TS.buf(Array(x[(r * IN)..<((r + 1) * IN)])), weight: w, scales: s, biases: b, out: o,
                                    rows: 1, inDim: IN, outDim: O)
                }
                XCTAssertEqual(TS.read(o, O).map(\.bitPattern), TS.read(o2, M * O)[(r * O)..<((r + 1) * O)].map(\.bitPattern), "M=\(M) row \(r)")
            }
        }
        let V = 3001, D = 256
        let head = TS.AffineMat(rows: V, cols: D, bits: 8, amp: 0.3, seed: 150)
        let (hw, hs, hb) = head.gpu
        for M in [2, 3, 4, 6, 8] {
            let x = TS.randn(M * D, seed: UInt64(151 + M))
            let parts = 8 * 4096
            let pm = TS.zeros(parts), pi = TS.zeros(parts), ps = TS.zeros(parts)
            let oiA = TS.zeros(M), opA = TS.zeros(M), oiB = TS.zeros(M), opB = TS.zeros(M)
            try ctx.run { e in
                for r in 0..<M {   // reference: the M = 1 kernel per row
                    let n = try e.lmHeadStage1(bits: 8, x: TS.buf(Array(x[(r * D)..<((r + 1) * D)])), weight: hw, scales: hs, biases: hb,
                                               partMax: pm, partIdx: pi, partSum: ps, rows: 1, inDim: D, vocab: V, passes: 4,
                                               computeProb: true)
                    try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oiA.advanced(byBytes: r * 4),
                                       outProb: opA.advanced(byBytes: r * 4), rows: 1, nParts: n, computeProb: true)
                }
                let n = try e.lmHeadStage1FastQ8(x: TS.buf(x), weight: hw, scales: hs, biases: hb, partMax: pm, partIdx: pi, partSum: ps,
                                                 rows: M, inDim: D, vocab: V, passes: 4, computeProb: true)
                try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oiB, outProb: opB, rows: M, nParts: n, computeProb: true)
            }
            XCTAssertEqual(TS.readI32(oiA, M), TS.readI32(oiB, M), "fast lm_head M=\(M) argmax == M=1 argmax")
            TS.assertClose(TS.read(opB, M), TS.read(opA, M), rtol: 1e-5, atol: 1e-7, "fast lm_head M=\(M) prob")
        }
    }

    // MARK: GDP snapshot + replay

    func testGDPSnapshotReplayIsBitExact() throws {
        let HV = 2, DK = 128, DV = 64, H = 3, T = 9, keep = 5
        let qDim = HV * DK, kDim = HV * H * DK, vDim = HV * H * DV, C = qDim + kDim + vDim, DB = HV * (1 + H)
        let qkv = TS.randn(T * C, seed: 160), db = TS.randn(T * DB, seed: 161)
        let al = TS.randn(HV, amp: 0.5, seed: 162), dtb = TS.randn(HV, amp: 0.5, seed: 163)
        let s0 = TS.randn(HV * DV * DK, amp: 0.1, seed: 164)
        func params(_ n: Int, _ store: UInt32) -> GDPParams {
            GDPParams(seqLen: UInt32(n), nHeads: UInt32(HV), dv: UInt32(DV), hSteps: UInt32(H), qkvStride: UInt32(C), qOff: 0,
                      kOff: UInt32(qDim), vOff: UInt32(qDim + kDim), dbStride: UInt32(DB), yStride: UInt32(HV * DV),
                      storeHistory: store, hasLowerBound: 0, lowerBound: 0)
        }
        // reference: run only `keep` rows
        let ref = TS.buf(s0), y = TS.zeros(T * HV * DV)
        try ctx.run { e in
            try e.gdpRecurrence(qkv: TS.buf(qkv), decayBeta: TS.buf(db), aLog: TS.buf(al), dtBias: TS.buf(dtb), state: ref, y: y,
                                history: nil, params: params(keep, 0), dk: DK)
        }
        // block of T rows with a snapshot, then replay `keep` rows from it
        let st = TS.buf(s0), snap = TS.zeros(HV * DV * DK)
        try ctx.run { e in
            try e.gdpRecurrence(qkv: TS.buf(qkv), decayBeta: TS.buf(db), aLog: TS.buf(al), dtBias: TS.buf(dtb), state: st, y: y,
                                history: snap, params: params(T, 2), dk: DK)
        }
        XCTAssertEqual(TS.read(snap, s0.count).map(\.bitPattern), s0.map(\.bitPattern), "snapshot == block-start state")
        try ctx.run { e in
            try e.gdpRecurrence(qkv: TS.buf(qkv), decayBeta: TS.buf(db), aLog: TS.buf(al), dtBias: TS.buf(dtb), state: st, y: y,
                                history: snap, params: params(keep, 3), dk: DK)
        }
        XCTAssertEqual(TS.read(st, s0.count).map(\.bitPattern), TS.read(ref, s0.count).map(\.bitPattern), "replayed state is bit-exact")
    }

    // MARK: fast draft head kernels

    func testFastDraftHeadShortlistIsExactWhenEveryRowIsACandidate() throws {
        let V = 512, D = 256
        let head = TS.AffineMat(rows: V, cols: D, bits: 8, amp: 0.3, seed: 170)
        let (hw, hs, hb) = head.gpu
        let deq = head.dequant()
        for bits in [2, 4] {
            let sw = TS.zeros(V * D * bits / 32), ss = TS.zeros(V * D / 64 / 2 + 1), sb = TS.zeros(V * D / 64 / 2 + 1)
            try ctx.run { e in
                try e.lmHeadRequant(srcWeight: hw, srcScales: hs, srcBiases: hb, dstWeight: sw, dstScales: ss, dstBiases: sb,
                                    rows: V, inDim: D, bits: bits, iters: 3)
            }
            // reconstruction error of the screening copy is bounded by half a quantization step (+ bf16 rounding)
            let sp = ss.pointer(as: UInt16.self), bp = sb.pointer(as: UInt16.self), wp = sw.pointer(as: UInt32.self)
            var worst: Float = 0
            for r in 0..<V {
                for g in 0..<(D / 64) {
                    let scale = BF16.toFloat(sp[r * (D / 64) + g]), bias = BF16.toFloat(bp[r * (D / 64) + g])
                    for i in 0..<64 {
                        let c = r * D + g * 64 + i
                        let q = QuantPack.unpack(wp + r * (D * bits / 32), index: g * 64 + i, bits: bits)
                        worst = max(worst, abs(deq[c] - (scale * Float(q) + bias)) / (scale + 1e-12))
                    }
                }
            }
            XCTAssertLessThan(worst, 0.51 + (bits == 2 ? 0.6 : 0.1), "q\(bits) screening reconstruction (in steps)")
            // C = 8 candidates per partition of <= 8 rows (q4, 1 pass) -> the exact 8-bit argmax must be found exactly
            let passes = 1, C = bits == 4 ? 8 : 8
            let rowsTG = KernelEncoder.shortlistRowsPerTG(bits: bits, passes: passes)
            let nCand = (V + rowsTG - 1) / rowsTG * C
            let cand = TS.zeros(nCand), pm = TS.zeros(4096), pi = TS.zeros(4096), ps = TS.zeros(4096)
            for trial in 0..<4 {
                let x = TS.randn(D, seed: UInt64(180 + trial))
                let oi = TS.zeros(1), op = TS.zeros(1), ri = TS.zeros(1), rp = TS.zeros(1)
                try ctx.run { e in
                    let nc = try e.lmHeadShortlist(bits: bits, x: TS.buf(x), weight: sw, scales: ss, biases: sb, cand: cand, inDim: D,
                                                   vocab: V, passes: passes, cands: C)
                    let n = try e.lmHeadRescore(x: TS.buf(x), weight: hw, scales: hs, biases: hb, cand: cand, partMax: pm, partIdx: pi,
                                                partSum: ps, inDim: D, nCand: nc, perTG: 16, computeProb: true)
                    try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oi, outProb: op, rows: 1, nParts: n, computeProb: true)
                    let n2 = try e.lmHeadStage1(bits: 8, x: TS.buf(x), weight: hw, scales: hs, biases: hb, partMax: pm, partIdx: pi,
                                                partSum: ps, rows: 1, inDim: D, vocab: V, passes: 4, computeProb: true)
                    try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: ri, outProb: rp, rows: 1, nParts: n2, computeProb: true)
                }
                let fastIdx = TS.readI32(oi, 1)[0], fullIdx = TS.readI32(ri, 1)[0]
                if bits == 4 {
                    XCTAssertEqual(fastIdx, fullIdx, "q4 screen, every row a candidate: exact 8-bit argmax")
                    XCTAssertEqual(TS.read(op, 1)[0], TS.read(rp, 1)[0], accuracy: 1e-5 * TS.read(rp, 1)[0] + 1e-7,
                                   "softmax over all rows == full prob")
                }
                // the rescored logit of the chosen row equals the full head's exact 8-bit logit for that row
                let logits = TS.matvec(deq, rows: V, cols: D, x)
                XCTAssertEqual(logits[Int(fastIdx)], logits[Int(fullIdx)], accuracy: bits == 4 ? 1e-4 : 0.5, "q\(bits) trial \(trial)")
            }
            // planted winner: a hidden state aligned with one row is always found, even with C = 2 per 128 rows
            let target = 333
            let x = (0..<D).map { deq[target * D + $0] - deq[(0..<V).map { $0 * D }.reduce(0) { $0 + $1 } % D] * 0 }
            let oi = TS.zeros(1), op = TS.zeros(1)
            let cand2 = TS.zeros(V)
            try ctx.run { e in
                let nc = try e.lmHeadShortlist(bits: bits, x: TS.buf(x), weight: sw, scales: ss, biases: sb, cand: cand2, inDim: D,
                                               vocab: V, passes: 8, cands: 2)
                let n = try e.lmHeadRescore(x: TS.buf(x), weight: hw, scales: hs, biases: hb, cand: cand2, partMax: pm, partIdx: pi,
                                            partSum: ps, inDim: D, nCand: nc, perTG: 16, computeProb: true)
                try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oi, outProb: op, rows: 1, nParts: n, computeProb: true)
            }
            let logits = TS.matvec(deq, rows: V, cols: D, x)
            XCTAssertEqual(Int(TS.readI32(oi, 1)[0]), logits.indices.max { logits[$0] < logits[$1] }!, "q\(bits) planted winner")
        }
    }
}

final class SeamAwareNgramDrafterTests: XCTestCase {
    func testProposalMatchLengthAndSeamRunway() {
        let d = SeamAwareNgramDrafter(history: [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3])
        let p = d.propose(anchor: 4, count: 5)
        XCTAssertEqual(p?.tokens, [5, 6, 7, 8, 9])
        XCTAssertEqual(p?.matchLength, 4)
        XCTAssertEqual(p?.seamRunway, 3)   // T = 12 - 3 = 9, M = 4 -> 9 - 4 - 2
        XCTAssertNil(d.propose(anchor: 42, count: 5))
        XCTAssertNil(d.propose(anchor: 4, count: 0))
        // most recent occurrence wins; the newest token is not a source until something follows it
        let d2 = SeamAwareNgramDrafter(history: [5, 6, 7, 8, 1, 5, 6, 7, 8, 2, 5, 6, 7])
        XCTAssertEqual(d2.propose(anchor: 8, count: 3)?.tokens, [2, 5, 6])
        d2.extend([8, 2])
        XCTAssertEqual(d2.count, 15)
        XCTAssertEqual(d2.propose(anchor: 5, count: 4)?.tokens, [6, 7, 8, 2], "longest suffix [7,8,2]+5 continues the copy")
    }

    /// Brute-force port of the Python semantics on random small-alphabet sequences.
    func testMatchesPythonReferenceSemantics() {
        var r = SplitMix64(seed: 9)
        for trial in 0..<60 {
            let n = 20 + Int(r.next() % 120)
            var hist = (0..<n).map { _ in Int(r.next() % 4) }
            let d = SeamAwareNgramDrafter(history: Array(hist.prefix(n / 2)))
            d.extend(Array(hist[(n / 2)...]))
            for _ in 0..<8 {
                let anchor = Int(r.next() % 4), count = 1 + Int(r.next() % 12)
                XCTAssertEqual(d.propose(anchor: anchor, count: count), reference(hist, anchor: anchor, count: count), "trial \(trial)")
                let more = (0..<Int(r.next() % 3)).map { _ in Int(r.next() % 4) }
                d.extend(more); hist += more
            }
        }
    }

    func reference(_ seq: [Int], anchor: Int, count: Int, minN: Int = 4, maxN: Int = 10) -> SeamAwareNgramDrafter.Proposal? {
        var index: [[Int]: Int] = [:]
        if seq.count > minN { for end in minN..<seq.count { for k in minN...maxN where end - k >= 0 { index[Array(seq[(end - k)..<end])] = end } } }
        for k in stride(from: maxN, through: minN, by: -1) where seq.count >= k {
            let needle = Array(seq[(seq.count - (k - 1))...]) + [anchor]
            guard let cs = index[needle], cs < seq.count else { continue }
            let cand = Array(seq[cs..<min(seq.count, cs + count)])
            guard !cand.isEmpty else { continue }
            var m = 1, h = seq.count - 1, s = cs - 2
            while h >= 0 && s >= 0 && seq[h] == seq[s] { m += 1; h -= 1; s -= 1 }
            return .init(tokens: cand, matchLength: max(k, m), seamRunway: max(0, seq.count - (cs - 1) - m - 2))
        }
        return nil
    }

    func testPLDControllerEscalatesOnlyOnFullyAcceptedCopies() {
        var c = PLDController()
        let strong = SeamAwareNgramDrafter.Proposal(tokens: [], matchLength: 20, seamRunway: 100)
        let weak = SeamAwareNgramDrafter.Proposal(tokens: [], matchLength: 4, seamRunway: 0)
        XCTAssertEqual(c.cap(for: weak, limit: 31, mtpAvailable: true), 0, "weak match left to MTP")
        XCTAssertEqual(c.cap(for: weak, limit: 31, mtpAvailable: false), 3)
        XCTAssertEqual(c.cap(for: strong, limit: 31, mtpAvailable: true), 7)
        c.update(drafted: 7, accepted: 7); XCTAssertEqual(c.cap(for: strong, limit: 31, mtpAvailable: true), 7)
        c.update(drafted: 7, accepted: 7); XCTAssertEqual(c.cap(for: strong, limit: 31, mtpAvailable: true), 15)
        c.update(drafted: 15, accepted: 15); XCTAssertEqual(c.cap(for: strong, limit: 31, mtpAvailable: true), 31)
        XCTAssertEqual(c.cap(for: strong, limit: 10, mtpAvailable: true), 10, "never beyond the budget")
        c.update(drafted: 31, accepted: 12)
        XCTAssertEqual(c.streak, 0)
        XCTAssertEqual(c.cap(for: strong, limit: 31, mtpAvailable: true), 3, "broken copy span: back to narrow")
    }
}

/// Engine-level parity: every optimization (alone and combined) reproduces serial greedy decoding token-for-token.
final class OptimizationParityTests: XCTestCase {
    static let cfg = EngineTests.cfg
    static let store = EngineTests.store

    func makeEngine(maxRows: Int = 32, historyRows: Int = 0, pin: Bool = false) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 512
        o.maxBatchRows = maxRows
        o.historyRows = historyRows
        o.lmHeadPasses = 4
        o.pinResidency = pin
        return try MistralEngine(config: Self.cfg, weights: Self.store, options: o, context: TS.ctx)
    }

    let prompt = (0..<21).map { ($0 * 53 + 11) % 512 }

    func run(_ e: MistralEngine, _ o: GenerationOptions) throws -> ([Int], TelemetrySnapshot) {
        var o = o
        o.stopOnEOS = false
        let r = try e.generateTokens(prompt: prompt, options: o)
        return (r.tokens, r.telemetry)
    }

    func serial(_ e: MistralEngine, n: Int) throws -> [Int] { try run(e, .baseline(maxTokens: n)).0 }

    func testAllToggleCombinationsMatchSerial() throws {
        let e = try makeEngine()
        let ref = try serial(e, n: 24)
        XCTAssertEqual(ref.count, 24)
        for mask in 0..<64 {
            var o = GenerationOptions(maxTokens: 24, useMTP: mask & 32 != 0)
            o.fastDraftHead = mask & 1 != 0; o.fastMoEKernel = mask & 2 != 0; o.usePLD = mask & 4 != 0
            o.adaptiveMTP = mask & 8 != 0; o.lowLatencyScheduling = mask & 16 != 0
            let (toks, t) = try run(e, o)
            XCTAssertEqual(toks, ref, "toggle mask \(String(mask, radix: 2))")
            XCTAssertEqual(t.fastMoEActive, o.fastMoEKernel)
            if o.useMTP { XCTAssertEqual(t.fastDraftHeadActive, o.fastDraftHead) }
        }
    }

    func testHistoryAndReplayRollbackAgree() throws {
        for h in [0, 4, 8] {
            let e = try makeEngine(historyRows: h)
            var o = GenerationOptions(maxTokens: 24, useMTP: true)
            o.setOptimizations(true)
            XCTAssertEqual(try run(e, o).0, try serial(e, n: 24), "historyRows \(h)")
        }
    }

    /// Wide verify blocks (T = 16..32) through the oracle hook: fully correct, partially correct and garbage drafts.
    func testWidePLDVerifyMatchesSerial() throws {
        let e = try makeEngine()
        let n = 80
        let ref = try serial(e, n: n)
        for (name, corruptAt) in [("full", Int.max), ("partial", 9), ("garbage", 0)] {
            for fast in [true, false] {
                e.testDraftProvider = { generated, limit in
                    // continuation of the serial trajectory after the anchor ref[generated - 1]
                    let start = generated, end = min(ref.count, start + limit)
                    guard start < end else { return [] }
                    var d = Array(ref[start..<end])
                    if corruptAt < d.count { d[corruptAt] = (d[corruptAt] + 1) % Self.cfg.vocabSize }
                    return d
                }
                var o = GenerationOptions(maxTokens: n, useMTP: true)
                o.fastMoEKernel = fast
                let (toks, t) = try run(e, o)
                e.testDraftProvider = nil
                XCTAssertEqual(toks, ref, "\(name) drafts fastMoE=\(fast)")
                XCTAssertGreaterThan(t.pldRounds, 0)
                let wide = t.verifyRowsHistogram.enumerated().filter { $0.offset >= 16 && $0.element > 0 }.count
                XCTAssertGreaterThan(wide, 0, "\(name): exercised >= 16-row verify blocks")
                if name == "full" { XCTAssertEqual(t.pldAccepted, t.pldDrafted, "oracle drafts all accepted") }
                if name == "garbage" { XCTAssertEqual(t.pldAccepted, 0) }
            }
        }
    }

    func testAdaptiveMTPEarlyStopMatchesSerial() throws {
        let e = try makeEngine()
        let ref = try serial(e, n: 32)
        for tau: Float in [0.0, 0.1, 0.5, 0.99] {
            var o = GenerationOptions(maxTokens: 32, useMTP: true)
            o.usePLD = false
            o.adaptiveMTP = true
            o.minContinueProb = tau
            let (toks, t) = try run(e, o)
            XCTAssertEqual(toks, ref, "adaptive tau \(tau)")
            if tau >= 0.99 { XCTAssertGreaterThan(t.mtpEarlyStops + t.mtpZeroDraftRounds, 0, "tau 0.99 stops early") }
            if tau == 0 { XCTAssertEqual(t.mtpEarlyStops, 0) }
        }
        var o = GenerationOptions(maxTokens: 32, useMTP: true)
        o.usePLD = false
        o.adaptiveMTP = false
        let (toks, t) = try run(e, o)
        XCTAssertEqual(toks, ref)
        // non-adaptive drafts the full depth every round; only the final round(s) are clamped to the token budget
        XCTAssertLessThanOrEqual(t.mtpDrafted, t.mtpRounds * 3)
        XCTAssertGreaterThanOrEqual(t.mtpDrafted, t.mtpRounds * 3 - 3, "non-adaptive drafts the full depth every round")
        XCTAssertEqual(t.mtpEarlyStops + t.mtpZeroDraftRounds + t.cooldownSkips, 0)
    }

    func testFastDraftHeadLazyBuildAndReleaseWithoutResidencyLeak() throws {
        let e = try makeEngine(pin: true)
        let base = TS.ctx.residentAllocationCount
        XCTAssertFalse(e.isFastDraftHeadBuilt)
        XCTAssertTrue(try e.setFastDraftHead(true))
        XCTAssertTrue(e.isFastDraftHeadBuilt)
        XCTAssertGreaterThan(e.fastDraftHeadBytes, 0)
        XCTAssertEqual(TS.ctx.residentAllocationCount, base + 5, "screening weights / scales / biases / candidates / draftCandidates pinned")
        XCTAssertTrue(try e.setFastDraftHead(true), "idempotent")
        XCTAssertEqual(TS.ctx.residentAllocationCount, base + 5)
        try e.setFastDraftHead(false)
        XCTAssertFalse(e.isFastDraftHeadBuilt)
        XCTAssertEqual(e.fastDraftHeadBytes, 0)
        XCTAssertEqual(TS.ctx.residentAllocationCount, base, "no residency leak after release")
        // per-request toggling builds / frees it without touching the model
        let ref = try serial(e, n: 20)
        var o = GenerationOptions(maxTokens: 20, useMTP: true)
        o.fastDraftHead = true
        let (a, ta) = try run(e, o)
        XCTAssertTrue(e.isFastDraftHeadBuilt)
        XCTAssertTrue(ta.fastDraftHeadActive)
        o.fastDraftHead = false
        let (b, tb) = try run(e, o)
        XCTAssertFalse(e.isFastDraftHeadBuilt)
        XCTAssertFalse(tb.fastDraftHeadActive)
        XCTAssertEqual(TS.ctx.residentAllocationCount, base)
        XCTAssertEqual(a, ref)
        XCTAssertEqual(b, ref)
        // releaseResources also drops the draft head
        try e.setFastDraftHead(true)
        e.releaseResources()
        XCTAssertFalse(e.isFastDraftHeadBuilt)
        XCTAssertLessThan(TS.ctx.residentAllocationCount, base)
    }

    func testDraftHeadDiagnosticsAndTelemetry() throws {
        let e = try makeEngine()
        var o = GenerationOptions(maxTokens: 24, useMTP: true)
        o.diagnoseDraftHead = true
        o.usePLD = false
        let (toks, t) = try run(e, o)
        XCTAssertEqual(toks, try serial(e, n: 24))
        XCTAssertGreaterThan(t.draftHeadChecks, 0)
        XCTAssertGreaterThan(t.verifyRounds, 0)
        XCTAssertEqual(t.verifyRowsHistogram.reduce(0, +), t.verifyRounds)
        XCTAssertGreaterThan(t.verifyGPUSeconds, 0)
    }
}
