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
        let medium = SeamAwareNgramDrafter.Proposal(tokens: [], matchLength: 20, seamRunway: 40)
        let strong = SeamAwareNgramDrafter.Proposal(tokens: [], matchLength: 20, seamRunway: 100)
        let veryStrong = SeamAwareNgramDrafter.Proposal(tokens: [], matchLength: 32, seamRunway: 64)
        let weak = SeamAwareNgramDrafter.Proposal(tokens: [], matchLength: 4, seamRunway: 0)
        XCTAssertEqual(c.cap(for: weak, limit: 31, mtpAvailable: true), 0, "weak match left to MTP")
        XCTAssertEqual(c.cap(for: weak, limit: 31, mtpAvailable: false), 3)
        XCTAssertEqual(c.cap(for: medium, limit: 31, mtpAvailable: true), 7, "unbroken match>=16 runway>=9 opens at 7")
        XCTAssertEqual(c.cap(for: strong, limit: 31, mtpAvailable: true), 15, "unbroken match>=16 runway>=64 opens at 15")
        XCTAssertEqual(c.cap(for: veryStrong, limit: 31, mtpAvailable: true), 31, "unbroken match>=32 runway>=64 opens at 31")
        c.update(drafted: 7, accepted: 7); XCTAssertEqual(c.cap(for: medium, limit: 31, mtpAvailable: true), 7)
        c.update(drafted: 7, accepted: 7); XCTAssertEqual(c.cap(for: medium, limit: 31, mtpAvailable: true), 15)
        c.update(drafted: 15, accepted: 15); XCTAssertEqual(c.cap(for: medium, limit: 31, mtpAvailable: true), 31)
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

    func testResidentTreeWidensOnlyAfterFullyAcceptedRounds() {
        var depth = ResidentTreeDepth()
        for _ in 0..<4 {
            XCTAssertFalse(depth.canExtend(remaining: 8, contextRoom: 8))
            depth.record(mainDrafts: 2, accepted: 2)
        }
        XCTAssertFalse(depth.canExtend(remaining: 3, contextRoom: 8))
        XCTAssertFalse(depth.canExtend(remaining: 8, contextRoom: 4))
        XCTAssertTrue(depth.canExtend(remaining: 4, contextRoom: 5))
        depth.record(mainDrafts: 4, accepted: 4)
        XCTAssertTrue(depth.canExtend(remaining: 8, contextRoom: 8))
        for (main, accepted) in [(4, 3), (2, 1), (0, 7)] {
            depth.record(mainDrafts: main, accepted: accepted)
            XCTAssertFalse(depth.canExtend(remaining: 8, contextRoom: 8))
            for _ in 0..<4 { depth.record(mainDrafts: 2, accepted: 2) }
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

    func testMTPKeyOnlyFeedPreservesAllCacheRows() throws {
        let engine = try makeEngine()
        let m = try XCTUnwrap(engine.mtp)
        let rows = m.mqa.rowBuffers
        let dim = Self.cfg.hiddenSize
        let tokens = TS.bufI32(prompt.map(Int32.init))
        let hidden = TS.buf(TS.randn(prompt.count * dim, seed: 62))
        for count in [1, prompt.count] {
            func feed(cacheOnly: Bool) throws -> [Data] {
                let s = try engine.makeSession()
                try engine.encodeMTP(s, tokens: tokens, hidden: hidden, rows: count, cacheOnly: cacheOnly)
                try s.end()
                return rows.map { Data(bytes: $0.buffer.contents(), count: count * $0.rowBytes) }
            }
            // The long case crosses the synthetic MTP indexer's top-k threshold.
            let expected = try feed(cacheOnly: false)
            for row in rows { memset(row.buffer.contents(), 0xff, count * row.rowBytes) }
            memset(engine.scratch.mtpPrev.contents(), 0, dim * 4)
            XCTAssertEqual(try feed(cacheOnly: true), expected)
            XCTAssertEqual(TS.read(BufferRef(engine.scratch.mtpPrev), dim), [Float](repeating: 0, count: dim))
        }
    }

    func testReturnToMTPAfterPromptLookup() throws {
        let engine = try makeEngine()
        let expected = try serial(engine, n: 32)
        // The first two rounds copy seven correct drafts each, then MTP takes over.
        engine.testDraftProvider = { generated, limit in
            generated <= 9 ? Array(expected.dropFirst(generated).prefix(min(limit, 7))) : []
        }
        let (tokens, t) = try run(engine, GenerationOptions(maxTokens: 32))
        XCTAssertEqual(t.pldRounds, 2)
        XCTAssertGreaterThan(t.mtpRounds, 0)
        XCTAssertEqual(tokens, expected)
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

    func testCertifiedVerifyHeadQ8Q4ParityTiesOverflowAndResidency() throws {
        // 1. Direct kernel verification for both 8-bit and 4-bit certified verify heads:
        //    bit-exact greedy parity vs full FP32 lm_head, exact tie-breaking (lowest index wins),
        //    and overflow/NaN/large-|x| fallback to full exact rescore.
        let V = 1024, D = 256, maxCands = 512, nParts = 64
        for srcBits in [8, 4] {
            let mat = TS.AffineMat(rows: V, cols: D, bits: srcBits, amp: 0.25, seed: UInt64(900 + srcBits))
            // Force an exact winning tie: boost row 137's scales 4x and copy row 137 verbatim into row 701
            // so rows 137 & 701 strictly tie for the unique maximum -> lowest index (137) must win!
            let wPerRow = D * srcBits / 32
            let gPerRow = D / 64
            var words = mat.words, scales = mat.scales, biases = mat.biases
            for g in 0..<gPerRow {
                scales[137 * gPerRow + g] = BF16.fromFloat(BF16.toFloat(scales[137 * gPerRow + g]) * 4.0)
            }
            for i in 0..<wPerRow { words[701 * wPerRow + i] = words[137 * wPerRow + i] }
            for g in 0..<gPerRow {
                scales[701 * gPerRow + g] = scales[137 * gPerRow + g]
                biases[701 * gPerRow + g] = biases[137 * gPerRow + g]
            }
            let hw = TS.bufU32(words), hs = TS.bufU16(scales), hb = TS.bufU16(biases)
            let errEff = try TS.ctx.makeBuffer(length: V * 2)
            let ubBuf = try TS.ctx.makeBuffer(length: 8 * V * 2)
            let candBuf = try TS.ctx.makeBuffer(length: 8 * maxCands * 4)
            let metaBuf = try TS.ctx.makeBuffer(length: 256)
            let w4: MTLBuffer?, s4: MTLBuffer?, b4: MTLBuffer?, muBuf: MTLBuffer?
            let muNorm: Float
            if srcBits == 8 {
                let mu = try TS.ctx.makeBuffer(length: D * 4)
                let w = try TS.ctx.makeBuffer(length: V * D / 2)
                let sc = try TS.ctx.makeBuffer(length: V * gPerRow * 2)
                let bi = try TS.ctx.makeBuffer(length: V * gPerRow * 2)
                try TS.ctx.run { e in
                    try e.lmHeadColMeanQ8(srcWeight: hw, srcScales: hs, srcBiases: hb, muOut: BufferRef(mu), rows: V, inDim: D)
                    try e.lmHeadRequantQ8CertQ4(srcWeight: hw, srcScales: hs, srcBiases: hb, mu: BufferRef(mu),
                                                dstWeight: BufferRef(w), dstScales: BufferRef(sc), dstBiases: BufferRef(bi),
                                                errEff: BufferRef(errEff), rows: V, inDim: D, iters: 3)
                }
                let mp = mu.contents().assumingMemoryBound(to: Float.self)
                muNorm = Float((0..<D).reduce(0.0) { $0 + Double(mp[$1]) * Double(mp[$1]) }.squareRoot())
                w4 = w; s4 = sc; b4 = bi; muBuf = mu
            } else {
                try TS.ctx.run { e in
                    try e.lmHeadNormsQ4Cert(srcWeight: hw, srcScales: hs, srcBiases: hb, errEff: BufferRef(errEff), rows: V, inDim: D)
                }
                w4 = nil; s4 = nil; b4 = nil; muBuf = nil; muNorm = 0
            }
            let xNorm = BufferRef(metaBuf, offset: 0), muDot = BufferRef(metaBuf, offset: 32)
            let thr = BufferRef(metaBuf, offset: 64), candCnt = BufferRef(metaBuf, offset: 96)
            let ovf = BufferRef(metaBuf, offset: 128)
            let pm = TS.zeros(8 * 256), pi = TS.zeros(8 * 256), ps = TS.zeros(8 * 256)
            let deq = mat.dequant()

            for M in (srcBits == 8 ? [1, 4, 8] : [2, 4, 8]) {
                var x = TS.randn(M * D, amp: 2.0, seed: UInt64(920 + srcBits * 10 + M))
                // Row 0: align strongly with tied row 137 (== row 701) so exact tie-break must pick 137!
                for c in 0..<D { x[c] = deq[137 * D + c] * 10.0 }
                // If M >= 4: row 2 has |x| > 65000 (triggers overflow fallback); row 3 has NaN (triggers overflow fallback)
                if M >= 4 {
                    for c in 0..<D { x[2 * D + c] = deq[42 * D + c] * 100_000.0 }
                    x[3 * D] = .nan
                }
                let xBuf = TS.buf(x)
                let outCert = TS.zeros(M), probCert = TS.zeros(M)
                let outRef = TS.zeros(M), probRef = TS.zeros(M)
                try TS.ctx.run { e in
                    try e.lmHeadCertNorms(x: xBuf, mu: muBuf.map { BufferRef($0) }, xNorm: xNorm, muDot: muDot,
                                          candCount: candCnt, overflow: ovf, rows: M, inDim: D, muNorm: muNorm)
                    let nTg = try e.lmHeadCertPass1Q4SG(
                        x: xBuf, weight: w4.map { BufferRef($0) } ?? hw, scales: s4.map { BufferRef($0) } ?? hs,
                        biases: b4.map { BufferRef($0) } ?? hb, errEff: BufferRef(errEff), xNorm: xNorm,
                        ubOut: BufferRef(ubBuf), tgMaxLb: pm, tgBestLow: ps, tgBestIdx: pi,
                        rows: M, inDim: D, vocab: V, passes: 16, slackScale: 1.0, slackAbs: 1e-4)
                    try e.lmHeadCertPass1b(bits: srcBits, x: xBuf, weight: hw, scales: hs, biases: hb,
                                           tgMaxLb: pm, tgBestLow: ps, tgBestIdx: pi, muDot: muDot, overflow: ovf,
                                           thresholdOut: thr, rows: M, inDim: D, nTg: nTg)
                    try e.lmHeadCertFilter(ubOut: BufferRef(ubBuf), threshold: thr, cand: BufferRef(candBuf),
                                           candCount: candCnt, overflow: ovf, rows: M, vocab: V, maxCands: maxCands)
                    try e.lmHeadCertRescore(bits: srcBits, x: xBuf, weight: hw, scales: hs, biases: hb,
                                            cand: BufferRef(candBuf), candCount: candCnt, overflow: ovf,
                                            partMax: pm, partIdx: pi, partSum: ps,
                                            rows: M, inDim: D, vocab: V, maxCands: maxCands, nParts: nParts)
                    try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: outCert, outProb: probCert,
                                       rows: M, nParts: nParts, computeProb: false)
                    let refParts: Int
                    if srcBits == 4 && M > 4 {
                        refParts = try e.lmHeadStage1FastQ4(x: xBuf, weight: hw, scales: hs, biases: hb,
                                                            partMax: pm, partIdx: pi, partSum: ps,
                                                            rows: M, inDim: D, vocab: V, passes: 4, computeProb: false)
                    } else {
                        refParts = try e.lmHeadStage1(bits: srcBits, x: xBuf, weight: hw, scales: hs, biases: hb,
                                                      partMax: pm, partIdx: pi, partSum: ps,
                                                      rows: M, inDim: D, vocab: V, passes: 4, computeProb: false)
                    }
                    try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: outRef, outProb: probRef,
                                       rows: M, nParts: refParts, computeProb: false)
                }
                let got = TS.readI32(outCert, M), ref = TS.readI32(outRef, M)
                let ovfArr = Array(UnsafeBufferPointer(start: ovf.pointer(as: UInt32.self), count: M))
                XCTAssertEqual(got[0], 137, "q\(srcBits) M=\(M) exact tie must pick lowest vocab index 137")
                if M >= 4 {
                    XCTAssertEqual(ovfArr[2], 1, "q\(srcBits) M=\(M) |x|>65000 must set overflow fallback flag")
                    XCTAssertEqual(ovfArr[3], 1, "q\(srcBits) M=\(M) NaN row must set overflow fallback flag")
                }
                for m in 0..<M where !(M >= 4 && m == 3) {
                    XCTAssertEqual(got[m], ref[m], "q\(srcBits) M=\(M) row \(m) certified argmax must match exact FP32")
                }
            }
        }

        // 2. Engine-level setCertifiedVerifyHead residency lifecycle + bit-exact generation parity
        let e = try makeEngine(pin: true)
        let base = TS.ctx.residentAllocationCount
        XCTAssertFalse(e.isCertifiedVerifyHeadBuilt)
        XCTAssertTrue(try e.setCertifiedVerifyHead(true))
        XCTAssertTrue(e.isCertifiedVerifyHeadBuilt)
        XCTAssertGreaterThan(e.certifiedVerifyHeadBytes, 0)
        XCTAssertGreaterThan(TS.ctx.residentAllocationCount, base)
        try e.setCertifiedVerifyHead(false)
        XCTAssertFalse(e.isCertifiedVerifyHeadBuilt)
        XCTAssertEqual(e.certifiedVerifyHeadBytes, 0)
        XCTAssertEqual(TS.ctx.residentAllocationCount, base, "setCertifiedVerifyHead(false) must not leak residency")
        // Verify generation with certifiedVerifyHead enabled explicitly matches serial bit-exact
        try e.setCertifiedVerifyHead(true)
        var o = GenerationOptions(maxTokens: 20, useMTP: true)
        o.certifiedVerifyHead = true
        let (certToks, _) = try run(e, o)
        XCTAssertEqual(certToks, try serial(e, n: 20), "certifiedVerifyHead engine generation must be 100% bit-exact")
        try e.setCertifiedVerifyHead(false)
        XCTAssertEqual(TS.ctx.residentAllocationCount, base)
    }

    func testWave3AMXQ8Affine2IndexerTopKAndSplitKMQA() throws {
        // 1. affine_qmm_q8_m8_f32_sg: odd outDim, xStride > inDim, M=1..23, accumulate=false/true vs affine_qmv_q8
        let O = 75
        for IN in [192, 512] {
            let mat = TS.AffineMat(rows: O, cols: IN, bits: 8, amp: 0.15, seed: UInt64(1100 + IN))
            let (w, s, b) = mat.gpu
            let xs = IN + 32
            for M in [1, 3, 4, 7, 8, 12, 23] {
                let x = TS.randn(M * xs, amp: 1.5, seed: UInt64(1150 + M))
                let base = TS.randn(M * O, amp: 0.5, seed: UInt64(1180 + M))
                let xB = TS.buf(x)
                for acc in [false, true] {
                    let oRef = TS.buf(base), oAMX = TS.buf(base)
                    try TS.ctx.run { e in
                        var r0 = 0
                        while r0 < M {
                            let rm = min(8, M - r0)
                            try e.affineQMV(bits: 8, x: xB.advanced(byBytes: r0 * xs * 4), weight: w, scales: s, biases: b,
                                            out: oRef.advanced(byBytes: r0 * O * 4),
                                            rows: rm, inDim: IN, outDim: O, xStride: xs, accumulate: acc)
                            r0 += rm
                        }
                        try e.affineQMMQ8M8F32(x: xB, weight: w, scales: s, biases: b, out: oAMX,
                                               rows: M, inDim: IN, outDim: O, xStride: xs, accumulate: acc)
                    }
                    TS.assertClose(TS.read(oAMX, M * O), TS.read(oRef, M * O), rtol: 1e-5, atol: 1e-5,
                                   "affine_qmm_q8_m8_f32_sg IN=\(IN) M=\(M) acc=\(acc)")
                }
            }
        }

        // 2. affine2_w1_fast_f32_sg + affine2_w2_fast_f32_sg (useAMX: true, T = 1, 2, 3, 4, 8, 16) vs exact reference
        let E = 12, L = 256, I = 512, K = 4
        let w1 = TS.AffineMat(rows: I, cols: L, bits: 2, experts: E, amp: 0.2, seed: 1201)
        let w2 = TS.AffineMat(rows: L, cols: I, bits: 2, experts: E, amp: 0.05, seed: 1202)
        let (a1, b1, c1) = w1.gpu, (a2, b2, c2) = w2.gpu
        let normW = TS.randn(L, amp: 0.2, seed: 1203).map { $0 + 1 }
        for T in [1, 2, 3, 4, 8, 16] {
            var rng = SplitMix64(seed: UInt64(1210 + T))
            let x = TS.randn(T * L, seed: UInt64(1220 + T))
            var ids: [Int32] = [], sc: [Float] = []
            for t in 0..<T {
                var used = Set<Int32>()
                while used.count < K {
                    let e = rng.uniform() < 0.7 ? Int32(rng.next() % 4) : Int32(rng.next() % UInt64(E))
                    if used.insert(e).inserted { ids.append(e); sc.append(0.1 + rng.uniform()) }
                }
                if t % 5 == 2 { sc[t * K + 1] = 0 }
            }
            let xB = TS.buf(x), iB = TS.bufI32(ids), sB = TS.buf(sc)
            let hRef = TS.zeros(T * K * I), oRef = TS.zeros(T * L)
            let hAMX = TS.zeros(T * K * I), partAMX = TS.zeros(T * K * L), rawAMX = TS.zeros(T * L), outAMX = TS.zeros(T * L)
            let tb = try TS.ctx.makeBuffer(length: MoEGroupTable.byteCount(maxSlots: T * K, maxTok: T))
            let tbl = MoEGroupTable.carve(tb, maxSlots: T * K, maxTok: T)
            try TS.ctx.run { e in
                try e.affine2ReLU2W1(x: xB, weight: a1, scales: b1, biases: c1, indices: iB, scores: sB, out: hRef,
                                     inDim: L, outDim: I, topK: K, nTok: T, limit: 16, wStride: I * L / 16, sStride: I * L / 64)
                try e.affine2W2WeightedSum(h: hRef, weight: a2, scales: b2, biases: c2, indices: iB, scores: sB, out: oRef,
                                           inDim: I, outDim: L, topK: K, nTok: T, wStride: L * I / 16, sStride: L * I / 64)
                if T > 1 { try e.moeExpertGroup(indices: iB, scores: sB, table: tbl, nSlots: T * K, nTok: T) }
                try e.affine2W1Fast(x: xB, weight: a1, scales: b1, biases: c1, indices: iB, scores: sB, out: hAMX,
                                    inDim: L, outDim: I, topK: K, nTok: T, limit: 16, wStride: I * L / 16, sStride: I * L / 64,
                                    table: T > 1 ? tbl : nil, useAMX: true)
                try e.affine2W2Fast(h: hAMX, weight: a2, scales: b2, biases: c2, indices: iB, scores: sB, part: partAMX,
                                    inDim: I, outDim: L, topK: K, nTok: T, wStride: L * I / 16, sStride: L * I / 64,
                                    table: T > 1 ? tbl : nil, useAMX: true)
                try e.moeWSumRMSNorm(part: partAMX, scores: sB, weight: TS.buf(normW), raw: rawAMX, out: outAMX,
                                     rows: T, dim: L, topK: K, eps: 1e-5)
            }
            TS.assertClose(TS.read(rawAMX, T * L), TS.read(oRef, T * L), rtol: 1e-4, atol: 1e-4, "affine2_fast_f32_sg T=\(T)")
        }

        // 3. indexer_topk_radix: random + heavy ties + -inf + NaN vs exact CPU top-K (lowest-index ties, ascending keys)
        let kvLen = 3072, topK = 256, nRows = 3
        var scores = [Float](repeating: 0, count: nRows * kvLen)
        var rng = SplitMix64(seed: 1300)
        for r in 0..<nRows {
            for j in 0..<kvLen {
                if r == 0 {
                    scores[r * kvLen + j] = Float(Int(rng.next() % 17) - 8) * 0.25 // heavy exact ties!
                } else if r == 1 {
                    scores[r * kvLen + j] = j >= kvLen - 50 ? -.infinity : (j % 31 == 0 ? .nan : (rng.uniform() - 0.5) * 10)
                } else {
                    scores[r * kvLen + j] = j > 150 ? -.infinity : rng.uniform() * 5.0 // fewer finite keys than topK!
                }
            }
        }
        let selOut = TS.zeros(nRows * topK)
        try TS.ctx.run { e in
            try e.indexerTopKRadix(scores: TS.buf(scores), outSel: selOut, rows: nRows, kvLen: kvLen, topK: topK)
        }
        let gotSel = TS.readI32(selOut, nRows * topK)
        for r in 0..<nRows {
            let rowScores = Array(scores[(r * kvLen)..<((r + 1) * kvLen)])
            let key: (Int) -> Float = { rowScores[$0].isNaN ? -.infinity : rowScores[$0] }
            let expected = (0..<kvLen).sorted { a, b in
                key(a) != key(b) ? key(a) > key(b) : a < b
            }.prefix(topK).sorted()
            let got = Array(gotSel[(r * topK)..<((r + 1) * topK)]).map(Int.init)
            XCTAssertEqual(got, expected, "indexer_topk_radix row \(r) must match exact CPU selectTopK (sorted ascending, lowest-index ties)")
        }

        // 4. mqaSDPASimdgroupSplitK: T = 1, 2, 3, H = 32, HD = 256, dense + sparse + treeSplit vs mqaSDPA
        let H = 32, HD = 256, KV = 512, NS = 160
        let kArr = TS.randn(KV * HD, amp: 0.5, seed: 1401), vArr = TS.randn(KV * HD, amp: 0.5, seed: 1402)
        let kB = TS.buf(kArr), vB = TS.buf(vArr)
        let partO = TS.zeros(3 * H * 8 * HD), partM = TS.zeros(3 * H * 8), partL = TS.zeros(3 * H * 8)
        for QL in [1, 2, 3] {
            let qArr = TS.randn(QL * H * HD, amp: 0.5, seed: UInt64(1410 + QL))
            let qB = TS.buf(qArr)
            var sel: [Int32] = []
            var r2 = SplitMix64(seed: UInt64(1420 + QL))
            for t in 0..<QL {
                let qp = KV - QL + t
                var chosen = Set<Int>()
                while chosen.count < NS { chosen.insert(Int(r2.next() % UInt64(qp + 1))) }
                sel += chosen.sorted().map(Int32.init)
            }
            let selB = TS.bufI32(sel)
            for (sparse, treeSplit) in [(false, 0), (true, 0), (false, QL == 3 ? 2 : 0)] {
                let p = SDPAParams(nHeads: UInt32(H), headDim: UInt32(HD), kvLen: UInt32(KV), qLen: UInt32(QL),
                                   nSel: UInt32(sparse ? NS : 0), scale: 1 / Float(HD).squareRoot(),
                                   qStride: UInt32(H * HD), outStride: UInt32(H * HD), kvStride: UInt32(HD),
                                   treeSplit: UInt32(treeSplit))
                let oRef = TS.zeros(QL * H * HD), oSplit = TS.zeros(QL * H * HD)
                try TS.ctx.run { e in
                    try e.mqaSDPA(q: qB, keys: kB, values: vB, selected: sparse ? selB : nil, out: oRef, params: p)
                    try e.mqaSDPASimdgroupSplitK(q: qB, keys: kB, values: vB, selected: sparse ? selB : nil,
                                                 partO: partO, partM: partM, partL: partL, out: oSplit,
                                                 params: p, nSplits: 8)
                }
                TS.assertClose(TS.read(oSplit, QL * H * HD), TS.read(oRef, QL * H * HD), rtol: 2e-4, atol: 2e-4,
                               "mqa_splitk QL=\(QL) sparse=\(sparse) treeSplit=\(treeSplit)")
            }
        }
    }

    func testQ8TreeMTPTop2RescoreAndBranchB1B2Parity() throws {
        // 1. Direct kernel test: lm_head_rescore_q8_top2 + lmHeadStage2Top2 top-2 distinct parity vs CPU (incl. duplicate cands)
        let V = 512, D = 256
        let mat = TS.AffineMat(rows: V, cols: D, bits: 8, amp: 0.3, seed: 1501)
        let (hw, hs, hb) = mat.gpu
        let deq = mat.dequant()
        let x = TS.randn(D, amp: 1.5, seed: 1502)
        // Candidate list with duplicates + all 128 distinct rows [0..<128]
        var cands: [Int32] = (0..<128).map(Int32.init)
        cands += [cands[3], cands[17], cands[64], cands[99]]
        let pm = TS.zeros(512), pi = TS.zeros(512), out2 = TS.zeros(2)
        try TS.ctx.run { e in
            let nParts = try e.lmHeadRescoreTop2(bits: 8, x: TS.buf(x), weight: hw, scales: hs, biases: hb,
                                                 cand: TS.bufI32(cands), partMax: pm, partIdx: pi,
                                                 inDim: D, nCand: cands.count, perTG: 16)
            try e.lmHeadStage2Top2(partMax: pm, partIdx: pi, outIdx: out2, nParts: nParts)
        }
        let got2 = TS.readI32(out2, 2)
        let scores = (0..<128).map { r in (r, (0..<D).reduce(Float(0)) { $0 + deq[r * D + $1] * x[$1] }) }
            .sorted { $0.1 != $1.1 ? $0.1 > $1.1 : $0.0 < $1.0 }
        XCTAssertNotEqual(got2[0], got2[1], "top-2 candidates must be distinct even with duplicate entries in cand")
        XCTAssertEqual(Int(got2[0]), scores[0].0, "q8 top-1 must match exact CPU")
        XCTAssertEqual(Int(got2[1]), scores[1].0, "q8 top-2 must match exact CPU")

        // 2. End-to-end 8-bit synthetic resident engine: treeMTP with bB=1 (5+1) and bB=2 (5+2) matches serial bit-exact!
        let e = try makeEngine()
        let ref = try serial(e, n: 24)
        for (depth, bB) in [(4, 1), (5, 1), (6, 1), (5, 2)] {
            var o = GenerationOptions(maxTokens: 24, useMTP: true)
            o.adaptiveMTP = false
            o.treeMTP = true
            o.mtpDepthOverride = depth
            o.treeMTPBranchB = bB
            o.usePLD = false
            let (toks, tel) = try run(e, o)
            XCTAssertEqual(toks, ref, "8-bit resident treeMTP (\(depth)+\(bB)) must be 100% bit-exact vs serial")
            XCTAssertGreaterThan(tel.verifyRounds, 0)
        }
    }
}
