import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

/// Tests for Flash 422B (oQh2 Walsh-Hadamard 2-bit MoE, dead-neuron pruning/skipping,
/// dim=5632 wide residuals, H=8 tiled DSA indexer, fused wk_weights_proj, flat MTP config).
final class FlashOqh2Tests: XCTestCase {
    let ctx = TS.ctx

    // MARK: CPU Float64 references

    private func cpuHadamard256(_ x: [Float], signs: [UInt16], rows: Int, dim: Int) -> [Float] {
        var out = [Float](repeating: 0, count: rows * dim)
        let nBlk = dim / 256
        for r in 0..<rows {
            for b in 0..<nBlk {
                var a = [Double](repeating: 0, count: 256)
                let base = b * 256
                for j in 0..<256 {
                    a[j] = Double(x[r * dim + base + j]) * Double(BF16.toFloat(signs[base + j]))
                }
                var h = 1
                while h < 256 {
                    var i = 0
                    while i < 256 {
                        for j in i..<(i + h) {
                            let u = a[j], v = a[j + h]
                            a[j] = u + v; a[j + h] = u - v
                        }
                        i += h * 2
                    }
                    h *= 2
                }
                for j in 0..<256 { out[r * dim + base + j] = Float(a[j] / 16.0) }
            }
        }
        return out
    }

    private func cpuOqh2Matvec(x: [Float], weight: [UInt32], rscale: [UInt16],
                               inDim: Int, outDim: Int, expert: Int) -> [Float] {
        let nU32 = inDim / 16
        let wOff = expert * outDim * nU32
        let rOff = expert * outDim
        var out = [Float](repeating: 0, count: outDim)
        for row in 0..<outDim {
            let rs = Double(BF16.toFloat(rscale[rOff + row]))
            var sum = 0.0
            for pk in 0..<nU32 {
                let word = weight[wOff + row * nU32 + pk]
                for b in 0..<16 {
                    let q = Double((word >> (b * 2)) & 3)
                    sum += Double(x[pk * 16 + b]) * (q - 1.5)
                }
            }
            out[row] = Float(rs * sum)
        }
        return out
    }

    // MARK: 1. Walsh-Hadamard 256 (out-of-place & in-place)

    func testOqhHadamard256ParityAndInPlace() throws {
        var rng = SplitMix64(seed: 101)
        for (rows, dim) in [(3, 1536), (2, 7168)] {
            let x = TS.randn(rows * dim, amp: 2.0, seed: UInt64(dim))
            let signs: [UInt16] = (0..<dim).map { _ in BF16.fromFloat((rng.next() & 1) == 0 ? 1.0 : -1.0) }
            let expected = cpuHadamard256(x, signs: signs, rows: rows, dim: dim)

            let xBuf = TS.buf(x), sBuf = TS.bufU16(signs), outBuf = TS.zeros(rows * dim)
            let inplaceBuf = TS.buf(x)
            try ctx.run { e in
                try e.oqhHadamard256(x: xBuf, signs: sBuf, out: outBuf, rows: rows, dim: dim)
                try e.oqhHadamard256(x: inplaceBuf, signs: sBuf, out: inplaceBuf, rows: rows, dim: dim)
            }
            TS.assertClose(TS.read(outBuf, rows * dim), expected, rtol: 1e-4, atol: 1e-4, "oqh_hadamard_256 dim=\(dim)")
            TS.assertClose(TS.read(inplaceBuf, rows * dim), expected, rtol: 1e-4, atol: 1e-4, "oqh_hadamard_256 in-place dim=\(dim)")
        }
    }

    // MARK: 2. oQh2 W1 + W2 (unpruned, dead-row skip, pruned scatter, grouped T=4)

    func testOqh2MoEUnprunedAndPrunedParity() throws {
        let E = 8, L = 256, I = 512, K = 3, T = 4
        var rng = SplitMix64(seed: 202)
        let x = TS.randn(T * L, amp: 1.0, seed: 203)
        let signs1: [UInt16] = (0..<L).map { _ in BF16.fromFloat((rng.next() & 1) == 0 ? 1.0 : -1.0) }
        let signs2: [UInt16] = (0..<I).map { _ in BF16.fromFloat((rng.next() & 1) == 0 ? 1.0 : -1.0) }

        var w1 = [UInt32](repeating: 0, count: E * I * (L / 16))
        var rs1 = [UInt16](repeating: 0, count: E * I)
        for e in 0..<E {
            for r in 0..<I {
                // Make ~60% of rows dead (< 2^-15 = 3.05e-5, matching Flash L3/L7/L9!)
                let dead = (rng.next() % 10) < 6
                rs1[e * I + r] = BF16.fromFloat(dead ? 1e-8 : (0.005 + 0.02 * rng.uniform()))
                for pk in 0..<(L / 16) { w1[(e * I + r) * (L / 16) + pk] = UInt32(truncatingIfNeeded: rng.next()) }
            }
        }
        var w2 = [UInt32](repeating: 0, count: E * L * (I / 16))
        var rs2 = [UInt16](repeating: 0, count: E * L)
        for i in 0..<w2.count { w2[i] = UInt32(truncatingIfNeeded: rng.next()) }
        for i in 0..<rs2.count { rs2[i] = BF16.fromFloat(0.005 + 0.02 * rng.uniform()) }

        // Routed experts with shared experts across tokens (exercises moe_expert_group!)
        let indices: [Int32] = [0, 2, 5,  2, 5, 7,  0, 1, 2,  5, 6, 7]
        let scores: [Float]  = [0.4, 0.35, 0.25,  0.5, 0.3, 0.2,  0.6, 0.25, 0.15,  0.45, 0.35, 0.2]
        let normW = TS.randn(L, amp: 0.2, seed: 204).map { $0 + 1 }

        // Exact CPU reference
        let xRotCPU = cpuHadamard256(x, signs: signs1, rows: T, dim: L)
        var hCPU = [Float](repeating: 0, count: T * K * I)
        for t in 0..<T {
            let xr = Array(xRotCPU[(t * L)..<((t + 1) * L)])
            for k in 0..<K {
                let slot = t * K + k
                let e = Int(indices[slot])
                let y1 = cpuOqh2Matvec(x: xr, weight: w1, rscale: rs1, inDim: L, outDim: I, expert: e)
                for r in 0..<I { hCPU[slot * I + r] = TS.relu2c(y1[r], 16) }
            }
        }
        let hRotCPU = cpuHadamard256(hCPU, signs: signs2, rows: T * K, dim: I)
        var outCPU = [Float](repeating: 0, count: T * L)
        for t in 0..<T {
            var acc = [Float](repeating: 0, count: L)
            for k in 0..<K {
                let slot = t * K + k
                let e = Int(indices[slot])
                let hr = Array(hRotCPU[(slot * I)..<((slot + 1) * I)])
                let y2 = cpuOqh2Matvec(x: hr, weight: w2, rscale: rs2, inDim: I, outDim: L, expert: e)
                for c in 0..<L { acc[c] += scores[slot] * y2[c] }
            }
            let normed = TS.rms(acc, normW, eps: 1e-5)
            for c in 0..<L { outCPU[t * L + c] = normed[c] }
        }

        // Build pruned W1 buffers (only live rows >= 2^-15 packed per expert!)
        var alivePerExpert: [[Int]] = []
        var maxAlive = 0
        for e in 0..<E {
            let live = (0..<I).filter { abs(BF16.toFloat(rs1[e * I + $0])) >= 3.0517578125e-5 }
            alivePerExpert.append(live)
            maxAlive = max(maxAlive, live.count)
        }
        let packedRows = ((maxAlive + 15) / 16) * 16
        XCTAssertLessThan(packedRows, I, "expected significant dead-row compaction")
        var w1P = [UInt32](repeating: 0, count: E * packedRows * (L / 16))
        var rs1P = [UInt16](repeating: 0, count: E * packedRows)
        var idxP = [UInt16](repeating: 0xFFFF, count: E * packedRows)
        for e in 0..<E {
            for (j, origRow) in alivePerExpert[e].enumerated() {
                idxP[e * packedRows + j] = UInt16(origRow)
                rs1P[e * packedRows + j] = rs1[e * I + origRow]
                for pk in 0..<(L / 16) {
                    w1P[(e * packedRows + j) * (L / 16) + pk] = w1[(e * I + origRow) * (L / 16) + pk]
                }
            }
        }

        // Run GPU: unpruned grouped, unpruned ungrouped, and pruned grouped
        let xBuf = TS.buf(x), s1Buf = TS.bufU16(signs1), s2Buf = TS.bufU16(signs2)
        let w1Buf = TS.bufU32(w1), rs1Buf = TS.bufU16(rs1), w2Buf = TS.bufU32(w2), rs2Buf = TS.bufU16(rs2)
        let w1PBuf = TS.bufU32(w1P), rs1PBuf = TS.bufU16(rs1P), idxPBuf = TS.bufU16(idxP)
        let idxBuf = TS.bufI32(indices), scBuf = TS.buf(scores), nwBuf = TS.buf(normW)
        let xRot = TS.zeros(T * L), hBuf = TS.zeros(T * K * I), part = TS.zeros(T * K * L)
        let raw = TS.zeros(T * L), outU = TS.zeros(T * L), outP = TS.zeros(T * L)
        let grpBuf = try ctx.makeBuffer(length: MoEGroupTable.byteCount(maxSlots: T * K, maxTok: T))
        let tbl = MoEGroupTable.carve(grpBuf, maxSlots: T * K, maxTok: T)

        // Pre-fill hBuf with garbage to prove unpruned dead-row skip overwrites stale entries with 0!
        let hp = hBuf.buffer.contents().assumingMemoryBound(to: Float.self)
        for j in 0..<(T * K * I) { hp[j] = 12345.0 }

        try ctx.run { e in
            try e.oqhHadamard256(x: xBuf, signs: s1Buf, out: xRot, rows: T, dim: L)
            try e.moeExpertGroup(indices: idxBuf, scores: scBuf, table: tbl, nSlots: T * K, nTok: T)
            try e.oqh2W1Fast(x: xRot, weight: w1Buf, rscale: rs1Buf, rowIdx: nil, indices: idxBuf, scores: scBuf,
                             out: hBuf, inDim: L, outDim: I, packedRows: I, topK: K, nTok: T, limit: 16,
                             wStride: I * (L / 16), rsStride: I, idxStride: 0, table: tbl)
            try e.oqhHadamard256(x: hBuf, signs: s2Buf, out: hBuf, rows: T * K, dim: I)
            try e.oqh2W2Fast(h: hBuf, weight: w2Buf, rscale: rs2Buf, indices: idxBuf, scores: scBuf, part: part,
                             inDim: I, outDim: L, topK: K, nTok: T, wStride: L * (I / 16), rsStride: L, table: tbl)
            try e.moeWSumRMSNorm(part: part, scores: scBuf, weight: nwBuf, raw: raw, out: outU,
                                 rows: T, dim: L, topK: K, eps: 1e-5)

            // Now pruned W1 with scatter!
            try e.zeroF32(out: hBuf, count: T * K * I)
            try e.oqh2W1Fast(x: xRot, weight: w1PBuf, rscale: rs1PBuf, rowIdx: idxPBuf, indices: idxBuf, scores: scBuf,
                             out: hBuf, inDim: L, outDim: I, packedRows: packedRows, topK: K, nTok: T, limit: 16,
                             wStride: packedRows * (L / 16), rsStride: packedRows, idxStride: packedRows, table: tbl)
            try e.oqhHadamard256(x: hBuf, signs: s2Buf, out: hBuf, rows: T * K, dim: I)
            try e.oqh2W2Fast(h: hBuf, weight: w2Buf, rscale: rs2Buf, indices: idxBuf, scores: scBuf, part: part,
                             inDim: I, outDim: L, topK: K, nTok: T, wStride: L * (I / 16), rsStride: L, table: tbl)
            try e.moeWSumRMSNorm(part: part, scores: scBuf, weight: nwBuf, raw: raw, out: outP,
                                 rows: T, dim: L, topK: K, eps: 1e-5)
        }

        let gotU = TS.read(outU, T * L)
        let gotP = TS.read(outP, T * L)
        TS.assertClose(gotU, outCPU, rtol: 2e-3, atol: 2e-3, "oqh2 unpruned vs CPU")
        TS.assertClose(gotP, gotU, rtol: 1e-6, atol: 1e-6, "oqh2 pruned vs unpruned")

        // Also test halfMath=true (triggers qmv_mma AMX oqh2_w1/w2_fast_h_mc4 for T=4, both unpruned & pruned!)
        let outUH = TS.zeros(T * L), outPH = TS.zeros(T * L)
        for j in 0..<(T * K * I) { hp[j] = 12345.0 }
        try ctx.run { e in
            try e.oqhHadamard256(x: xBuf, signs: s1Buf, out: xRot, rows: T, dim: L)
            try e.moeExpertGroup(indices: idxBuf, scores: scBuf, table: tbl, nSlots: T * K, nTok: T)
            try e.oqh2W1Fast(x: xRot, weight: w1Buf, rscale: rs1Buf, rowIdx: nil, indices: idxBuf, scores: scBuf,
                             out: hBuf, inDim: L, outDim: I, packedRows: I, topK: K, nTok: T, limit: 16,
                             wStride: I * (L / 16), rsStride: I, idxStride: 0, table: tbl, halfMath: true)
            try e.oqhHadamard256(x: hBuf, signs: s2Buf, out: hBuf, rows: T * K, dim: I)
            try e.oqh2W2Fast(h: hBuf, weight: w2Buf, rscale: rs2Buf, indices: idxBuf, scores: scBuf, part: part,
                             inDim: I, outDim: L, topK: K, nTok: T, wStride: L * (I / 16), rsStride: L, table: tbl, halfMath: true)
            try e.moeWSumRMSNorm(part: part, scores: scBuf, weight: nwBuf, raw: raw, out: outUH,
                                 rows: T, dim: L, topK: K, eps: 1e-5)

            try e.zeroF32(out: hBuf, count: T * K * I)
            try e.oqh2W1Fast(x: xRot, weight: w1PBuf, rscale: rs1PBuf, rowIdx: idxPBuf, indices: idxBuf, scores: scBuf,
                             out: hBuf, inDim: L, outDim: I, packedRows: packedRows, topK: K, nTok: T, limit: 16,
                             wStride: packedRows * (L / 16), rsStride: packedRows, idxStride: packedRows, table: tbl, halfMath: true)
            try e.oqhHadamard256(x: hBuf, signs: s2Buf, out: hBuf, rows: T * K, dim: I)
            try e.oqh2W2Fast(h: hBuf, weight: w2Buf, rscale: rs2Buf, indices: idxBuf, scores: scBuf, part: part,
                             inDim: I, outDim: L, topK: K, nTok: T, wStride: L * (I / 16), rsStride: L, table: tbl, halfMath: true)
            try e.moeWSumRMSNorm(part: part, scores: scBuf, weight: nwBuf, raw: raw, out: outPH,
                                 rows: T, dim: L, topK: K, eps: 1e-5)
        }
        let gotUH = TS.read(outUH, T * L)
        let gotPH = TS.read(outPH, T * L)
        TS.assertClose(gotUH, outCPU, rtol: 5e-3, atol: 5e-3, "oqh2 AMX halfMath unpruned vs CPU")
        TS.assertClose(gotPH, gotUH, rtol: 1e-5, atol: 1e-5, "oqh2 AMX halfMath pruned vs unpruned")

        // Also test Wave 3C FP16 moeH (`halfH: true` + `oqh_hadamard_256_h`, both unpruned & pruned)!
        let outUH16 = TS.zeros(T * L), outPH16 = TS.zeros(T * L)
        try ctx.run { e in
            try e.oqhHadamard256(x: xBuf, signs: s1Buf, out: xRot, rows: T, dim: L)
            try e.moeExpertGroup(indices: idxBuf, scores: scBuf, table: tbl, nSlots: T * K, nTok: T)
            try e.oqh2W1Fast(x: xRot, weight: w1Buf, rscale: rs1Buf, rowIdx: nil, indices: idxBuf, scores: scBuf,
                             out: hBuf, inDim: L, outDim: I, packedRows: I, topK: K, nTok: T, limit: 16,
                             wStride: I * (L / 16), rsStride: I, idxStride: 0, table: tbl, halfMath: true, halfH: true)
            try e.oqhHadamard256(x: hBuf, signs: s2Buf, out: hBuf, rows: T * K, dim: I, halfIO: true)
            try e.oqh2W2Fast(h: hBuf, weight: w2Buf, rscale: rs2Buf, indices: idxBuf, scores: scBuf, part: part,
                             inDim: I, outDim: L, topK: K, nTok: T, wStride: L * (I / 16), rsStride: L, table: tbl,
                             halfMath: true, halfH: true)
            try e.moeWSumRMSNorm(part: part, scores: scBuf, weight: nwBuf, raw: raw, out: outUH16,
                                 rows: T, dim: L, topK: K, eps: 1e-5)

            try e.zeroF32(out: hBuf, count: (T * K * I + 1) / 2)
            try e.oqh2W1Fast(x: xRot, weight: w1PBuf, rscale: rs1PBuf, rowIdx: idxPBuf, indices: idxBuf, scores: scBuf,
                             out: hBuf, inDim: L, outDim: I, packedRows: packedRows, topK: K, nTok: T, limit: 16,
                             wStride: packedRows * (L / 16), rsStride: packedRows, idxStride: packedRows, table: tbl,
                             halfMath: true, halfH: true)
            try e.oqhHadamard256(x: hBuf, signs: s2Buf, out: hBuf, rows: T * K, dim: I, halfIO: true)
            try e.oqh2W2Fast(h: hBuf, weight: w2Buf, rscale: rs2Buf, indices: idxBuf, scores: scBuf, part: part,
                             inDim: I, outDim: L, topK: K, nTok: T, wStride: L * (I / 16), rsStride: L, table: tbl,
                             halfMath: true, halfH: true)
            try e.moeWSumRMSNorm(part: part, scores: scBuf, weight: nwBuf, raw: raw, out: outPH16,
                                 rows: T, dim: L, topK: K, eps: 1e-5)
        }
        let gotUH16 = TS.read(outUH16, T * L), gotPH16 = TS.read(outPH16, T * L)
        TS.assertClose(gotUH16, outCPU, rtol: 8e-3, atol: 8e-3, "oqh2 FP16 moeH unpruned vs CPU")
        TS.assertClose(gotPH16, gotUH16, rtol: 1e-5, atol: 1e-5, "oqh2 FP16 moeH pruned vs unpruned")
    }

    func testAMXHalfQ4AndLMHeadParity() throws {
        // Test affine_qmm_q4_m8_sg with non-zero accumulate, small/large scales, and M=4, 6, 8
        let D = 1536 // test both non-multiple (260) and multiple (512) of 16
        for outDim in [260, 512] {
            var rng = SplitMix64(seed: UInt64(900 + outDim))
            let w: [UInt32] = (0..<(outDim * D / 8)).map { _ in UInt32(truncatingIfNeeded: rng.next()) }
            let s: [UInt16] = (0..<(outDim * D / 64)).map { _ in BF16.fromFloat(0.0005 + 0.005 * rng.uniform()) }
            let bi: [UInt16] = (0..<(outDim * D / 64)).map { _ in BF16.fromFloat((rng.uniform() - 0.5) * 0.01) }
            let x = TS.randn(8 * D, amp: 2.0, seed: 911)
            let base = TS.randn(8 * outDim, amp: 1.0, seed: 912)
            let wB = TS.bufU32(w), sB = TS.bufU16(s), bB = TS.bufU16(bi), xB = TS.buf(x)
            for m in [4, 6, 8] {
                for acc in [false, true] {
                    let oRef = TS.buf(base), oSG = TS.buf(base), oF32 = TS.buf(base)
                    try ctx.run { e in
                        try e.affineQMV(bits: 4, x: xB, weight: wB, scales: sB, biases: bB, out: oRef,
                                        rows: m, inDim: D, outDim: outDim, accumulate: acc, fast: true)
                        try e.affineQMMQ4M8(x: xB, weight: wB, scales: sB, biases: bB, out: oSG,
                                            rows: m, inDim: D, outDim: outDim, accumulate: acc)
                        try e.affineQMMQ4M8(x: xB, weight: wB, scales: sB, biases: bB, out: oF32,
                                            rows: m, inDim: D, outDim: outDim, accumulate: acc, fp32: true)
                    }
                    TS.assertClose(TS.read(oSG, m * outDim), TS.read(oRef, m * outDim), rtol: 3e-3, atol: 3e-3,
                                   "affine_qmm_q4_m8_sg O=\(outDim) M=\(m) acc=\(acc)")
                    TS.assertClose(TS.read(oF32, m * outDim), TS.read(oRef, m * outDim), rtol: 1e-5, atol: 1e-5,
                                   "affine_qmm_q4_m8_f32_sg O=\(outDim) M=\(m) acc=\(acc)")
                }
            }
        }
        // Test lm_head_stage1_q4_sg argmax parity vs lmHeadStage1FastQ4
        let V = 4096, D2 = 1536, M = 6
        var rng = SplitMix64(seed: 950)
        let w: [UInt32] = (0..<(V * D2 / 8)).map { _ in UInt32(truncatingIfNeeded: rng.next()) }
        let s: [UInt16] = (0..<(V * D2 / 64)).map { _ in BF16.fromFloat(0.001 + 0.01 * rng.uniform()) }
        let bi: [UInt16] = (0..<(V * D2 / 64)).map { _ in BF16.fromFloat((rng.uniform() - 0.5) * 0.02) }
        let x = TS.randn(M * D2, amp: 1.5, seed: 951)
        let wB = TS.bufU32(w), sB = TS.bufU16(s), bB = TS.bufU16(bi), xB = TS.buf(x)
        let pm = TS.zeros(4096), pi = TS.zeros(4096), ps = TS.zeros(4096)
        let oiRef = TS.zeros(16), opRef = TS.zeros(16), oiSG = TS.zeros(16), opSG = TS.zeros(16)
        try ctx.run { e in
            let n1 = try e.lmHeadStage1FastQ4(x: xB, weight: wB, scales: sB, biases: bB, partMax: pm, partIdx: pi, partSum: ps,
                                              rows: M, inDim: D2, vocab: V, passes: 16, computeProb: false)
            try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oiRef, outProb: opRef, rows: M, nParts: n1, computeProb: false)
            let n2 = try e.lmHeadStage1Q4SG(x: xB, weight: wB, scales: sB, biases: bB, partMax: pm, partIdx: pi, partSum: ps,
                                            rows: M, inDim: D2, vocab: V, passes: 16)
            try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oiSG, outProb: opSG, rows: M, nParts: n2, computeProb: false)
        }
        let rP = oiRef.buffer.contents().assumingMemoryBound(to: Int32.self)
        let sP = oiSG.buffer.contents().assumingMemoryBound(to: Int32.self)
        for m in 0..<M { XCTAssertEqual(sP[m], rP[m], "lm_head_stage1_q4_sg row \(m) argmax mismatch") }

        // Test multi-row FastVerifyHead (lm_head_shortlist_q2_sg + lm_head_rescore_q4_multi) + lm_head_score_tokens_q4!
        let sw = try ctx.makeBuffer(length: V * D2 * 2 / 8)
        let ss = try ctx.makeBuffer(length: V * (D2 / 64) * 2)
        let sb = try ctx.makeBuffer(length: V * (D2 / 64) * 2)
        let vCand = try ctx.makeBuffer(length: M * 1024 * 4)
        let extra = TS.bufI32([Int32(rP[0]), Int32(rP[1])])
        let oiFV = TS.zeros(16), opFV = TS.zeros(16), dLog = TS.zeros(16)
        try ctx.run { e in
            try e.lmHeadRequant(srcWeight: wB, srcScales: sB, srcBiases: bB, dstWeight: BufferRef(sw),
                                dstScales: BufferRef(ss), dstBiases: BufferRef(sb), rows: V, inDim: D2, bits: 2, iters: 3, srcBits: 4)
            let nc = try e.lmHeadShortlistQ2SG(x: xB, weight: BufferRef(sw), scales: BufferRef(ss), biases: BufferRef(sb),
                                               cand: BufferRef(vCand), rows: M, inDim: D2, vocab: V, passes: 8, candStride: 1024)
            let n3 = try e.lmHeadRescoreQ4Multi(x: xB, weight: wB, scales: sB, biases: bB, cand: BufferRef(vCand),
                                                extraCand: extra, partMax: pm, partIdx: pi, partSum: ps, rows: M, inDim: D2,
                                                nCand: nc, nExtra: 2, candStride: 1024, perTG: 16)
            try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oiFV, outProb: opFV, rows: M, nParts: n3, computeProb: false)
            try e.lmHeadScoreTokensQ4(x: xB, weight: wB, scales: sB, biases: bB, tokenIds: oiFV, outLogits: dLog, rows: M, inDim: D2)
        }
        let fvP = oiFV.buffer.contents().assumingMemoryBound(to: Int32.self)
        let maxLP = opFV.buffer.contents().assumingMemoryBound(to: Float.self)
        let scLP = dLog.buffer.contents().assumingMemoryBound(to: Float.self)
        for m in 0..<M {
            XCTAssertEqual(fvP[m], rP[m], "FastVerifyHead row \(m) argmax mismatch")
            XCTAssertEqual(scLP[m], maxLP[m], accuracy: 1e-4, "lmHeadScoreTokensQ4 must match exact 4-bit max logit")
        }

        // Test 1-bit multi-row FastVerifyHead (lm_head_shortlist_q1_sg + lm_head_rescore_q4_multi) + copy_u32!
        let sw1 = try ctx.makeBuffer(length: V * D2 / 8)
        let ss1 = try ctx.makeBuffer(length: V * (D2 / 64) * 2)
        let sb1 = try ctx.makeBuffer(length: V * (D2 / 64) * 2)
        let oiFV1 = TS.zeros(16), opFV1 = TS.zeros(16)
        let srcIds = TS.bufI32([1, 2, 13, 1903, 81184, 168216])
        let dstIds = TS.bufI32([0, 0, 0, 0, 0, 0, 0])
        try ctx.run { e in
            try e.lmHeadRequant(srcWeight: wB, srcScales: sB, srcBiases: bB, dstWeight: BufferRef(sw1),
                                dstScales: BufferRef(ss1), dstBiases: BufferRef(sb1), rows: V, inDim: D2, bits: 1, iters: 3, srcBits: 4)
            let nc1 = try e.lmHeadShortlistSG(bits: 1, x: xB, weight: BufferRef(sw1), scales: BufferRef(ss1), biases: BufferRef(sb1),
                                              cand: BufferRef(vCand), rows: M, inDim: D2, vocab: V, passes: 8, candStride: 1024)
            let n4 = try e.lmHeadRescoreQ4Multi(x: xB, weight: wB, scales: sB, biases: bB, cand: BufferRef(vCand),
                                                extraCand: extra, partMax: pm, partIdx: pi, partSum: ps, rows: M, inDim: D2,
                                                nCand: nc1, nExtra: 0, candStride: 1024, perTG: 16)
            try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oiFV1, outProb: opFV1, rows: M, nParts: n4, computeProb: false)
            try e.copyU32(src: srcIds, dst: dstIds.advanced(byBytes: 4), count: 6)
        }
        let fv1P = oiFV1.buffer.contents().assumingMemoryBound(to: Int32.self)
        for m in 0..<M { XCTAssertEqual(fv1P[m], rP[m], "1-bit FastVerifyHead row \(m) argmax mismatch") }
        let dstP = dstIds.buffer.contents().assumingMemoryBound(to: Int32.self)
        XCTAssertEqual((0..<7).map { dstP[$0] }, [0, 1, 2, 13, 1903, 81184, 168216], "copy_u32 must preserve small Int32 token IDs bit-exact")

        // Test zero-extra-RAM Sub-K FastVerifyHead (select_top_groups_64 + lm_head_shortlist_q4_subk_sg + rescore)
        let colE = TS.buf([Float](repeating: 1.0, count: D2 / 64))
        let grpB = try ctx.makeBuffer(length: 128 * 4)
        let oiSub = TS.zeros(16), opSub = TS.zeros(16)
        try ctx.run { e in
            try e.selectTopGroups64(x: xB, colEnergy: colE, outGroups: BufferRef(grpB), rows: M, inDim: D2, nSub: D2 / 64)
            let ncS = try e.lmHeadShortlistQ4SubKSG(x: xB, weight: wB, scales: sB, biases: bB, groupIds: BufferRef(grpB),
                                                    cand: BufferRef(vCand), rows: M, inDim: D2, vocab: V, passes: 8,
                                                    nSubGroups: D2 / 64, candStride: 1024)
            let nS = try e.lmHeadRescoreQ4Multi(x: xB, weight: wB, scales: sB, biases: bB, cand: BufferRef(vCand),
                                                extraCand: extra, partMax: pm, partIdx: pi, partSum: ps, rows: M, inDim: D2,
                                                nCand: ncS, nExtra: 0, candStride: 1024, perTG: 16)
            try e.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: oiSub, outProb: opSub, rows: M, nParts: nS, computeProb: false)
        }
        let subP = oiSub.buffer.contents().assumingMemoryBound(to: Int32.self)
        for m in 0..<M { XCTAssertEqual(subP[m], rP[m], "Sub-K FastVerifyHead (all groups) row \(m) argmax mismatch") }

        // Test dense_qmm_bf16_m8_sg parity vs dense_matvec_bf16 (M = 4, 6, 8, acc = false/true)
        let bfO = 512, bfD = 1536
        let bfW: [UInt16] = (0..<(bfO * bfD)).map { _ in BF16.fromFloat((rng.uniform() - 0.5) * 0.2) }
        let bfX = TS.randn(8 * bfD, amp: 1.5, seed: 977)
        let bfBase = TS.randn(8 * bfO, amp: 1.0, seed: 978)
        let bfWB = TS.bufU16(bfW), bfXB = TS.buf(bfX)
        for m in [4, 6, 8] {
            for acc in [false, true] {
                let oRef = TS.buf(bfBase), oSG = TS.buf(bfBase)
                try ctx.run { e in
                    try e.denseBF16(x: bfXB, weight: bfWB, out: oRef, rows: m, inDim: bfD, outDim: bfO, accumulate: acc)
                    try e.denseQMMBF16M8(x: bfXB, weight: bfWB, out: oSG, rows: m, inDim: bfD, outDim: bfO, accumulate: acc)
                }
                TS.assertClose(TS.read(oSG, m * bfO), TS.read(oRef, m * bfO), rtol: 4e-3, atol: 4e-3,
                               "dense_qmm_bf16_m8_sg M=\(m) acc=\(acc)")
            }
        }
    }

    // MARK: 3. Wide residuals at Flash hidden_size = 5632 (> 4096)

    func testWideReadRMSDim5632() throws {
        let R = 2, S = 3, D = 5632
        let st = TS.randn(R * S * D, seed: 301), l1 = TS.randn(S, seed: 302), l2 = TS.randn(S, seed: 303)
        let w1 = TS.randn(D, amp: 0.2, seed: 304).map { $0 + 1 }, w2 = TS.randn(D, amp: 0.2, seed: 305).map { $0 + 1 }
        let o = TS.zeros(R * D), o1 = TS.zeros(R * D), o2 = TS.zeros(R * D)
        try ctx.run { e in
            try e.wideReadRMS(streams: TS.buf(st), readLogit: TS.buf(l1), weight: TS.buf(w1), out: o,
                              rows: R, streamsCount: S, dim: D, eps: 1e-5)
            try e.wideRead2RMS(streams: TS.buf(st), readLogit1: TS.buf(l1), weight1: TS.buf(w1),
                               readLogit2: TS.buf(l2), weight2: TS.buf(w2), out1: o1, out2: o2,
                               rows: R, streamsCount: S, dim: D, eps: 1e-5)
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
        TS.assertClose(TS.read(o, R * D), ref1, "wide_read_rms D=5632")
        TS.assertClose(TS.read(o1, R * D), ref1, "wide_read2_rms D=5632 out1")
        TS.assertClose(TS.read(o2, R * D), ref2, "wide_read2_rms D=5632 out2")
    }

    // MARK: 4. Tiled DSA Indexer at Flash H = 8, D = 128

    func testIndexerScoresTiledH8() throws {
        let H = 8, D = 128, M = 24, N = 160
        let q = TS.randn(M * H * D, amp: 0.5, seed: 401)
        let k = TS.randn(N * D, amp: 0.5, seed: 402)
        let w = TS.randn(M * H, amp: 0.5, seed: 403)
        let outRef = TS.zeros(M * N), outTiled = TS.zeros(M * N)
        let p = IndexerParams(nHeads: UInt32(H), headDim: UInt32(D), kvLen: UInt32(N), qLen: UInt32(M),
                              kvStride: UInt32(D), qStride: UInt32(H * D), wStride: UInt32(H),
                              wScale: 1.0 / (Float(D).squareRoot() * Float(H).squareRoot()))
        try ctx.run { e in
            try e.indexerScores(q: TS.buf(q), keys: TS.buf(k), weights: TS.buf(w), out: outRef, params: p)
            try e.indexerScoresTiled(q: TS.buf(q), keys: TS.buf(k), weights: TS.buf(w), out: outTiled, params: p)
        }
        let r = TS.read(outRef, M * N), t = TS.read(outTiled, M * N)
        XCTAssertEqual(t.map(\.bitPattern), r.map(\.bitPattern), "indexer_scores_tiled H=8 must be bit-exact")
    }

    // MARK: 5. Flash 422B config.json parsing (index_sharing + flat MTP + omlx_oqh)

    func testFlashConfigParsing() throws {
        let json = """
        {
          "model_type": "mistral_large5",
          "vocab_size": 262144,
          "hidden_size": 5632,
          "intermediate_size": 22528,
          "num_hidden_layers": 52,
          "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
          "num_attention_heads": 32,
          "num_key_value_heads": 1,
          "head_dim": 256,
          "v_head_dim": 256,
          "linear_num_key_heads": 40,
          "linear_num_value_heads": 40,
          "linear_key_head_dim": 128,
          "linear_value_head_dim": 64,
          "linear_decay_lower_bound": -20.0,
          "index_topk": 2048,
          "index_n_heads": 8,
          "index_head_dim": 128,
          "indexer_norm_eps": 1e-6,
          "index_sharing": ["off","off","off","full","off","off","off","full","off","off","off","full","off","off","off","full","off","off","off","full","off","off","off","full","off","off","off","full","off","off","off","off","full","off","off","off","full","off","off","off","full","off","off","off","full","off","off","off","full","off","off","off"],
          "n_routed_experts": 512,
          "num_experts_per_tok": 10,
          "moe_intermediate_size": 7168,
          "moe_latent_size": 1536,
          "router_bias_space": "logit",
          "num_nextn_predict_layers": 1,
          "mtp_depth": 3,
          "mtp_norm_strategy": "megatron",
          "mtp_is_moe": true,
          "mtp_shortcut_moe": false,
          "quantization": { "bits": 4, "group_size": 64, "mode": "affine" },
          "omlx_oqh": { "version": 1, "tensors": { "model.layers.3.mlp.experts.w1": { "bits": 2, "block": 256 } } }
        }
        """
        let cfg = try MistralModelConfig.parse(data: Data(json.utf8))
        XCTAssertEqual(cfg.numHiddenLayers, 52)
        XCTAssertEqual(cfg.hiddenSize, 5632)
        XCTAssertEqual(cfg.routerBiasSpace, "logit")
        XCTAssertEqual(cfg.layerSpecs.filter(\.isLinear).count, 40)
        XCTAssertEqual(cfg.layerSpecs.filter { !$0.isLinear }.count, 12)
        XCTAssertEqual(cfg.layerSpecs.filter(\.hasIndexer).count, 12)
        XCTAssertEqual(cfg.layerSpecs.filter(\.isMoE).count, 36)
        XCTAssertEqual(cfg.layerSpecs.filter { $0.ffn == .dense }.count, 4)
        let mtp = try XCTUnwrap(cfg.mtp)
        XCTAssertEqual(mtp.depth, 3)
        XCTAssertEqual(mtp.dsaHeads, 8)
        XCTAssertFalse(mtp.shortcutMoE)
        XCTAssertEqual(cfg.quantOverrides["model.layers.3.mlp.experts.w1"]?.mode, "oqh")
    }

    // MARK: 6. End-to-end synthetic Flash oQh2 engine: resident vs pruned NVMe streaming

    func testFlashOqh2EngineResidentVsPrunedStreamingParity() throws {
        var cfg = MistralModelConfig.synthetic(pattern: "M-M*EME", hidden: 256, vocab: 512, experts: 32, topK: 4, withMTP: true)
        cfg.moeLatentSize = 256
        cfg.moeIntermediateSize = 512
        cfg.routerBiasSpace = "logit"
        cfg.mtp?.shortcutMoE = false
        cfg.finalize()

        // Build base synthetic store, then replace MoE switch_mlp -> mlp.experts (oQh2) and indexer wk/weights_proj -> wk_weights_proj
        let store = try SyntheticCheckpoint.build(config: cfg, context: ctx, seed: 777, denseBits: 4, headBits: 4)
        var rng = SplitMix64(seed: 888)
        let D = cfg.hiddenSize, L = cfg.moeLatentSize, I = cfg.moeIntermediateSize, E = cfg.nRoutedExperts

        // Convert indexer wk + weights_proj -> fused wk_weights_proj (pattern "M-M*EME" -> layer 2 is *E, layer 3 is ME)
        for p in ["model.layers.2", "mtp.layers.0"] {
            let q = "\(p).self_attn.indexer"
            guard store.has("\(q).wk.weight") else { continue }
            let wkF = try store.floats("\(q).wk.weight")
            let wpF = try store.floats("\(q).weights_proj.weight")
            let fused = (wkF + wpF).map(BF16.fromFloat)
            let heads = p.hasPrefix("mtp.") ? (cfg.mtp?.dsaHeads ?? 2) : cfg.indexNHeads
            let dim = p.hasPrefix("mtp.") ? (cfg.mtp?.dsaHeadDim ?? 32) : cfg.indexHeadDim
            try store.add("\(q).wk_weights_proj.weight", dtype: .bf16, shape: [dim + heads, D], array: fused)
        }

        // Add oQh2 experts under `mlp.experts.*` (layers 2 and 3 + mtp.layers.0)
        var oqhLayers: [Int: (w1: [UInt32], rs1: [UInt16], w2: [UInt32], rs2: [UInt16])] = [:]
        for p in ["model.layers.2", "model.layers.3", "mtp.layers.0"] {
            let li = p == "model.layers.2" ? 2 : (p == "model.layers.3" ? 3 : -1)
            let sgn1: [UInt16] = (0..<L).map { _ in BF16.fromFloat((rng.next() & 1) == 0 ? 1 : -1) }
            let sgn2: [UInt16] = (0..<I).map { _ in BF16.fromFloat((rng.next() & 1) == 0 ? 1 : -1) }
            var w1 = [UInt32](repeating: 0, count: E * I * (L / 16))
            var rs1 = [UInt16](repeating: 0, count: E * I)
            for e in 0..<E {
                for r in 0..<I {
                    let dead = (li == 2) && ((rng.next() % 10) < 6)  // layer 2 has 60% dead neurons!
                    rs1[e * I + r] = BF16.fromFloat(dead ? 1e-8 : (0.01 + 0.02 * rng.uniform()))
                    for pk in 0..<(L / 16) { w1[(e * I + r) * (L / 16) + pk] = UInt32(truncatingIfNeeded: rng.next()) }
                }
            }
            var w2 = [UInt32](repeating: 0, count: E * L * (I / 16))
            var rs2 = [UInt16](repeating: 0, count: E * L)
            for i in 0..<w2.count { w2[i] = UInt32(truncatingIfNeeded: rng.next()) }
            for i in 0..<rs2.count { rs2[i] = BF16.fromFloat(0.01 + 0.02 * rng.uniform()) }
            try store.add("\(p).mlp.experts.w1.weight", dtype: .u32, shape: [E, I, L / 16], array: w1)
            try store.add("\(p).mlp.experts.w1.rscale", dtype: .bf16, shape: [E, I], array: rs1)
            try store.add("\(p).mlp.experts.w1.oqh_signs", dtype: .bf16, shape: [L / 256, 256], array: sgn1)
            try store.add("\(p).mlp.experts.w2.weight", dtype: .u32, shape: [E, L, I / 16], array: w2)
            try store.add("\(p).mlp.experts.w2.rscale", dtype: .bf16, shape: [E, L], array: rs2)
            try store.add("\(p).mlp.experts.w2.oqh_signs", dtype: .bf16, shape: [I / 256, 256], array: sgn2)
            if li >= 0 { oqhLayers[li] = (w1, rs1, w2, rs2) }
        }

        // Write clean Flash-layout safetensors checkpoint (no switch_mlp, no separate wk/weights_proj)
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("flash-oqh2-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        var entries: [SafetensorsWriter.Entry] = []
        for name in store.tensorNames {
            if name.contains(".switch_mlp.") || name.hasSuffix(".wk.weight") || name.hasSuffix(".weights_proj.weight") { continue }
            let e = store.entries[name]!
            let n = e.shape.reduce(1, *) * e.dtype.byteSize
            entries.append(.init(name: name, dtype: e.dtype, shape: e.shape, data: Data(bytes: e.buffer.contents(), count: n)))
        }
        try SafetensorsWriter.write(entries, to: tmp.appendingPathComponent("model.safetensors").path)
        try JSONEncoder().encode(cfg).write(to: tmp.appendingPathComponent("config.json"))

        // 1. Resident Flash oQh2 engine
        let resEngine = try MistralEngine.load(modelDirectory: tmp.path, context: ctx)
        let prompt = [1, 7, 19, 42, 100, 200, 33, 55, 88, 12]
        let refArgmax = try resEngine.forwardArgmax(prompt)
        var genOpts = GenerationOptions(maxTokens: 12, temperature: 0, useMTP: true)
        genOpts.usePLD = false
        let (refGen, _) = try resEngine.generateTokens(prompt: prompt, options: genOpts)

        // 2. Pack layer 2 WITH variable-length dead-W1 pruning and layer 3 unpruned into packed_experts/
        let packDir = tmp.appendingPathComponent("packed_experts").path
        try FileManager.default.createDirectory(atPath: packDir, withIntermediateDirectories: true)
        var packedMap: [Int: PackedLayer] = [:]

        // Layer 2: pruned W1 + variable per-expert offsets
        do {
            let d = oqhLayers[2]!
            let alive = (0..<E).map { e in (0..<I).filter { abs(BF16.toFloat(d.rs1[e * I + $0])) >= 3.0517578125e-5 } }
            let maxAlive = ((alive.map(\.count).max()! + 15) / 16) * 16
            let w2N = L * (I / 16) * 4, rs2N = L * 2, rs1N = maxAlive * 2, idxN = maxAlive * 2
            let w1RowBytes = (L / 16) * 4
            let w1MaxN = maxAlive * w1RowBytes
            let oW2 = 0
            let oRs2 = PackedExperts.roundUp(oW2 + w2N, 16)
            let oRs1 = PackedExperts.roundUp(oRs2 + rs2N, 16)
            let oIdx = PackedExperts.roundUp(oRs1 + rs1N, 16)
            let oW1 = PackedExperts.roundUp(oIdx + idxN, 16)
            let recBytes = PackedExperts.roundUp(oW1 + w1MaxN)

            var fileData = Data()
            var offs: [Int] = [], lens: [Int] = []
            for e in 0..<E {
                let live = alive[e]
                let exactBytes = PackedExperts.roundUp(oW1 + live.count * w1RowBytes)
                var rec = Data(count: exactBytes)
                rec.withUnsafeMutableBytes { ptr in
                    let base = ptr.baseAddress!
                    _ = d.w2.withUnsafeBytes { memcpy(base + oW2, $0.baseAddress! + e * w2N, w2N) }
                    _ = d.rs2.withUnsafeBytes { memcpy(base + oRs2, $0.baseAddress! + e * rs2N, rs2N) }
                    let rDst = (base + oRs1).assumingMemoryBound(to: UInt16.self)
                    let iDst = (base + oIdx).assumingMemoryBound(to: UInt16.self)
                    for j in 0..<maxAlive { rDst[j] = 0; iDst[j] = 0xFFFF }
                    d.w1.withUnsafeBytes { w1src in
                        for (j, origRow) in live.enumerated() {
                            rDst[j] = d.rs1[e * I + origRow]
                            iDst[j] = UInt16(origRow)
                            memcpy(base + oW1 + j * w1RowBytes,
                                   w1src.baseAddress! + (e * I + origRow) * w1RowBytes, w1RowBytes)
                        }
                    }
                }
                offs.append(fileData.count)
                lens.append(exactBytes)
                fileData.append(rec)
            }
            try fileData.write(to: URL(fileURLWithPath: (packDir as NSString).appendingPathComponent("layer_02.bin")))
            let segs = [
                PackedSegment(name: "w2.weight", dtype: "uint32", shape: [L, I / 16], offset: oW2, nbytes: w2N),
                PackedSegment(name: "w2.rscale", dtype: "bfloat16", shape: [L], offset: oRs2, nbytes: rs2N),
                PackedSegment(name: "w1.rscale", dtype: "bfloat16", shape: [maxAlive], offset: oRs1, nbytes: rs1N),
                PackedSegment(name: "w1.row_idx", dtype: "uint16", shape: [maxAlive], offset: oIdx, nbytes: idxN),
                PackedSegment(name: "w1.weight", dtype: "uint32", shape: [maxAlive, L / 16], offset: oW1, nbytes: w1MaxN),
            ]
            packedMap[2] = PackedLayer(layerIdx: 2, file: "layer_02.bin", numExperts: E, recordBytes: recBytes,
                                       payloadBytes: oW1 + w1MaxN, mode: "oqh2", bits: 2, groupSize: 256,
                                       inputDims: L, hiddenDims: I, segments: segs, packedHiddenDims: maxAlive,
                                       expertOffsets: offs, expertBytes: lens)
        }

        // Layer 3: unpruned via PackedExpertsWriter!
        let tmpPack3 = tmp.appendingPathComponent("packed_l3").path
        let m3 = try PackedExperts.packCheckpoint(modelDirectory: tmp.path, to: tmpPack3, layers: [3])
        try FileManager.default.copyItem(atPath: (tmpPack3 as NSString).appendingPathComponent("layer_03.bin"),
                                         toPath: (packDir as NSString).appendingPathComponent("layer_03.bin"))
        packedMap[3] = m3.layer(3)!
        try PackedManifest(layers: packedMap, source: tmp.path).save(directory: packDir)

        var stOpts = EngineOptions()
        stOpts.packedExpertsDirectory = packDir
        stOpts.hotSlots = 8
        stOpts.coldSlots = 8
        let stEngine = try MistralEngine.load(modelDirectory: tmp.path, options: stOpts, context: ctx)
        XCTAssertEqual(stEngine.streamedLayerCount, 2)
        let stArgmax = try stEngine.forwardArgmax(prompt)
        XCTAssertEqual(stArgmax, refArgmax, "pruned + unpruned NVMe streamed oQh2 forwardArgmax must match resident!")
        let (stGen, stTel) = try stEngine.generateTokens(prompt: prompt, options: genOpts)
        XCTAssertEqual(stGen, refGen, "pruned + unpruned NVMe streamed oQh2 MTP generation must match resident!")
        XCTAssertGreaterThan(stTel.streamedBytes, 0)

        // Pruned experts have offsets of their own in the manifest. Loading above verified the files; edited offsets have
        // to be noticed all the same, even where they still add up.
        do {
            let good = try PackedManifest.load(directory: packDir), l2 = try XCTUnwrap(good.layer(2))
            for edit in ["swapped", "more rows"] {
                var bad = good
                if edit == "swapped" {
                    bad.layers["2"]!.expertOffsets!.swapAt(0, 1)
                } else {
                    // A valid layout for records with room for 16 more W1 rows.
                    let rows = try XCTUnwrap(l2.packedHiddenDims) + 16
                    bad.layers["2"]!.packedHiddenDims = rows
                    var offset = l2.segments[2].offset
                    for i in 2...4 {
                        offset = PackedExperts.roundUp(offset, 16)
                        bad.layers["2"]!.segments[i].shape[0] = rows
                        bad.layers["2"]!.segments[i].nbytes = l2.segments[i].nbytes / (rows - 16) * rows
                        bad.layers["2"]!.segments[i].offset = offset
                        offset += bad.layers["2"]!.segments[i].nbytes
                    }
                    bad.layers["2"]!.payloadBytes = offset
                    bad.layers["2"]!.recordBytes = PackedExperts.roundUp(offset)
                    XCTAssertNil(bad.layer(2)!.problem(layer: 2, in: packDir), "only the records give it away")
                }
                try bad.save(directory: packDir)
                XCTAssertThrowsError(try MistralEngine.load(modelDirectory: tmp.path, options: stOpts, context: ctx), edit) {
                    XCTAssertTrue($0 is PackedExperts.DamagedPack, "\(edit): \($0)")
                }
            }
            try good.save(directory: packDir)
            XCTAssertTrue(try l2.prunedRecordsAreConsistent(in: packDir))
        }

        // A read that fails while the GPU works on attention must not leave its experts marked as loaded.
        for overlap in [true, false] {
            let file = URL(fileURLWithPath: (packDir as NSString).appendingPathComponent("layer_03.bin"))
            let good = try Data(contentsOf: file)
            let engine = try MistralEngine.load(modelDirectory: tmp.path, options: stOpts, context: ctx)
            var o = genOpts
            o.asyncExpertOverlap = overlap
            let handle = try FileHandle(forWritingTo: file)
            try handle.truncate(atOffset: 0)
            for _ in 0..<2 { XCTAssertThrowsError(try engine.generateTokens(prompt: prompt, options: o)) }
            if case .streamed(let layer, _)? = engine.layers[3].moe?.experts {
                XCTAssertEqual(layer.residentExpertsByHeat(), [], "overlap \(overlap)")
            }
            try handle.write(contentsOf: good)
            try handle.close()
            XCTAssertEqual(try engine.generateTokens(prompt: prompt, options: o).tokens, refGen, "overlap \(overlap)")
        }

        // Exercise both the overlapping and synchronous paths with a limited hot tier.
        // Each run starts empty so the available expert set is identical.
        var turbo = genOpts
        turbo.applyResidentTurbo()
        turbo.promptExpertFloor = 2 // four experts per token in this fixture
        turbo.usePrefixCache = false
        turbo.maxTokens = 8
        let overlap = try MistralEngine.load(modelDirectory: tmp.path, options: stOpts, context: ctx)
        let overlapResult = try overlap.generateTokens(prompt: prompt, options: turbo)
        turbo.asyncExpertOverlap = false
        let synchronous = try MistralEngine.load(modelDirectory: tmp.path, options: stOpts, context: ctx)
        let syncResult = try synchronous.generateTokens(prompt: prompt, options: turbo)
        XCTAssertEqual(syncResult.tokens, overlapResult.tokens)
        XCTAssertEqual(syncResult.telemetry.streamedBytes, overlapResult.telemetry.streamedBytes)

        // Isolate prompt routing. One output token needs prefill only. Force a
        // decode cap below the fixture's four experts and hold math constant.
        var standard = genOpts
        standard.maxTokens = 1
        standard.usePrefixCache = false
        let reference = try MistralEngine.load(modelDirectory: tmp.path, options: stOpts, context: ctx)
        let singleChunk = Array(prompt.prefix(2)) // at most eight unique experts, no staging overflow
        let expected = try reference.generateTokens(prompt: singleChunk, options: standard)
        XCTAssertGreaterThan(expected.telemetry.streamedBytes, 0)
        var fullPrompt = standard
        fullPrompt.applyResidentTurbo()
        fullPrompt.fastHalfMath = standard.fastHalfMath
        fullPrompt.routerMinK = 1
        fullPrompt.routerMaxK = 1
        for overlapEnabled in [true, false] {
            fullPrompt.asyncExpertOverlap = overlapEnabled
            let fresh = try MistralEngine.load(modelDirectory: tmp.path, options: stOpts, context: ctx)
            let actual = try fresh.generateTokens(prompt: singleChunk, options: fullPrompt)
            XCTAssertEqual(actual.tokens, expected.tokens)
            XCTAssertEqual(actual.telemetry.streamedBytes, expected.telemetry.streamedBytes)
        }

        // Only the first full-routing round should limit MTP to one proposal.
        var opening = genOpts
        opening.applyResidentTurbo()
        opening.telemetryInterval = 1
        opening.usePrefixCache = false
        opening.stopOnEOS = false
        let cold = try MistralEngine.load(modelDirectory: tmp.path, options: stOpts, context: ctx)
        var firstDraftCount: Int?
        let run = try cold.generateTokens(prompt: singleChunk, options: opening) { event in
            if case .telemetry(let t) = event, t.mtpRounds == 1 { firstDraftCount = t.mtpDrafted }
        }
        XCTAssertEqual(firstDraftCount, 1)
        XCTAssertGreaterThan(run.telemetry.mtpDrafted, run.telemetry.mtpRounds)

        // 3. Verify true 1-CB fused Draft+Verify (`allowZeroSyncResident` + `!adaptive` + `!diagnose`) is bit-exact identical to 2-CB!
        // Use a fresh engine with all 16 experts resident so LFRU eviction order is completely fixed across both runs.
        var fullOpts = stOpts; fullOpts.hotSlots = E
        let fullSt = try MistralEngine.load(modelDirectory: tmp.path, options: fullOpts, context: ctx)
        var zOpts = genOpts
        zOpts.usePrefixCache = false
        zOpts.expertCacheBias = -1.0
        zOpts.adaptiveMTP = false
        zOpts.mtpDepthOverride = 4
        zOpts.fastHalfMath = true
        zOpts.diagnoseDraftHead = false
        _ = try fullSt.generateTokens(prompt: prompt, options: zOpts) // populate all 16 hot slots
        let (fusedGen, fusedTel) = try fullSt.generateTokens(prompt: prompt, options: zOpts)
        zOpts.diagnoseDraftHead = true  // disables 1-CB fuse -> forces 2-CB draft + verify
        let (twoCBGen, _) = try fullSt.generateTokens(prompt: prompt, options: zOpts)
        XCTAssertEqual(fusedGen, twoCBGen, "1-CB fused Draft+Verify must be 100% bit-exact identical to 2-CB!")
        XCTAssertGreaterThan(fusedTel.verifyRounds, 0)

        // 4. Verify 2-branch Eagle-2 Tree MTP (`treeMTP = true`, both 1-CB fused and 2-CB exact!) is 100% bit-exact identical to chain!
        // Note: use FP32 (`fastHalfMath = false`) because T=8 vs T=5 changes oQh2 `nm<=2` vector vs `nm>=3` AMX dispatch (~1e-4 FP16 rounding).
        var fp32ZOpts = zOpts
        fp32ZOpts.fastHalfMath = false
        fp32ZOpts.diagnoseDraftHead = false
        let (chainFP32, _) = try fullSt.generateTokens(prompt: prompt, options: fp32ZOpts)
        var treeOpts = fp32ZOpts
        treeOpts.treeMTP = true
        treeOpts.treeMTPBranchB = 1
        treeOpts.mtpDepthOverride = 5   // T = 7: [x0, a1..a5, b1], treeSplit = 6 (zero extra MTP calls!)
        let (treeFusedGen, treeTel) = try fullSt.generateTokens(prompt: prompt, options: treeOpts)
        XCTAssertEqual(treeFusedGen, chainFP32, "2-branch Eagle-2 tree MTP (1-CB fused, bB=1) must be 100% bit-exact identical to chain!")
        XCTAssertGreaterThan(treeTel.verifyRounds, 0)

        // Also test 2-branch tree (bB=2) on exact resident engine (no zero-sync, 2-CB tree path) -> must match refGen!
        var resTreeOpts = genOpts
        resTreeOpts.usePrefixCache = false
        resTreeOpts.adaptiveMTP = false
        resTreeOpts.treeMTP = true
        resTreeOpts.treeMTPBranchB = 2
        resTreeOpts.mtpDepthOverride = 4 // T = 7: [x0, a1..a4, b1, b2], treeSplit = 5!
        let (resTreeGen, _) = try resEngine.generateTokens(prompt: prompt, options: resTreeOpts)
        XCTAssertEqual(resTreeGen, refGen, "2-branch Eagle-2 tree MTP on exact resident engine must match exact baseline!")

        // 5. Explicitly verify Branch-B WINNING + rollbackTree (conv + GDP + MQA KV compaction) is 100% bit-exact!
        let seqRef = try resEngine.generateTokens(prompt: prompt, options: GenerationOptions.baseline(maxTokens: 6)).tokens
        XCTAssertGreaterThanOrEqual(seqRef.count, 5)
        // Prefill prompt[0..<n-1], then verify tree [lastPrompt, wrongA1..A4, b1=seqRef[0], b2=seqRef[1]] with treeSplit=5!
        resEngine.reset()
        let pre = Array(prompt.dropLast())
        _ = try resEngine.forwardArgmax(pre)
        let wrongA = (seqRef[0] + 17) % cfg.vocabSize
        let treeBlock: [Int32] = [Int32(prompt.last!), Int32(wrongA), Int32((wrongA + 1) % cfg.vocabSize),
                                  Int32((wrongA + 2) % cfg.vocabSize), Int32((wrongA + 3) % cfg.vocabSize),
                                  Int32(seqRef[0]), Int32(seqRef[1])]
        resEngine.writeTokens(treeBlock, to: resEngine.scratch.tokens)
        let sTree = try resEngine.makeSession()
        try resEngine.encodeForward(sTree, rows: 7, capture: true, treeSplit: 5)
        try resEngine.encodeArgmax(sTree, x: BufferRef(resEngine.scratch.hidden), rows: 7)
        try sTree.end()
        resEngine.position += 7
        let outP = resEngine.scratch.outIdx.contents().assumingMemoryBound(to: Int32.self)
        XCTAssertEqual(Int(outP[0]), seqRef[0], "Tree root y0 must match exact baseline")
        XCTAssertEqual(Int(outP[5]), seqRef[1], "Tree Branch B b1 must ignore Branch A and match exact seqRef[1]")
        XCTAssertEqual(Int(outP[6]), seqRef[2], "Tree Branch B b2 must ignore Branch A and match exact seqRef[2]")
        // Roll back keeping Branch B [x0, b1, b2] (`keepDrafts = 2, branchStart = 5`) and step seqRef[2], seqRef[3]!
        resEngine.rollbackTree(keepDrafts: 2, branchStart: 5, of: 7, treeSplit: 5)
        let afterB = try resEngine.forwardArgmax([seqRef[2], seqRef[3]])
        XCTAssertEqual(afterB, [seqRef[3], seqRef[4]], "State after Branch-B win + rollbackTree must be 100% bit-exact!")

        // 6. Resident-Expert Self-Speculation (Turbo drafts in RAM -> Exact FP32 Flash verifies):
        // Must be 100% BIT-EXACT identical to exact baseline on BOTH:
        //  (a) 2-tier (T=1 RAM Turbo -> Exact verify),
        //  (b) 3-tier (MTP -> RAM Turbo -> Exact verify),
        //  (c) partial hot cache (only 8 of 16 experts resident so drafts intentionally disagree on some tokens,
        //      exercising exact GDP/conv state save+restore, MQA KV overwrite, and exact rollback!),
        //  (d) early-stop thresholds (selfSpeculateMinProb / selfSpeculateMinMass) and multi-turn prefix cache reuse!
        let refLong = try resEngine.generateTokens(prompt: prompt, options: GenerationOptions.baseline(maxTokens: 16)).tokens
        XCTAssertEqual(refLong.count, 16)

        // (a) & (b) on partial hot cache (8/16 experts resident -> genuine misses + rejections + rollbacks!)
        // Exercise both small coldSlab (prefetch off) and >=48-slot coldSlab (SelfSpecPrefetcher ON!).
        for (coldN, expectPF) in [(8, false), (64, true)] {
            var pfOpts = stOpts
            pfOpts.coldSlots = coldN
            for useDraftMTP in [false, true] {
                var ssOpts = GenerationOptions(maxTokens: 16, useMTP: useDraftMTP)
                ssOpts.usePrefixCache = false
                ssOpts.usePLD = false
                ssOpts.selfSpeculate = true
                ssOpts.selfSpeculateDepth = 5
                ssOpts.selfSpeculateUseMTP = useDraftMTP
                ssOpts.selfSpeculateDraftMaxK = 3
                let freshSt = try MistralEngine.load(modelDirectory: tmp.path, options: pfOpts, context: ctx)
                let (ssGen, ssTel) = try freshSt.generateTokens(prompt: prompt, options: ssOpts)
                XCTAssertEqual(ssGen, refLong, "Self-speculation (cold=\(coldN), useDraftMTP=\(useDraftMTP)) must be 100% bit-exact with serial baseline!")
                XCTAssertGreaterThan(ssTel.selfSpecRounds, 0, "Expected self-speculation rounds to run once cache is warm")
                XCTAssertGreaterThan(ssTel.selfSpecDrafted, 0)
                if expectPF {
                    XCTAssertGreaterThan(ssTel.selfSpecPrefetchHits, 0, "Expected Turbo-guided speculative NVMe prefetch hits with coldSlots=\(coldN)")
                }
            }
        }

        // (c) Early-stop gating (minProb + minMass) + prefix cache reuse across 2 turns must also stay 100% bit-exact!
        var gatedOpts = GenerationOptions(maxTokens: 16, useMTP: true)
        gatedOpts.usePrefixCache = true
        gatedOpts.usePLD = false
        gatedOpts.selfSpeculate = true
        gatedOpts.selfSpeculateDepth = 6
        gatedOpts.selfSpeculateUseMTP = true
        gatedOpts.selfSpeculateMinProb = 0.99  // forces frequent early stops (including 0-draft rounds -> exercises GDP restore on T=1!)
        gatedOpts.selfSpeculateMinMass = 0.60
        let gatedEngine = try MistralEngine.load(modelDirectory: tmp.path, options: stOpts, context: ctx)
        let (gatedGen, gatedTel) = try gatedEngine.generateTokens(prompt: prompt, options: gatedOpts)
        XCTAssertEqual(gatedGen, refLong, "Self-speculation with aggressive early-stop gating must be 100% bit-exact!")
        XCTAssertGreaterThan(gatedTel.selfSpecEarlyStops, 0, "Expected early stops with high minProb/minMass thresholds")

        // Verify live state left behind after self-speculation is 100% exact for prefix-cached continuation!
        let contPrompt = prompt + Array(refLong.prefix(4))
        let contRef = try resEngine.generateTokens(prompt: contPrompt, options: GenerationOptions.baseline(maxTokens: 12)).tokens
        gatedOpts.maxTokens = 12
        gatedOpts.selfSpeculateMinProb = 0.0
        gatedOpts.selfSpeculateMinMass = 0.0
        let (contGen, contTel) = try gatedEngine.generateTokens(prompt: contPrompt, options: gatedOpts)
        XCTAssertEqual(contGen, contRef, "Prefix-cached turn after self-speculation must be 100% bit-exact!")
        XCTAssertGreaterThan(contTel.cachedPrefixTokens, 0, "Expected HotSession prefix reuse after self-speculation")

        // 7. Wave-batched T=32 cold prefill parity: tiny coldSlots=6 + 24-token prompt forces multi-wave prefill
        //    on both pruned (L2) and unpruned (L3) oQh2 layers in both overlap & sync modes, matching resident exact!
        let longPrompt = (0..<24).map { ($0 * 19 + 5) % cfg.vocabSize }
        let longRef = try resEngine.generateTokens(prompt: longPrompt, options: GenerationOptions.baseline(maxTokens: 4)).tokens
        var waveOpts = stOpts
        waveOpts.hotSlots = 6
        waveOpts.coldSlots = 6
        var waveGenOpts = GenerationOptions(maxTokens: 4, temperature: 0, useMTP: false)
        waveGenOpts.usePrefixCache = false
        for overlapOn in [true, false] {
            waveGenOpts.asyncExpertOverlap = overlapOn
            let waveEngine = try MistralEngine.load(modelDirectory: tmp.path, options: waveOpts, context: ctx)
            let (wg, _) = try waveEngine.generateTokens(prompt: longPrompt, options: waveGenOpts)
            XCTAssertEqual(wg, longRef, "Wave-batched T=32 prefill (overlap=\(overlapOn)) must be 100% bit-exact with resident!")
        }

        // 8. A draft pass that throws must stop the prefetcher: its worker writes into staging slots the next request uses.
        struct DraftFault: Error {}
        var faultOpts = stOpts
        faultOpts.coldSlots = 64
        var faultGen = GenerationOptions(maxTokens: 16, useMTP: true)
        faultGen.usePrefixCache = false
        faultGen.usePLD = false
        let faultEngine = try MistralEngine.load(modelDirectory: tmp.path, options: faultOpts, context: ctx)
        var runningAtFault = false
        faultEngine.testSelfSpecDraftFault = { [unowned faultEngine] in
            runningAtFault = faultEngine.isSelfSpecPrefetcherRunning
            throw DraftFault()
        }
        XCTAssertThrowsError(try faultEngine.generateTokens(prompt: prompt, options: faultGen)) { XCTAssertTrue($0 is DraftFault) }
        XCTAssertTrue(runningAtFault, "the fault must hit while the prefetcher is live")
        XCTAssertFalse(faultEngine.isSelfSpecPrefetcherRunning, "a failed draft pass must not leave the prefetcher running")
        faultEngine.testSelfSpecDraftFault = nil
        XCTAssertEqual(try faultEngine.generateTokens(prompt: prompt, options: faultGen).tokens, refLong)

        // 9. The app budgets with `sharedColdSlots`, so the engine must allocate exactly that many by default.
        var defaultCold = stOpts
        defaultCold.coldSlots = nil
        let coldEngine = try MistralEngine.load(modelDirectory: tmp.path, options: defaultCold, context: ctx)
        XCTAssertEqual(coldEngine.plannedColdSlots, PackedExperts.sharedColdSlots(config: cfg))

        // 10. Turbo's answer must not depend on which experts earlier prompts left in RAM. The reference holds every
        //     expert and decodes serially with the same cutoff, so there is no cache and no draft to influence it.
        var cutoff = GenerationOptions(maxTokens: 24, useMTP: true)
        cutoff.applyFlashTurbo()
        cutoff.routerTopP = 0.6; cutoff.routerMinK = 1   // this fixture routes to four experts, below the preset's six
        cutoff.usePrefixCache = false; cutoff.usePLD = false; cutoff.stopOnEOS = false
        var serial = GenerationOptions.baseline(maxTokens: 24)
        serial.promptExpertFloor = cutoff.promptExpertFloor
        serial.routerTopP = cutoff.routerTopP; serial.routerMinK = cutoff.routerMinK
        serial.stopOnEOS = false
        let turboRef = try resEngine.generateTokens(prompt: prompt, options: serial).tokens
        var exactSerial = GenerationOptions.baseline(maxTokens: 24)
        exactSerial.stopOnEOS = false
        XCTAssertNotEqual(turboRef, try resEngine.generateTokens(prompt: prompt, options: exactSerial).tokens,
                          "the cutoff must change this fixture's output or the comparison proves nothing")
        let histories: [[[Int]]] = [
            [],
            [(0..<24).map { ($0 * 19 + 5) % cfg.vocabSize }],
            [(0..<16).map { ($0 * 101 + 300) % cfg.vocabSize }, (0..<16).map { ($0 * 7 + 450) % cfg.vocabSize }],
        ]
        for hot in [8, 16] {
            for (h, history) in histories.enumerated() {
                var o = stOpts
                o.hotSlots = hot
                o.coldSlots = 64
                let e = try MistralEngine.load(modelDirectory: tmp.path, options: o, context: ctx)
                for p in history { _ = try e.generateTokens(prompt: p, options: cutoff) }
                let (tokens, tel) = try e.generateTokens(prompt: prompt, options: cutoff)
                XCTAssertEqual(tokens, turboRef, "Turbo changed its answer with \(hot) hot slots after history \(h)")
                XCTAssertGreaterThan(tel.selfSpecDrafted, 0, "cached experts should still draft")
            }
        }
    }
}
