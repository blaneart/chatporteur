import XCTest
@testable import ChatporteurCore

final class FlashRoutingTests: XCTestCase {
    func testTurboVerifiesByRouterRankAndNeverByCacheContents() {
        var options = GenerationOptions()
        XCTAssertFalse(options.decodeRoutingDiffersFromPrompt)
        // Settings left over from an experiment must not bring cache-dependent routing or FP16 verification back.
        options.applyResidentTurbo()
        options.expertBlockBias = 2; options.acceptMargin = 0.3; options.expertCacheRefreshEvery = 8
        options.fastVerifyHead = true
        options.applyFlashTurbo()
        XCTAssertEqual(options.expertCacheBias, 0)
        XCTAssertEqual(options.expertCacheRefreshEvery, 0)
        XCTAssertEqual(options.expertBlockBias, 0)
        XCTAssertEqual(options.acceptMargin, 0)
        XCTAssertFalse(options.fastHalfMath)
        XCTAssertFalse(options.fastVerifyHead)
        XCTAssertEqual(options.promptExpertFloor, 10)
        XCTAssertEqual(options.routerTopP, 0.92)
        XCTAssertEqual(options.routerMinK, 6)
        XCTAssertEqual(options.routerMaxK, 0)
        XCTAssertTrue(options.selfSpeculate)
        XCTAssertTrue(options.decodeRoutingDiffersFromPrompt)

        var serial = GenerationOptions(useMTP: false)
        serial.applyFlashTurbo()
        XCTAssertFalse(serial.selfSpeculate, "turning speculation off must stay off")
    }

    func testTurboKeepsAllTenWeightsEvenWithAnEmptyCache() {
        var options = GenerationOptions()
        options.applyFlashTurbo()
        let cache = LFRUExpertCache(numExperts: 10, numSlots: 0)
        let weights = (1...10).reversed().map { Float($0) / 55 }
        var scores = weights
        cache.retainAvailableExperts(ids: (0..<10).map(Int32.init), scores: &scores, topK: 10,
                                     floor: options.promptExpertFloor, normalize: true)
        XCTAssertEqual(scores, weights)
    }

    func testTailKeepsOnlyAvailableExpertsWithoutLookahead() {
        let cache = LFRUExpertCache(numExperts: 10, numSlots: 4)
        _ = cache.access([7])
        // The first row may use 7 (resident) but not 4 (requested later).
        // The second row may also use 1, which was requested by the first row.
        let ids: [Int32] = [1, 2, 7, 4, 4, 3, 1, 9]
        var scores: [Float] = [4, 3, 2, 1, 4, 3, 2, 1]
        cache.retainAvailableExperts(ids: ids, scores: &scores, topK: 4, floor: 2, normalize: false)
        XCTAssertEqual(scores, [4, 3, 2, 0, 4, 3, 2, 0])
        XCTAssertEqual(cache.slot(of: 1), -1)
    }

    func testTailPreservesRoutingScaleAndHandlesZeroMass() {
        let cache = LFRUExpertCache(numExperts: 4, numSlots: 0)
        let ids: [Int32] = [1, 2, 3, 0, 1, 2]
        var scores: [Float] = [1, 0.5, 0.5, 0, 0, 0]
        for floor in [0, 3] {
            cache.retainAvailableExperts(ids: ids, scores: &scores, topK: 3, floor: floor, normalize: true)
            XCTAssertEqual(scores, [1, 0.5, 0.5, 0, 0, 0])
        }
        cache.retainAvailableExperts(ids: ids, scores: &scores, topK: 3, floor: 1, normalize: true)
        XCTAssertEqual(scores, [2, 0, 0, 0, 0, 0])
    }

    func testResidentOnlyRouterKeepsTrueTopKAndGatesJunkFallbacks() throws {
        let ctx = TS.ctx
        let E = 64, K = 10
        // Experts 0..<10 are true top-10 (logits 10.0 down to 8.2), expert 10 is a close neighbor (8.0, 0.2 nats below #10),
        // and experts 11..<64 are far junk (0.0, 8.2 nats below #10).
        var logits = [Float](repeating: 0.0, count: E)
        for i in 0..<10 { logits[i] = 10.0 - Float(i) * 0.2 }
        logits[10] = 8.0
        let bias = [Float](repeating: 0.0, count: E)

        func run(lut: [Int32], maxK: Int, trueMaxK: Int, topP: Float = 1.0, minK: Int = 4) throws
            -> (ids: [Int32], w: [Float], stats: [UInt32], hits: [UInt32]) {
            let outIds = try ctx.makeBuffer(length: K * 4)
            let outW = try ctx.makeBuffer(length: K * 4)
            let statsBuf = try ctx.makeBuffer(length: 64 * 4)
            let hitsBuf = try ctx.makeBuffer(length: E * 4)
            memset(statsBuf.contents(), 0, statsBuf.length)
            memset(hitsBuf.contents(), 0, hitsBuf.length)
            let lutBuf = try ctx.makeBuffer(array: lut)
            try ctx.run { e in
                try e.routerTopK(logits: TS.buf(logits), bias: TS.buf(bias), outIds: BufferRef(outIds),
                                 outWeights: BufferRef(outW), rows: 1, numExperts: E, topK: K, scale: 3.16,
                                 sigmoid: false, biasOnLogits: true, normTopK: true, topP: topP, minK: minK,
                                 slotLUT: BufferRef(lutBuf), cacheBias: -1.0, exactTopJ: 0, maxK: maxK,
                                 trueMaxK: trueMaxK, routerStats: BufferRef(statsBuf), slotHits: BufferRef(hitsBuf))
            }
            let ip = outIds.contents().assumingMemoryBound(to: Int32.self)
            let wp = outW.contents().assumingMemoryBound(to: Float.self)
            let sp = statsBuf.contents().assumingMemoryBound(to: UInt32.self)
            let hp = hitsBuf.contents().assumingMemoryBound(to: UInt32.self)
            return (Array(UnsafeBufferPointer(start: ip, count: K)),
                    Array(UnsafeBufferPointer(start: wp, count: K)),
                    Array(UnsafeBufferPointer(start: sp, count: 24)),
                    Array(UnsafeBufferPointer(start: hp, count: E)))
        }

        // Case A: all 10 true top-10 resident -> trueMaxK=10 retains all 10 even with maxK=5, zero misses, hits recorded.
        var lutA = [Int32](repeating: -1, count: E)
        for i in 0..<10 { lutA[i] = Int32(i) }
        let resA = try run(lut: lutA, maxK: 5, trueMaxK: K)
        XCTAssertEqual(resA.w.filter { $0 > 0 }.count, 10)
        XCTAssertEqual(resA.stats[0], 65535)
        XCTAssertEqual(resA.stats[1], 10)
        XCTAssertEqual(resA.stats[2], 10)
        XCTAssertEqual(Int32(bitPattern: resA.stats[3]), -1)
        XCTAssertEqual(resA.stats[7], 0)
        for i in 0..<10 { XCTAssertGreaterThan(resA.hits[i], 0) }

        // Case B: only 2 true top-10 resident (#0 and #2) plus 10 far junk experts -> junk gated out despite minK=4.
        var lutB = [Int32](repeating: -1, count: E)
        lutB[0] = 0; lutB[2] = 1
        for i in 15..<25 { lutB[i] = Int32(i - 13) }
        let resB = try run(lut: lutB, maxK: 5, trueMaxK: K, minK: 4)
        XCTAssertEqual(resB.w.filter { $0 > 0 }.count, 2, "far junk resident fallbacks must be gated out")
        XCTAssertEqual(Array(resB.ids.prefix(2)), [0, 1])
        XCTAssertEqual(resB.stats[1], 2)
        XCTAssertEqual(resB.stats[2], 2)
        XCTAssertEqual(Int32(bitPattern: resB.stats[3]), 1, "rank #2 expert (id 1) is the highest missed true expert")
        XCTAssertEqual(resB.stats[7], 2, "bit 1 set: rank #1 hit, rank #2 missed")

        // Case C: same as Case B plus close neighbor expert 10 (0.2 nats below #10) -> close neighbor admitted, junk still gated out.
        var lutC = lutB
        lutC[10] = 20
        let resC = try run(lut: lutC, maxK: 5, trueMaxK: K, minK: 4)
        XCTAssertEqual(resC.w.filter { $0 > 0 }.count, 3)
        XCTAssertEqual(Array(resC.ids.prefix(3)), [0, 1, 20])

        // Case D: zero true top-10 resident and only far junk experts -> clean zero weights (no NaN, shared expert carries layer).
        var lutD = [Int32](repeating: -1, count: E)
        for i in 20..<30 { lutD[i] = Int32(i - 20) }
        let resD = try run(lut: lutD, maxK: 5, trueMaxK: K, minK: 4)
        XCTAssertEqual(resD.w.filter { $0 > 0 }.count, 0)
        XCTAssertTrue(resD.w.allSatisfy { $0 == 0 && $0.isFinite })
        XCTAssertEqual(resD.stats[1], 0)
        XCTAssertEqual(resD.stats[7], 3, "both top-1 and top-2 missed")
    }

    func testOqh2CenteredHalfMathMatchesFP32OnSmallActivations() throws {
        let ctx = TS.ctx
        let L = 256, I = 128, K = 2, nTok = 2
        // Small activations (~2e-3) previously suffered /64 -> ~3e-5 FP16 subnormal flushing in oqh2_w1_chunk_h.
        let x = TS.randn(nTok * L, amp: 2e-3, seed: 101)
        let w1Words = (0..<(K * I * (L / 16))).map { UInt32(($0 &* 2654435761) & 0xFFFF_FFFF) }
        let w2Words = (0..<(K * L * (I / 16))).map { UInt32((($0 + 7) &* 2246822519) & 0xFFFF_FFFF) }
        let rs1 = TS.randn(K * I, amp: 0.5, seed: 102).map { BF16.fromFloat(abs($0) + 0.05) }
        let rs2 = TS.randn(K * L, amp: 0.5, seed: 103).map { BF16.fromFloat(abs($0) + 0.05) }
        let ids: [Int32] = [0, 1, 0, 1]
        let scores: [Float] = [0.6, 0.4, 0.7, 0.3]

        let w1Buf = BufferRef(try ctx.makeBuffer(array: w1Words))
        let w2Buf = BufferRef(try ctx.makeBuffer(array: w2Words))
        let rs1Buf = BufferRef(try ctx.makeBuffer(array: rs1))
        let rs2Buf = BufferRef(try ctx.makeBuffer(array: rs2))
        let idsBuf = BufferRef(try ctx.makeBuffer(array: ids))

        func eval(halfMath: Bool) throws -> ([Float], [Float]) {
            let hBuf = TS.zeros(nTok * K * I)
            let pBuf = TS.zeros(nTok * K * L)
            try ctx.run { e in
                try e.oqh2W1Fast(x: TS.buf(x), weight: w1Buf, rscale: rs1Buf, rowIdx: nil,
                                 indices: idsBuf, scores: TS.buf(scores), out: hBuf, inDim: L, outDim: I,
                                 packedRows: I, topK: K, nTok: nTok, limit: 16.0, wStride: I * (L / 16),
                                 rsStride: I, idxStride: 0, table: nil, halfMath: halfMath)
                try e.oqh2W2Fast(h: hBuf, weight: w2Buf, rscale: rs2Buf, indices: idsBuf,
                                 scores: TS.buf(scores), part: pBuf, inDim: I, outDim: L, topK: K, nTok: nTok,
                                 wStride: L * (I / 16), rsStride: L, table: nil, halfMath: halfMath)
            }
            return (TS.read(hBuf, nTok * K * I), TS.read(pBuf, nTok * K * L))
        }
        let (h32, p32) = try eval(halfMath: false)
        let (h16, p16) = try eval(halfMath: true)
        TS.assertClose(h16, h32, rtol: 5e-3, atol: 5e-4, "oqh2_w1_fast_h centered half4 vs fp32")
        TS.assertClose(p16, p32, rtol: 5e-3, atol: 5e-4, "oqh2_w2_fast_h centered half4 vs fp32")
    }
}
