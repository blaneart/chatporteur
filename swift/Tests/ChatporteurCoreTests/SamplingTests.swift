import Foundation
import XCTest
@testable import ChatporteurCore

/// Sampling with temperature, min-p and top-p: the distribution itself, the candidate sets the certified head finds, and
/// drafting, which must not change what is sampled.
final class SamplingTests: XCTestCase {
    static let cfg = EngineTests.cfg
    let prompt = (0..<21).map { ($0 * 53 + 11) % 512 }

    func makeEngine(headBits: Int = 8) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 512
        o.maxBatchRows = 32
        o.lmHeadPasses = 4
        o.pinResidency = false
        let weights = headBits == 8 ? EngineTests.store
            : try SyntheticCheckpoint.build(config: Self.cfg, context: TS.ctx, seed: 7, headBits: headBits)
        let e = try MistralEngine(config: Self.cfg, weights: weights, options: o, context: TS.ctx)
        XCTAssertTrue(try e.setCertifiedVerifyHead(true))
        return e
    }

    /// Fails when `counts` is an unlikely draw from `expected` (about five standard deviations). Rare outcomes share a bin.
    func assertDrawn(_ counts: [Int], from expected: [Double], _ label: String, line: UInt = #line) {
        let n = Double(counts.reduce(0, +))
        var chi = 0.0, bins = 0.0, restCount = 0.0, restExpected = 0.0
        for (c, p) in zip(counts, expected) {
            if p == 0 { XCTAssertEqual(c, 0, "\(label): impossible outcome", line: line); continue }
            if p * n < 8 { restCount += Double(c); restExpected += p * n; continue }
            chi += (Double(c) - p * n) * (Double(c) - p * n) / (p * n)
            bins += 1
        }
        if restExpected >= 8 { chi += (restCount - restExpected) * (restCount - restExpected) / restExpected; bins += 1 }
        XCTAssertGreaterThan(bins, 2, label, line: line)
        XCTAssertLessThan(chi, (bins - 1) + 5 * (2 * (bins - 1)).squareRoot(), "\(label): chi-square over \(bins) bins", line: line)
    }

    /// Temperature, then min-p, then top-p over what is left, computed the obvious way.
    func reference(_ logits: [Float], temperature: Double, topP: Double, minP: Double) -> [Double] {
        let top = Double(logits.max()!)
        var p = logits.map { exp((Double($0) - top) / temperature) }.map { $0 < max(minP, 1e-9) ? 0 : $0 }
        let left = p.reduce(0, +)
        var acc = 0.0
        for i in p.indices.sorted(by: { p[$0] > p[$1] }) {
            if acc >= topP * left { p[i] = 0 } else { acc += p[i] }
        }
        let total = p.reduce(0, +)
        return p.map { $0 / total }
    }

    func testDistributionAppliesTemperatureThenMinPThenTopP() {
        // Relative probabilities 1, 0.5, 0.25, 0.1, 0.004 at temperature 1.
        let logits: [Float] = [0.25, 1, 0.1, 0.004, 0.5].map { logf($0) + 3 }
        func kept(_ t: Float, _ topP: Float, _ minP: Float) -> [Int] {
            Sampler.distribution(logits, count: 5, temperature: t, topP: topP, minP: minP).entries.map(\.id)
        }
        XCTAssertEqual(kept(1, 1, 0), [1, 4, 0, 2, 3])
        XCTAssertEqual(kept(1, 1, 0.005), [1, 4, 0, 2])
        XCTAssertEqual(kept(1, 1, 0.2), [1, 4, 0])
        XCTAssertEqual(kept(1, 1, 1), [1])
        XCTAssertEqual(kept(0.5, 1, 0.2), [1, 4], "a lower temperature leaves fewer tokens above min-p")
        XCTAssertEqual(kept(1, 0.83, 0), [1, 4, 0], "1 + 0.5 is 81% of everything")
        XCTAssertEqual(kept(1, 0.83, 0.2), [1, 4], "but 86% of what min-p left")

        for (t, topP, minP) in [(1.0, 1.0, 0.005), (0.7, 0.9, 0.05), (1.3, 0.8, 0.0)] {
            let want = reference(logits, temperature: t, topP: topP, minP: minP)
            var counts = [Int](repeating: 0, count: 5)
            for i in 0..<20_000 {
                counts[Sampler.sample(logits, count: 5, temperature: Float(t), topP: Float(topP), minP: Float(minP), seed: 9, index: i)] += 1
            }
            for i in 0..<5 { XCTAssertEqual(Double(counts[i]) / 20_000, want[i], accuracy: 0.012, "T=\(t) top-p=\(topP) min-p=\(minP) token \(i)") }
        }
    }

    func testRequestsSetMinP() throws {
        func minP(_ field: String) throws -> [Float] {
            let body = Data(#"{"model":"x","max_tokens":5,"temperature":1,"messages":[{"role":"user","content":"hi"}]\#(field)}"#.utf8)
            return try [OpenAIAPI.parseRequest(body), AnthropicAPI.parseRequest(body)]
                .map { $0.generationOptions(useMTP: true, usePrefixCache: true).minP }
        }
        XCTAssertEqual(try minP(""), [0, 0], "off by default")
        XCTAssertEqual(try minP(#","min_p":0.005"#), [0.005, 0.005])
        XCTAssertEqual(try minP(#","min_p":-1"#), [0, 0])
        XCTAssertEqual(try minP(#","min_p":7"#), [1, 1])
        XCTAssertEqual(GenerationOptions().minP, 0)
    }

    func testRandomNumbersOfNeighbouringTokensPositionsAndSeedsAreIndependent() {
        var tokens = [Int](repeating: 0, count: 64), positions = tokens, seeds = tokens, highSeeds = tokens
        for n in 0..<20_000 {
            func bin(_ seed: Int, _ index: Int, _ token: Int) -> Int { Int(Sampler.uniform(seed: UInt64(seed), index: index, token: token) * 8) }
            tokens[bin(3, 40, n) * 8 + bin(3, 40, n + 1)] += 1
            positions[bin(3, n, 1000) * 8 + bin(3, n + 1, 1000)] += 1
            seeds[bin(n, 5, 1000) * 8 + bin(n + 1, 5, 1000)] += 1
            highSeeds[bin(n << 32, 5, 1000) * 8 + bin((n + 1) << 32, 5, 1000)] += 1
        }
        let flat = [Double](repeating: 1 / 64, count: 64)
        for (name, counts) in [("tokens", tokens), ("positions", positions), ("seeds", seeds), ("high seed bits", highSeeds)] {
            assertDrawn(counts, from: flat, name)
        }
    }

    /// The draft layer only guesses well if the GPU and the CPU turn a seed into the same random numbers.
    func testDraftNoiseMatchesTheSampler() throws {
        let D = Self.cfg.hiddenSize, V = Self.cfg.vocabSize
        for bits in [8, 4] {
            let e = try makeEngine(headBits: bits)
            XCTAssertTrue(try e.setFastDraftHead(true))
            guard case .affine(_, let scales, let biases) = e.head.kind else { return XCTFail("quantized head expected") }
            let hidden = TS.buf(TS.randn(D, amp: 1.5, seed: 5)), logits = TS.zeros(V), all = TS.bufI32((0..<V).map { Int32($0) })
            let (pm, pi, ps, out, prob) = (TS.zeros(256), TS.zeros(256), TS.zeros(256), TS.zeros(2), TS.zeros(1))
            try TS.ctx.run { try e.head.encode($0, x: hidden, out: logits, rows: 1) }
            let full = TS.read(logits, V)
            for index in 0..<200 {
                let noise = DraftNoise(temperature: 0.8, seed: 0x1234_5678_9ABC_DEF0, index: index)
                let want = Sampler.sample(full, count: V, temperature: 0.8, topP: 1, seed: noise.seed, index: index)
                try TS.ctx.run { k in
                    let n = try k.lmHeadRescore(x: hidden, weight: e.head.weight, scales: scales, biases: biases, cand: all, partMax: pm,
                                                partIdx: pi, partSum: ps, inDim: D, nCand: V, perTG: 16, computeProb: false,
                                                bits: bits, noise: noise)
                    try k.lmHeadStage2(partMax: pm, partIdx: pi, partSum: ps, outIdx: out, outProb: prob, rows: 1, nParts: n, computeProb: false)
                }
                XCTAssertEqual(Int(TS.readI32(out, 1)[0]), want, "q\(bits) position \(index)")
                try TS.ctx.run { k in
                    let n = try k.lmHeadRescoreTop2(bits: bits, x: hidden, weight: e.head.weight, scales: scales, biases: biases,
                                                    cand: all, partMax: pm, partIdx: pi, inDim: D, nCand: V, noise: noise)
                    try k.lmHeadStage2Top2(partMax: pm, partIdx: pi, outIdx: out, nParts: n)
                }
                XCTAssertEqual(Int(TS.readI32(out, 1)[0]), want, "q\(bits) position \(index), two candidates")
            }
        }
    }

    /// The screened candidates must give the CPU sampler the same tokens and weights as all logits do.
    func testCandidatesMatchTheFullLogits() throws {
        let D = Self.cfg.hiddenSize, V = Self.cfg.vocabSize
        for bits in [8, 4] {
            let e = try makeEngine(headBits: bits)
            for rows in [1, 3, 8, 21] {
                for (t, minP) in [(Float(1), Float(0.005)), (0.7, 0.05), (1.3, 0.005), (0.2, 0)] {
                    let label = "q\(bits) rows=\(rows) T=\(t) min-p=\(minP)"
                    var x = TS.randn(rows * D, amp: 1.5, seed: UInt64(rows * 10 + bits))
                    if rows > 2 { x[2 * D + 5] = .nan }
                    let hidden = TS.buf(x), full = TS.zeros(rows * V)
                    let s = try e.makeSession()
                    try e.encodeSampleCandidates(s, x: hidden, rows: rows, margin: Sampler.logitMargin(temperature: t, minP: minP))
                    for r in 0..<rows {
                        try e.head.encode(s.ke, x: hidden.advanced(byBytes: r * D * 4), out: full.advanced(byBytes: r * V * 4), rows: 1)
                    }
                    try s.end()
                    let logits = TS.read(full, rows * V)
                    for r in 0..<rows {
                        guard let c = e.sampleCandidateRow(r) else { XCTAssertEqual(r, 2, "\(label): only the NaN row falls back"); continue }
                        XCTAssertNotEqual(r, 2, label)
                        XCTAssertEqual(Set((0..<c.count).map { c.ids[$0] }).count, c.count, "\(label) row \(r): duplicate candidate")
                        let got = Sampler.distribution(c.logits, ids: c.ids, count: c.count, temperature: t, topP: 0.9, minP: minP).entries
                        let want = logits[(r * V)..<((r + 1) * V)].withUnsafeBufferPointer {
                            Sampler.distribution($0.baseAddress!, count: V, temperature: t, topP: 0.9, minP: minP).entries
                        }
                        XCTAssertEqual(got.map(\.id), want.map(\.id), "\(label) row \(r)")
                        for (a, b) in zip(got, want) { XCTAssertEqual(a.weight, b.weight, accuracy: 1e-3, "\(label) row \(r)") }
                    }
                }
            }
        }
    }

    typealias Mode = (name: String, change: (inout GenerationOptions) -> Void)
    let drafting: [Mode] = [
        ("serial", { $0.useMTP = false; $0.usePLD = false }),
        ("chain", { $0.usePLD = false; $0.adaptiveMTP = false; $0.mtpDepthOverride = 5 }),
        ("adaptive", { $0.usePLD = false; $0.adaptiveMTP = true; $0.minContinueProb = 0.5 }),
        ("tree", { $0.usePLD = false; $0.adaptiveMTP = false; $0.treeMTP = true; $0.mtpDepthOverride = 2 }),
        ("tree with two rescue tokens", { $0.usePLD = false; $0.adaptiveMTP = false; $0.treeMTP = true; $0.treeMTPBranchB = 2; $0.mtpDepthOverride = 4 }),
    ]

    func testSampledRepliesDoNotDependOnDraftingOrTheHead() throws {
        for bits in [8, 4] {
            let e = try makeEngine(headBits: bits)
            for (t, topP, minP, penalty) in [(Float(1), Float(1), Float(0.005), Float(1)), (0.4, 0.9, 0.05, 1), (0.4, 1, 0.05, 1.2)] {
                for seed in 1...4 {
                    var o = GenerationOptions(maxTokens: 24, temperature: t, topP: topP, seed: UInt64(seed), stopOnEOS: false,
                                              repetitionPenalty: penalty, minP: minP)
                    var plain = o
                    plain.setOptimizations(false); plain.useMTP = false; plain.selfSpeculate = false
                    let want = try e.generateTokens(prompt: prompt, options: plain).tokens
                    for certified in [true, false] {
                        for mode in drafting {
                            o = GenerationOptions(maxTokens: 24, temperature: t, topP: topP, seed: UInt64(seed), stopOnEOS: false,
                                                  repetitionPenalty: penalty, minP: minP)
                            o.certifiedVerifyHead = certified
                            mode.change(&o)
                            let label = "q\(bits) T=\(t) penalty=\(penalty) seed=\(seed) certified=\(certified) \(mode.name)"
                            XCTAssertEqual(try e.generateTokens(prompt: prompt, options: o).tokens, want, label)
                        }
                        // Copied text in wide batches, right all the way or for the first nine tokens.
                        for good in [31, 9] {
                            o.useMTP = false; o.usePLD = true
                            e.testDraftProvider = { n, limit in
                                want.dropFirst(n).prefix(limit).enumerated().map { $0 < good ? $1 : ($1 + 1) % 512 }
                            }
                            let r = try e.generateTokens(prompt: prompt, options: o)
                            e.testDraftProvider = nil
                            XCTAssertEqual(r.tokens, want, "q\(bits) T=\(t) penalty=\(penalty) certified=\(certified) copies good=\(good)")
                            if certified && penalty == 1 && good == 31 {
                                XCTAssertEqual(r.telemetry.verifyRounds, 1, "one wide batch, as in greedy decoding")
                            }
                        }
                    }
                }
            }
        }
    }

    /// Three tokens sampled many times, with drafts that are often wrong, against the probabilities of plain sampling.
    func testDraftedSamplesFollowTheModelsDistribution() throws {
        let e = try makeEngine()
        let V = Self.cfg.vocabSize
        let (t, minP) = (Float(0.5), Float(0.25))
        func next(_ path: [Int]) throws -> [(Int, Double)] {
            let logits = try e.evalLogits(tokens: prompt + path, evalStart: prompt.count + path.count - 1, options: GenerationOptions())[0]
            return reference(logits, temperature: Double(t), topP: 1, minP: Double(minP)).enumerated().filter { $1 > 0 }.map { ($0, $1) }
        }
        var want: [Int: Double] = [:], best: [Int] = []
        for (a, pa) in try next([]) {
            for (b, pb) in try next([a]) {
                for (c, pc) in try next([a, b]) { want[(a * V + b) * V + c] = pa * pb * pc }
            }
        }
        XCTAssertGreaterThan(want.count, 8)
        for _ in 0..<3 { best.append(try next(best).max { $0.1 < $1.1 }!.0) }
        e.testDraftProvider = { n, limit in Array(best.dropFirst(n).prefix(limit)) }
        var counts: [Int: Int] = [:], drafted = 0, accepted = 0
        for seed in 0..<2000 {
            let o = GenerationOptions(maxTokens: 3, temperature: t, seed: UInt64(seed), useMTP: false, stopOnEOS: false, minP: minP)
            let r = try e.generateTokens(prompt: prompt, options: o)
            counts[(r.tokens[0] * V + r.tokens[1]) * V + r.tokens[2], default: 0] += 1
            drafted += r.telemetry.pldDrafted; accepted += r.telemetry.pldAccepted
        }
        XCTAssertGreaterThan(accepted, 200)
        XCTAssertGreaterThan(drafted - accepted, 200)
        let keys = Set(want.keys).union(counts.keys).sorted()
        assertDrawn(keys.map { counts[$0] ?? 0 }, from: keys.map { want[$0] ?? 0 }, "drafted samples")
    }
}
