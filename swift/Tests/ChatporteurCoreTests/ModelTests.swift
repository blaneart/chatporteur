import Foundation
import XCTest
@testable import ChatporteurCore

let realModelDir = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent().deletingLastPathComponent()
    .deletingLastPathComponent().deletingLastPathComponent()
    .appendingPathComponent("models/nemochonk-nano-oq2e").path

final class ConfigTokenizerTests: XCTestCase {
    func testRealConfigJSON() throws {
        guard FileManager.default.fileExists(atPath: realModelDir + "/config.json") else { throw XCTSkip("real model not present") }
        let c = try MistralModelConfig.load(path: realModelDir)
        XCTAssertEqual(c.numHiddenLayers, 40)
        XCTAssertEqual(c.hiddenSize, 3072)
        XCTAssertEqual(c.vocabSize, 262_144)
        let s = c.layerSpecs
        XCTAssertEqual(s.filter(\.isLinear).count, 32)
        XCTAssertEqual(s.filter { !$0.isLinear }.count, 8)
        XCTAssertEqual(s.filter(\.isMoE).count, 28)
        XCTAssertEqual(s.filter { $0.ffn == .dense }.count, 4)
        XCTAssertTrue(s.filter { !$0.isLinear }.allSatisfy { $0.hasIndexer && $0.useSparse })
        XCTAssertEqual(s[3].mixer, .fullAttention)
        XCTAssertEqual(s[3].ffn, .moe)
        // layer_types / ffn_layer_types agree with the hybrid pattern
        let (m, f) = try MistralModelConfig.parsePattern(c.hybridLayerPattern)
        XCTAssertEqual(m, c.layerTypes)
        XCTAssertEqual(f, c.ffnLayerTypes)
        XCTAssertEqual(c.gdpConvDim, 16896)
        XCTAssertEqual(c.mtp?.depth, 3)
        XCTAssertEqual(c.mtp?.dsaTopK, 2048)
        XCTAssertEqual(c.mtp?.shortcutMoE, true)
        XCTAssertEqual(c.defaultQuant?.bits, 2)
        XCTAssertEqual(c.quantOverrides["lm_head"]?.bits, 8)
        XCTAssertNil(c.linearDecayLowerBound)
        let a = c.estimateActiveBytesPerToken()
        XCTAssertEqual(a.totalGB, 5.06, accuracy: 0.05)
        XCTAssertEqual(a.routedBytes / 1e9, 0.551, accuracy: 0.01)
    }

    func testSyntheticConfigAndPatternErrors() throws {
        let c = MistralModelConfig.synthetic(pattern: "M-M*EME")
        XCTAssertEqual(c.layerTypes, [.linearAttention, .linearAttention, .fullAttention, .linearAttention])
        XCTAssertEqual(c.ffnLayerTypes, [.dense, .none, .moe, .moe])
        XCTAssertTrue(c.layerSpecs[2].hasIndexer)
        XCTAssertThrowsError(try MistralModelConfig.parsePattern("M--"))
        XCTAssertThrowsError(try MistralModelConfig.parsePattern("X"))
        // JSON round trip of a flat config
        let data = try JSONEncoder().encode(c)
        let back = try MistralModelConfig.parse(data: data)
        XCTAssertEqual(back.layerTypes, c.layerTypes)
        XCTAssertEqual(back.nRoutedExperts, c.nRoutedExperts)
        XCTAssertEqual(back.mtp?.depth, 3)
    }

    static let tok: TekkenTokenizer? = try? TekkenTokenizer(modelDirectory: realModelDir)

    func testRealTokenizerMatchesHuggingFace() throws {
        guard let t = Self.tok else { throw XCTSkip("tokenizer.json not present") }
        XCTAssertEqual(t.vocabSize, 262_144)
        XCTAssertEqual(t.bosTokenId, 1)
        XCTAssertEqual(t.eosTokenId, 2)
        XCTAssertEqual(t.thinkStartId, 34)
        XCTAssertEqual(t.thinkEndId, 35)
        // Reference ids from HF `tokenizers` on the same tokenizer.json
        let cases: [(String, [Int])] = [
            ("Hello, world!", [21424, 1044, 7451, 1033]),
            ("The quick brown fox jumps over 12345 lazy dogs.\n\nПривет мир 你好",
             [2599, 15327, 47938, 142486, 148678, 2584, 1032, 1690, 20500, 58479, 61652, 1369, 18705, 3118, 1891, 41964, 48125, 6344]),
            ("<s>[INST]What is 2+2?[/INST]", [1, 3, 14603, 1460, 1032, 1050, 1043, 1050, 1063, 4]),
            ("[THINK]hmm[/THINK] ok  spaces   end", [34, 1104, 4734, 35, 9875, 1032, 32052, 1256, 3208]),
            ("  indented\tcode\r\n\r\nx = 1_000; // émoji 🚀 done",
             [1032, 2648, 59215, 1009, 4643, 1013, 1010, 1013, 1010, 1120, 1354, 1032, 1049, 1095, 1860, 1059, 1923, 1885, 123160, 14809, 1154, 1128, 10394]),
        ]
        for (text, ids) in cases {
            XCTAssertEqual(t.encode(text), ids, text)
            XCTAssertEqual(t.decode(ids), text)
        }
        let chat = t.encodeChat([.system("You are helpful."), .user("Hi!")], reasoningEffort: .high)
        XCTAssertEqual(chat, [1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 25415, 1033, 4])
    }

    func testChatTemplateReasoningEffort() throws {
        guard let t = Self.tok else { throw XCTSkip("tokenizer.json not present") }
        let msgs: [ChatMessage] = [.system("S"), .user("Q1"), .assistant("A1", reasoning: "R1"), .user("Q2")]
        XCTAssertEqual(t.renderChat(msgs, reasoningEffort: .medium),
                       "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"medium\"}[/MODEL_SETTINGS]"
                       + "[INST]Q1[/INST][THINK]R1[/THINK]A1</s>[INST]Q2[/INST]")
        XCTAssertTrue(t.renderChat([.user("x")], reasoningEffort: .none).contains("\"reasoning_effort\": \"low\""))
        XCTAssertTrue(t.renderChat([.user("x")], reasoningEffort: .high).contains("\"reasoning_effort\": \"high\""))
        XCTAssertTrue(t.renderChat([.user("x")], reasoningEffort: .max).contains("\"reasoning_effort\": \"max\""))
    }

    func testStreamDecoderAndThinkParser() throws {
        if let t = Self.tok {
            let text = "naïve 🚀 [THINK]x[/THINK] done"
            var d = TekkenTokenizer.StreamDecoder(tokenizer: t, skipSpecial: true)
            var out = ""
            for id in t.encode(text) { out += d.push(id) }
            out += d.flush()
            XCTAssertEqual(out, text)
        }
        var p = ThinkStreamParser()
        var pieces: [ThinkStreamParser.Piece] = []
        for chunk in ["Hel", "lo [TH", "INK]rea", "son", "ing[/TH", "INK]", " answer", "[THI"] { pieces += p.push(chunk) }
        pieces += p.finish()
        var reasoning = "", content = ""
        for x in pieces { switch x { case .reasoning(let s): reasoning += s; case .content(let s): content += s } }
        XCTAssertEqual(reasoning, "reasoning")
        XCTAssertEqual(content, "Hello  answer[THI")
    }
}

final class EngineTests: XCTestCase {
    static let cfg = MistralModelConfig.synthetic(pattern: "M-M*EME*E", hidden: 256, vocab: 512, experts: 64, topK: 4)
    static let store: MemoryWeightStore = try! SyntheticCheckpoint.build(config: cfg, context: TS.ctx, seed: 7)

    func makeEngine(maxRows: Int = 8, mtp: Bool = true, weights: WeightStore? = nil, packed: String? = nil,
                    hotSlots: Int = 64) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 512
        o.maxBatchRows = maxRows
        o.loadMTP = mtp
        o.packedExpertsDirectory = packed
        o.hotSlots = hotSlots
        o.lmHeadPasses = 4
        return try MistralEngine(config: Self.cfg, weights: weights ?? Self.store, options: o, context: TS.ctx)
    }

    let prompt = (0..<21).map { ($0 * 53 + 11) % 512 }

    func greedy(_ e: MistralEngine, mtp: Bool, n: Int = 24) throws -> ([Int], TelemetrySnapshot) {
        var o = GenerationOptions(maxTokens: n, useMTP: mtp)
        o.stopOnEOS = false
        let r = try e.generateTokens(prompt: prompt, options: o)
        return (r.tokens, r.telemetry)
    }

    func testChunkedPrefillMatchesTokenByToken() throws {
        let e = try makeEngine()
        e.reset()
        let chunked = try e.forwardArgmax(prompt)
        let hChunk = Array(e.lastHidden(rows: prompt.count % 8).suffix(Self.cfg.hiddenSize))
        let e1 = try makeEngine(maxRows: 1)
        e1.reset()
        let single = try e1.forwardArgmax(prompt)
        let h1 = e1.lastHidden(rows: 1)
        XCTAssertEqual(chunked, single)
        XCTAssertTrue(hChunk.allSatisfy(\.isFinite))
        TS.assertClose(hChunk, h1, rtol: 1e-4, atol: 1e-5, "chunked vs token-by-token final hidden")
    }

    func testGreedyMTPSpeculativeIsExact() throws {
        let e = try makeEngine()
        let (plain, t0) = try greedy(e, mtp: false)
        let (spec, t1) = try greedy(e, mtp: true)
        XCTAssertEqual(plain.count, 24)
        XCTAssertEqual(spec, plain, "MTP speculative greedy must be bit-identical to plain greedy")
        XCTAssertEqual(t0.mtpRounds, 0)
        XCTAssertGreaterThan(t1.mtpRounds, 0)
        XCTAssertGreaterThan(t1.decodeTokensPerSecond, 0)
        XCTAssertTrue(e.hasMTP)
        // fixed-depth MTP (adaptive + PLD off): full depth every round except the last <= 2 rounds, whose depth is
        // clamped to the remaining token budget (at most 2 + 1 drafts skipped in total)
        var o = GenerationOptions(maxTokens: 24, useMTP: true)
        o.stopOnEOS = false
        o.adaptiveMTP = false
        o.usePLD = false
        let r = try e.generateTokens(prompt: prompt, options: o)
        XCTAssertEqual(r.tokens, plain)
        XCTAssertGreaterThan(r.telemetry.mtpRounds, 0)
        XCTAssertLessThanOrEqual(r.telemetry.mtpDrafted, r.telemetry.mtpRounds * 3)
        XCTAssertGreaterThanOrEqual(r.telemetry.mtpDrafted, r.telemetry.mtpRounds * 3 - 3)
    }

    /// Verify-block rollback (partial acceptance) must leave exactly the state of decoding the kept tokens.
    func testVerifyRollbackRestoresGDPAndKVState() throws {
        let e = try makeEngine()
        let ref = try makeEngine()
        let base = Array(prompt.prefix(13))
        e.reset(); ref.reset()
        _ = try e.forwardArgmax(base)
        _ = try ref.forwardArgmax(base)
        // engine e: verify 4 rows with capture, keep 2
        let block: [Int32] = [17, 99, 3, 400]
        e.writeTokens(block, to: e.scratch.tokens)
        let s = try GPUSession(TS.ctx)
        try e.encodeForward(s, rows: 4, capture: true)
        try s.end()
        e.position += 4
        e.rollback(keep: 2, of: 4)
        XCTAssertEqual(e.position, base.count + 2)
        _ = try ref.forwardArgmax([17, 99])
        // both continue identically
        let a = try e.forwardArgmax([250, 251, 7])
        let b = try ref.forwardArgmax([250, 251, 7])
        XCTAssertEqual(a, b)
        TS.assertClose(e.lastHidden(rows: 3), ref.lastHidden(rows: 3), rtol: 1e-5, atol: 1e-6, "post-rollback hidden")
    }

    func testSafetensorsZeroCopyAndLFRUStreamedExpertsMatchResident() throws {
        let dir = NSTemporaryDirectory() + "mfswift-engine-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        try Self.store.writeSafetensors(path: dir + "/model.safetensors")
        let reader = try SafetensorsReader(path: dir)
        let moeLayers = Self.cfg.layerSpecs.filter(\.isMoE).map(\.index)
        let manifest = try PackedExpertsWriter.pack(reader: reader, layers: moeLayers, directory: dir + "/packed_experts")
        XCTAssertEqual(manifest.layerIndices, moeLayers)

        let resident = try makeEngine()
        let (refTokens, _) = try greedy(resident, mtp: true)

        let zeroCopy = try makeEngine(weights: SafetensorsWeightStore(reader: reader, context: TS.ctx))
        let (zcTokens, _) = try greedy(zeroCopy, mtp: true)
        XCTAssertEqual(zcTokens, refTokens, "mmap zero-copy checkpoint == in-memory checkpoint")

        let streamed = try makeEngine(weights: SafetensorsWeightStore(reader: reader, context: TS.ctx),
                                      packed: dir + "/packed_experts", hotSlots: 6)
        XCTAssertEqual(streamed.streamedLayerCount, moeLayers.count)
        let (stTokens, tel) = try greedy(streamed, mtp: true)
        XCTAssertEqual(stTokens, refTokens, "LFRU-streamed experts == resident experts")
        let m = try XCTUnwrap(tel.expertCache)
        XCTAssertGreaterThan(m.misses, 0)
        XCTAssertGreaterThan(m.hits, 0)
        XCTAssertGreaterThan(m.promotions, 0)
        XCTAssertGreaterThan(tel.streamedBytes, 0)
        let (plainSt, _) = try greedy(streamed, mtp: false)
        XCTAssertEqual(plainSt, refTokens)
    }

    /// Real MLX checkpoints have unpadded headers, so tensors start at arbitrary (odd) offsets. Before aligned
    /// copies the engine read masked addresses -> NaN embeddings -> argmax 0 forever with fake 100% MTP acceptance.
    func testUnpaddedMLXStyleCheckpointMatchesInMemoryWeights() throws {
        let resident = try makeEngine()
        let (refTokens, _) = try greedy(resident, mtp: false)
        for modulo in [1, 2, 3] {
            let dir = NSTemporaryDirectory() + "mfswift-unpadded-\(UUID().uuidString)"
            try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(atPath: dir) }
            try Self.store.writeSafetensors(path: dir + "/model.safetensors", dataStartModulo: modulo)
            let reader = try SafetensorsReader(path: dir)
            XCTAssertEqual(reader.shards.values.first!.dataStart % 16, modulo)
            try reader.prefetchAlignedCopies(context: TS.ctx)
            XCTAssertGreaterThan(reader.copiedBytes, 0)
            let e = try makeEngine(weights: SafetensorsWeightStore(reader: reader, context: TS.ctx))
            XCTAssertEqual(e.weightMemory.mappedBytes, 0, "a fully copied shard is not also mapped into a GPU buffer")
            XCTAssertEqual(e.weightMemory.copiedBytes, reader.copiedBytes)
            let (plain, _) = try greedy(e, mtp: false)
            XCTAssertEqual(plain, refTokens, "unpadded checkpoint (data start % 16 = \(modulo)) == in-memory checkpoint")
            let (spec, tel) = try greedy(e, mtp: true)
            XCTAssertEqual(spec, refTokens)
            XCTAssertLessThan(tel.acceptanceRate, 1.0, "random weights cannot give perfect MTP acceptance")
            let h = try e.debugTrace(tokens: prompt)
            XCTAssertTrue(h.allSatisfy { $0.values.allSatisfy(\.isFinite) }, "all trace stages finite")
        }
    }

    /// `debugTrace` reproduces the chunked forward: final hidden == forwardArgmax's, logits argmax == its last id.
    func testDebugTraceMatchesForward() throws {
        let e = try makeEngine()
        e.reset()
        let ids = try e.forwardArgmax(prompt)
        let tail = prompt.count - (prompt.count - 1) / 8 * 8
        let hidden = e.lastHidden(rows: tail)
        let trace = try e.debugTrace(tokens: prompt)
        XCTAssertEqual(trace.map(\.name), ["embed"] + Self.cfg.layerSpecs.map { "layer\($0.index)" } + ["hidden", "logits"])
        let D = Self.cfg.hiddenSize, S = Self.cfg.numResidualStreams
        XCTAssertEqual(trace[0].values.count, tail * D)
        XCTAssertEqual(trace[1].values.count, tail * S * D)
        TS.assertClose(trace[trace.count - 2].values, hidden, rtol: 1e-5, atol: 1e-6, "trace hidden")
        let logits = trace.last!.values
        XCTAssertEqual(logits.indices.max { logits[$0] < logits[$1] }, ids.last)
        XCTAssertEqual(e.position, 0, "debugTrace leaves the engine reset")
    }

    /// The MTP layer's shortcut MoE routes on the *pre-attention* residual (Python `MistralLarge5MTPDecoderLayer`
    /// captures `shortcut_in = residual` before `self_attn`), while the shared experts see post_attention_layernorm
    /// of `residual + attn_out`. Routing on the post-attention residual cut real MTP acceptance from ~72% to ~46%.
    func testMTPShortcutUsesPreAttentionResidual() throws {
        let e = try makeEngine()
        e.reset()
        let m = try XCTUnwrap(e.mtp)
        let sn = try XCTUnwrap(m.moe.shortcutNorm)
        XCTAssertTrue(m.shortcut)
        let D = Self.cfg.hiddenSize
        let sc = e.scratch
        _ = try e.forwardArgmax([5, 77, 300])
        e.writeTokens([42], to: sc.mtpTokens)
        let s = try GPUSession(TS.ctx)
        try e.encodeMTP(s, tokens: e.ref(sc.mtpTokens), hidden: e.ref(sc.hidden, floats: 2 * D), rows: 1)
        try s.end()
        let x = TS.read(BufferRef(sc.mtpX), D)           // eagle_linear output = pre-attention residual
        let resid = TS.read(BufferRef(sc.mtpResid), D)   // residual + attn_out
        let wS = TS.read(sn, D), wPost = TS.read(m.postNorm, D)
        TS.assertClose(TS.read(BufferRef(sc.shortIn), D), TS.rms(x, wS, eps: Self.cfg.rmsNormEps), rtol: 1e-4, atol: 1e-5,
                       "shortcut input = shortcut_norm(pre-attention residual)")
        TS.assertClose(TS.read(BufferRef(sc.ffnIn), D), TS.rms(resid, wPost, eps: Self.cfg.rmsNormEps), rtol: 1e-4, atol: 1e-5,
                       "shared-expert input = post_attention_layernorm(residual + attn_out)")
        let wrong = TS.rms(resid, wS, eps: Self.cfg.rmsNormEps)
        let got = TS.read(BufferRef(sc.shortIn), D)
        XCTAssertGreaterThan(zip(got, wrong).map { abs($0 - $1) }.max()!, 1e-3, "must not route on the post-attention residual")
    }

    func testAsyncStreamAndSampling() async throws {
        let e = try makeEngine()
        var o = GenerationOptions(maxTokens: 10, temperature: 0.8, topP: 0.9, seed: 1234, useMTP: true)
        o.stopOnEOS = false
        var ids: [Int] = []
        var finished: (FinishReason, TelemetrySnapshot)?
        var prompted = false
        for try await ev in e.generate(promptTokens: prompt, options: o) {
            switch ev {
            case .token(let id, _): ids.append(id)
            case .promptProgress(let done, let total): XCTAssertFalse(prompted); XCTAssertLessThan(done, total); XCTAssertEqual(total, prompt.count)
            case .promptProcessed(let n, _): prompted = true; XCTAssertEqual(n, prompt.count)
            case .finished(let r, let t): finished = (r, t)
            default: break
            }
        }
        XCTAssertTrue(prompted)
        XCTAssertEqual(ids.count, 10)
        XCTAssertEqual(finished?.0, .maxTokens)
        XCTAssertEqual(finished?.1.generatedTokens, 10)
        XCTAssertGreaterThan(finished?.1.mtpRounds ?? 0, 0, "sampling supports exact speculative MTP rejection sampling")
        // same seed -> same sample path
        let again = try e.generateTokens(prompt: prompt, options: o).tokens
        XCTAssertEqual(again, ids)
        XCTAssertTrue(ids.allSatisfy { $0 >= 0 && $0 < Self.cfg.vocabSize })
        // useMTP: false -> serial sampling with 0 MTP rounds
        var serial = o; serial.useMTP = false; serial.usePLD = false
        let rSerial = try e.generateTokens(prompt: prompt, options: serial)
        XCTAssertEqual(rSerial.telemetry.mtpRounds, 0)
        XCTAssertEqual(rSerial.tokens.count, 10)
    }

    func testLoopDetectorThresholdsAndCycleNextToken() {
        func copies(_ cycle: [Int], _ n: Int) -> [Int] { (0..<n).flatMap { _ in cycle } }
        // Short cycles need 256 repeated tokens
        XCTAssertNil(LoopDetector.detect(copies([42], 255)))
        XCTAssertEqual(LoopDetector.detect(copies([42], 256)), LoopDetection(period: 1, repeats: 256, nextToken: 42))
        XCTAssertNil(LoopDetector.detect(copies([10, 20], 127)))
        XCTAssertEqual(LoopDetector.detect(copies([10, 20], 128)), LoopDetection(period: 2, repeats: 128, nextToken: 10))

        // Long cycles (like a reasoning loop) need 8 copies, also after unrelated text
        let phrase = Array(100..<200), prefix = [1, 2, 3, 4, 5]
        XCTAssertNil(LoopDetector.detect(prefix + copies(phrase, 7) + phrase.dropLast()))
        XCTAssertEqual(LoopDetector.detect(prefix + copies(phrase, 8)), LoopDetection(period: 100, repeats: 8, nextToken: 100))

        // `window` tokens are enough for every period, so callers may pass only that much of the tail
        for p in [1, 7, 31, 32, 33, 127, 128] {
            let tail = Array(copies(Array(500..<(500 + p)), 2 * LoopDetector.window / p + 1).suffix(LoopDetector.window))
            XCTAssertEqual(LoopDetector.detect(tail)?.period, p)
        }
    }

    func testLoopDetectorLeavesLegitimateRepetitionAlone() {
        // Token shapes of answers that used to be cut off at the third copy
        let row = [91, 48, 44, 32, 48, 44, 32, 48, 44, 32, 48, 93, 10]            // "[0, 0, 0, 0]\n"
        let cases: [[Int]] = [
            (0..<12).flatMap { _ in row },                                          // identical matrix rows
            (0..<40).flatMap { _ in [48, 44, 32] },                                 // [0, 0, 0, ...
            (0..<6).flatMap { _ in Array(200..<230) },                              // identical JSON records
            (0..<20).flatMap { _ in [124, 45] },                                    // wide Markdown separator
        ]
        for c in cases {
            for n in 1...c.count { XCTAssertNil(LoopDetector.detect(Array(c.prefix(n)))) }
        }
    }

    func testSamplerRepetitionPenaltyAndExactRejectionSampling() throws {
        // Repetition penalty: positive divided, negative multiplied, duplicates penalized once, -inf preserved
        var logits: [Float] = [4.0, -2.0, 3.0, -Float.infinity]
        logits.withUnsafeMutableBufferPointer { buf in
            Sampler.applyRepetitionPenalty(buf.baseAddress!, count: buf.count, recent: [0, 0, 1, 3], penalty: 2.0)
        }
        XCTAssertEqual(logits[0], 2.0, accuracy: 1e-6)
        XCTAssertEqual(logits[1], -4.0, accuracy: 1e-6)
        XCTAssertEqual(logits[2], 3.0, accuracy: 1e-6)
        XCTAssertEqual(logits[3], -Float.infinity)

        // Exact Leviathan/Chen rejection sampling distribution check across all draft choices
        let targetLogits: [Float] = [2.2, 1.5, 0.7, -0.5, -10.0]
        let temp: Float = 0.7
        let topP: Float = 0.95
        // Exact analytical probabilities for topP = 0.95
        let maxV = targetLogits.max()!
        let exps = targetLogits.map { expf(($0 - maxV) / temp) }
        let sumAll = exps.reduce(0, +)
        var sortedIdx = targetLogits.indices.sorted { exps[$0] > exps[$1] }
        var acc: Float = 0
        var cut = sortedIdx.count
        for (j, idx) in sortedIdx.enumerated() {
            acc += exps[idx] / sumAll
            if acc >= topP { cut = j + 1; break }
        }
        sortedIdx = Array(sortedIdx.prefix(cut))
        let keptSum = sortedIdx.reduce(Float(0)) { $0 + exps[$1] }
        var expected = [Double](repeating: 0, count: targetLogits.count)
        for idx in sortedIdx { expected[idx] = Double(exps[idx] / keptSum) }

        let trials = 20_000
        for draft in [0, 2, 4] {
            var counts = [Int](repeating: 0, count: targetLogits.count)
            var rng = SplitMix64(seed: UInt64(100 + draft))
            targetLogits.withUnsafeBufferPointer { buf in
                for _ in 0..<trials {
                    let tok: Int
                    switch Sampler.verifyDraft(buf.baseAddress!, count: buf.count, draft: draft,
                                               temperature: temp, topP: topP, rng: &rng) {
                    case .accept: tok = draft
                    case .reject(let rep): tok = rep
                    }
                    counts[tok] += 1
                }
            }
            for i in 0..<targetLogits.count {
                let emp = Double(counts[i]) / Double(trials)
                XCTAssertEqual(emp, expected[i], accuracy: 0.02, "draft=\(draft) token=\(i)")
            }
        }
    }

    func testRepetitionPenaltySpeculativeMatchesSerialAndLoopBreakerParity() throws {
        let e = try makeEngine()
        // Penalized greedy (T = 0, repetitionPenalty = 1.25): speculative MTP+PLD must be bit-identical to serial!
        var serial = GenerationOptions(maxTokens: 20, temperature: 0, useMTP: false, stopOnEOS: false,
                                       repetitionPenalty: 1.25, loopBreaker: true)
        serial.usePLD = false
        var spec = GenerationOptions(maxTokens: 20, temperature: 0, useMTP: true, stopOnEOS: false,
                                     repetitionPenalty: 1.25, loopBreaker: true)
        spec.adaptiveMTP = false
        let rSerial = try e.generateTokens(prompt: prompt, options: serial)
        let rSpec = try e.generateTokens(prompt: prompt, options: spec)
        XCTAssertEqual(rSpec.tokens, rSerial.tokens, "penalized greedy MTP must match serial bit-for-bit")
        XCTAssertGreaterThan(rSpec.telemetry.mtpRounds, 0)
    }

    func testEngineWithoutMTPAndTelemetry() throws {
        let e = try makeEngine(mtp: false)
        XCTAssertFalse(e.hasMTP)
        var events = 0
        var o = GenerationOptions(maxTokens: 6)
        o.stopOnEOS = false
        o.telemetryInterval = 2
        let r = try e.generateTokens(prompt: prompt, options: o) { ev in if case .telemetry = ev { events += 1 } }
        XCTAssertEqual(r.tokens.count, 6)
        XCTAssertGreaterThanOrEqual(events, 2)
        XCTAssertEqual(r.telemetry.promptTokens, prompt.count)
        XCTAssertGreaterThan(r.telemetry.gpuSeconds, 0)
        XCTAssertGreaterThan(r.telemetry.gpuAllocatedBytes, 0)
    }
}

/// End-to-end parity with the Python `chatporteur` reference on the real 95B oQ2e checkpoint. Opt-in (needs the
/// checkpoint and ~35 GB of unified memory): `CHATPORTEUR_REAL_MODEL_TESTS=1 lockf -k ~/.cache/chatporteur/gpu.lock swift test`.
final class RealCheckpointTests: XCTestCase {
    /// Greedy ids from Python `NemoChonkModel` (preset "exact", reasoning_effort "medium").
    static let pythonHi = [34, 1073, 2731, 14852, 1376, 3236, 1418, 4420, 4784, 32909, 4423, 23425, 1063, 25138, 149981, 1046,
                           1408, 3482, 14852, 41017, 1044, 12957, 1418, 25415, 1033, 4989, 2093, 1408, 5485, 2072, 13785, 15871]
    static let pythonMath = [34, 1073, 2731, 14852, 27970, 1046, 32909, 9953, 1032, 2984, 1042, 4476, 1354, 1032, 2984, 17888,
                             2295, 1043, 1051, 7198, 1049, 18385, 1043, 8113, 1061, 1049, 36723, 1046, 1677, 2130, 1061, 1049]

    func testGreedyTrajectoriesMatchPythonReference() throws {
        let env = ProcessInfo.processInfo.environment
        guard (env["CHATPORTEUR_REAL_MODEL_TESTS"] ?? env["MF_REAL_MODEL_TESTS"]) == "1",
              FileManager.default.fileExists(atPath: realModelDir + "/config.json") else {
            throw XCTSkip("set CHATPORTEUR_REAL_MODEL_TESTS=1 (needs \(realModelDir))")
        }
        let e = try MistralEngine.load(modelDirectory: realModelDir)
        let tok = try XCTUnwrap(e.tokenizer)
        for (text, ref) in [("hi", Self.pythonHi), ("What is 37 * 43 + 19?", Self.pythonMath)] {
            let ids = tok.encodeChat([.user(text)], reasoningEffort: .medium)
            let trace = try e.debugTrace(tokens: ids)
            XCTAssertTrue(trace.allSatisfy { $0.values.allSatisfy(\.isFinite) }, "\(text): finite activations")
            for mtp in [false, true] {
                var o = GenerationOptions(maxTokens: ref.count, reasoningEffort: .medium, useMTP: mtp)
                o.stopOnEOS = false
                let (out, t) = try e.generateTokens(prompt: ids, options: o)
                XCTAssertEqual(out, ref, "\(text) MTP=\(mtp)")
                if mtp {
                    XCTAssertGreaterThan(t.acceptanceRate, 0.3)
                    XCTAssertLessThan(t.acceptanceRate, 1.0)
                }
            }
        }
        var o = GenerationOptions(maxTokens: 200, reasoningEffort: .medium, useMTP: true)
        o.stopOnEOS = true
        let (out, _) = try e.generateTokens(prompt: tok.encodeChat([.user("What is 37 * 43 + 19?")], reasoningEffort: .medium),
                                            options: o)
        XCTAssertTrue(tok.decode(out).contains("1,610"), tok.decode(out))
    }
}
