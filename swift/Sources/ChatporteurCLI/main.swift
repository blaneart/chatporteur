import Foundation
import Metal
import ChatporteurCore

// chatporteur-swift: inspect / bench-kernels / test-tokenize / synthetic-generate

func fail(_ msg: String) -> Never {
    FileHandle.standardError.write(Data("error: \(msg)\n".utf8))
    exit(1)
}

func gb(_ b: Double) -> String { String(format: "%.3f GB", b / 1e9) }
func pad(_ s: String, _ n: Int) -> String { s.count >= n ? s : s + String(repeating: " ", count: n - s.count) }
func flagValues(_ args: [String], _ flag: String) -> [String] {
    var out: [String] = []
    var i = 0
    while i + 1 < args.count {
        if args[i] == flag { out.append(args[i + 1]); i += 2 } else { i += 1 }
    }
    return out
}

// MARK: - inspect

func inspect(_ dir: String) throws {
    let t0 = Date()
    let cfg = try MistralModelConfig.load(path: dir)
    let reader = try SafetensorsReader(path: dir)
    let parseMs = Date().timeIntervalSince(t0) * 1000
    print("== \(dir)")
    print("model_type=\(cfg.modelType) layers=\(cfg.numHiddenLayers) hidden=\(cfg.hiddenSize) vocab=\(cfg.vocabSize) "
          + "streams=\(cfg.numResidualStreams) eps=\(cfg.rmsNormEps)")
    print("GDP: heads=\(cfg.linearNumValueHeads) dk=\(cfg.linearKeyHeadDim) dv=\(cfg.linearValueHeadDim) "
          + "householder=\(cfg.linearNumHouseholder) conv=\(cfg.linearConvKernelDim) conv_dim=\(cfg.gdpConvDim)")
    print("MQA: q_heads=\(cfg.numAttentionHeads) kv_heads=\(cfg.numKeyValueHeads) head_dim=\(cfg.headDim) "
          + "DSA top-k=\(cfg.indexTopk.map(String.init) ?? "off") (\(cfg.indexNHeads)x\(cfg.indexHeadDim))")
    print("MoE: experts=\(cfg.nRoutedExperts) top-k=\(cfg.numExpertsPerTok) latent=\(cfg.moeLatentSize) "
          + "inter=\(cfg.moeIntermediateSize) shared=\(cfg.nSharedExperts) scale=\(cfg.routedScalingFactor) "
          + "scoring=\(cfg.scoringFunc) bias_space=\(cfg.routerBiasSpace)")
    if let m = cfg.mtp {
        print("MTP: layers=\(m.nLayers) depth=\(m.depth) norm=\(m.normStrategy) moe=\(m.isMoE) shortcut=\(m.shortcutMoE) "
              + "dsa_topk=\(m.dsaTopK.map(String.init) ?? "off")")
    }
    print("\nLayer anatomy (pattern \(cfg.hybridLayerPattern)):")
    var line = ""
    for s in cfg.layerSpecs {
        let mixer = s.isLinear ? "GDP" : (s.hasIndexer ? "MQA+DSA" : "MQA")
        let ffn = s.ffn == .moe ? "MoE" : (s.ffn == .dense ? "Dense" : "-")
        line += pad(String(format: "%2d:%@/%@", s.index, mixer, ffn), 18)
        if (s.index + 1) % 5 == 0 { print("  " + line); line = "" }
    }
    if !line.isEmpty { print("  " + line) }
    let specs = cfg.layerSpecs
    print("  totals: GDP=\(specs.filter(\.isLinear).count) MQA=\(specs.filter { !$0.isLinear }.count) "
          + "MoE=\(specs.filter(\.isMoE).count) Dense=\(specs.filter { $0.ffn == .dense }.count) "
          + "NoFFN=\(specs.filter { $0.ffn == .none }.count)")

    // Tensor accounting from the safetensors headers
    var text = 0, mtpB = 0, experts = 0, mtpExperts = 0, head = 0, emb = 0, dense = 0
    var nText = 0, nMTP = 0
    var dtypeBytes: [String: Int] = [:]
    for (name, t) in reader.tensors {
        dtypeBytes[t.dtype.rawValue, default: 0] += t.byteCount
        if name.hasPrefix("mtp.") {
            nMTP += 1; mtpB += t.byteCount
            if name.contains("switch_mlp") || name.contains(".mlp.experts.") { mtpExperts += t.byteCount }
            continue
        }
        nText += 1; text += t.byteCount
        if name.contains("switch_mlp") || name.contains(".mlp.experts.") { experts += t.byteCount }
        else if name.hasPrefix("lm_head") { head += t.byteCount }
        else if name.hasPrefix("model.embed_tokens") { emb += t.byteCount }
        else { dense += t.byteCount }
    }
    print("\nCheckpoint (\(reader.shards.count) shards, headers parsed+mmapped in \(String(format: "%.1f", parseMs)) ms):")
    print("  text tensors: \(nText)  \(gb(Double(text)))   (routed experts \(gb(Double(experts))), dense \(gb(Double(dense))), "
          + "embed \(gb(Double(emb))), lm_head \(gb(Double(head))))")
    print("  MTP tensors:  \(nMTP)  \(gb(Double(mtpB)))   (experts \(gb(Double(mtpExperts))))")
    let visionStatus = cfg.vision != nil && reader.hasVisionTensors ? " (Pixtral ready, streams on demand)" : ""
    print("  skipped vision tensors: \(reader.skippedTensorCount)  \(gb(Double(reader.skippedBytes)))\(visionStatus)")
    print("  dtypes: " + dtypeBytes.sorted { $0.value > $1.value }.map { "\($0.key)=\(gb(Double($0.value)))" }.joined(separator: " "))
    if let q = cfg.defaultQuant {
        let bitsHist = Dictionary(grouping: cfg.quantOverrides.values, by: \.bits).mapValues(\.count)
        print("  quantization: default \(q.bits)-bit \(q.mode) g\(q.groupSize); overrides: "
              + bitsHist.sorted { $0.key < $1.key }.map { "\($0.value)x\($0.key)-bit" }.joined(separator: ", "))
    }

    // Active bytes / token
    let frac = Double(cfg.numExpertsPerTok) / Double(cfg.nRoutedExperts)
    let measured = Double(dense) + Double(experts) * frac + Double(head)
    let est = cfg.estimateActiveBytesPerToken()
    print("\nActive weight traffic per decoded token:")
    print("  from headers: dense \(gb(Double(dense))) + routed \(gb(Double(experts) * frac)) + lm_head \(gb(Double(head))) = \(gb(measured))")
    print("  config estimate: dense \(gb(est.denseBytes)) + routed \(gb(est.routedBytes)) + lm_head \(gb(est.lmHeadBytes)) = \(gb(est.totalBytes))")
    print(String(format: "  M4 Pro roofline @273 GB/s: %.1f tok/s (single-token decode, no MTP)", 273e9 / measured))

    let tokPath = (dir as NSString).appendingPathComponent("tokenizer.json")
    if FileManager.default.fileExists(atPath: tokPath) {
        let t1 = Date()
        let tok = try TekkenTokenizer(tokenizerJSON: tokPath)
        print(String(format: "\nTokenizer: vocab=%d bos=%d eos=%d [THINK]=%@ [/THINK]=%@ (loaded in %.0f ms)",
                     tok.vocabSize, tok.bosTokenId, tok.eosTokenId, tok.thinkStartId.map(String.init) ?? "-",
                     tok.thinkEndId.map(String.init) ?? "-", Date().timeIntervalSince(t1) * 1000))
    }
}

// MARK: - bench-kernels

struct Bench {
    let ctx: MetalContext
    let iters: Int

    func rand(_ n: Int, _ seed: UInt64) throws -> MTLBuffer {
        let b = try ctx.makeBuffer(length: n * 4)
        var r = SplitMix64(seed: seed)
        let p = b.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0..<n { p[i] = UInt32(truncatingIfNeeded: r.next()) }
        return b
    }

    func floats(_ n: Int, amp: Float, _ seed: UInt64) throws -> MTLBuffer {
        let b = try ctx.makeBuffer(length: n * 4)
        var r = SplitMix64(seed: seed)
        let p = b.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<n { p[i] = r.symmetric(amp) }
        return b
    }

    func bf16(_ n: Int, amp: Float, center: Float = 0, _ seed: UInt64) throws -> MTLBuffer {
        let b = try ctx.makeBuffer(length: n * 2)
        var r = SplitMix64(seed: seed)
        let p = b.contents().assumingMemoryBound(to: UInt16.self)
        for i in 0..<n { p[i] = BF16.fromFloat(center + r.symmetric(amp)) }
        return b
    }

    /// Encode `iters` back-to-back dispatches; returns mean GPU ms per iteration (after a warm-up pass).
    /// Mean GPU ms per iteration: warm-up (GPU clocks ramp), then the best of 3 timed batches.
    func time(_ body: (KernelEncoder, Int) throws -> Void) throws -> Double {
        _ = try ctx.run { e in for i in 0..<iters { try body(e, i) } }
        var best = Double.infinity
        for _ in 0..<3 { best = min(best, try ctx.run { e in for i in 0..<iters { try body(e, i) } }) }
        return best * 1000 / Double(iters)
    }

    func report(_ name: String, _ ms: Double, bytes: Double, note: String = "") {
        let gbps = bytes / (ms / 1000) / 1e9
        print(pad(name, 34) + String(format: "%9.4f ms   %8.1f GB/s   %@", ms, gbps, note))
    }
}

func benchKernels(iters: Int, fastMoE: Bool = true, fastDraftHead: Bool = true) throws {
    let ctx = try MetalContext()
    let b = Bench(ctx: ctx, iters: iters)
    print("Device: \(ctx.device.name)  maxBuffer=\(gb(Double(ctx.device.maxBufferLength)))  iters=\(iters)")
    print(pad("kernel", 34) + "      time        eff. BW")

    // wide_read2_rms: 1 x 3 x 3072
    do {
        let D = 3072, S = 3
        let st = try b.floats(S * D, amp: 1, 1), rl1 = try b.floats(S, amp: 1, 2), rl2 = try b.floats(S, amp: 1, 3)
        let w1 = try b.floats(D, amp: 1, 4), w2 = try b.floats(D, amp: 1, 5)
        let o1 = try ctx.makeBuffer(length: D * 4), o2 = try ctx.makeBuffer(length: D * 4)
        let ms = try b.time { e, _ in
            try e.wideRead2RMS(streams: BufferRef(st), readLogit1: BufferRef(rl1), weight1: BufferRef(w1), readLogit2: BufferRef(rl2),
                               weight2: BufferRef(w2), out1: BufferRef(o1), out2: BufferRef(o2), rows: 1, streamsCount: S, dim: D, eps: 1e-5)
        }
        b.report("wide_read2_rms 1x3x3072", ms, bytes: Double((S * D + 2 * D + 2 * D) * 4))
    }
    // router 512 top-10 (gate projection + fused top-k)
    do {
        let E = 512, D = 3072
        let x = try b.floats(D, amp: 1, 6), gate = try b.bf16(E * D, amp: 0.03, 7), bias = try b.floats(E, amp: 0.05, 8)
        let logits = try ctx.makeBuffer(length: E * 4), ids = try ctx.makeBuffer(length: 64 * 4), w = try ctx.makeBuffer(length: 64 * 4)
        let msR = try b.time { e, _ in
            try e.routerTopK(logits: BufferRef(logits), bias: BufferRef(bias), outIds: BufferRef(ids), outWeights: BufferRef(w),
                             rows: 1, numExperts: E, topK: 10, scale: 3.16, sigmoid: true, biasOnLogits: false, normTopK: true)
        }
        b.report("router_512_top10 (fused top-k)", msR, bytes: Double(E * 8))
        let msG = try b.time { e, _ in
            try e.denseBF16(x: BufferRef(x), weight: BufferRef(gate), out: BufferRef(logits), rows: 1, inDim: D, outDim: E)
            try e.routerTopK(logits: BufferRef(logits), bias: BufferRef(bias), outIds: BufferRef(ids), outWeights: BufferRef(w),
                             rows: 1, numExperts: E, topK: 10, scale: 3.16, sigmoid: true, biasOnLogits: false, normTopK: true)
        }
        b.report("router_512_top10 + bf16 gate", msG, bytes: Double(E * D * 2))
    }
    // affine2 MoE: 512 experts, latent 768 -> 4096 -> 768, top-10 (random experts every iteration)
    do {
        let E = 512, L = 768, I = 4096, K = 10
        let w1 = try b.rand(E * I * L / 16, 9), s1 = try b.bf16(E * I * L / 64, amp: 0.01, center: 0.02, 10)
        let b1 = try b.bf16(E * I * L / 64, amp: 0.01, 11)
        let w2 = try b.rand(E * L * I / 16, 12), s2 = try b.bf16(E * L * I / 64, amp: 0.01, center: 0.02, 13)
        let b2 = try b.bf16(E * L * I / 64, amp: 0.01, 14)
        let x = try b.floats(L, amp: 1, 15), h = try ctx.makeBuffer(length: K * I * 4), o = try ctx.makeBuffer(length: L * 4)
        let idx = try ctx.makeBuffer(length: iters * K * 4 + 64), sc = try ctx.makeBuffer(length: K * 4)
        var r = SplitMix64(seed: 99)
        let ip = idx.contents().assumingMemoryBound(to: Int32.self)
        for i in 0..<(iters * K) { ip[i] = Int32(r.next() % UInt64(E)) }
        let sp = sc.contents().assumingMemoryBound(to: Float.self)
        for k in 0..<K { sp[k] = 0.1 }
        let perExpert = Double(I * L / 4 + 2 * (I * L / 64) * 2) * 2
        let ms = try b.time { e, i in
            let ir = BufferRef(idx, offset: (i % iters) * K * 4)
            try e.affine2ReLU2W1(x: BufferRef(x), weight: BufferRef(w1), scales: BufferRef(s1), biases: BufferRef(b1), indices: ir,
                                 scores: BufferRef(sc), out: BufferRef(h), inDim: L, outDim: I, topK: K, nTok: 1, limit: 16,
                                 wStride: I * L / 16, sStride: I * L / 64)
            try e.affine2W2WeightedSum(h: BufferRef(h), weight: BufferRef(w2), scales: BufferRef(s2), biases: BufferRef(b2), indices: ir,
                                       scores: BufferRef(sc), out: BufferRef(o), inDim: I, outDim: L, topK: K, nTok: 1,
                                       wStride: L * I / 16, sStride: L * I / 64)
        }
        b.report("affine2_moe W1+W2 top-10 (768/4096)", ms, bytes: perExpert * Double(K), note: "random experts/iter")
        if fastMoE {
            // fast path at T=1: identity units (no grouping dispatch) + fused weighted-sum/RMSNorm epilogue
            if let v = ProcessInfo.processInfo.environment["CHATPORTEUR_MOE_W1_RPH"].flatMap(Int.init) { KernelEncoder.moeW1RowsPerHalf = v }
            if let v = ProcessInfo.processInfo.environment["CHATPORTEUR_MOE_W2_R"].flatMap(Int.init) { KernelEncoder.moeW2RowsPerSG = v }
            print("    (fast MoE tunables: W1 rows/half=\(KernelEncoder.moeW1RowsPerHalf), W2 rows/SG=\(KernelEncoder.moeW2RowsPerSG))")
            let part = try ctx.makeBuffer(length: 32 * K * L * 4), raw = try ctx.makeBuffer(length: 32 * L * 4)
            let nw = try b.floats(L, amp: 1, 16), no = try ctx.makeBuffer(length: 32 * L * 4)
            let msF = try b.time { e, i in
                let ir = BufferRef(idx, offset: (i % iters) * K * 4)
                try e.affine2W1Fast(x: BufferRef(x), weight: BufferRef(w1), scales: BufferRef(s1), biases: BufferRef(b1), indices: ir,
                                    scores: BufferRef(sc), out: BufferRef(h), inDim: L, outDim: I, topK: K, nTok: 1, limit: 16,
                                    wStride: I * L / 16, sStride: I * L / 64, table: nil)
                try e.affine2W2Fast(h: BufferRef(h), weight: BufferRef(w2), scales: BufferRef(s2), biases: BufferRef(b2), indices: ir,
                                    scores: BufferRef(sc), part: BufferRef(part), inDim: I, outDim: L, topK: K, nTok: 1,
                                    wStride: L * I / 16, sStride: L * I / 64, table: nil)
                try e.moeWSumRMSNorm(part: BufferRef(part), scores: BufferRef(sc), weight: BufferRef(nw), raw: BufferRef(raw),
                                     out: BufferRef(no), rows: 1, dim: L, topK: K, eps: 1e-5)
            }
            b.report("affine2_moe FAST W1+W2 top-10 T=1", msF, bytes: perExpert * Double(K), note: String(format: "%.2fx", ms / msF))
            // parity on one fixed draw (W1 and W2 within FP32 rounding of the original kernels)
            let ir0 = BufferRef(idx)
            let hRef = try ctx.makeBuffer(length: K * I * 4), oRef = try ctx.makeBuffer(length: L * 4)
            try ctx.run { e in
                try e.affine2ReLU2W1(x: BufferRef(x), weight: BufferRef(w1), scales: BufferRef(s1), biases: BufferRef(b1), indices: ir0,
                                     scores: BufferRef(sc), out: BufferRef(hRef), inDim: L, outDim: I, topK: K, nTok: 1, limit: 16,
                                     wStride: I * L / 16, sStride: I * L / 64)
                try e.affine2W2WeightedSum(h: BufferRef(hRef), weight: BufferRef(w2), scales: BufferRef(s2), biases: BufferRef(b2),
                                           indices: ir0, scores: BufferRef(sc), out: BufferRef(oRef), inDim: I, outDim: L, topK: K,
                                           nTok: 1, wStride: L * I / 16, sStride: L * I / 64)
                try e.affine2W1Fast(x: BufferRef(x), weight: BufferRef(w1), scales: BufferRef(s1), biases: BufferRef(b1), indices: ir0,
                                    scores: BufferRef(sc), out: BufferRef(h), inDim: L, outDim: I, topK: K, nTok: 1, limit: 16,
                                    wStride: I * L / 16, sStride: I * L / 64, table: nil)
                try e.affine2W2Fast(h: BufferRef(h), weight: BufferRef(w2), scales: BufferRef(s2), biases: BufferRef(b2), indices: ir0,
                                    scores: BufferRef(sc), part: BufferRef(part), inDim: I, outDim: L, topK: K, nTok: 1,
                                    wStride: L * I / 16, sStride: L * I / 64, table: nil)
                try e.moeWSumRMSNorm(part: BufferRef(part), scores: BufferRef(sc), weight: BufferRef(nw), raw: BufferRef(raw),
                                     out: BufferRef(no), rows: 1, dim: L, topK: K, eps: 1e-5)
            }
            let ph = h.contents().assumingMemoryBound(to: Float.self), pr = hRef.contents().assumingMemoryBound(to: Float.self)
            // W1: fast and original kernels reduce the 768-long dot products in a different FP32 order, so compare
            // element-wise with the same tolerance as the unit tests (rtol 1e-5, atol 1e-6) — and report bit-exact count.
            var w1Bits = 0, w1Bad = 0
            var w1Max: Float = 0, w1Diff: Float = 0
            for j in 0..<(K * I) {
                if ph[j].bitPattern == pr[j].bitPattern { w1Bits += 1 }
                let d = abs(ph[j] - pr[j])
                w1Max = max(w1Max, abs(pr[j])); w1Diff = max(w1Diff, d)
                if !(d <= 1e-6 + 1e-5 * abs(pr[j])) { w1Bad += 1 }
            }
            let po = raw.contents().assumingMemoryBound(to: Float.self), pq = oRef.contents().assumingMemoryBound(to: Float.self)
            var rel: Float = 0
            var mx: Float = 0
            for c in 0..<L { mx = max(mx, abs(pq[c])); rel = max(rel, abs(po[c] - pq[c])) }
            print("    parity vs original: W1 \(w1Bad == 0 ? "OK" : "MISMATCH") (\(w1Bad) out of tol, \(w1Bits)/\(K * I) bit-exact, "
                  + String(format: "max|diff|/max|h| = %.2e", w1Diff / max(w1Max, 1e-30))
                  + "), W2 max|diff|/max|y| = " + String(format: "%.2e", rel / max(mx, 1e-30)))
            // T=4 / T=16 verify blocks with realistic expert sharing (MTP tokens reuse ~50% of experts)
            for T in [4, 16] {
                let n = T * K
                let gi = try ctx.makeBuffer(length: n * 4), gs = try ctx.makeBuffer(length: n * 4)
                let gp = gi.contents().assumingMemoryBound(to: Int32.self), gsp = gs.contents().assumingMemoryBound(to: Float.self)
                var rr = SplitMix64(seed: UInt64(T))
                let pool = (0..<(K * 2)).map { _ in Int32(rr.next() % UInt64(E)) }
                for t in 0..<T {
                    var used = Set<Int32>()
                    var k = 0
                    while k < K {
                        let cand = rr.uniform() < 0.5 ? pool[Int(rr.next() % UInt64(pool.count))] : Int32(rr.next() % UInt64(E))
                        if used.insert(cand).inserted { gp[t * K + k] = cand; gsp[t * K + k] = 0.1; k += 1 }
                    }
                }
                let unique = Set((0..<n).map { gp[$0] }).count
                let xs = try b.floats(T * L, amp: 1, 17), hs = try ctx.makeBuffer(length: n * I * 4), os = try ctx.makeBuffer(length: T * L * 4)
                let tb = try ctx.makeBuffer(length: MoEGroupTable.byteCount(maxSlots: n, maxTok: T))
                let table = MoEGroupTable.carve(tb, maxSlots: n, maxTok: T)
                let msO = try b.time { e, _ in
                    try e.affine2ReLU2W1(x: BufferRef(xs), weight: BufferRef(w1), scales: BufferRef(s1), biases: BufferRef(b1),
                                         indices: BufferRef(gi), scores: BufferRef(gs), out: BufferRef(hs), inDim: L, outDim: I, topK: K,
                                         nTok: T, limit: 16, wStride: I * L / 16, sStride: I * L / 64)
                    try e.affine2W2WeightedSum(h: BufferRef(hs), weight: BufferRef(w2), scales: BufferRef(s2), biases: BufferRef(b2),
                                               indices: BufferRef(gi), scores: BufferRef(gs), out: BufferRef(os), inDim: I, outDim: L,
                                               topK: K, nTok: T, wStride: L * I / 16, sStride: L * I / 64)
                }
                let msG = try b.time { e, _ in
                    try e.moeExpertGroup(indices: BufferRef(gi), scores: BufferRef(gs), table: table, nSlots: n, nTok: T)
                    try e.affine2W1Fast(x: BufferRef(xs), weight: BufferRef(w1), scales: BufferRef(s1), biases: BufferRef(b1),
                                        indices: BufferRef(gi), scores: BufferRef(gs), out: BufferRef(hs), inDim: L, outDim: I, topK: K,
                                        nTok: T, limit: 16, wStride: I * L / 16, sStride: I * L / 64, table: table)
                    try e.affine2W2Fast(h: BufferRef(hs), weight: BufferRef(w2), scales: BufferRef(s2), biases: BufferRef(b2),
                                        indices: BufferRef(gi), scores: BufferRef(gs), part: BufferRef(part), inDim: I, outDim: L,
                                        topK: K, nTok: T, wStride: L * I / 16, sStride: L * I / 64, table: table)
                    try e.moeWSumRMSNorm(part: BufferRef(part), scores: BufferRef(gs), weight: BufferRef(nw), raw: BufferRef(raw),
                                         out: BufferRef(no), rows: T, dim: L, topK: K, eps: 1e-5)
                }
                b.report("affine2_moe orig   T=\(T) (\(unique) uniq)", msO, bytes: perExpert * Double(unique), note: "unique-expert bytes")
                b.report("affine2_moe FAST   T=\(T) grouped", msG, bytes: perExpert * Double(unique),
                         note: String(format: "%.2fx", msO / msG))
            }
        }
    }
    // lm_head chains (262144 x 3072) q4/q6/q8, M=1 and M=4
    for bits in [4, 6, 8] {
        let V = 262_144, D = 3072
        let w = try b.rand(V * D * bits / 32, UInt64(20 + bits)), s = try b.bf16(V * D / 64, amp: 0.002, center: 0.004, 30)
        let bi = try b.bf16(V * D / 64, amp: 0.002, 31)
        let x = try b.floats(8 * D, amp: 1, 32)
        let parts = KernelEncoder.lmHeadPartitions(vocab: V, bits: bits, m: 2, passes: 16) * 8 + 4096
        let pm = try ctx.makeBuffer(length: parts * 4), pi = try ctx.makeBuffer(length: parts * 4), ps = try ctx.makeBuffer(length: parts * 4)
        let oi = try ctx.makeBuffer(length: 64), op = try ctx.makeBuffer(length: 64)
        let bytes = Double(V * D * bits / 8 + 2 * V * (D / 64) * 2)
        for m in (bits == 8 ? [1, 2, 4, 8] : [1, 4]) {
            let ms = try b.time { e, _ in
                let n = try e.lmHeadStage1(bits: bits, x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                           partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m, inDim: D,
                                           vocab: V, passes: 16, computeProb: true)
                try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                   outProb: BufferRef(op), rows: m, nParts: n, computeProb: true)
            }
            b.report("lm_head_chain_q\(bits) M=\(m) (262144x3072)", ms, bytes: bytes, note: "argmax+prob")
            if bits == 8 && m > 1 && fastMoE {
                let msF = try b.time { e, _ in
                    let n = try e.lmHeadStage1FastQ8(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                     partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m,
                                                     inDim: D, vocab: V, passes: 16, computeProb: true)
                    try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                       outProb: BufferRef(op), rows: m, nParts: n, computeProb: true)
                }
                b.report("lm_head_chain_q8 FAST M=\(m) (4 rows/SG)", msF, bytes: bytes, note: String(format: "%.2fx", ms / msF))
            }
        }
        guard bits == 8, fastDraftHead else { continue }
        // Fast draft-only head built from this 8-bit head: Option A (2/4-bit shortlist + exact 8-bit rescoring)
        // and Option B (4-bit shadow, full argmax).
        for sbits in [2, 4] {
            let sw = try ctx.makeBuffer(length: V * D * sbits / 8), ss = try ctx.makeBuffer(length: V * (D / 64) * 2)
            let sb = try ctx.makeBuffer(length: V * (D / 64) * 2)
            let t0 = Date()
            let gpuMs = try ctx.run { e in
                try e.lmHeadRequant(srcWeight: BufferRef(w), srcScales: BufferRef(s), srcBiases: BufferRef(bi), dstWeight: BufferRef(sw),
                                    dstScales: BufferRef(ss), dstBiases: BufferRef(sb), rows: V, inDim: D, bits: sbits, iters: 3)
            } * 1000
            let mb = Double(sw.length + ss.length + sb.length) / 1e6
            print(String(format: "  build q%d draft shadow: %.1f ms wall (%.1f ms GPU), %.0f MB", sbits, Date().timeIntervalSince(t0) * 1000,
                         gpuMs, mb))
            let shadowBytes = Double(sw.length + ss.length + sb.length)
            for (passes, cands) in sbits == 2 ? [(16, 2), (16, 4), (8, 2)] : [(32, 2), (16, 2)] {
                let rowsTG = KernelEncoder.shortlistRowsPerTG(bits: sbits, passes: passes)
                let cand = try ctx.makeBuffer(length: (V / rowsTG + 1) * cands * 4)
                let ms = try b.time { e, _ in
                    let nc = try e.lmHeadShortlist(bits: sbits, x: BufferRef(x), weight: BufferRef(sw), scales: BufferRef(ss),
                                                   biases: BufferRef(sb), cand: BufferRef(cand), inDim: D, vocab: V, passes: passes,
                                                   cands: cands)
                    let n = try e.lmHeadRescore(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                cand: BufferRef(cand), partMax: BufferRef(pm), partIdx: BufferRef(pi),
                                                partSum: BufferRef(ps), inDim: D, nCand: nc, perTG: 16, computeProb: true)
                    try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                       outProb: BufferRef(op), rows: 1, nParts: n, computeProb: true)
                }
                b.report("draft A: q\(sbits) shortlist P\(passes) C\(cands)+q8", ms, bytes: shadowBytes,
                         note: String(format: "%d cands", V / rowsTG * cands))
            }
            if sbits == 4 {
                let ms = try b.time { e, _ in
                    let n = try e.lmHeadStage1(bits: 4, x: BufferRef(x), weight: BufferRef(sw), scales: BufferRef(ss), biases: BufferRef(sb),
                                               partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: 1, inDim: D,
                                               vocab: V, passes: 16, computeProb: true)
                    try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                       outProb: BufferRef(op), rows: 1, nParts: n, computeProb: true)
                }
                b.report("draft B: q4 shadow full argmax", ms, bytes: shadowBytes)
            }
        }
    }
    // dense QMV q8: wqkv_gate 18432 x 3072
    do {
        let O = 18432, D = 3072
        let w = try b.rand(O * D / 4, 40), s = try b.bf16(O * D / 64, amp: 0.002, center: 0.004, 41), bi = try b.bf16(O * D / 64, amp: 0.002, 42)
        let x = try b.floats(8 * D, amp: 1, 43), o = try ctx.makeBuffer(length: 8 * O * 4)
        for m in [1, 2, 4, 8] {
            let ms = try b.time { e, _ in
                try e.affineQMV(bits: 8, x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi), out: BufferRef(o),
                                rows: m, inDim: D, outDim: O)
            }
            b.report("affine_qmv_q8 18432x3072 M=\(m)", ms, bytes: Double(O * D + 2 * O * (D / 64) * 2))
            if m > 1 && fastMoE {
                let msF = try b.time { e, _ in
                    try e.affineQMV(bits: 8, x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                    out: BufferRef(o), rows: m, inDim: D, outDim: O, fast: true)
                }
                b.report("affine_qmv_q8 FAST M=\(m)", msF, bytes: Double(O * D + 2 * O * (D / 64) * 2),
                         note: String(format: "%.2fx", ms / msF))
            }
        }
    }
    // GDP Householder-3 recurrence T=1 (24 heads, dk 128, dv 64)
    do {
        let HV = 24, DK = 128, DV = 64, H = 3
        let qDim = HV * DK, kDim = HV * H * DK, vDim = HV * H * DV, C = qDim + kDim + vDim, DB = HV * (1 + H)
        let qkv = try b.floats(C, amp: 1, 50), db = try b.floats(DB, amp: 1, 51), al = try b.floats(HV, amp: 0.5, 52)
        let dtb = try b.floats(HV, amp: 0.5, 53), st = try b.floats(HV * DV * DK, amp: 0.1, 54), y = try ctx.makeBuffer(length: HV * DV * 4)
        let p = GDPParams(seqLen: 1, nHeads: UInt32(HV), dv: UInt32(DV), hSteps: UInt32(H), qkvStride: UInt32(C), qOff: 0,
                          kOff: UInt32(qDim), vOff: UInt32(qDim + kDim), dbStride: UInt32(DB), yStride: UInt32(HV * DV),
                          storeHistory: 0, hasLowerBound: 0, lowerBound: 0)
        let ms = try b.time { e, _ in
            try e.gdpRecurrence(qkv: BufferRef(qkv), decayBeta: BufferRef(db), aLog: BufferRef(al), dtBias: BufferRef(dtb),
                                state: BufferRef(st), y: BufferRef(y), history: nil, params: p, dk: DK)
        }
        b.report("gdp_householder3_t1 (24x64x128)", ms, bytes: Double(2 * HV * DV * DK * 4 + C * 4), note: "state R+W")
        let conv = try b.floats(C * 4, amp: 0.5, 55), cs = try b.floats(3 * C, amp: 0.5, 56), co = try ctx.makeBuffer(length: C * 4)
        let ms2 = try b.time { e, _ in
            try e.gdpConv1dSiLU(convState: BufferRef(cs), x: BufferRef(qkv), weight: BufferRef(conv), out: BufferRef(co),
                                channels: C, seqLen: 1, kernelSize: 4, xStride: C, outStride: C)
        }
        b.report("gdp_conv1d_silu (16896 ch, K=4)", ms2, bytes: Double(C * 4 * 4 + 2 * 3 * C * 4 + 2 * C * 4))
    }
    // Sparse MQA SDPA: 16 heads x 256, kv 8192, top-2048 selected
    do {
        let Hh = 16, HD = 256, KV = 8192, NS = 2048
        let q = try b.floats(Hh * HD, amp: 1, 60), kc = try b.floats(KV * HD, amp: 1, 61), vc = try b.floats(KV * HD, amp: 1, 62)
        let sel = try ctx.makeBuffer(length: NS * 4), o = try ctx.makeBuffer(length: Hh * HD * 4)
        let sp = sel.contents().assumingMemoryBound(to: Int32.self)
        for j in 0..<NS { sp[j] = Int32(j * (KV / NS)) }
        let ms = try b.time { e, _ in
            try e.mqaSDPA(q: BufferRef(q), keys: BufferRef(kc), values: BufferRef(vc), selected: BufferRef(sel), out: BufferRef(o),
                          params: SDPAParams(nHeads: UInt32(Hh), headDim: UInt32(HD), kvLen: UInt32(KV), qLen: 1, nSel: UInt32(NS),
                                             scale: 1 / 16, qStride: UInt32(Hh * HD), outStride: UInt32(Hh * HD), kvStride: UInt32(HD)))
        }
        b.report("mqa_sparse_sdpa 16x256 top-2048/8k", ms, bytes: Double(2 * NS * HD * 4))
    }
    // DSA indexer_scores: H=4 (Nano) & H=8 (Flash), D=128, kvLen=8192/32768/60000, T=1/4/8
    do {
        let D = 128
        for H in [4, 8] {
            for kvLen in [8192, 32768, 60000] {
                let kc = try b.floats(kvLen * D, amp: 1, UInt64(70 + H))
                let q = try b.floats(8 * H * D, amp: 1, UInt64(80 + H))
                let w = try b.floats(8 * H, amp: 1, UInt64(90 + H))
                let out = try ctx.makeBuffer(length: 8 * kvLen * 4)
                for T in [1, 4, 8] {
                    let p = IndexerParams(nHeads: UInt32(H), headDim: UInt32(D), kvLen: UInt32(kvLen), qLen: UInt32(T),
                                          kvStride: UInt32(D), qStride: UInt32(H * D), wStride: UInt32(H),
                                          wScale: 1 / (Float(D).squareRoot() * Float(H).squareRoot()), treeSplit: 0)
                    let bytes = Double(kvLen * D * 4 + T * H * D * 4 + T * H * 4 + T * kvLen * 4)
                    let msU = try b.time { e, _ in
                        try e.indexerScores(q: BufferRef(q), keys: BufferRef(kc), weights: BufferRef(w), out: BufferRef(out), params: p)
                    }
                    let msT = try b.time { e, _ in
                        try e.indexerScoresTiled(q: BufferRef(q), keys: BufferRef(kc), weights: BufferRef(w), out: BufferRef(out), params: p)
                    }
                    var note = String(format: "tiled %.4f ms (%.2fx)", msT, msU / msT)
                    if T < 8 {
                        let msS = try b.time { e, _ in
                            try e.indexerScoresSmallT(q: BufferRef(q), keys: BufferRef(kc), weights: BufferRef(w), out: BufferRef(out), params: p)
                        }
                        let gbpsS = bytes / (msS / 1000) / 1e9
                        note += String(format: " | small_t %.4f ms %.1f GB/s (%.2fx)", msS, gbpsS, msU / msS)
                    }
                    b.report("idx_scores H\(H) K\(kvLen) T\(T)", msU, bytes: bytes, note: note)
                }
            }
        }
    }
}

func benchFlash(iters: Int) throws {
    let ctx = try MetalContext()
    let b = Bench(ctx: ctx, iters: iters)
    print("== Flash 422B Kernel Microbench on \(ctx.device.name) (iters=\(iters))")
    print(pad("kernel", 38) + "      time        eff. BW")

    // 1. Dense 4-bit projections (Flash's entire 7.76 GB dense trunk is 4-bit!)
    let denseShapes: [(String, Int, Int, Int)] = [
        ("gdp.wqkv_gate q4 (40x)", 33280, 5632, 40),
        ("gdp.o_proj    q4 (40x)",  5632, 2560, 40),
        ("shared.w1     q4 (36x)",  7168, 5632, 36),
        ("shared.w2     q4 (36x)",  5632, 7168, 36),
        ("mqa.qkv_proj  q4 (12x)",  8704, 5632, 12),
        ("mqa.o_proj    q4 (12x)",  5632, 8192, 12),
        ("dense.w1      q4 ( 4x)", 22528, 5632,  4),
        ("dense.w2      q4 ( 4x)",  5632, 22528, 4),
    ]
    var denseTotals: [Int: Double] = [:]
    var denseFastTotals: [Int: Double] = [:]
    var denseHalfTotals: [Int: Double] = [:]
    var denseSGTotals: [Int: Double] = [:]
    for (name, O, D, mult) in denseShapes {
        let w = try b.rand(O * D / 8, 100), s = try b.bf16(O * D / 64, amp: 0.01, center: 0.02, 101)
        let bi = try b.bf16(O * D / 64, amp: 0.01, 102)
        let x = try b.floats(8 * D, amp: 1, 103), o = try ctx.makeBuffer(length: 8 * O * 4)
        let bytes = Double(O * D / 2 + 2 * O * (D / 64) * 2)
        for m in [1, 4, 6, 8] {
            let ms = try b.time { e, _ in
                try e.affineQMV(bits: 4, x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                out: BufferRef(o), rows: m, inDim: D, outDim: O, fast: false)
            }
            let msF = try b.time { e, _ in
                try e.affineQMV(bits: 4, x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                out: BufferRef(o), rows: m, inDim: D, outDim: O, fast: true)
            }
            let msH = m <= 6 ? try b.time { e, _ in
                try e.affineQMV(bits: 4, x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                out: BufferRef(o), rows: m, inDim: D, outDim: O, fast: true, halfQ4: true)
            } : msF
            let msSG = try b.time { e, _ in
                try e.affineQMMQ4M8(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                    out: BufferRef(o), rows: m, inDim: D, outDim: O)
            }
            denseTotals[m, default: 0] += ms * Double(mult)
            denseFastTotals[m, default: 0] += msF * Double(mult)
            denseHalfTotals[m, default: 0] += msH * Double(mult)
            denseSGTotals[m, default: 0] += msSG * Double(mult)
            if name.hasPrefix("gdp.wqkv_gate") && m == 4 {
                let oRef = try ctx.makeBuffer(length: 8 * O * 4)
                try ctx.run { e in
                    try e.affineQMV(bits: 4, x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                    out: BufferRef(oRef), rows: m, inDim: D, outDim: O, fast: true)
                    try e.affineQMMQ4M8(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                        out: BufferRef(o), rows: m, inDim: D, outDim: O)
                }
                let pR = oRef.contents().assumingMemoryBound(to: Float.self), pT = o.contents().assumingMemoryBound(to: Float.self)
                var maxAbs: Float = 0, maxMag: Float = 1e-6
                for idx in 0..<(m * O) { maxAbs = max(maxAbs, abs(pR[idx] - pT[idx])); maxMag = max(maxMag, abs(pR[idx])) }
                print(String(format: "  [parity] SG-M8 vs QMV4F M=4: maxAbs=%.5f rel=%.5f", maxAbs, maxAbs / maxMag))
            }
            if name.hasPrefix("gdp.wqkv_gate") || name.hasPrefix("shared.w1") {
                b.report("\(name) QMV4H M=\(m)", msH, bytes: bytes,
                         note: String(format: "vs4F %.2fx | SG-M8 %.3fms", msF / msH, msSG))
            }
        }
    }
    print(String(format: "  --> Dense-q4 trunk ORIG:   M=1 %.1f | M=4 %.1f | M=6 %.1f | M=8 %.1f ms",
                 denseTotals[1] ?? 0, denseTotals[4] ?? 0, denseTotals[6] ?? 0, denseTotals[8] ?? 0))
    print(String(format: "  --> Dense-q4 trunk QMV4F:  M=1 %.1f | M=4 %.1f | M=6 %.1f | M=8 %.1f ms",
                 denseFastTotals[1] ?? 0, denseFastTotals[4] ?? 0, denseFastTotals[6] ?? 0, denseFastTotals[8] ?? 0))
    print(String(format: "  --> Dense-q4 trunk QMV4H:  M=1 %.1f | M=4 %.1f | M=6 %.1f | M=8 %.1f ms",
                 denseHalfTotals[1] ?? 0, denseHalfTotals[4] ?? 0, denseHalfTotals[6] ?? 0, denseHalfTotals[8] ?? 0))
    print(String(format: "  --> Dense-q4 trunk SG-M8:  M=1 %.1f | M=4 %.1f | M=6 %.1f | M=8 %.1f ms",
                 denseSGTotals[1] ?? 0, denseSGTotals[4] ?? 0, denseSGTotals[6] ?? 0, denseSGTotals[8] ?? 0))

    // 1b. Runtime Q2H & Q3H shadow microbench on gdp.wqkv_gate (30720x5632 x40) & shared.w1 (7168x5632 x36)
    for (name, O, D, mult) in [("gdp.wqkv_gate", 30720, 5632, 40), ("shared.w1", 7168, 5632, 36)] {
        let w4 = try b.rand(O * D / 8, 150), s4 = try b.bf16(O * D / 64, amp: 0.01, center: 0.02, 151)
        let bi4 = try b.bf16(O * D / 64, amp: 0.01, 152)
        let x = try b.floats(4 * D, amp: 1, 153), o = try ctx.makeBuffer(length: 4 * O * 4)
        let w2 = try ctx.makeBuffer(length: O * D * 2 / 8), s2 = try ctx.makeBuffer(length: O * (D / 64) * 2), b2 = try ctx.makeBuffer(length: O * (D / 64) * 2)
        _ = try ctx.run { e in
            try e.lmHeadRequant(srcWeight: BufferRef(w4), srcScales: BufferRef(s4), srcBiases: BufferRef(bi4),
                                dstWeight: BufferRef(w2), dstScales: BufferRef(s2), dstBiases: BufferRef(b2),
                                rows: O, inDim: D, bits: 2, iters: 3, srcBits: 4)
        }
        let ms2 = try b.time { e, _ in
            try e.affineQMV(bits: 2, x: BufferRef(x), weight: BufferRef(w2), scales: BufferRef(s2), biases: BufferRef(b2),
                            out: BufferRef(o), rows: 4, inDim: D, outDim: O)
        }
        b.report("\(name) QMV2H M=4 (x\(mult))", ms2, bytes: Double(w2.length + s2.length + b2.length),
                 note: String(format: "x%d=%.1fms", mult, ms2 * Double(mult)))
    }

    // 2. oQh2 MoE (1536 -> 7168 -> 1536, K=10, 64 slab slots)
    do {
        let E = 64, L = 1536, I = 7168, K = 10
        let w1 = try b.rand(E * I * L / 16, 200), r1 = try b.bf16(E * I, amp: 0.02, center: 0.03, 201)
        let w2 = try b.rand(E * L * I / 16, 202), r2 = try b.bf16(E * L, amp: 0.02, center: 0.03, 203)
        let sg1 = try b.bf16(L, amp: 1, 204), sg2 = try b.bf16(I, amp: 1, 205)
        let x = try b.floats(8 * L, amp: 1, 206), xr = try ctx.makeBuffer(length: 8 * L * 4)
        let h = try ctx.makeBuffer(length: 8 * K * I * 4), part = try ctx.makeBuffer(length: 8 * K * L * 4)
        let raw = try ctx.makeBuffer(length: 8 * L * 4), out = try ctx.makeBuffer(length: 8 * L * 4)
        let nw = try b.floats(L, amp: 1, 207)
        let perExpert = Double(I * L / 4 * 2 + (I + L) * 2)
        for T in [1, 4, 6] {
            let n = T * K
            let idx = try ctx.makeBuffer(length: n * 4), sc = try ctx.makeBuffer(length: n * 4)
            let ip = idx.contents().assumingMemoryBound(to: Int32.self), sp = sc.contents().assumingMemoryBound(to: Float.self)
            var rr = SplitMix64(seed: UInt64(300 + T))
            let pool = (0..<16).map { Int32($0) }
            for t in 0..<T {
                var used = Set<Int32>(); var k = 0
                while k < K {
                    let c = rr.uniform() < 0.65 ? pool[Int(rr.next() % UInt64(pool.count))] : Int32(rr.next() % UInt64(E))
                    if used.insert(c).inserted { ip[t * K + k] = c; sp[t * K + k] = 0.1; k += 1 }
                }
            }
            let uniq = Set((0..<n).map { ip[$0] }).count
            let tb = try ctx.makeBuffer(length: MoEGroupTable.byteCount(maxSlots: n, maxTok: T))
            let table = T > 1 ? MoEGroupTable.carve(tb, maxSlots: n, maxTok: T) : nil
            let ms = try b.time { e, _ in
                try e.oqhHadamard256(x: BufferRef(x), signs: BufferRef(sg1), out: BufferRef(xr), rows: T, dim: L)
                if let tb = table { try e.moeExpertGroup(indices: BufferRef(idx), scores: BufferRef(sc), table: tb, nSlots: n, nTok: T) }
                try e.oqh2W1Fast(x: BufferRef(xr), weight: BufferRef(w1), rscale: BufferRef(r1), rowIdx: nil,
                                 indices: BufferRef(idx), scores: BufferRef(sc), out: BufferRef(h),
                                 inDim: L, outDim: I, packedRows: I, topK: K, nTok: T, limit: 16,
                                 wStride: I * L / 16, rsStride: I, idxStride: 0, table: table)
                try e.oqhHadamard256(x: BufferRef(h), signs: BufferRef(sg2), out: BufferRef(h), rows: n, dim: I)
                try e.oqh2W2Fast(h: BufferRef(h), weight: BufferRef(w2), rscale: BufferRef(r2),
                                 indices: BufferRef(idx), scores: BufferRef(sc), part: BufferRef(part),
                                 inDim: I, outDim: L, topK: K, nTok: T, wStride: L * I / 16, rsStride: L, table: table)
                try e.moeWSumRMSNorm(part: BufferRef(part), scores: BufferRef(sc), weight: BufferRef(nw),
                                     raw: BufferRef(raw), out: BufferRef(out), rows: T, dim: L, topK: K, eps: 1e-5)
            }
            let msW1 = try b.time { e, _ in
                try e.oqh2W1Fast(x: BufferRef(xr), weight: BufferRef(w1), rscale: BufferRef(r1), rowIdx: nil,
                                 indices: BufferRef(idx), scores: BufferRef(sc), out: BufferRef(h),
                                 inDim: L, outDim: I, packedRows: I, topK: K, nTok: T, limit: 16,
                                 wStride: I * L / 16, rsStride: I, idxStride: 0, table: table)
            }
            let msW2 = try b.time { e, _ in
                try e.oqh2W2Fast(h: BufferRef(h), weight: BufferRef(w2), rscale: BufferRef(r2),
                                 indices: BufferRef(idx), scores: BufferRef(sc), part: BufferRef(part),
                                 inDim: I, outDim: L, topK: K, nTok: T, wStride: L * I / 16, rsStride: L, table: table)
            }
            let msH = try b.time { e, _ in
                try e.oqhHadamard256(x: BufferRef(x), signs: BufferRef(sg1), out: BufferRef(xr), rows: T, dim: L)
                if let tb = table { try e.moeExpertGroup(indices: BufferRef(idx), scores: BufferRef(sc), table: tb, nSlots: n, nTok: T) }
                try e.oqh2W1Fast(x: BufferRef(xr), weight: BufferRef(w1), rscale: BufferRef(r1), rowIdx: nil,
                                 indices: BufferRef(idx), scores: BufferRef(sc), out: BufferRef(h),
                                 inDim: L, outDim: I, packedRows: I, topK: K, nTok: T, limit: 16,
                                 wStride: I * L / 16, rsStride: I, idxStride: 0, table: table, halfMath: true)
                try e.oqhHadamard256(x: BufferRef(h), signs: BufferRef(sg2), out: BufferRef(h), rows: n, dim: I, scores: BufferRef(sc))
                try e.oqh2W2Fast(h: BufferRef(h), weight: BufferRef(w2), rscale: BufferRef(r2),
                                 indices: BufferRef(idx), scores: BufferRef(sc), part: BufferRef(part),
                                 inDim: I, outDim: L, topK: K, nTok: T, wStride: L * I / 16, rsStride: L, table: table, halfMath: true)
                try e.moeWSumRMSNorm(part: BufferRef(part), scores: BufferRef(sc), weight: BufferRef(nw),
                                     raw: BufferRef(raw), out: BufferRef(out), rows: T, dim: L, topK: K, eps: 1e-5)
            }
            let msW1H = try b.time { e, _ in
                try e.oqh2W1Fast(x: BufferRef(xr), weight: BufferRef(w1), rscale: BufferRef(r1), rowIdx: nil,
                                 indices: BufferRef(idx), scores: BufferRef(sc), out: BufferRef(h),
                                 inDim: L, outDim: I, packedRows: I, topK: K, nTok: T, limit: 16,
                                 wStride: I * L / 16, rsStride: I, idxStride: 0, table: table, halfMath: true)
            }
            let msW2H = try b.time { e, _ in
                try e.oqh2W2Fast(h: BufferRef(h), weight: BufferRef(w2), rscale: BufferRef(r2),
                                 indices: BufferRef(idx), scores: BufferRef(sc), part: BufferRef(part),
                                 inDim: I, outDim: L, topK: K, nTok: T, wStride: L * I / 16, rsStride: L, table: table, halfMath: true)
            }
            b.report("oqh2 MoE T=\(T) (\(uniq) uniq E) FP32", ms, bytes: perExpert * Double(uniq),
                     note: String(format: "x36=%.1fms (w1 %.2f w2 %.2f)", ms * 36, msW1, msW2))
            b.report("oqh2 MoE T=\(T) (\(uniq) uniq E) HALF", msH, bytes: perExpert * Double(uniq),
                     note: String(format: "x36=%.1fms (%.2fx | w1 %.2f w2 %.2f)", msH * 36, ms / msH, msW1H, msW2H))
        }
        // Also benchmark realistic block-coalesced T=4 (6 shared experts, nm=4 for all 6!)
        do {
            let T = 4, n = T * K
            let idx = try ctx.makeBuffer(length: n * 4), sc = try ctx.makeBuffer(length: n * 4)
            let ip = idx.contents().assumingMemoryBound(to: Int32.self), sp = sc.contents().assumingMemoryBound(to: Float.self)
            for t in 0..<T {
                for k in 0..<K {
                    ip[t * K + k] = Int32(k)
                    sp[t * K + k] = k < 6 ? 0.16 : 0.0
                }
            }
            let tb = try ctx.makeBuffer(length: MoEGroupTable.byteCount(maxSlots: n, maxTok: T))
            let table = MoEGroupTable.carve(tb, maxSlots: n, maxTok: T)
            let msBlk = try b.time { e, _ in
                try e.oqhHadamard256(x: BufferRef(x), signs: BufferRef(sg1), out: BufferRef(xr), rows: T, dim: L)
                try e.moeExpertGroup(indices: BufferRef(idx), scores: BufferRef(sc), table: table, nSlots: n, nTok: T)
                try e.oqh2W1Fast(x: BufferRef(xr), weight: BufferRef(w1), rscale: BufferRef(r1), rowIdx: nil,
                                 indices: BufferRef(idx), scores: BufferRef(sc), out: BufferRef(h),
                                 inDim: L, outDim: I, packedRows: I, topK: K, nTok: T, limit: 16,
                                 wStride: I * L / 16, rsStride: I, idxStride: 0, table: table, halfMath: true)
                try e.oqhHadamard256(x: BufferRef(h), signs: BufferRef(sg2), out: BufferRef(h), rows: n, dim: I, scores: BufferRef(sc))
                try e.oqh2W2Fast(h: BufferRef(h), weight: BufferRef(w2), rscale: BufferRef(r2),
                                 indices: BufferRef(idx), scores: BufferRef(sc), part: BufferRef(part),
                                 inDim: I, outDim: L, topK: K, nTok: T, wStride: L * I / 16, rsStride: L, table: table, halfMath: true)
                try e.moeWSumRMSNorm(part: BufferRef(part), scores: BufferRef(sc), weight: BufferRef(nw),
                                     raw: BufferRef(raw), out: BufferRef(out), rows: T, dim: L, topK: K, eps: 1e-5)
            }
            b.report("oqh2 MoE T=4 BLOCK (6 uniq E, nm=4)", msBlk, bytes: perExpert * 6.0,
                     note: String(format: "x36=%.1fms", msBlk * 36))
        }
    }

    // 3. lm_head q4 (262144 x 5632) at M=1, 4, 6 + 2-bit shortlist draft head
    do {
        let V = 262_144, D = 5632
        let w = try b.rand(V * D / 8, 400), s = try b.bf16(V * D / 64, amp: 0.002, center: 0.004, 401)
        let bi = try b.bf16(V * D / 64, amp: 0.002, 402), x = try b.floats(8 * D, amp: 1, 403)
        let parts = KernelEncoder.lmHeadPartitions(vocab: V, bits: 4, m: 2, passes: 16) * 8 + 4096
        let pm = try ctx.makeBuffer(length: parts * 4), pi = try ctx.makeBuffer(length: parts * 4), ps = try ctx.makeBuffer(length: parts * 4)
        let oi = try ctx.makeBuffer(length: 64), op = try ctx.makeBuffer(length: 64)
        let bytes = Double(V * D / 2 + 2 * V * (D / 64) * 2)
        for m in [1, 4] {
            let ms = try b.time { e, _ in
                let n = try e.lmHeadStage1(bits: 4, x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                           partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m, inDim: D,
                                           vocab: V, passes: 16, computeProb: m == 1)
                try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                   outProb: BufferRef(op), rows: m, nParts: n, computeProb: m == 1)
            }
            b.report("lm_head_q4 orig M=\(m) (262144x5632)", ms, bytes: bytes)
        }
        for m in [4, 6, 8] {
            let ms = try b.time { e, _ in
                let n = try e.lmHeadStage1FastQ4(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                 partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m, inDim: D,
                                                 vocab: V, passes: 16, computeProb: false)
                try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                   outProb: BufferRef(op), rows: m, nParts: n, computeProb: false)
            }
            var note = ""
            if m <= 6 {
                let msH = try b.time { e, _ in
                    let n = try e.lmHeadStage1FastQ4(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                     partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m, inDim: D,
                                                     vocab: V, passes: 16, computeProb: false, halfMath: true)
                    try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                       outProb: BufferRef(op), rows: m, nParts: n, computeProb: false)
                }
                let msSG = try b.time { e, _ in
                    let n = try e.lmHeadStage1Q4SG(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                   partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m, inDim: D,
                                                   vocab: V, passes: 16)
                    try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                       outProb: BufferRef(op), rows: m, nParts: n, computeProb: false)
                }
                note = String(format: "half %.3fms | AMX-SG %.3fms (%.2fx)", msH, msSG, ms / msSG)
            } else {
                let msSG = try b.time { e, _ in
                    let n = try e.lmHeadStage1Q4SG(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                   partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m, inDim: D,
                                                   vocab: V, passes: 16)
                    try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                       outProb: BufferRef(op), rows: m, nParts: n, computeProb: false)
                }
                note = String(format: "AMX-SG %.3fms (%.2fx)", msSG, ms / msSG)
            }
            b.report("lm_head_q4 FAST M=\(m) (4 rows/SG)", ms, bytes: bytes, note: note)
        }
        // 2-bit draft shadow + exact 4-bit rescore
        let sw = try ctx.makeBuffer(length: V * D * 2 / 8), ss = try ctx.makeBuffer(length: V * (D / 64) * 2)
        let sb = try ctx.makeBuffer(length: V * (D / 64) * 2)
        let buildMs = try ctx.run { e in
            try e.lmHeadRequant(srcWeight: BufferRef(w), srcScales: BufferRef(s), srcBiases: BufferRef(bi),
                                dstWeight: BufferRef(sw), dstScales: BufferRef(ss), dstBiases: BufferRef(sb),
                                rows: V, inDim: D, bits: 2, iters: 3, srcBits: 4)
        } * 1000
        let rowsTG = KernelEncoder.shortlistRowsPerTG(bits: 2, passes: 8)
        let cand = try ctx.makeBuffer(length: ((V + rowsTG - 1) / rowsTG) * 2 * 4)
        let msDraft = try b.time { e, _ in
            let nc = try e.lmHeadShortlist(bits: 2, x: BufferRef(x), weight: BufferRef(sw), scales: BufferRef(ss),
                                           biases: BufferRef(sb), cand: BufferRef(cand), inDim: D, vocab: V, passes: 8, cands: 2)
            let n = try e.lmHeadRescore(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                        cand: BufferRef(cand), partMax: BufferRef(pm), partIdx: BufferRef(pi),
                                        partSum: BufferRef(ps), inDim: D, nCand: nc, perTG: 16, computeProb: true, bits: 4)
            try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                               outProb: BufferRef(op), rows: 1, nParts: n, computeProb: true)
        }
        b.report("draft q2 shortlist+q4 rescore (M=1)", msDraft, bytes: Double(sw.length + ss.length + sb.length),
                 note: String(format: "build %.0fms", buildMs))
        // Full-262K 1-bit & 2-bit AMX FastVerifyHead (M=5) + 1-bit M=1 draft (65K)
        let sw1 = try ctx.makeBuffer(length: V * D / 8), ss1 = try ctx.makeBuffer(length: V * (D / 64) * 2)
        let sb1 = try ctx.makeBuffer(length: V * (D / 64) * 2)
        let build1Ms = try ctx.run { e in
            try e.lmHeadRequant(srcWeight: BufferRef(w), srcScales: BufferRef(s), srcBiases: BufferRef(bi),
                                dstWeight: BufferRef(sw1), dstScales: BufferRef(ss1), dstBiases: BufferRef(sb1),
                                rows: V, inDim: D, bits: 1, iters: 3, srcBits: 4)
        } * 1000
        let vCand = try ctx.makeBuffer(length: 8 * 4096 * 4)
        for m in [5] {
            let msQ1 = try b.time { e, _ in
                let nc = try e.lmHeadShortlistSG(bits: 1, x: BufferRef(x), weight: BufferRef(sw1), scales: BufferRef(ss1),
                                                 biases: BufferRef(sb1), cand: BufferRef(vCand), rows: m, inDim: D, vocab: V,
                                                 passes: 16, candStride: 4096)
                let n = try e.lmHeadRescoreQ4Multi(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                   cand: BufferRef(vCand), extraCand: BufferRef(cand), partMax: BufferRef(pm),
                                                   partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m, inDim: D,
                                                   nCand: nc, nExtra: 0, candStride: 4096, perTG: 16)
                try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                   outProb: BufferRef(op), rows: m, nParts: n, computeProb: false)
            }
            let msQ2 = try b.time { e, _ in
                let nc = try e.lmHeadShortlistSG(bits: 2, x: BufferRef(x), weight: BufferRef(sw), scales: BufferRef(ss),
                                                 biases: BufferRef(sb), cand: BufferRef(vCand), rows: m, inDim: D, vocab: V,
                                                 passes: 16, candStride: 4096)
                let n = try e.lmHeadRescoreQ4Multi(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                   cand: BufferRef(vCand), extraCand: BufferRef(cand), partMax: BufferRef(pm),
                                                   partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m, inDim: D,
                                                   nCand: nc, nExtra: 0, candStride: 4096, perTG: 16)
                try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                   outProb: BufferRef(op), rows: m, nParts: n, computeProb: false)
            }
            b.report("FastVerify q1_sg 262K+rescore M=\(m)", msQ1, bytes: Double(sw1.length + ss1.length + sb1.length),
                     note: String(format: "build %.0fms | q2_sg 262K %.3fms", build1Ms, msQ2))
            // Zero-extra-RAM Sub-K official 4-bit FastVerifyHead (WK=1, 64 rows/pass, 0 loop barriers) across ALL 262,144 tokens!
            let colE = try b.floats(D / 64, amp: 1.0, 499)
            let grpBuf = try ctx.makeBuffer(length: 128 * 4)
            for (nSub, passes) in [(16, 4), (24, 4), (24, 8), (32, 4)] {
                let msSub = try b.time { e, _ in
                    try e.selectTopGroups64(x: BufferRef(x), colEnergy: BufferRef(colE), outGroups: BufferRef(grpBuf),
                                            rows: m, inDim: D, nSub: nSub)
                    let nc = try e.lmHeadShortlistQ4SubKSG(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s),
                                                           biases: BufferRef(bi), groupIds: BufferRef(grpBuf), cand: BufferRef(vCand),
                                                           rows: m, inDim: D, vocab: V, passes: passes, nSubGroups: nSub, candStride: 4096)
                    let n = try e.lmHeadRescoreQ4Multi(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                       cand: BufferRef(vCand), extraCand: BufferRef(cand), partMax: BufferRef(pm),
                                                       partIdx: BufferRef(pi), partSum: BufferRef(ps), rows: m, inDim: D,
                                                       nCand: nc, nExtra: 0, candStride: 4096, perTG: 16)
                    try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                                       outProb: BufferRef(op), rows: m, nParts: n, computeProb: false)
                }
                b.report("FastVerify SubK(\(nSub)/88 p\(passes)) 262K M=\(m)", msSub, bytes: bytes * Double(nSub) / 88.0,
                         note: String(format: "0 MB RAM | vs 4.66ms: %.2fx (-%.2fms)", 4.66 / msSub, 4.66 - msSub))
            }
        }
        // 2-bit frequency-prefix draft shadow (V=65536 = 115 MB) + exact 4-bit rescore
        let vDraft = 65_536
        let swp = try ctx.makeBuffer(length: vDraft * D * 2 / 8), ssp = try ctx.makeBuffer(length: vDraft * (D / 64) * 2)
        let sbp = try ctx.makeBuffer(length: vDraft * (D / 64) * 2)
        let buildPMs = try ctx.run { e in
            try e.lmHeadRequant(srcWeight: BufferRef(w), srcScales: BufferRef(s), srcBiases: BufferRef(bi),
                                dstWeight: BufferRef(swp), dstScales: BufferRef(ssp), dstBiases: BufferRef(sbp),
                                rows: vDraft, inDim: D, bits: 2, iters: 3, srcBits: 4)
        } * 1000
        let rowsTGP = KernelEncoder.shortlistRowsPerTG(bits: 2, passes: 8)
        let candP = try ctx.makeBuffer(length: ((vDraft + rowsTGP - 1) / rowsTGP) * 2 * 4)
        let msDraftP = try b.time { e, _ in
            let nc = try e.lmHeadShortlist(bits: 2, x: BufferRef(x), weight: BufferRef(swp), scales: BufferRef(ssp),
                                           biases: BufferRef(sbp), cand: BufferRef(candP), inDim: D, vocab: vDraft, passes: 8, cands: 2)
            let n = try e.lmHeadRescore(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                        cand: BufferRef(candP), partMax: BufferRef(pm), partIdx: BufferRef(pi),
                                        partSum: BufferRef(ps), inDim: D, nCand: nc, perTG: 16, computeProb: true, bits: 4)
            try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps), outIdx: BufferRef(oi),
                               outProb: BufferRef(op), rows: 1, nParts: n, computeProb: true)
        }
        b.report("draft q2 V=65K shortlist+q4 (M=1)", msDraftP, bytes: Double(swp.length + ssp.length + sbp.length),
                 note: String(format: "build %.0fms (%.2fx vs full)", buildPMs, msDraft / msDraftP))
        // Multi-row FastVerifyHead (V=65K 2-bit AMX shortlist + exact 4-bit rescore, M=4,6) + BF16 MoE.gate AMX
        let vCandBuf = try ctx.makeBuffer(length: 8 * 2048 * 4)
        let extraEmpty = try ctx.makeBuffer(length: 64)
        for vm in [4, 6] {
            let msFV = try b.time { e, _ in
                let nc = try e.lmHeadShortlistQ2SG(x: BufferRef(x), weight: BufferRef(swp), scales: BufferRef(ssp), biases: BufferRef(sbp),
                                                   cand: BufferRef(vCandBuf), rows: vm, inDim: D, vocab: vDraft, passes: 8, candStride: 2048)
                let n = try e.lmHeadRescoreQ4Multi(x: BufferRef(x), weight: BufferRef(w), scales: BufferRef(s), biases: BufferRef(bi),
                                                   cand: BufferRef(vCandBuf), extraCand: BufferRef(extraEmpty),
                                                   partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps),
                                                   rows: vm, inDim: D, nCand: nc, nExtra: 0, candStride: 2048, perTG: 16)
                try e.lmHeadStage2(partMax: BufferRef(pm), partIdx: BufferRef(pi), partSum: BufferRef(ps),
                                   outIdx: BufferRef(oi), outProb: BufferRef(op), rows: vm, nParts: n, computeProb: false)
            }
            b.report("FastVerifyHead V=65K q2+q4 (M=\(vm))", msFV, bytes: Double(swp.length + ssp.length + sbp.length))
        }
        let gW = try b.bf16(512 * D, amp: 0.05, 450), gO = try ctx.makeBuffer(length: 8 * 512 * 4)
        for gm in [4, 6] {
            let msBFv = try b.time { e, _ in
                try e.denseBF16(x: BufferRef(x), weight: BufferRef(gW), out: BufferRef(gO), rows: gm, inDim: D, outDim: 512, halfMath: true)
            }
            let msBFsg = try b.time { e, _ in
                try e.denseQMMBF16M8(x: BufferRef(x), weight: BufferRef(gW), out: BufferRef(gO), rows: gm, inDim: D, outDim: 512)
            }
            b.report("MoE.gate bf16 AMX M=\(gm) (36x)", msBFsg, bytes: Double(512 * D * 2),
                     note: String(format: "x36=%.2fms (vs vec %.2fms, %.2fx)", msBFsg * 36, msBFv * 36, msBFv / msBFsg))
        }
    }

    // 4. Norms + GDP recurrence + MQA on Flash shapes (D=5632, HV=40, H=32)
    do {
        let D = 5632, S = 3
        let st = try b.floats(4 * S * D, amp: 1, 500), rl1 = try b.floats(S, amp: 1, 501), rl2 = try b.floats(S, amp: 1, 502)
        let w1 = try b.floats(D, amp: 1, 503), w2 = try b.floats(D, amp: 1, 504)
        let o1 = try ctx.makeBuffer(length: 4 * D * 4), o2 = try ctx.makeBuffer(length: 4 * D * 4)
        for m in [1, 4] {
            let ms = try b.time { e, _ in
                try e.wideRead2RMS(streams: BufferRef(st), readLogit1: BufferRef(rl1), weight1: BufferRef(w1),
                                   readLogit2: BufferRef(rl2), weight2: BufferRef(w2), out1: BufferRef(o1), out2: BufferRef(o2),
                                   rows: m, streamsCount: S, dim: D, eps: 1e-5)
            }
            b.report("wide_read2_rms D=5632 M=\(m)", ms, bytes: Double(m * (S * D + 2 * D) * 4),
                     note: String(format: "x87 ~= %.1fms", ms * 87))
        }
        let HV = 40, DK = 128, DV = 64, H = 3
        let C = HV * (DK + H * DK + H * DV), DB = HV * (1 + H)
        let qkv = try b.floats(4 * C, amp: 1, 510), db = try b.floats(4 * DB, amp: 1, 511), al = try b.floats(HV, amp: 0.5, 512)
        let dtb = try b.floats(HV, amp: 0.5, 513), gs = try b.floats(HV * DV * DK, amp: 0.1, 514), gy = try ctx.makeBuffer(length: 4 * HV * DV * 4)
        for m in [1, 4] {
            let p = GDPParams(seqLen: UInt32(m), nHeads: UInt32(HV), dv: UInt32(DV), hSteps: UInt32(H), qkvStride: UInt32(C),
                              qOff: 0, kOff: UInt32(HV * DK), vOff: UInt32(HV * DK * (1 + H)), dbStride: UInt32(DB),
                              yStride: UInt32(HV * DV), storeHistory: 0, hasLowerBound: 1, lowerBound: -20)
            let ms = try b.time { e, _ in
                try e.gdpRecurrence(qkv: BufferRef(qkv), decayBeta: BufferRef(db), aLog: BufferRef(al), dtBias: BufferRef(dtb),
                                    state: BufferRef(gs), y: BufferRef(gy), history: nil, params: p, dk: DK)
            }
            b.report("gdp_householder3 HV=40 M=\(m)", ms, bytes: Double(2 * HV * DV * DK * 4 + m * C * 4),
                     note: String(format: "x40 = %.1fms", ms * 40))
        }
    }
}

// MARK: - test-tokenize

func testTokenize(_ dir: String, _ prompt: String) throws {
    let t0 = Date()
    let tok = try TekkenTokenizer(modelDirectory: dir)
    print(String(format: "loaded tokenizer.json (vocab %d) in %.0f ms", tok.vocabSize, Date().timeIntervalSince(t0) * 1000))
    let t1 = Date()
    let ids = tok.encode(prompt)
    let us = Date().timeIntervalSince(t1) * 1e6
    print("text:   \(prompt.debugDescription)")
    print("ids:    \(ids)  (\(ids.count) tokens, \(String(format: "%.0f", us)) us)")
    print("pieces: " + ids.map { tok.decode([$0]).debugDescription }.joined(separator: " "))
    let back = tok.decode(ids)
    print("decode: \(back.debugDescription)  round-trip=\(back == prompt ? "OK" : "MISMATCH")")
    for effort in ReasoningEffort.allCases {
        let chat = tok.encodeChat([.system("You are a helpful assistant."), .user(prompt)], reasoningEffort: effort)
        print("chat[\(effort.rawValue)]: \(chat.count) tokens: \(chat.prefix(24))\(chat.count > 24 ? "..." : "")")
    }
    print("rendered: \(tok.renderChat([.user(prompt)], reasoningEffort: .high).debugDescription)")
}

// MARK: - synthetic-generate

func syntheticGenerate(tokens: Int) throws {
    let ctx = try MetalContext()
    let cfg = MistralModelConfig.synthetic(pattern: "M-M*EMEM*E", hidden: 512, vocab: 4096, experts: 64, topK: 4)
    let store = try SyntheticCheckpoint.build(config: cfg, context: ctx)
    let engine = try MistralEngine(config: cfg, weights: store, context: ctx)
    let prompt = (0..<24).map { ($0 * 37 + 5) % cfg.vocabSize }
    for mtp in [false, true] {
        var o = GenerationOptions(maxTokens: tokens, useMTP: mtp)
        o.stopOnEOS = false
        let (ids, t) = try engine.generateTokens(prompt: prompt, options: o)
        print(String(format: "MTP=%@ prefill %.1f tok/s, decode %.1f tok/s, accept %.2f, first ids %@",
                     mtp ? "on " : "off", t.prefillTokensPerSecond, t.decodeTokensPerSecond, t.acceptanceRate,
                     "\(ids.prefix(12))"))
    }
}

// MARK: - trace / generate (real checkpoints)

/// Value of `--flag v` in `args` (nil if absent).
func flagValue(_ args: [String], _ flag: String) -> String? {
    guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
    return args[i + 1]
}

func stats(_ v: [Float]) -> String {
    var lo = Float.infinity, hi = -Float.infinity, nan = 0, sq = 0.0
    for x in v {
        if !x.isFinite { nan += 1; continue }
        lo = min(lo, x); hi = max(hi, x); sq += Double(x) * Double(x)
    }
    let rms = v.isEmpty ? 0 : (sq / Double(v.count)).squareRoot()
    return String(format: "min %9.4f max %9.4f rms %8.4f nonfinite %d", lo, hi, rms, nan)
}

/// Layer-by-layer diagnostics of one forward pass; optional raw float32 dumps for comparison against Python.
func trace(_ dir: String, _ args: [String]) throws {
    let engine = try MistralEngine.load(modelDirectory: dir)
    let ids: [Int]
    if let s = flagValue(args, "--ids") {
        ids = s.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    } else {
        guard let tok = engine.tokenizer else { fail("no tokenizer; pass --ids") }
        ids = tok.encodeChat([.user(flagValue(args, "--prompt") ?? "hi")], reasoningEffort: .high)
    }
    print("ids (\(ids.count)): \(ids)")
    let dump = flagValue(args, "--dump")
    if let d = dump { try FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true) }
    for (name, v) in try engine.debugTrace(tokens: ids) {
        print(pad(name, 8) + " " + stats(v))
        if let d = dump {
            try v.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(d)/\(name).f32")) }
        }
        if name == "logits" {
            let top = v.indices.sorted { v[$0] > v[$1] }.prefix(10)
            print("top-10: " + top.map { String(format: "%d(%.3f)", $0, v[$0]) }.joined(separator: " "))
            if let tok = engine.tokenizer { print("top-1 piece: \(tok.decode([top.first!]).debugDescription)") }
        }
    }
}

/// Generation options for a CLI mode: `baseline` (serial, everything off), `mtp` (MTP only = old Swift path),
/// `opt` (MTP + all zero-loss optimizations, minus any `--no-*` flags).
func modeOptions(_ mode: String, _ args: [String], maxTokens: Int, effort: ReasoningEffort) -> GenerationOptions {
    var o = GenerationOptions(maxTokens: maxTokens, reasoningEffort: effort, useMTP: true)
    switch mode {
    case "baseline": o = .baseline(maxTokens: maxTokens, reasoningEffort: effort)
    case "mtp": o.setOptimizations(false)
    default:
        o.useMTP = !args.contains("--no-mtp")
        if args.contains("--no-mtp") { o.selfSpeculate = false }
        o.fastDraftHead = !args.contains("--no-fast-draft-head")
        o.certifiedVerifyHead = !args.contains("--no-certified-head")
        o.fastMoEKernel = !args.contains("--no-fast-moe")
        o.usePLD = !args.contains("--no-pld")
        o.adaptiveMTP = !args.contains("--no-adaptive-mtp")
        o.confidenceMTP = args.contains("--confidence-mtp")
        o.lowLatencyScheduling = !args.contains("--no-low-latency")
        o.usePrefixCache = !args.contains("--no-prefix-cache")
        o.asyncExpertOverlap = !args.contains("--no-overlap")
        // Apply preset before explicit per-flag overrides so e.g. `--flash-turbo --mtp-depth 4` works cleanly!
        if args.contains("--flash-turbo") { o.applyFlashTurbo() }
        if args.contains("--half-math") { o.fastHalfMath = true }
        if let v = flagValue(args, "--min-continue-prob").flatMap(Float.init) { o.minContinueProb = v }
        if let v = flagValue(args, "--min-first-prob").flatMap(Float.init) { o.minFirstProb = v }
        if let v = flagValue(args, "--mtp-depth").flatMap(Int.init) { o.mtpDepthOverride = v }
        if let v = flagValue(args, "--router-top-p").flatMap(Float.init) { o.routerTopP = v }
        if let v = flagValue(args, "--router-min-k").flatMap(Int.init) { o.routerMinK = v }
        if let v = flagValue(args, "--router-max-k").flatMap(Int.init) { o.routerMaxK = v }
        if let v = flagValue(args, "--prompt-expert-floor").flatMap(Int.init) { o.promptExpertFloor = v }
        if let v = flagValue(args, "--cache-bias").flatMap(Float.init) { o.expertCacheBias = v }
        if args.contains("--zero-sync") { o.expertCacheBias = -1.0 }
        if let v = flagValue(args, "--cache-exact-j").flatMap(Int.init) { o.expertCacheExactTopJ = v }
        if let v = flagValue(args, "--cache-refresh-every").flatMap(Int.init) { o.expertCacheRefreshEvery = v }
        if let v = flagValue(args, "--shadow-shared").flatMap(Int.init) { o.denseShadowSharedBits = v }
        if let v = flagValue(args, "--shadow-gdp").flatMap(Int.init) { o.denseShadowGDPBits = v }
        if let v = flagValue(args, "--block-bias").flatMap(Float.init) { o.expertBlockBias = v }
        if let v = flagValue(args, "--block-exact-j").flatMap(Int.init) { o.expertBlockExactJ = v }
        if args.contains("--tree-mtp") { o.treeMTP = true; o.adaptiveMTP = false }
        if args.contains("--no-tree-mtp") { o.treeMTP = false; o.autoResidentTreeMTP = false }
        if let v = flagValue(args, "--tree-branch-b").flatMap(Int.init) { o.treeMTPBranchB = v }
        if args.contains("--self-spec") { o.selfSpeculate = true }
        if args.contains("--no-self-spec") { o.selfSpeculate = false }
        if let v = flagValue(args, "--self-spec-depth").flatMap(Int.init) { o.selfSpeculate = true; o.selfSpeculateDepth = v }
        if let v = flagValue(args, "--self-spec-min-prob").flatMap(Float.init) { o.selfSpeculateMinProb = v }
        if let v = flagValue(args, "--self-spec-min-mass").flatMap(Float.init) { o.selfSpeculateMinMass = v }
        if args.contains("--no-self-spec-mtp") { o.selfSpeculateUseMTP = false }
        if args.contains("--no-self-spec-prefetch") { o.selfSpeculatePrefetch = false }
        if let v = flagValue(args, "--self-spec-draft-k").flatMap(Int.init) { o.selfSpeculateDraftMaxK = v }
        if let v = flagValue(args, "--self-spec-draft-top-p").flatMap(Float.init) { o.selfSpeculateDraftTopP = v }
        if let v = flagValue(args, "--self-spec-min-drafts").flatMap(Int.init) { o.selfSpeculateMinDrafts = v }
        if let v = flagValue(args, "--self-spec-pf-rank").flatMap(Int.init) { o.selfSpeculatePrefetchMaxRank = v }
        if let v = flagValue(args, "--self-spec-draft-block").flatMap(Float.init) { o.selfSpeculateDraftBlockBias = v }
        if args.contains("--self-spec-draft-fast-head") { o.selfSpeculateDraftFastHead = true }
        if args.contains("--no-self-spec-draft-fast-head") { o.selfSpeculateDraftFastHead = false }
        if let v = flagValue(args, "--self-spec-draft-shadow-shared").flatMap(Int.init) { o.selfSpeculateDraftShadowSharedBits = v }
        if let v = flagValue(args, "--self-spec-draft-shadow-gdp").flatMap(Int.init) { o.selfSpeculateDraftShadowGDPBits = v }
    }
    // ablations: "opt-pld", "opt-draft+moe", ... = opt with the listed optimizations turned off
    if mode.hasPrefix("opt-") {
        for x in mode.dropFirst(4).split(separator: "+") {
            switch x {
            case "draft": o.fastDraftHead = false
            case "moe": o.fastMoEKernel = false
            case "pld": o.usePLD = false
            case "adaptive": o.adaptiveMTP = false
            case "ll": o.lowLatencyScheduling = false
            case "mtp": o.useMTP = false; o.selfSpeculate = false
            case "cache": o.usePrefixCache = false
            case "selfspec": o.selfSpeculate = false
            default: fail("unknown ablation '\(x)' (draft|moe|pld|adaptive|ll|mtp|cache|selfspec)")
            }
        }
    }
    o.diagnoseDraftHead = args.contains("--diag-draft-head")
    if let v = flagValue(args, "--temperature").flatMap(Float.init) { o.temperature = max(0, v) }
    if let v = flagValue(args, "--top-p").flatMap(Float.init) { o.topP = min(max(v, 0.05), 1.0) }
    if let v = flagValue(args, "--min-p").flatMap(Float.init) { o.minP = min(max(v, 0), 1) }
    if let v = flagValue(args, "--repetition-penalty").flatMap(Float.init) { o.repetitionPenalty = max(1.0, v) }
    if let v = flagValue(args, "--seed").flatMap(UInt64.init) { o.seed = v }
    if args.contains("--no-loop-breaker") { o.loopBreaker = false }
    return o
}

func describe(_ o: GenerationOptions, streamed: Bool = true) -> String {
    func f(_ b: Bool) -> String { b ? "on" : "off" }
    var extra = ""
    if !o.asyncExpertOverlap { extra += " | overlap off" }
    if o.fastHalfMath { extra += " | half-math on" }
    if let d = o.mtpDepthOverride { extra += " | mtp-depth \(d)" }
    if o.promptExpertFloor > 0 { extra += " | prompt-expert-floor \(o.promptExpertFloor)" }
    if o.routerMaxK > 0 { extra += " | max-k \(o.routerMaxK)" }
    if o.routerTopP < 0.9999 { extra += String(format: " | top-p %.2f(minK=%d)", o.routerTopP, o.routerMinK) }
    if o.expertCacheBias < 0 {
        extra += o.expertCacheRefreshEvery > 0 ? " | zero-sync(ref=\(o.expertCacheRefreshEvery))" : " | zero-sync"
    } else if o.expertCacheBias > 0 {
        extra += String(format: " | cache-bias %.2f(J=%d)", o.expertCacheBias, o.expertCacheExactTopJ)
    }
    if o.denseShadowSharedBits > 0 { extra += " | shared-q\(o.denseShadowSharedBits)" }
    if o.denseShadowGDPBits > 0 { extra += " | gdp-q\(o.denseShadowGDPBits)" }
    if o.expertBlockBias > 0 { extra += String(format: " | block-bias %.1f(J=%d)", o.expertBlockBias, o.expertBlockExactJ) }
    if o.treeMTP { extra += " | tree-mtp(bB=\(o.treeMTPBranchB))" }
    if streamed && o.selfSpeculate && o.expertCacheBias >= 0 {
        extra += " | self-spec(d=\(o.selfSpeculateDepth)"
        if o.selfSpeculateMinDrafts > 0 { extra += ",min=\(o.selfSpeculateMinDrafts)" }
        extra += ",mtp=\(o.selfSpeculateUseMTP ? "on" : "off"),k=\(o.selfSpeculateDraftMaxK),tp=\(String(format: "%.2f", o.selfSpeculateDraftTopP)),pf=\(o.selfSpeculatePrefetch ? "r\(o.selfSpeculatePrefetchMaxRank)" : "off")"
        if o.selfSpeculateMinProb > 0 { extra += String(format: ",p>=%.2f", o.selfSpeculateMinProb) }
        if o.selfSpeculateMinMass > 0 { extra += String(format: ",m>=%.2f", o.selfSpeculateMinMass) }
        if o.selfSpeculateDraftBlockBias > 0 { extra += String(format: ",blk=%.1f", o.selfSpeculateDraftBlockBias) }
        if o.selfSpeculateDraftFastHead { extra += ",fhead" }
        if o.selfSpeculateDraftShadowSharedBits > 0 { extra += ",dsh=q\(o.selfSpeculateDraftShadowSharedBits)" }
        if o.selfSpeculateDraftShadowGDPBits > 0 { extra += ",dgdp=q\(o.selfSpeculateDraftShadowGDPBits)" }
        extra += ")"
    }
    if o.temperature > 0 { extra += String(format: " | T=%.2f topP=%.2f minP=%.3f", o.temperature, o.topP, o.minP) }
    if o.repetitionPenalty > 1.0 { extra += String(format: " | rep=%.2f", o.repetitionPenalty) }
    if !o.loopBreaker { extra += " | loop-breaker off" }
    return "MTP \(f(o.useMTP)) | fast-draft-head \(f(o.fastDraftHead)) | fast-moe \(f(o.fastMoEKernel)) | PLD \(f(o.usePLD)) | "
        + "adaptive-MTP \(f(o.adaptiveMTP)) | low-latency \(f(o.lowLatencyScheduling)) | prefix-cache \(f(o.usePrefixCache))\(extra)"
}

func generate(_ dir: String, _ args: [String]) throws {
    let t0 = Date()
    var eo = EngineOptions()
    if args.contains("--fp32-cache") { eo.fp8Cache = false }
    if let b = flagValue(args, "--draft-bits").flatMap(Int.init) { eo.fastDraftHeadBits = b }
    if let b = flagValue(args, "--draft-passes").flatMap(Int.init) { eo.fastDraftHeadPasses = b }
    if let b = flagValue(args, "--draft-cands").flatMap(Int.init) { eo.fastDraftHeadCandidates = b }
    if let b = flagValue(args, "--draft-vocab").flatMap(Int.init) { eo.fastDraftHeadVocabLimit = b }
    if let b = flagValue(args, "--history-rows").flatMap(Int.init) { eo.historyRows = b }
    if let mc = flagValue(args, "--max-context").flatMap(Int.init) { eo.maxContext = mc }
    if args.contains("--no-load-mtp") { eo.loadMTP = false }
    if let pd = flagValue(args, "--packed-experts") {
        eo.packedExpertsDirectory = pd
    } else {
        let embedded = (dir as NSString).appendingPathComponent("packed_experts")
        if PackedExperts.hasPack(in: embedded) {
            eo.packedExpertsDirectory = embedded
        }
    }
    if let rb = flagValue(args, "--ram-budget").flatMap(Double.init) { eo.ramBudgetGB = rb }
    else if eo.packedExpertsDirectory != nil && flagValue(args, "--hot-slots") == nil { eo.ramBudgetGB = 32 }
    if let hs = flagValue(args, "--hot-slots").flatMap(Int.init) { eo.hotSlots = hs; eo.ramBudgetGB = nil }
    if let cs = flagValue(args, "--cold-slots").flatMap(Int.init) { eo.coldSlots = cs }
    if let rows = flagValue(args, "--prompt-rows").flatMap(Int.init) { eo.prefillChunkRows = rows; eo.streamedPrefillChunkRows = rows }
    eo.pairPromptChunks = !args.contains("--no-pair-chunks")
    if let n = flagValue(args, "--staging-slots").flatMap(Int.init) { eo.promptStagingSlots = n }
    if args.contains("--allow-os-cache") { eo.noCacheStreaming = false }
    if args.contains("--no-shared-cold") { eo.sharedColdSlab = false }
    if let eb = flagValue(args, "--early-boost").flatMap(Double.init) { eo.earlyLayerBoost = eb }
    let engine = try MistralEngine.load(modelDirectory: dir, options: eo)
    if let loraPath = flagValue(args, "--lora") {
        let loraScale = flagValue(args, "--lora-scale").flatMap(Float.init) ?? 1.0
        let tl = Date()
        let adapter = try LoadedLoRAAdapter.load(directory: loraPath, config: engine.config, context: engine.context)
        try engine.setLoRA(adapter, scale: loraScale)
        print(String(format: "LoRA loaded from %@ in %.0f ms (r=%d, alpha=%.1f, %d projections, %.1f MB, scale=%.2f)",
                     loraPath, Date().timeIntervalSince(tl) * 1000, adapter.rank, adapter.alpha,
                     adapter.matchedCount, Double(adapter.totalBytes) / 1e6, loraScale))
    }
    if let wc = flagValue(args, "--warm-cache"), FileManager.default.fileExists(atPath: wc) {
        let tw = Date()
        try engine.loadWarmExperts(from: wc)
        print(String(format: "preloaded warm experts from %@ in %.1f s", wc, Date().timeIntervalSince(tw)))
    }
    let copied = (engine.weights as? SafetensorsWeightStore).map { Double($0.reader.copiedBytes) / 1e9 } ?? 0
    let streamNote = engine.streamedLayerCount > 0
        ? ", \(engine.streamedLayerCount) NVMe-streamed (\(engine.plannedHotSlots) hot / \(engine.plannedColdSlots) cold slots)"
        : ""
    print(String(format: "loaded in %.1f s (MTP %@, vision %@%@, %.2f GB aligned copies, %.2f GB GPU alloc)",
                 Date().timeIntervalSince(t0), engine.hasMTP ? "yes" : "no", engine.supportsVision ? "yes" : "no",
                 streamNote, copied,
                 Double(engine.context.device.currentAllocatedSize) / 1e9))
    if engine.contextLimit < eo.maxContext {
        print("GPU memory has room for about \(engine.contextLimit) of the \(eo.maxContext) context tokens")
    }
    guard let tok = engine.tokenizer else { fail("checkpoint has no tokenizer.json") }
    let imagePaths = flagValues(args, "--image")
    let images = try imagePaths.map { try ImageInput(filePath: $0) }
    if !images.isEmpty && !engine.supportsVision {
        fail("checkpoint does not support image inputs (missing Pixtral vision weights)")
    }
    var prompt = flagValue(args, "--prompt") ?? (images.isEmpty ? "hi" : "Describe this image.")
    if let f = flagValue(args, "--prompt-file") { prompt = try String(contentsOfFile: f, encoding: .utf8) }
    let effort = flagValue(args, "--effort").flatMap(ReasoningEffort.init(rawValue:)) ?? .high
    let maxTokens = flagValue(args, "--max-tokens").flatMap(Int.init) ?? 256
    var modes = ["baseline", "opt"]
    if let m = flagValue(args, "--modes") { modes = m.split(separator: ",").map(String.init) }
    else if args.contains("--baseline") { modes = ["baseline"] }
    else if args.contains("--mtp-only") { modes = ["opt"] }
    let repeats = flagValue(args, "--repeat").flatMap(Int.init) ?? 1
    if let t2 = flagValue(args, "--turn2") {
        try twoTurn(engine, tok, prompt, t2, args, maxTokens: maxTokens, effort: effort)
        return
    }
    var mmPrompt = try tok.encodeMultimodalChat([.user(prompt, images: images)], config: engine.config, reasoningEffort: effort)
    if args.contains("--direct"), let ts = tok.thinkStartId, let te = tok.thinkEndId {
        mmPrompt.tokens += [ts, te]
    }
    if !mmPrompt.images.isEmpty {
        let desc = mmPrompt.images.map { "\($0.mergedRows)x\($0.mergedCols) (\($0.span.count) tok)" }.joined(separator: ", ")
        print("images (\(mmPrompt.images.count)): \(desc)")
    }
    print("prompt ids (\(mmPrompt.tokens.count)): \(mmPrompt.tokens.prefix(48))\(mmPrompt.tokens.count > 48 ? "..." : "")")
    if args.contains("--warmup") {
        _ = try engine.generateTokens(prompt: mmPrompt, options: modeOptions("opt", args, maxTokens: 16, effort: effort))
    }
    var results: [(String, [Int])] = []
    for mode in modes {
        let o = modeOptions(mode, args, maxTokens: maxTokens, effort: effort)
        var runs: [(tokens: [Int], telemetry: TelemetrySnapshot)] = []
        for run in 0..<max(1, repeats) {
            let r = try engine.generateTokens(prompt: mmPrompt, options: o)
            runs.append(r)
            print(String(format: "  run %d/%d: %.1f tok/s", run + 1, max(1, repeats), r.telemetry.decodeTokensPerSecond))
        }
        let rates = runs.map { $0.telemetry.decodeTokensPerSecond }.sorted()
        let median = rates.count % 2 == 1 ? rates[rates.count / 2] : (rates[rates.count / 2 - 1] + rates[rates.count / 2]) / 2
        let (out, t) = runs[runs.count - 1]
        results.append((mode, out))
        print("---- \(mode): \(describe(o, streamed: engine.streamedLayerCount > 0))")
        print("ids: \(out.prefix(48))\(out.count > 48 ? "..." : "")")
        print("text: \(tok.decode(out).debugDescription)")
        print(String(format: "prefill %d tok %.0f ms | decode %d tok %.1f tok/s (%.1f ms/tok, GPU %.0f%%) | %d rounds %.2f tok/round",
                     t.promptTokens, t.prefillSeconds * 1000, t.generatedTokens, t.decodeTokensPerSecond,
                     t.decodeSeconds * 1000 / Double(max(1, t.decodeTokenCount)),
                     t.decodeSeconds > 0 ? 100 * t.gpuSeconds / (t.decodeSeconds + t.prefillSeconds) : 0,
                     t.verifyRounds, t.tokensPerRound))
        print(String(format: "  decode median: %.1f tok/s", median))
        if t.imageCount > 0 {
            print(String(format: "  vision: %d image(s), encode %.0f ms", t.imageCount, t.visionEncodeSeconds * 1000))
        }
        let hist = t.verifyRowsHistogram.enumerated().filter { $0.element > 0 }.map {
            String(format: "T%d:%dx%.1fms", $0.offset, $0.element, t.verifyGPUSecondsByRows[$0.offset] * 1000 / Double($0.element))
        }
        let draftRounds = t.selfSpecRounds > 0 ? t.selfSpecRounds : t.mtpRounds
        print(String(format: "  GPU: draft %.1f ms (%.2f ms/round) | verify %.1f ms (%.2f ms/round) | rows ", t.draftGPUSeconds * 1000,
                     draftRounds > 0 ? t.draftGPUSeconds * 1000 / Double(draftRounds) : 0, t.verifyGPUSeconds * 1000,
                     t.verifyGPUSeconds * 1000 / Double(max(1, t.verifyRounds))) + hist.joined(separator: " "))
        if t.selfSpecRounds > 0 {
            let pfTot = t.selfSpecPrefetchHits + t.selfSpecPrefetchMisses
            let pfStr = pfTot > 0
                ? String(format: ", prefetch %.1f%% (%d/%d | pf=%d skip=%d late=%d unpred=%d)",
                         100.0 * Double(t.selfSpecPrefetchHits) / Double(pfTot),
                         t.selfSpecPrefetchHits, pfTot,
                         t.selfSpecPrefetchedTotal, t.selfSpecPrefetchSkippedLate,
                         t.selfSpecPrefetchCompletedLate, t.selfSpecPrefetchUnpredicted)
                : ""
            print(String(format: "  SelfSpec: %d rounds, accept %.1f%% (%d/%d), early stops %d, draft wall %.1f ms (%.1f ms/round)%@",
                         t.selfSpecRounds, t.selfSpecAcceptanceRate * 100, t.selfSpecAccepted, t.selfSpecDrafted,
                         t.selfSpecEarlyStops, t.selfSpecDraftSeconds * 1000,
                         t.selfSpecDraftSeconds * 1000 / Double(max(1, t.selfSpecRounds)), pfStr))
        }
        if t.mtpRounds > 0 {
            print(String(format: "  MTP: %d rounds, accept %.1f%% (%d/%d), early stops %d, zero-draft %d, cooldown skips %d, fast draft head %@",
                         t.mtpRounds, t.acceptanceRate * 100, t.mtpAccepted, t.mtpDrafted, t.mtpEarlyStops, t.mtpZeroDraftRounds,
                         t.cooldownSkips, t.fastDraftHeadActive ? "on" : "off"))
        }
        if t.pldRounds > 0 {
            print(String(format: "  PLD: %d rounds (%d wide), accept %.1f%% (%d/%d)", t.pldRounds, t.wideCopyRounds,
                         t.pldAcceptanceRate * 100, t.pldAccepted, t.pldDrafted))
        }
        if t.loopBreaks > 0 {
            print("  loop breaker: \(t.loopBreaks) intervention(s)")
        }
        if t.draftHeadChecks > 0 {
            print(String(format: "  draft head: %d/%d fast drafts identical to the full 8-bit head (%.2f%%), built in %.0f ms, %.0f MB",
                         t.draftHeadChecks - t.draftHeadMismatches, t.draftHeadChecks,
                         100 * Double(t.draftHeadChecks - t.draftHeadMismatches) / Double(t.draftHeadChecks),
                         engine.fastDraftHeadBuildSeconds * 1000, Double(engine.fastDraftHeadBytes) / 1e6))
        }
        if let ec = t.expertCache {
            print(String(format: "  NVMe LFRU: hit %.1f%% (%d/%d), promo %d, evict %d | read %.1f MB @ %.2f GB/s",
                         ec.hitRate * 100, ec.hits, ec.accesses, ec.promotions, ec.evictions,
                         Double(t.streamedBytes) / 1e6, t.streamedGBps))
        }
    }
    if let swc = flagValue(args, "--save-warm-cache") {
        try engine.saveWarmExperts(to: swc)
        print("saved warm experts to \(swc)")
    }
    if results.count >= 2 {
        let ref = results[0]
        for r in results.dropFirst() {
            let n = zip(ref.1, r.1).prefix { $0 == $1 }.count
            print("\(ref.0) vs \(r.0): \(ref.1 == r.1 ? "IDENTICAL (\(ref.1.count) tokens)" : "DIVERGE at token \(n)")")
        }
    }
}

/// Two-turn chat benchmark: turn 1, then turn 2 hot (HotSession prefix cache) vs turn 2 cold (full re-prefill), with
/// token parity. History drops turn 1's reasoning like the app does (`--turn2-keep-reasoning` keeps it, which lets
/// the live in-place state match instead of the prompt-boundary rewind snapshot).
func twoTurn(_ engine: MistralEngine, _ tok: TekkenTokenizer, _ p1: String, _ p2: String, _ args: [String],
             maxTokens: Int, effort: ReasoningEffort) throws {
    var o = modeOptions("opt", args, maxTokens: maxTokens, effort: effort)
    if args.contains("--warmup") {
        var w = o; w.maxTokens = 16; w.usePrefixCache = false
        _ = try engine.generateTokens(prompt: tok.encodeChat([.user("warm up")], reasoningEffort: effort), options: w)
    }
    func run(_ ids: [Int], cache: Bool) throws -> (tokens: [Int], t: TelemetrySnapshot, reasoning: String, content: String) {
        o.usePrefixCache = cache
        var r = "", c = ""
        let (out, t) = try engine.generateTokens(prompt: ids, options: o) { ev in
            switch ev { case .reasoning(let s): r += s; case .content(let s): c += s; default: break }
        }
        return (out, t, r, c)
    }
    func line(_ name: String, _ x: (tokens: [Int], t: TelemetrySnapshot, reasoning: String, content: String)) {
        let t = x.t
        print(String(format: "%@ prompt %5d tok | cached %5d (%@) | TTFT %8.1f ms (prefill %5d tok @ %.0f tok/s, cache I/O %.1f ms) | "
                     + "decode %d tok @ %.1f tok/s", pad(name, 12), t.promptTokens, t.cachedPrefixTokens,
                     t.prefixCacheSource.isEmpty ? "cold" : t.prefixCacheSource, t.prefillSeconds * 1000,
                     t.promptTokens - t.cachedPrefixTokens, t.prefillTokensPerSecond, t.prefixCacheSeconds * 1000,
                     t.generatedTokens, t.decodeTokensPerSecond))
    }
    print("options: \(describe(o, streamed: engine.streamedLayerCount > 0))")
    let ids1 = tok.encodeChat([.user(p1)], reasoningEffort: effort)
    let t1 = try run(ids1, cache: true)
    line("turn 1", t1)
    let keep = args.contains("--turn2-keep-reasoning")
    let history: [ChatMessage] = [.user(p1), .assistant(t1.content, reasoning: keep && !t1.reasoning.isEmpty ? t1.reasoning : nil),
                                  .user(p2)]
    let ids2 = tok.encodeChat(history, reasoningEffort: effort)
    let hot = try run(ids2, cache: true)
    line("turn 2 hot", hot)
    let cold = try run(ids2, cache: false)
    line("turn 2 cold", cold)
    let n = zip(hot.tokens, cold.tokens).prefix { $0 == $1 }.count
    print(String(format: "turn-2 TTFT: hot %.1f ms vs cold %.1f ms (%.1fx faster, %d of %d prompt tokens cached)",
                 hot.t.prefillSeconds * 1000, cold.t.prefillSeconds * 1000, cold.t.prefillSeconds / max(hot.t.prefillSeconds, 1e-9),
                 hot.t.cachedPrefixTokens, hot.t.promptTokens))
    print("turn-2 parity hot vs cold: " + (hot.tokens == cold.tokens ? "IDENTICAL (\(hot.tokens.count) tokens)"
                                                                     : "DIVERGE at token \(n) of \(hot.tokens.count)"))
    print("turn-2 answer: \(String(hot.content.prefix(160)).debugDescription)")
    let h = engine.hotSessionStats
    let hitPart = (h.diskEnabled || h.diskHits > 0)
        ? "hits live \(h.liveHits) / pool \(h.poolHits) / disk \(h.diskHits)"
        : "hits live \(h.liveHits) / pool \(h.poolHits)"
    print("HotSessionPool: \(h.sessionSlots)/\(h.maxSessionSlots) session slots + rewind \(h.hasRewindSlot ? "yes" : "no"), "
          + String(format: "%.1f MB", Double(h.bytes) / 1e6) + ", live \(h.liveTokens) tok, \(hitPart), misses \(h.misses)")
}

// MARK: - eval-flash (Speed vs Exact Teacher-Forced Quality Pareto Sweep)

func logitQualityMetrics(ref: [[Float]], test: [[Float]], targetTokens: [Int]) -> (kl: Double, top1: Double, top5: Double, pplRatio: Double) {
    let n = min(ref.count, test.count)
    guard n > 0 else { return (0, 1, 1, 1) }
    var klSum = 0.0, top1Hit = 0, top5Hit = 0, nllRef = 0.0, nllTest = 0.0
    for i in 0..<n {
        let r = ref[i], t = test[i]
        let V = r.count
        var rMax = -Float.infinity, tMax = -Float.infinity
        var rArg = 0, tArg = 0
        for v in 0..<V {
            if r[v] > rMax { rMax = r[v]; rArg = v }
            if t[v] > tMax { tMax = t[v]; tArg = v }
        }
        if rArg == tArg { top1Hit += 1 }
        // Top-5 of test contains ref's argmax
        var above = 0
        let tAtR = t[rArg]
        for v in 0..<V where t[v] > tAtR { above += 1; if above >= 5 { break } }
        if above < 5 { top5Hit += 1 }
        var rSum = 0.0, tSum = 0.0
        for v in 0..<V {
            rSum += exp(Double(r[v] - rMax))
            tSum += exp(Double(t[v] - tMax))
        }
        let logRSum = log(rSum), logTSum = log(tSum)
        var kl = 0.0
        for v in 0..<V {
            let logP = Double(r[v] - rMax) - logRSum
            let p = exp(logP)
            if p > 1e-12 {
                let logQ = Double(t[v] - tMax) - logTSum
                kl += p * (logP - logQ)
            }
        }
        klSum += max(0, kl)
        if i < targetTokens.count {
            let tok = targetTokens[i]
            nllRef -= (Double(r[tok] - rMax) - logRSum)
            nllTest -= (Double(t[tok] - tMax) - logTSum)
        }
    }
    let pplR = exp((nllTest - nllRef) / Double(max(1, min(n, targetTokens.count))))
    return (klSum / Double(n), Double(top1Hit) / Double(n), Double(top5Hit) / Double(n), pplR)
}

func evalFlash(_ dir: String, _ args: [String]) throws {
    let t0 = Date()
    var eo = EngineOptions()
    if args.contains("--fp32-cache") { eo.fp8Cache = false }
    let embedded = (dir as NSString).appendingPathComponent("packed_experts")
    if let pd = flagValue(args, "--packed-experts") { eo.packedExpertsDirectory = pd }
    else if PackedExperts.hasPack(in: embedded) {
        eo.packedExpertsDirectory = embedded
    }
    eo.ramBudgetGB = flagValue(args, "--ram-budget").flatMap(Double.init) ?? 34
    if let b = flagValue(args, "--draft-bits").flatMap(Int.init) { eo.fastDraftHeadBits = b }
    if let b = flagValue(args, "--draft-passes").flatMap(Int.init) { eo.fastDraftHeadPasses = b }
    if let b = flagValue(args, "--draft-cands").flatMap(Int.init) { eo.fastDraftHeadCandidates = b }
    if let b = flagValue(args, "--draft-vocab").flatMap(Int.init) { eo.fastDraftHeadVocabLimit = b }
    if let mc = flagValue(args, "--max-context").flatMap(Int.init) { eo.maxContext = mc }
    if let cs = flagValue(args, "--cold-slots").flatMap(Int.init) { eo.coldSlots = cs }
    if let rows = flagValue(args, "--prompt-rows").flatMap(Int.init) { eo.prefillChunkRows = rows; eo.streamedPrefillChunkRows = rows }
    if args.contains("--allow-os-cache") { eo.noCacheStreaming = false }
    if args.contains("--no-shared-cold") { eo.sharedColdSlab = false }
    if let eb = flagValue(args, "--early-boost").flatMap(Double.init) { eo.earlyLayerBoost = eb }
    let engine = try MistralEngine.load(modelDirectory: dir, options: eo)
    if let loraPath = flagValue(args, "--lora") {
        let loraScale = flagValue(args, "--lora-scale").flatMap(Float.init) ?? 1.0
        let tl = Date()
        let adapter = try LoadedLoRAAdapter.load(directory: loraPath, config: engine.config, context: engine.context)
        try engine.setLoRA(adapter, scale: loraScale)
        print(String(format: "LoRA loaded from %@ in %.0f ms (r=%d, alpha=%.1f, %d projections, %.1f MB, scale=%.2f)",
                     loraPath, Date().timeIntervalSince(tl) * 1000, adapter.rank, adapter.alpha,
                     adapter.matchedCount, Double(adapter.totalBytes) / 1e6, loraScale))
    }
    print(String(format: "loaded Flash in %.1f s (%d hot / %d shared-cold, %.2f GB GPU alloc, noCache=%@, boost=%.2f)",
                 Date().timeIntervalSince(t0), engine.plannedHotSlots, engine.plannedColdSlots,
                 Double(engine.context.device.currentAllocatedSize) / 1e9,
                 eo.noCacheStreaming ? "on" : "off", eo.earlyLayerBoost))
    if let wc = flagValue(args, "--warm-cache"), FileManager.default.fileExists(atPath: wc) {
        let tw = Date(); try engine.loadWarmExperts(from: wc)
        print(String(format: "preloaded warm cache in %.1f s", Date().timeIntervalSince(tw)))
    }
    guard let tok = engine.tokenizer else { fail("missing tokenizer.json") }
    let prompt = flagValue(args, "--prompt") ?? "Write a fast Python function to find the longest palindromic substring using Manacher's algorithm, and explain its O(n) complexity step by step."
    let effort = flagValue(args, "--effort").flatMap(ReasoningEffort.init(rawValue:)) ?? .low
    let maxTokens = flagValue(args, "--max-tokens").flatMap(Int.init) ?? 128
    let evalN = flagValue(args, "--eval-tokens").flatMap(Int.init) ?? 24
    guard evalN > 0 else { fail("--eval-tokens must be positive") }
    var ids = tok.encodeChat([.user(prompt)], reasoningEffort: effort)
    if args.contains("--direct"), let ts = tok.thinkStartId, let te = tok.thinkEndId {
        ids += [ts, te]
    }

    if args.contains("--profile") {
        let rowsList = flagValue(args, "--rows")?.split(separator: ",").compactMap { Int($0) } ?? [5, 6, 8]
        for r in rowsList {
            var o1 = GenerationOptions(maxTokens: maxTokens, reasoningEffort: effort, useMTP: true)
            o1.fastHalfMath = true; o1.expertCacheBias = -1.0; o1.routerTopP = 0.75; o1.routerMinK = 4; o1.routerMaxK = 5
            o1.expertBlockBias = 3.5; o1.expertBlockExactJ = 2; o1.fastVerifyHead = false
            try engine.profileDecodeBlock(prompt: ids, rows: r, options: o1)
        }
        return
    }
    if args.contains("--oracle-tree") {
        // Run 200 tokens with clean soft2.0-k5 (exact 262K lm_head, 1-CB fused) and measure MTP's exact Top-1/2/3/4 recall!
        var o = GenerationOptions(maxTokens: min(maxTokens, 200), reasoningEffort: effort, useMTP: true)
        o.fastHalfMath = true; o.expertCacheBias = -1.0; o.routerTopP = 0.75; o.routerMinK = 4; o.routerMaxK = 5
        o.expertBlockBias = 2.0; o.expertBlockExactJ = 2; o.fastVerifyHead = false; o.mtpDepthOverride = 4; o.adaptiveMTP = false
        o.usePrefixCache = false
        let (toks, tel) = try engine.generateTokens(prompt: ids, options: o)
        let gpuPct = tel.decodeSeconds > 0 ? 100.0 * (tel.verifyGPUSeconds + tel.draftGPUSeconds) / tel.decodeSeconds : 0
        let vMs = tel.verifyGPUSeconds * 1000 / Double(max(1, tel.verifyRounds))
        print(String(format: "clean soft2.0-k5-m4 (exact 262K lm_head, 1-CB): %.1f tok/s (GPU %.0f%%, v%.1fms, %.2f tok/r, MTP %.0f%%, hit %.1f%%)",
                     tel.decodeTokensPerSecond, gpuPct, vMs, tel.tokensPerRound, tel.acceptanceRate * 100, (tel.expertCache?.hitRate ?? 0) * 100))
        print("OUTPUT:\n" + tok.decode(toks))
        let stats = try engine.measureMTPTopKRecall(prompt: ids, generated: toks, options: o)
        print(String(format: "MTP Top-K Recall over %d steps: top1=%.1f%% | top2=%.1f%% (+%.1f%%) | top3=%.1f%% (+%.1f%%) | top4=%.1f%% (+%.1f%%) | top8=%.1f%%",
                     stats.total, stats.top1 * 100, stats.top2 * 100, (stats.top2 - stats.top1) * 100,
                     stats.top3 * 100, (stats.top3 - stats.top2) * 100, stats.top4 * 100, (stats.top4 - stats.top3) * 100, stats.top8 * 100))
        return
    }

    // 1. Exact baseline generation + teacher-forced reference logits
    var exactOpt = GenerationOptions(maxTokens: maxTokens, reasoningEffort: effort, useMTP: true)
    exactOpt.usePrefixCache = false
    exactOpt.asyncExpertOverlap = true
    if args.contains("--warmup") {
        var wu = exactOpt; wu.maxTokens = 32
        _ = try engine.generateTokens(prompt: ids, options: wu)
    }
    let (refToks, refTel) = try engine.generateTokens(prompt: ids, options: exactOpt)
    let evalSeq = ids + Array(refToks.prefix(evalN).dropLast())
    let refLogits = try engine.evalLogits(tokens: evalSeq, evalStart: ids.count - 1, options: exactOpt)
    let targetToks = Array(refToks.prefix(evalN))

    func printRow(_ label: String, _ tel: TelemetrySnapshot, _ q: (kl: Double, top1: Double, top5: Double, pplRatio: Double),
                  _ gen: [Int]) {
        let dh = tel.expertCache?.hits ?? 0
        let da = tel.expertCache?.accesses ?? 0
        let hr = da > 0 ? 100.0 * Double(dh) / Double(da) : 0
        let mbTok = tel.generatedTokens > 0 ? Double(tel.streamedBytes) / 1e6 / Double(tel.generatedTokens) : 0
        let gpuPct = tel.decodeSeconds > 0 ? 100.0 * (tel.verifyGPUSeconds + tel.draftGPUSeconds) / tel.decodeSeconds : 0
        let dMs = tel.mtpRounds > 0 ? tel.draftGPUSeconds * 1000 / Double(tel.mtpRounds) : 0
        let vMs = tel.verifyGPUSeconds * 1000 / Double(max(1, tel.verifyRounds))
        let snip = tok.decode(Array(gen.prefix(20))).replacingOccurrences(of: "\n", with: " ")
        print(String(format: "%@ | %5.1f tok/s (%5.1fms) | GPU %2.0f%% d%4.1f+v%5.1f | %.2f tok/r (MTP %.0f%%) | hit %4.1f%% %5.1fMB/t@%.1f | KL %.4f T1 %5.1f%% T5 %5.1f%% PPLx%.3f | %@",
                     pad(label, 22), tel.decodeTokensPerSecond,
                     tel.decodeSeconds * 1000 / Double(max(1, tel.decodeTokenCount)), gpuPct, dMs, vMs,
                     tel.tokensPerRound, tel.acceptanceRate * 100, hr, mbTok, tel.streamedGBps,
                     q.kl, q.top1 * 100, q.top5 * 100, q.pplRatio, snip))
    }
    print(pad("config", 22) + " |   decode speed      | GPU   draft+verify | speculation        | NVMe streaming            | quality vs reference")
    printRow("standard-oQh2", refTel, (0, 1, 1, 1), refToks)

    // Build sweep configurations (customizable via --sweep or sensible default Pareto ladder)
    var configs: [(String, GenerationOptions)] = []
    func mk(_ name: String, _ mut: (inout GenerationOptions) -> Void) {
        var o = exactOpt; mut(&o); configs.append((name, o))
    }
    let sweep = flagValue(args, "--sweep") ?? "default"
    if let custom = flagValue(args, "--configs") {
        // "name: --flag v --flag; name2: --flag ..." with the same generation flags as `generate` and `quality`.
        for entry in custom.split(separator: ";") {
            let parts = entry.split(separator: ":", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
            guard parts.count == 2, !parts[0].isEmpty else { fail("--configs expects 'name: flags; name: flags'") }
            var o = modeOptions("opt", parts[1].split(separator: " ").map(String.init), maxTokens: maxTokens, effort: effort)
            o.usePrefixCache = false
            configs.append((parts[0], o))
        }
    } else if sweep == "tree35" {
        mk("tree6-4x1-s2.0-k5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 2.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false; $0.treeMTP = true; $0.treeMTPBranchB = 1 }
        mk("tree7-5x1-s2.0-k5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 2.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.treeMTP = true; $0.treeMTPBranchB = 1 }
        mk("tree8-6x1-s2.0-k5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 2.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 6; $0.adaptiveMTP = false; $0.treeMTP = true; $0.treeMTPBranchB = 1 }
    } else if sweep == "tree35b" {
        mk("tree7-5x1-s1.5-k5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 1.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.treeMTP = true; $0.treeMTPBranchB = 1 }
        mk("tree8-6x1-s1.5-k5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 1.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 6; $0.adaptiveMTP = false; $0.treeMTP = true; $0.treeMTPBranchB = 1 }
        mk("tree8-6x1-s2.0-k5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 2.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 6; $0.adaptiveMTP = false; $0.treeMTP = true; $0.treeMTPBranchB = 1 }
    } else if sweep == "final" {
        mk("tree7-5x1-s2.0-k5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 2.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.treeMTP = true; $0.treeMTPBranchB = 1 }
        mk("tree8-6x1-s2.0-k5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 2.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 6; $0.adaptiveMTP = false; $0.treeMTP = true; $0.treeMTPBranchB = 1 }
    } else if sweep == "fast35" {
        mk("zsync-s2.5-k5-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 2.5; $0.expertBlockExactJ = 2; $0.fastVerifyHead = false; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false }
        mk("zsync-s3.5-k5-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 3.5; $0.expertBlockExactJ = 2; $0.fastVerifyHead = false; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false }
        mk("zsync-s3.5-k5-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 3.5; $0.expertBlockExactJ = 2; $0.fastVerifyHead = false; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false }
        mk("zsync-s3.5-k5-m6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 3.5; $0.expertBlockExactJ = 2; $0.fastVerifyHead = false; $0.mtpDepthOverride = 6; $0.adaptiveMTP = false }
    } else if sweep == "zero-loss" {
        mk("no-overlap") { $0.asyncExpertOverlap = false }
        mk("exact+mtp4") { $0.mtpDepthOverride = 4 }
        mk("exact+mtp5") { $0.mtpDepthOverride = 5 }
        mk("half-math") { $0.fastHalfMath = true }
        mk("half-math+mtp5") { $0.fastHalfMath = true; $0.mtpDepthOverride = 5 }
    } else if sweep == "win35" {
        mk("soft2.5-k5-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 2.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false }
        mk("soft3.5-k5-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 3.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false }
        mk("soft2.5-k5+am0.25-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 2.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false; $0.acceptMargin = 0.25 }
        mk("soft3.5-k5+am0.25-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 3.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.acceptMargin = 0.25 }
        mk("soft3.5-k5+am0.35-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 3.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.acceptMargin = 0.35 }
        mk("soft3.5-k5+am0.35-2s6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 3.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.25; $0.acceptMargin = 0.35 }
    } else if sweep == "clean35" {
        mk("zsync-ind-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.72; $0.routerMinK = 4; $0.routerMaxK = 6; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false }
        mk("zsync-ind-2stg6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.72; $0.routerMinK = 4; $0.routerMaxK = 6; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.25 }
        mk("zsync-ind+am0.20-2stg6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.72; $0.routerMinK = 4; $0.routerMaxK = 6; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.25; $0.acceptMargin = 0.20 }
        mk("zsync-soft1.5-2stg6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 6; $0.expertBlockBias = 1.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.25 }
        mk("zsync-soft1.5+am0.20") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.routerMaxK = 6; $0.expertBlockBias = 1.5; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.25; $0.acceptMargin = 0.20 }
    } else if sweep == "ablate" {
        mk("zsync-tp75k5-m3") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 5; $0.adaptiveMTP = false }
        mk("zsync-blk-k5-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false }
        mk("zsync-blk-k5-2stg6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.25 }
        mk("zsync-blk-k5+am0.25-2stg6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.25; $0.acceptMargin = 0.25 }
        mk("cb6-J1-k6-2stg6") { $0.fastHalfMath = true; $0.expertCacheBias = 6.0; $0.expertCacheExactTopJ = 1; $0.routerTopP = 0.80; $0.routerMinK = 5; $0.routerMaxK = 6; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.25 }
    } else if sweep == "champ35" {
        mk("strict-2stg6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.30 }
        mk("turbo-k5-am0.35-2stg6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.30; $0.acceptMargin = 0.35 }
        mk("turbo-k4-am0.35-2stg6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.78; $0.routerMinK = 4; $0.routerMaxK = 4; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 6; $0.adaptiveMTP = true; $0.minFirstProb = 0; $0.minContinueProb = 0.30; $0.acceptMargin = 0.35 }
        mk("turbo-k5-am0.45-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.acceptMargin = 0.45 }
    } else if sweep == "audit35" {
        mk("causal-J2-k5-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.fastVerifyHead = true; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false }
        mk("causal-J1-k5+am0.35-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.acceptMargin = 0.35 }
        mk("causal-J2-k5+am0.35-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.fastVerifyHead = true; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.acceptMargin = 0.35 }
        mk("causal-J2-k6+am0.35-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.85; $0.routerMinK = 4; $0.routerMaxK = 6; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.fastVerifyHead = true; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.acceptMargin = 0.35 }
        mk("causal-J1-k5+am0.35-m6") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 6; $0.adaptiveMTP = false; $0.acceptMargin = 0.35 }
    } else if sweep == "goal35" {
        mk("causal-J2-k5-m3") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.fastVerifyHead = true; $0.adaptiveMTP = false }
        mk("causal-J1-k5-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false }
        mk("causal-J1-k4-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 4; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false }
        mk("causal-J1-k4+am0.25-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 4; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 4; $0.adaptiveMTP = false; $0.acceptMargin = 0.25 }
        mk("causal-J1-k4+am0.35-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 4; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.acceptMargin = 0.35 }
        mk("causal-J1-k5+am0.35-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.routerMaxK = 5; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1; $0.fastVerifyHead = true; $0.mtpDepthOverride = 5; $0.adaptiveMTP = false; $0.acceptMargin = 0.35 }
    } else if sweep == "super" {
        mk("zsync-tp0.75k4-m3") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false }
        mk("zsync+blk20J2-m3") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2 }
        mk("zsync+blk20J2-m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 4 }
        mk("zsync+blk20J2-m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 5 }
        mk("zsync+blk20J2-m7") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 7 }
        mk("zsync+blk20J2-p68m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.68; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 5 }
        mk("zsync+blk20J2-p65m5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.65; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 5 }
        mk("zsync+blk20J2-p65m7") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.65; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2; $0.mtpDepthOverride = 7 }
    } else if sweep == "block" {
        mk("zsync-tp0.75k4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false }
        mk("zsync+blk1.0-J2") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 1.0; $0.expertBlockExactJ = 2 }
        mk("zsync+blk4.0-J2") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 4.0; $0.expertBlockExactJ = 2 }
        mk("zsync+blk20-J2") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2 }
        mk("zsync+blk20-J2+k3") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.70; $0.routerMinK = 3; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2 }
        mk("zsync+blk20-J1") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1 }
        mk("zsync+blk20-J1+k3") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.70; $0.routerMinK = 3; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 1 }
        mk("cb2.0+blk20-J2") { $0.fastHalfMath = true; $0.expertCacheBias = 2.0; $0.expertCacheExactTopJ = 0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.expertBlockBias = 20.0; $0.expertBlockExactJ = 2 }
    } else if sweep == "shadow" {
        mk("zsync-tp0.75k4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false }
        mk("zsync+sh2") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.denseShadowSharedBits = 2 }
        mk("zsync+gdp3") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.denseShadowGDPBits = 3 }
        mk("zsync+sh2+gdp3") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.denseShadowSharedBits = 2; $0.denseShadowGDPBits = 3 }
        mk("zsync+sh2+gdp2") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.denseShadowSharedBits = 2; $0.denseShadowGDPBits = 2 }
        mk("cb2.0-J0+tp0.80k4") { $0.fastHalfMath = true; $0.expertCacheBias = 2.0; $0.expertCacheExactTopJ = 0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.adaptiveMTP = false }
        mk("cb2.0+sh2+gdp3") { $0.fastHalfMath = true; $0.expertCacheBias = 2.0; $0.expertCacheExactTopJ = 0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.denseShadowSharedBits = 2; $0.denseShadowGDPBits = 3 }
        mk("cb2.0+sh2+gdp2") { $0.fastHalfMath = true; $0.expertCacheBias = 2.0; $0.expertCacheExactTopJ = 0; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.adaptiveMTP = false; $0.denseShadowSharedBits = 2; $0.denseShadowGDPBits = 2 }
    } else if sweep == "turbo" {
        mk("half-math") { $0.fastHalfMath = true }
        mk("cb2.0-J0") { $0.fastHalfMath = true; $0.expertCacheBias = 2.0; $0.expertCacheExactTopJ = 0 }
        mk("cb4.0-J0+tp0.85k5") { $0.fastHalfMath = true; $0.expertCacheBias = 4.0; $0.expertCacheExactTopJ = 0; $0.routerTopP = 0.85; $0.routerMinK = 5 }
        mk("zsync-K10") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0 }
        mk("zsync-K10-ref16") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.expertCacheRefreshEvery = 16 }
        mk("zsync-tp0.85k5") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.85; $0.routerMinK = 5 }
        mk("zsync-tp0.80k4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.80; $0.routerMinK = 4 }
        mk("zsync-tp0.75k4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4 }
        mk("zsync-tp0.75k4-1cb") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.75; $0.routerMinK = 4; $0.adaptiveMTP = false }
        mk("zsync-tp0.70k3-1cb") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.70; $0.routerMinK = 3; $0.adaptiveMTP = false }
        mk("zsync-tp0.70k3+m4") { $0.fastHalfMath = true; $0.expertCacheBias = -1.0; $0.routerTopP = 0.70; $0.routerMinK = 3; $0.mtpDepthOverride = 4; $0.minContinueProb = 0.45 }
    } else {
        mk("half-math") { $0.fastHalfMath = true }
        mk("half+mtp5") { $0.fastHalfMath = true; $0.mtpDepthOverride = 5 }
        mk("cb1.0-J3") { $0.fastHalfMath = true; $0.expertCacheBias = 1.0; $0.expertCacheExactTopJ = 3 }
        mk("cb2.0-J3") { $0.fastHalfMath = true; $0.expertCacheBias = 2.0; $0.expertCacheExactTopJ = 3 }
        mk("cb4.0-J2") { $0.fastHalfMath = true; $0.expertCacheBias = 4.0; $0.expertCacheExactTopJ = 2 }
        mk("cb8.0-J2+mtp5") { $0.fastHalfMath = true; $0.expertCacheBias = 8.0; $0.expertCacheExactTopJ = 2; $0.mtpDepthOverride = 5 }
        mk("cb8.0-J1+tp0.85k5") { $0.fastHalfMath = true; $0.expertCacheBias = 8.0; $0.expertCacheExactTopJ = 1; $0.routerTopP = 0.85; $0.routerMinK = 5; $0.mtpDepthOverride = 5 }
        mk("cb20-J1+tp0.80k4") { $0.fastHalfMath = true; $0.expertCacheBias = 20.0; $0.expertCacheExactTopJ = 1; $0.routerTopP = 0.80; $0.routerMinK = 4; $0.mtpDepthOverride = 5 }
    }
    let printFull = args.contains("--print-full")
    if printFull {
        print("\n=== FULL OUTPUT: standard-oQh2 ===\n\(tok.decode(refToks))\n=== END ===")
    }
    for (name, o) in configs {
        let (gen, tel) = try engine.generateTokens(prompt: ids, options: o)
        let testLogits = try engine.evalLogits(tokens: evalSeq, evalStart: ids.count - 1, options: o)
        let q = logitQualityMetrics(ref: refLogits, test: testLogits, targetTokens: targetToks)
        printRow(name, tel, q, gen)
        let same = zip(refToks, gen).prefix { $0 == $1 }.count
        print("  free-running: " + (gen == refToks ? "identical to standard (\(gen.count) tokens)"
                                                  : "first differs from standard at token \(same) of \(refToks.count)"))
        if printFull {
            print("\n=== FULL OUTPUT: \(name) ===\n\(tok.decode(gen))\n=== END ===")
        }
    }
    if let swc = flagValue(args, "--save-warm-cache") {
        try engine.saveWarmExperts(to: swc)
        print("saved warm cache to \(swc)")
    }
}

// MARK: - main

let args = Array(CommandLine.arguments.dropFirst())
let usage = """
usage: chatporteur-swift <command>
  inspect <model_dir>
  bench-kernels [--iters N] [--baseline | --no-fast-moe | --no-fast-draft-head]
  test-tokenize <model_dir> <prompt>
  synthetic-generate [tokens]
  convert-voxtral <mistral_dir> <output_dir> [--encoder-bits 8] [--decoder-bits 4] [--embedding-bits 8]
      Shrink Mistral's Voxtral Mini 4B Realtime checkpoint for transcribe.
  transcribe <voxtral_dir> <audio file>... [--delay 2400] [--chunk SECONDS] [--json]
      --delay: milliseconds the text runs behind the audio, 80 to 2400. Longer is more accurate; 480 suits live use.
      --chunk: feed the audio in pieces, as a microphone would.
  quality <model_dir> [--flash-turbo]  Read benchmark cases as JSON lines on stdin (benchmarks/quality.py).
\(compareUsage)
  trace <model_dir> [--prompt TEXT | --ids 1,2,3] [--dump DIR]
  generate <model_dir> (--prompt TEXT | --prompt-file F) [--image PATH ...] [--max-tokens N] [--max-context 32768] [--effort low|high|max]
           [--lora ADAPTER_DIR] [--lora-scale FLOAT]
           [--modes baseline,mtp,opt | --baseline | --mtp-only] [--repeat N] [--warmup] [--diag-draft-head]
           [--no-mtp] [--no-fast-draft-head] [--no-fast-moe] [--no-pld] [--no-adaptive-mtp] [--no-low-latency]
           [--min-continue-prob P] [--draft-bits 2|4] [--draft-passes N] [--draft-cands C] [--history-rows N]
           [--flash-turbo | --prompt-expert-floor N] [--prompt-rows N]
           [--no-prefix-cache] [--turn2 TEXT [--turn2-keep-reasoning]]
      --flash-turbo: approximate Flash routing. Reply tokens use fewer experts, chosen by router rank and not by cache.
      --prompt-rows: prompt tokens read at once, up to 1024 (default 256, or 1024 for Flash and Nano's original weights).
      --no-pair-chunks: read Flash prompts one chunk at a time instead of two (also for quality).
      --prompt-expert-floor: experiment with retaining additional available experts during prompt processing.
      modes: baseline = serial greedy, everything off; mtp = MTP only (old Swift path); opt = MTP + all 6 zero-loss
      optimizations (minus --no-* flags). Prints token parity of every mode vs the first.
      --turn2: two-turn chat benchmark (turn-2 TTFT with the HotSession prefix cache vs cold, + token parity).
  serve <model_dir> [--host 127.0.0.1] [--port 8766] [--packed-experts DIR] [--ram-budget GB] [--early-boost F]
        [--flash-turbo] [--no-mtp] [--confidence-mtp] [--no-prefix-cache] [--no-branch-checkpoints] [--disk-session-cache | --no-disk-session-cache]
        [--disk-cache-gb GiB] [--max-context N] [--effort low|high|max]
        [--greedy] [--default-max-tokens N] [--session-slots 3]
      --confidence-mtp: check 0 to 4 drafts, chosen from the draft layer's confidence. Greedy replies of models in memory.
        Experimental: 4 to 12% faster on short Nano prompts, and a reply can be worded differently. Also for generate.
      --no-branch-checkpoints: don't save a checkpoint where two requests in a row stop sharing text.
      --max-context: 131072 by default, or 32768 when experts stream from SSD. The models support up to 1048576,
      as far as GPU memory allows.
      --fp32-cache (also for generate and quality): keep the context cache in FP32 instead of Mistral's FP8 format.
      --disk-session-cache: persist prefix KV state in ~/Library/Caches/Chatporteur/Sessions (off by default).
      --disk-cache-gb: cap of that folder in GiB, also for the Mac app, which shares it (enables the cache unless
      --no-disk-session-cache is set). Without it, the folder keeps the cap it has, or gets 8 GiB.
      OpenAI POST /v1/chat/completions and /v1/responses, Anthropic POST /v1/messages (+ /count_tokens), GET /health, GET /v1/models.
"""
guard let cmd = args.first else { print(usage); exit(0) }
do {
    switch cmd {
    case "inspect":
        guard args.count >= 2 else { fail("inspect <model_dir>") }
        try inspect(args[1])
    case "bench-kernels":
        var iters = 50
        if let i = args.firstIndex(of: "--iters"), i + 1 < args.count, let n = Int(args[i + 1]) { iters = n }
        let base = args.contains("--baseline")
        try benchKernels(iters: iters, fastMoE: !base && !args.contains("--no-fast-moe"),
                         fastDraftHead: !base && !args.contains("--no-fast-draft-head"))
    case "bench-flash":
        var iters = 20
        if let i = args.firstIndex(of: "--iters"), i + 1 < args.count, let n = Int(args[i + 1]) { iters = n }
        try benchFlash(iters: iters)
    case "test-tokenize":
        guard args.count >= 3 else { fail("test-tokenize <model_dir> <prompt>") }
        try testTokenize(args[1], args[2...].joined(separator: " "))
    case "trace":
        guard args.count >= 2 else { fail("trace <model_dir> [--prompt TEXT | --ids ...]") }
        try trace(args[1], Array(args[2...]))
    case "generate":
        guard args.count >= 2 else { fail("generate <model_dir> --prompt TEXT") }
        try generate(args[1], Array(args[2...]))
    case "quality":
        guard args.count >= 2 else { fail("quality <model_dir> [--flash-turbo]") }
        try quality(args[1], Array(args.dropFirst(2)))
    case "record", "compare":
        try compareCommand(cmd, Array(args.dropFirst()))
    case "eval-flash":
        guard args.count >= 2 else { fail("eval-flash <model_dir>") }
        try evalFlash(args[1], Array(args[2...]))
    case "serve":
        guard args.count >= 2 else { fail("serve <model_dir> [--port 8766]") }
        try serve(args[1], Array(args[2...]))
    case "convert-voxtral":
        guard args.count >= 3 else { fail("convert-voxtral <mistral_dir> <output_dir>") }
        try convertVoxtral(args[1], args[2], args)
    case "transcribe":
        guard args.count >= 3 else { fail("transcribe <voxtral_dir> <audio file>...") }
        try transcribe(args[1], Array(args[2...]))
    case "synthetic-generate":
        try syntheticGenerate(tokens: args.count > 1 ? Int(args[1]) ?? 64 : 64)
    default:
        print(usage); exit(2)
    }
} catch {
    fail("\(error)")
}
