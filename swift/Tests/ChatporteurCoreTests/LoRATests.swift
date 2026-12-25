import Foundation
import Metal
import Synchronization
import XCTest
@testable import ChatporteurCore

final class LoRATests: XCTestCase {
    private func bf16Data(_ floats: [Float]) -> Data {
        let raw = floats.map(BF16.fromFloat)
        return raw.withUnsafeBytes { Data($0) }
    }

    func testLoRAKernelMatchesCPUReference() throws {
        let ctx = try MetalContext.shared()
        var rng = SplitMix64(seed: 42)
        let inDim = 131
        let outDim = 97
        let outStride = 160
        let outOffset = 19
        let xStride = 140
        let scale: Float = 0.75

        for rank in [1, 7, 16, 24] {
            for rows in [1, 4, 17] {
                let xArr = (0..<(rows * xStride)).map { _ in rng.symmetric(0.8) }
                let aArr = (0..<(rank * inDim)).map { _ in BF16.toFloat(BF16.fromFloat(rng.symmetric(0.5))) }
                let bArr = (0..<(outDim * rank)).map { _ in BF16.toFloat(BF16.fromFloat(rng.symmetric(0.5))) }
                var baseOut = (0..<(rows * outStride)).map { _ in rng.symmetric(1.0) }

                let xBuf = try ctx.makeBuffer(array: xArr, label: "x")
                let aBuf = try ctx.makeBuffer(array: aArr.map(BF16.fromFloat), label: "a")
                let bBuf = try ctx.makeBuffer(array: bArr.map(BF16.fromFloat), label: "b")
                let midBuf = try ctx.makeBuffer(length: rows * rank * 4, label: "mid")
                let outBuf = try ctx.makeBuffer(array: baseOut, label: "out")

                let cb = ctx.queue.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                let ke = KernelEncoder(context: ctx, encoder: enc)
                try ke.loraDownBF16(x: BufferRef(xBuf), a: BufferRef(aBuf), mid: BufferRef(midBuf),
                                    rows: rows, inDim: inDim, rank: rank, xStride: xStride)
                try ke.loraUpAddBF16(mid: BufferRef(midBuf), b: BufferRef(bBuf), out: BufferRef(outBuf),
                                     rows: rows, rank: rank, outDim: outDim, outStride: outStride,
                                     outOffset: outOffset, scale: scale)
                enc.endEncoding()
                MetalContext.commitAndWait(cb, lowLatency: false)

                // CPU reference
                for m in 0..<rows {
                    var mid = [Float](repeating: 0, count: rank)
                    for r in 0..<rank {
                        var acc: Float = 0
                        for k in 0..<inDim { acc += xArr[m * xStride + k] * aArr[r * inDim + k] }
                        mid[r] = acc
                    }
                    for o in 0..<outDim {
                        var acc: Float = 0
                        for r in 0..<rank { acc += mid[r] * bArr[o * rank + r] }
                        baseOut[m * outStride + outOffset + o] += scale * acc
                    }
                }

                let got = outBuf.contents().assumingMemoryBound(to: Float.self)
                var maxErr: Float = 0
                for i in 0..<(rows * outStride) {
                    maxErr = max(maxErr, abs(got[i] - baseOut[i]))
                }
                XCTAssertLessThan(maxErr, 1e-4, "rank=\(rank) rows=\(rows) maxErr=\(maxErr)")
            }
        }
    }

    func testLoRAAdapterMappingHFAndMegatron() throws {
        let ctx = try MetalContext.shared()
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lora-map-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        // Nano-compatible config with real 71-char hybridLayerPattern (`*` at slots 5, 12, 21, 30, 39, 48, 57, 64).
        let nanoPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        let cfg = MistralModelConfig.synthetic(pattern: nanoPattern, hidden: 256, vocab: 512, experts: 16, topK: 2, withMTP: false)

        // Verify pattern map matches Nano's documented Megatron slots -> decoder indices.
        let (mixerMap, _, fullSlots) = LoadedLoRAAdapter.buildPatternMaps(nanoPattern)
        let expectedSlots = [5: 3, 12: 7, 21: 12, 30: 17, 39: 22, 48: 27, 57: 32, 64: 36]
        XCTAssertEqual(fullSlots, Set(expectedSlots.keys))
        for (slot, dec) in expectedSlots {
            XCTAssertEqual(mixerMap[slot], dec, "slot \(slot) should map to decoder layer \(dec)")
        }

        // 1. Megatron naming (`layers.5.attention.wq` & `layers.64.attention.wo`) + rsLoRA config.
        let r = 8
        let megatronDir = dir.appendingPathComponent("megatron")
        try FileManager.default.createDirectory(at: megatronDir, withIntermediateDirectories: true)
        let megatronEntries: [SafetensorsWriter.Entry] = [
            .init(name: "layers.5.attention.wq.lora_A.weight", dtype: .bf16, shape: [r, cfg.hiddenSize], data: bf16Data([Float](repeating: 0.01, count: r * cfg.hiddenSize))),
            .init(name: "layers.5.attention.wq.lora_B.weight", dtype: .bf16, shape: [cfg.mqaQSize, r], data: bf16Data([Float](repeating: 0.02, count: cfg.mqaQSize * r))),
            .init(name: "layers.64.attention.wo.lora_A.weight", dtype: .bf16, shape: [r, cfg.numAttentionHeads * cfg.vHeadDim], data: bf16Data([Float](repeating: 0.01, count: r * cfg.numAttentionHeads * cfg.vHeadDim))),
            .init(name: "layers.64.attention.wo.lora_B.weight", dtype: .bf16, shape: [cfg.hiddenSize, r], data: bf16Data([Float](repeating: 0.02, count: cfg.hiddenSize * r))),
        ]
        try SafetensorsWriter.write(megatronEntries, to: megatronDir.appendingPathComponent("adapter_model.safetensors").path)
        let rsCfg = LoRAConfig(r: r, loraAlpha: 16, useRSLoRA: true)
        try JSONEncoder().encode(rsCfg).write(to: megatronDir.appendingPathComponent("adapter_config.json"))

        let meg = try LoadedLoRAAdapter.load(directory: megatronDir.path, config: cfg, context: ctx)
        XCTAssertEqual(meg.matchedCount, 2)
        XCTAssertEqual(meg.skippedCount, 0)
        XCTAssertNotNil(meg.projections[.mqaQ(3)])
        XCTAssertNotNil(meg.projections[.mqaO(36)])
        XCTAssertEqual(meg.projections[.mqaQ(3)]!.baseScale, 16.0 / Float(r).squareRoot(), accuracy: 1e-5)

        // 2. HF naming (`base_model.model.model.layers.3.self_attn.{q,k,v,o}_proj`) + F32 weights + mismatched skip.
        let hfDir = dir.appendingPathComponent("hf")
        try FileManager.default.createDirectory(at: hfDir, withIntermediateDirectories: true)
        func f32Data(_ n: Int) -> Data { [Float](repeating: 0.01, count: n).withUnsafeBytes { Data($0) } }
        let hfEntries: [SafetensorsWriter.Entry] = [
            .init(name: "base_model.model.model.layers.3.self_attn.q_proj.lora_A.default.weight", dtype: .f32, shape: [4, cfg.hiddenSize], data: f32Data(4 * cfg.hiddenSize)),
            .init(name: "base_model.model.model.layers.3.self_attn.q_proj.lora_B.default.weight", dtype: .f32, shape: [cfg.mqaQSize, 4], data: f32Data(cfg.mqaQSize * 4)),
            .init(name: "base_model.model.model.layers.3.self_attn.k_proj.lora_A.default.weight", dtype: .f32, shape: [4, cfg.hiddenSize], data: f32Data(4 * cfg.hiddenSize)),
            .init(name: "base_model.model.model.layers.3.self_attn.k_proj.lora_B.default.weight", dtype: .f32, shape: [cfg.numKeyValueHeads * cfg.headDim, 4], data: f32Data(cfg.numKeyValueHeads * cfg.headDim * 4)),
            .init(name: "base_model.model.model.layers.3.self_attn.v_proj.lora_A.default.weight", dtype: .f32, shape: [4, cfg.hiddenSize], data: f32Data(4 * cfg.hiddenSize)),
            .init(name: "base_model.model.model.layers.3.self_attn.v_proj.lora_B.default.weight", dtype: .f32, shape: [cfg.numKeyValueHeads * cfg.vHeadDim, 4], data: f32Data(cfg.numKeyValueHeads * cfg.vHeadDim * 4)),
            .init(name: "base_model.model.model.layers.3.self_attn.o_proj.lora_A.default.weight", dtype: .f32, shape: [4, cfg.numAttentionHeads * cfg.vHeadDim], data: f32Data(4 * cfg.numAttentionHeads * cfg.vHeadDim)),
            .init(name: "base_model.model.model.layers.3.self_attn.o_proj.lora_B.default.weight", dtype: .f32, shape: [cfg.hiddenSize, 4], data: f32Data(cfg.hiddenSize * 4)),
            // Wrong shape should be skipped gracefully.
            .init(name: "base_model.model.model.layers.7.self_attn.q_proj.lora_A.default.weight", dtype: .f32, shape: [4, 99], data: f32Data(4 * 99)),
            .init(name: "base_model.model.model.layers.7.self_attn.q_proj.lora_B.default.weight", dtype: .f32, shape: [99, 4], data: f32Data(99 * 4)),
        ]
        try SafetensorsWriter.write(hfEntries, to: hfDir.appendingPathComponent("adapter_weights.safetensors").path)
        let hf = try LoadedLoRAAdapter.load(directory: hfDir.path, config: cfg, context: ctx)
        XCTAssertEqual(hf.matchedCount, 4)
        XCTAssertEqual(hf.skippedCount, 1)
        XCTAssertNotNil(hf.projections[.mqaQ(3)])
        XCTAssertNotNil(hf.projections[.mqaK(3)])
        XCTAssertNotNil(hf.projections[.mqaV(3)])
        XCTAssertNotNil(hf.projections[.mqaO(3)])

        // 3. All-mismatched adapter throws cleanly.
        let badDir = dir.appendingPathComponent("bad")
        try FileManager.default.createDirectory(at: badDir, withIntermediateDirectories: true)
        let badEntries: [SafetensorsWriter.Entry] = [
            .init(name: "layers.3.self_attn.q_proj.lora_A.weight", dtype: .f32, shape: [4, 17], data: f32Data(4 * 17)),
            .init(name: "layers.3.self_attn.q_proj.lora_B.weight", dtype: .f32, shape: [17, 4], data: f32Data(17 * 4)),
        ]
        try SafetensorsWriter.write(badEntries, to: badDir.appendingPathComponent("adapter_model.safetensors").path)
        XCTAssertThrowsError(try LoadedLoRAAdapter.load(directory: badDir.path, config: cfg, context: ctx))
    }

    func testCatalogLinearAttentionProjectionsMatchFusedAdapter() throws {
        let ctx = try MetalContext.shared()
        let cfg = MistralModelConfig.synthetic(pattern: "M-M*E", withMTP: false)
        let store = try SyntheticCheckpoint.build(config: cfg, context: ctx)
        var options = EngineOptions()
        options.maxContext = 256
        options.loadMTP = false
        let engine = try MistralEngine(config: cfg, weights: store, options: options, context: ctx)
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        // Use the same A and corresponding rows of B for each layout of the linear attention layer.
        let rank = 4
        let width = cfg.gdpConvDim + cfg.gdpOutDim
        var rng = SplitMix64(seed: 324)
        let a = bf16Data((0..<(rank * cfg.hiddenSize)).map { _ in rng.symmetric(0.25) })
        let b = (0..<(rank * width)).map { _ in rng.symmetric(0.25) }
        func logits() throws -> [Float] {
            try XCTUnwrap(engine.debugTrace(tokens: [1, 7, 13, 29]).first { $0.name == "logits" }?.values)
        }
        func evaluate(_ modules: [(String, Int)]) throws -> [Float] {
            var entries = [SafetensorsWriter.Entry]()
            var offset = 0
            for (module, rows) in modules {
                let base = "base_model.model.model.language_model.layers.0.\(module)"
                let end = offset + rows * rank
                entries.append(.init(name: "\(base).lora_A.weight", dtype: .bf16, shape: [rank, cfg.hiddenSize], data: a))
                entries.append(.init(name: "\(base).lora_B.weight", dtype: .bf16, shape: [rows, rank],
                                     data: bf16Data(Array(b[offset..<end]))))
                offset = end
            }
            try SafetensorsWriter.write(entries, to: dir.appendingPathComponent("adapter_model.safetensors").path)
            let adapter = try LoadedLoRAAdapter.load(directory: dir.path, config: cfg, context: ctx)
            XCTAssertEqual(adapter.matchedCount, modules.count)
            XCTAssertEqual(adapter.skippedCount, 0)
            try engine.setLoRA(adapter)
            return try logits()
        }

        let base = try logits()
        let fused = try evaluate([("self_attn.wqkv_gate", width)])
        XCTAssertNotEqual(fused, base)
        let split = try evaluate([("mixer.q_proj", cfg.gdpQDim), ("mixer.k_proj", cfg.gdpKDim),
                                  ("mixer.v_proj", cfg.gdpVDim), ("self_attn.in_proj_z", cfg.gdpOutDim)])
        let combined = try evaluate([("self_attn.in_proj_qkv", cfg.gdpConvDim), ("self_attn.in_proj_z", cfg.gdpOutDim)])
        XCTAssertEqual(split, fused)
        XCTAssertEqual(combined, fused)
    }

    func testEngineHotSwapLoRAAndPrefixCacheIsolation() throws {
        let ctx = try MetalContext.shared()
        let cfg = MistralModelConfig.synthetic(pattern: "M-M*E", hidden: 256, vocab: 512, experts: 64, topK: 4, withMTP: false)
        let store = try SyntheticCheckpoint.build(config: cfg, context: ctx)
        var eo = EngineOptions()
        eo.maxContext = 256
        eo.loadMTP = false
        let engine = try MistralEngine(config: cfg, weights: store, options: eo, context: ctx)

        let tokens = [1, 7, 13, 29]
        let baseChecksum = engine.sessionChecksum
        let baseLogits = try XCTUnwrap(engine.debugTrace(tokens: tokens).first(where: { $0.name == "logits" })?.values)

        // Build a synthetic LoRA on layer 2 (the `*` MQA layer in "M-M*E").
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lora-eng-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        var rng = SplitMix64(seed: 123)
        let r = 8
        let aData = bf16Data((0..<(r * cfg.numAttentionHeads * cfg.vHeadDim)).map { _ in rng.symmetric(0.8) })
        let bData = bf16Data((0..<(cfg.hiddenSize * r)).map { _ in rng.symmetric(0.8) })
        let entries: [SafetensorsWriter.Entry] = [
            .init(name: "model.layers.2.self_attn.o_proj.lora_A.weight", dtype: .bf16, shape: [r, cfg.numAttentionHeads * cfg.vHeadDim], data: aData),
            .init(name: "model.layers.2.self_attn.o_proj.lora_B.weight", dtype: .bf16, shape: [cfg.hiddenSize, r], data: bData),
        ]
        try SafetensorsWriter.write(entries, to: dir.appendingPathComponent("adapter_model.safetensors").path)
        try JSONEncoder().encode(LoRAConfig(r: r, loraAlpha: Float(r) * 2)).write(to: dir.appendingPathComponent("adapter_config.json"))

        let adapter = try LoadedLoRAAdapter.load(directory: dir.path, config: cfg, context: ctx)
        try engine.setLoRA(adapter, scale: 1.0)
        let loraChecksum = engine.sessionChecksum
        XCTAssertNotEqual(baseChecksum, loraChecksum, "Active LoRA must isolate prefix cache checksums")

        let loraLogits = try XCTUnwrap(engine.debugTrace(tokens: tokens).first(where: { $0.name == "logits" })?.values)
        var maxDiff: Float = 0
        for i in 0..<baseLogits.count { maxDiff = max(maxDiff, abs(loraLogits[i] - baseLogits[i])) }
        XCTAssertGreaterThan(maxDiff, 1e-3, "LoRA scale=1.0 should visibly alter logits")

        // scale=0.0 matches base bit-for-bit and restores base checksum.
        engine.setLoRAScale(0.0)
        XCTAssertEqual(engine.sessionChecksum, baseChecksum)
        let zeroScaleLogits = try XCTUnwrap(engine.debugTrace(tokens: tokens).first(where: { $0.name == "logits" })?.values)
        XCTAssertEqual(zeroScaleLogits, baseLogits, "LoRA scale=0.0 must match base bit-for-bit")

        // Detaching restores base bit-for-bit.
        try engine.setLoRA(nil, scale: 0)
        XCTAssertEqual(engine.sessionChecksum, baseChecksum)
        let detachedLogits = try XCTUnwrap(engine.debugTrace(tokens: tokens).first(where: { $0.name == "logits" })?.values)
        XCTAssertEqual(detachedLogits, baseLogits, "Detached LoRA must match base bit-for-bit")
    }

    // MARK: Changing the adapter of a running engine

    /// An adapter strong enough to change the synthetic model's replies. The seed only decides the weights, so adapters with
    /// different seeds have the same names, shapes and file size.
    private func adapter(seed: UInt64, alpha: Float = 16) throws -> LoadedLoRAAdapter {
        let cfg = EngineTests.cfg, r = 8, inDim = cfg.numAttentionHeads * cfg.vHeadDim
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lora-seed-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let module = "model.layers.\(try XCTUnwrap(cfg.layerSpecs.firstIndex { !$0.isLinear })).self_attn.o_proj"
        var rng = SplitMix64(seed: seed)
        let a = bf16Data((0..<(r * inDim)).map { _ in rng.symmetric(0.7) })
        let b = bf16Data((0..<(cfg.hiddenSize * r)).map { _ in rng.symmetric(0.7) })
        try SafetensorsWriter.write([
            .init(name: "\(module).lora_A.weight", dtype: .bf16, shape: [r, inDim], data: a),
            .init(name: "\(module).lora_B.weight", dtype: .bf16, shape: [cfg.hiddenSize, r], data: b),
        ], to: dir.appendingPathComponent("adapter_model.safetensors").path)
        try JSONEncoder().encode(LoRAConfig(r: r, loraAlpha: alpha)).write(to: dir.appendingPathComponent("adapter_config.json"))
        return try LoadedLoRAAdapter.load(directory: dir.path, config: cfg, context: TS.ctx)
    }

    private func makeChatEngine(_ adapter: LoadedLoRAAdapter?, scale: Float = 1) throws -> MistralEngine {
        var o = EngineOptions()
        o.maxContext = 512
        o.maxBatchRows = 32
        o.lmHeadPasses = 4
        o.pinResidency = false
        let engine = try MistralEngine(config: EngineTests.cfg, weights: EngineTests.store, options: o, context: TS.ctx)
        try engine.setLoRA(adapter, scale: scale)
        return engine
    }

    private var chatOptions: GenerationOptions {
        var o = GenerationOptions(maxTokens: 24, useMTP: true)
        o.stopOnEOS = false
        o.usePrefixCache = true
        return o
    }

    private func reply(_ engine: MistralEngine, to prompt: [Int]) throws -> (tokens: [Int], cached: Int) {
        let r = try engine.generateTokens(prompt: prompt, options: chatOptions)
        return (r.tokens, r.telemetry.cachedPrefixTokens)
    }

    private func chatPrompt(_ seed: Int) -> [Int] { (0..<100).map { ($0 * 53 + seed * 97 + 11) % 512 } }

    /// What the engine keeps of a chat was computed with the adapter of that time, so another one can't continue from it.
    func testRepliesAfterAdapterChangesMatchAFreshEngine() throws {
        let a = try adapter(seed: 1), b = try adapter(seed: 2)
        let changes: [(name: String, before: LoadedLoRAAdapter?, after: LoadedLoRAAdapter?, scale: Float)] = [
            ("equip", nil, a, 1), ("unequip", a, nil, 1), ("another adapter", a, b, 1), ("strength", a, a, 0.5),
        ]
        for change in changes {
            for seed in 1...4 {
                let prompt = chatPrompt(seed), what = "\(change.name), prompt \(seed)"
                let engine = try makeChatEngine(change.before)
                _ = try reply(engine, to: prompt)
                XCTAssertGreaterThan(try reply(engine, to: prompt).cached, 0, "\(what): Retry reads the prompt from the cache")
                if change.name == "strength" {
                    engine.setLoRAScale(change.scale)
                } else {
                    try engine.setLoRA(change.after, scale: change.scale)
                }
                let changed = try reply(engine, to: prompt)
                XCTAssertEqual(changed.cached, 0, what)
                XCTAssertEqual(changed.tokens, try reply(makeChatEngine(change.after, scale: change.scale), to: prompt).tokens, what)
                XCTAssertGreaterThan(try reply(engine, to: prompt).cached, 0, "\(what): the cache works again")
            }
        }
    }

    func testFingerprintFollowsTheWeights() throws {
        let a = try adapter(seed: 1)
        XCTAssertEqual(try adapter(seed: 1).fingerprint, a.fingerprint, "the same adapter in another folder")
        XCTAssertNotEqual(try adapter(seed: 2).fingerprint, a.fingerprint, "other weights with the same shapes and file size")
        XCTAssertNotEqual(try adapter(seed: 1, alpha: 8).fingerprint, a.fingerprint, "the same weights, scaled differently")
    }

    /// The strength slider runs on the main thread, so setting it must not wait for a reply.
    func testStrengthCanBeSetDuringAReply() throws {
        let a = try adapter(seed: 1), prompt = chatPrompt(1), options = chatOptions
        let engine = try makeChatEngine(a)
        let polls = Mutex(0), tokens = Mutex<[Int]>([])
        let halfway = DispatchSemaphore(value: 0), goOn = DispatchSemaphore(value: 0)
        let finished = expectation(description: "the reply finishes")
        DispatchQueue.global().async {
            let r = try? engine.generateTokens(prompt: prompt, options: options, isCancelled: {
                if polls.withLock({ $0 += 1; return $0 }) == 10 { halfway.signal(); goOn.wait() }
                return false
            })
            tokens.withLock { $0 = r?.tokens ?? [] }
            finished.fulfill()
        }
        XCTAssertEqual(halfway.wait(timeout: .now() + 30), .success)
        let set = expectation(description: "the strength is set in the middle of the reply")
        DispatchQueue.global().async { engine.setLoRAScale(0.5); set.fulfill() }
        wait(for: [set], timeout: 5)
        goOn.signal()
        wait(for: [finished], timeout: 30)
        XCTAssertEqual(tokens.withLock { $0 }, try reply(makeChatEngine(a), to: prompt).tokens, "that reply keeps its strength")
        XCTAssertEqual(try reply(engine, to: prompt).tokens, try reply(makeChatEngine(a, scale: 0.5), to: prompt).tokens,
                       "the next one has the new strength")
    }

    func testTheMostSpecificPatternSetsTheScale() {
        let config = LoRAConfig(r: 8, loraAlpha: 8, rankPattern: ["q_proj": 4, "layers.3.self_attn.q_proj": 2],
                                alphaPattern: ["q_proj": 16, "layers.3.self_attn.q_proj": 32])
        for _ in 0..<20 {
            // A new dictionary each time, because the order depends on the instance.
            var c = config
            c.rankPattern = Dictionary(uniqueKeysWithValues: config.rankPattern.shuffled())
            c.alphaPattern = Dictionary(uniqueKeysWithValues: config.alphaPattern.shuffled())
            XCTAssertEqual(c.effectiveScale(for: "model.layers.3.self_attn.q_proj", actualRank: 8), 16)
            XCTAssertEqual(c.effectiveScale(for: "model.layers.4.self_attn.q_proj", actualRank: 8), 4)
            XCTAssertEqual(c.effectiveScale(for: "model.layers.4.self_attn.v_proj", actualRank: 8), 1)
        }
    }
}
