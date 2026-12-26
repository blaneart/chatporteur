import Foundation
import XCTest
@testable import ChatporteurCore

/// Installs a tiny model published the way Mistral publishes Nano, and runs it.
final class OriginalCheckpointTests: XCTestCase {
    private var dir = URL(fileURLWithPath: "/")
    private var index: URL { dir.appendingPathComponent(OriginalCheckpoint.indexName) }
    private var folder: URL { dir.appendingPathComponent("model") }
    private var packed: URL { folder.appendingPathComponent("packed_experts") }

    override func setUp() async throws {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }
    override func tearDown() async throws { try? FileManager.default.removeItem(at: dir) }

    // MARK: A published model

    /// Dense blocks have their own number, experts share the one of the attention block before them.
    private static let cfg: MistralModelConfig = {
        var c = MistralModelConfig.synthetic(pattern: "M-M*EME*E", hidden: 256, vocab: 512, experts: 32, topK: 4)
        c.vision = VisionConfig(hiddenSize: 64, intermediateSize: 96, numHiddenLayers: 2, numAttentionHeads: 2, headDim: 32,
                                imageSize: 56, patchSize: 14)
        return c
    }()
    private static let blocks: [(layer: Int, attention: Int, dense: Int?)] = [(0, 0, 1), (1, 2, nil), (2, 3, nil), (3, 5, nil), (4, 7, nil)]

    /// The engine's own tensors: every dense one BF16, every expert MXFP4.
    private static func reference() throws -> MemoryWeightStore {
        let c = cfg, s = MemoryWeightStore(context: TS.ctx), quantized = try SyntheticCheckpoint.build(config: c, context: TS.ctx, seed: 5)
        var rng = SplitMix64(seed: 6)
        for name in quantized.tensorNames where !name.hasSuffix(".scales") && !name.hasSuffix(".biases") {
            let (dtype, shape) = quantized.tensorShape(name)!
            if name.contains(".switch_mlp.") { continue }
            if dtype == .u32 {
                let module = String(name.dropLast(".weight".count))
                let columns = quantized.tensorShape(module + ".scales")!.shape.last! * 64
                try SyntheticCheckpoint.bf16(s, name, shape: [shape[0], columns], amp: 1.5 / Float(columns).squareRoot(), rng: &rng)
            } else {
                // Mistral stores these as BF16 too, except the router's biases.
                let keep = name.hasSuffix("router_biases")
                try s.add(name, dtype: keep ? .f32 : .bf16, shape: name.hasSuffix("conv1d.weight") ? Array(shape.prefix(2)) : shape,
                          bytes: UnsafeRawBufferPointer(start: try quantized.rawPointer(name), count: 0))
                let values = try quantized.floats(name)
                if keep { try s.add(name, dtype: .f32, shape: shape, array: values) } else {
                    try s.add(name, dtype: .bf16, shape: name.hasSuffix("conv1d.weight") ? Array(shape.prefix(2)) : shape,
                              array: values.map(BF16.fromFloat))
                }
            }
        }
        for p in c.layerSpecs.filter(\.isMoE).map({ "model.layers.\($0.index)" }) + ["mtp.layers.0"] {
            try SyntheticCheckpoint.mxfp4(s, "\(p).mlp.switch_mlp.w1", rows: c.moeIntermediateSize, cols: c.moeLatentSize,
                                          experts: c.nRoutedExperts, scaleExp: 121, rng: &rng)
            try SyntheticCheckpoint.mxfp4(s, "\(p).mlp.switch_mlp.w2", rows: c.moeLatentSize, cols: c.moeIntermediateSize,
                                          experts: c.nRoutedExperts, scaleExp: 119, rng: &rng)
        }
        try SyntheticCheckpoint.addVision(to: s, config: c)
        return s
    }

    /// `s` under Mistral's names, in Mistral's pieces.
    private static func published(_ s: MemoryWeightStore) throws -> [SafetensorsWriter.Entry] {
        let c = cfg
        var out: [SafetensorsWriter.Entry] = []
        func data(_ name: String) throws -> Data {
            let (dtype, shape) = s.tensorShape(name)!
            return Data(bytes: try s.rawPointer(name), count: shape.reduce(dtype.byteSize, *))
        }
        func copy(_ name: String, _ to: String) throws {
            let (dtype, shape) = s.tensorShape(name)!
            out.append(.init(name: to, dtype: dtype, shape: shape, data: try data(name)))
        }
        func split(_ name: String, _ parts: [(String, Int)]) throws {
            let (dtype, shape) = s.tensorShape(name)!, all = try data(name), row = all.count / shape[0]
            XCTAssertEqual(parts.reduce(0) { $0 + $1.1 }, shape[0])
            var start = 0
            for (to, rows) in parts {
                out.append(.init(name: to, dtype: dtype, shape: [rows] + shape.dropFirst(), data: Data(all[start * row..<(start + rows) * row])))
                start += rows
            }
        }
        func experts(_ from: String, _ to: String) throws {
            for w in ["w1", "w2"] {
                for (segment, published) in [("weight", "weight"), ("scales", "weight_scale")] {
                    let name = "\(from).mlp.switch_mlp.\(w).\(segment)", all = try data(name), size = all.count / c.nRoutedExperts
                    let rows = s.tensorShape(name)!.shape[1]
                    for e in 0..<c.nRoutedExperts {
                        out.append(.init(name: "\(to).experts.\(e).\(w).\(published)", dtype: .u8, shape: [rows, size / rows],
                                         data: Data(all[e * size..<(e + 1) * size])))
                    }
                }
            }
        }
        func moe(_ from: String, _ to: String) throws {
            try copy("\(from).mlp.gate.weight", "\(to).gate.weight")
            try copy("\(from).mlp.router_biases", "\(to).router_biases")
            for n in ["routed_expert_down_proj", "routed_expert_up_proj", "routed_expert_norm", "shared_experts.w1", "shared_experts.w2"] {
                try copy("\(from).mlp.\(n).weight", "\(to).\(n).weight")
            }
            try copy("\(from).mlp.shortcut_norm.weight", "\(to).shortcut_moe_pre_norm.weight")
            try experts(from, to)
        }
        func full(_ from: String, _ to: String) throws {
            try split("\(from).self_attn.qkv_proj.weight", [("\(to).attention.wq.weight", c.mqaQSize), ("\(to).attention.wk.weight", c.headDim),
                                                            ("\(to).attention.wv.weight", c.vHeadDim)])
            for n in ["q_input_norm.weight", "q_input_norm.bias", "wq_b.weight", "wk.weight", "weights_proj.weight", "k_norm.weight", "k_norm.bias"] {
                try copy("\(from).self_attn.indexer.\(n)", "\(to).attention.indexer.\(n)")
            }
        }
        func stream(_ from: String, _ to: String) throws {
            try copy("\(from).read_logit", "\(to).reader.read_logit")
            try copy("\(from).write_logit", "\(to).writer.write_logit")
            try copy("\(from).retention_logit", "\(to).writer.discount.retention_logit")
        }
        for (layer, block, dense) in blocks {
            let from = "model.layers.\(layer)", to = "layers.\(block)", spec = c.layerSpecs[layer]
            try copy("\(from).input_layernorm.weight", "\(to).attention_norm.weight")
            try copy("\(from).self_attn.o_proj.weight", "\(to).attention.wo.weight")
            try stream("\(from).attention_wide_residual", "\(to).attention_connection")
            if spec.isLinear {
                try split("\(from).self_attn.wqkv_gate.weight", [("\(to).attention.wq.weight", c.gdpQDim), ("\(to).attention.wk.weight", c.gdpKDim),
                                                                 ("\(to).attention.wv.weight", c.gdpVDim), ("\(to).attention.wo_gate.weight", c.gdpOutDim)])
                try split("\(from).self_attn.conv1d.weight", [("\(to).attention.q_conv1d.weight", c.gdpQDim), ("\(to).attention.k_conv1d.weight", c.gdpKDim),
                                                              ("\(to).attention.v_conv1d.weight", c.gdpVDim)])
                try split("\(from).self_attn.w_decay_beta.weight", [("\(to).attention.w_decay.weight", c.linearNumValueHeads),
                                                                    ("\(to).attention.w_beta.weight", c.linearNumValueHeads * c.linearNumHouseholder)])
                try copy("\(from).self_attn.A_log", "\(to).attention.decay.A_log")
                try copy("\(from).self_attn.dt_bias", "\(to).attention.decay.dt_bias")
                try copy("\(from).self_attn.o_norm.weight", "\(to).attention.o_norm.weight")
            } else { try full(from, to) }
            guard spec.ffn != .none else { continue }
            let own = "layers.\(dense ?? block)"
            try copy("\(from).post_attention_layernorm.weight", "\(own).ffn_norm.weight")
            try stream("\(from).ffn_wide_residual", "\(own).ffn_connection")
            if dense != nil {
                for w in ["w1", "w2"] { try copy("\(from).mlp.\(w).weight", "\(own).ffn.ffn.\(w).weight") }
            } else {
                try moe(from, own)
                try copy("\(from).mlp.shortcut_wide_residual.read_logit", "\(own).shortcut_moe_reader.read_logit")
            }
        }
        for (from, to) in [("model.embed_tokens.weight", "tok_embeddings.weight"), ("lm_head.weight", "output.weight"),
                           ("model.norm.weight", "norm.weight"), ("model.wide_residual_readout.read_logit", "wide_residual_readout.read_logit"),
                           ("mtp.eagle_linear.weight", "mtp_linear.weight"), ("mtp.norm.weight", "mtp_norm.weight"),
                           ("mtp.norm_e.weight", "mtp_norm_e.weight"), ("mtp.norm_h.weight", "mtp_norm_h.weight"),
                           ("mtp.layers.0.input_layernorm.weight", "mtp_layers.0.attention_norm.weight"),
                           ("mtp.layers.0.post_attention_layernorm.weight", "mtp_layers.0.ffn_norm.weight"),
                           ("mtp.layers.0.self_attn.o_proj.weight", "mtp_layers.0.attention.wo.weight")] { try copy(from, to) }
        try full("mtp.layers.0", "mtp_layers.0")
        try moe("mtp.layers.0", "mtp_layers.0")
        try vision(s, copy: copy, add: { out.append($0) })
        // Only Mistral's runtime uses these.
        out.append(.init(name: "layers.3.shared_experts.w1.qscale_weight", dtype: .f32, shape: [1, 4], data: Data(count: 16)))
        return out
    }

    private static func vision(_ s: MemoryWeightStore, copy: (String, String) throws -> Void,
                               add: (SafetensorsWriter.Entry) -> Void) throws {
        let v = cfg.vision!, D = v.hiddenSize
        func values(_ name: String) throws -> [UInt16] {
            Array(UnsafeRawBufferPointer(start: try s.rawPointer(name), count: s.tensorShape(name)!.shape.reduce(2, *)).bindMemory(to: UInt16.self))
        }
        func put(_ name: String, _ shape: [Int], _ v: [UInt16]) {
            add(.init(name: name, dtype: .bf16, shape: shape, data: v.withUnsafeBytes { Data($0) }))
        }
        try copy("vision_tower.ln_pre.weight", "vision_encoder.ln_pre.weight")
        let P = v.patchSize, conv = try values("vision_tower.patch_conv.weight")
        var planes = [UInt16](repeating: 0, count: conv.count)
        for o in 0..<D { for p in 0..<P * P { for c in 0..<3 { planes[(o * 3 + c) * P * P + p] = conv[(o * P * P + p) * 3 + c] } } }
        put("vision_encoder.patch_conv.weight", [D, 3, P, P], planes)
        for l in 0..<v.numHiddenLayers {
            let from = "vision_tower.transformer.layers.\(l)", to = "vision_encoder.transformer.layers.\(l)"
            for (a, b) in [("attention.q_proj", "attention.wq"), ("attention.k_proj", "attention.wk")] {
                // Rotary pairs lie side by side in Mistral's file.
                let rows = try values("\(from).\(a).weight"), half = v.headDim / 2
                var mixed: [UInt16] = []
                for h in 0..<v.numAttentionHeads { for r in 0..<half { for side in 0..<2 {
                    let row = h * v.headDim + side * half + r
                    mixed += rows[row * D..<(row + 1) * D]
                } } }
                put("\(to).\(b).weight", [D, D], mixed)
            }
            for (a, b) in [("attention.v_proj", "attention.wv"), ("attention.o_proj", "attention.wo"), ("attention_norm", "attention_norm"),
                           ("ffn_norm", "ffn_norm"), ("feed_forward.gate_proj", "feed_forward.w1"),
                           ("feed_forward.down_proj", "feed_forward.w2"), ("feed_forward.up_proj", "feed_forward.w3")] {
                try copy("\(from).\(a).weight", "\(to).\(b).weight")
            }
        }
        let m = "multi_modal_projector."
        try copy(m + "norm.weight", "pre_mm_projector_norm.weight")
        try copy(m + "patch_merger.merging_layer.weight", "patch_merger.merging_layer.weight")
        try copy(m + "linear_1.weight", "vision_language_adapter.w_in.weight")
        try copy(m + "linear_2.weight", "vision_language_adapter.w_out.weight")
    }

    /// Three files. One layer's experts, and the parts of some joined tensors, are spread over two of them.
    private func writeFiles(_ entries: [SafetensorsWriter.Entry]) throws -> [URL] {
        var groups: [[SafetensorsWriter.Entry]] = [[], [], []]
        for e in entries {
            let parts = e.name.split(separator: ".")
            let late = parts.count > 3 && parts[0] == "layers" && parts[1] == "5" && parts[2] == "experts" && Int(parts[3])! > 9
            groups[late || e.name.contains("attention.wk.") ? 1 : e.name.contains("conv1d") || e.name.hasPrefix("mtp") ? 2 : 0].append(e)
        }
        var map: [String: String] = [:]
        let files = try groups.enumerated().map { i, group in
            let url = dir.appendingPathComponent("consolidated-0000\(i + 1)-of-00003.safetensors")
            try SafetensorsWriter.write(group, to: url.path, dataStartModulo: 3)
            for e in group { map[e.name] = url.lastPathComponent }
            return url
        }
        try JSONSerialization.data(withJSONObject: ["weight_map": map]).write(to: index)
        return files
    }

    private func config() throws -> Data {
        let c = Self.cfg
        var o = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(c)) as? [String: Any])
        o["vision_config"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(c.vision))
        return try JSONSerialization.data(withJSONObject: o)
    }

    private func rest(_ file: URL) -> URL { dir.appendingPathComponent("rest-" + file.lastPathComponent) }

    private func install(_ files: [URL], shardBytes: Int = 1 << 20) throws {
        for file in files { try OriginalCheckpoint.unpack(file, index: index, rest: rest(file), packed: packed) }
        try OriginalCheckpoint.finish(index: index, rest: files.map(rest), folder: folder, config: config(), shardBytes: shardBytes)
    }

    // MARK: Tests

    func testEveryTensorArrivesUnchanged() throws {
        let s = try Self.reference(), files = try writeFiles(Self.published(s))
        try install(files)
        let reader = try SafetensorsReader(path: folder.path, skipVision: false)
        let streamed = Set(s.tensorNames.filter { $0.hasPrefix("model.") && $0.contains(".switch_mlp.") })
        XCTAssertEqual(Set(reader.tensorNames), Set(s.tensorNames).subtracting(streamed))
        for name in reader.tensorNames {
            let t = try reader.info(name), (dtype, shape) = s.tensorShape(name)!
            XCTAssertEqual(t.dtype, dtype, name)
            XCTAssertEqual(t.shape, shape, name)
            XCTAssertEqual(memcmp(try reader.rawPointer(name), try s.rawPointer(name), t.byteCount), 0, name)
            if !(t.shape.count == 1) { XCTAssertEqual(t.fileOffset % 16, 0, "\(name) can't be read in place") }
        }
        XCTAssertGreaterThan(Set(try reader.tensorNames.map { try reader.info($0).shard }).count, 2)
        for shard in Set(try reader.tensorNames.map { try reader.info($0).shard }) {
            let vision = Set(try reader.tensorNames.filter { try reader.info($0).shard == shard }.map { name in
                SafetensorsReader.visionPrefixes.contains { name.hasPrefix($0) }
            })
            XCTAssertEqual(vision.count, 1, "the image encoder shares \(shard)")
        }

        let manifest = try PackedManifest.load(directory: packed.path)
        XCTAssertEqual(manifest.layerIndices, Self.cfg.layerSpecs.filter(\.isMoE).map(\.index))
        for layer in manifest.layerIndices {
            let l = try XCTUnwrap(manifest.layer(layer)), data = try Data(contentsOf: packed.appendingPathComponent(l.file))
            for segment in l.segments {
                let whole = try s.rawPointer("model.layers.\(layer).mlp.switch_mlp.\(segment.name)")
                for e in 0..<l.numExperts {
                    let start = l.fileOffset(expert: e) + segment.offset
                    XCTAssertEqual(data[start..<start + segment.nbytes], Data(bytes: whole + e * segment.nbytes, count: segment.nbytes),
                                   "layer \(layer) expert \(e) \(segment.name)")
                }
            }
        }
        XCTAssertTrue(PackedExperts.isOnlyCopyOfExperts(inModel: folder.path))
    }

    /// The installed folder writes what the same weights write when they are all in memory.
    func testTheEngineRunsIt() throws {
        let s = try Self.reference()
        try install(writeFiles(Self.published(s)))
        let cfg = try MistralModelConfig.load(path: folder.path)
        func reply(_ weights: WeightStore, packed: String?, mtp: Bool) throws -> [Int] {
            var o = EngineOptions()
            o.maxContext = 512
            o.maxBatchRows = 8
            o.lmHeadPasses = 4
            o.packedExpertsDirectory = packed
            o.hotSlots = 6
            var g = GenerationOptions(maxTokens: 24, useMTP: mtp)
            g.stopOnEOS = false
            let engine = try MistralEngine(config: cfg, weights: weights, options: o, context: TS.ctx)
            XCTAssertTrue(engine.hasMTP)
            return try engine.generateTokens(prompt: (0..<21).map { ($0 * 53 + 11) % 512 }, options: g).tokens
        }
        let expected = try reply(s, packed: nil, mtp: false)
        XCTAssertEqual(expected.count, 24)
        XCTAssertGreaterThan(Set(expected).count, 3)
        for mtp in [false, true] {
            let store = SafetensorsWeightStore(reader: try SafetensorsReader(path: folder.path), context: TS.ctx)
            XCTAssertEqual(try reply(store, packed: packed.path, mtp: mtp), expected, "drafts: \(mtp)")
        }
    }

    /// Quitting while a file is taken apart means doing that file again.
    func testAFileCanBeUnpackedTwice() throws {
        let files = try writeFiles(Self.published(Self.reference()))
        try OriginalCheckpoint.unpack(files[1], index: index, rest: rest(files[1]), packed: packed)
        try install(files)
        let once = try Data(contentsOf: packed.appendingPathComponent("layer_03.bin"))
        try OriginalCheckpoint.unpack(files[0], index: index, rest: rest(files[0]), packed: packed)
        XCTAssertEqual(try Data(contentsOf: packed.appendingPathComponent("layer_03.bin")), once)
    }

    func testMissingAndUnknownTensorsAreRejected() throws {
        let entries = try Self.published(Self.reference())
        var files = try writeFiles(entries)
        for file in files { try OriginalCheckpoint.unpack(file, index: index, rest: rest(file), packed: packed) }
        XCTAssertThrowsError(try OriginalCheckpoint.finish(index: index, rest: files.dropLast().map(rest), folder: folder, config: config()))
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.appendingPathComponent("model.safetensors.index.json").path))

        files = try writeFiles(entries.filter { $0.name != "layers.5.experts.31.w2.weight_scale" })
        XCTAssertThrowsError(try install(files), "an incomplete expert")
        files = try writeFiles(entries + [.init(name: "layers.5.attention.new.weight", dtype: .bf16, shape: [8], data: Data(count: 16))])
        XCTAssertThrowsError(try install(files), "a tensor the engine doesn't know")
        // The index lists a tensor that the file lacks.
        try writeFiles(entries).forEach { _ in }
        try SafetensorsWriter.write(Array(entries.prefix(3)), to: files[0].path)
        XCTAssertThrowsError(try OriginalCheckpoint.unpack(files[0], index: index, rest: rest(files[0]), packed: packed))
    }

    func testTheConfigurationIsNanos() throws {
        let c = try MistralModelConfig.parse(data: OriginalCheckpoint.config)
        XCTAssertEqual(c.numHiddenLayers, 40)
        XCTAssertEqual(c.layerSpecs.filter(\.isMoE).count, 28)
        XCTAssertEqual(c.layerSpecs.filter(\.hasIndexer).map(\.index), [3, 7, 12, 17, 22, 27, 32, 36])
        XCTAssertEqual(c.mtp?.depth, 3)
        XCTAssertTrue(c.supportsFP8Cache)
        XCTAssertEqual(c.vision?.numHiddenLayers, 30)
        XCTAssertNil(c.defaultQuant)
        guard let path = ProcessInfo.processInfo.environment["CHATPORTEUR_NANO_CONFIG"] else { return }
        // Against the converted checkpoint's config.json, which only adds how its weights are quantized.
        var other = try MistralModelConfig.parse(data: Data(contentsOf: URL(fileURLWithPath: path)))
        other.defaultQuant = nil
        other.quantOverrides = [:]
        XCTAssertEqual(c, other)
    }

    /// What the app says about memory. Mistral's text weights without the streamed experts take 11,865,706,942 bytes.
    func testWhichMacsHaveRoomForNano() throws {
        let c = try MistralModelConfig.parse(data: OriginalCheckpoint.config)
        let layers = c.layerSpecs.filter(\.isMoE).map(\.index)
        let manifest = PackedManifest(layers: Dictionary(uniqueKeysWithValues: layers.map {
            ($0, OriginalCheckpoint.layout(layer: $0, experts: c.nRoutedExperts, inputDims: c.moeLatentSize, hiddenDims: c.moeIntermediateSize))
        }))
        XCTAssertEqual(manifest.totalBytes, 28 * 512 * 816 * 4096)
        func hotSlots(budget: Double, context: Int) -> Int? {
            PackedExperts.feasiblePerLayerHotSlots(
                ramBudgetGB: budget, config: c, manifest: manifest, nonStreamedBytes: 11_865_706_942,
                coldSlots: PackedExperts.defaultColdSlots(config: c, manifest: manifest), sharedColdSlab: false, earlyBoost: 1.5,
                headroomBytes: PackedExperts.headroomBytes(forKVCacheBytes: c.kvCacheBytes(maxContext: context, fp8: true)))
                .map { $0.values.reduce(0, +) / layers.count }
        }
        // 48 GB, 36 GB and 32 GB of memory: three quarters are for the GPU, and 2 GiB of that are left free.
        XCTAssertGreaterThan(try XCTUnwrap(hotSlots(budget: 32, context: 131_072)), 100)
        XCTAssertNotNil(hotSlots(budget: 25, context: 32_768))
        XCTAssertNil(hotSlots(budget: 19, context: 32_768))
    }

    /// `CHATPORTEUR_NANO_HEADERS` is a JSON file with every tensor of Mistral's files and of the 2-bit checkpoint:
    /// `{"original": {name: [dtype, shape]}, "converted": {...}}`.
    func testEveryPublishedTensorHasAPlace() throws {
        guard let path = ProcessInfo.processInfo.environment["CHATPORTEUR_NANO_HEADERS"] else {
            throw XCTSkip("Set CHATPORTEUR_NANO_HEADERS to compare with the published files")
        }
        let all = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as? [String: [String: [Any]]])
        let original = try XCTUnwrap(all["original"]), converted = try XCTUnwrap(all["converted"])
        let names = OriginalCheckpoint.Names(original.keys)
        var rows: [String: Int] = [:], experts: [Int: Set<String>] = [:], dropped = 0
        for (name, value) in original {
            switch try names.target(name) {
            case .dropped: dropped += 1
            case .expert(let layer, let e, let segment): experts[layer, default: []].insert("\(e).\(segment)")
            case .tensor(let target, _): rows[target, default: 0] += target.contains(".switch_mlp.") ? 1 : (value[1] as! [Int])[0]
            }
        }
        let modules = converted.filter { !$0.key.hasSuffix(".scales") && !$0.key.hasSuffix(".biases") || $0.key.contains("mtp.layers.0.mlp.switch_mlp") }
        let resident = modules.filter { !($0.key.contains(".model.layers.") && $0.key.contains(".switch_mlp.")) }
        XCTAssertEqual(Set(rows.keys), Set(resident.keys))
        for (name, value) in resident { XCTAssertEqual(rows[name], (value[1] as! [Int])[0], name) }
        XCTAssertEqual(experts.count, 28)
        XCTAssertTrue(experts.values.allSatisfy { $0.count == 512 * 4 })
        XCTAssertEqual(Set(experts.keys), Set(modules.keys.filter { $0.contains(".model.layers.") && $0.contains(".switch_mlp.w1.weight") }
            .compactMap { Int($0.split(separator: ".")[3]) }))
        XCTAssertGreaterThan(dropped, 0)
    }
}
