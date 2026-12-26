import Darwin
import Foundation

/// Turns the checkpoint Mistral publishes for Nano into a folder the engine loads. No weight is rounded or converted: the
/// 4-bit (MXFP4) experts go into the pack that is streamed from the SSD, and everything else stays BF16. Tensors only get
/// other names, and some are joined.
///
/// Mistral's `qscale_weight` tensors are left out. Its own runtime uses them to round some dense weights to FP8, which this
/// engine doesn't do.
///
/// The files are large, so they are taken one at a time: `unpack` each one, delete it, and `finish` after the last.
public enum OriginalCheckpoint {
    public static let indexName = "consolidated.safetensors.index.json"
    static let expertBits = 4, expertGroup = 32

    // MARK: Names

    /// What becomes of a published tensor.
    enum Target: Equatable {
        /// Part `order` of the engine's tensor `name`. Most tensors have one part.
        case tensor(String, order: Int = 0)
        /// A routed expert of the main layers.
        case expert(layer: Int, expert: Int, segment: String)
        case dropped
    }

    /// Mistral gives a dense feed-forward block its own number and keeps experts with the attention block before them. The
    /// engine counts attention blocks, and whatever follows one belongs to its layer.
    struct Names {
        /// Published block number to engine layer.
        private var layers: [Int: Int] = [:]
        private var linear: Set<Int> = []

        init(_ published: some Sequence<String>) {
            var attention = Set<Int>(), blocks = Set<Int>()
            for name in published {
                let parts = name.split(separator: ".", maxSplits: 2)
                guard parts.count == 3, parts[0] == "layers", let block = Int(parts[1]) else { continue }
                blocks.insert(block)
                if parts[2] == "attention_norm.weight" { attention.insert(block) }
                if parts[2] == "attention.decay.A_log" { linear.insert(block) }
            }
            var layer = -1
            for block in blocks.sorted() {
                if attention.contains(block) { layer += 1 }
                layers[block] = layer
            }
        }

        func target(_ name: String) throws -> Target {
            if name.hasSuffix(".qscale_weight") { return .dropped }
            if let fixed = Self.fixed[name] { return .tensor(fixed) }
            if name.hasPrefix("vision_encoder.") { return .tensor(Self.vision(name)) }
            let parts = name.split(separator: ".", maxSplits: 2).map(String.init)
            if parts.count == 3, let block = Int(parts[1]) {
                if parts[0] == "layers", let layer = layers[block], layer >= 0 {
                    if let e = Self.expert(parts[2]) { return .expert(layer: layer, expert: e.index, segment: e.segment) }
                    if let t = Self.inLayer(parts[2], prefix: "language_model.model.layers.\(layer).", linear: linear.contains(block)) {
                        return t
                    }
                } else if parts[0] == "mtp_layers" {
                    let prefix = "language_model.mtp.layers.\(block)."
                    // The draft layer's experts stay in memory, all in one tensor.
                    if let e = Self.expert(parts[2]) { return .tensor(prefix + "mlp.switch_mlp." + e.segment, order: e.index) }
                    if let t = Self.inLayer(parts[2], prefix: prefix, linear: false) { return t }
                }
            }
            throw SafetensorsError.badHeader("unknown tensor \(name)")
        }

        private static let fixed = [
            "tok_embeddings.weight": "language_model.model.embed_tokens.weight",
            "output.weight": "language_model.lm_head.weight",
            "norm.weight": "language_model.model.norm.weight",
            "wide_residual_readout.read_logit": "language_model.model.wide_residual_readout.read_logit",
            "mtp_linear.weight": "language_model.mtp.eagle_linear.weight",
            "mtp_norm.weight": "language_model.mtp.norm.weight",
            "mtp_norm_e.weight": "language_model.mtp.norm_e.weight",
            "mtp_norm_h.weight": "language_model.mtp.norm_h.weight",
            "patch_merger.merging_layer.weight": "multi_modal_projector.patch_merger.merging_layer.weight",
            "pre_mm_projector_norm.weight": "multi_modal_projector.norm.weight",
            "vision_language_adapter.w_in.weight": "multi_modal_projector.linear_1.weight",
            "vision_language_adapter.w_out.weight": "multi_modal_projector.linear_2.weight",
        ]

        private static func vision(_ name: String) -> String {
            var name = "vision_tower." + name.dropFirst("vision_encoder.".count)
            for (from, to) in [("attention.wq", "attention.q_proj"), ("attention.wk", "attention.k_proj"),
                               ("attention.wv", "attention.v_proj"), ("attention.wo", "attention.o_proj"),
                               ("feed_forward.w1", "feed_forward.gate_proj"), ("feed_forward.w2", "feed_forward.down_proj"),
                               ("feed_forward.w3", "feed_forward.up_proj")] {
                name = name.replacingOccurrences(of: ".\(from).", with: ".\(to).")
            }
            return name
        }

        private static func expert(_ name: String) -> (index: Int, segment: String)? {
            let parts = name.split(separator: ".")
            guard parts.count == 4, parts[0] == "experts", let index = Int(parts[1]), parts[2] == "w1" || parts[2] == "w2" else { return nil }
            switch parts[3] {
            case "weight": return (index, "\(parts[2]).weight")
            case "weight_scale": return (index, "\(parts[2]).scales")
            default: return nil
            }
        }

        private static let joined: [String: (name: String, order: Int)] = [
            "attention.q_conv1d.weight": ("self_attn.conv1d.weight", 0),
            "attention.k_conv1d.weight": ("self_attn.conv1d.weight", 1),
            "attention.v_conv1d.weight": ("self_attn.conv1d.weight", 2),
            "attention.w_decay.weight": ("self_attn.w_decay_beta.weight", 0),
            "attention.w_beta.weight": ("self_attn.w_decay_beta.weight", 1),
        ]
        private static let projections = ["attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo_gate.weight"]
        private static let renamed = [
            "attention_norm.weight": "input_layernorm.weight",
            "ffn_norm.weight": "post_attention_layernorm.weight",
            "attention.wo.weight": "self_attn.o_proj.weight",
            "attention.o_norm.weight": "self_attn.o_norm.weight",
            "attention.decay.A_log": "self_attn.A_log",
            "attention.decay.dt_bias": "self_attn.dt_bias",
            "attention_connection.reader.read_logit": "attention_wide_residual.read_logit",
            "attention_connection.writer.write_logit": "attention_wide_residual.write_logit",
            "attention_connection.writer.discount.retention_logit": "attention_wide_residual.retention_logit",
            "ffn_connection.reader.read_logit": "ffn_wide_residual.read_logit",
            "ffn_connection.writer.write_logit": "ffn_wide_residual.write_logit",
            "ffn_connection.writer.discount.retention_logit": "ffn_wide_residual.retention_logit",
            "ffn.ffn.w1.weight": "mlp.w1.weight",
            "ffn.ffn.w2.weight": "mlp.w2.weight",
            "gate.weight": "mlp.gate.weight",
            "router_biases": "mlp.router_biases",
            "shared_experts.w1.weight": "mlp.shared_experts.w1.weight",
            "shared_experts.w2.weight": "mlp.shared_experts.w2.weight",
            "routed_expert_down_proj.weight": "mlp.routed_expert_down_proj.weight",
            "routed_expert_up_proj.weight": "mlp.routed_expert_up_proj.weight",
            "routed_expert_norm.weight": "mlp.routed_expert_norm.weight",
            "shortcut_moe_pre_norm.weight": "mlp.shortcut_norm.weight",
            "shortcut_moe_reader.read_logit": "mlp.shortcut_wide_residual.read_logit",
        ]

        private static func inLayer(_ name: String, prefix: String, linear: Bool) -> Target? {
            if let same = renamed[name] { return .tensor(prefix + same) }
            if let part = joined[name] { return .tensor(prefix + part.name, order: part.order) }
            if let order = projections.firstIndex(of: name) {
                return .tensor(prefix + (linear ? "self_attn.wqkv_gate.weight" : "self_attn.qkv_proj.weight"), order: order)
            }
            if name.hasPrefix("attention.indexer.") { return .tensor(prefix + "self_attn." + name.dropFirst("attention.".count)) }
            return nil
        }
    }

    /// The published index: which file holds which tensor.
    static func weightMap(_ index: URL) throws -> [String: String] {
        struct Index: Decodable { let weight_map: [String: String] }
        return try JSONDecoder().decode(Index.self, from: Data(contentsOf: index)).weight_map
    }

    // MARK: One file

    /// Writes the experts in `file` into the pack in `packed`, and its other tensors to `rest`. Repeating it is harmless.
    public static func unpack(_ file: URL, index: URL, rest: URL, packed: URL) throws {
        let map = try weightMap(index), names = Names(map.keys)
        let reader = try SafetensorsReader(path: file.path, skipVision: false, stripLanguagePrefix: false)
        guard Set(reader.tensorNames) == Set(map.filter { $0.value == file.lastPathComponent }.keys) else {
            throw SafetensorsError.badHeader("\(file.lastPathComponent) doesn't hold the tensors its index lists")
        }
        var kept: [SafetensorsWriter.Entry] = []
        var experts: [Int: [TensorInfo]] = [:]
        for name in reader.tensorNames {
            let tensor = try reader.info(name)
            switch try names.target(name) {
            case .dropped: break
            case .tensor: kept.append(try entry(reader, tensor))
            case .expert(let layer, _, _): experts[layer, default: []].append(tensor)
            }
        }
        // A layer can continue in another file, so its number of experts comes from the index.
        var counts: [Int: Int] = [:]
        for name in map.keys {
            if case .expert(let layer, let e, _) = try names.target(name) { counts[layer] = max(counts[layer] ?? 0, e + 1) }
        }
        try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
        for (layer, tensors) in experts.sorted(by: { $0.key < $1.key }) {
            let layout = try layerLayout(layer, experts: counts[layer] ?? 0, names: names, like: tensors)
            try write(tensors, names: names, layout: layout, reader: reader, to: packed)
        }
        // Last, because the caller takes this file as the sign that the experts are in place.
        try withExtendedLifetime(reader) {
            try SafetensorsWriter.write(kept, to: rest.path, dataStartModulo: 0, stream: true)
        }
    }

    private static func entry(_ reader: SafetensorsReader, _ t: TensorInfo) throws -> SafetensorsWriter.Entry {
        .init(name: t.name, dtype: t.dtype, shape: t.shape, data: try view(reader, t))
    }

    private static func view(_ reader: SafetensorsReader, _ t: TensorInfo) throws -> Data {
        Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: try reader.rawPointer(t.name)), count: t.byteCount, deallocator: .none)
    }

    /// How a layer's experts are laid out in the pack. `like` holds at least one of its tensors, and any of them gives the
    /// dimensions of all.
    private static func layerLayout(_ layer: Int, experts: Int, names: Names, like tensors: [TensorInfo]) throws -> PackedLayer {
        for t in tensors {
            guard case .expert(_, _, let segment) = try names.target(t.name), t.shape.count == 2 else { continue }
            let columns = t.shape[1] * (segment.hasSuffix(".weight") ? 2 : expertGroup)
            return layout(layer: layer, experts: experts, inputDims: segment.hasPrefix("w1") ? columns : t.shape[0],
                          hiddenDims: segment.hasPrefix("w1") ? t.shape[0] : columns)
        }
        throw SafetensorsError.badHeader("layer \(layer) has no usable expert")
    }

    static func layout(layer: Int, experts: Int, inputDims: Int, hiddenDims: Int) -> PackedLayer {
        var segments: [PackedSegment] = [], offset = 0
        for (w, rows, columns) in [("w1", hiddenDims, inputDims), ("w2", inputDims, hiddenDims)] {
            for (name, dtype, width, size) in [("weight", TensorDType.u32, columns * expertBits / 32, 4),
                                               ("scales", TensorDType.u8, columns / expertGroup, 1)] {
                segments.append(PackedSegment(name: "\(w).\(name)", dtype: dtype.numpyName, shape: [rows, width],
                                              offset: offset, nbytes: rows * width * size))
                offset += rows * width * size
            }
        }
        return PackedLayer(layerIdx: layer, file: PackedExpertsWriter.fileName(layer: layer), numExperts: experts,
                           recordBytes: PackedExperts.roundUp(offset), payloadBytes: offset, mode: "mxfp4", bits: expertBits,
                           groupSize: expertGroup, inputDims: inputDims, hiddenDims: hiddenDims, segments: segments)
    }

    /// One layer's experts can be spread over two files, so this writes into the pack file instead of replacing it.
    private static func write(_ tensors: [TensorInfo], names: Names, layout: PackedLayer, reader: SafetensorsReader, to packed: URL) throws {
        let path = packed.appendingPathComponent(layout.file).path
        func failed(_ what: String) -> SafetensorsError { .io("\(what) \(path): \(String(cString: strerror(errno)))") }
        let fd = open(path, O_WRONLY | O_CREAT, 0o644)
        guard fd >= 0 else { throw failed("create") }
        defer { close(fd) }
        RDAdvice.setNoCache(fd: fd)
        guard ftruncate(fd, off_t(layout.recordBytes * layout.numExperts)) == 0 else { throw failed("resize") }
        for t in tensors {
            try Task.checkCancellation()
            guard case .expert(_, let expert, let name) = try names.target(t.name), let segment = layout.segment(name),
                  t.dtype == .u8, t.byteCount == segment.nbytes, t.shape.first == segment.shape[0] else {
                throw SafetensorsError.badHeader("unexpected format of \(t.name)")
            }
            let source = try reader.rawPointer(t.name), start = layout.fileOffset(expert: expert) + segment.offset
            var done = 0
            while done < t.byteCount {
                let n = pwrite(fd, source + done, t.byteCount - done, off_t(start + done))
                if n < 0 && errno == EINTR { continue }
                guard n > 0 else { throw failed("write") }
                done += n
            }
        }
        guard fsync(fd) == 0 else { throw failed("sync") }
    }

    // MARK: All files

    /// Joins what `unpack` kept into the engine's tensors, and writes the index, the pack's manifest and the configuration.
    /// `folder` holds the pack in `packed_experts` already. `shardBytes` limits the size of the weight files.
    public static func finish(index: URL, rest: [URL], folder: URL, config: Data = config, shardBytes: Int = 4 << 30) throws {
        let map = try weightMap(index), names = Names(map.keys)
        let cfg = try MistralModelConfig.parse(data: config), heads = cfg.vision?.numAttentionHeads ?? 1
        let readers = try rest.map { try SafetensorsReader(path: $0.path, skipVision: false, stripLanguagePrefix: false) }

        // Every published tensor has to be there, and every expert complete.
        var parts: [String: [(order: Int, reader: SafetensorsReader, tensor: TensorInfo)]] = [:]
        for reader in readers {
            for name in reader.tensorNames {
                guard case .tensor(let target, let order) = try names.target(name) else {
                    throw SafetensorsError.badHeader("\(name) doesn't belong here")
                }
                parts[target, default: []].append((order, reader, try reader.info(name)))
            }
        }
        var expected: [String: Set<Int>] = [:], experts: [Int: [String: Set<Int>]] = [:]
        for name in map.keys {
            switch try names.target(name) {
            case .dropped: break
            case .tensor(let target, let order): expected[target, default: []].insert(order)
            case .expert(let layer, let e, let segment): experts[layer, default: [:]][segment, default: []].insert(e)
            }
        }
        guard Set(parts.keys) == Set(expected.keys) else { throw SafetensorsError.badHeader("tensors are missing") }
        for (target, orders) in expected {
            parts[target]!.sort { $0.order < $1.order }
            guard parts[target]!.map(\.order) == Array(0..<orders.count) else {
                throw SafetensorsError.badHeader("parts of \(target) are missing")
            }
        }

        var layers: [Int: PackedLayer] = [:]
        let packed = folder.appendingPathComponent("packed_experts")
        for (layer, segments) in experts {
            let l = layout(layer: layer, experts: cfg.nRoutedExperts, inputDims: cfg.moeLatentSize, hiddenDims: cfg.moeIntermediateSize)
            let all = Set(0..<l.numExperts)
            guard l.segments.allSatisfy({ segments[$0.name] == all }) else {
                throw SafetensorsError.badHeader("experts of layer \(layer) are missing")
            }
            layers[layer] = l
        }
        let manifest = PackedManifest(layers: layers, source: "mistralai/NemoChonk-Nano-95B-A7B-Preview")

        // The image encoder gets its own file: the engine maps a whole file for the GPU, and it only needs the encoder for images.
        let tensors = try parts.map { try Joined(name: $0.key, parts: $0.value.map { ($0.reader, $0.tensor) }, heads: heads) }
        let isVision = { (t: Joined) in SafetensorsReader.visionPrefixes.contains { t.name.hasPrefix($0) } }
        var groups: [[Joined]] = [[]], size = 0
        for t in tensors.filter({ !isVision($0) }).sorted(by: { $0.name < $1.name }) {
            if size + t.byteCount > shardBytes, size > 0 { groups.append([]); size = 0 }
            groups[groups.count - 1].append(t)
            size += t.byteCount
        }
        groups.append(tensors.filter(isVision))
        groups.removeAll(where: \.isEmpty)

        var weights: [String: String] = [:]
        for (i, group) in groups.enumerated() {
            let name = String(format: "model-%05d-of-%05d.safetensors", i + 1, groups.count)
            try write(group, to: folder.appendingPathComponent(name))
            for t in group { weights[t.name] = name }
        }
        try manifest.save(directory: packed.path)
        try PackedExperts.checkLayouts(manifest, in: packed.path, config: cfg)
        try config.write(to: folder.appendingPathComponent("config.json"), options: .atomic)
        let result: [String: Any] = ["metadata": ["total_size": tensors.reduce(0) { $0 + $1.byteCount }], "weight_map": weights]
        try JSONSerialization.data(withJSONObject: result, options: .sortedKeys)
            .write(to: folder.appendingPathComponent("model.safetensors.index.json"), options: .atomic)
    }

    /// One of the engine's tensors, still in its published parts.
    private struct Joined {
        let name: String
        let parts: [(reader: SafetensorsReader, tensor: TensorInfo)]
        let heads: Int
        let dtype: TensorDType
        let shape: [Int]
        let order: FlashVisionConverter.Order
        var byteCount: Int { parts.reduce(0) { $0 + $1.tensor.byteCount } }

        init(name: String, parts: [(SafetensorsReader, TensorInfo)], heads: Int) throws {
            self.name = name
            self.parts = parts
            self.heads = heads
            let first = parts[0].1
            guard parts.allSatisfy({ $0.1.dtype == first.dtype && $0.1.shape.dropFirst() == first.shape.dropFirst() }) else {
                throw SafetensorsError.badHeader("the parts of \(name) don't fit together")
            }
            if name.contains(".switch_mlp.") {
                guard first.dtype == .u8, first.shape.count == 2, parts.allSatisfy({ $0.1.shape == first.shape }) else {
                    throw SafetensorsError.badHeader("unexpected format of \(name)")
                }
                // Eight 4-bit weights to a word, as the kernels read them.
                let packed = name.hasSuffix(".weight")
                dtype = packed ? .u32 : .u8
                shape = [parts.count, first.shape[0], first.shape[1] / (packed ? 4 : 1)]
                order = .kept
            } else if name == "vision_tower.patch_conv.weight", first.shape.count == 4 {
                dtype = first.dtype
                shape = [first.shape[0], first.shape[2], first.shape[3], first.shape[1]]
                order = .channelsLast
            } else {
                dtype = first.dtype
                shape = parts.count == 1 ? first.shape : [parts.reduce(0) { $0 + $1.1.shape[0] }] + first.shape.dropFirst()
                order = name.hasPrefix("vision_tower.") && (name.hasSuffix(".q_proj.weight") || name.hasSuffix(".k_proj.weight"))
                    ? .splitHalves : .kept
            }
        }

        func write(to handle: FileHandle) throws {
            for (reader, tensor) in parts {
                let data = try view(reader, tensor)
                guard order == .kept else {
                    let moved = FlashVisionConverter.Tensor(name: name, shape: shape, order: order)
                    try handle.write(contentsOf: FlashVisionConverter.reorder(data, moved, heads: heads))
                    continue
                }
                for start in stride(from: 0, to: data.count, by: 4 << 20) {
                    try Task.checkCancellation()
                    try handle.write(contentsOf: data[start..<min(start + (4 << 20), data.count)])
                }
            }
        }
    }

    private static func write(_ tensors: [Joined], to url: URL) throws {
        // The odd sizes last, so that the GPU can read every other tensor where it is in the file.
        let tensors = tensors.sorted { ($0.byteCount % 16, $0.name) < ($1.byteCount % 16, $1.name) }
        var header: [String: Any] = ["__metadata__": ["format": "mlx"]], offset = 0
        for t in tensors {
            header[t.name] = ["dtype": t.dtype.rawValue, "shape": t.shape, "data_offsets": [offset, offset + t.byteCount]]
            offset += t.byteCount
        }
        var json = try JSONSerialization.data(withJSONObject: header, options: .sortedKeys)
        json.append(Data(repeating: UInt8(ascii: " "), count: (16 - (8 + json.count) % 16) % 16))
        try (withUnsafeBytes(of: UInt64(json.count).littleEndian) { Data($0) } + json).write(to: url)
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        try handle.seekToEnd()
        for t in tensors { try autoreleasepool { try t.write(to: handle) } }
        try handle.synchronize()
    }

    /// Nano's `params.json` in the form the engine reads.
    public static let config = Data("""
    {
      "architectures": ["MistralLarge5ForConditionalGeneration"],
      "model_type": "mistral_large5",
      "eos_token_id": 2,
      "text_config": {
        "model_type": "mistral_large5",
        "vocab_size": 262144,
        "hidden_size": 3072,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "v_head_dim": 256,
        "intermediate_size": 12288,
        "rms_norm_eps": 1e-05,
        "max_position_embeddings": 1048576,
        "tie_word_embeddings": false,
        "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        "activation_tanh_clamp_scale": 16.0,
        "num_residual_streams": 3,
        "wide_residual_max_forget": 0.1,
        "linear_num_key_heads": 24,
        "linear_num_value_heads": 24,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
        "linear_decay_lower_bound": null,
        "n_routed_experts": 512,
        "num_experts_per_tok": 10,
        "moe_intermediate_size": 4096,
        "moe_latent_size": 768,
        "n_shared_experts": 1,
        "routed_scaling_factor": 3.16,
        "use_load_balancing_bias": true,
        "router_bias_space": "score",
        "scoring_func": "sigmoid",
        "norm_topk_prob": true,
        "index_topk": 2048,
        "index_n_heads": 4,
        "index_head_dim": 128,
        "indexer_norm_eps": 1e-06,
        "unemb_logits_in_fp32": true,
        "mtp_config": {
          "n_layers": 1,
          "depth": 3,
          "norm_strategy": "megatron",
          "is_moe": true,
          "shortcut_moe": true,
          "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-06}
        },
        "eos_token_id": 2,
        "bos_token_id": 1
      },
      "vision_config": {
        "model_type": "pixtral",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "head_dim": 128,
        "num_channels": 3,
        "image_size": 1540,
        "patch_size": 14,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-05
      },
      "spatial_merge_size": 2,
      "image_token_index": 10,
      "image_break_token_id": 12,
      "image_end_token_id": 13,
      "projector_gelu_tanh_approximate": true,
      "add_pre_mm_projector_layer_norm": true,
      "adapter_bias": false
    }

    """.utf8)
}
