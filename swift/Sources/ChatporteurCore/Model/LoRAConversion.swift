import Foundation

/// File pairs used for downloads and local discovery, in order of preference.
public enum LoRAFileLayout: String, CaseIterable, Codable, Sendable {
    case peft = "adapter_model.safetensors"
    case alternate = "adapter_weights.safetensors"
    case nemo = "lora_adapter.safetensors"
    case mlx = "adapters.safetensors"

    public var configName: String { self == .nemo ? "lora_config.json" : "adapter_config.json" }
}

/// Inspect the entire adapter before allocating any Metal buffers. Only the small factors are
/// rearranged at load time. No merged weight matrix or second checkpoint is needed.
struct LoRAConversion {
    enum Format { case peft, nemo, mlx }

    struct Output {
        let target: LoRATarget
        let rows: Int
        /// Source row for each destination row of B, shared across all fused GDP layers.
        var sourceRows: [Int]? = nil
    }

    struct Entry {
        let a: TensorInfo
        let b: TensorInfo
        let rank: Int
        let input: Int
        let scale: Float
        let outputs: [Output]
    }

    let reader: SafetensorsReader
    let format: Format
    let config: LoRAConfig?
    let entries: [Entry]
    let skipped: Int

    private struct Settings: Decodable {
        struct MLX: Decodable {
            let rank: Int
            let scale: Float
        }
        let r: Int?
        let alpha: Float?
        let lora_parameters: MLX?
        let fine_tune_type: String?
        let peft_type: String?
        let use_dora: Bool?
        let think_only: Bool?
        let base_model: String?
    }

    private static func settings(for weights: URL) throws -> (Format, LoRAConfig?, Float?) {
        let layout = LoRAFileLayout(rawValue: weights.lastPathComponent) ?? .peft
        let url = weights.deletingLastPathComponent().appendingPathComponent(layout.configName)
        guard FileManager.default.fileExists(atPath: url.path) else {
            guard layout != .nemo, layout != .mlx else {
                throw LoRAError.invalidTensor("Missing \(layout.configName) for \(weights.lastPathComponent).")
            }
            return (.peft, nil, nil)
        }
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        let settings: Settings
        var config: LoRAConfig
        do {
            settings = try decoder.decode(Settings.self, from: data)
            config = try decoder.decode(LoRAConfig.self, from: data)
        } catch {
            throw LoRAError.invalidTensor("Cannot read \(layout.configName).")
        }
        guard settings.use_dora != true, settings.fine_tune_type?.lowercased() != "dora" else { throw LoRAError.dora }
        guard settings.think_only != true,
              (settings.fine_tune_type ?? "lora").lowercased() == "lora",
              (settings.peft_type ?? "LORA").uppercased() == "LORA" else {
            throw LoRAError.invalidTensor("This adapter needs a different runtime.")
        }
        if layout == .nemo {
            guard let rank = settings.r, rank > 0, let alpha = settings.alpha,
                  settings.lora_parameters == nil else {
                throw LoRAError.invalidTensor("NeMo requires r and alpha in lora_config.json.")
            }
            config.loraAlpha = alpha
            config.baseModelNameOrPath = settings.base_model
            return (.nemo, config, alpha / Float(rank))
        }
        if let mlx = settings.lora_parameters {
            guard mlx.rank > 0 else { throw LoRAError.invalidTensor("Invalid MLX rank.") }
            // MLX multiplies by scale directly. Keep the equivalent alpha for the inspector.
            config.r = mlx.rank
            config.loraAlpha = mlx.scale * Float(mlx.rank)
            return (.mlx, config, mlx.scale)
        }
        guard layout != .mlx else { throw LoRAError.invalidTensor("Missing MLX lora_parameters.") }
        return (.peft, config, nil)
    }

    init(directory: String, model: MistralModelConfig, requireComplete: Bool = true) throws {
        guard let weights = LoadedLoRAAdapter.locateWeightsFile(in: directory) else {
            throw LoRAError.noWeightsFound(directory)
        }
        let (format, config, scale) = try Self.settings(for: weights)
        let reader = try SafetensorsReader(path: weights.path, skipVision: false, stripLanguagePrefix: false)
        self.reader = reader
        self.format = format
        self.config = config
        // The settings can be missing or leave DoRA out, and a lenient load would skip these weights.
        guard !reader.tensorNames.contains(where: LoadedLoRAAdapter.isDoRAMagnitude) else { throw LoRAError.dora }
        let strict = requireComplete || format != .peft
        typealias Adapter = LoadedLoRAAdapter
        var pairs: [String: (a: TensorInfo?, b: TensorInfo?)] = [:]
        for name in reader.tensorNames {
            guard let (base, isA) = Adapter.splitLoRAKey(name) else {
                if strict { throw LoRAError.invalidTensor("Unsupported weight \(name).") }
                continue
            }
            var pair = pairs[base] ?? (a: nil, b: nil)
            guard (isA ? pair.a : pair.b) == nil else {
                throw LoRAError.invalidTensor("Duplicate factor for \(base).")
            }
            if isA { pair.a = try reader.info(name) } else { pair.b = try reader.info(name) }
            pairs[base] = pair
        }
        if format == .nemo, let modules = config?.targetModules {
            let declared = Set(modules.map(Adapter.normalizeModule))
            guard declared == Set(pairs.keys) else {
                throw LoRAError.invalidTensor("NeMo weights do not match the modules in lora_config.json.")
            }
        }

        let specs = model.layerSpecs
        let maps = Adapter.buildPatternMaps(model.hybridLayerPattern)
        let parsed = pairs.keys.compactMap { Adapter.parseModuleKey($0) }.filter { $0.isMegatron }
        let attention = Set(parsed.filter { ["wq", "wk", "wv", "wo"].contains($0.module) }.map { $0.rawIdx })
        // Megatron exports can use either decoder indices or positions in the hybrid pattern.
        let useSlots = parsed.contains { $0.rawIdx >= specs.count }
            || (!attention.isEmpty && attention.isSubset(of: maps.fullAttnSlots)
                && attention.contains { specs.indices.contains($0) && specs[$0].isLinear })
        let nemo = format == .nemo ? NeMoLayout(model: model) : nil
        var seen = Set<LoRATarget>()
        var entries: [Entry] = []
        for base in pairs.keys.sorted() {
            guard let pair = pairs[base], let a = pair.a, let b = pair.b else {
                if strict { throw LoRAError.invalidTensor("Incomplete A/B pair for \(base).") }
                continue
            }
            try Self.validateMatrix(a)
            try Self.validateMatrix(b)
            let targets: [LoRATarget]
            if let nemo {
                targets = nemo.targets(for: base)
            } else if let key = Adapter.parseModuleKey(base) {
                let index: Int?
                if key.isMegatron && useSlots {
                    // Some exports name shared experts by their mixer slot (Breadchonk),
                    // others use the adjacent FFN slot. Both resolve to the same block.
                    switch key.module {
                    case "w1", "w2": index = maps.ffn[key.rawIdx]
                    case "shared_w1", "shared_w2", "moe_down", "moe_up":
                        index = maps.mixer[key.rawIdx] ?? maps.ffn[key.rawIdx]
                    default: index = maps.mixer[key.rawIdx]
                    }
                } else {
                    index = key.rawIdx
                }
                if let i = index, specs.indices.contains(i),
                   let target = Adapter.resolveTarget(module: key.module, layerIdx: i, spec: specs[i]) {
                    targets = [target]
                } else {
                    targets = []
                }
            } else {
                targets = []
            }
            guard let first = targets.first else {
                if strict { throw LoRAError.invalidTensor("Unsupported module \(base) for this model.") }
                continue
            }
            let input = Adapter.expectedDimensions(for: first, config: model).inDim
            let outputs = targets.map { target in
                Output(target: target, rows: Adapter.expectedDimensions(for: target, config: model).outDim,
                       sourceRows: nemo?.sourceRows(for: target))
            }
            let output = outputs.reduce(0) { $0 + $1.rows }
            let rank = a.shape[format == .mlx ? 1 : 0]
            if format != .peft, let declared = config?.r, rank != declared {
                throw LoRAError.invalidTensor("Rank \(rank) for \(base) differs from the configured rank \(declared).")
            }
            let expectedA = format == .mlx ? [input, rank] : [rank, input]
            let expectedB = format == .mlx ? [rank, output] : [output, rank]
            guard a.shape == expectedA, b.shape == expectedB else {
                if strict {
                    throw LoRAError.invalidTensor("\(base) needs \(expectedA) and \(expectedB), found \(a.shape) and \(b.shape).")
                }
                continue
            }
            let baseScale = scale ?? config?.effectiveScale(for: base, actualRank: rank) ?? 1
            guard baseScale.isFinite else { throw LoRAError.invalidTensor("Invalid scale for \(base).") }
            for target in targets {
                guard seen.insert(target).inserted else {
                    throw LoRAError.invalidTensor("Multiple pairs target \(target).")
                }
            }
            entries.append(Entry(a: a, b: b, rank: rank, input: input, scale: baseScale, outputs: outputs))
        }
        guard !entries.isEmpty else { throw LoRAError.noMatchingTensors(directory: directory, skipped: pairs.count) }
        self.entries = entries
        self.skipped = pairs.count - entries.count
    }

    private static func validateMatrix(_ t: TensorInfo) throws {
        guard [.bf16, .f16, .f32].contains(t.dtype), t.shape.count == 2,
              t.shape.allSatisfy({ $0 > 0 && $0 <= Int(UInt32.max) }),
              t.byteCount > 0, t.byteCount % t.dtype.byteSize == 0,
              t.byteCount / t.dtype.byteSize % t.shape[0] == 0,
              t.byteCount / t.dtype.byteSize / t.shape[0] == t.shape[1] else {
            throw LoRAError.invalidTensor("Invalid matrix \(t.name) (\(t.dtype.rawValue), \(t.shape)).")
        }
    }

    /// Convert one factor at a time, retaining all rank columns of each reordered B row.
    func convertedValues(_ info: TensorInfo, rows: [Int]? = nil) throws -> [UInt16] {
        if let rows {
            // Each output occupies its own contiguous span in the fused matrix. Decode
            // just that span so the small decay/beta output doesn't reread all of QKV.
            guard let first = rows.min(), let last = rows.max(), first >= 0, last < info.shape[0] else {
                throw LoRAError.invalidTensor("Invalid row mapping for \(info.name).")
            }
            let rank = info.shape[1]
            let source = try reader.rawPointer(info.name).advanced(by: first * rank * info.dtype.byteSize)
            let values = try decodeFloats(source, count: (last - first + 1) * rank, dtype: info.dtype, name: info.name)
            var result = [UInt16]()
            result.reserveCapacity(rows.count * rank)
            for row in rows {
                let start = (row - first) * rank
                for i in start..<(start + rank) { result.append(BF16.fromFloat(values[i])) }
            }
            return result
        }
        let values = try reader.floats(info.name)
        if format == .mlx {
            let height = info.shape[0], width = info.shape[1]
            var result = [UInt16](repeating: 0, count: values.count)
            for i in 0..<height {
                for j in 0..<width { result[j * height + i] = BF16.fromFloat(values[i * width + j]) }
            }
            return result
        }
        return values.map(BF16.fromFloat)
    }
}

/// NeMo AutoModel's NemoChonk layout. Dense MLPs take a separate slot, while the
/// attention and MoE in a shortcut block share one. Nano therefore has 44 slots.
private struct NeMoLayout {
    private var modules: [String: [LoRATarget]] = [:]
    private let qkvGate: [Int]
    private let decayBeta: [Int]

    init(model c: MistralModelConfig) {
        // NeMo's fused B is [gate, V, K, Q, beta, decay]. V, K and beta are stored
        // as [Householder step, head, channel]. The recurrence uses [head, step, channel].
        let steps = c.linearNumHouseholder
        func headMajor(start: Int, heads: Int, width: Int) -> [Int] {
            var rows: [Int] = []
            for h in 0..<heads {
                for step in 0..<steps {
                    let offset = start + (step * heads + h) * width
                    rows.append(contentsOf: offset..<(offset + width))
                }
            }
            return rows
        }
        let v = c.gdpOutDim, k = v + c.gdpVDim, q = k + c.gdpKDim
        let beta = q + c.gdpQDim, decay = beta + steps * c.linearNumValueHeads
        qkvGate = Array(q..<beta)
            + headMajor(start: k, heads: c.linearNumKeyHeads, width: c.linearKeyHeadDim)
            + headMajor(start: v, heads: c.linearNumValueHeads, width: c.linearValueHeadDim)
            + Array(0..<v)
        decayBeta = Array(decay..<(decay + c.linearNumValueHeads))
            + headMajor(start: beta, heads: c.linearNumValueHeads, width: 1)

        var slot = 0
        for spec in c.layerSpecs {
            let i = spec.index
            let prefix = "layers.\(slot)."
            if spec.isLinear {
                modules[prefix + "mixer.in_proj"] = [.gdpQKVGate(i), .gdpDecayBeta(i)]
                modules[prefix + "mixer.out_proj"] = [.gdpO(i)]
            } else {
                modules[prefix + "self_attn.q_proj"] = [.mqaQ(i)]
                modules[prefix + "self_attn.k_proj"] = [.mqaK(i)]
                modules[prefix + "self_attn.v_proj"] = [.mqaV(i)]
                modules[prefix + "self_attn.o_proj"] = [.mqaO(i)]
            }
            slot += 1
            switch spec.ffn {
            case .dense:
                modules["layers.\(slot).mlp.up_proj"] = [.denseW1(i)]
                modules["layers.\(slot).mlp.down_proj"] = [.denseW2(i)]
                slot += 1
            case .moe:
                modules[prefix + "moe.fc1_latent_proj"] = [.moeDown(i)]
                modules[prefix + "moe.fc2_latent_proj"] = [.moeUp(i)]
                modules[prefix + "moe.shared_experts.up_proj"] = [.sharedW1(i)]
                modules[prefix + "moe.shared_experts.down_proj"] = [.sharedW2(i)]
            case .none: break
            }
        }
    }

    func targets(for base: String) -> [LoRATarget] { modules[base] ?? [] }

    func sourceRows(for target: LoRATarget) -> [Int]? {
        switch target {
        case .gdpQKVGate: return qkvGate
        case .gdpDecayBeta: return decayBeta
        default: return nil
        }
    }
}
