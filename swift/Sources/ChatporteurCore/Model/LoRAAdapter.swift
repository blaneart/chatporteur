import CryptoKit
import Foundation
import Metal

public enum LoRAError: Error, LocalizedError, CustomStringConvertible {
    case noWeightsFound(String)
    case noMatchingTensors(directory: String, skipped: Int)
    case invalidTensor(String)

    public var description: String {
        switch self {
        case .noWeightsFound(let dir):
            return "No LoRA .safetensors file found in \(dir)."
        case .noMatchingTensors(let dir, let skipped):
            return "No compatible LoRA projections matched this model in \(dir) (\(skipped) skipped)."
        case .invalidTensor(let msg):
            return "Invalid LoRA tensor: \(msg)"
        }
    }

    public var errorDescription: String? { description }
}

/// Subset of Hugging Face PEFT `adapter_config.json` needed for runtime LoRA inference.
public struct LoRAConfig: Codable, Sendable, Equatable {
    public var r: Int
    public var loraAlpha: Float
    public var useRSLoRA: Bool
    public var rankPattern: [String: Int]
    public var alphaPattern: [String: Float]
    public var targetModules: [String]?
    public var baseModelNameOrPath: String?

    enum CodingKeys: String, CodingKey {
        case r
        case loraAlpha = "lora_alpha"
        case useRSLoRA = "use_rslora"
        case rankPattern = "rank_pattern"
        case alphaPattern = "alpha_pattern"
        case targetModules = "target_modules"
        case baseModelNameOrPath = "base_model_name_or_path"
    }

    public init(r: Int = 16, loraAlpha: Float = 16, useRSLoRA: Bool = false,
                rankPattern: [String: Int] = [:], alphaPattern: [String: Float] = [:],
                targetModules: [String]? = nil, baseModelNameOrPath: String? = nil) {
        self.r = r
        self.loraAlpha = loraAlpha
        self.useRSLoRA = useRSLoRA
        self.rankPattern = rankPattern
        self.alphaPattern = alphaPattern
        self.targetModules = targetModules
        self.baseModelNameOrPath = baseModelNameOrPath
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        r = try c.decodeIfPresent(Int.self, forKey: .r) ?? 16
        loraAlpha = try c.decodeIfPresent(Float.self, forKey: .loraAlpha) ?? Float(r)
        useRSLoRA = try c.decodeIfPresent(Bool.self, forKey: .useRSLoRA) ?? false
        rankPattern = try c.decodeIfPresent([String: Int].self, forKey: .rankPattern) ?? [:]
        alphaPattern = try c.decodeIfPresent([String: Float].self, forKey: .alphaPattern) ?? [:]
        if let list = try? c.decodeIfPresent([String].self, forKey: .targetModules) {
            targetModules = list
        } else if let single = try? c.decodeIfPresent(String.self, forKey: .targetModules) {
            targetModules = [single]
        } else {
            targetModules = nil
        }
        baseModelNameOrPath = try c.decodeIfPresent(String.self, forKey: .baseModelNameOrPath)
    }

    public func effectiveScale(for moduleKey: String, actualRank: Int) -> Float {
        let rank = rankPattern.first(where: { moduleKey.hasSuffix($0.key) || moduleKey.contains($0.key) })?.value ?? actualRank
        let alpha = alphaPattern.first(where: { moduleKey.hasSuffix($0.key) || moduleKey.contains($0.key) })?.value ?? loraAlpha
        let denom = useRSLoRA ? Float(max(1, rank)).squareRoot() : Float(max(1, rank))
        return alpha / denom
    }
}

public enum LoRATarget: Hashable, Sendable {
    case mqaQ(Int)
    case mqaK(Int)
    case mqaV(Int)
    case mqaO(Int)
    case mqaQKV(Int)
    case gdpQ(Int)
    case gdpK(Int)
    case gdpV(Int)
    case gdpQKV(Int)
    case gdpGate(Int)
    case gdpQKVGate(Int)
    case gdpO(Int)
    case denseW1(Int)
    case denseW2(Int)
    case sharedW1(Int)
    case sharedW2(Int)
    case moeDown(Int)
    case moeUp(Int)
}

public struct LoRAMatrixPair: @unchecked Sendable {
    public let a: MTLBuffer
    public let b: MTLBuffer
    public let rank: Int
    public let inDim: Int
    public let outDim: Int
    public let baseScale: Float

    public init(a: MTLBuffer, b: MTLBuffer, rank: Int, inDim: Int, outDim: Int, baseScale: Float) {
        self.a = a; self.b = b; self.rank = rank; self.inDim = inDim; self.outDim = outDim; self.baseScale = baseScale
    }
}

public struct LoadedLoRASummary: Sendable, Equatable {
    public let rank: Int
    public let alpha: Float
    public let matchedCount: Int
    public let skippedCount: Int
    public let totalBytes: Int
    public let fingerprint: String

    public init(rank: Int, alpha: Float, matchedCount: Int, skippedCount: Int, totalBytes: Int, fingerprint: String) {
        self.rank = rank; self.alpha = alpha; self.matchedCount = matchedCount
        self.skippedCount = skippedCount; self.totalBytes = totalBytes; self.fingerprint = fingerprint
    }
}

/// Runtime-loaded PEFT LoRA adapter stored as BF16 Metal buffers and applied dynamically with zero base-weight mutation.
public final class LoadedLoRAAdapter: @unchecked Sendable {
    public let directory: String
    public let fingerprint: String
    public let rank: Int
    public let alpha: Float
    public let matchedCount: Int
    public let skippedCount: Int
    public let maxRank: Int
    public let totalBytes: Int
    public let projections: [LoRATarget: LoRAMatrixPair]

    public var summary: LoadedLoRASummary {
        LoadedLoRASummary(rank: rank, alpha: alpha, matchedCount: matchedCount,
                          skippedCount: skippedCount, totalBytes: totalBytes, fingerprint: fingerprint)
    }

    init(directory: String, fingerprint: String, rank: Int, alpha: Float, matchedCount: Int, skippedCount: Int,
         maxRank: Int, totalBytes: Int, projections: [LoRATarget: LoRAMatrixPair]) {
        self.directory = directory; self.fingerprint = fingerprint; self.rank = rank; self.alpha = alpha
        self.matchedCount = matchedCount; self.skippedCount = skippedCount
        self.maxRank = maxRank; self.totalBytes = totalBytes; self.projections = projections
    }

    /// Locate the primary LoRA safetensors file inside an adapter directory.
    public static func locateWeightsFile(in directory: String) -> URL? {
        let dir = URL(fileURLWithPath: directory, isDirectory: true)
        let fm = FileManager.default
        for candidate in ["adapter_model.safetensors", "adapter_weights.safetensors"] {
            let url = dir.appendingPathComponent(candidate)
            if fm.fileExists(atPath: url.path) { return url }
        }
        guard let items = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else { return nil }
        let safes = items.filter { $0.pathExtension == "safetensors" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        return safes.count == 1 ? safes[0] : safes.first(where: { $0.lastPathComponent.contains("adapter") || $0.lastPathComponent.contains("lora") })
    }

    /// Load a PEFT LoRA adapter directory and bind compatible projections as BF16 Metal buffers.
    public static func load(directory: String, config: MistralModelConfig, context: MetalContext) throws -> LoadedLoRAAdapter {
        guard let weightsURL = locateWeightsFile(in: directory) else {
            throw LoRAError.noWeightsFound(directory)
        }
        let dirURL = URL(fileURLWithPath: directory, isDirectory: true)
        let cfgURL = dirURL.appendingPathComponent("adapter_config.json")
        let loraCfg: LoRAConfig?
        if let data = try? Data(contentsOf: cfgURL) {
            loraCfg = try? JSONDecoder().decode(LoRAConfig.self, from: data)
        } else {
            loraCfg = nil
        }
        let reader = try SafetensorsReader(path: weightsURL.path, skipVision: false, stripLanguagePrefix: false)
        return try load(reader: reader, directory: directory, loraConfig: loraCfg, modelConfig: config, context: context)
    }

    static func load(reader: SafetensorsReader, directory: String,
                     loraConfig: LoRAConfig?, modelConfig: MistralModelConfig, context: MetalContext) throws -> LoadedLoRAAdapter {
        struct PairEntry {
            var baseKey: String
            var aName: String?
            var bName: String?
        }

        // Group lora_A / lora_B tensor names by normalized module base key.
        var pairs: [String: PairEntry] = [:]
        for name in reader.tensorNames {
            guard let (base, isA) = splitLoRAKey(name) else { continue }
            var entry = pairs[base] ?? PairEntry(baseKey: base, aName: nil, bName: nil)
            if isA { entry.aName = name } else { entry.bName = name }
            pairs[base] = entry
        }

        // Build Megatron pattern-index -> decoder-layer-index maps from hybridLayerPattern.
        let (mixerPatternToDecoder, ffnPatternToDecoder, fullAttnSlots) = buildPatternMaps(modelConfig.hybridLayerPattern)

        // Inspect all parsed keys to decide whether Megatron attention keys use pattern-slot indexing
        // (e.g. breadchonk's {5,12,21,30,39,48,57,64}) vs direct decoder-layer indexing.
        var parsedKeys: [(base: String, entry: PairEntry, rawIdx: Int, module: String, isMegatron: Bool)] = []
        var sawMegatronAboveDecoder = false
        var megatronAttnIndices: Set<Int> = []
        for (base, entry) in pairs.sorted(by: { $0.key < $1.key }) {
            guard let (rawIdx, module, isMegatron) = parseModuleKey(base) else { continue }
            parsedKeys.append((base, entry, rawIdx, module, isMegatron))
            if isMegatron {
                if rawIdx >= modelConfig.numHiddenLayers { sawMegatronAboveDecoder = true }
                if module == "wq" || module == "wk" || module == "wv" || module == "wo" {
                    megatronAttnIndices.insert(rawIdx)
                }
            }
        }
        let allMegatronAttnOnPattern = !megatronAttnIndices.isEmpty && !fullAttnSlots.isEmpty
            && megatronAttnIndices.isSubset(of: fullAttnSlots)
            && !megatronAttnIndices.allSatisfy { idx in
                idx < modelConfig.layerSpecs.count && !modelConfig.layerSpecs[idx].isLinear
            }
        let useMegatronPatternMap = sawMegatronAboveDecoder || allMegatronAttnOnPattern

        let specs = modelConfig.layerSpecs
        var projections: [LoRATarget: LoRAMatrixPair] = [:]
        var skipped = pairs.count - parsedKeys.count
        var maxRank = 0
        var totalBytes = 0
        var firstRank = loraConfig?.r ?? 0
        var firstAlpha = loraConfig?.loraAlpha ?? 0

        for item in parsedKeys {
            guard let aName = item.entry.aName, let bName = item.entry.bName else {
                skipped += 1
                continue
            }
            let aInfo = try reader.info(aName)
            let bInfo = try reader.info(bName)
            guard aInfo.shape.count == 2, bInfo.shape.count == 2 else {
                skipped += 1
                continue
            }

            let isFFNModule = item.module == "w1" || item.module == "w2"
            let decoderIdx: Int?
            if item.isMegatron && useMegatronPatternMap {
                decoderIdx = isFFNModule ? ffnPatternToDecoder[item.rawIdx] : mixerPatternToDecoder[item.rawIdx]
            } else {
                decoderIdx = (0..<specs.count).contains(item.rawIdx) ? item.rawIdx : nil
            }
            guard let layerIdx = decoderIdx,
                  let target = resolveTarget(module: item.module, layerIdx: layerIdx, spec: specs[layerIdx]) else {
                skipped += 1
                continue
            }
            let (expectedIn, expectedOut) = expectedDimensions(for: target, config: modelConfig)
            let r = aInfo.shape[0]
            guard r >= 1,
                  aInfo.shape[1] == expectedIn,
                  bInfo.shape[0] == expectedOut,
                  bInfo.shape[1] == r else {
                skipped += 1
                continue
            }
            let aBuf = try loadAsBF16Buffer(reader: reader, name: aName, info: aInfo, context: context)
            let bBuf = try loadAsBF16Buffer(reader: reader, name: bName, info: bInfo, context: context)
            let baseScale: Float
            if let cfg = loraConfig {
                baseScale = cfg.effectiveScale(for: item.base, actualRank: r)
            } else {
                baseScale = 1.0
            }
            projections[target] = LoRAMatrixPair(a: aBuf, b: bBuf, rank: r,
                                                 inDim: expectedIn, outDim: expectedOut,
                                                 baseScale: baseScale)
            if firstRank == 0 { firstRank = r }
            if firstAlpha == 0 { firstAlpha = baseScale * Float(r) }
            maxRank = max(maxRank, r)
            totalBytes += aBuf.length + bBuf.length
        }

        guard !projections.isEmpty else {
            throw LoRAError.noMatchingTensors(directory: directory, skipped: skipped)
        }

        return LoadedLoRAAdapter(directory: directory, fingerprint: fingerprint(of: projections),
                                 rank: firstRank, alpha: firstAlpha,
                                 matchedCount: projections.count, skippedCount: skipped,
                                 maxRank: maxRank, totalBytes: totalBytes,
                                 projections: projections)
    }

    /// Hex digest of what the adapter does to the model: which projections it changes, how strongly, and by which weights.
    /// Adapters trained with the same settings, or the same one before and after more training, differ only in the weights.
    private static func fingerprint(of projections: [LoRATarget: LoRAMatrixPair]) -> String {
        var sha = SHA256()
        for (name, p) in projections.map({ ("\($0.key)", $0.value) }).sorted(by: { $0.0 < $1.0 }) {
            sha.update(data: Data("\(name) \(p.rank) \(p.inDim) \(p.outDim) \(p.baseScale.bitPattern)\n".utf8))
            sha.update(bufferPointer: UnsafeRawBufferPointer(start: p.a.contents(), count: p.rank * p.inDim * 2))
            sha.update(bufferPointer: UnsafeRawBufferPointer(start: p.b.contents(), count: p.outDim * p.rank * 2))
        }
        return sha.finalize().map { String(format: "%02x", $0) }.joined()
    }

    // MARK: Key parsing & Megatron pattern mapping

    /// Strip common PEFT/HF prefixes and extract `(moduleBase, isA)`.
    static func splitLoRAKey(_ rawName: String) -> (base: String, isA: Bool)? {
        var s = rawName
        let prefixes = ["base_model.model.", "language_model.", "model."]
        while let prefix = prefixes.first(where: { s.hasPrefix($0) }) {
            s.removeFirst(prefix.count)
        }
        // Normalize trailing `.default.weight` / `.weight`
        let patterns: [(String, Bool)] = [
            (".lora_A.default.weight", true), (".lora_A.weight", true),
            (".lora_a.default.weight", true), (".lora_a.weight", true),
            (".lora_B.default.weight", false), (".lora_B.weight", false),
            (".lora_b.default.weight", false), (".lora_b.weight", false),
            (".lora_A.default", true), (".lora_A", true),
            (".lora_a.default", true), (".lora_a", true),
            (".lora_B.default", false), (".lora_B", false),
            (".lora_b.default", false), (".lora_b", false),
        ]
        for (suffix, isA) in patterns where s.hasSuffix(suffix) {
            return (String(s.dropLast(suffix.count)), isA)
        }
        return nil
    }

    /// Build maps from `hybridLayerPattern` character index -> decoder layer index.
    static func buildPatternMaps(_ pattern: String) -> (mixer: [Int: Int], ffn: [Int: Int], fullAttnSlots: Set<Int>) {
        var mixer: [Int: Int] = [:]
        var ffn: [Int: Int] = [:]
        var fullAttnSlots: Set<Int> = []
        var decoderIdx = -1
        for (pIdx, ch) in pattern.enumerated() {
            switch ch {
            case "M":
                decoderIdx += 1
                mixer[pIdx] = decoderIdx
            case "*":
                decoderIdx += 1
                mixer[pIdx] = decoderIdx
                fullAttnSlots.insert(pIdx)
            case "-", "E":
                if decoderIdx >= 0 { ffn[pIdx] = decoderIdx }
            default:
                break
            }
        }
        return (mixer, ffn, fullAttnSlots)
    }

    /// Parse `layers.<N>.<module>` into `(layerIdx, moduleName, isMegatron)`.
    static func parseModuleKey(_ base: String) -> (rawIdx: Int, module: String, isMegatron: Bool)? {
        var s = base
        if s.hasPrefix("decoder.") { s.removeFirst("decoder.".count) }
        if s.hasPrefix("model.") { s.removeFirst("model.".count) }
        guard s.hasPrefix("layers.") else { return nil }
        s.removeFirst("layers.".count)
        guard let dot = s.firstIndex(of: "."), let idx = Int(s[..<dot]), idx >= 0 else { return nil }
        let rest = String(s[s.index(after: dot)...])
        switch rest {
        // HF naming
        case "self_attn.q_proj", "mixer.q_proj": return (idx, "q_proj", false)
        case "self_attn.k_proj", "mixer.k_proj": return (idx, "k_proj", false)
        case "self_attn.v_proj", "mixer.v_proj": return (idx, "v_proj", false)
        case "self_attn.o_proj", "self_attn.out_proj", "mixer.o_proj": return (idx, "o_proj", false)
        case "self_attn.qkv_proj", "self_attn.in_proj_qkv": return (idx, "qkv_proj", false)
        case "self_attn.in_proj_z": return (idx, "in_proj_z", false)
        case "self_attn.wqkv_gate": return (idx, "wqkv_gate", false)
        case "mlp.w1", "mlp.up_proj": return (idx, "mlp_w1", false)
        case "mlp.w2", "mlp.down_proj": return (idx, "mlp_w2", false)
        case "mlp.shared_experts.w1", "mlp.shared_experts.up_proj": return (idx, "shared_w1", false)
        case "mlp.shared_experts.w2", "mlp.shared_experts.down_proj": return (idx, "shared_w2", false)
        case "mlp.routed_expert_down_proj", "mlp.fc1_latent_proj": return (idx, "moe_down", false)
        case "mlp.routed_expert_up_proj", "mlp.fc2_latent_proj": return (idx, "moe_up", false)
        // Megatron / Mistral native naming
        case "attention.wq": return (idx, "wq", true)
        case "attention.wk": return (idx, "wk", true)
        case "attention.wv": return (idx, "wv", true)
        case "attention.wo": return (idx, "wo", true)
        case "attention.wqkv_gate": return (idx, "wqkv_gate", true)
        case "feed_forward.w1": return (idx, "w1", true)
        case "feed_forward.w2": return (idx, "w2", true)
        case "shared_experts.w1", "feed_forward.shared_experts.w1": return (idx, "shared_w1", true)
        case "shared_experts.w2", "feed_forward.shared_experts.w2": return (idx, "shared_w2", true)
        case "feed_forward.routed_expert_down_proj": return (idx, "moe_down", true)
        case "feed_forward.routed_expert_up_proj": return (idx, "moe_up", true)
        default: return nil
        }
    }

    static func resolveTarget(module: String, layerIdx: Int, spec: LayerSpec) -> LoRATarget? {
        switch module {
        case "q_proj", "wq":
            return spec.isLinear ? .gdpQ(layerIdx) : .mqaQ(layerIdx)
        case "k_proj", "wk":
            return spec.isLinear ? .gdpK(layerIdx) : .mqaK(layerIdx)
        case "v_proj", "wv":
            return spec.isLinear ? .gdpV(layerIdx) : .mqaV(layerIdx)
        case "qkv_proj":
            return spec.isLinear ? .gdpQKV(layerIdx) : .mqaQKV(layerIdx)
        case "in_proj_z":
            return spec.isLinear ? .gdpGate(layerIdx) : nil
        case "o_proj", "wo":
            return spec.isLinear ? .gdpO(layerIdx) : .mqaO(layerIdx)
        case "wqkv_gate":
            return spec.isLinear ? .gdpQKVGate(layerIdx) : nil
        case "mlp_w1", "w1":
            return spec.ffn == .dense ? .denseW1(layerIdx) : nil
        case "mlp_w2", "w2":
            return spec.ffn == .dense ? .denseW2(layerIdx) : nil
        case "shared_w1":
            return spec.ffn == .moe ? .sharedW1(layerIdx) : nil
        case "shared_w2":
            return spec.ffn == .moe ? .sharedW2(layerIdx) : nil
        case "moe_down":
            return spec.ffn == .moe ? .moeDown(layerIdx) : nil
        case "moe_up":
            return spec.ffn == .moe ? .moeUp(layerIdx) : nil
        default:
            return nil
        }
    }

    static func expectedDimensions(for target: LoRATarget, config c: MistralModelConfig) -> (inDim: Int, outDim: Int) {
        switch target {
        case .mqaQ: return (c.hiddenSize, c.mqaQSize)
        case .mqaK: return (c.hiddenSize, c.numKeyValueHeads * c.headDim)
        case .mqaV: return (c.hiddenSize, c.numKeyValueHeads * c.vHeadDim)
        case .mqaQKV: return (c.hiddenSize, c.mqaQKVSize)
        case .mqaO: return (c.numAttentionHeads * c.vHeadDim, c.hiddenSize)
        case .gdpQ: return (c.hiddenSize, c.gdpQDim)
        case .gdpK: return (c.hiddenSize, c.gdpKDim)
        case .gdpV: return (c.hiddenSize, c.gdpVDim)
        case .gdpQKV: return (c.hiddenSize, c.gdpConvDim)
        case .gdpGate: return (c.hiddenSize, c.gdpOutDim)
        case .gdpQKVGate: return (c.hiddenSize, c.gdpConvDim + c.gdpOutDim)
        case .gdpO: return (c.gdpOutDim, c.hiddenSize)
        case .denseW1: return (c.hiddenSize, c.intermediateSize)
        case .denseW2: return (c.intermediateSize, c.hiddenSize)
        case .sharedW1: return (c.hiddenSize, c.moeIntermediateSize * c.nSharedExperts)
        case .sharedW2: return (c.moeIntermediateSize * c.nSharedExperts, c.hiddenSize)
        case .moeDown: return (c.hiddenSize, c.moeLatentSize)
        case .moeUp: return (c.moeLatentSize, c.hiddenSize)
        }
    }

    private static func loadAsBF16Buffer(reader: SafetensorsReader, name: String, info: TensorInfo,
                                         context: MetalContext) throws -> MTLBuffer {
        if info.dtype == .bf16 {
            let b = try context.makeBuffer(length: info.byteCount, label: "lora.\(name)")
            try reader.readBytes(name, offset: 0, count: info.byteCount, into: b.contents())
            return b
        }
        let floats = try reader.floats(name)
        return try context.makeBuffer(array: floats.map(BF16.fromFloat), label: "lora.\(name)")
    }
}
