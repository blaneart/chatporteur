import Foundation

public enum MixerType: String, Sendable, Codable { case linearAttention = "linear_attention", fullAttention = "full_attention" }
public enum FFNType: String, Sendable, Codable { case dense, moe, none }

public struct LayerSpec: Sendable, Equatable {
    public var index: Int
    public var mixer: MixerType
    public var ffn: FFNType
    public var useSparse: Bool
    public var hasIndexer: Bool
    public var isLinear: Bool { mixer == .linearAttention }
    public var isMoE: Bool { ffn == .moe }
}

public struct MTPConfig: Codable, Sendable, Equatable {
    public var nLayers: Int = 1
    public var depth: Int = 3
    public var normStrategy: String = "megatron"
    public var isMoE: Bool = true
    public var shortcutMoE: Bool = true
    public var dsaTopK: Int? = 2048
    public var dsaHeads: Int = 4
    public var dsaHeadDim: Int = 128
    public var dsaNormEps: Float = 1e-6

    public init() {}

    enum CodingKeys: String, CodingKey {
        case nLayers = "n_layers", depth, normStrategy = "norm_strategy", isMoE = "is_moe", shortcutMoE = "shortcut_moe", dsa
    }
    enum DSAKeys: String, CodingKey { case topk, nHeads = "n_heads", headDim = "head_dim", normEps = "norm_eps" }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        nLayers = try c.decodeIfPresent(Int.self, forKey: .nLayers) ?? 1
        depth = try c.decodeIfPresent(Int.self, forKey: .depth) ?? 3
        normStrategy = try c.decodeIfPresent(String.self, forKey: .normStrategy) ?? "megatron"
        isMoE = try c.decodeIfPresent(Bool.self, forKey: .isMoE) ?? true
        shortcutMoE = try c.decodeIfPresent(Bool.self, forKey: .shortcutMoE) ?? false
        if (try? c.decodeNil(forKey: .dsa)) == false, let d = try? c.nestedContainer(keyedBy: DSAKeys.self, forKey: .dsa) {
            dsaTopK = try d.decodeIfPresent(Int.self, forKey: .topk)
            dsaHeads = try d.decodeIfPresent(Int.self, forKey: .nHeads) ?? 4
            dsaHeadDim = try d.decodeIfPresent(Int.self, forKey: .headDim) ?? 128
            dsaNormEps = try d.decodeIfPresent(Float.self, forKey: .normEps) ?? 1e-6
        } else {
            dsaTopK = nil
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(nLayers, forKey: .nLayers); try c.encode(depth, forKey: .depth)
        try c.encode(normStrategy, forKey: .normStrategy); try c.encode(isMoE, forKey: .isMoE)
        try c.encode(shortcutMoE, forKey: .shortcutMoE)
        var d = c.nestedContainer(keyedBy: DSAKeys.self, forKey: .dsa)
        try d.encodeIfPresent(dsaTopK, forKey: .topk); try d.encode(dsaHeads, forKey: .nHeads)
        try d.encode(dsaHeadDim, forKey: .headDim); try d.encode(dsaNormEps, forKey: .normEps)
    }
}

/// Pixtral vision encoder configuration (`vision_config` block of `config.json`).
public struct VisionConfig: Codable, Sendable, Equatable {
    public var modelType: String = "pixtral"
    public var hiddenSize: Int = 2048
    public var intermediateSize: Int = 6144
    public var numHiddenLayers: Int = 30
    public var numAttentionHeads: Int = 16
    public var headDim: Int = 128
    public var numChannels: Int = 3
    public var imageSize: Int = 1540
    public var patchSize: Int = 14
    public var ropeTheta: Float = 10000.0
    public var hiddenAct: String = "silu"
    public var rmsNormEps: Float = 1e-5

    public init(modelType: String = "pixtral", hiddenSize: Int = 2048, intermediateSize: Int = 6144,
                numHiddenLayers: Int = 30, numAttentionHeads: Int = 16, headDim: Int = 128,
                numChannels: Int = 3, imageSize: Int = 1540, patchSize: Int = 14,
                ropeTheta: Float = 10000.0, hiddenAct: String = "silu", rmsNormEps: Float = 1e-5) {
        self.modelType = modelType; self.hiddenSize = hiddenSize; self.intermediateSize = intermediateSize
        self.numHiddenLayers = numHiddenLayers; self.numAttentionHeads = numAttentionHeads
        self.headDim = headDim; self.numChannels = numChannels; self.imageSize = imageSize
        self.patchSize = patchSize; self.ropeTheta = ropeTheta; self.hiddenAct = hiddenAct
        self.rmsNormEps = rmsNormEps
    }

    enum CodingKeys: String, CodingKey {
        case modelType = "model_type", hiddenSize = "hidden_size", intermediateSize = "intermediate_size",
             numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads",
             headDim = "head_dim", numChannels = "num_channels", imageSize = "image_size",
             patchSize = "patch_size", ropeTheta = "rope_theta", hiddenAct = "hidden_act",
             rmsNormEps = "rms_norm_eps"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        modelType = try c.decodeIfPresent(String.self, forKey: .modelType) ?? "pixtral"
        hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 2048
        intermediateSize = try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 6144
        numHiddenLayers = try c.decodeIfPresent(Int.self, forKey: .numHiddenLayers) ?? 30
        numAttentionHeads = try c.decodeIfPresent(Int.self, forKey: .numAttentionHeads) ?? 16
        headDim = try c.decodeIfPresent(Int.self, forKey: .headDim) ?? (hiddenSize / max(1, numAttentionHeads))
        numChannels = try c.decodeIfPresent(Int.self, forKey: .numChannels) ?? 3
        imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 1540
        patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10000.0
        hiddenAct = try c.decodeIfPresent(String.self, forKey: .hiddenAct) ?? "silu"
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-5
    }
}

/// Pixtral image preprocessing parameters (`preprocessor_config.json`, falling back to CLIP/Pixtral defaults).
public struct VisionPreprocessConfig: Codable, Sendable, Equatable {
    public var imageMean: [Float] = [0.48145466, 0.4578275, 0.40821073]
    public var imageStd: [Float] = [0.26862954, 0.26130258, 0.27577711]
    public var rescaleFactor: Float = 1.0 / 255.0
    public var longestEdge: Int = 1540

    public init(imageMean: [Float] = [0.48145466, 0.4578275, 0.40821073],
                imageStd: [Float] = [0.26862954, 0.26130258, 0.27577711],
                rescaleFactor: Float = 1.0 / 255.0, longestEdge: Int = 1540) {
        self.imageMean = imageMean; self.imageStd = imageStd
        self.rescaleFactor = rescaleFactor; self.longestEdge = longestEdge
    }

    public static func load(from directory: String, defaultLongestEdge: Int) -> VisionPreprocessConfig {
        var cfg = VisionPreprocessConfig(longestEdge: defaultLongestEdge)
        let path = (directory as NSString).appendingPathComponent("preprocessor_config.json")
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)),
              let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return cfg
        }
        if let m = raw["image_mean"] as? [NSNumber], m.count == 3 { cfg.imageMean = m.map(\.floatValue) }
        if let s = raw["image_std"] as? [NSNumber], s.count == 3 { cfg.imageStd = s.map(\.floatValue) }
        if let r = raw["rescale_factor"] as? NSNumber { cfg.rescaleFactor = r.floatValue }
        if let sz = raw["size"] as? [String: Any], let le = sz["longest_edge"] as? Int, le > 0 {
            cfg.longestEdge = le
        }
        return cfg
    }
}

/// Per-projection quantization override (`quantization` block of config.json).
public struct QuantSpec: Sendable, Equatable, Codable {
    public var bits: Int
    public var groupSize: Int
    public var mode: String
}

/// Text-decoder configuration for Mistral 5 (NemoChonk). Parses the real `config.json`
/// (`text_config` nested or flat) and builds synthetic test configs.
public struct MistralModelConfig: Codable, Sendable, Equatable {
    public var modelType = "mistral_large5"
    public var vocabSize = 262_144
    public var hiddenSize = 3072
    public var numHiddenLayers = 40
    public var numAttentionHeads = 16
    public var numKeyValueHeads = 1
    public var headDim = 256
    public var vHeadDim = 256
    public var intermediateSize = 12_288
    public var rmsNormEps: Float = 1e-5
    public var tieWordEmbeddings = false
    public var hybridLayerPattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    public var layerTypes: [MixerType] = []
    public var ffnLayerTypes: [FFNType] = []
    public var indexTopkPattern: [String] = []
    public var activationTanhClampScale: Float = 16
    public var numResidualStreams = 3
    public var wideResidualMaxForget: Float = 0.1
    public var linearNumKeyHeads = 24
    public var linearNumValueHeads = 24
    public var linearKeyHeadDim = 128
    public var linearValueHeadDim = 64
    public var linearConvKernelDim = 4
    public var linearNumHouseholder = 3
    public var linearDecayLowerBound: Float? = nil
    public var nRoutedExperts = 512
    public var numExpertsPerTok = 10
    public var moeIntermediateSize = 4096
    public var moeLatentSize = 768
    public var nSharedExperts = 1
    public var routedScalingFactor: Float = 3.16
    public var useLoadBalancingBias = true
    public var routerBiasSpace = "score"
    public var scoringFunc = "sigmoid"
    public var normTopkProb = true
    public var indexTopk: Int? = 2048
    public var indexNHeads = 4
    public var indexHeadDim = 128
    public var indexerNormEps: Float = 1e-6
    public var unembLogitsInFP32 = true
    /// Longest context the model was made for, in tokens.
    public var maxPositionEmbeddings = 1_048_576
    public var mtp: MTPConfig? = nil
    public var eosTokenId = 2
    public var bosTokenId = 1
    /// Global default + per-module quantization from the top-level config.
    public var defaultQuant: QuantSpec? = nil
    public var quantOverrides: [String: QuantSpec] = [:]
    /// Optional Pixtral vision tower + Mistral 3 multimodal projector config (present on Nano; nil on Flash).
    public var vision: VisionConfig? = nil
    public var visionPreprocess: VisionPreprocessConfig = VisionPreprocessConfig()
    public var spatialMergeSize: Int = 2
    public var imageTokenId: Int = 10
    public var imageBreakTokenId: Int = 12
    public var imageEndTokenId: Int = 13
    public var projectorGeluTanhApproximate: Bool = true
    public var addPreMMProjectorLayerNorm: Bool = true
    public var adapterBias: Bool = false

    public init() { finalize() }

    enum K: String, CodingKey {
        case modelType = "model_type", vocabSize = "vocab_size", hiddenSize = "hidden_size"
        case numHiddenLayers = "num_hidden_layers", numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads", headDim = "head_dim", vHeadDim = "v_head_dim"
        case intermediateSize = "intermediate_size", rmsNormEps = "rms_norm_eps", tieWordEmbeddings = "tie_word_embeddings"
        case hybridLayerPattern = "hybrid_layer_pattern", layerTypes = "layer_types", ffnLayerTypes = "ffn_layer_types"
        case indexTopkPattern = "index_topk_pattern", indexSharing = "index_sharing"
        case activationTanhClampScale = "activation_tanh_clamp_scale"
        case numResidualStreams = "num_residual_streams", wideResidualMaxForget = "wide_residual_max_forget"
        case linearNumKeyHeads = "linear_num_key_heads", linearNumValueHeads = "linear_num_value_heads"
        case linearKeyHeadDim = "linear_key_head_dim", linearValueHeadDim = "linear_value_head_dim"
        case linearConvKernelDim = "linear_conv_kernel_dim", linearNumHouseholder = "linear_num_householder"
        case linearDecayLowerBound = "linear_decay_lower_bound", nRoutedExperts = "n_routed_experts"
        case numExpertsPerTok = "num_experts_per_tok", moeIntermediateSize = "moe_intermediate_size"
        case moeLatentSize = "moe_latent_size", nSharedExperts = "n_shared_experts"
        case routedScalingFactor = "routed_scaling_factor", useLoadBalancingBias = "use_load_balancing_bias"
        case routerBiasSpace = "router_bias_space", scoringFunc = "scoring_func", normTopkProb = "norm_topk_prob"
        case indexTopk = "index_topk", indexNHeads = "index_n_heads", indexHeadDim = "index_head_dim"
        case indexerNormEps = "indexer_norm_eps", unembLogitsInFP32 = "unemb_logits_in_fp32", mtp = "mtp_config"
        case maxPositionEmbeddings = "max_position_embeddings"
        case numNextnPredictLayers = "num_nextn_predict_layers", mtpDepth = "mtp_depth"
        case mtpNormStrategy = "mtp_norm_strategy", mtpIsMoE = "mtp_is_moe", mtpShortcutMoE = "mtp_shortcut_moe"
        case eosTokenId = "eos_token_id", bosTokenId = "bos_token_id"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: K.self)
        func v<T: Decodable>(_ k: K, _ d: T) throws -> T { try c.decodeIfPresent(T.self, forKey: k) ?? d }
        modelType = try v(.modelType, modelType)
        vocabSize = try v(.vocabSize, vocabSize)
        maxPositionEmbeddings = try v(.maxPositionEmbeddings, maxPositionEmbeddings)
        hiddenSize = try v(.hiddenSize, hiddenSize)
        numHiddenLayers = try v(.numHiddenLayers, numHiddenLayers)
        numAttentionHeads = try v(.numAttentionHeads, numAttentionHeads)
        numKeyValueHeads = try v(.numKeyValueHeads, numKeyValueHeads)
        headDim = try v(.headDim, headDim)
        vHeadDim = try v(.vHeadDim, headDim)
        intermediateSize = try v(.intermediateSize, intermediateSize)
        rmsNormEps = try v(.rmsNormEps, rmsNormEps)
        tieWordEmbeddings = try v(.tieWordEmbeddings, tieWordEmbeddings)
        hybridLayerPattern = try v(.hybridLayerPattern, hybridLayerPattern)
        layerTypes = try v(.layerTypes, [])
        ffnLayerTypes = try v(.ffnLayerTypes, [])
        indexTopkPattern = try v(.indexTopkPattern, [])
        if indexTopkPattern.isEmpty, let sharing = try c.decodeIfPresent([String].self, forKey: .indexSharing) {
            indexTopkPattern = sharing.map { mode in
                switch mode {
                case "full": return "F"
                case "shared": return "S"
                default: return "D"
                }
            }
        }
        activationTanhClampScale = try v(.activationTanhClampScale, activationTanhClampScale)
        numResidualStreams = try v(.numResidualStreams, numResidualStreams)
        wideResidualMaxForget = try v(.wideResidualMaxForget, wideResidualMaxForget)
        linearNumKeyHeads = try v(.linearNumKeyHeads, linearNumKeyHeads)
        linearNumValueHeads = try v(.linearNumValueHeads, linearNumValueHeads)
        linearKeyHeadDim = try v(.linearKeyHeadDim, linearKeyHeadDim)
        linearValueHeadDim = try v(.linearValueHeadDim, linearValueHeadDim)
        linearConvKernelDim = try v(.linearConvKernelDim, linearConvKernelDim)
        linearNumHouseholder = try v(.linearNumHouseholder, linearNumHouseholder)
        linearDecayLowerBound = try c.decodeIfPresent(Float.self, forKey: .linearDecayLowerBound)
        nRoutedExperts = try v(.nRoutedExperts, nRoutedExperts)
        numExpertsPerTok = try v(.numExpertsPerTok, numExpertsPerTok)
        moeIntermediateSize = try v(.moeIntermediateSize, moeIntermediateSize)
        moeLatentSize = try v(.moeLatentSize, moeLatentSize)
        nSharedExperts = try v(.nSharedExperts, nSharedExperts)
        routedScalingFactor = try v(.routedScalingFactor, routedScalingFactor)
        useLoadBalancingBias = try v(.useLoadBalancingBias, useLoadBalancingBias)
        routerBiasSpace = try v(.routerBiasSpace, routerBiasSpace)
        scoringFunc = try v(.scoringFunc, scoringFunc)
        normTopkProb = try v(.normTopkProb, normTopkProb)
        if c.contains(.indexTopk) {
            indexTopk = try c.decodeIfPresent(Int.self, forKey: .indexTopk)
        }
        indexNHeads = try v(.indexNHeads, indexNHeads)
        indexHeadDim = try v(.indexHeadDim, indexHeadDim)
        indexerNormEps = try v(.indexerNormEps, indexerNormEps)
        unembLogitsInFP32 = try v(.unembLogitsInFP32, unembLogitsInFP32)
        mtp = try c.decodeIfPresent(MTPConfig.self, forKey: .mtp)
        if mtp == nil {
            let nNext = try v(.numNextnPredictLayers, 0)
            if nNext > 0 {
                var m = MTPConfig()
                m.nLayers = nNext
                m.depth = try v(.mtpDepth, 3)
                m.normStrategy = try v(.mtpNormStrategy, "megatron")
                m.isMoE = try v(.mtpIsMoE, true)
                m.shortcutMoE = try v(.mtpShortcutMoE, false)
                m.dsaTopK = indexTopk
                m.dsaHeads = indexNHeads
                m.dsaHeadDim = indexHeadDim
                m.dsaNormEps = indexerNormEps
                mtp = m
            }
        }
        if let e = try? c.decodeIfPresent(Int.self, forKey: .eosTokenId) {
            eosTokenId = e
        } else if let es = try? c.decodeIfPresent([Int].self, forKey: .eosTokenId), let first = es.first {
            eosTokenId = first
        }
        bosTokenId = try v(.bosTokenId, bosTokenId)
        finalize()
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: K.self)
        try c.encode(modelType, forKey: .modelType); try c.encode(vocabSize, forKey: .vocabSize)
        try c.encode(hiddenSize, forKey: .hiddenSize); try c.encode(numHiddenLayers, forKey: .numHiddenLayers)
        try c.encode(numAttentionHeads, forKey: .numAttentionHeads); try c.encode(numKeyValueHeads, forKey: .numKeyValueHeads)
        try c.encode(headDim, forKey: .headDim); try c.encode(vHeadDim, forKey: .vHeadDim)
        try c.encode(intermediateSize, forKey: .intermediateSize); try c.encode(rmsNormEps, forKey: .rmsNormEps)
        try c.encode(tieWordEmbeddings, forKey: .tieWordEmbeddings)
        try c.encode(hybridLayerPattern, forKey: .hybridLayerPattern); try c.encode(layerTypes, forKey: .layerTypes)
        try c.encode(ffnLayerTypes, forKey: .ffnLayerTypes); try c.encode(indexTopkPattern, forKey: .indexTopkPattern)
        try c.encode(activationTanhClampScale, forKey: .activationTanhClampScale)
        try c.encode(numResidualStreams, forKey: .numResidualStreams); try c.encode(wideResidualMaxForget, forKey: .wideResidualMaxForget)
        try c.encode(linearNumKeyHeads, forKey: .linearNumKeyHeads); try c.encode(linearNumValueHeads, forKey: .linearNumValueHeads)
        try c.encode(linearKeyHeadDim, forKey: .linearKeyHeadDim); try c.encode(linearValueHeadDim, forKey: .linearValueHeadDim)
        try c.encode(linearConvKernelDim, forKey: .linearConvKernelDim); try c.encode(linearNumHouseholder, forKey: .linearNumHouseholder)
        try c.encodeIfPresent(linearDecayLowerBound, forKey: .linearDecayLowerBound)
        try c.encode(nRoutedExperts, forKey: .nRoutedExperts); try c.encode(numExpertsPerTok, forKey: .numExpertsPerTok)
        try c.encode(moeIntermediateSize, forKey: .moeIntermediateSize); try c.encode(moeLatentSize, forKey: .moeLatentSize)
        try c.encode(nSharedExperts, forKey: .nSharedExperts); try c.encode(routedScalingFactor, forKey: .routedScalingFactor)
        try c.encode(useLoadBalancingBias, forKey: .useLoadBalancingBias); try c.encode(routerBiasSpace, forKey: .routerBiasSpace)
        try c.encode(scoringFunc, forKey: .scoringFunc); try c.encode(normTopkProb, forKey: .normTopkProb)
        try c.encodeIfPresent(indexTopk, forKey: .indexTopk); try c.encode(indexNHeads, forKey: .indexNHeads)
        try c.encode(indexHeadDim, forKey: .indexHeadDim); try c.encode(indexerNormEps, forKey: .indexerNormEps)
        try c.encode(unembLogitsInFP32, forKey: .unembLogitsInFP32)
        try c.encodeIfPresent(mtp, forKey: .mtp)
        try c.encode(maxPositionEmbeddings, forKey: .maxPositionEmbeddings)
        try c.encode(eosTokenId, forKey: .eosTokenId); try c.encode(bosTokenId, forKey: .bosTokenId)
    }

    /// Fill derived lists (pattern parsing, index pattern), mirroring `TextConfig.__post_init__`.
    public mutating func finalize() {
        if layerTypes.isEmpty || ffnLayerTypes.isEmpty {
            if let (m, f) = try? Self.parsePattern(hybridLayerPattern) {
                layerTypes = m; ffnLayerTypes = f
            }
        }
        numHiddenLayers = layerTypes.count
        if indexTopkPattern.isEmpty && indexTopk != nil {
            indexTopkPattern = layerTypes.map { $0 == .fullAttention ? "F" : "D" }
        }
    }

    public static func parsePattern(_ pattern: String) throws -> ([MixerType], [FFNType]) {
        var mixers: [MixerType] = []
        var ffns: [FFNType] = []
        for (i, ch) in pattern.enumerated() {
            switch ch {
            case "M": mixers.append(.linearAttention); ffns.append(.none)
            case "*": mixers.append(.fullAttention); ffns.append(.none)
            case "-", "E":
                guard let lastF = ffns.last, lastF == .none else {
                    throw NSError(domain: "MistralModelConfig", code: 1,
                                  userInfo: [NSLocalizedDescriptionKey: "unexpected \(ch) at \(i) in \(pattern)"])
                }
                ffns[ffns.count - 1] = ch == "-" ? .dense : .moe
            default:
                throw NSError(domain: "MistralModelConfig", code: 1,
                              userInfo: [NSLocalizedDescriptionKey: "unexpected \(ch) at \(i) in \(pattern)"])
            }
        }
        return (mixers, ffns)
    }

    public var layerSpecs: [LayerSpec] {
        let useDSA = indexTopk != nil
        return (0..<numHiddenLayers).map { i in
            let mixer = layerTypes[i]
            var sparse = false, idx = false
            if useDSA && mixer == .fullAttention {
                if i < indexTopkPattern.count {
                    let mode = indexTopkPattern[i]
                    sparse = mode == "F" || mode == "S"
                    idx = mode == "F"
                } else { sparse = true; idx = true }
            }
            return LayerSpec(index: i, mixer: mixer, ffn: ffnLayerTypes[i], useSparse: sparse, hasIndexer: idx)
        }
    }

    // MARK: Derived dims
    public var gdpQDim: Int { linearNumKeyHeads * linearKeyHeadDim }
    public var gdpKDim: Int { linearNumKeyHeads * linearNumHouseholder * linearKeyHeadDim }
    public var gdpVDim: Int { linearNumValueHeads * linearNumHouseholder * linearValueHeadDim }
    public var gdpConvDim: Int { gdpQDim + gdpKDim + gdpVDim }
    public var gdpOutDim: Int { linearNumValueHeads * linearValueHeadDim }
    public var gdpDecayBetaDim: Int { linearNumValueHeads * (1 + linearNumHouseholder) }
    public var mqaQSize: Int { numAttentionHeads * headDim }
    public var mqaQKVSize: Int { mqaQSize + numKeyValueHeads * (headDim + vHeadDim) }

    /// Whether the main layers' attention rows have the shape `FP8Cache` is defined for. Mistral runs those layers with an
    /// FP8 cache (`dsa.fp8_kv_cache` in params.json) on Nano and Flash; converted checkpoints drop that flag.
    public var supportsFP8Cache: Bool {
        numKeyValueHeads == 1 && headDim == FP8Cache.headDim && vHeadDim == FP8Cache.headDim
            && (indexTopk == nil || indexHeadDim == FP8Cache.indexerDim)
    }

    /// Exact KV + DSA-indexer + `idxScores` scratch bytes `MistralEngine` uses once `maxContext` tokens are filled.
    /// The caches grow in `contextGrowthStep` steps, so shorter conversations use less. With `fp8` the main layers store
    /// FP8 rows; the MTP layer is FP32 either way.
    public func kvCacheBytes(maxContext: Int, includeMTP: Bool = true, maxRows: Int = 32, fp8: Bool = false) -> Int {
        let mqaSpecs = layerSpecs.filter { !$0.isLinear }
        var rowBytes = mqaSpecs.count * (fp8 ? FP8Cache.kvRowBytes : (headDim + vHeadDim) * 4)
            + mqaSpecs.filter(\.hasIndexer).count * (fp8 ? FP8Cache.indexerRowBytes : indexHeadDim * 4)
        if includeMTP, let m = mtp {
            rowBytes += (headDim + vHeadDim + (m.dsaTopK != nil ? m.dsaHeadDim : 0)) * 4
        }
        return max(0, maxContext) * (rowBytes + max(0, maxRows) * 4)
    }

    /// Activation buffers `MistralEngine` allocates to read prompts `rows` tokens at a time, beyond those for 32 rows.
    /// About 1.2 MB per token on Flash. `PromptChunkTests` compares it with what the engine allocates.
    public func longChunkBytes(rows: Int) -> Int {
        let D = hiddenSize, k = numExpertsPerTok
        var floats = (numResidualStreams + 15) * D                                    // residual streams, layer and MTP activations
        floats += 2 * gdpConvDim + 3 * gdpOutDim + gdpDecayBetaDim                    // recurrent layers
        floats += mqaQKVSize + numAttentionHeads * vHeadDim                           // attention
        floats += max(indexNHeads * indexHeadDim, (mtp?.dsaHeads ?? 1) * (mtp?.dsaHeadDim ?? 1))
        floats += max(8, indexNHeads, mtp?.dsaHeads ?? 8) + max(indexTopk ?? 1, mtp?.dsaTopK ?? 1)
        floats += max(intermediateSize, 1) + moeIntermediateSize * nSharedExperts     // dense and shared experts
        floats += nRoutedExperts + 4 * moeLatentSize                                  // routed experts
        floats += k * (moeIntermediateSize + moeLatentSize + 8)
        return max(0, rows - 32) * (floats + 9) * 4
    }

    /// The second set of buffers for reading chunks of `rows` tokens in pairs (`EngineOptions.pairPromptChunks`). About
    /// 0.2 MB per token on Flash.
    public func chunkPairBytes(rows: Int) -> Int {
        guard rows > 32 else { return 0 }   // single blocks aren't paired
        let k = numExpertsPerTok
        var floats = (numResidualStreams + 2) * hiddenSize                            // residual streams, layer output, hidden
        floats += max(indexTopk ?? 1, mtp?.dsaTopK ?? 1)                              // selected context rows
        floats += 3 * k + (k + 1) * moeLatentSize                                     // routes, expert inputs and outputs
        return rows * (floats + 2) * 4                                                // and the token and image row numbers
    }

    /// Everything the default options add for reading long prompts on Flash. Nano's original weights also need
    /// `PackedExperts.promptStagingBytes`.
    public var streamedChunkBytes: Int {
        let o = EngineOptions(), rows = o.streamedPrefillChunkRows
        return longChunkBytes(rows: rows) + (o.pairPromptChunks ? chunkPairBytes(rows: rows) : 0)
    }

    // MARK: Loading

    /// Parse a `config.json` (HF nested `text_config`, or flat) including quantization & vision metadata.
    /// Also checks for a sidecar `vision_config.json` when `config.json` omits `vision_config`
    /// (e.g. Flash 422B with official Pixtral vision weights attached via `vision.safetensors`).
    public static func load(path: String) throws -> MistralModelConfig {
        var file = path
        var dir = (path as NSString).deletingLastPathComponent
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: path, isDirectory: &isDir), isDir.boolValue {
            dir = path
            file = (path as NSString).appendingPathComponent("config.json")
        }
        let data = try Data(contentsOf: URL(fileURLWithPath: file))
        var cfg = try parse(data: data)
        if cfg.vision == nil {
            let sidecar = (dir as NSString).appendingPathComponent("vision_config.json")
            if let sData = try? Data(contentsOf: URL(fileURLWithPath: sidecar)),
               let sObj = try? JSONSerialization.jsonObject(with: sData) as? [String: Any] {
                try applyVisionMetadata(from: sObj, to: &cfg)
            }
        }
        if let vc = cfg.vision {
            cfg.visionPreprocess = VisionPreprocessConfig.load(from: dir, defaultLongestEdge: vc.imageSize)
        }
        return cfg
    }

    /// Fast filesystem check for whether a checkpoint directory has vision config + weights available.
    public static func directorySupportsVision(_ directory: String) -> Bool {
        let dir = directory.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !dir.isEmpty else { return false }
        let fm = FileManager.default
        let sidecarCfg = (dir as NSString).appendingPathComponent("vision_config.json")
        let sidecarWeights = (dir as NSString).appendingPathComponent("vision.safetensors")
        if fm.fileExists(atPath: sidecarCfg), fm.fileExists(atPath: sidecarWeights) {
            return true
        }
        let cfgPath = (dir as NSString).appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: cfgPath)),
              let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return false
        }
        return raw["vision_config"] is [String: Any] || raw["vision_encoder"] is [String: Any]
    }

    private static func applyVisionMetadata(from raw: [String: Any], to cfg: inout MistralModelConfig) throws {
        if let vObj = (raw["vision_config"] as? [String: Any]) ?? (raw["vision_encoder"] as? [String: Any]) {
            let vData = try JSONSerialization.data(withJSONObject: vObj)
            let vc = try JSONDecoder().decode(VisionConfig.self, from: vData)
            cfg.vision = vc
            cfg.visionPreprocess = VisionPreprocessConfig(longestEdge: vc.imageSize)
            if let sms = vObj["spatial_merge_size"] as? Int, sms > 0 { cfg.spatialMergeSize = sms }
            if let idx = (vObj["image_token_index"] as? Int) ?? (vObj["image_token_id"] as? Int) { cfg.imageTokenId = idx }
            if let brk = vObj["image_break_token_id"] as? Int { cfg.imageBreakTokenId = brk }
            if let end = vObj["image_end_token_id"] as? Int { cfg.imageEndTokenId = end }
            if let tanhApprox = vObj["projector_gelu_tanh_approximate"] as? Bool { cfg.projectorGeluTanhApproximate = tanhApprox }
            if let preNorm = vObj["add_pre_mm_projector_layer_norm"] as? Bool { cfg.addPreMMProjectorLayerNorm = preNorm }
            if let bias = (vObj["adapter_bias"] as? Bool) ?? (vObj["multimodal_projector_bias"] as? Bool) { cfg.adapterBias = bias }
        }
        if let sms = raw["spatial_merge_size"] as? Int, sms > 0 { cfg.spatialMergeSize = sms }
        if let idx = (raw["image_token_index"] as? Int) ?? (raw["image_token_id"] as? Int) { cfg.imageTokenId = idx }
        if let brk = raw["image_break_token_id"] as? Int { cfg.imageBreakTokenId = brk }
        if let end = raw["image_end_token_id"] as? Int { cfg.imageEndTokenId = end }
        if let tanhApprox = raw["projector_gelu_tanh_approximate"] as? Bool { cfg.projectorGeluTanhApproximate = tanhApprox }
        if let preNorm = raw["add_pre_mm_projector_layer_norm"] as? Bool { cfg.addPreMMProjectorLayerNorm = preNorm }
        if let bias = (raw["adapter_bias"] as? Bool) ?? (raw["multimodal_projector_bias"] as? Bool) { cfg.adapterBias = bias }
    }

    public static func parse(data: Data) throws -> MistralModelConfig {
        guard let raw = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NSError(domain: "MistralModelConfig", code: 2, userInfo: [NSLocalizedDescriptionKey: "config is not an object"])
        }
        let textObj = (raw["text_config"] as? [String: Any]) ?? raw
        let textData = try JSONSerialization.data(withJSONObject: textObj)
        var cfg = try JSONDecoder().decode(MistralModelConfig.self, from: textData)
        if let eos = raw["eos_token_id"] as? Int { cfg.eosTokenId = eos }
        try applyVisionMetadata(from: raw, to: &cfg)
        if let q = (raw["quantization"] as? [String: Any]) ?? (raw["quantization_config"] as? [String: Any]) {
            if let b = q["bits"] as? Int {
                cfg.defaultQuant = QuantSpec(bits: b, groupSize: q["group_size"] as? Int ?? 64, mode: q["mode"] as? String ?? "affine")
            }
            for (k, v) in q {
                guard let d = v as? [String: Any], let b = d["bits"] as? Int else { continue }
                if SafetensorsReader.visionPrefixes.contains(where: { k.hasPrefix($0) }) { continue }
                var name = k
                if name.hasPrefix("language_model.") { name.removeFirst("language_model.".count) }
                cfg.quantOverrides[name] = QuantSpec(bits: b, groupSize: d["group_size"] as? Int ?? 64,
                                                     mode: d["mode"] as? String ?? "affine")
            }
        }
        if let oqh = raw["omlx_oqh"] as? [String: Any], let tensors = oqh["tensors"] as? [String: Any] {
            for (k, v) in tensors {
                guard let d = v as? [String: Any], let b = d["bits"] as? Int else { continue }
                var name = k
                if name.hasPrefix("language_model.") { name.removeFirst("language_model.".count) }
                cfg.quantOverrides[name] = QuantSpec(bits: b, groupSize: d["block"] as? Int ?? 256, mode: "oqh")
            }
        }
        return cfg
    }

    // MARK: Synthetic

    /// Small, kernel-compatible configuration (all head / group constraints of the Metal kernels hold).
    public static func synthetic(pattern: String = "M-M*EME", hidden: Int = 256, vocab: Int = 512,
                                 experts: Int = 64, topK: Int = 4, withMTP: Bool = true) -> MistralModelConfig {
        var c = MistralModelConfig()
        c.vocabSize = vocab
        c.hiddenSize = hidden
        c.numAttentionHeads = 2
        c.numKeyValueHeads = 1
        c.headDim = 64
        c.vHeadDim = 64
        c.intermediateSize = 512
        c.hybridLayerPattern = pattern
        c.layerTypes = []; c.ffnLayerTypes = []; c.indexTopkPattern = []
        c.linearNumKeyHeads = 2
        c.linearNumValueHeads = 2
        c.linearKeyHeadDim = 32
        c.linearValueHeadDim = 64
        c.nRoutedExperts = experts
        c.numExpertsPerTok = topK
        c.moeIntermediateSize = 128
        c.moeLatentSize = 128
        c.indexTopk = 8
        c.indexNHeads = 2
        c.indexHeadDim = 32
        if withMTP {
            var m = MTPConfig()
            m.depth = 3
            m.shortcutMoE = true
            m.dsaTopK = 8
            m.dsaHeads = 2
            m.dsaHeadDim = 32
            c.mtp = m
        }
        c.finalize()
        return c
    }

    // MARK: Bandwidth estimate

    public struct ActiveBytes: Sendable {
        public var denseBytes: Double
        public var routedBytes: Double
        public var lmHeadBytes: Double
        public var totalBytes: Double { denseBytes + routedBytes + lmHeadBytes }
        public var totalGB: Double { totalBytes / 1e9 }
    }

    func quant(_ module: String, defaultBits: Int) -> Int { quantOverrides[module]?.bits ?? defaultBits }

    /// Affine quantized matrix bytes (weights + bf16 scales + bf16 biases).
    static func qbytes(_ out: Int, _ inp: Int, bits: Int, group: Int = 64) -> Double {
        Double(out) * (Double(inp) * Double(bits) / 8 + Double(inp / group) * 4)
    }

    /// Estimated weight traffic per decoded token (mirrors `estimate_active_bytes_per_token`).
    public func estimateActiveBytesPerToken() -> ActiveBytes {
        let base = defaultQuant?.bits ?? 8
        let D = hiddenSize
        var dense = 0.0, routed = 0.0
        for spec in layerSpecs {
            let p = "model.layers.\(spec.index)"
            if spec.isLinear {
                dense += Self.qbytes(gdpConvDim + gdpOutDim, D, bits: quant("\(p).self_attn.wqkv_gate", defaultBits: base))
                dense += Double(gdpDecayBetaDim * D * 2)
                dense += Self.qbytes(D, gdpOutDim, bits: quant("\(p).self_attn.o_proj", defaultBits: base))
            } else {
                dense += Self.qbytes(mqaQKVSize, D, bits: quant("\(p).self_attn.qkv_proj", defaultBits: base))
                dense += Self.qbytes(D, numAttentionHeads * vHeadDim, bits: quant("\(p).self_attn.o_proj", defaultBits: base))
                if spec.hasIndexer {
                    dense += Self.qbytes(indexNHeads * indexHeadDim, D, bits: quant("\(p).self_attn.indexer.wq_b", defaultBits: base))
                    dense += Double((indexHeadDim + indexNHeads) * D * 2)
                }
            }
            switch spec.ffn {
            case .dense:
                dense += Self.qbytes(intermediateSize, D, bits: quant("\(p).mlp.w1", defaultBits: base))
                dense += Self.qbytes(D, intermediateSize, bits: quant("\(p).mlp.w2", defaultBits: base))
            case .moe:
                dense += Double(nRoutedExperts * D * 2)
                dense += Self.qbytes(moeLatentSize, D, bits: quant("\(p).mlp.routed_expert_down_proj", defaultBits: base))
                dense += Self.qbytes(D, moeLatentSize, bits: quant("\(p).mlp.routed_expert_up_proj", defaultBits: base))
                let sh = moeIntermediateSize * nSharedExperts
                dense += Self.qbytes(sh, D, bits: quant("\(p).mlp.shared_experts.w1", defaultBits: base))
                dense += Self.qbytes(D, sh, bits: quant("\(p).mlp.shared_experts.w2", defaultBits: base))
                let ebSpec = quantOverrides["\(p).mlp.experts.w1"] ?? quantOverrides["\(p).mlp.switch_mlp.w1"]
                let perExpert: Double
                if ebSpec?.mode == "oqh" {
                    let b = Double(ebSpec?.bits ?? 2)
                    perExpert = Double(moeIntermediateSize) * (Double(moeLatentSize) * b / 8 + 2)
                        + Double(moeLatentSize) * (Double(moeIntermediateSize) * b / 8 + 2)
                } else {
                    let eb = ebSpec?.bits ?? base
                    perExpert = Self.qbytes(moeIntermediateSize, moeLatentSize, bits: eb)
                        + Self.qbytes(moeLatentSize, moeIntermediateSize, bits: eb)
                }
                routed += perExpert * Double(min(numExpertsPerTok, nRoutedExperts))
            case .none: break
            }
        }
        let head = Self.qbytes(vocabSize, D, bits: quant("lm_head", defaultBits: base))
        return ActiveBytes(denseBytes: dense, routedBytes: routed, lmHeadBytes: head)
    }
}
