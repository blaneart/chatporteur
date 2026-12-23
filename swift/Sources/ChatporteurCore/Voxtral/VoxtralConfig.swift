import Foundation

public enum VoxtralError: Error, LocalizedError, CustomStringConvertible {
    case checkpoint(String), audio(String)
    public var description: String {
        switch self {
        case .checkpoint(let m): return "Voxtral checkpoint: \(m)"
        case .audio(let m): return "Audio: \(m)"
        }
    }
    public var errorDescription: String? { description }
}

/// The parts of `params.json` that describe Voxtral Mini 4B Realtime.
public struct VoxtralConfig: Sendable, Equatable {
    public struct Stack: Sendable, Equatable {
        public var dim, layers, heads, kvHeads, headDim, hiddenDim, window: Int
        public var normEps: Float
        public var ropeTheta: Double
    }

    public var encoder: Stack
    public var decoder: Stack
    public var vocabSize: Int
    public var adaDim: Int
    public var downsample: Int
    public var melBins: Int

    /// Samples per token: 80 ms at 16 kHz.
    public static let samplesPerToken = 1280
    public static let sampleRate = 16_000
    /// 10 ms mel frames per token.
    static let melPerToken = 8

    public static func load(directory: String) throws -> VoxtralConfig {
        let url = URL(fileURLWithPath: directory).appendingPathComponent("params.json")
        guard let data = try? Data(contentsOf: url),
              let root = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw VoxtralError.checkpoint("\(url.path) is missing or unreadable")
        }
        return try VoxtralConfig(params: root)
    }

    init(params root: [String: Any]) throws {
        func stack(_ d: [String: Any], layersOf name: String) throws -> Stack {
            func int(_ k: String) throws -> Int {
                guard let v = d[k] as? Int, v > 0 else { throw VoxtralError.checkpoint("\(name) has no valid \(k) in params.json") }
                return v
            }
            return Stack(dim: try int("dim"), layers: try int("n_layers"), heads: try int("n_heads"),
                         kvHeads: try int("n_kv_heads"), headDim: try int("head_dim"), hiddenDim: try int("hidden_dim"),
                         window: try int("sliding_window"), normEps: (d["norm_eps"] as? NSNumber)?.floatValue ?? 1e-5,
                         ropeTheta: (d["rope_theta"] as? NSNumber)?.doubleValue ?? 1e6)
        }
        guard let audio = (root["multimodal"] as? [String: Any])?["whisper_model_args"] as? [String: Any],
              let enc = audio["encoder_args"] as? [String: Any],
              let mel = enc["audio_encoding_args"] as? [String: Any] else {
            throw VoxtralError.checkpoint("params.json does not describe a realtime Voxtral model")
        }
        encoder = try stack(enc, layersOf: "the audio encoder")
        decoder = try stack(root, layersOf: "the decoder")
        vocabSize = root["vocab_size"] as? Int ?? 131_072
        adaDim = root["ada_rms_norm_t_cond_dim"] as? Int ?? 32
        downsample = (audio["downsample_args"] as? [String: Any])?["downsample_factor"] as? Int ?? 4
        melBins = mel["num_mel_bins"] as? Int ?? 128
        try validate()
        guard mel["sampling_rate"] as? Int == Self.sampleRate, mel["hop_length"] as? Int == 160,
              mel["window_size"] as? Int == 400 else {
            throw VoxtralError.checkpoint("unsupported audio settings in params.json")
        }
    }

    init(encoder: Stack, decoder: Stack, vocabSize: Int, adaDim: Int, downsample: Int = 4, melBins: Int = 128) throws {
        self.encoder = encoder; self.decoder = decoder; self.vocabSize = vocabSize
        self.adaDim = adaDim; self.downsample = downsample; self.melBins = melBins
        try validate()
    }

    /// The GPU kernels need these sizes. Two convolution strides and the downsampling must give one token per 8 frames.
    private func validate() throws {
        for s in [encoder, decoder] {
            guard s.headDim == 64 || s.headDim == 128, s.heads % s.kvHeads == 0, s.dim % 64 == 0,
                  s.hiddenDim % 64 == 0, (s.heads * s.headDim) % 64 == 0 else {
                throw VoxtralError.checkpoint("unsupported layer sizes")
            }
        }
        guard downsample == 4, melBins % 32 == 0 else { throw VoxtralError.checkpoint("unsupported audio downsampling") }
    }
}
