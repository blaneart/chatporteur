import Foundation

/// Turns the image encoder in Mistral's own Flash checkpoint into the `vision.safetensors` and `vision_config.json` that
/// the engine reads beside a text-only Flash. The result is byte for byte what the script it replaced writes
/// (scripts/download_flash_vision.py on the `dev` branch).
///
/// The 276 tensors are two stretches of one 18.3 GB file, already in the order they are stored here. No weight changes:
/// some rows only move.
public enum FlashVisionConverter {
    public static let revision = "5941d164b2d55751022d52304750b9878eafac29"
    public static let shard = "consolidated-00013-of-00013.safetensors"
    public static let weightsName = "vision.safetensors", configName = "vision_config.json"

    enum Order {
        case kept
        /// Mistral interleaves the two halves of each head's rotary dimensions. The engine expects one after the other.
        case splitHalves
        /// [out, channel, y, x] to [out, y, x, channel].
        case channelsLast
    }

    struct Tensor {
        let name: String
        /// The shape in the result.
        let shape: [Int]
        var order = Order.kept
        var byteCount: Int { shape.reduce(2, *) }
    }

    struct Layout {
        var hidden = 2048, inter = 6144, text = 5632, heads = 16, layers = 30, patch = 14

        /// The tensors of both stretches, in file order.
        var parts: [[Tensor]] {
            let merger = "multi_modal_projector."
            var encoder = [
                Tensor(name: "vision_tower.ln_pre.weight", shape: [hidden]),
                Tensor(name: "vision_tower.patch_conv.weight", shape: [hidden, patch, patch, 3], order: .channelsLast),
            ]
            // Sorted as text: 0, 1, 10, 11, ... 2, 20.
            for layer in (0..<layers).map(String.init).sorted() {
                let p = "vision_tower.transformer.layers.\(layer)."
                encoder += [
                    Tensor(name: p + "attention.k_proj.weight", shape: [hidden, hidden], order: .splitHalves),
                    Tensor(name: p + "attention.o_proj.weight", shape: [hidden, hidden]),
                    Tensor(name: p + "attention.q_proj.weight", shape: [hidden, hidden], order: .splitHalves),
                    Tensor(name: p + "attention.v_proj.weight", shape: [hidden, hidden]),
                    Tensor(name: p + "attention_norm.weight", shape: [hidden]),
                    Tensor(name: p + "feed_forward.gate_proj.weight", shape: [inter, hidden]),
                    Tensor(name: p + "feed_forward.down_proj.weight", shape: [hidden, inter]),
                    Tensor(name: p + "feed_forward.up_proj.weight", shape: [inter, hidden]),
                    Tensor(name: p + "ffn_norm.weight", shape: [hidden]),
                ]
            }
            encoder += [
                Tensor(name: merger + "linear_1.weight", shape: [text, hidden]),
                Tensor(name: merger + "linear_2.weight", shape: [text, text]),
            ]
            return [[
                Tensor(name: merger + "patch_merger.merging_layer.weight", shape: [hidden, 4 * hidden]),
                Tensor(name: merger + "norm.weight", shape: [hidden]),
            ], encoder]
        }
    }

    /// Writes the weights to `output` from the downloaded stretches. Throws `CancellationError` when the task is cancelled.
    public static func convert(parts: [URL], to output: URL) throws { try convert(parts: parts, to: output, layout: Layout()) }

    static func convert(parts: [URL], to output: URL, layout: Layout) throws {
        let tensors = layout.parts
        guard parts.count == tensors.count else { throw SafetensorsError.io("expected \(tensors.count) parts, got \(parts.count)") }
        try header(tensors.flatMap { $0 }).write(to: output)
        let out = try FileHandle(forWritingTo: output)
        defer { try? out.close() }
        try out.seekToEnd()
        for (url, tensors) in zip(parts, tensors) {
            let input = try FileHandle(forReadingFrom: url)
            defer { try? input.close() }
            for t in tensors {
                try Task.checkCancellation()
                try autoreleasepool {
                    guard let raw = try input.read(upToCount: t.byteCount), raw.count == t.byteCount else {
                        throw SafetensorsError.io("\(url.lastPathComponent) ends inside \(t.name)")
                    }
                    try out.write(contentsOf: reorder(raw, t, heads: layout.heads))
                }
            }
            guard try input.read(upToCount: 1)?.isEmpty ?? true else {
                throw SafetensorsError.io("\(url.lastPathComponent) is longer than its tensors")
            }
        }
        try out.synchronize()
    }

    static func reorder(_ raw: Data, _ t: Tensor, heads: Int) -> Data {
        var result = Data(count: raw.count)
        raw.withUnsafeBytes { src in
            result.withUnsafeMutableBytes { dst in
                let s = src.baseAddress!, d = dst.baseAddress!
                switch t.order {
                case .kept:
                    memcpy(d, s, raw.count)
                case .splitHalves:
                    let row = t.shape[1] * 2, half = t.shape[0] / heads / 2
                    for i in 0..<t.shape[0] {
                        let head = i / (2 * half), parity = i / half % 2, r = i % half
                        memcpy(d + i * row, s + (head * 2 * half + 2 * r + parity) * row, row)
                    }
                case .channelsLast:
                    let pixels = t.shape[1] * t.shape[2], channels = t.shape[3]
                    let from = s.assumingMemoryBound(to: UInt16.self), to = d.assumingMemoryBound(to: UInt16.self)
                    for o in 0..<t.shape[0] {
                        let base = o * pixels * channels
                        for p in 0..<pixels {
                            for c in 0..<channels { to[base + p * channels + c] = from[base + c * pixels + p] }
                        }
                    }
                }
            }
        }
        return result
    }

    /// Written by hand, because the order of the entries has to match the script's file.
    static func header(_ tensors: [Tensor]) -> Data {
        var json = #"{"__metadata__":{"source_repo":"mistralai/NemoChonk-Flash-422B-A24B-Preview","source_revision":"\#(revision)","#
            + #""source_shard":"\#(shard)","format":"hf_mlx_pixtral_vision"}"#
        var offset = 0
        for t in tensors {
            let shape = t.shape.map(String.init).joined(separator: ",")
            json += #","\#(t.name)":{"dtype":"BF16","shape":[\#(shape)],"data_offsets":[\#(offset),\#(offset + t.byteCount)]}"#
            offset += t.byteCount
        }
        var data = Data((json + "}").utf8)
        // The weights start on a page.
        data.append(Data(repeating: UInt8(ascii: " "), count: (4096 - (8 + data.count) % 4096) % 4096))
        return withUnsafeBytes(of: UInt64(data.count).littleEndian) { Data($0) } + data
    }

    public static let config = Data(("""
    {
      "vision_config": {
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 30,
        "num_attention_heads": 16,
        "head_dim": 128,
        "num_channels": 3,
        "image_size": 1540,
        "patch_size": 14,
        "rope_theta": 10000.0,
        "hidden_act": "silu"
      },
      "spatial_merge_size": 2,
      "image_token_index": 10,
      "image_break_token_id": 12,
      "image_end_token_id": 13,
      "projector_gelu_tanh_approximate": true,
      "add_pre_mm_projector_layer_norm": true,
      "adapter_bias": false,
      "source": {
        "repo": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        "revision": "\(revision)",
        "shard": "\(shard)"
      }
    }
    """ + "\n").utf8)
}
