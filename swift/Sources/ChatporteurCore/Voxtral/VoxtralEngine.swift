import Accelerate
import Foundation
import Metal

/// Voxtral Mini 4B Realtime: a causal audio encoder and a text decoder that emits one token per 80 ms of audio.
///
/// The engine holds the weights and scratch memory. `VoxtralStream` holds one recording's state. Calls are serialized,
/// so several streams can share an engine.
public final class VoxtralEngine: @unchecked Sendable {
    struct EncoderLayer {
        let attentionNorm, ffnNorm: BufferRef
        let q, k, v, o, gate, down, up: Linear
        let qBias, vBias, oBias, downBias: BufferRef
    }
    struct DecoderLayer {
        let attentionNorm, ffnNorm: BufferRef
        let q, k, v, o, gate, down, up: Linear
        let adaDown, adaUp: [Float]
    }
    struct AttentionParams {
        var heads, kvHeads, headDim, capacity, base, window: UInt32
        var scale: Float
    }

    /// Most tokens encoded at once, so 32 mean 2.56 s of audio.
    static let maxChunkTokens = 32

    public let config: VoxtralConfig
    public let tokenizer: VoxtralTokenizer
    public let context: MetalContext
    let encoderLayers: [EncoderLayer]
    let decoderLayers: [DecoderLayer]
    private let store: SafetensorsWeightStore
    private let conv0, conv1, project0, project1, head: Linear
    private let conv0Bias, conv1Bias, encoderNorm, decoderNorm: BufferRef
    private let lock = NSLock()

    // Scratch, sized for the larger of an encoder chunk and the decoder's prompt.
    private let x, normed, q, k, v, attended, projected, gate, up, wide, rope, tokens, logits: BufferRef
    private let maxRows: Int

    /// Loads the 4-bit checkpoint written by `VoxtralConverter` or Mistral's full-size one.
    /// - Parameter base: a context whose compiled kernels are reused, such as Nano's.
    public init(directory: String, base: MetalContext? = nil) throws {
        let dir = URL(fileURLWithPath: directory)
        config = try VoxtralConfig.load(directory: directory)
        tokenizer = try VoxtralTokenizer(path: dir.appendingPathComponent("tekken.json").path)
        guard let file = ["model.safetensors", "consolidated.safetensors"].map({ dir.appendingPathComponent($0).path })
            .first(where: { FileManager.default.fileExists(atPath: $0) }) else {
            throw VoxtralError.checkpoint("no weights in \(directory)")
        }
        let context = try MetalContext(sharing: base ?? MetalContext.shared(), extraSource: VoxtralShaderSource.source)
        self.context = context
        let store = SafetensorsWeightStore(reader: try SafetensorsReader(path: file, skipVision: false, stripLanguagePrefix: false),
                                           context: context)
        self.store = store

        let e = config.encoder, d = config.decoder
        func floats(_ name: String, _ count: Int) throws -> [Float] {
            let f = try store.floats(name)
            guard f.count == count else { throw VoxtralError.checkpoint("\(name) has \(f.count) values instead of \(count)") }
            return f
        }
        func vector(_ name: String, _ count: Int) throws -> BufferRef {
            BufferRef(try context.makeBuffer(array: floats(name, count), label: name))
        }
        func linear(_ name: String, _ input: Int, _ output: Int) throws -> Linear {
            let l = try Linear.load(store, name, context: context)
            guard l.inDim == input, l.outDim == output else {
                throw VoxtralError.checkpoint("\(name) is \(l.outDim)x\(l.inDim) instead of \(output)x\(input)")
            }
            return l
        }
        func convolution(_ name: String, _ input: Int, _ output: Int) throws -> Linear {
            guard let t = store.tensorShape("\(name).weight"), t.dtype == .bf16, t.shape == [output, input, 3] else {
                throw VoxtralError.checkpoint("\(name) has the wrong shape")
            }
            return Linear(weight: try store.bufferRef("\(name).weight"), kind: .bf16, inDim: input * 3, outDim: output,
                          byteCount: input * output * 6)
        }

        let mm = "mm_streams_embeddings.embedding_module.", audio = mm + "whisper_encoder."
        conv0 = try convolution(audio + "conv_layers.0.conv", config.melBins, e.dim)
        conv1 = try convolution(audio + "conv_layers.1.conv", e.dim, e.dim)
        conv0Bias = try vector(audio + "conv_layers.0.conv.bias", e.dim)
        conv1Bias = try vector(audio + "conv_layers.1.conv.bias", e.dim)
        encoderNorm = try vector(audio + "transformer.norm.weight", e.dim)
        decoderNorm = try vector("norm.weight", d.dim)
        project0 = try linear(mm + "audio_language_projection.0", e.dim * config.downsample, d.dim)
        project1 = try linear(mm + "audio_language_projection.2", d.dim, d.dim)
        head = try linear(mm + "tok_embeddings", d.dim, config.vocabSize)
        encoderLayers = try (0..<e.layers).map { i in
            let p = audio + "transformer.layers.\(i).", inner = e.heads * e.headDim
            return EncoderLayer(
                attentionNorm: try vector(p + "attention_norm.weight", e.dim), ffnNorm: try vector(p + "ffn_norm.weight", e.dim),
                q: try linear(p + "attention.wq", e.dim, inner), k: try linear(p + "attention.wk", e.dim, e.kvHeads * e.headDim),
                v: try linear(p + "attention.wv", e.dim, e.kvHeads * e.headDim), o: try linear(p + "attention.wo", inner, e.dim),
                gate: try linear(p + "feed_forward.w1", e.dim, e.hiddenDim), down: try linear(p + "feed_forward.w2", e.hiddenDim, e.dim),
                up: try linear(p + "feed_forward.w3", e.dim, e.hiddenDim),
                qBias: try vector(p + "attention.wq.bias", inner), vBias: try vector(p + "attention.wv.bias", e.kvHeads * e.headDim),
                oBias: try vector(p + "attention.wo.bias", e.dim), downBias: try vector(p + "feed_forward.w2.bias", e.dim))
        }
        let ada = config.adaDim
        decoderLayers = try (0..<d.layers).map { i in
            let p = "layers.\(i).", inner = d.heads * d.headDim
            return DecoderLayer(
                attentionNorm: try vector(p + "attention_norm.weight", d.dim), ffnNorm: try vector(p + "ffn_norm.weight", d.dim),
                q: try linear(p + "attention.wq", d.dim, inner), k: try linear(p + "attention.wk", d.dim, d.kvHeads * d.headDim),
                v: try linear(p + "attention.wv", d.dim, d.kvHeads * d.headDim), o: try linear(p + "attention.wo", inner, d.dim),
                gate: try linear(p + "feed_forward.w1", d.dim, d.hiddenDim), down: try linear(p + "feed_forward.w2", d.hiddenDim, d.dim),
                up: try linear(p + "feed_forward.w3", d.dim, d.hiddenDim),
                adaDown: try floats(p + "ada_rms_norm_t_cond.0.weight", ada * d.dim),
                adaUp: try floats(p + "ada_rms_norm_t_cond.2.weight", d.dim * ada))
        }

        let encoderRows = Self.maxChunkTokens * config.downsample
        let rows = max(encoderRows, VoxtralStream.maxPromptTokens)
        maxRows = rows
        func scratch(_ width: Int, _ label: String) throws -> BufferRef {
            BufferRef(try context.makeBuffer(length: rows * width * 4, label: "voxtral.\(label)"))
        }
        let dim = max(e.dim, d.dim), hidden = max(e.hiddenDim, d.hiddenDim)
        let inner = max(e.heads * e.headDim, d.heads * d.headDim)
        x = try scratch(dim, "x"); normed = try scratch(dim, "normed"); projected = try scratch(dim, "projected")
        q = try scratch(inner, "q"); k = try scratch(inner, "k"); v = try scratch(inner, "v"); attended = try scratch(inner, "attended")
        gate = try scratch(hidden, "gate"); up = try scratch(hidden, "up")
        // The unfolded convolution inputs. The first has two rows per encoder position but is narrow.
        wide = BufferRef(try context.makeBuffer(length: encoderRows * max(2 * config.melBins, e.dim) * 3 * 4, label: "voxtral.wide"))
        rope = try scratch(max(e.headDim, d.headDim), "rope")
        tokens = BufferRef(try context.makeBuffer(length: rows * 4, label: "voxtral.tokens"))
        logits = BufferRef(try context.makeBuffer(length: config.vocabSize * 4, label: "voxtral.logits"))
    }

    /// Bytes of weights the GPU reads.
    public var weightBytes: Int { store.reader.totalBytes }

    // MARK: Running a stream

    /// Encodes whole tokens of mel frames and returns one decoder-sized row per token.
    func encodeAudio(_ mel: [Float], _ s: VoxtralStream) throws -> [Float] {
        let e = config.encoder, bins = config.melBins
        let frames = mel.count / bins, rows = frames / 2, count = rows / config.downsample
        precondition(frames % VoxtralConfig.melPerToken == 0 && count <= Self.maxChunkTokens)
        lock.lock(); defer { lock.unlock() }

        // Each convolution sees the rows before this chunk: two mel frames, then one row of the first one's output.
        let mel0 = s.melInput, conv = s.convInput
        _ = mel.withUnsafeBytes { memcpy(mel0.buffer.contents() + 2 * bins * 4, $0.baseAddress!, $0.count) }
        writeRope(rows: rows, from: s.encoderPosition, e)
        try run { ke in
            try unfold(ke, mel0, wide, rows: frames, channels: bins, stride: 1)
            let c0 = conv.advanced(byBytes: e.dim * 4)
            try conv0.encode(ke, x: wide, out: c0, rows: frames)
            try addBias(ke, c0, conv0Bias, rows: frames, dim: e.dim)
            try ke.gelu(x: c0, out: c0, count: frames * e.dim, tanhApproximate: false)
            try unfold(ke, conv, wide, rows: rows, channels: e.dim, stride: 2)
            try conv1.encode(ke, x: wide, out: x, rows: rows)
            try addBias(ke, x, conv1Bias, rows: rows, dim: e.dim)
            try ke.gelu(x: x, out: x, count: rows * e.dim, tanhApproximate: false)

            for (i, l) in encoderLayers.enumerated() {
                try ke.rmsNorm(x: x, weight: l.attentionNorm, out: normed, rows: rows, dim: e.dim, eps: e.normEps)
                try l.q.encode(ke, x: normed, out: q, rows: rows)
                try l.k.encode(ke, x: normed, out: k, rows: rows)
                try l.v.encode(ke, x: normed, out: v, rows: rows)
                try addBias(ke, q, l.qBias, rows: rows, dim: l.q.outDim)
                try addBias(ke, v, l.vBias, rows: rows, dim: l.v.outDim)
                try attention(ke, s.encoderCache, layer: i, rows: rows, from: s.encoderPosition, e)
                try l.o.encode(ke, x: attended, out: projected, rows: rows)
                try addBias(ke, projected, l.oBias, rows: rows, dim: e.dim)
                try ke.add(a: x, b: projected, out: x, count: rows * e.dim)

                try ke.rmsNorm(x: x, weight: l.ffnNorm, out: normed, rows: rows, dim: e.dim, eps: e.normEps)
                try feedForward(ke, l.gate, l.up, l.down, rows: rows)
                try addBias(ke, projected, l.downBias, rows: rows, dim: e.dim)
                try ke.add(a: x, b: projected, out: x, count: rows * e.dim)
            }
            try ke.rmsNorm(x: x, weight: encoderNorm, out: normed, rows: rows, dim: e.dim, eps: e.normEps)
            // Four neighbouring rows are one input row of the projection.
            try project0.encode(ke, x: normed, out: x, rows: count)
            try ke.gelu(x: x, out: x, count: count * config.decoder.dim, tanhApproximate: false)
            try project1.encode(ke, x: x, out: projected, rows: count)
        }
        memmove(mel0.buffer.contents(), mel0.buffer.contents() + frames * bins * 4, 2 * bins * 4)
        memmove(conv.buffer.contents(), conv.buffer.contents() + frames * e.dim * 4, e.dim * 4)
        s.encoderPosition += rows
        return Array(UnsafeBufferPointer(start: projected.pointer(as: Float.self), count: count * config.decoder.dim))
    }

    /// Feeds `ids`, each added to its row of `audio`, and returns the likeliest next token.
    func decode(_ ids: [Int], audio: ArraySlice<Float>, _ s: VoxtralStream) throws -> Int {
        let d = config.decoder, rows = ids.count
        precondition(rows <= maxRows && audio.count == rows * d.dim)
        lock.lock(); defer { lock.unlock() }
        try s.decoderCache.reserve(s.decoderPosition + rows, context)
        for (i, id) in ids.enumerated() { tokens.pointer(as: Int32.self)[i] = Int32(id) }
        _ = audio.withUnsafeBytes { memcpy(projected.buffer.contents(), $0.baseAddress!, $0.count) }
        writeRope(rows: rows, from: s.decoderPosition, d)
        try run { ke in
            switch head.kind {
            case .affine(let bits, let scales, let biases):
                try ke.embedAffine(tokens: tokens, weight: head.weight, scales: scales, biases: biases, out: x,
                                   nTokens: rows, dim: d.dim, bits: bits, groupSize: VoxtralConverter.group)
            case .bf16: try ke.embedBF16(tokens: tokens, weight: head.weight, out: x, nTokens: rows, dim: d.dim)
            }
            try ke.add(a: x, b: projected, out: x, count: rows * d.dim)
            for (i, l) in decoderLayers.enumerated() {
                try ke.rmsNorm(x: x, weight: l.attentionNorm, out: normed, rows: rows, dim: d.dim, eps: d.normEps)
                try l.q.encode(ke, x: normed, out: q, rows: rows)
                try l.k.encode(ke, x: normed, out: k, rows: rows)
                try l.v.encode(ke, x: normed, out: v, rows: rows)
                try attention(ke, s.decoderCache, layer: i, rows: rows, from: s.decoderPosition, d)
                try l.o.encode(ke, x: attended, out: projected, rows: rows)
                try ke.add(a: x, b: projected, out: x, count: rows * d.dim)

                try ke.rmsNorm(x: x, weight: l.ffnNorm, out: normed, rows: rows, dim: d.dim, eps: d.normEps)
                try ke.use("vox_scale_rows")
                ke.set(normed, 0); ke.set(s.delayScale.advanced(byBytes: i * d.dim * 4), 1)
                ke.setParams((UInt32(rows), UInt32(d.dim)), 2)
                ke.grid(d.dim, rows, tg: 256)
                try feedForward(ke, l.gate, l.up, l.down, rows: rows)
                try ke.add(a: x, b: projected, out: x, count: rows * d.dim)
            }
            let last = x.advanced(byBytes: (rows - 1) * d.dim * 4)
            try ke.rmsNorm(x: last, weight: decoderNorm, out: normed, rows: 1, dim: d.dim, eps: d.normEps)
            try head.encode(ke, x: normed, out: logits, rows: 1)
        }
        s.decoderPosition += rows
        var best: Float = 0, index: vDSP_Length = 0
        vDSP_maxvi(logits.pointer(as: Float.self), 1, &best, &index, vDSP_Length(config.vocabSize))
        guard best.isFinite else { throw VoxtralError.checkpoint("the decoder produced invalid numbers") }
        return Int(index)
    }

    /// Per-layer scales `up(gelu(down(t)))`, where `t` encodes the transcription delay in tokens.
    func delayScales(delayTokens: Int) throws -> BufferRef {
        let d = config.decoder.dim, half = d / 2, n = config.adaDim
        var t = [Float](repeating: 0, count: d)
        for i in 0..<half {
            let a = Double(delayTokens) * exp(-log(10_000) * Double(i) / Double(half))
            t[i] = Float(cos(a)); t[half + i] = Float(sin(a))
        }
        var all: [Float] = []
        for l in decoderLayers {
            var hidden = [Float](repeating: 0, count: n), out = [Float](repeating: 0, count: d)
            vDSP_mmul(l.adaDown, 1, t, 1, &hidden, 1, vDSP_Length(n), 1, vDSP_Length(d))
            for i in 0..<n { hidden[i] = 0.5 * hidden[i] * (1 + erff(hidden[i] / Float(2).squareRoot())) }
            vDSP_mmul(l.adaUp, 1, hidden, 1, &out, 1, vDSP_Length(d), 1, vDSP_Length(n))
            all += out
        }
        return BufferRef(try context.makeBuffer(array: all, label: "voxtral.delay"))
    }

    // MARK: Pieces of a layer

    private func run(_ body: (KernelEncoder) throws -> Void) throws {
        try autoreleasepool {
            _ = try context.run { base in
                var ke = base
                ke.fastQMV = true
                ke.useTiledQMM = true
                try body(ke)
            }
        }
    }

    /// `projected = down(silu(gate(normed)) * up(normed))`
    private func feedForward(_ ke: KernelEncoder, _ g: Linear, _ u: Linear, _ d: Linear, rows: Int) throws {
        try g.encode(ke, x: normed, out: gate, rows: rows)
        try u.encode(ke, x: normed, out: up, rows: rows)
        try ke.siluMul(gate: gate, up: up, out: gate, count: rows * g.outDim)
        try d.encode(ke, x: gate, out: projected, rows: rows)
    }

    /// Rotates `q` and `k`, stores `k` and `v` in the cache and leaves the result in `attended`.
    private func attention(_ ke: KernelEncoder, _ cache: VoxtralCache, layer: Int, rows: Int, from base: Int,
                           _ s: VoxtralConfig.Stack) throws {
        try ke.use("vox_rope")
        ke.set(rope, 1)
        for (values, heads) in [(q, s.heads), (k, s.kvHeads)] {
            ke.set(values, 0)
            ke.setParams((UInt32(heads), UInt32(s.headDim)), 2)
            ke.grid(s.headDim / 2, heads, rows, tg: s.headDim / 2, min(4, heads))
        }
        let p = AttentionParams(heads: UInt32(s.heads), kvHeads: UInt32(s.kvHeads), headDim: UInt32(s.headDim),
                                capacity: UInt32(cache.capacity), base: UInt32(base), window: UInt32(s.window),
                                scale: 1 / Float(s.headDim).squareRoot())
        let keys = cache.keys(layer), values = cache.values(layer)
        try ke.use("vox_cache_store")
        ke.setParams(p, 2)
        for (source, target) in [(k, keys), (v, values)] {
            ke.set(source, 0); ke.set(target, 1)
            ke.grid(s.headDim, s.kvHeads, rows, tg: s.headDim, min(4, s.kvHeads))
        }
        try ke.use("vox_attention")
        ke.set(q, 0); ke.set(keys, 1); ke.set(values, 2); ke.set(attended, 3)
        ke.setParams(p, 4)
        ke.groups(s.heads, rows, threads: 512)
    }

    private func unfold(_ ke: KernelEncoder, _ input: BufferRef, _ out: BufferRef, rows: Int, channels: Int, stride: Int) throws {
        try ke.use("vox_unfold3")
        ke.set(input, 0); ke.set(out, 1)
        ke.setParams((UInt32(rows), UInt32(channels), UInt32(stride)), 2)
        ke.grid(3, channels, rows, tg: 3, 64)
    }

    private func addBias(_ ke: KernelEncoder, _ values: BufferRef, _ bias: BufferRef, rows: Int, dim: Int) throws {
        try ke.use("vox_add_bias")
        ke.set(values, 0); ke.set(bias, 1)
        ke.setParams((UInt32(rows), UInt32(dim)), 2)
        ke.grid(dim, rows, tg: 256)
    }

    private func writeRope(rows: Int, from base: Int, _ s: VoxtralConfig.Stack) {
        let half = s.headDim / 2, p = rope.pointer(as: Float.self)
        for i in 0..<half {
            let frequency = pow(s.ropeTheta, -2 * Double(i) / Double(s.headDim))
            for r in 0..<rows {
                let a = Double(base + r) * frequency
                p[(r * half + i) * 2] = Float(cos(a))
                p[(r * half + i) * 2 + 1] = Float(sin(a))
            }
        }
    }
}

/// FP16 keys and values of every layer, `[layer, head, position, dim]`. Positions wrap around at `capacity`.
final class VoxtralCache {
    private(set) var capacity: Int
    private let limit: Int
    private let layers, heads, dim: Int
    private var storage: MTLBuffer

    /// - Parameter rows: most positions written at once. They must not overwrite any that are still in the window.
    init(_ s: VoxtralConfig.Stack, rows: Int, initial: Int? = nil, context: MetalContext) throws {
        limit = s.window + rows
        capacity = min(limit, initial ?? limit)
        layers = s.layers; heads = s.kvHeads; dim = s.headDim
        storage = try context.makeBuffer(length: 2 * layers * heads * capacity * dim * 2, label: "voxtral.cache")
    }

    private var layerBytes: Int { heads * capacity * dim * 2 }
    func keys(_ layer: Int) -> BufferRef { BufferRef(storage, offset: 2 * layer * layerBytes) }
    func values(_ layer: Int) -> BufferRef { BufferRef(storage, offset: (2 * layer + 1) * layerBytes) }
    var byteCount: Int { storage.length }

    /// Makes room for `count` positions, up to the sliding window. Only a cache that hasn't wrapped yet can grow.
    func reserve(_ count: Int, _ context: MetalContext) throws {
        guard count > capacity, capacity < limit else { return }
        var bigger = capacity
        while bigger < count && bigger < limit { bigger = min(limit, bigger * 2) }
        let new = try context.makeBuffer(length: 2 * layers * heads * bigger * dim * 2, label: "voxtral.cache")
        let old = capacity * dim * 2
        for i in 0..<2 * layers * heads {
            memcpy(new.contents() + i * bigger * dim * 2, storage.contents() + i * old, old)
        }
        storage = new
        capacity = bigger
    }
}
