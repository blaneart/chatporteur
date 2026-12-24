import Foundation
import Metal

/// Source of named checkpoint tensors (names without the `language_model.` prefix).
public protocol WeightStore: AnyObject, TensorSource {
    /// GPU binding whose byte offset satisfies `alignment` (nil -> dtype default, see
    /// `SafetensorsReader.requiredAlignment`).
    func bufferRef(_ name: String, alignment: Int?) throws -> BufferRef
    func rawPointer(_ name: String) throws -> UnsafeRawPointer
    var allBuffers: [MTLBuffer] { get }
    var tensorNames: [String] { get }
}

extension WeightStore {
    public func has(_ name: String) -> Bool { tensorShape(name) != nil }
    public func bufferRef(_ name: String) throws -> BufferRef { try bufferRef(name, alignment: nil) }

    public func readBytes(_ name: String, offset: Int, count: Int, into dst: UnsafeMutableRawPointer) throws {
        memcpy(dst, try rawPointer(name) + offset, count)
    }

    public func floats(_ name: String) throws -> [Float] {
        guard let (dt, shape) = tensorShape(name) else { throw SafetensorsError.missingTensor(name) }
        let n = shape.reduce(1, *)
        let p = try rawPointer(name)
        return try decodeFloats(p, count: n, dtype: dt, name: name)
    }
}

/// Zero-copy store over mmap'd safetensors shards.
public final class SafetensorsWeightStore: WeightStore, @unchecked Sendable {
    public let reader: SafetensorsReader
    public let context: MetalContext

    public init(reader: SafetensorsReader, context: MetalContext) {
        self.reader = reader
        self.context = context
    }

    public func tensorShape(_ name: String) -> (dtype: TensorDType, shape: [Int])? { reader.tensorShape(name) }
    public func readBytes(_ name: String, offset: Int, count: Int, into dst: UnsafeMutableRawPointer) throws {
        try reader.readBytes(name, offset: offset, count: count, into: dst)
    }
    public func bufferRef(_ name: String, alignment: Int?) throws -> BufferRef {
        try reader.bufferRef(name, context: context, alignment: alignment)
    }
    public func rawPointer(_ name: String) throws -> UnsafeRawPointer { try reader.rawPointer(name) }
    public var allBuffers: [MTLBuffer] { reader.boundBuffers }
    public var tensorNames: [String] { reader.tensorNames }
}

/// In-memory store (synthetic checkpoints, tests).
public final class MemoryWeightStore: WeightStore, @unchecked Sendable {
    public struct Entry { public let buffer: MTLBuffer; public let dtype: TensorDType; public let shape: [Int] }
    public private(set) var entries: [String: Entry] = [:]
    public let context: MetalContext

    public init(context: MetalContext) { self.context = context }

    public func add(_ name: String, dtype: TensorDType, shape: [Int], bytes: UnsafeRawBufferPointer) throws {
        let b = try context.makeBuffer(length: bytes.count, label: name)
        if let base = bytes.baseAddress { memcpy(b.contents(), base, bytes.count) }
        entries[name] = Entry(buffer: b, dtype: dtype, shape: shape)
    }

    public func add<T>(_ name: String, dtype: TensorDType, shape: [Int], array: [T]) throws {
        try array.withUnsafeBytes { try add(name, dtype: dtype, shape: shape, bytes: $0) }
    }

    public func tensorShape(_ name: String) -> (dtype: TensorDType, shape: [Int])? {
        entries[name].map { ($0.dtype, $0.shape) }
    }
    public func bufferRef(_ name: String, alignment: Int?) throws -> BufferRef {
        guard let e = entries[name] else { throw SafetensorsError.missingTensor(name) }
        return BufferRef(e.buffer)
    }
    public func rawPointer(_ name: String) throws -> UnsafeRawPointer {
        guard let e = entries[name] else { throw SafetensorsError.missingTensor(name) }
        return UnsafeRawPointer(e.buffer.contents())
    }
    public var allBuffers: [MTLBuffer] { entries.values.map(\.buffer) }
    public var tensorNames: [String] { entries.keys.sorted() }

    /// Serialize to a single `.safetensors` file (with `language_model.` prefixes, like real checkpoints).
    public func writeSafetensors(path: String, prefix: String = "language_model.", dataStartModulo: Int? = nil) throws {
        var list: [SafetensorsWriter.Entry] = []
        for name in tensorNames {
            let e = entries[name]!
            let n = e.shape.reduce(1, *) * e.dtype.byteSize
            list.append(.init(name: prefix + name, dtype: e.dtype, shape: e.shape,
                              data: Data(bytes: e.buffer.contents(), count: n)))
        }
        try SafetensorsWriter.write(list, to: path, dataStartModulo: dataStartModulo)
    }
}

// MARK: - Linear projections

/// A dense projection: MLX affine-quantized (4/6/8-bit, group 64) or BF16.
public struct Linear: @unchecked Sendable {
    public enum Kind { case affine(bits: Int, scales: BufferRef, biases: BufferRef), bf16 }
    public let weight: BufferRef
    public let kind: Kind
    public let inDim: Int
    public let outDim: Int
    public let byteCount: Int

    public var bits: Int { if case .affine(let b, _, _) = kind { return b }; return 16 }

    public static func load(_ store: WeightStore, _ name: String, context: MetalContext) throws -> Linear {
        guard let (wdt, wshape) = store.tensorShape("\(name).weight") else { throw SafetensorsError.missingTensor("\(name).weight") }
        if let (_, sshape) = store.tensorShape("\(name).scales") {
            guard store.has("\(name).biases") else {
                throw MetalError.unsupported("\(name): affine projection without biases")
            }
            let inDim = sshape[sshape.count - 1] * 64
            let bits = wshape[wshape.count - 1] * 32 / inDim
            guard [4, 6, 8].contains(bits) else { throw MetalError.unsupported("\(name): \(bits)-bit dense projection") }
            let out = wshape[0]
            let bytes = out * inDim * bits / 8 + 2 * out * (inDim / 64) * 2
            return Linear(weight: try store.bufferRef("\(name).weight"),
                          kind: .affine(bits: bits, scales: try store.bufferRef("\(name).scales", alignment: 2),
                                        biases: try store.bufferRef("\(name).biases", alignment: 2)),
                          inDim: inDim, outDim: out, byteCount: bytes)
        }
        let out = wshape[0], inDim = wshape[1]
        if wdt == .bf16 {
            return Linear(weight: try store.bufferRef("\(name).weight"), kind: .bf16, inDim: inDim, outDim: out,
                          byteCount: out * inDim * 2)
        }
        // FP32 / FP16 dense: convert once to BF16.
        let f = try store.floats("\(name).weight")
        let b = try context.makeBuffer(array: f.map(BF16.fromFloat), label: name)
        return Linear(weight: BufferRef(b), kind: .bf16, inDim: inDim, outDim: out, byteCount: out * inDim * 2)
    }

    /// Max rows per dense-projection dispatch. 8 matches the original kernels; the fast multi-row path uses 4
    /// (the M=8 qmv variants spill registers and run ~4x slower than two M=4 passes). Per-row math is identical
    /// for every M, so outputs are bit-exact either way.
    public func encode(_ e: KernelEncoder, x: BufferRef, out: BufferRef, rows: Int, xStride: Int? = nil,
                       outStride: Int? = nil, accumulate: Bool = false, maxRows: Int? = nil) throws {
        let xs = xStride ?? inDim, os = outStride ?? outDim
        // Metal 3 simdgroup_matrix tiled GEMM:
        // - Q8: BM=8 pure IEEE FP32 AMX for rows 3..<24, BM=32 FP32 tile for rows >= 24
        // - Q4: BM=8 AMX tile (FP32 exact or mixed-precision) for rows 3..<24, BM=32 FP32 tile for rows >= 24.
        if e.useTiledQMM && rows >= 3 && xs % 4 == 0 && inDim % 32 == 0 {
            switch kind {
            case .affine(let bits, let s, let b) where bits == 8 && inDim % 64 == 0:
                if rows < 24 {
                    try e.affineQMMQ8M8F32(x: x, weight: weight, scales: s, biases: b, out: out, rows: rows,
                                           inDim: inDim, outDim: outDim, xStride: xs, outStride: os,
                                           accumulate: accumulate)
                    return
                } else {
                    try e.affineQMM(bits: bits, x: x, weight: weight, scales: s, biases: b, out: out, rows: rows,
                                    inDim: inDim, outDim: outDim, xStride: xs, outStride: os, accumulate: accumulate)
                    return
                }
            case .affine(let bits, let s, let b) where bits == 4 && inDim % 64 == 0 && (rows >= 4 || !e.halfQ4Math):
                if rows < 24 {
                    try e.affineQMMQ4M8(x: x, weight: weight, scales: s, biases: b, out: out, rows: rows,
                                        inDim: inDim, outDim: outDim, xStride: xs, outStride: os,
                                        accumulate: accumulate, fp32: !e.halfQ4Math)
                    return
                } else {
                    try e.affineQMM(bits: bits, x: x, weight: weight, scales: s, biases: b, out: out, rows: rows,
                                    inDim: inDim, outDim: outDim, xStride: xs, outStride: os, accumulate: accumulate)
                    return
                }
            case .bf16 where rows >= 16:
                try e.denseQMMBF16(x: x, weight: weight, out: out, rows: rows, inDim: inDim, outDim: outDim,
                                   xStride: xs, outStride: os, accumulate: accumulate)
                return
            default: break
            }
        }
        let cap: Int
        if case .affine(let bits, _, _) = kind, bits <= 3 {
            cap = 4
        } else if let mr = maxRows {
            cap = max(1, min(8, mr))
        } else if e.fastQMV, case .affine(let bits, _, _) = kind, bits == 4 {
            cap = 6
        } else if e.fastQMV, case .affine(let bits, _, _) = kind, bits == 8 {
            cap = 8
        } else if case .bf16 = kind {
            cap = 8
        } else {
            cap = max(1, min(8, e.qmvMaxRows))
        }
        var r = 0
        while r < rows {
            let m = min(cap, rows - r)
            let xr = x.advanced(byBytes: r * xs * 4), orf = out.advanced(byBytes: r * os * 4)
            switch kind {
            case .affine(let bits, let s, let b):
                try e.affineQMV(bits: bits, x: xr, weight: weight, scales: s, biases: b, out: orf, rows: m,
                                inDim: inDim, outDim: outDim, xStride: xs, outStride: os, accumulate: accumulate,
                                fast: e.fastQMV, halfQ4: e.halfQ4Math && m >= 4)
            case .bf16:
                try e.denseBF16(x: xr, weight: weight, out: orf, rows: m, inDim: inDim, outDim: outDim,
                                xStride: xs, outStride: os, accumulate: accumulate, halfMath: false)
            }
            r += m
        }
    }
}

// MARK: - Synthetic checkpoint generator

/// Deterministic SplitMix64.
public struct SplitMix64: RandomNumberGenerator, Sendable {
    public var state: UInt64
    public init(seed: UInt64) { state = seed }
    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    public mutating func uniform() -> Float { Float(next() >> 40) / Float(1 << 24) }
    public mutating func symmetric(_ a: Float) -> Float { (uniform() * 2 - 1) * a }
}

public enum QuantPack {
    /// Pack unsigned `bits`-wide codes (little-endian bit stream, MLX layout) into uint32 words.
    public static func pack(_ q: [UInt32], bits: Int) -> [UInt32] {
        let nWords = (q.count * bits + 31) / 32
        var out = [UInt32](repeating: 0, count: nWords)
        for (i, v) in q.enumerated() {
            let bit = i * bits
            let w = bit >> 5, sh = bit & 31
            out[w] |= v << UInt32(sh)
            if sh + bits > 32 { out[w + 1] |= v >> UInt32(32 - sh) }
        }
        return out
    }

    public static func unpack(_ words: UnsafePointer<UInt32>, index i: Int, bits: Int) -> UInt32 {
        let bit = i * bits
        let w = bit >> 5, sh = bit & 31
        var v = UInt64(words[w]) >> UInt64(sh)
        if sh + bits > 32 { v |= UInt64(words[w + 1]) << UInt64(32 - sh) }
        return UInt32(v & ((1 << UInt64(bits)) - 1))
    }

    public static let fp4LUT: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
    public static func e8m0(_ e: UInt8) -> Float {
        e == 0 ? Float(bitPattern: 0x400000) : (e == 255 ? .nan : Float(bitPattern: UInt32(e) << 23))
    }
}

public enum SyntheticCheckpoint {
    /// Random affine-quantized matrix `[rows, cols]` (per row-major), magnitude ~ U(-amp, amp).
    static func affine(_ store: MemoryWeightStore, _ name: String, rows: Int, cols: Int, bits: Int, amp: Float,
                       experts: Int? = nil, rng: inout SplitMix64) throws {
        let E = experts ?? 1
        let maxq = UInt32((1 << bits) - 1)
        var words: [UInt32] = []
        var scales: [UInt16] = []
        var biases: [UInt16] = []
        words.reserveCapacity(E * rows * cols * bits / 32)
        for _ in 0..<(E * rows) {
            var q = [UInt32](repeating: 0, count: cols)
            for c in 0..<cols { q[c] = UInt32(rng.next() % UInt64(maxq + 1)) }
            words.append(contentsOf: QuantPack.pack(q, bits: bits))
            for _ in 0..<(cols / 64) {
                let a = amp * (0.5 + rng.uniform())
                scales.append(BF16.fromFloat(2 * a / Float(maxq)))
                biases.append(BF16.fromFloat(-a))
            }
        }
        let lead = experts.map { [$0] } ?? []
        try store.add("\(name).weight", dtype: .u32, shape: lead + [rows, cols * bits / 32], array: words)
        try store.add("\(name).scales", dtype: .bf16, shape: lead + [rows, cols / 64], array: scales)
        try store.add("\(name).biases", dtype: .bf16, shape: lead + [rows, cols / 64], array: biases)
    }

    static func mxfp4(_ store: MemoryWeightStore, _ name: String, rows: Int, cols: Int, experts: Int,
                      scaleExp: UInt8, rng: inout SplitMix64) throws {
        var words: [UInt32] = []
        var scales: [UInt8] = []
        for _ in 0..<(experts * rows) {
            for _ in 0..<(cols / 8) { words.append(UInt32(truncatingIfNeeded: rng.next())) }
            for _ in 0..<(cols / 32) { scales.append(scaleExp &+ UInt8(rng.next() % 2)) }
        }
        try store.add("\(name).weight", dtype: .u32, shape: [experts, rows, cols / 8], array: words)
        try store.add("\(name).scales", dtype: .u8, shape: [experts, rows, cols / 32], array: scales)
    }

    static func bf16(_ store: MemoryWeightStore, _ name: String, shape: [Int], amp: Float, center: Float = 0,
                     rng: inout SplitMix64) throws {
        let n = shape.reduce(1, *)
        try store.add(name, dtype: .bf16, shape: shape, array: (0..<n).map { _ in BF16.fromFloat(center + rng.symmetric(amp)) })
    }

    static func f32(_ store: MemoryWeightStore, _ name: String, shape: [Int], amp: Float, center: Float = 0,
                    rng: inout SplitMix64) throws {
        let n = shape.reduce(1, *)
        try store.add(name, dtype: .f32, shape: shape, array: (0..<n).map { _ in center + rng.symmetric(amp) })
    }

    static func mqa(_ s: MemoryWeightStore, _ p: String, _ c: MistralModelConfig, indexer: (heads: Int, dim: Int)?,
                    bits: Int, rng: inout SplitMix64) throws {
        let D = c.hiddenSize
        try affine(s, "\(p).self_attn.qkv_proj", rows: c.mqaQKVSize, cols: D, bits: bits, amp: 1.5 / Float(D).squareRoot(), rng: &rng)
        try affine(s, "\(p).self_attn.o_proj", rows: D, cols: c.numAttentionHeads * c.vHeadDim, bits: bits,
                   amp: 1.0 / Float(c.numAttentionHeads * c.vHeadDim).squareRoot(), rng: &rng)
        if let ix = indexer {
            let q = "\(p).self_attn.indexer"
            try bf16(s, "\(q).q_input_norm.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
            try bf16(s, "\(q).q_input_norm.bias", shape: [D], amp: 0.05, rng: &rng)
            try affine(s, "\(q).wq_b", rows: ix.heads * ix.dim, cols: D, bits: bits, amp: 1.5 / Float(D).squareRoot(), rng: &rng)
            try bf16(s, "\(q).wk.weight", shape: [ix.dim, D], amp: 1.5 / Float(D).squareRoot(), rng: &rng)
            try bf16(s, "\(q).weights_proj.weight", shape: [ix.heads, D], amp: 1.5 / Float(D).squareRoot(), rng: &rng)
            try bf16(s, "\(q).k_norm.weight", shape: [ix.dim], amp: 0.1, center: 1, rng: &rng)
            try bf16(s, "\(q).k_norm.bias", shape: [ix.dim], amp: 0.05, rng: &rng)
        }
    }

    static func moe(_ s: MemoryWeightStore, _ p: String, _ c: MistralModelConfig, mxfp4: Bool, wideShortcut: Bool,
                    bits: Int, rng: inout SplitMix64) throws {
        let D = c.hiddenSize, L = c.moeLatentSize, I = c.moeIntermediateSize, E = c.nRoutedExperts
        if wideShortcut { try f32(s, "\(p).mlp.shortcut_wide_residual.read_logit", shape: [c.numResidualStreams], amp: 1, rng: &rng) }
        try bf16(s, "\(p).mlp.shortcut_norm.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
        try bf16(s, "\(p).mlp.gate.weight", shape: [E, D], amp: 2 / Float(D).squareRoot(), rng: &rng)
        try f32(s, "\(p).mlp.router_biases", shape: [E], amp: 0.05, rng: &rng)
        try affine(s, "\(p).mlp.routed_expert_down_proj", rows: L, cols: D, bits: bits, amp: 1.5 / Float(D).squareRoot(), rng: &rng)
        try bf16(s, "\(p).mlp.routed_expert_norm.weight", shape: [L], amp: 0.1, center: 1, rng: &rng)
        try affine(s, "\(p).mlp.routed_expert_up_proj", rows: D, cols: L, bits: 4, amp: 0.5 / Float(L).squareRoot(), rng: &rng)
        if mxfp4 {
            try Self.mxfp4(s, "\(p).mlp.switch_mlp.w1", rows: I, cols: L, experts: E, scaleExp: 121, rng: &rng)
            try Self.mxfp4(s, "\(p).mlp.switch_mlp.w2", rows: L, cols: I, experts: E, scaleExp: 119, rng: &rng)
        } else {
            try affine(s, "\(p).mlp.switch_mlp.w1", rows: I, cols: L, bits: 2, amp: 2 / Float(L).squareRoot(), experts: E, rng: &rng)
            try affine(s, "\(p).mlp.switch_mlp.w2", rows: L, cols: I, bits: 2, amp: 0.5 / Float(I).squareRoot(), experts: E, rng: &rng)
        }
        let SH = I * c.nSharedExperts
        try affine(s, "\(p).mlp.shared_experts.w1", rows: SH, cols: D, bits: bits, amp: 2 / Float(D).squareRoot(), rng: &rng)
        try affine(s, "\(p).mlp.shared_experts.w2", rows: D, cols: SH, bits: bits, amp: 0.5 / Float(SH).squareRoot(), rng: &rng)
    }

    /// Build a complete random checkpoint matching real tensor names / dtypes / quantization layouts.
    public static func build(config c: MistralModelConfig, context: MetalContext, seed: UInt64 = 42,
                             denseBits: Int = 8, headBits: Int = 8) throws -> MemoryWeightStore {
        let s = MemoryWeightStore(context: context)
        var rng = SplitMix64(seed: seed)
        let D = c.hiddenSize, S = c.numResidualStreams
        try affine(s, "model.embed_tokens", rows: c.vocabSize, cols: D, bits: 8, amp: 1.0, rng: &rng)
        try affine(s, "lm_head", rows: c.vocabSize, cols: D, bits: headBits, amp: 2 / Float(D).squareRoot(), rng: &rng)
        try bf16(s, "model.norm.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
        try f32(s, "model.wide_residual_readout.read_logit", shape: [S], amp: 1, rng: &rng)
        for spec in c.layerSpecs {
            let p = "model.layers.\(spec.index)"
            try bf16(s, "\(p).input_layernorm.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
            for wr in ["attention_wide_residual"] + (spec.ffn != .none ? ["ffn_wide_residual"] : []) {
                try f32(s, "\(p).\(wr).read_logit", shape: [S], amp: 1, rng: &rng)
                try f32(s, "\(p).\(wr).write_logit", shape: [S], amp: 1, rng: &rng)
                try f32(s, "\(p).\(wr).retention_logit", shape: [S], amp: 1, center: 2, rng: &rng)
            }
            if spec.isLinear {
                try affine(s, "\(p).self_attn.wqkv_gate", rows: c.gdpConvDim + c.gdpOutDim, cols: D, bits: denseBits,
                           amp: 2 / Float(D).squareRoot(), rng: &rng)
                try bf16(s, "\(p).self_attn.w_decay_beta.weight", shape: [c.gdpDecayBetaDim, D], amp: 1 / Float(D).squareRoot(), rng: &rng)
                try bf16(s, "\(p).self_attn.conv1d.weight", shape: [c.gdpConvDim, c.linearConvKernelDim, 1], amp: 0.6, rng: &rng)
                try f32(s, "\(p).self_attn.A_log", shape: [c.linearNumValueHeads], amp: 1, center: 0, rng: &rng)
                try f32(s, "\(p).self_attn.dt_bias", shape: [c.linearNumValueHeads], amp: 0.5, rng: &rng)
                try bf16(s, "\(p).self_attn.o_norm.weight", shape: [c.gdpOutDim], amp: 0.1, center: 1, rng: &rng)
                try affine(s, "\(p).self_attn.o_proj", rows: D, cols: c.gdpOutDim, bits: denseBits,
                           amp: 1 / Float(c.gdpOutDim).squareRoot(), rng: &rng)
            } else {
                try mqa(s, p, c, indexer: spec.hasIndexer ? (c.indexNHeads, c.indexHeadDim) : nil, bits: denseBits, rng: &rng)
            }
            if spec.ffn != .none {
                try bf16(s, "\(p).post_attention_layernorm.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
            }
            if spec.ffn == .dense {
                try affine(s, "\(p).mlp.w1", rows: c.intermediateSize, cols: D, bits: denseBits, amp: 2 / Float(D).squareRoot(), rng: &rng)
                try affine(s, "\(p).mlp.w2", rows: D, cols: c.intermediateSize, bits: denseBits,
                           amp: 0.5 / Float(c.intermediateSize).squareRoot(), rng: &rng)
            } else if spec.ffn == .moe {
                try moe(s, p, c, mxfp4: false, wideShortcut: true, bits: denseBits, rng: &rng)
            }
        }
        if let m = c.mtp {
            let p = "mtp"
            try bf16(s, "mtp.eagle_linear.weight", shape: [D, 2 * D], amp: 1 / Float(2 * D).squareRoot(), rng: &rng)
            try bf16(s, "mtp.norm_e.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
            try bf16(s, "mtp.norm_h.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
            try bf16(s, "mtp.norm.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
            let lp = "\(p).layers.0"
            try bf16(s, "\(lp).input_layernorm.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
            try bf16(s, "\(lp).post_attention_layernorm.weight", shape: [D], amp: 0.1, center: 1, rng: &rng)
            try mqa(s, lp, c, indexer: m.dsaTopK != nil ? (m.dsaHeads, m.dsaHeadDim) : nil, bits: 4, rng: &rng)
            try moe(s, lp, c, mxfp4: true, wideShortcut: false, bits: 8, rng: &rng)
        }
        return s
    }
}

extension SyntheticCheckpoint {
    /// Add random weights for the vision tower and projector of `config.vision`.
    static func addVision(to store: MemoryWeightStore, config: MistralModelConfig, seed: UInt64 = 777) throws {
        guard let v = config.vision else { return }
        var rng = SplitMix64(seed: seed)
        func random(_ name: String, _ shape: [Int], scale: Float = 0.08) throws {
            let values = (0..<shape.reduce(1, *)).map { _ in BF16.fromFloat(Float(rng.uniform() * 2 - 1) * scale) }
            try store.add("\(name).weight", dtype: .bf16, shape: shape, array: values)
        }
        func norm(_ name: String) throws {
            try store.add("\(name).weight", dtype: .bf16, shape: [v.hiddenSize],
                          array: [UInt16](repeating: BF16.fromFloat(1), count: v.hiddenSize))
        }
        let D = v.hiddenSize, I = v.intermediateSize, textD = config.hiddenSize
        try random("vision_tower.patch_conv", [D, v.patchSize, v.patchSize, v.numChannels], scale: 0.04)
        try norm("vision_tower.ln_pre")
        for l in 0..<v.numHiddenLayers {
            let p = "vision_tower.transformer.layers.\(l)"
            try norm("\(p).attention_norm")
            for q in ["q_proj", "k_proj", "v_proj", "o_proj"] { try random("\(p).attention.\(q)", [D, D]) }
            try norm("\(p).ffn_norm")
            try random("\(p).feed_forward.gate_proj", [I, D])
            try random("\(p).feed_forward.up_proj", [I, D])
            try random("\(p).feed_forward.down_proj", [D, I])
        }
        try norm("multi_modal_projector.norm")
        try random("multi_modal_projector.patch_merger.merging_layer", [D, D * config.spatialMergeSize * config.spatialMergeSize])
        try random("multi_modal_projector.linear_1", [textD, D])
        try random("multi_modal_projector.linear_2", [textD, textD])
    }
}
