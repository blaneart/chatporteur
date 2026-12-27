import Foundation
import Metal
import os

// MARK: - Errors

public enum MetalError: Error, LocalizedError, CustomStringConvertible {
    case noDevice
    case libraryCompile(String)
    case missingFunction(String)
    case allocation(String)
    case commandBuffer(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .noDevice: return "No Metal device available"
        case .libraryCompile(let s): return "Metal library compile failed: \(s)"
        case .missingFunction(let s): return "Missing Metal function \(s)"
        case .allocation(let s): return "Metal allocation failed: \(s)"
        case .commandBuffer(let s): return "Metal command buffer failed: \(s)"
        case .unsupported(let s): return "Unsupported: \(s)"
        }
    }

    public var errorDescription: String? { description }
}

// MARK: - Buffer reference

/// A (buffer, byte offset) pair: every kernel argument is bound through one of these so weights can
/// live inside large zero-copy safetensors shard buffers or LFRU slab records.
public struct BufferRef: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let offset: Int

    public init(_ buffer: MTLBuffer, offset: Int = 0) {
        self.buffer = buffer
        self.offset = offset
    }

    public func advanced(byBytes n: Int) -> BufferRef { BufferRef(buffer, offset: offset + n) }

    /// Typed CPU pointer into shared-storage memory.
    public func pointer<T>(as: T.Type = T.self) -> UnsafeMutablePointer<T> {
        (buffer.contents() + offset).bindMemory(to: T.self, capacity: max(1, (buffer.length - offset) / MemoryLayout<T>.stride))
    }
}

// MARK: - BF16 helpers

public enum BF16 {
    @inline(__always) public static func toFloat(_ v: UInt16) -> Float { Float(bitPattern: UInt32(v) << 16) }

    /// Round-to-nearest-even FP32 -> BF16.
    @inline(__always) public static func fromFloat(_ f: Float) -> UInt16 {
        let b = f.bitPattern
        if f.isNaN { return 0x7FC0 }
        let rounding = ((b >> 16) & 1) &+ 0x7FFF
        return UInt16(truncatingIfNeeded: (b &+ rounding) >> 16)
    }
}

// MARK: - Kernel parameter mirrors (identical layout to the MSL `constant` structs)

public struct WideReadParams {
    public var rows, streams, dim: UInt32; public var eps: Float; public var precomputed: UInt32
    public init(rows: UInt32, streams: UInt32, dim: UInt32, eps: Float, precomputed: UInt32 = 0) {
        self.rows = rows; self.streams = streams; self.dim = dim; self.eps = eps; self.precomputed = precomputed
    }
}
public struct WideWriteParams {
    public var rows, streams, dim: UInt32; public var maxForget: Float; public var precomputed: UInt32
    public init(rows: UInt32, streams: UInt32, dim: UInt32, maxForget: Float, precomputed: UInt32 = 0) {
        self.rows = rows; self.streams = streams; self.dim = dim; self.maxForget = maxForget; self.precomputed = precomputed
    }
}
public struct BroadcastParams {
    public var rows, streams, dim: UInt32
    public init(rows: UInt32, streams: UInt32, dim: UInt32) { self.rows = rows; self.streams = streams; self.dim = dim }
}
public struct NormParams {
    public var rows, dim: UInt32; public var eps: Float; public var inStride, outStride: UInt32
    public init(rows: UInt32, dim: UInt32, eps: Float, inStride: UInt32, outStride: UInt32) {
        self.rows = rows; self.dim = dim; self.eps = eps; self.inStride = inStride; self.outStride = outStride
    }
}
public struct GatedNormParams {
    public var rows, groups: UInt32; public var eps: Float; public var xStride, gateStride, outStride: UInt32
    public init(rows: UInt32, groups: UInt32, eps: Float, xStride: UInt32, gateStride: UInt32, outStride: UInt32) {
        self.rows = rows; self.groups = groups; self.eps = eps; self.xStride = xStride; self.gateStride = gateStride; self.outStride = outStride
    }
}
public struct EltwiseParams {
    public var count: UInt32; public var scalar: Float
    public init(count: UInt32, scalar: Float) { self.count = count; self.scalar = scalar }
}
public struct CopyRowsParams {
    public var rows, cols, srcStride, dstStride: UInt32
    public init(rows: UInt32, cols: UInt32, srcStride: UInt32, dstStride: UInt32) {
        self.rows = rows; self.cols = cols; self.srcStride = srcStride; self.dstStride = dstStride
    }
}
public struct RouterParams {
    public var rows, topK: UInt32
    public var scale, topP: Float
    public var minK, useSigmoid, hasBias, biasOnLogits, normTopk, useTopP: UInt32
    public var cacheBias: Float
    public var exactTopJ: UInt32
    public var blockBias: Float
    public var blockExactJ: UInt32
    public var maxK: UInt32
    public var treeSplit: UInt32
    public var flags: UInt32
    public var trueMaxK: UInt32
    public init(rows: UInt32, topK: UInt32, scale: Float, topP: Float, minK: UInt32, useSigmoid: UInt32, hasBias: UInt32,
                biasOnLogits: UInt32, normTopk: UInt32, useTopP: UInt32, cacheBias: Float = 0, exactTopJ: UInt32 = 0,
                blockBias: Float = 0, blockExactJ: UInt32 = 2, maxK: UInt32 = 0, treeSplit: UInt32 = 0,
                flags: UInt32 = 0, trueMaxK: UInt32 = 0) {
        self.rows = rows; self.topK = topK; self.scale = scale; self.topP = topP; self.minK = minK; self.useSigmoid = useSigmoid
        self.hasBias = hasBias; self.biasOnLogits = biasOnLogits; self.normTopk = normTopk; self.useTopP = useTopP
        self.cacheBias = cacheBias; self.exactTopJ = exactTopJ
        self.blockBias = blockBias; self.blockExactJ = blockExactJ; self.maxK = maxK; self.treeSplit = treeSplit
        self.flags = flags; self.trueMaxK = trueMaxK
    }
}
public struct MoEParams {
    public var inDim, outDim, topK, nSlots: UInt32
    public var limit: Float
    public var wStride, sStride, nTok: UInt32
    public init(inDim: UInt32, outDim: UInt32, topK: UInt32, nSlots: UInt32, limit: Float, wStride: UInt32, sStride: UInt32, nTok: UInt32) {
        self.inDim = inDim; self.outDim = outDim; self.topK = topK; self.nSlots = nSlots; self.limit = limit
        self.wStride = wStride; self.sStride = sStride; self.nTok = nTok
    }
}
public struct QMVParams {
    public var inDim, outDim, xStride, outStride, accumulate: UInt32
    public init(inDim: UInt32, outDim: UInt32, xStride: UInt32, outStride: UInt32, accumulate: UInt32) {
        self.inDim = inDim; self.outDim = outDim; self.xStride = xStride; self.outStride = outStride; self.accumulate = accumulate
    }
}
public struct QMMParams {
    public var inDim, outDim, rows, xStride, outStride, accumulate: UInt32
    public init(inDim: UInt32, outDim: UInt32, rows: UInt32, xStride: UInt32, outStride: UInt32, accumulate: UInt32) {
        self.inDim = inDim; self.outDim = outDim; self.rows = rows
        self.xStride = xStride; self.outStride = outStride; self.accumulate = accumulate
    }
}
public struct LoRAParams {
    public var inDim, rank, outDim, rows, xStride, outStride, outOffset: UInt32
    public var scale: Float
    public init(inDim: UInt32, rank: UInt32, outDim: UInt32, rows: UInt32,
                xStride: UInt32, outStride: UInt32, outOffset: UInt32, scale: Float) {
        self.inDim = inDim; self.rank = rank; self.outDim = outDim; self.rows = rows
        self.xStride = xStride; self.outStride = outStride; self.outOffset = outOffset; self.scale = scale
    }
}
public struct EmbedParams {
    public var nTokens, dim, bits, rowU32, nGrp, groupSize: UInt32
    public init(nTokens: UInt32, dim: UInt32, bits: UInt32, rowU32: UInt32, nGrp: UInt32, groupSize: UInt32) {
        self.nTokens = nTokens; self.dim = dim; self.bits = bits; self.rowU32 = rowU32; self.nGrp = nGrp; self.groupSize = groupSize
    }
}
public struct EmbedDenseParams {
    public var nTokens, dim: UInt32
    public init(nTokens: UInt32, dim: UInt32) { self.nTokens = nTokens; self.dim = dim }
}
public struct LMHeadParams {
    public var inDim, vocab, passes, computeProb, nTg: UInt32
    public init(inDim: UInt32, vocab: UInt32, passes: UInt32, computeProb: UInt32, nTg: UInt32) {
        self.inDim = inDim; self.vocab = vocab; self.passes = passes; self.computeProb = computeProb; self.nTg = nTg
    }
}
public struct LMHeadSGParams {
    public var inDim, vocab, rows, passes, nTg: UInt32
    public init(inDim: UInt32, vocab: UInt32, rows: UInt32, passes: UInt32, nTg: UInt32) {
        self.inDim = inDim; self.vocab = vocab; self.rows = rows; self.passes = passes; self.nTg = nTg
    }
}
public struct LMReduceParams {
    public var nParts, computeProb: UInt32
    public init(nParts: UInt32, computeProb: UInt32) { self.nParts = nParts; self.computeProb = computeProb }
}
public struct ConvParams {
    public var channels, seqLen, kernelSize, xStride, outStride, treeSplit, flags, rbKeep, rbBranch: UInt32
    public init(channels: UInt32, seqLen: UInt32, kernelSize: UInt32, xStride: UInt32, outStride: UInt32,
                treeSplit: UInt32 = 0, flags: UInt32 = 0, rbKeep: UInt32 = 0, rbBranch: UInt32 = 1) {
        self.channels = channels; self.seqLen = seqLen; self.kernelSize = kernelSize; self.xStride = xStride
        self.outStride = outStride; self.treeSplit = treeSplit; self.flags = flags; self.rbKeep = rbKeep; self.rbBranch = rbBranch
    }
}
public struct GDPParams {
    public var seqLen, nHeads, dv, hSteps, qkvStride, qOff, kOff, vOff, dbStride, yStride, storeHistory, hasLowerBound: UInt32
    public var lowerBound: Float
    public var treeSplit, prevLen, writePreSnap: UInt32
    public init(seqLen: UInt32, nHeads: UInt32, dv: UInt32, hSteps: UInt32, qkvStride: UInt32, qOff: UInt32, kOff: UInt32,
                vOff: UInt32, dbStride: UInt32, yStride: UInt32, storeHistory: UInt32, hasLowerBound: UInt32, lowerBound: Float,
                treeSplit: UInt32 = 0, prevLen: UInt32 = 0, writePreSnap: UInt32 = 1) {
        self.seqLen = seqLen; self.nHeads = nHeads; self.dv = dv; self.hSteps = hSteps; self.qkvStride = qkvStride
        self.qOff = qOff; self.kOff = kOff; self.vOff = vOff; self.dbStride = dbStride; self.yStride = yStride
        self.storeHistory = storeHistory; self.hasLowerBound = hasLowerBound; self.lowerBound = lowerBound
        self.treeSplit = treeSplit; self.prevLen = prevLen; self.writePreSnap = writePreSnap
    }
}
public struct SDPAParams {
    public var nHeads, headDim, kvLen, qLen, nSel: UInt32
    public var scale: Float
    public var qStride, outStride, kvStride, treeSplit: UInt32
    public init(nHeads: UInt32, headDim: UInt32, kvLen: UInt32, qLen: UInt32, nSel: UInt32, scale: Float, qStride: UInt32,
                outStride: UInt32, kvStride: UInt32, treeSplit: UInt32 = 0) {
        self.nHeads = nHeads; self.headDim = headDim; self.kvLen = kvLen; self.qLen = qLen; self.nSel = nSel; self.scale = scale
        self.qStride = qStride; self.outStride = outStride; self.kvStride = kvStride; self.treeSplit = treeSplit
    }
}
public struct IndexerParams {
    public var nHeads, headDim, kvLen, qLen, kvStride, qStride, wStride: UInt32
    public var wScale: Float
    public var treeSplit: UInt32
    public init(nHeads: UInt32, headDim: UInt32, kvLen: UInt32, qLen: UInt32, kvStride: UInt32, qStride: UInt32, wStride: UInt32,
                wScale: Float, treeSplit: UInt32 = 0) {
        self.nHeads = nHeads; self.headDim = headDim; self.kvLen = kvLen; self.qLen = qLen; self.kvStride = kvStride
        self.qStride = qStride; self.wStride = wStride; self.wScale = wScale; self.treeSplit = treeSplit
    }
}
public struct IndexerTopKParams {
    public var rows, kvLen, topK, pad: UInt32
    public init(rows: UInt32, kvLen: UInt32, topK: UInt32, pad: UInt32 = 0) {
        self.rows = rows; self.kvLen = kvLen; self.topK = topK; self.pad = pad
    }
}
public struct SDPASplitParams {
    public var nHeads, headDim, kvLen, qLen, nSel: UInt32
    public var scale: Float
    public var qStride, outStride, kvStride, treeSplit, nSplits, pad: UInt32
    public init(_ base: SDPAParams, nSplits: UInt32) {
        self.nHeads = base.nHeads; self.headDim = base.headDim; self.kvLen = base.kvLen; self.qLen = base.qLen
        self.nSel = base.nSel; self.scale = base.scale; self.qStride = base.qStride; self.outStride = base.outStride
        self.kvStride = base.kvStride; self.treeSplit = base.treeSplit; self.nSplits = nSplits; self.pad = 0
    }
}
public struct MoEGroupParams { public var nSlots, nTok: UInt32 }
public struct MoETileParams { public var nSlots, nExperts, w1Groups, w2Groups: UInt32 }
public struct MoEFastParams {
    public var inDim, outDim, topK, nSlots: UInt32
    public var limit: Float
    public var wStride, sStride, nTok, grouped: UInt32
}
public struct WSumNormParams { public var dim, topK: UInt32; public var eps: Float }
public struct RequantParams { public var rows, inDim, bits, iters: UInt32 }
public struct ShortlistParams { public var inDim, vocab, passes, cands: UInt32 }
/// Makes the draft layer sample with the random numbers `Sampler` will use for the token at `index` of the reply.
public struct DraftNoise: Sendable {
    public var temperature: Float
    public var seed: UInt64
    public var index: Int
}
public struct RescoreParams {
    public var inDim, nCand, perTG, computeProb: UInt32
    public var invT: Float = 0
    public var seedLo: UInt32 = 0, seedHi: UInt32 = 0, index: UInt32 = 0

    init(inDim: Int, nCand: Int, perTG: Int, computeProb: Bool, noise: DraftNoise?) {
        self.inDim = UInt32(inDim); self.nCand = UInt32(nCand); self.perTG = UInt32(perTG)
        self.computeProb = computeProb ? 1 : 0
        guard let n = noise else { return }
        invT = 1 / n.temperature
        seedLo = UInt32(truncatingIfNeeded: n.seed); seedHi = UInt32(truncatingIfNeeded: n.seed >> 32)
        index = UInt32(truncatingIfNeeded: n.index)
    }
}
public struct ShortlistSGParams { public var inDim, vocab, rows, passes, candStride: UInt32 }
public struct SelectGroupsParams { public var inDim, rows, nSub: UInt32 }
public struct ShortlistSubKParams { public var inDim, vocab, rows, passes, candStride, nPairs: UInt32 }
public struct RescoreMultiParams { public var inDim, nCand, nExtra, candStride, perTG, nTg: UInt32 }
public struct ScoreTokensParams { public var inDim, rows: UInt32 }
public struct CertBuildParams { public var rows, inDim, iters, pad: UInt32 }
public struct CertNormParams { public var inDim, rows, hasMean: UInt32; public var muNorm: Float }
public struct CertPass1Params { public var inDim, vocab, rows, passes, nTg: UInt32; public var slackScale, slackAbs: Float }
public struct CertPass1bParams { public var inDim, nTg: UInt32 }
public struct CertFilterParams { public var vocab, maxCands: UInt32; public var margin: Float = 0 }
public struct CertRescoreParams { public var inDim, vocab, maxCands, nTg: UInt32 }
public struct OqhHadamardParams {
    public var rows, dim, hasScores: UInt32
    public init(rows: UInt32, dim: UInt32, hasScores: UInt32 = 0) {
        self.rows = rows; self.dim = dim; self.hasScores = hasScores
    }
}
public struct OqhMoEParams {
    public var inDim, outDim, packedRows, topK, nSlots: UInt32
    public var limit: Float
    public var wStride, rsStride, idxStride, nTok, grouped, pruned: UInt32
    public var hotSlots, coldWStride, coldRSStride, coldIdxStride, halfH: UInt32
    public init(inDim: UInt32, outDim: UInt32, packedRows: UInt32, topK: UInt32, nSlots: UInt32, limit: Float,
                wStride: UInt32, rsStride: UInt32, idxStride: UInt32, nTok: UInt32, grouped: UInt32, pruned: UInt32,
                hotSlots: UInt32 = 0xFFFF_FFFF, coldWStride: UInt32 = 0, coldRSStride: UInt32 = 0, coldIdxStride: UInt32 = 0,
                halfH: UInt32 = 0) {
        self.inDim = inDim; self.outDim = outDim; self.packedRows = packedRows; self.topK = topK; self.nSlots = nSlots
        self.limit = limit; self.wStride = wStride; self.rsStride = rsStride; self.idxStride = idxStride
        self.nTok = nTok; self.grouped = grouped; self.pruned = pruned
        self.hotSlots = hotSlots; self.coldWStride = coldWStride; self.coldRSStride = coldRSStride; self.coldIdxStride = coldIdxStride
        self.halfH = halfH
    }
}
public struct VisionRoPEParams {
    public var seqLen, nHeads, headDim: UInt32
    public init(seqLen: UInt32, nHeads: UInt32, headDim: UInt32) {
        self.seqLen = seqLen; self.nHeads = nHeads; self.headDim = headDim
    }
}
public struct VisionSDPAParams {
    public var seqLen, nHeads, headDim: UInt32
    public var scale: Float
    public init(seqLen: UInt32, nHeads: UInt32, headDim: UInt32, scale: Float) {
        self.seqLen = seqLen; self.nHeads = nHeads; self.headDim = headDim; self.scale = scale
    }
}
public struct PatchMergeParams {
    public var patchH, patchW, dim, mergeSize: UInt32
    public init(patchH: UInt32, patchW: UInt32, dim: UInt32, mergeSize: UInt32) {
        self.patchH = patchH; self.patchW = patchW; self.dim = dim; self.mergeSize = mergeSize
    }
}
public struct ScatterVisionParams {
    public var rows, dim: UInt32
    public init(rows: UInt32, dim: UInt32) { self.rows = rows; self.dim = dim }
}

/// GPU expert-grouping table for the fast MoE kernels (built by `moe_expert_group`).
public struct MoEGroupTable {
    public let header, expert, count, members: BufferRef
    public init(header: BufferRef, expert: BufferRef, count: BufferRef, members: BufferRef) {
        self.header = header; self.expert = expert; self.count = count; self.members = members
    }
    /// Carve a table for up to `maxSlots` slots / `maxTok` tokens out of one Int32 buffer.
    public static func carve(_ b: MTLBuffer, maxSlots: Int, maxTok: Int) -> MoEGroupTable {
        MoEGroupTable(header: BufferRef(b), expert: BufferRef(b, offset: 16), count: BufferRef(b, offset: 16 + maxSlots * 4),
                      members: BufferRef(b, offset: 16 + 2 * maxSlots * 4))
    }
    public static func byteCount(maxSlots: Int, maxTok: Int) -> Int { 16 + 2 * maxSlots * 4 + maxSlots * maxTok * 4 }
}

/// Expert tiles of a prompt chunk (`moe_expert_tiles` output): `args` two indirect dispatches, `tiles` one
/// `{expert, first slot, count, 0}` per up to 24 slots, `slots` the slot indices sorted by expert.
public struct MoETileTable {
    public let args, tiles, slots: BufferRef
    public static func carve(_ b: MTLBuffer, maxSlots: Int) -> MoETileTable {
        MoETileTable(args: BufferRef(b), tiles: BufferRef(b, offset: 32), slots: BufferRef(b, offset: 32 + maxSlots * 16))
    }
    public static func byteCount(maxSlots: Int) -> Int { 32 + maxSlots * 20 }
}

// MARK: - Context

/// Owns the device, queue, compiled shader library, pipeline cache and residency set.
public final class MetalContext: @unchecked Sendable {
    public let device: MTLDevice
    public let queue: MTLCommandQueue
    public let library: MTLLibrary
    /// Kernels of a second model, looked up when `library` lacks a name.
    private let extraLibrary: MTLLibrary?
    private var pipelines: [String: MTLComputePipelineState] = [:]
    private let lock = NSLock()
    private let pipelineLock: UnsafeMutablePointer<os_unfair_lock> = {
        let p = UnsafeMutablePointer<os_unfair_lock>.allocate(capacity: 1)
        p.initialize(to: os_unfair_lock())
        return p
    }()
    private var residencySet: (any MTLResidencySet)?
    /// Buffers `makeRoom` unpinned for now.
    private var unpinned: [MTLBuffer] = []

    public static let pageSize: Int = Int(getpagesize())

    public init(device: MTLDevice? = nil) throws {
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else { throw MetalError.noDevice }
        self.device = dev
        guard let q = dev.makeCommandQueue() else { throw MetalError.allocation("command queue") }
        self.queue = q
        let opts = MTLCompileOptions()
        opts.mathMode = .fast
        opts.languageVersion = .version3_1
        do {
            self.library = try dev.makeLibrary(source: MistralShaderSource.source + FP8CacheShaderSource.source, options: opts)
        } catch {
            throw MetalError.libraryCompile("\(error)")
        }
        extraLibrary = nil
        if #available(macOS 15.0, *) {
            let desc = MTLResidencySetDescriptor()
            desc.label = "chatporteur.weights"
            desc.initialCapacity = 64
            if let rs = try? dev.makeResidencySet(descriptor: desc) {
                residencySet = rs
                q.addResidencySet(rs)
            }
        }
    }

    /// A context for a second model on the same device. It reuses `other`'s compiled kernels and adds `extraSource`.
    /// It has its own queue and pins nothing, so its buffers don't count against `other`'s residency set: with Nano
    /// loaded, 3 GiB more in that set makes Nano's next command buffer fail for lack of memory.
    public init(sharing other: MetalContext, extraSource: String) throws {
        device = other.device
        library = other.library
        guard let q = device.makeCommandQueue() else { throw MetalError.allocation("command queue") }
        queue = q
        let opts = MTLCompileOptions()
        opts.mathMode = .fast
        opts.languageVersion = .version3_1
        do { extraLibrary = try device.makeLibrary(source: extraSource, options: opts) }
        catch { throw MetalError.libraryCompile("\(error)") }
    }

    /// Shared default context (lazily created).
    public static func shared() throws -> MetalContext {
        try SharedContextBox.get()
    }

    public var functionNames: [String] { library.functionNames.sorted() }

    public func pipeline(_ name: String) throws -> MTLComputePipelineState {
        // Hot path (every dispatch): an unfair-lock dictionary hit; compilation happens once per kernel.
        os_unfair_lock_lock(pipelineLock)
        if let p = pipelines[name] { os_unfair_lock_unlock(pipelineLock); return p }
        os_unfair_lock_unlock(pipelineLock)
        guard let fn = library.makeFunction(name: name) ?? extraLibrary?.makeFunction(name: name) else {
            throw MetalError.missingFunction(name)
        }
        let p = try device.makeComputePipelineState(function: fn)
        os_unfair_lock_lock(pipelineLock)
        pipelines[name] = p
        os_unfair_lock_unlock(pipelineLock)
        return p
    }

    /// Compile a batch of compute pipelines concurrently (skipping any already cached or absent from the library).
    public func prewarmPipelines(_ names: [String]) {
        os_unfair_lock_lock(pipelineLock)
        let missing = names.filter { pipelines[$0] == nil }
        os_unfair_lock_unlock(pipelineLock)
        guard !missing.isEmpty else { return }
        DispatchQueue.concurrentPerform(iterations: missing.count) { i in
            let name = missing[i]
            guard let fn = self.library.makeFunction(name: name),
                  let p = try? self.device.makeComputePipelineState(function: fn) else { return }
            os_unfair_lock_lock(self.pipelineLock)
            if self.pipelines[name] == nil { self.pipelines[name] = p }
            os_unfair_lock_unlock(self.pipelineLock)
        }
    }

    /// Pre-warm the most common decode, prefill, verify, and MTP pipelines at model load (~30 ms in parallel)
    /// so cold TTFT and the first decode round avoid lazy pipeline compilation stalls.
    public func prewarmCommonPipelines() {
        prewarmPipelines([
            "wide_read_rms", "wide_read2_rms", "wide_write", "broadcast_streams",
            "rms_norm", "layer_norm", "rms_norm_gated_64", "clamped_relu2", "add_f32",
            "copy_rows_f32", "copy_u32", "embed_affine",
            "gdp_conv1d_silu", "gdp_householder3_t1",
            "mqa_sparse_sdpa", "mqa_sparse_sdpa_sg", "mqa_sparse_sdpa_sg_splitk", "mqa_sdpa_splitk_reduce",
            "indexer_scores", "indexer_scores_small_t", "indexer_scores_tiled", "indexer_topk_radix",
            "fp8_kv_write", "fp8_indexer_key_write", "fp8_round_groups", "fp8_copy_rows",
            "fp8_indexer_scores", "fp8_indexer_scores_small_t", "fp8_indexer_scores_tiled",
            "fp8_mqa_sdpa", "fp8_mqa_sdpa_sg", "fp8_mqa_sdpa_sg_splitk",
            "fused_router_512_topk", "fused_router_256_topk",
            "moe_expert_group", "moe_wsum_rms_norm",
            "affine2_w1_fast_r4", "affine2_w2_fast_r4", "affine2_w1_fast_f32_sg", "affine2_w2_fast_f32_sg",
            "mxfp4_relu2_w1_fast", "mxfp4_w2_wsum_fast",
            "oqh_hadamard_256", "oqh_hadamard_256_h", "zero_f32",
            "oqh2_w1_fast", "oqh2_w2_fast",
            "oqh2_w1_fast_f32_sg", "oqh2_w2_fast_f32_sg",
            "oqh2_w1_fast_h", "oqh2_w2_fast_h",
            "oqh2_w1_fast_h_mc4", "oqh2_w2_fast_h_mc4",
            "affine_qmv_q4f", "affine_qmv_q4f_m2", "affine_qmv_q4f_m3", "affine_qmv_q4f_m4",
            "affine_qmv_q4h_m4", "affine_qmv_q4h_m5", "affine_qmv_q4h_m6",
            "affine_qmm_q4_m8_f32_sg", "affine_qmm_q4_m8_sg", "affine_qmm_q4_sg",
            "affine_qmv_q8", "affine_qmv_q8f_m2", "affine_qmv_q8f_m3", "affine_qmv_q8f_m4",
            "affine_qmm_q8_m8_f32_sg", "affine_qmm_q8_sg",
            "dense_matvec_bf16", "dense_matvec_bf16_m2", "dense_matvec_bf16_m3", "dense_matvec_bf16_m4",
            "dense_qmm_bf16_sg",
            "lm_head_stage1_q4", "lm_head_stage1_q4r4_m2", "lm_head_stage1_q4r4_m3", "lm_head_stage1_q4r4_m4",
            "lm_head_stage1_q4_sg", "lm_head_stage1_q8", "lm_head_stage1_q8r4_m4",
            "lm_head_stage2_reduce", "lm_head_stage2_top2",
            "lm_head_shortlist_q2", "lm_head_rescore_q4", "lm_head_rescore_q8", "lm_head_rescore_q4_top2", "lm_head_rescore_q8_top2",
            "select_top_groups_64", "lm_head_shortlist_q4_subk_sg", "lm_head_rescore_q4_multi",
            "lm_head_cert_norms", "lm_head_cert_pass1_q4_sg", "lm_head_cert_pass1b_q8", "lm_head_cert_pass1b_q4",
            "lm_head_cert_filter", "lm_head_cert_rescore_q8", "lm_head_cert_rescore_q4",
        ])
    }

    public enum WaitKind: Int, Sendable {
        case sessionEnd = 0
        case midSync = 1
    }

    private enum WaitEMA {
        nonisolated(unsafe) private static let lock: UnsafeMutablePointer<os_unfair_lock> = {
            let p = UnsafeMutablePointer<os_unfair_lock>.allocate(capacity: 1)
            p.initialize(to: os_unfair_lock())
            return p
        }()
        nonisolated(unsafe) private static var emaNs: (Double, Double) = (0, 0)

        static func load(_ kind: WaitKind) -> Double {
            os_unfair_lock_lock(lock)
            let v = kind == .sessionEnd ? emaNs.0 : emaNs.1
            os_unfair_lock_unlock(lock)
            return v
        }

        static func update(_ kind: WaitKind, _ elapsedNs: Double) {
            os_unfair_lock_lock(lock)
            var cur = kind == .sessionEnd ? emaNs.0 : emaNs.1
            if cur <= 0 {
                cur = elapsedNs
            } else {
                let ratio = elapsedNs / cur
                let alpha = (ratio < 0.5 || ratio > 2.0) ? 0.5 : 0.25
                cur = (1.0 - alpha) * cur + alpha * elapsedNs
            }
            if kind == .sessionEnd { emaNs.0 = cur } else { emaNs.1 = cur }
            os_unfair_lock_unlock(lock)
        }
    }

    /// Commit and block until `cb` completes.
    /// `lowLatency` uses per-regime EMA sleep-then-spin (`.sessionEnd` vs `.midSync` kept isolated so short
    /// router syncs never inherit 40 ms whole-round EMAs): sleeps until `ema - 0.6 ms` on an early-wakeup
    /// semaphore (zero CPU burn and zero oversleep), then spins up to a bounded cap.
    public static func commitAndWait(_ cb: MTLCommandBuffer, lowLatency: Bool, spinMicros: UInt64 = 600,
                                     kind: WaitKind = .sessionEnd) {
        guard lowLatency else {
            cb.commit()
            cb.waitUntilCompleted()
            return
        }
        let emaNs = WaitEMA.load(kind)
        let leadNs: UInt64 = kind == .midSync ? 350_000 : 600_000
        let sleepNs: UInt64 = emaNs > 1_000_000.0
            ? min(500_000_000, UInt64(emaNs) > leadNs ? (UInt64(emaNs) - leadNs) : 0)
            : 0
        let t0 = DispatchTime.now().uptimeNanoseconds
        if sleepNs >= 200_000 {
            let sema = DispatchSemaphore(value: 0)
            cb.addCompletedHandler { _ in sema.signal() }
            cb.commit()
            _ = sema.wait(timeout: DispatchTime(uptimeNanoseconds: t0 &+ sleepNs))
            let st = cb.status
            if st != .completed && st != .error {
                let spinCapNs: UInt64 = kind == .midSync ? min(spinMicros &* 1000, 400_000) : max(spinMicros &* 1000, 1_500_000)
                let deadline = DispatchTime.now().uptimeNanoseconds &+ spinCapNs
                var n = 0
                while true {
                    let s = cb.status
                    if s == .completed || s == .error { break }
                    n &+= 1
                    if (n & 63) == 0 && DispatchTime.now().uptimeNanoseconds > deadline {
                        cb.waitUntilCompleted()
                        break
                    }
                }
            }
        } else {
            cb.commit()
            let spinCapNs: UInt64 = kind == .midSync ? min(spinMicros &* 1000, 400_000) : spinMicros &* 1000
            let deadline = t0 &+ spinCapNs
            var n = 0
            while true {
                let st = cb.status
                if st == .completed || st == .error { break }
                n &+= 1
                if (n & 63) == 0 && DispatchTime.now().uptimeNanoseconds > deadline {
                    cb.waitUntilCompleted()
                    break
                }
            }
        }
        let elapsed = Double(DispatchTime.now().uptimeNanoseconds &- t0)
        WaitEMA.update(kind, elapsed)
    }

    /// Pin long-lived weight / slab buffers (MTLResidencySet, macOS 15+).
    public func makeResident(_ buffers: [MTLBuffer]) {
        guard let rs = residencySet, !buffers.isEmpty else { return }
        lock.lock(); defer { lock.unlock() }
        for b in buffers { rs.addAllocation(b) }
        rs.commit()
        rs.requestResidency()
    }

    /// Unpin buffers previously passed to `makeResident` (the residency set holds strong references, so
    /// without this an unloaded engine's weights stay allocated forever). Ends residency when empty.
    public func removeResident(_ buffers: [MTLBuffer]) {
        guard let rs = residencySet, !buffers.isEmpty else { return }
        lock.lock(); defer { lock.unlock() }
        for b in buffers { rs.removeAllocation(b) }
        unpinned.removeAll { u in buffers.contains { $0 === u } }
        rs.commit()
        if rs.allocationCount == 0 { rs.endResidency() }
    }

    /// Use the pinned buffers for a moment, so that macOS keeps them in memory. It can move them out when the GPU hasn't
    /// used them for a few seconds and something else needs room. Blocks until they are in memory.
    public func touchResident() {
        lock.lock()
        let pinned = residencySet.map { $0.allocationCount > 0 } ?? false
        if pinned { residencySet?.requestResidency() }
        lock.unlock()
        // The residency set belongs to the queue, so any work on it needs all of its buffers in memory.
        guard pinned, let cb = queue.makeCommandBuffer(), let e = cb.makeComputeCommandEncoder() else { return }
        e.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
    }

    /// Unpin at least `bytes` of buffers, so that another model fits on the GPU beside the rest. macOS fails command buffers
    /// when everything pinned and in use exceeds its limit. The buffers stay allocated and usable.
    public func makeRoom(bytes: Int) {
        guard let rs = residencySet else { return }
        lock.lock(); defer { lock.unlock() }
        var room = unpinned.reduce(0) { $0 + $1.length }
        guard room < bytes else { return }
        // Buffers of up to 1 GiB first: a checkpoint file can be one buffer of 5 GiB, far more than needed.
        let pinned = rs.allAllocations.compactMap { $0 as? MTLBuffer }.sorted { $0.length > $1.length }
        for b in pinned.filter({ $0.length <= 1 << 30 }) + pinned.filter({ $0.length > 1 << 30 }) {
            guard room < bytes else { break }
            rs.removeAllocation(b)
            unpinned.append(b)
            room += b.length
        }
        rs.commit()
    }

    /// Pin what `makeRoom` unpinned.
    public func takeBackRoom() {
        lock.lock()
        let buffers = unpinned
        unpinned = []
        lock.unlock()
        makeResident(buffers)
    }

    /// Drop every pinned allocation.
    public func clearResidency() {
        guard let rs = residencySet else { return }
        lock.lock(); defer { lock.unlock() }
        rs.removeAllAllocations()
        unpinned = []
        rs.commit()
        rs.endResidency()
    }

    public var residentAllocationCount: Int {
        lock.lock(); defer { lock.unlock() }
        return residencySet?.allocationCount ?? 0
    }

    // MARK: Buffers

    public func makeBuffer(length: Int, label: String? = nil) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: max(16, length), options: .storageModeShared) else {
            throw MetalError.allocation("buffer of \(length) bytes")
        }
        if let label { b.label = label }
        return b
    }

    public func makeBuffer<T>(array: [T], label: String? = nil) throws -> MTLBuffer {
        let n = array.count * MemoryLayout<T>.stride
        let b = try makeBuffer(length: n, label: label)
        array.withUnsafeBytes { raw in
            if let base = raw.baseAddress { memcpy(b.contents(), base, n) }
        }
        return b
    }

    /// Zero-copy wrap of page-aligned host memory (mmap regions).
    public func makeNoCopyBuffer(pointer: UnsafeMutableRawPointer, length: Int,
                                 deallocator: (@Sendable (UnsafeMutableRawPointer, Int) -> Void)? = nil) throws -> MTLBuffer {
        let ps = MetalContext.pageSize
        precondition(Int(bitPattern: pointer) % ps == 0, "no-copy buffers must be page aligned")
        let len = (length + ps - 1) / ps * ps
        guard let b = device.makeBuffer(bytesNoCopy: pointer, length: len, options: .storageModeShared,
                                        deallocator: deallocator) else {
            throw MetalError.allocation("no-copy buffer of \(len) bytes")
        }
        return b
    }

    // MARK: Command submission

    /// Encode compute work into one command buffer, commit and wait. Returns GPU time in seconds.
    @discardableResult
    public func run(_ body: (KernelEncoder) throws -> Void) throws -> Double {
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            throw MetalError.commandBuffer("cannot create command buffer")
        }
        let ke = KernelEncoder(context: self, encoder: enc)
        do { try body(ke) } catch {
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            throw error
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let err = cb.error { throw MetalError.commandBuffer("\(err)") }
        return cb.gpuEndTime - cb.gpuStartTime
    }
}

private enum SharedContextBox {
    nonisolated(unsafe) static var ctx: MetalContext?
    static let lock = NSLock()
    static func get() throws -> MetalContext {
        lock.lock(); defer { lock.unlock() }
        if let c = ctx { return c }
        let c = try MetalContext()
        ctx = c
        return c
    }
}

// MARK: - Typed kernel encoder

/// Thin typed wrapper over `MTLComputeCommandEncoder`: one method per kernel in `MistralShaders.metal`.
public struct KernelEncoder {
    public let context: MetalContext
    public let encoder: MTLComputeCommandEncoder
    /// Max rows per dense-projection dispatch used by `Linear.encode`.
    public var qmvMaxRows: Int = 8
    /// Use the register-lean multi-row q8/q4 qmv kernels (exact FP32).
    public var fastQMV: Bool = false
    /// Use Metal 3 `simdgroup_matrix` tiled GEMM for multi-row prefill (`rows >= 8`).
    public var useTiledQMM: Bool = false
    /// Opt-in FP16 vector-dot / AMX mixed-precision Q4 dense kernels (~20% faster M=4 dense, ~2.8x faster M=8, <0.0006 rel diff).
    public var halfQ4Math: Bool = false

    public init(context: MetalContext, encoder: MTLComputeCommandEncoder, qmvMaxRows: Int = 8,
                fastQMV: Bool = false, useTiledQMM: Bool = false, halfQ4Math: Bool = false) {
        self.context = context; self.encoder = encoder; self.qmvMaxRows = qmvMaxRows
        self.fastQMV = fastQMV; self.useTiledQMM = useTiledQMM; self.halfQ4Math = halfQ4Math
    }

    // ---- binding helpers
    @inline(__always) func set(_ b: BufferRef, _ i: Int) { encoder.setBuffer(b.buffer, offset: b.offset, index: i) }
    @inline(__always) func setParams<T>(_ p: T, _ i: Int) {
        withUnsafeBytes(of: p) { encoder.setBytes($0.baseAddress!, length: $0.count, index: i) }
    }
    func use(_ name: String) throws { encoder.setComputePipelineState(try context.pipeline(name)) }
    func groups(_ x: Int, _ y: Int = 1, _ z: Int = 1, threads tx: Int, _ ty: Int = 1, _ tz: Int = 1) {
        encoder.dispatchThreadgroups(MTLSize(width: x, height: y, depth: z),
                                     threadsPerThreadgroup: MTLSize(width: tx, height: ty, depth: tz))
    }
    func grid(_ x: Int, _ y: Int = 1, _ z: Int = 1, tg tx: Int, _ ty: Int = 1, _ tz: Int = 1) {
        encoder.dispatchThreads(MTLSize(width: x, height: y, depth: z),
                                threadsPerThreadgroup: MTLSize(width: tx, height: ty, depth: tz))
    }
    @inline(__always) static func u(_ v: Int) -> UInt32 { UInt32(truncatingIfNeeded: v) }

    // ---- 1. wide residuals
    public func wideReadRMS(streams: BufferRef, readLogit: BufferRef, weight: BufferRef, out: BufferRef,
                            rows: Int, streamsCount: Int, dim: Int, eps: Float, precomputed: Bool = false) throws {
        precondition(streamsCount <= 8 && dim <= 8192)
        try use("wide_read_rms")
        set(streams, 0); set(readLogit, 1); set(weight, 2); set(out, 3)
        setParams(WideReadParams(rows: Self.u(rows), streams: Self.u(streamsCount), dim: Self.u(dim),
                                 eps: eps, precomputed: precomputed ? 1 : 0), 4)
        groups(rows, threads: 256)
    }

    public func wideRead2RMS(streams: BufferRef, readLogit1: BufferRef, weight1: BufferRef,
                             readLogit2: BufferRef, weight2: BufferRef, out1: BufferRef, out2: BufferRef,
                             rows: Int, streamsCount: Int, dim: Int, eps: Float, precomputed: Bool = false) throws {
        precondition(streamsCount <= 8 && dim <= 8192)
        try use("wide_read2_rms")
        set(streams, 0); set(readLogit1, 1); set(weight1, 2); set(readLogit2, 3); set(weight2, 4)
        set(out1, 5); set(out2, 6)
        setParams(WideReadParams(rows: Self.u(rows), streams: Self.u(streamsCount), dim: Self.u(dim),
                                 eps: eps, precomputed: precomputed ? 1 : 0), 7)
        groups(rows, threads: 256)
    }

    public func wideWrite(streams: BufferRef, update: BufferRef, writeLogit: BufferRef, retentionLogit: BufferRef,
                          rows: Int, streamsCount: Int, dim: Int, maxForget: Float, precomputed: Bool = false) throws {
        precondition(streamsCount <= 8)
        try use("wide_write")
        set(streams, 0); set(update, 1); set(writeLogit, 2); set(retentionLogit, 3)
        setParams(WideWriteParams(rows: Self.u(rows), streams: Self.u(streamsCount), dim: Self.u(dim),
                                  maxForget: maxForget, precomputed: precomputed ? 1 : 0), 4)
        grid((dim + 3) / 4, rows, tg: 256)
    }

    public func broadcastStreams(h: BufferRef, streams: BufferRef, rows: Int, streamsCount: Int, dim: Int) throws {
        try use("broadcast_streams")
        set(h, 0); set(streams, 1)
        setParams(BroadcastParams(rows: Self.u(rows), streams: Self.u(streamsCount), dim: Self.u(dim)), 2)
        grid(dim, rows, tg: 256)
    }

    // ---- 2. norms / activations
    public func rmsNorm(x: BufferRef, weight: BufferRef, out: BufferRef, rows: Int, dim: Int, eps: Float,
                        inStride: Int? = nil, outStride: Int? = nil) throws {
        try use("rms_norm")
        set(x, 0); set(weight, 1); set(out, 2)
        setParams(NormParams(rows: Self.u(rows), dim: Self.u(dim), eps: eps,
                             inStride: Self.u(inStride ?? dim), outStride: Self.u(outStride ?? dim)), 3)
        groups(rows, threads: 256)
    }

    public func layerNorm(x: BufferRef, weight: BufferRef, bias: BufferRef, out: BufferRef, rows: Int, dim: Int,
                          eps: Float, inStride: Int? = nil, outStride: Int? = nil) throws {
        try use("layer_norm")
        set(x, 0); set(weight, 1); set(bias, 2); set(out, 3)
        setParams(NormParams(rows: Self.u(rows), dim: Self.u(dim), eps: eps,
                             inStride: Self.u(inStride ?? dim), outStride: Self.u(outStride ?? dim)), 4)
        groups(rows, threads: 256)
    }

    public func rmsNormGated64(x: BufferRef, gate: BufferRef, weight: BufferRef, out: BufferRef, rows: Int,
                               groups g: Int, eps: Float, xStride: Int, gateStride: Int, outStride: Int) throws {
        try use("rms_norm_gated_64")
        set(x, 0); set(gate, 1); set(weight, 2); set(out, 3)
        setParams(GatedNormParams(rows: Self.u(rows), groups: Self.u(g), eps: eps, xStride: Self.u(xStride),
                                  gateStride: Self.u(gateStride), outStride: Self.u(outStride)), 4)
        grid(32, g, rows, tg: 32, min(4, g), 1)
    }

    public func clampedReLU2(x: BufferRef, out: BufferRef, count: Int, clamp: Float) throws {
        try use("clamped_relu2")
        set(x, 0); set(out, 1)
        setParams(EltwiseParams(count: Self.u(count), scalar: clamp), 2)
        grid(count, tg: 256)
    }

    public func add(a: BufferRef, b: BufferRef, out: BufferRef, count: Int) throws {
        try use("add_f32")
        set(a, 0); set(b, 1); set(out, 2)
        setParams(EltwiseParams(count: Self.u(count), scalar: 0), 3)
        grid(count, tg: 256)
    }

    public func copyRows(src: BufferRef, dst: BufferRef, rows: Int, cols: Int, srcStride: Int, dstStride: Int) throws {
        try use("copy_rows_f32")
        set(src, 0); set(dst, 1)
        setParams(CopyRowsParams(rows: Self.u(rows), cols: Self.u(cols), srcStride: Self.u(srcStride),
                                 dstStride: Self.u(dstStride)), 2)
        grid(cols, rows, tg: 256)
    }

    /// Bit-exact `uint32` copy (safe for Int32 token IDs; avoids Metal FP32 FTZ flushing subnormals to 0).
    public func copyU32(src: BufferRef, dst: BufferRef, count: Int) throws {
        guard count > 0 else { return }
        try use("copy_u32")
        set(src, 0); set(dst, 1)
        var n = Self.u(count)
        encoder.setBytes(&n, length: 4, index: 2)
        grid(count, tg: 64)
    }

    // ---- 3. router
    public func routerTopK(logits: BufferRef, bias: BufferRef?, outIds: BufferRef, outWeights: BufferRef,
                           rows: Int, numExperts: Int, topK: Int, scale: Float, sigmoid: Bool,
                           biasOnLogits: Bool, normTopK: Bool, topP: Float = 1.0, minK: Int? = nil,
                           slotLUT: BufferRef? = nil, cacheBias: Float = 0, exactTopJ: Int = 3,
                           blockBias: Float = 0, blockExactJ: Int = 2, maxK: Int = 0, treeSplit: Int = 0,
                           trueMaxK: Int = 0, routerStats: BufferRef? = nil, slotHits: BufferRef? = nil) throws {
        guard [512, 256, 128, 64, 32].contains(numExperts), topK <= 32 else {
            throw MetalError.unsupported("router with \(numExperts) experts / top-\(topK)")
        }
        let useBlock = (numExperts == 512 && rows > 1 && rows <= 8 && blockBias > 0)
        try use(useBlock ? "fused_router_512_block_topk" : "fused_router_\(numExperts)_topk")
        set(logits, 0); set(bias ?? logits, 1); set(outIds, 2); set(outWeights, 3)
        let activeBias: Float = (slotLUT != nil && cacheBias != 0) ? cacheBias : 0
        var flags: UInt32 = 0
        if routerStats != nil { flags |= 1 }
        if !useBlock && slotHits != nil { flags |= 2 }
        setParams(RouterParams(rows: Self.u(rows), topK: Self.u(topK), scale: scale, topP: topP,
                               minK: Self.u(minK ?? topK), useSigmoid: sigmoid ? 1 : 0, hasBias: bias == nil ? 0 : 1,
                               biasOnLogits: biasOnLogits ? 1 : 0, normTopk: normTopK ? 1 : 0,
                               useTopP: topP < 0.9999 ? 1 : 0, cacheBias: activeBias,
                               exactTopJ: Self.u(exactTopJ), blockBias: useBlock ? blockBias : 0,
                               blockExactJ: Self.u(blockExactJ), maxK: Self.u(maxK), treeSplit: Self.u(treeSplit),
                               flags: flags, trueMaxK: Self.u(trueMaxK)), 4)
        set(slotLUT ?? outIds, 5)
        set(routerStats ?? outIds, 6)
        if !useBlock {
            set(slotHits ?? outIds, 7)
        }
        if useBlock {
            groups(1, threads: rows * 32)
        } else {
            groups(rows, threads: 32)
        }
    }

    // ---- 4/5. MoE
    /// `wStride` in uint32 elements per expert/slot, `sStride` in scale elements per expert/slot.
    public func affine2ReLU2W1(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                               indices: BufferRef, scores: BufferRef, out: BufferRef, inDim: Int, outDim: Int,
                               topK: Int, nTok: Int, limit: Float, wStride: Int, sStride: Int) throws {
        try use("affine2_relu2_w1")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(indices, 4); set(scores, 5); set(out, 6)
        setParams(MoEParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: Self.u(nTok * topK),
                            limit: limit, wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: Self.u(nTok)), 7)
        grid((outDim + 3) / 4 * 16, nTok * topK, tg: 64)
    }

    public func affine2W2WeightedSum(h: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                     indices: BufferRef, scores: BufferRef, out: BufferRef, inDim: Int, outDim: Int,
                                     topK: Int, nTok: Int, wStride: Int, sStride: Int) throws {
        try use("affine2_w2_wsum")
        set(h, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(indices, 4); set(scores, 5); set(out, 6)
        setParams(MoEParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: Self.u(nTok * topK),
                            limit: 0, wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: Self.u(nTok)), 7)
        grid((outDim + 3) / 4 * 32, nTok, tg: 64)
    }

    public func mxfp4ReLU2W1(x: BufferRef, weight: BufferRef, scales: BufferRef, indices: BufferRef,
                             scores: BufferRef, out: BufferRef, inDim: Int, outDim: Int, topK: Int, nTok: Int,
                             limit: Float, wStride: Int, sStride: Int) throws {
        try use("mxfp4_relu2_w1")
        set(x, 0); set(weight, 1); set(scales, 2); set(indices, 3); set(scores, 4); set(out, 5)
        setParams(MoEParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: Self.u(nTok * topK),
                            limit: limit, wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: Self.u(nTok)), 6)
        grid((outDim + 3) / 4 * 32, nTok * topK, tg: 64)
    }

    public func mxfp4W2WeightedSum(h: BufferRef, weight: BufferRef, scales: BufferRef, indices: BufferRef,
                                   scores: BufferRef, out: BufferRef, inDim: Int, outDim: Int, topK: Int, nTok: Int,
                                   wStride: Int, sStride: Int) throws {
        try use("mxfp4_w2_wsum")
        set(h, 0); set(weight, 1); set(scales, 2); set(indices, 3); set(scores, 4); set(out, 5)
        setParams(MoEParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: Self.u(nTok * topK),
                            limit: 0, wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: Self.u(nTok)), 6)
        grid((outDim + 3) / 4 * 32, nTok, tg: 64)
    }

    public func mxfp4ReLU2W1Fast(x: BufferRef, weight: BufferRef, scales: BufferRef, indices: BufferRef,
                                 scores: BufferRef, out: BufferRef, inDim: Int, outDim: Int, topK: Int, nTok: Int,
                                 limit: Float, wStride: Int, sStride: Int) throws {
        precondition(inDim % 32 == 0)
        try use("mxfp4_relu2_w1_fast")
        set(x, 0); set(weight, 1); set(scales, 2); set(indices, 3); set(scores, 4); set(out, 5)
        setParams(MoEParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: Self.u(nTok * topK),
                            limit: limit, wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: Self.u(nTok)), 6)
        groups((outDim + 31) / 32, nTok * topK, threads: 128)
    }

    public func mxfp4W2WeightedSumFast(h: BufferRef, weight: BufferRef, scales: BufferRef, indices: BufferRef,
                                       scores: BufferRef, out: BufferRef, inDim: Int, outDim: Int, topK: Int, nTok: Int,
                                       wStride: Int, sStride: Int) throws {
        precondition(inDim % 32 == 0)
        try use("mxfp4_w2_wsum_fast")
        set(h, 0); set(weight, 1); set(scales, 2); set(indices, 3); set(scores, 4); set(out, 5)
        setParams(MoEParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: Self.u(nTok * topK),
                            limit: 0, wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: Self.u(nTok)), 6)
        groups((outDim + 1) / 2, nTok, threads: 160)
    }

    /// Tunables for the fast MoE kernels (rows per half-SIMD for W1, rows per SIMD group for W2): 4 or 8.
    nonisolated(unsafe) public static var moeW1RowsPerHalf = 4
    nonisolated(unsafe) public static var moeW2RowsPerSG = 4

    // ---- 4b. fast MoE (expert grouping + multi-row kernels; see section 10a of the shaders)
    public func moeExpertGroup(indices: BufferRef, scores: BufferRef, table: MoEGroupTable, nSlots: Int, nTok: Int) throws {
        precondition(nSlots <= 1024)
        try use("moe_expert_group")
        set(indices, 0); set(scores, 1); set(table.header, 2); set(table.expert, 3); set(table.count, 4); set(table.members, 5)
        setParams(MoEGroupParams(nSlots: Self.u(nSlots), nTok: Self.u(nTok)), 6)
        groups(1, threads: max(32, (nSlots + 31) / 32 * 32))
    }

    /// Fast W1 (+ clamped ReLU2). `table == nil` -> one work unit per slot (no grouping dispatch needed).
    public func affine2W1Fast(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef, indices: BufferRef,
                              scores: BufferRef, out: BufferRef, inDim: Int, outDim: Int, topK: Int, nTok: Int,
                              limit: Float, wStride: Int, sStride: Int, table: MoEGroupTable?,
                              useAMX: Bool? = nil) throws {
        let grouped = table != nil
        let amx = (useAMX ?? self.useTiledQMM) && grouped && nTok >= 3 && inDim % 64 == 0
        let rph = KernelEncoder.moeW1RowsPerHalf
        try use(amx ? "affine2_w1_fast_f32_sg" : "affine2_w1_fast_r\(rph)")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(indices, 4); set(scores, 5); set(out, 6)
        setParams(MoEFastParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: Self.u(nTok * topK),
                                limit: limit, wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: Self.u(nTok),
                                grouped: grouped ? 1 : 0), 7)
        let t = table ?? MoEGroupTable(header: indices, expert: indices, count: indices, members: indices)
        set(t.header, 8); set(t.expert, 9); set(t.count, 10); set(t.members, 11)
        if amx {
            groups((outDim + 15) / 16, nTok * topK, threads: 128)
        } else {
            groups((outDim + 4 * rph - 1) / (4 * rph), nTok * topK, threads: 64)
        }
    }

    /// Fast W2: per-slot unweighted partial dots `part [nSlots, outDim]` (combine with `moeWSumRMSNorm`).
    public func affine2W2Fast(h: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef, indices: BufferRef,
                              scores: BufferRef, part: BufferRef, inDim: Int, outDim: Int, topK: Int, nTok: Int,
                              wStride: Int, sStride: Int, table: MoEGroupTable?,
                              useAMX: Bool? = nil) throws {
        let grouped = table != nil
        let amx = (useAMX ?? self.useTiledQMM) && grouped && nTok >= 3 && inDim % 64 == 0
        let r = KernelEncoder.moeW2RowsPerSG
        try use(amx ? "affine2_w2_fast_f32_sg" : "affine2_w2_fast_r\(r)")
        set(h, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(indices, 4); set(scores, 5); set(part, 6)
        setParams(MoEFastParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: Self.u(nTok * topK),
                                limit: 0, wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: Self.u(nTok),
                                grouped: grouped ? 1 : 0), 7)
        let t = table ?? MoEGroupTable(header: indices, expert: indices, count: indices, members: indices)
        set(t.header, 8); set(t.expert, 9); set(t.count, 10); set(t.members, 11)
        if amx {
            groups((outDim + 15) / 16, nTok * topK, threads: 128)
        } else {
            groups((outDim + 2 * r - 1) / (2 * r), nTok * topK, threads: 64)
        }
    }

    /// Sort the slots of a prompt chunk by expert and cut them into tiles of up to 24. No limit on `nSlots`.
    public func moeExpertTiles(indices: BufferRef, scores: BufferRef, table: MoETileTable, nSlots: Int, experts: Int,
                               latentDim: Int, hiddenDim: Int) throws {
        precondition(experts <= 1_024)
        try use("moe_expert_tiles")
        set(indices, 0); set(scores, 1); set(table.args, 2); set(table.tiles, 3); set(table.slots, 4)
        setParams(MoETileParams(nSlots: Self.u(nSlots), nExperts: Self.u(experts), w1Groups: Self.u((hiddenDim + 15) / 16),
                                w2Groups: Self.u((latentDim + 15) / 16)), 5)
        groups(1, threads: 256)
    }

    /// W1 (+ clamped ReLU2) or W2 (per-slot partial dots) for every tile of `table`. Same results as
    /// `affine2W1Fast` / `affine2W2Fast`, up to the order of the additions.
    public func affine2Tiles(w1: Bool, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef, out: BufferRef,
                             inDim: Int, outDim: Int, topK: Int, limit: Float, wStride: Int, sStride: Int,
                             table: MoETileTable) throws {
        precondition(inDim % 64 == 0)
        try use(w1 ? "affine2_w1_tiles" : "affine2_w2_tiles")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(table.tiles, 4); set(table.slots, 5); set(out, 6)
        setParams(MoEFastParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: 0, limit: limit,
                                wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: 0, grouped: 1), 7)
        encoder.dispatchThreadgroups(indirectBuffer: table.args.buffer, indirectBufferOffset: table.args.offset + (w1 ? 0 : 16),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// `affine2Tiles` for MXFP4 experts. Strides count `UInt32`s and bytes. Same results as `mxfp4ReLU2W1Fast` and, once
    /// `moeWSumRMSNorm` has added the partial dots, `mxfp4W2WeightedSumFast`, up to the order of the additions.
    public func mxfp4Tiles(w1: Bool, x: BufferRef, weight: BufferRef, scales: BufferRef, out: BufferRef, inDim: Int, outDim: Int,
                           topK: Int, limit: Float, wStride: Int, sStride: Int, table: MoETileTable) throws {
        precondition(inDim % 32 == 0)
        try use(w1 ? "mxfp4_w1_tiles" : "mxfp4_w2_tiles")
        set(x, 0); set(weight, 1); set(scales, 2); set(table.tiles, 4); set(table.slots, 5); set(out, 6)
        setParams(MoEFastParams(inDim: Self.u(inDim), outDim: Self.u(outDim), topK: Self.u(topK), nSlots: 0, limit: limit,
                                wStride: Self.u(wStride), sStride: Self.u(sStride), nTok: 0, grouped: 1), 7)
        encoder.dispatchThreadgroups(indirectBuffer: table.args.buffer, indirectBufferOffset: table.args.offset + (w1 ? 0 : 16),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// `raw[t] = sum_k score[t,k] * part[t*K+k]` (fixed k order, zero scores skipped); `out = rms_norm(raw) * weight`.
    public func moeWSumRMSNorm(part: BufferRef, scores: BufferRef, weight: BufferRef, raw: BufferRef, out: BufferRef,
                               rows: Int, dim: Int, topK: Int, eps: Float) throws {
        try use("moe_wsum_rms_norm")
        set(part, 0); set(scores, 1); set(weight, 2); set(raw, 3); set(out, 4)
        setParams(WSumNormParams(dim: Self.u(dim), topK: Self.u(topK), eps: eps), 5)
        groups(rows, threads: 256)
    }

    // ---- 7b. fast draft-only lm_head
    public func lmHeadRequant(srcWeight: BufferRef, srcScales: BufferRef, srcBiases: BufferRef, dstWeight: BufferRef,
                              dstScales: BufferRef, dstBiases: BufferRef, rows: Int, inDim: Int, bits: Int, iters: Int,
                              srcBits: Int = 8) throws {
        guard (bits == 1 || bits == 2 || bits == 4), srcBits == 8 || srcBits == 4 else {
            throw MetalError.unsupported("requant q\(srcBits) -> q\(bits)")
        }
        try use(srcBits == 4 ? "lm_head_requant_q4_lowbit" : "lm_head_requant_q8_lowbit")
        set(srcWeight, 0); set(srcScales, 1); set(srcBiases, 2); set(dstWeight, 3); set(dstScales, 4); set(dstBiases, 5)
        setParams(RequantParams(rows: Self.u(rows), inDim: Self.u(inDim), bits: Self.u(bits), iters: Self.u(iters)), 6)
        grid(rows * (inDim / 64), tg: 256)
    }

    /// Rows screened per shortlist threadgroup.
    public static func shortlistRowsPerTG(bits: Int, passes: Int) -> Int { passes * (bits <= 2 ? 16 : 8) }

    @discardableResult
    public func lmHeadShortlist(bits: Int, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                cand: BufferRef, inDim: Int, vocab: Int, passes: Int, cands: Int) throws -> Int {
        guard [1, 2, 4].contains(bits), (1...8).contains(cands) else { throw MetalError.unsupported("shortlist q\(bits) C=\(cands)") }
        let rows = Self.shortlistRowsPerTG(bits: bits, passes: passes)
        let nTg = (vocab + rows - 1) / rows
        try use("lm_head_shortlist_q\(bits)")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(cand, 4)
        setParams(ShortlistParams(inDim: Self.u(inDim), vocab: Self.u(vocab), passes: Self.u(passes), cands: Self.u(cands)), 5)
        groups(nTg, threads: 64)
        return nTg * cands
    }

    /// Exact 8-bit or 4-bit rescoring of `nCand` shortlisted rows -> stage-1 partials. Returns the partial count.
    @discardableResult
    public func lmHeadRescore(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef, cand: BufferRef,
                              partMax: BufferRef, partIdx: BufferRef, partSum: BufferRef, inDim: Int, nCand: Int,
                              perTG: Int, computeProb: Bool, bits: Int = 8, noise: DraftNoise? = nil) throws -> Int {
        guard bits == 8 || bits == 4 else { throw MetalError.unsupported("rescore q\(bits)") }
        let nTg = (nCand + perTG - 1) / perTG
        try use(bits == 4 ? "lm_head_rescore_q4" : "lm_head_rescore_q8")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(cand, 4); set(partMax, 5); set(partIdx, 6); set(partSum, 7)
        setParams(RescoreParams(inDim: inDim, nCand: nCand, perTG: perTG, computeProb: computeProb, noise: noise), 8)
        groups(nTg, threads: 64)
        return nTg
    }

    /// Multi-row (M = 1..8) AMX 1-bit or 2-bit shortlist screening (2 candidates per TG per row). Returns per-row candidate count.
    @discardableResult
    public func lmHeadShortlistSG(bits: Int, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                  cand: BufferRef, rows m: Int, inDim: Int, vocab: Int, passes: Int = 8,
                                  candStride: Int) throws -> Int {
        guard (bits == 1 || bits == 2), (1...8).contains(m), inDim % 64 == 0 else {
            throw MetalError.unsupported("shortlist_q\(bits)_sg M=\(m)")
        }
        let nTg = (vocab + 16 * passes - 1) / (16 * passes)
        try use(bits == 1 ? "lm_head_shortlist_q1_sg" : "lm_head_shortlist_q2_sg")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(cand, 4)
        setParams(ShortlistSGParams(inDim: Self.u(inDim), vocab: Self.u(vocab), rows: Self.u(m),
                                    passes: Self.u(passes), candStride: Self.u(candStride)), 5)
        groups(nTg, threads: 128)
        return nTg * 2
    }

    /// Multi-row (M = 1..8) AMX 2-bit shortlist screening (2 candidates per TG per row). Returns per-row candidate count.
    @discardableResult
    public func lmHeadShortlistQ2SG(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                    cand: BufferRef, rows m: Int, inDim: Int, vocab: Int, passes: Int = 8,
                                    candStride: Int) throws -> Int {
        try lmHeadShortlistSG(bits: 2, x: x, weight: weight, scales: scales, biases: biases,
                              cand: cand, rows: m, inDim: inDim, vocab: vocab, passes: passes, candStride: candStride)
    }

    /// Select the top `nSub` (even) energy-weighted g=64 groups of `x` on GPU (~3 us, zero CPU sync).
    public func selectTopGroups64(x: BufferRef, colEnergy: BufferRef, outGroups: BufferRef,
                                  rows m: Int, inDim: Int, nSub: Int) throws {
        try use("select_top_groups_64")
        set(x, 0); set(colEnergy, 1); set(outGroups, 2)
        setParams(SelectGroupsParams(inDim: Self.u(inDim), rows: Self.u(m), nSub: Self.u(nSub)), 3)
        groups(1, threads: 128)
    }

    /// Multi-row (M = 1..8) AMX 4-bit Sub-K lm_head shortlister over selected g=64 groups (0 MB extra weight RAM!).
    /// Each pass covers 16 vocab rows across 4 coalesced SGs (WK=4 -> 2.38 ms for 24/88 on 262K!).
    @discardableResult
    public func lmHeadShortlistQ4SubKSG(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                        groupIds: BufferRef, cand: BufferRef, rows m: Int, inDim: Int, vocab: Int,
                                        passes: Int = 16, nSubGroups: Int = 24, candStride: Int) throws -> Int {
        guard (1...8).contains(m), inDim % 64 == 0, nSubGroups >= 2, nSubGroups % 2 == 0 else {
            throw MetalError.unsupported("shortlist_q4_subk_sg M=\(m) nSub=\(nSubGroups)")
        }
        let nTg = (vocab + 16 * passes - 1) / (16 * passes)
        try use("lm_head_shortlist_q4_subk_sg")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(groupIds, 4); set(cand, 5)
        setParams(ShortlistSubKParams(inDim: Self.u(inDim), vocab: Self.u(vocab), rows: Self.u(m),
                                      passes: Self.u(passes), candStride: Self.u(candStride),
                                      nPairs: Self.u(nSubGroups / 2)), 6)
        groups(nTg, threads: 128)
        return nTg * 2
    }

    /// Multi-row exact official 4-bit rescoring of shortlisted + shared extra candidates -> stage-2 reduce partials.
    @discardableResult
    public func lmHeadRescoreQ4Multi(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                     cand: BufferRef, extraCand: BufferRef, partMax: BufferRef, partIdx: BufferRef,
                                     partSum: BufferRef, rows m: Int, inDim: Int, nCand: Int, nExtra: Int,
                                     candStride: Int, perTG: Int = 16) throws -> Int {
        let total = nCand + nExtra
        let nTg = max(1, (total + perTG - 1) / perTG)
        try use("lm_head_rescore_q4_multi")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(cand, 4); set(extraCand, 5)
        set(partMax, 6); set(partIdx, 7); set(partSum, 8)
        setParams(RescoreMultiParams(inDim: Self.u(inDim), nCand: Self.u(nCand), nExtra: Self.u(nExtra),
                                     candStride: Self.u(candStride), perTG: Self.u(perTG), nTg: Self.u(nTg)), 9)
        groups(nTg, m, threads: 64)
        return nTg
    }

    /// Exact official 4-bit logit evaluation for specific target token IDs (1 per verify row).
    public func lmHeadScoreTokensQ4(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                    tokenIds: BufferRef, outLogits: BufferRef, rows m: Int, inDim: Int) throws {
        guard m > 0 else { return }
        try use("lm_head_score_tokens_q4")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(tokenIds, 4); set(outLogits, 5)
        setParams(ScoreTokensParams(inDim: Self.u(inDim), rows: Self.u(m)), 6)
        groups(m, threads: 32)
    }

    // ---- 7c. Mathematically certified exact verify lm_head
    public func lmHeadColMeanQ8(srcWeight: BufferRef, srcScales: BufferRef, srcBiases: BufferRef,
                                muOut: BufferRef, rows: Int, inDim: Int) throws {
        precondition(inDim % 64 == 0 && rows > 0)
        try use("lm_head_col_mean_q8")
        set(srcWeight, 0); set(srcScales, 1); set(srcBiases, 2); set(muOut, 3)
        setParams(CertBuildParams(rows: Self.u(rows), inDim: Self.u(inDim), iters: 0, pad: 0), 4)
        groups(inDim / 64, threads: 64)
    }

    public func lmHeadRequantQ8CertQ4(srcWeight: BufferRef, srcScales: BufferRef, srcBiases: BufferRef, mu: BufferRef,
                                      dstWeight: BufferRef, dstScales: BufferRef, dstBiases: BufferRef,
                                      errEff: BufferRef, rows: Int, inDim: Int, iters: Int = 3) throws {
        precondition(inDim % 64 == 0 && rows > 0)
        try use("lm_head_requant_q8_cert_q4")
        set(srcWeight, 0); set(srcScales, 1); set(srcBiases, 2); set(mu, 3)
        set(dstWeight, 4); set(dstScales, 5); set(dstBiases, 6); set(errEff, 7)
        setParams(CertBuildParams(rows: Self.u(rows), inDim: Self.u(inDim), iters: Self.u(iters), pad: 0), 8)
        groups((rows + 1) / 2, threads: 64)
    }

    public func lmHeadNormsQ4Cert(srcWeight: BufferRef, srcScales: BufferRef, srcBiases: BufferRef,
                                  errEff: BufferRef, rows: Int, inDim: Int) throws {
        precondition(inDim % 64 == 0 && rows > 0)
        try use("lm_head_norms_q4_cert")
        set(srcWeight, 0); set(srcScales, 1); set(srcBiases, 2); set(errEff, 3)
        setParams(CertBuildParams(rows: Self.u(rows), inDim: Self.u(inDim), iters: 0, pad: 0), 4)
        groups((rows + 1) / 2, threads: 64)
    }

    public func lmHeadCertNorms(x: BufferRef, mu: BufferRef?, xNorm: BufferRef, muDot: BufferRef,
                                candCount: BufferRef, overflow: BufferRef, rows m: Int, inDim: Int,
                                muNorm: Float) throws {
        try use("lm_head_cert_norms")
        set(x, 0); set(mu ?? x, 1); set(xNorm, 2); set(muDot, 3); set(candCount, 4); set(overflow, 5)
        setParams(CertNormParams(inDim: Self.u(inDim), rows: Self.u(m), hasMean: mu != nil ? 1 : 0, muNorm: muNorm), 6)
        groups(m, threads: 256)
    }

    @discardableResult
    public func lmHeadCertPass1Q4SG(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                    errEff: BufferRef, xNorm: BufferRef, ubOut: BufferRef,
                                    tgMaxLb: BufferRef, tgBestLow: BufferRef, tgBestIdx: BufferRef,
                                    rows m: Int, inDim: Int, vocab: Int, passes: Int,
                                    slackScale: Float, slackAbs: Float) throws -> Int {
        guard (1...8).contains(m), inDim % 64 == 0 else {
            throw MetalError.unsupported("lm_head_cert_pass1_q4_sg M=\(m) inDim=\(inDim)")
        }
        let nTg = (vocab + 16 * passes - 1) / (16 * passes)
        try use("lm_head_cert_pass1_q4_sg")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(errEff, 4); set(xNorm, 5)
        set(ubOut, 6); set(tgMaxLb, 7); set(tgBestLow, 8); set(tgBestIdx, 9)
        setParams(CertPass1Params(inDim: Self.u(inDim), vocab: Self.u(vocab), rows: Self.u(m),
                                  passes: Self.u(passes), nTg: Self.u(nTg),
                                  slackScale: slackScale, slackAbs: slackAbs), 10)
        groups(nTg, threads: 128)
        return nTg
    }

    public func lmHeadCertPass1b(bits: Int, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                 tgMaxLb: BufferRef, tgBestLow: BufferRef, tgBestIdx: BufferRef,
                                 muDot: BufferRef, overflow: BufferRef, thresholdOut: BufferRef,
                                 rows m: Int, inDim: Int, nTg: Int) throws {
        guard bits == 8 || bits == 4 else { throw MetalError.unsupported("cert pass1b q\(bits)") }
        try use(bits == 8 ? "lm_head_cert_pass1b_q8" : "lm_head_cert_pass1b_q4")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3)
        set(tgMaxLb, 4); set(tgBestLow, 5); set(tgBestIdx, 6); set(muDot, 7); set(overflow, 8); set(thresholdOut, 9)
        setParams(CertPass1bParams(inDim: Self.u(inDim), nTg: Self.u(nTg)), 10)
        groups(m, threads: 256)
    }

    public func lmHeadCertFilter(ubOut: BufferRef, threshold: BufferRef, cand: BufferRef,
                                 candCount: BufferRef, overflow: BufferRef,
                                 rows m: Int, vocab: Int, maxCands: Int, margin: Float = 0) throws {
        try use("lm_head_cert_filter")
        set(ubOut, 0); set(threshold, 1); set(cand, 2); set(candCount, 3); set(overflow, 4)
        setParams(CertFilterParams(vocab: Self.u(vocab), maxCands: Self.u(maxCands), margin: margin), 5)
        groups((vocab + 2047) / 2048, m, threads: 256)
    }

    public func lmHeadCertRescore(bits: Int, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                  cand: BufferRef, candCount: BufferRef, overflow: BufferRef,
                                  partMax: BufferRef, partIdx: BufferRef, partSum: BufferRef,
                                  rows m: Int, inDim: Int, vocab: Int, maxCands: Int, nParts: Int = 256) throws {
        guard bits == 8 || bits == 4 else { throw MetalError.unsupported("cert rescore q\(bits)") }
        try use(bits == 8 ? "lm_head_cert_rescore_q8" : "lm_head_cert_rescore_q4")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3)
        set(cand, 4); set(candCount, 5); set(overflow, 6)
        set(partMax, 7); set(partIdx, 8); set(partSum, 9)
        setParams(CertRescoreParams(inDim: Self.u(inDim), vocab: Self.u(vocab),
                                    maxCands: Self.u(maxCands), nTg: Self.u(nParts)), 10)
        groups(nParts, m, threads: 64)
    }

    /// Exact logits of the `lmHeadCertFilter` survivors, written next to their ids.
    public func lmHeadCertScore(bits: Int, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                cand: BufferRef, candCount: BufferRef, overflow: BufferRef, logits: BufferRef,
                                rows m: Int, inDim: Int, vocab: Int, maxCands: Int, nParts: Int = 256) throws {
        guard bits == 8 || bits == 4 else { throw MetalError.unsupported("cert score q\(bits)") }
        try use(bits == 8 ? "lm_head_cert_score_q8" : "lm_head_cert_score_q4")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3)
        set(cand, 4); set(candCount, 5); set(overflow, 6); set(logits, 7)
        setParams(CertRescoreParams(inDim: Self.u(inDim), vocab: Self.u(vocab),
                                    maxCands: Self.u(maxCands), nTg: Self.u(nParts)), 8)
        groups(nParts, m, threads: 64)
    }

    // ---- 6. dense projections
    static func mSuffix(_ m: Int) -> String { m == 1 ? "" : "_m\(m)" }

    /// Requantize a 4-bit affine matrix (`inDim % 64 == 0`) to 3-bit bit-plane (2+1) g64 on the GPU.
    public func denseRequantQ4ToQ3(srcWeight: BufferRef, srcScales: BufferRef, srcBiases: BufferRef,
                                   dstWeight: BufferRef, dstScales: BufferRef, dstBiases: BufferRef,
                                   rows: Int, inDim: Int, iters: Int = 3) throws {
        precondition(inDim % 64 == 0)
        try use("dense_requant_q4_q3")
        set(srcWeight, 0); set(srcScales, 1); set(srcBiases, 2); set(dstWeight, 3); set(dstScales, 4); set(dstBiases, 5)
        setParams(RequantParams(rows: Self.u(rows), inDim: Self.u(inDim), bits: 3, iters: Self.u(iters)), 6)
        grid(rows * (inDim / 64), tg: 256)
    }

    public func affineQMV(bits: Int, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                          out: BufferRef, rows m: Int, inDim: Int, outDim: Int, xStride: Int? = nil,
                          outStride: Int? = nil, accumulate: Bool = false, fast: Bool = false,
                          halfQ4: Bool = false) throws {
        guard [2, 3, 4, 6, 8].contains(bits), (1...(bits <= 3 ? 4 : 8)).contains(m) else {
            throw MetalError.unsupported("affine qmv bits=\(bits) M=\(m)")
        }
        let name: String
        if bits == 2 {
            name = "affine_qmv_q2h\(Self.mSuffix(m))"
        } else if bits == 3 {
            name = "affine_qmv_q3h\(Self.mSuffix(m))"
        } else if halfQ4 && bits == 4 && m <= 6 {
            name = "affine_qmv_q4h\(Self.mSuffix(m))"
        } else if fast && bits == 4 {
            name = "affine_qmv_q4f\(Self.mSuffix(m))"
        } else if fast && bits == 8 && m > 1 {
            name = "affine_qmv_q8f_m\(m)"
        } else {
            name = "affine_qmv_q\(bits)\(Self.mSuffix(m))"
        }
        try use(name)
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(out, 4)
        setParams(QMVParams(inDim: Self.u(inDim), outDim: Self.u(outDim), xStride: Self.u(xStride ?? inDim),
                            outStride: Self.u(outStride ?? outDim), accumulate: accumulate ? 1 : 0), 5)
        groups(bits <= 3 ? (outDim + 3) / 4 : (outDim + 7) / 8, threads: 64)
    }

    /// Metal 3 transposed-fragment qmv_mma FP16->FP32 AMX Q4 GEMM (BM=8, BN=16, BK=128, WK=4) for M >= 1.
    public func affineQMMQ4M8(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                              out: BufferRef, rows m: Int, inDim: Int, outDim: Int, xStride: Int? = nil,
                              outStride: Int? = nil, accumulate: Bool = false, fp32: Bool = false) throws {
        precondition(inDim % 64 == 0 && m > 0)
        try use(fp32 ? "affine_qmm_q4_m8_f32_sg" : "affine_qmm_q4_m8_sg")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(out, 4)
        setParams(QMMParams(inDim: Self.u(inDim), outDim: Self.u(outDim), rows: Self.u(m),
                            xStride: Self.u(xStride ?? inDim), outStride: Self.u(outStride ?? outDim),
                            accumulate: accumulate ? 1 : 0), 5)
        groups((outDim + 15) / 16, (m + 7) / 8, threads: 128)
    }

    /// Metal 3 transposed-fragment pure IEEE FP32 AMX Q8 GEMM (BM=8, BN=16, BK=128, WK=4) for M=3..23.
    public func affineQMMQ8M8F32(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                 out: BufferRef, rows m: Int, inDim: Int, outDim: Int, xStride: Int? = nil,
                                 outStride: Int? = nil, accumulate: Bool = false) throws {
        precondition(inDim % 64 == 0 && m > 0)
        try use("affine_qmm_q8_m8_f32_sg")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(out, 4)
        setParams(QMMParams(inDim: Self.u(inDim), outDim: Self.u(outDim), rows: Self.u(m),
                            xStride: Self.u(xStride ?? inDim), outStride: Self.u(outStride ?? outDim),
                            accumulate: accumulate ? 1 : 0), 5)
        groups((outDim + 15) / 16, (m + 7) / 8, threads: 128)
    }

    /// Metal 3 transposed-fragment qmv_mma FP16->FP32 AMX BF16 GEMM (BM=8, BN=16, BK=128, WK=4) for M=4..15.
    public func denseQMMBF16M8(x: BufferRef, weight: BufferRef, out: BufferRef, rows m: Int, inDim: Int, outDim: Int,
                               xStride: Int? = nil, outStride: Int? = nil, accumulate: Bool = false) throws {
        precondition(inDim % 32 == 0 && m > 0)
        try use("dense_qmm_bf16_m8_sg")
        set(x, 0); set(weight, 1); set(out, 2)
        setParams(QMMParams(inDim: Self.u(inDim), outDim: Self.u(outDim), rows: Self.u(m),
                            xStride: Self.u(xStride ?? inDim), outStride: Self.u(outStride ?? outDim),
                            accumulate: accumulate ? 1 : 0), 3)
        groups((outDim + 15) / 16, (m + 7) / 8, threads: 128)
    }

    public func denseBF16(x: BufferRef, weight: BufferRef, out: BufferRef, rows m: Int, inDim: Int, outDim: Int,
                          xStride: Int? = nil, outStride: Int? = nil, accumulate: Bool = false,
                          halfMath: Bool = false) throws {
        guard (1...8).contains(m) else { throw MetalError.unsupported("dense bf16 M=\(m)") }
        let name = (halfMath && m <= 6) ? "dense_matvec_bf16h\(Self.mSuffix(m))" : "dense_matvec_bf16\(Self.mSuffix(m))"
        try use(name)
        set(x, 0); set(weight, 1); set(out, 2)
        setParams(QMVParams(inDim: Self.u(inDim), outDim: Self.u(outDim), xStride: Self.u(xStride ?? inDim),
                            outStride: Self.u(outStride ?? outDim), accumulate: accumulate ? 1 : 0), 3)
        groups((outDim + 7) / 8, threads: 64)
    }

    /// Metal 3 `simdgroup_matrix` tiled prefill GEMM (BM=32, BN=64, BK=32) for Q8/Q4 affine weights.
    public func affineQMM(bits: Int, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                          out: BufferRef, rows m: Int, inDim: Int, outDim: Int, xStride: Int? = nil,
                          outStride: Int? = nil, accumulate: Bool = false) throws {
        guard bits == 8 || bits == 4, inDim % 64 == 0, m > 0 else {
            throw MetalError.unsupported("affine qmm bits=\(bits) inDim=\(inDim) M=\(m)")
        }
        try use("affine_qmm_q\(bits)_sg")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(out, 4)
        setParams(QMMParams(inDim: Self.u(inDim), outDim: Self.u(outDim), rows: Self.u(m),
                            xStride: Self.u(xStride ?? inDim), outStride: Self.u(outStride ?? outDim),
                            accumulate: accumulate ? 1 : 0), 5)
        groups((outDim + 63) / 64, (m + 31) / 32, threads: 128)
    }

    /// Metal 3 `simdgroup_matrix` tiled prefill GEMM (BM=32, BN=32, BK=32) for BF16 dense weights.
    public func denseQMMBF16(x: BufferRef, weight: BufferRef, out: BufferRef, rows m: Int, inDim: Int, outDim: Int,
                             xStride: Int? = nil, outStride: Int? = nil, accumulate: Bool = false) throws {
        guard inDim % 32 == 0, m > 0 else {
            throw MetalError.unsupported("dense bf16 qmm inDim=\(inDim) M=\(m)")
        }
        try use("dense_qmm_bf16_sg")
        set(x, 0); set(weight, 1); set(out, 2)
        setParams(QMMParams(inDim: Self.u(inDim), outDim: Self.u(outDim), rows: Self.u(m),
                            xStride: Self.u(xStride ?? inDim), outStride: Self.u(outStride ?? outDim),
                            accumulate: accumulate ? 1 : 0), 3)
        groups((outDim + 31) / 32, (m + 31) / 32, threads: 128)
    }

    public func embedAffine(tokens: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef, out: BufferRef,
                            nTokens: Int, dim: Int, bits: Int, groupSize: Int) throws {
        try use("embed_affine")
        set(tokens, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(out, 4)
        setParams(EmbedParams(nTokens: Self.u(nTokens), dim: Self.u(dim), bits: Self.u(bits),
                              rowU32: Self.u(dim * bits / 32), nGrp: Self.u(dim / groupSize),
                              groupSize: Self.u(groupSize)), 5)
        grid(dim, nTokens, tg: 256)
    }

    public func embedBF16(tokens: BufferRef, weight: BufferRef, out: BufferRef, nTokens: Int, dim: Int) throws {
        try use("embed_bf16")
        set(tokens, 0); set(weight, 1); set(out, 2)
        setParams(EmbedDenseParams(nTokens: Self.u(nTokens), dim: Self.u(dim)), 3)
        grid(dim, nTokens, tg: 256)
    }

    // ---- 7. lm_head
    /// Rows covered by one stage-1 threadgroup pass.
    public static func lmHeadRowsPerPass(bits: Int, m: Int) -> Int {
        if m == 1 { return bits == 4 ? 8 : 4 }
        return bits == 4 ? 8 : 4
    }

    /// Number of stage-1 partials (threadgroups) for a given vocab.
    public static func lmHeadPartitions(vocab: Int, bits: Int, m: Int, passes: Int) -> Int {
        let rows = lmHeadRowsPerPass(bits: bits, m: m) * passes
        return (vocab + rows - 1) / rows
    }

    /// Fast multi-row q8 stage 1 (4 rows / SIMD group): M in {2, 3, 4, 6, 8}. Returns the partial count.
    public static let fastLMHeadRows: Set<Int> = [2, 3, 4, 6, 8]
    public func lmHeadStage1FastQ8(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                   partMax: BufferRef, partIdx: BufferRef, partSum: BufferRef, rows m: Int, inDim: Int,
                                   vocab: Int, passes: Int, computeProb: Bool) throws -> Int {
        guard Self.fastLMHeadRows.contains(m) else { throw MetalError.unsupported("fast lm_head M=\(m)") }
        let nTg = (vocab + 16 * passes - 1) / (16 * passes)
        try use("lm_head_stage1_q8r4_m\(m)")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(partMax, 4); set(partIdx, 5); set(partSum, 6)
        setParams(LMHeadParams(inDim: Self.u(inDim), vocab: Self.u(vocab), passes: Self.u(passes),
                               computeProb: computeProb ? 1 : 0, nTg: Self.u(nTg)), 7)
        groups(nTg, threads: 128)
        return nTg
    }

    /// Fast multi-row q4 stage 1 (4 rows / SIMD group): M in 2...8 (FP32 exact, or FP16-dot for M=2..6).
    public func lmHeadStage1FastQ4(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                   partMax: BufferRef, partIdx: BufferRef, partSum: BufferRef, rows m: Int, inDim: Int,
                                   vocab: Int, passes: Int, computeProb: Bool, halfMath: Bool = false) throws -> Int {
        guard (2...8).contains(m) else { throw MetalError.unsupported("fast lm_head q4 M=\(m)") }
        let nTg = (vocab + 16 * passes - 1) / (16 * passes)
        let name = (halfMath && m <= 6) ? "lm_head_stage1_q4r4h_m\(m)" : "lm_head_stage1_q4r4_m\(m)"
        try use(name)
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(partMax, 4); set(partIdx, 5); set(partSum, 6)
        setParams(LMHeadParams(inDim: Self.u(inDim), vocab: Self.u(vocab), passes: Self.u(passes),
                               computeProb: computeProb ? 1 : 0, nTg: Self.u(nTg)), 7)
        groups(nTg, threads: 128)
        return nTg
    }

    /// Metal 3 transposed-fragment qmv_mma FP32 AMX lm_head stage-1 argmax for Q4 (M = 1..8, BN=16, WK=4, BK=128).
    public func lmHeadStage1Q4SG(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                 partMax: BufferRef, partIdx: BufferRef, partSum: BufferRef, rows m: Int, inDim: Int,
                                 vocab: Int, passes: Int = 16) throws -> Int {
        guard (1...8).contains(m), inDim % 64 == 0 else { throw MetalError.unsupported("lm_head_q4_sg M=\(m) inDim=\(inDim)") }
        let nTg = (vocab + 16 * passes - 1) / (16 * passes)
        try use("lm_head_stage1_q4_sg")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(partMax, 4); set(partIdx, 5); set(partSum, 6)
        setParams(LMHeadSGParams(inDim: Self.u(inDim), vocab: Self.u(vocab), rows: Self.u(m),
                                 passes: Self.u(passes), nTg: Self.u(nTg)), 7)
        groups(nTg, threads: 128)
        return nTg
    }

    public func lmHeadStage1(bits: Int, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                             partMax: BufferRef, partIdx: BufferRef, partSum: BufferRef, rows m: Int, inDim: Int,
                             vocab: Int, passes: Int, computeProb: Bool) throws -> Int {
        guard [4, 6, 8].contains(bits), (1...(bits == 8 ? 8 : 4)).contains(m) else {
            throw MetalError.unsupported("lm_head bits=\(bits) M=\(m)")
        }
        let nTg = Self.lmHeadPartitions(vocab: vocab, bits: bits, m: m, passes: passes)
        try use("lm_head_stage1_q\(bits)\(Self.mSuffix(m))")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(partMax, 4); set(partIdx, 5); set(partSum, 6)
        setParams(LMHeadParams(inDim: Self.u(inDim), vocab: Self.u(vocab), passes: Self.u(passes),
                               computeProb: computeProb ? 1 : 0, nTg: Self.u(nTg)), 7)
        groups(nTg, threads: m == 1 ? 64 : 128)
        return nTg
    }

    /// Stage 1 for a BF16 head, M in 1...4. Returns the partial count.
    public func lmHeadStage1BF16(x: BufferRef, weight: BufferRef, partMax: BufferRef, partIdx: BufferRef, partSum: BufferRef,
                                 rows m: Int, inDim: Int, vocab: Int, passes: Int, computeProb: Bool) throws -> Int {
        guard (1...4).contains(m), inDim % 8 == 0 else { throw MetalError.unsupported("BF16 lm_head M=\(m) inDim=\(inDim)") }
        let nTg = (vocab + 16 * passes - 1) / (16 * passes)
        try use("lm_head_stage1_bf16\(Self.mSuffix(m))")
        set(x, 0); set(weight, 1); set(partMax, 2); set(partIdx, 3); set(partSum, 4)
        setParams(LMHeadParams(inDim: Self.u(inDim), vocab: Self.u(vocab), passes: Self.u(passes),
                               computeProb: computeProb ? 1 : 0, nTg: Self.u(nTg)), 5)
        groups(nTg, threads: 128)
        return nTg
    }

    /// Exact 4-bit or 8-bit rescoring emitting top-2 distinct candidates per TG (for 2-branch tree MTP). Returns partial count (`2 * nTg`).
    @discardableResult
    public func lmHeadRescoreTop2(bits: Int, x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef,
                                  cand: BufferRef, partMax: BufferRef, partIdx: BufferRef, inDim: Int, nCand: Int,
                                  perTG: Int = 16, noise: DraftNoise? = nil) throws -> Int {
        guard bits == 4 || bits == 8 else { throw MetalError.unsupported("rescore_top2 q\(bits)") }
        let nTg = max(1, (nCand + perTG - 1) / perTG)
        try use(bits == 8 ? "lm_head_rescore_q8_top2" : "lm_head_rescore_q4_top2")
        set(x, 0); set(weight, 1); set(scales, 2); set(biases, 3); set(cand, 4); set(partMax, 5); set(partIdx, 6)
        setParams(RescoreParams(inDim: inDim, nCand: nCand, perTG: perTG, computeProb: false, noise: noise), 7)
        groups(nTg, threads: 64)
        return nTg * 2
    }

    /// Exact 4-bit rescoring emitting top-2 distinct candidates per TG (for 2-branch tree MTP). Returns partial count (`2 * nTg`).
    @discardableResult
    public func lmHeadRescoreQ4Top2(x: BufferRef, weight: BufferRef, scales: BufferRef, biases: BufferRef, cand: BufferRef,
                                    partMax: BufferRef, partIdx: BufferRef, inDim: Int, nCand: Int, perTG: Int = 16) throws -> Int {
        try lmHeadRescoreTop2(bits: 4, x: x, weight: weight, scales: scales, biases: biases, cand: cand,
                              partMax: partMax, partIdx: partIdx, inDim: inDim, nCand: nCand, perTG: perTG)
    }

    public func lmHeadStage2(partMax: BufferRef, partIdx: BufferRef, partSum: BufferRef, outIdx: BufferRef,
                             outProb: BufferRef, rows m: Int, nParts: Int, computeProb: Bool) throws {
        try use("lm_head_stage2_reduce")
        set(partMax, 0); set(partIdx, 1); set(partSum, 2); set(outIdx, 3); set(outProb, 4)
        setParams(LMReduceParams(nParts: Self.u(nParts), computeProb: computeProb ? 1 : 0), 5)
        groups(1, m, threads: 256)
    }

    /// Single-row stage-2 top-2 reduction: writes global #1 to `outIdx[0]` and distinct #2 to `outIdx[1]`.
    public func lmHeadStage2Top2(partMax: BufferRef, partIdx: BufferRef, outIdx: BufferRef, nParts: Int) throws {
        try use("lm_head_stage2_top2")
        set(partMax, 0); set(partIdx, 1); set(outIdx, 2)
        setParams(LMReduceParams(nParts: Self.u(nParts), computeProb: 0), 3)
        groups(1, 1, threads: 256)
    }

    // ---- 8. GDP
    public func gdpConv1dSiLU(convState: BufferRef, x: BufferRef, weight: BufferRef, out: BufferRef, channels: Int,
                              seqLen: Int, kernelSize: Int, xStride: Int, outStride: Int, treeSplit: Int = 0,
                              flags: UInt32 = 0, rbKeep: Int = 0, rbBranch: Int = 1,
                              convBackup: BufferRef? = nil, convInSave: BufferRef? = nil) throws {
        precondition(channels % 4 == 0 && kernelSize <= 8)
        try use("gdp_conv1d_silu")
        set(convState, 0); set(x, 1); set(weight, 2); set(out, 3)
        setParams(ConvParams(channels: Self.u(channels), seqLen: Self.u(seqLen), kernelSize: Self.u(kernelSize),
                             xStride: Self.u(xStride), outStride: Self.u(outStride), treeSplit: Self.u(treeSplit),
                             flags: flags, rbKeep: Self.u(rbKeep), rbBranch: Self.u(rbBranch)), 4)
        set(convBackup ?? convState, 5)
        set(convInSave ?? convState, 6)
        grid(channels / 4, tg: 64)
    }

    public func gdpRecurrence(qkv: BufferRef, decayBeta: BufferRef, aLog: BufferRef, dtBias: BufferRef,
                              state: BufferRef, y: BufferRef, history: BufferRef?, params p: GDPParams,
                              dk: Int, prevQKV: BufferRef? = nil, prevDB: BufferRef? = nil) throws {
        let name: String
        switch dk {
        case 128: name = "gdp_householder3_t1"
        case 64: name = "gdp_householder3_t1_dk64"
        case 32: name = "gdp_householder3_t1_dk32"
        default: throw MetalError.unsupported("GDP key dim \(dk)")
        }
        try use(name)
        set(qkv, 0); set(decayBeta, 1); set(aLog, 2); set(dtBias, 3); set(state, 4); set(y, 5)
        set(history ?? y, 6)
        setParams(p, 7)
        set(prevQKV ?? qkv, 8)
        set(prevDB ?? decayBeta, 9)
        groups((Int(p.dv) + 3) / 4, Int(p.nHeads), threads: 32)
    }

    // ---- 9. attention
    public func mqaSDPA(q: BufferRef, keys: BufferRef, values: BufferRef, selected: BufferRef?, out: BufferRef,
                        params p: SDPAParams) throws {
        precondition(p.headDim % 32 == 0 && p.headDim <= 256)
        try use("mqa_sparse_sdpa")
        set(q, 0); set(keys, 1); set(values, 2); set(selected ?? q, 3); set(out, 4)
        setParams(p, 5)
        groups(Int(p.nHeads), Int(p.qLen), threads: 256)
    }

    /// Metal 3 `simdgroup_matrix` gather-in-place MQA attention (16 heads/TG, D=256, sparse + dense).
    public func mqaSDPASimdgroup(q: BufferRef, keys: BufferRef, values: BufferRef, selected: BufferRef?, out: BufferRef,
                                 params p: SDPAParams) throws {
        precondition(p.nHeads % 16 == 0 && p.headDim == 256)
        try use("mqa_sparse_sdpa_sg")
        set(q, 0); set(keys, 1); set(values, 2); set(selected ?? q, 3); set(out, 4)
        setParams(p, 5)
        groups(Int(p.qLen), Int(p.nHeads) / 16, threads: 128)
    }

    /// Split-K multi-head Metal 3 `simdgroup_matrix` MQA attention (16 heads/TG, D=256, T=1..3 -> 16x less KV DRAM traffic!).
    public func mqaSDPASimdgroupSplitK(q: BufferRef, keys: BufferRef, values: BufferRef, selected: BufferRef?,
                                       partO: BufferRef, partM: BufferRef, partL: BufferRef, out: BufferRef,
                                       params p: SDPAParams, nSplits: Int) throws {
        precondition(p.nHeads % 16 == 0 && p.headDim == 256 && nSplits >= 1)
        let sp = SDPASplitParams(p, nSplits: Self.u(nSplits))
        try use("mqa_sparse_sdpa_sg_splitk")
        set(q, 0); set(keys, 1); set(values, 2); set(selected ?? q, 3)
        set(partO, 4); set(partM, 5); set(partL, 6)
        setParams(sp, 7)
        groups(Int(p.qLen), Int(p.nHeads) / 16, nSplits, threads: 128)

        try use("mqa_sdpa_splitk_reduce")
        set(partO, 0); set(partM, 1); set(partL, 2); set(out, 3)
        setParams(sp, 4)
        groups(Int(p.nHeads), Int(p.qLen), threads: 256)
    }

    /// Zero-sync exact GPU DSA indexer Top-K (3-pass 11/11/10-bit radix select + ascending compaction, lowest-index ties).
    public func indexerTopKRadix(scores: BufferRef, outSel: BufferRef, rows: Int, kvLen: Int, topK: Int) throws {
        precondition(rows > 0 && topK > 0)
        try use("indexer_topk_radix")
        set(scores, 0); set(outSel, 1)
        setParams(IndexerTopKParams(rows: Self.u(rows), kvLen: Self.u(kvLen), topK: Self.u(topK)), 2)
        groups(rows, threads: 512)
    }

    public func indexerScores(q: BufferRef, keys: BufferRef, weights: BufferRef, out: BufferRef,
                              params p: IndexerParams) throws {
        try use("indexer_scores")
        set(q, 0); set(keys, 1); set(weights, 2); set(out, 3)
        setParams(p, 4)
        grid(Int(p.kvLen), Int(p.qLen), tg: 256)
    }

    /// Coalesced SIMDgroup DSA indexer for small `q_len` (1...7, D=128, any H >= 1).
    public func indexerScoresSmallT(q: BufferRef, keys: BufferRef, weights: BufferRef, out: BufferRef,
                                    params p: IndexerParams) throws {
        precondition(p.nHeads >= 1 && p.headDim == 128 && p.qLen >= 1 && p.qLen < 8
                     && p.kvStride % 4 == 0 && p.qStride % 4 == 0)
        try use("indexer_scores_small_t")
        set(q, 0); set(keys, 1); set(weights, 2); set(out, 3)
        setParams(p, 4)
        groups((Int(p.kvLen) + 31) / 32, threads: 128)
    }

    /// Metal 3 `simdgroup_matrix` tiled DSA indexer (any H >= 1, D=128, BM=32, BN=32).
    public func indexerScoresTiled(q: BufferRef, keys: BufferRef, weights: BufferRef, out: BufferRef,
                                   params p: IndexerParams) throws {
        precondition(p.nHeads >= 1 && p.headDim == 128)
        try use("indexer_scores_tiled")
        set(q, 0); set(keys, 1); set(weights, 2); set(out, 3)
        setParams(p, 4)
        groups((Int(p.kvLen) + 31) / 32, (Int(p.qLen) + 31) / 32, threads: 128)
    }

    // ---- 12. Walsh-Hadamard 2-bit oQh2 MoE
    /// In-place safe signed block-256 Walsh-Hadamard transform (`x == out` supported).
    /// Pass `scores` (length `rows`) to skip zero-score MoE slots early under dynamic top-p,
    /// `indices` (length `rows`) to skip negative-slot inactive rows during wave-batched prefill,
    /// and `halfIO: true` for FP16-aliased `moeH` under `fastHalfMath`.
    public func oqhHadamard256(x: BufferRef, signs: BufferRef, out: BufferRef, rows: Int, dim: Int,
                               scores: BufferRef? = nil, indices: BufferRef? = nil, halfIO: Bool = false) throws {
        precondition(dim % 256 == 0 && rows > 0)
        try use(halfIO ? "oqh_hadamard_256_h" : "oqh_hadamard_256")
        set(x, 0); set(signs, 1); set(out, 2)
        let flags: UInt32 = (scores != nil ? 1 : 0) | (indices != nil ? 2 : 0)
        setParams(OqhHadamardParams(rows: Self.u(rows), dim: Self.u(dim), hasScores: flags), 3)
        set(scores ?? out, 4)
        set(indices ?? out, 5)
        let nBlk = dim / 256
        groups((nBlk + 3) / 4, rows, threads: 128)
    }

    public func zeroF32(out: BufferRef, count: Int) throws {
        guard count > 0 else { return }
        try use("zero_f32")
        set(out, 0)
        setParams(EltwiseParams(count: Self.u(count), scalar: 0), 1)
        grid((count + 3) / 4, tg: 256)
    }

    public func oqh2W1Fast(x: BufferRef, weight: BufferRef, rscale: BufferRef, rowIdx: BufferRef?,
                           indices: BufferRef, scores: BufferRef, out: BufferRef, inDim: Int, outDim: Int,
                           packedRows: Int, topK: Int, nTok: Int, limit: Float, wStride: Int, rsStride: Int,
                           idxStride: Int, table: MoEGroupTable?,
                           hotSlots: Int? = nil, coldWeight: BufferRef? = nil, coldRscale: BufferRef? = nil,
                           coldRowIdx: BufferRef? = nil, coldWStride: Int = 0, coldRSStride: Int = 0,
                           coldIdxStride: Int = 0, halfMath: Bool = false, halfH: Bool = false) throws {
        precondition(inDim % 16 == 0)
        precondition(!halfH || halfMath, "halfH requires halfMath")
        let grouped = table != nil
        let pruned = rowIdx != nil
        let useMC4 = halfMath && grouped && nTok >= 3
        let useF32SG = !halfMath && grouped && nTok >= 4 && inDim % 128 == 0
        try use(useMC4 ? "oqh2_w1_fast_h_mc4" : (halfMath ? "oqh2_w1_fast_h" : (useF32SG ? "oqh2_w1_fast_f32_sg" : "oqh2_w1_fast")))
        set(x, 0); set(weight, 1); set(rscale, 2); set(rowIdx ?? rscale, 3)
        set(indices, 4); set(scores, 5); set(out, 6)
        setParams(OqhMoEParams(inDim: Self.u(inDim), outDim: Self.u(outDim), packedRows: Self.u(packedRows),
                               topK: Self.u(topK), nSlots: Self.u(nTok * topK), limit: limit,
                               wStride: Self.u(wStride), rsStride: Self.u(rsStride), idxStride: Self.u(idxStride),
                               nTok: Self.u(nTok), grouped: grouped ? 1 : 0, pruned: pruned ? 1 : 0,
                               hotSlots: hotSlots.map(Self.u) ?? 0xFFFF_FFFF,
                               coldWStride: Self.u(coldWStride), coldRSStride: Self.u(coldRSStride),
                               coldIdxStride: Self.u(coldIdxStride), halfH: halfH ? 1 : 0), 7)
        let t = table ?? MoEGroupTable(header: indices, expert: indices, count: indices, members: indices)
        set(t.header, 8); set(t.expert, 9); set(t.count, 10); set(t.members, 11)
        set(coldWeight ?? weight, 12); set(coldRscale ?? rscale, 13); set(coldRowIdx ?? rowIdx ?? rscale, 14)
        groups((halfMath || useF32SG) ? (packedRows + 15) / 16 : (packedRows + 63) / 64, nTok * topK, threads: 128)
    }

    public func oqh2W2Fast(h: BufferRef, weight: BufferRef, rscale: BufferRef, indices: BufferRef,
                           scores: BufferRef, part: BufferRef, inDim: Int, outDim: Int, topK: Int, nTok: Int,
                           wStride: Int, rsStride: Int, table: MoEGroupTable?,
                           hotSlots: Int? = nil, coldWeight: BufferRef? = nil, coldRscale: BufferRef? = nil,
                           coldWStride: Int = 0, coldRSStride: Int = 0, halfMath: Bool = false,
                           halfH: Bool = false) throws {
        precondition(inDim % 16 == 0)
        precondition(!halfH || halfMath, "halfH requires halfMath")
        let grouped = table != nil
        let useMC4 = halfMath && grouped && nTok >= 3
        let useF32SG = !halfMath && grouped && nTok >= 3 && inDim % 128 == 0
        try use(useMC4 ? "oqh2_w2_fast_h_mc4" : (halfMath ? "oqh2_w2_fast_h" : (useF32SG ? "oqh2_w2_fast_f32_sg" : "oqh2_w2_fast")))
        set(h, 0); set(weight, 1); set(rscale, 2); set(indices, 3); set(scores, 4); set(part, 5)
        setParams(OqhMoEParams(inDim: Self.u(inDim), outDim: Self.u(outDim), packedRows: Self.u(outDim),
                               topK: Self.u(topK), nSlots: Self.u(nTok * topK), limit: 0,
                               wStride: Self.u(wStride), rsStride: Self.u(rsStride), idxStride: 0,
                               nTok: Self.u(nTok), grouped: grouped ? 1 : 0, pruned: 0,
                               hotSlots: hotSlots.map(Self.u) ?? 0xFFFF_FFFF,
                               coldWStride: Self.u(coldWStride), coldRSStride: Self.u(coldRSStride),
                               halfH: halfH ? 1 : 0), 6)
        let t = table ?? MoEGroupTable(header: indices, expert: indices, count: indices, members: indices)
        set(t.header, 7); set(t.expert, 8); set(t.count, 9); set(t.members, 10)
        set(coldWeight ?? weight, 11); set(coldRscale ?? rscale, 12)
        groups((outDim + 15) / 16, nTok * topK, threads: 128)
    }

    /// W1 (+ clamped ReLU2) or W2 (per-slot partial dots) for every tile of `table`. Same results as `oqh2W1Fast` /
    /// `oqh2W2Fast`, up to the order of the additions. `rows`: rows stored per expert, fewer than `outDim` if pruned.
    public func oqh2Tiles(w1: Bool, x: BufferRef, weight: BufferRef, rscale: BufferRef, rowIdx: BufferRef?, out: BufferRef,
                          inDim: Int, outDim: Int, rows: Int, topK: Int, limit: Float, wStride: Int, rsStride: Int,
                          idxStride: Int, hotSlots: Int? = nil, coldWeight: BufferRef? = nil, coldRscale: BufferRef? = nil,
                          coldRowIdx: BufferRef? = nil, coldWStride: Int = 0, coldRSStride: Int = 0, coldIdxStride: Int = 0,
                          table: MoETileTable) throws {
        precondition(inDim % 128 == 0)
        try use(w1 ? "oqh2_w1_tiles" : "oqh2_w2_tiles")
        set(x, 0); set(weight, 1); set(rscale, 2); set(rowIdx ?? rscale, 3); set(table.tiles, 4); set(table.slots, 5); set(out, 6)
        setParams(OqhMoEParams(inDim: Self.u(inDim), outDim: Self.u(outDim), packedRows: Self.u(rows), topK: Self.u(topK),
                               nSlots: 0, limit: limit, wStride: Self.u(wStride), rsStride: Self.u(rsStride),
                               idxStride: Self.u(idxStride), nTok: 0, grouped: 1, pruned: rowIdx != nil ? 1 : 0,
                               hotSlots: hotSlots.map(Self.u) ?? 0xFFFF_FFFF, coldWStride: Self.u(coldWStride),
                               coldRSStride: Self.u(coldRSStride), coldIdxStride: Self.u(coldIdxStride), halfH: 0), 7)
        set(coldWeight ?? weight, 8); set(coldRscale ?? rscale, 9); set(coldRowIdx ?? rowIdx ?? rscale, 10)
        encoder.dispatchThreadgroups(indirectBuffer: table.args.buffer, indirectBufferOffset: table.args.offset + (w1 ? 0 : 16),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    // ---- 13. Pixtral Vision & Multimodal Projector

    public func visionRoPE2D(q: BufferRef, k: BufferRef, cosTab: BufferRef, sinTab: BufferRef,
                             seqLen: Int, nHeads: Int, headDim: Int) throws {
        precondition(headDim % 2 == 0)
        try use("vision_rope_2d")
        set(q, 0); set(k, 1); set(cosTab, 2); set(sinTab, 3)
        setParams(VisionRoPEParams(seqLen: Self.u(seqLen), nHeads: Self.u(nHeads), headDim: Self.u(headDim)), 4)
        let half = headDim / 2
        let tg = MTLSize(width: min(half, 64), height: min(nHeads, 4), depth: 1)
        encoder.dispatchThreads(MTLSize(width: half, height: nHeads, depth: seqLen), threadsPerThreadgroup: tg)
    }

    public func visionSDPABidirectional(q: BufferRef, k: BufferRef, v: BufferRef, out: BufferRef,
                                        seqLen: Int, nHeads: Int, headDim: Int, scale: Float) throws {
        guard headDim > 0 && headDim <= 128 && headDim % 32 == 0 else {
            throw MetalError.unsupported("vision SDPA requires headDim multiple of 32 <= 128, got \(headDim)")
        }
        try use("vision_sdpa_d\(headDim)")
        set(q, 0); set(k, 1); set(v, 2); set(out, 3)
        setParams(VisionSDPAParams(seqLen: Self.u(seqLen), nHeads: Self.u(nHeads), headDim: Self.u(headDim), scale: scale), 4)
        groups(nHeads, (seqLen + 63) / 64, threads: 256)
    }

    public func siluMul(gate: BufferRef, up: BufferRef, out: BufferRef, count: Int) throws {
        guard count > 0 else { return }
        try use("silu_mul_f32")
        set(gate, 0); set(up, 1); set(out, 2)
        setParams(EltwiseParams(count: Self.u(count), scalar: 0), 3)
        grid(count, tg: 256)
    }

    public func gelu(x: BufferRef, out: BufferRef, count: Int, tanhApproximate: Bool = true) throws {
        guard count > 0 else { return }
        try use("gelu_f32")
        set(x, 0); set(out, 1)
        setParams(EltwiseParams(count: Self.u(count), scalar: tanhApproximate ? 1.0 : 0.0), 2)
        grid(count, tg: 256)
    }

    public func visionPatchMergeUnfold(src: BufferRef, dst: BufferRef, patchH: Int, patchW: Int,
                                       dim: Int, mergeSize: Int) throws {
        let mh = patchH / mergeSize, mw = patchW / mergeSize
        try use("vision_patch_merge_unfold")
        set(src, 0); set(dst, 1)
        setParams(PatchMergeParams(patchH: Self.u(patchH), patchW: Self.u(patchW), dim: Self.u(dim),
                                   mergeSize: Self.u(mergeSize)), 2)
        let tg = MTLSize(width: min(dim, 256), height: 1, depth: 1)
        encoder.dispatchThreads(MTLSize(width: dim, height: mw, depth: mh), threadsPerThreadgroup: tg)
    }

    public func scatterVisionEmbeds(h: BufferRef, visionEmbeds: BufferRef, rowMap: BufferRef,
                                    rows: Int, dim: Int) throws {
        guard rows > 0 else { return }
        try use("scatter_vision_embeds")
        set(h, 0); set(visionEmbeds, 1); set(rowMap, 2)
        setParams(ScatterVisionParams(rows: Self.u(rows), dim: Self.u(dim)), 3)
        grid(dim, rows, tg: 256)
    }

    // ---- Runtime PEFT LoRA (BF16 weights, FP32 accumulation)

    public func loraDownBF16(x: BufferRef, a: BufferRef, mid: BufferRef, rows: Int,
                             inDim: Int, rank: Int, xStride: Int? = nil) throws {
        guard rows > 0, rank > 0, inDim > 0 else { return }
        try use("lora_down_bf16")
        set(x, 0); set(a, 1); set(mid, 2)
        setParams(LoRAParams(inDim: Self.u(inDim), rank: Self.u(rank), outDim: 0, rows: Self.u(rows),
                             xStride: Self.u(xStride ?? inDim), outStride: 0, outOffset: 0, scale: 1.0), 3)
        groups(rank, rows, threads: 32)
    }

    public func loraUpAddBF16(mid: BufferRef, b: BufferRef, out: BufferRef, rows: Int,
                              rank: Int, outDim: Int, outStride: Int? = nil, outOffset: Int = 0,
                              scale: Float) throws {
        guard rows > 0, rank > 0, outDim > 0 else { return }
        try use("lora_up_add_bf16")
        set(mid, 0); set(b, 1); set(out, 2)
        setParams(LoRAParams(inDim: 0, rank: Self.u(rank), outDim: Self.u(outDim), rows: Self.u(rows),
                             xStride: 0, outStride: Self.u(outStride ?? outDim),
                             outOffset: Self.u(outOffset), scale: scale), 3)
        grid(outDim, rows, tg: 256)
    }
}
