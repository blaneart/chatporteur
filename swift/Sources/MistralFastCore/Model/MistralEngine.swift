import Foundation
import Metal

public struct EngineOptions: Sendable {
    /// KV-cache capacity in tokens.
    public var maxContext: Int = 8192
    /// Scratch rows = widest verify block (anchor + up to 31 PLD drafts). Activation scratch is tiny
    /// (32 x 3072 x 4 B per buffer); GDP rollback for blocks wider than `historyRows` uses snapshot + replay,
    /// so this does not scale the 786 KB-per-row GDP history.
    public var maxBatchRows: Int = 32
    /// Rows per prefill chunk (resident mode uses up to 32 with Metal 3 simdgroup_matrix prefill;
    /// NVMe streaming caps at 8 to stay within the cold-expert slab budget).
    public var prefillChunkRows: Int = 32
    /// Verify blocks of up to this many rows roll GDP state back from a per-row history (786 KB/row/layer, CPU
    /// memcpy); wider blocks snapshot the block-start state and replay the accepted prefix on the GPU (exact: same
    /// kernel, inputs and order). 0 = always snapshot + replay: same speed on the 95B and ~200 MB less memory.
    public var historyRows: Int = 0
    /// `packed_experts/` directory: MoE layers listed in its manifest are LFRU-streamed instead of resident.
    public var packedExpertsDirectory: String? = nil
    /// LFRU hot slots per streamed layer (used as-is when `ramBudgetGB == nil`).
    public var hotSlots: Int = 64
    /// With `packedExpertsDirectory`: size `hotSlots` automatically so resident weights + expert slabs + headroom fit
    /// this many GiB (`PackedExperts.planHotSlots`).
    public var ramBudgetGB: Double? = nil
    public var coldSlots: Int? = nil
    public var noCacheStreaming: Bool = true
    /// Share a single global cold staging slab across all streamed oQh2 layers (frees ~3.5 GiB on Flash 422B).
    public var sharedColdSlab: Bool = true
    /// LFRU heat halving interval in routing steps (512 default; lower values like 32-64 adapt faster to topic shifts).
    public var decayInterval: Int = 512
    /// Non-uniform early-layer hot-slot boost (`1.0` = uniform; e.g. `1.4..1.6` gives early layers higher residency).
    public var earlyLayerBoost: Double = 1.0
    public var loadMTP: Bool = true
    public var pinResidency: Bool = true
    public var lmHeadPasses: Int = 16
    /// Fast draft head (`GenerationOptions.fastDraftHead`): screening bits (2 = 2-bit shortlist, 4 = 4-bit screen),
    /// threadgroup passes, candidates kept per partition, and optional BPE frequency-prefix vocab cap (`49152` = 86 MB,
    /// ~0.5 ms draft latency + exact-rescores prompt/emitted high-ID tokens; `0` = full vocab).
    /// Note: `FastVerifyHead` uses zero-extra-RAM Sub-K official 4-bit screening across all 262,144 tokens independently.
    public var fastDraftHeadBits: Int = 2
    public var fastDraftHeadPasses: Int = 8
    public var fastDraftHeadCandidates: Int = 2
    public var fastDraftHeadVocabLimit: Int = 49_152
    /// HotSessionPool capacity: CPU conversation snapshots kept for instant chat switching (plus one rewind slot).
    public var sessionSlots: Int = 3

    public init() {}
}

/// One encoding session: a command buffer + compute encoder that can be flushed (`sync`) whenever the
/// CPU must look at intermediate results (streamed-expert routing, DSA top-k).
final class GPUSession {
    let ctx: MetalContext
    let lowLatency: Bool
    let qmvMaxRows: Int
    let fastQMV: Bool
    let useTiledQMM: Bool
    let halfQ4Math: Bool
    private var cb: MTLCommandBuffer
    private var inFlight: [MTLCommandBuffer] = []
    private(set) var ke: KernelEncoder
    private var encodingActive = true
    private(set) var gpuSeconds = 0.0

    init(_ ctx: MetalContext, lowLatency: Bool = false, qmvMaxRows: Int = 8, fastQMV: Bool = false,
         useTiledQMM: Bool = false, halfQ4Math: Bool = false) throws {
        self.ctx = ctx
        self.lowLatency = lowLatency
        self.qmvMaxRows = qmvMaxRows
        self.fastQMV = fastQMV
        self.useTiledQMM = useTiledQMM
        self.halfQ4Math = halfQ4Math
        (cb, ke) = try Self.make(ctx, lowLatency, qmvMaxRows, fastQMV, useTiledQMM, halfQ4Math)
    }

    private static func make(_ ctx: MetalContext, _ lowLatency: Bool, _ qmvMaxRows: Int, _ fastQMV: Bool,
                             _ useTiledQMM: Bool, _ halfQ4Math: Bool) throws -> (MTLCommandBuffer, KernelEncoder) {
        // Unretained references skip per-binding retain/release (every buffer is owned by the engine for
        // longer than the command buffer lives).
        let cb = lowLatency ? ctx.queue.makeCommandBufferWithUnretainedReferences() : ctx.queue.makeCommandBuffer()
        guard let cb, let enc = cb.makeComputeCommandEncoder() else {
            throw MetalError.commandBuffer("cannot create command buffer")
        }
        return (cb, KernelEncoder(context: ctx, encoder: enc, qmvMaxRows: qmvMaxRows, fastQMV: fastQMV,
                                  useTiledQMM: useTiledQMM, halfQ4Math: halfQ4Math))
    }

    private func collectInFlight() throws {
        for b in inFlight {
            if let e = b.error { throw MetalError.commandBuffer("\(e)") }
            gpuSeconds += max(0, b.gpuEndTime - b.gpuStartTime)
        }
        inFlight.removeAll(keepingCapacity: true)
    }

    /// Commit the current command buffer WITHOUT waiting so GPU compute overlaps CPU NVMe `pread`s,
    /// and open a fresh command buffer on the same FIFO command queue.
    func commitAsync() throws {
        if encodingActive {
            encodingActive = false
            ke.encoder.endEncoding()
        }
        cb.commit()
        inFlight.append(cb)
        (cb, ke) = try Self.make(ctx, lowLatency, qmvMaxRows, fastQMV, useTiledQMM, halfQ4Math)
        encodingActive = true
    }

    private func flush() throws {
        if encodingActive {
            encodingActive = false
            ke.encoder.endEncoding()
        }
        MetalContext.commitAndWait(cb, lowLatency: lowLatency)
        try collectInFlight()
        if let e = cb.error { throw MetalError.commandBuffer("\(e)") }
        gpuSeconds += max(0, cb.gpuEndTime - cb.gpuStartTime)
    }

    func sync() throws {
        try flush()
        (cb, ke) = try Self.make(ctx, lowLatency, qmvMaxRows, fastQMV, useTiledQMM, halfQ4Math)
        encodingActive = true
    }

    func end() throws { try flush() }

    deinit {
        if encodingActive { ke.encoder.endEncoding() }
    }
}

/// Low-bit screening copy of the official 8-bit/4-bit `lm_head` used for MTP draft steps (`draftVocabLimit`, e.g. 32K)
/// and opt-in multi-row `FastVerifyHead` (`vocabLimit`, e.g. 65K).
final class FastDraftHead {
    let bits, passes, cands, vocabLimit, nCand, draftVocabLimit, draftNCand, maxExtraCands: Int
    let weight, scales, biases, cand, draftCand: MTLBuffer
    var buffers: [MTLBuffer] { [weight, scales, biases, cand, draftCand] }
    var bytes: Int { buffers.reduce(0) { $0 + $1.length } }
    let buildSeconds: Double

    init(bits: Int, passes: Int, cands: Int, vocabLimit: Int, nCand: Int,
         draftVocabLimit: Int, draftNCand: Int, maxExtraCands: Int,
         weight: MTLBuffer, scales: MTLBuffer, biases: MTLBuffer, cand: MTLBuffer, draftCand: MTLBuffer,
         buildSeconds: Double) {
        self.bits = bits; self.passes = passes; self.cands = cands; self.vocabLimit = vocabLimit
        self.nCand = nCand; self.draftVocabLimit = draftVocabLimit; self.draftNCand = draftNCand
        self.maxExtraCands = maxExtraCands; self.weight = weight; self.scales = scales; self.biases = biases
        self.cand = cand; self.draftCand = draftCand; self.buildSeconds = buildSeconds
    }
}

/// Native Swift + Metal Mistral 5 (NemoChonk) runtime.
public final class MistralEngine: @unchecked Sendable {
    // MARK: Layer weight / state structures

    struct WideRes { let read, write, retention: BufferRef }

    struct GDPLayer {
        let wqkvg: Linear, wdb: Linear, oProj: Linear
        let conv, aLog, dtBias, oNorm: BufferRef
        let convState, state, history, convBackup, convInputSave: MTLBuffer
        /// Snapshot + replay rollback for blocks wider than `historyRows`.
        let snapshot, wideConvOut, wideDB: MTLBuffer
    }

    struct Indexer {
        let qNormW, qNormB, kNormW, kNormB: BufferRef
        let wqB: Linear
        let wkWProj: Linear?
        let wk: Linear?, wProj: Linear?
        let heads, dim, topK: Int
        let eps: Float
        let keyCache: MTLBuffer
    }

    struct MQALayer {
        let qkv: Linear, o: Linear
        let indexer: Indexer?
        let useSparse: Bool
        let kCache, vCache: MTLBuffer
    }

    enum Experts {
        case affine2(w1: (BufferRef, BufferRef, BufferRef), w2: (BufferRef, BufferRef, BufferRef), w1S: (Int, Int), w2S: (Int, Int))
        case mxfp4(w1: (BufferRef, BufferRef), w2: (BufferRef, BufferRef), w1S: (Int, Int), w2S: (Int, Int))
        case oqh2(w1: (BufferRef, BufferRef), w2: (BufferRef, BufferRef), signs1: BufferRef, signs2: BufferRef,
                  w1S: (Int, Int), w2S: (Int, Int))
        case streamed(StreamedExpertLayer, oqhSigns: (BufferRef, BufferRef)?)
    }

    struct MoELayer {
        let shortcutRead: BufferRef?, shortcutNorm: BufferRef?
        let gate: Linear, routerBias: BufferRef?
        let down: Linear, up: Linear, expertNorm: BufferRef
        let experts: Experts
        let sharedW1: Linear, sharedW2: Linear
    }

    struct DecoderLayer {
        let spec: LayerSpec
        let inputNorm: BufferRef
        let attnWR: WideRes
        let gdp: GDPLayer?
        let mqa: MQALayer?
        let postNorm: BufferRef?
        let ffnWR: WideRes?
        let dense: (Linear, Linear)?
        let moe: MoELayer?
    }

    struct MTPHead {
        let eagle: Linear
        let normE, normH: BufferRef?
        let norm, inputNorm, postNorm: BufferRef
        let mqa: MQALayer
        let moe: MoELayer
        let shortcut: Bool
        let depth: Int
    }

    struct Scratch {
        let tokens, mtpTokens, streams, h, mixIn, shortIn, ffnIn, mixOut, ffnOut, hidden: MTLBuffer
        let gdpQKVG, gdpDB, gdpConvOut, gdpY, gdpNormed: MTLBuffer
        let mqaQKV, mqaAttn, idxNormed, idxQ, idxW, idxScores, sel: MTLBuffer
        let denseH, moeLogits, moeIds, moeW, moeSlotIds, routedIn, routedRot, moeH, routedOut, routedNormed, sharedH: MTLBuffer
        let partMax, partIdx, partSum, outIdx, outProb, logits: MTLBuffer
        let verifyCand, lmHeadGroups, draftLogits: MTLBuffer
        let moeGroup, moePart: MTLBuffer
        let mtpE, mtpCat, mtpX, mtpResid, mtpTmp, mtpOut, mtpPrev, mtpRootPrev: MTLBuffer
    }

    // MARK: Properties

    public let config: MistralModelConfig
    public let context: MetalContext
    public let tokenizer: TekkenTokenizer?
    public let options: EngineOptions
    public let weights: WeightStore
    public let streamer: PreadExpertStreamer?
    public let sharedColdSlab: SharedColdSlab?
    /// Average LFRU hot slots per streamed layer (`options.hotSlots`, or planned from `options.ramBudgetGB`); 0 = resident.
    public let plannedHotSlots: Int
    /// Cold staging slots per streamed layer (or global shared cold slab capacity); 0 = resident.
    public let plannedColdSlots: Int
    /// Buffers added to the shared residency set by this engine; removed again in `deinit`.
    private var pinnedBuffers: [MTLBuffer] = []

    let specs: [LayerSpec]
    let layers: [DecoderLayer]
    let embed: Linear
    let head: Linear
    let finalNorm: BufferRef
    let readout: BufferRef
    let mtp: MTPHead?
    let scratch: Scratch
    /// Scratch rows / widest verify block.
    let maxRows: Int
    /// Prefill / `forwardArgmax` chunk rows.
    let chunkRows: Int
    let historyRows: Int
    let eps: Float
    let moeTable: MoEGroupTable

    // Per-request kernel & routing selections (set from GenerationOptions by `generateCore`).
    /// Fast multi-row / grouped 2-bit MoE kernels (also used by `forwardArgmax` / `debugTrace`).
    public var fastMoEKernel = true
    var lowLatency = false
    var useFastDraftHead = false
    var useFastVerifyHead = false
    var fastHalfMath = false
    var asyncExpertOverlap = true
    var routerTopP: Float = 1.0
    var routerMinK: Int = 10
    var routerMaxK: Int = 0
    var expertCacheBias: Float = 0.0
    var expertCacheExactTopJ: Int = 3
    var expertBlockBias: Float = 0.0
    var expertBlockExactJ: Int = 2
    var allowZeroSyncResident: Bool = false
    var prefillForcePromote: Bool = false
    var softRefreshActive: Bool = false
    /// Accepted-prefix length of a wide verify block whose GDP state must still be replayed on the GPU.
    private var pendingReplayRows: Int?
    /// History row index (`keep - 1`) to restore from `g.history` -> `g.state` on the GPU before the next trunk pass.
    private var pendingHistoryRow: Int?
    /// Accepted-prefix `keep` count for deferred GPU `convState` restore (0-CPU-stall rollback!).
    private var pendingConvKeep: Int?
    private var pendingConvBranchStart: Int = 1
    /// Accepted-branch replay after a 2-branch tree verify round (replays `count` rows from `startRow` starting at post-t0 snapshot).
    private var pendingTreeReplay: (startRow: Int, count: Int)?
    /// When branch B wins a 2-branch tree verify round, compact its accepted KV rows from `base + srcOff` -> `base + 1`.
    private var pendingMQATreeCopy: (base: Int, srcOff: Int, count: Int)?
    private(set) var fastHead: FastDraftHead?
    private let lmHeadColEnergy: MTLBuffer?
    private var fastHeadExtraCount: Int = 0
    private var fastHeadExtraSet = Set<Int>()
    /// Opt-in runtime GPU low-bit shadows of `shared_experts` and `GDP.wqkv_gate` (official tensors stay untouched!).
    private var shadowSharedBits = 0
    private var shadowGDPBits = 0
    private var shadowSharedW1: [Int: Linear] = [:]
    private var shadowSharedW2: [Int: Linear] = [:]
    private var shadowGDPWqkvg: [Int: Linear] = [:]
    private var shadowBuffers: [MTLBuffer] = []
    /// Tests only: replaces prompt-lookup proposals with `(generatedCount, maxDrafts) -> drafts` (still verified).
    var testDraftProvider: ((Int, Int) -> [Int])?

    /// Tokens currently in the main KV / recurrent state.
    public internal(set) var position = 0
    private(set) var mtpPosition = 0
    /// Exact token sequence held by the live GPU state (`count == position`); empty = unknown / invalid.
    private(set) var liveTokens: [Int] = []
    /// The MTP KV cache tracks `liveTokens` (rows `< mtpPosition` fed; the rest pending in `scratch.hidden[0...]`).
    private var liveMTPAligned = false
    /// CPU snapshots for multi-turn / multi-chat prefix reuse (see `HotSessionCache.swift`).
    public let sessionPool: HotSessionPool
    private let generationLock = NSLock()
    private var isReleased = false
    private var gpuSecondsTotal = 0.0

    public var hasMTP: Bool { mtp != nil }

    /// Where the checkpoint weights live in unified memory.
    public struct WeightMemory: Sendable, Equatable {
        /// Tensors read into aligned Metal buffers (anonymous memory, counted in the process footprint).
        public var copiedBytes: Int
        /// Whole-shard zero-copy `mmap` buffers (file-backed; not part of `phys_footprint`).
        public var mappedBytes: Int
        public var totalBytes: Int { copiedBytes + mappedBytes }
        public init(copiedBytes: Int, mappedBytes: Int) { self.copiedBytes = copiedBytes; self.mappedBytes = mappedBytes }
    }

    public var weightMemory: WeightMemory {
        guard let st = weights as? SafetensorsWeightStore else {
            return WeightMemory(copiedBytes: weights.allBuffers.reduce(0) { $0 + $1.length }, mappedBytes: 0)
        }
        let mapped = st.reader.shards.values.compactMap(\.existingBuffer).reduce(0) { $0 + $1.length }
        return WeightMemory(copiedBytes: st.reader.copiedBytes, mappedBytes: mapped)
    }
    public var streamedLayerCount: Int {
        layers.filter { if case .streamed = $0.moe?.experts { return true }; return false }.count
    }

    // MARK: Loading

    /// Load a real checkpoint directory (config.json + safetensors + tokenizer.json).
    public static func load(modelDirectory: String, options: EngineOptions = EngineOptions(),
                            context: MetalContext? = nil) throws -> MistralEngine {
        let ctx = try context ?? MetalContext.shared()
        let cfg = try MistralModelConfig.load(path: modelDirectory)
        let reader = try SafetensorsReader(path: modelDirectory)
        let tok = try? TekkenTokenizer(modelDirectory: modelDirectory)
        return try load(reader: reader, config: cfg, tokenizer: tok, options: options, context: ctx)
    }

    /// Load from an opened checkpoint reader. With `packedExpertsDirectory`, the `switch_mlp` tensors of every layer in
    /// the packed manifest are excluded up front: never copied, never mapped into a Metal buffer, never pinned — the
    /// LFRU slabs replace them, so resident memory drops by (almost) their full size.
    public static func load(reader: SafetensorsReader, config cfg: MistralModelConfig, tokenizer tok: TekkenTokenizer? = nil,
                            options: EngineOptions = EngineOptions(), context ctx: MetalContext) throws -> MistralEngine {
        if let dir = options.packedExpertsDirectory {
            reader.exclude(PackedExperts.streamedTensorNames(try PackedManifest.load(directory: dir)))
        }
        // MLX writes unpadded headers, so most real tensors are misaligned for GPU loads: copy those up front
        // in parallel (Apple GPUs silently read wrong bytes through misaligned bindings).
        try reader.prefetchAlignedCopies(context: ctx) { name in options.loadMTP || !name.hasPrefix("mtp.") }
        return try MistralEngine(config: cfg, weights: SafetensorsWeightStore(reader: reader, context: ctx),
                                 tokenizer: tok, options: options, context: ctx)
    }

    public init(config: MistralModelConfig, weights: WeightStore, tokenizer: TekkenTokenizer? = nil,
                options: EngineOptions = EngineOptions(), context: MetalContext) throws {
        self.config = config
        self.context = context
        self.tokenizer = tokenizer
        self.options = options
        self.weights = weights
        self.specs = config.layerSpecs
        self.maxRows = max(1, min(32, options.maxBatchRows))
        self.chunkRows = max(1, min(options.packedExpertsDirectory == nil ? 32 : 8, options.prefillChunkRows, maxRows))
        self.historyRows = max(0, min(options.historyRows, maxRows))
        self.eps = config.rmsNormEps
        self.sessionPool = HotSessionPool(maxSessionSlots: options.sessionSlots)
        let ctx = context
        let w = weights
        let S = config.numResidualStreams
        let D = config.hiddenSize
        let maxCtx = options.maxContext

        func f32(_ name: String) throws -> BufferRef {
            BufferRef(try ctx.makeBuffer(array: try w.floats(name), label: name))
        }
        func optF32(_ name: String) throws -> BufferRef? { w.has(name) ? try f32(name) : nil }
        func lin(_ name: String) throws -> Linear { try Linear.load(w, name, context: ctx) }
        func zeros(_ n: Int, _ label: String) throws -> MTLBuffer {
            let b = try ctx.makeBuffer(length: n * 4, label: label)
            memset(b.contents(), 0, b.length)
            return b
        }
        func wideRes(_ p: String) throws -> WideRes {
            WideRes(read: try f32("\(p).read_logit"), write: try f32("\(p).write_logit"),
                    retention: try f32("\(p).retention_logit"))
        }

        var streamer: PreadExpertStreamer?
        if let dir = options.packedExpertsDirectory {
            streamer = try PreadExpertStreamer(directory: dir, noCache: options.noCacheStreaming)
        }
        self.streamer = streamer
        let allOqh2 = streamer.map { !$0.manifest.layers.isEmpty && $0.manifest.layers.values.allSatisfy { $0.mode == "oqh2" } } ?? false
        let useSharedCold = options.sharedColdSlab && allOqh2
        let coldSlots: Int
        if let cs = options.coldSlots {
            coldSlots = cs
        } else if useSharedCold {
            // Single shared slab: 64 slots = ~354 MB total (vs 3.9 GiB for 36 per-layer slabs!)
            coldSlots = max(config.numExpertsPerTok * 6, 64)
        } else if let st = streamer {
            coldSlots = PackedExperts.defaultColdSlots(config: config, manifest: st.manifest, maxRows: maxRows)
        } else {
            coldSlots = config.numExpertsPerTok * max(1, min(8, maxRows))
        }
        var sharedCold: SharedColdSlab? = nil
        if useSharedCold, let st = streamer {
            let maxRec = st.manifest.layers.values.map(\.recordBytes).max() ?? PackedExperts.pageSize
            sharedCold = try SharedColdSlab(context: ctx, recordBytes: maxRec, slots: coldSlots)
        }
        self.sharedColdSlab = sharedCold

        var hotSlotsByLayer: [Int: Int] = [:]
        var avgHotSlots = options.hotSlots
        if let st = streamer, let rawBudget = options.ramBudgetGB, rawBudget > 0 {
            // Never exceed macOS Metal's recommended GPU working set (leaves 2 GiB headroom for KV/scratch/WindowServer
            // so MTLCommandBuffer never hits kIOGPUCommandBufferCallbackErrorOutOfMemory).
            let maxSafeGiB = max(8.0, Double(ctx.device.recommendedMaxWorkingSetSize) / 1_073_741_824.0 - 2.0)
            let budget = min(rawBudget, maxSafeGiB)
            let streamedNames = PackedExperts.streamedTensorNames(st.manifest)
            let nonStreamed = w.tensorNames.reduce(0) { acc, n in
                guard !streamedNames.contains(n), options.loadMTP || !n.hasPrefix("mtp."),
                      let (dt, shape) = w.tensorShape(n) else { return acc }
                return acc + shape.reduce(1, *) * dt.byteSize
            }
            hotSlotsByLayer = PackedExperts.planPerLayerHotSlots(
                ramBudgetGB: budget, config: config, manifest: st.manifest,
                nonStreamedBytes: nonStreamed, coldSlots: coldSlots,
                sharedColdSlab: useSharedCold, earlyBoost: options.earlyLayerBoost)
            if !hotSlotsByLayer.isEmpty {
                avgHotSlots = hotSlotsByLayer.values.reduce(0, +) / hotSlotsByLayer.count
            }
        }
        self.plannedHotSlots = streamer == nil ? 0 : avgHotSlots
        self.plannedColdSlots = streamer == nil ? 0 : coldSlots

        func mqa(_ p: String, hasIndexer: Bool, sparse: Bool, topK: Int?, heads: Int, dim: Int, ieps: Float) throws -> MQALayer {
            var ix: Indexer?
            if hasIndexer, let k = topK {
                let q = "\(p).self_attn.indexer"
                let hasFused = w.has("\(q).wk_weights_proj.weight")
                ix = Indexer(qNormW: try f32("\(q).q_input_norm.weight"), qNormB: try f32("\(q).q_input_norm.bias"),
                             kNormW: try f32("\(q).k_norm.weight"), kNormB: try f32("\(q).k_norm.bias"),
                             wqB: try lin("\(q).wq_b"),
                             wkWProj: hasFused ? try lin("\(q).wk_weights_proj") : nil,
                             wk: hasFused ? nil : try lin("\(q).wk"),
                             wProj: hasFused ? nil : try lin("\(q).weights_proj"),
                             heads: heads, dim: dim, topK: k, eps: ieps,
                             keyCache: try zeros(maxCtx * dim, "\(p).indexer.kcache"))
            }
            return MQALayer(qkv: try lin("\(p).self_attn.qkv_proj"), o: try lin("\(p).self_attn.o_proj"), indexer: ix,
                            useSparse: sparse, kCache: try zeros(maxCtx * config.headDim, "\(p).kcache"),
                            vCache: try zeros(maxCtx * config.vHeadDim, "\(p).vcache"))
        }

        func moe(_ p: String, layerIdx: Int?, wideShortcut: Bool) throws -> MoELayer {
            let sw = (w.has("\(p).mlp.switch_mlp.w1.weight") || w.has("\(p).mlp.switch_mlp.w1.oqh_signs"))
                ? "\(p).mlp.switch_mlp" : "\(p).mlp.experts"
            var experts: Experts
            if let li = layerIdx, let st = streamer, let lay = st.layout(li) {
                let layerHot = hotSlotsByLayer[li] ?? avgHotSlots
                let sl = try StreamedExpertLayer(context: ctx, streamer: st, layer: li, hotSlots: layerHot,
                                                 coldSlots: coldSlots, decayInterval: options.decayInterval,
                                                 sharedColdSlab: lay.mode == "oqh2" ? sharedCold : nil)
                var signs: (BufferRef, BufferRef)? = nil
                if lay.mode == "oqh2" {
                    signs = (try w.bufferRef("\(sw).w1.oqh_signs", alignment: 8),
                             try w.bufferRef("\(sw).w2.oqh_signs", alignment: 8))
                }
                experts = .streamed(sl, oqhSigns: signs)
            } else if w.has("\(sw).w1.rscale") {
                guard let (_, w1s) = w.tensorShape("\(sw).w1.weight"), let (_, r1s) = w.tensorShape("\(sw).w1.rscale"),
                      let (_, w2s) = w.tensorShape("\(sw).w2.weight"), let (_, r2s) = w.tensorShape("\(sw).w2.rscale") else {
                    throw SafetensorsError.missingTensor(sw)
                }
                experts = .oqh2(w1: (try w.bufferRef("\(sw).w1.weight"), try w.bufferRef("\(sw).w1.rscale", alignment: 2)),
                                w2: (try w.bufferRef("\(sw).w2.weight"), try w.bufferRef("\(sw).w2.rscale", alignment: 2)),
                                signs1: try w.bufferRef("\(sw).w1.oqh_signs", alignment: 8),
                                signs2: try w.bufferRef("\(sw).w2.oqh_signs", alignment: 8),
                                w1S: (w1s[1] * w1s[2], r1s[1]), w2S: (w2s[1] * w2s[2], r2s[1]))
            } else if w.has("\(sw).w1.biases") {
                guard let (_, w1s) = w.tensorShape("\(sw).w1.weight"), let (_, s1s) = w.tensorShape("\(sw).w1.scales"),
                      let (_, w2s) = w.tensorShape("\(sw).w2.weight"), let (_, s2s) = w.tensorShape("\(sw).w2.scales") else {
                    throw SafetensorsError.missingTensor(sw)
                }
                let bits = w1s[2] * 32 / (s1s[2] * 64)
                guard bits == 2 else { throw MetalError.unsupported("\(sw): \(bits)-bit affine experts (kernel is 2-bit)") }
                // scales / biases are read as scalar bfloat (2-byte alignment suffices)
                experts = .affine2(w1: (try w.bufferRef("\(sw).w1.weight"), try w.bufferRef("\(sw).w1.scales", alignment: 2),
                                        try w.bufferRef("\(sw).w1.biases", alignment: 2)),
                                   w2: (try w.bufferRef("\(sw).w2.weight"), try w.bufferRef("\(sw).w2.scales", alignment: 2),
                                        try w.bufferRef("\(sw).w2.biases", alignment: 2)),
                                   w1S: (w1s[1] * w1s[2], s1s[1] * s1s[2]), w2S: (w2s[1] * w2s[2], s2s[1] * s2s[2]))
            } else {
                guard let (_, w1s) = w.tensorShape("\(sw).w1.weight"), let (_, s1s) = w.tensorShape("\(sw).w1.scales"),
                      let (_, w2s) = w.tensorShape("\(sw).w2.weight"), let (_, s2s) = w.tensorShape("\(sw).w2.scales") else {
                    throw SafetensorsError.missingTensor(sw)
                }
                experts = .mxfp4(w1: (try w.bufferRef("\(sw).w1.weight"), try w.bufferRef("\(sw).w1.scales", alignment: 1)),
                                 w2: (try w.bufferRef("\(sw).w2.weight"), try w.bufferRef("\(sw).w2.scales", alignment: 1)),
                                 w1S: (w1s[1] * w1s[2], s1s[1] * s1s[2]), w2S: (w2s[1] * w2s[2], s2s[1] * s2s[2]))
            }
            return MoELayer(shortcutRead: wideShortcut ? try optF32("\(p).mlp.shortcut_wide_residual.read_logit") : nil,
                            shortcutNorm: try optF32("\(p).mlp.shortcut_norm.weight"),
                            gate: try lin("\(p).mlp.gate"), routerBias: try optF32("\(p).mlp.router_biases"),
                            down: try lin("\(p).mlp.routed_expert_down_proj"), up: try lin("\(p).mlp.routed_expert_up_proj"),
                            expertNorm: try f32("\(p).mlp.routed_expert_norm.weight"), experts: experts,
                            sharedW1: try lin("\(p).mlp.shared_experts.w1"), sharedW2: try lin("\(p).mlp.shared_experts.w2"))
        }

        // Decoder layers
        var built: [DecoderLayer] = []
        let K = config.linearConvKernelDim
        for spec in specs {
            let p = "model.layers.\(spec.index)"
            var gdp: GDPLayer?
            var mq: MQALayer?
            if spec.isLinear {
                guard config.linearValueHeadDim == 64, config.linearNumKeyHeads == config.linearNumValueHeads else {
                    throw MetalError.unsupported("GDP kernels need head_v_dim == 64 and HK == HV")
                }
                let C = config.gdpConvDim
                let stateN = config.linearNumValueHeads * config.linearValueHeadDim * config.linearKeyHeadDim
                gdp = GDPLayer(wqkvg: try lin("\(p).self_attn.wqkv_gate"), wdb: try lin("\(p).self_attn.w_decay_beta"),
                               oProj: try lin("\(p).self_attn.o_proj"), conv: try f32("\(p).self_attn.conv1d.weight"),
                               aLog: try f32("\(p).self_attn.A_log"), dtBias: try f32("\(p).self_attn.dt_bias"),
                               oNorm: try f32("\(p).self_attn.o_norm.weight"),
                               convState: try zeros(max(1, K - 1) * C, "\(p).conv_state"),
                               state: try zeros(stateN, "\(p).gdp_state"),
                               history: try zeros(max(1, historyRows * stateN), "\(p).gdp_hist"),
                               convBackup: try zeros(max(1, K - 1) * C, "\(p).conv_backup"),
                               convInputSave: try zeros(maxRows * C, "\(p).conv_in"),
                               snapshot: try zeros(maxRows > historyRows ? stateN : 1, "\(p).gdp_snap"),
                               wideConvOut: try zeros(maxRows > historyRows ? maxRows * C : 1, "\(p).gdp_wide_conv"),
                               wideDB: try zeros(maxRows > historyRows ? maxRows * config.gdpDecayBetaDim : 1, "\(p).gdp_wide_db"))
            } else {
                mq = try mqa(p, hasIndexer: spec.hasIndexer, sparse: spec.useSparse, topK: config.indexTopk,
                             heads: config.indexNHeads, dim: config.indexHeadDim, ieps: config.indexerNormEps)
            }
            var dense: (Linear, Linear)?
            var mo: MoELayer?
            if spec.ffn == .dense { dense = (try lin("\(p).mlp.w1"), try lin("\(p).mlp.w2")) }
            if spec.ffn == .moe { mo = try moe(p, layerIdx: spec.index, wideShortcut: true) }
            built.append(DecoderLayer(spec: spec, inputNorm: try f32("\(p).input_layernorm.weight"),
                                      attnWR: try wideRes("\(p).attention_wide_residual"), gdp: gdp, mqa: mq,
                                      postNorm: spec.ffn != .none ? try f32("\(p).post_attention_layernorm.weight") : nil,
                                      ffnWR: spec.ffn != .none ? try wideRes("\(p).ffn_wide_residual") : nil,
                                      dense: dense, moe: mo))
        }
        layers = built
        embed = try lin("model.embed_tokens")
        head = config.tieWordEmbeddings || !w.has("lm_head.weight") ? embed : try lin("lm_head")
        finalNorm = try f32("model.norm.weight")
        readout = try f32("model.wide_residual_readout.read_logit")

        // MTP head
        if options.loadMTP, let m = config.mtp, w.has("mtp.eagle_linear.weight") {
            let lp = "mtp.layers.0"
            mtp = MTPHead(eagle: try lin("mtp.eagle_linear"), normE: try optF32("mtp.norm_e.weight"),
                          normH: try optF32("mtp.norm_h.weight"), norm: try f32("mtp.norm.weight"),
                          inputNorm: try f32("\(lp).input_layernorm.weight"),
                          postNorm: try f32("\(lp).post_attention_layernorm.weight"),
                          mqa: try mqa(lp, hasIndexer: m.dsaTopK != nil, sparse: m.dsaTopK != nil, topK: m.dsaTopK,
                                       heads: m.dsaHeads, dim: m.dsaHeadDim, ieps: m.dsaNormEps),
                          moe: try moe(lp, layerIdx: nil, wideShortcut: false), shortcut: m.shortcutMoE,
                          depth: max(1, min(m.depth, maxRows - 1)))
        } else {
            mtp = nil
        }

        // Scratch
        let R = maxRows
        let kTop = config.numExpertsPerTok
        let maxIdxTop = max(config.indexTopk ?? 1, config.mtp?.dsaTopK ?? 1)
        let idxQ = max(config.indexNHeads * config.indexHeadDim, (config.mtp?.dsaHeads ?? 1) * (config.mtp?.dsaHeadDim ?? 1))
        let bitsList = [4, 6, 8]
        let maxParts = bitsList.map { KernelEncoder.lmHeadPartitions(vocab: config.vocabSize, bits: $0, m: 2, passes: options.lmHeadPasses) }.max()!
        let maxParts1 = bitsList.map { KernelEncoder.lmHeadPartitions(vocab: config.vocabSize, bits: $0, m: 1, passes: options.lmHeadPasses) }.max()!
        let partsN = max(maxParts * 8, maxParts1, 4096)
        func b(_ n: Int, _ l: String) throws -> MTLBuffer { try zeros(max(1, n), "scratch.\(l)") }
        scratch = Scratch(
            tokens: try b(R, "tokens"), mtpTokens: try b(R, "mtpTokens"), streams: try b(R * S * D, "streams"),
            h: try b(R * D, "h"), mixIn: try b(R * D, "mixIn"), shortIn: try b(R * D, "shortIn"),
            ffnIn: try b(R * D, "ffnIn"), mixOut: try b(R * D, "mixOut"), ffnOut: try b(R * D, "ffnOut"),
            hidden: try b(R * D, "hidden"),
            gdpQKVG: try b(R * (config.gdpConvDim + config.gdpOutDim), "gdpQKVG"), gdpDB: try b(R * config.gdpDecayBetaDim, "gdpDB"),
            gdpConvOut: try b(R * config.gdpConvDim, "gdpConv"), gdpY: try b(R * config.gdpOutDim, "gdpY"),
            gdpNormed: try b(R * config.gdpOutDim, "gdpNormed"),
            mqaQKV: try b(R * config.mqaQKVSize, "mqaQKV"), mqaAttn: try b(R * config.numAttentionHeads * config.vHeadDim, "mqaAttn"),
            idxNormed: try b(R * D, "idxNormed"), idxQ: try b(R * idxQ, "idxQ"),
            idxW: try b(R * max(8, config.indexNHeads, config.mtp?.dsaHeads ?? 8), "idxW"),
            idxScores: try b(R * maxCtx, "idxScores"), sel: try b(R * maxIdxTop, "sel"),
            denseH: try b(R * max(config.intermediateSize, 1), "denseH"), moeLogits: try b(R * config.nRoutedExperts, "moeLogits"),
            moeIds: try b(R * kTop, "moeIds"), moeW: try b(R * kTop, "moeW"), moeSlotIds: try b(R * kTop, "moeSlots"),
            routedIn: try b(R * config.moeLatentSize, "routedIn"), routedRot: try b(R * config.moeLatentSize, "routedRot"),
            moeH: try b(R * kTop * config.moeIntermediateSize, "moeH"),
            routedOut: try b(R * config.moeLatentSize, "routedOut"), routedNormed: try b(R * config.moeLatentSize, "routedNormed"),
            sharedH: try b(R * config.moeIntermediateSize * config.nSharedExperts, "sharedH"),
            partMax: try b(partsN, "pmax"), partIdx: try b(partsN, "pidx"), partSum: try b(partsN, "psum"),
            outIdx: try b(2 * R, "outIdx"), outProb: try b(2 * R, "outProb"), logits: try b(config.vocabSize, "logits"),
            verifyCand: try b(8 * 4096, "verifyCand"), lmHeadGroups: try b(128, "lmHeadGroups"), draftLogits: try b(R, "draftLogits"),
            moeGroup: try b(MoEGroupTable.byteCount(maxSlots: R * kTop, maxTok: R) / 4 + 1, "moeGroup"),
            moePart: try b(R * kTop * config.moeLatentSize, "moePart"),
            mtpE: try b(R * D, "mtpE"), mtpCat: try b(R * 2 * D, "mtpCat"), mtpX: try b(R * D, "mtpX"),
            mtpResid: try b(R * D, "mtpResid"), mtpTmp: try b(R * D, "mtpTmp"), mtpOut: try b(R * D, "mtpOut"),
            mtpPrev: try b(D, "mtpPrev"), mtpRootPrev: try b(D, "mtpRootPrev"))
        moeTable = MoEGroupTable.carve(scratch.moeGroup, maxSlots: R * kTop, maxTok: R)

        // Precompute per-group (g=64) lm_head scale² column energy (~0.2 ms, 352 bytes) for zero-RAM Sub-K FastVerifyHead.
        if case .affine(let hBits, let scl, _) = head.kind, hBits == 4, D % 64 == 0, D / 64 > 32, config.vocabSize >= 4096 {
            let nGrp = D / 64
            let V = config.vocabSize
            let sampleRows = min(V, 4096)
            let rowStep = max(1, V / sampleRows)
            let sPtr = scl.pointer(as: UInt16.self)
            var energy = [Float](repeating: 0, count: nGrp)
            var r = 0
            while r < V {
                let base = r * nGrp
                for g in 0..<nGrp {
                    let s = BF16.toFloat(sPtr[base + g])
                    energy[g] += s * s
                }
                r += rowStep
            }
            let mean = max(1e-12, energy.reduce(0, +) / Float(nGrp))
            let buf = try ctx.makeBuffer(length: nGrp * 4, label: "lmHeadColEnergy")
            let dst = buf.contents().assumingMemoryBound(to: Float.self)
            for g in 0..<nGrp { dst[g] = energy[g] / mean }
            lmHeadColEnergy = buf
        } else {
            lmHeadColEnergy = nil
        }

        if options.pinResidency {
            var pins = weights.allBuffers
            if let scs = sharedCold { pins.append(scs.buffer) }
            for l in layers { if case .streamed(let s, _) = l.moe?.experts { pins.append(s.slab.buffer) } }
            ctx.makeResident(pins)
            pinnedBuffers = pins
        }
    }

    /// Unpin this engine's weights from the shared residency set. Idempotent; also called from `deinit`.
    /// Acquires `generationLock` so any in-flight generation finishes cleanly before residency is released.
    public func releaseResources() {
        generationLock.lock()
        defer { generationLock.unlock() }
        isReleased = true
        releaseFastDraftHead()
        releaseDenseShadows()
        guard !pinnedBuffers.isEmpty else { return }
        context.removeResident(pinnedBuffers)
        pinnedBuffers = []
    }

    // MARK: Fast draft head (lazy, runtime toggle)

    /// Bytes held by the fast draft head (0 when not built).
    public var fastDraftHeadBytes: Int { fastHead?.bytes ?? 0 }
    public var isFastDraftHeadBuilt: Bool { fastHead != nil }
    /// Seconds the last fast-draft-head build took.
    public var fastDraftHeadBuildSeconds: Double { fastHead?.buildSeconds ?? 0 }

    /// Build (on the GPU, from the already-loaded official 8-bit or 4-bit `lm_head`, which is never modified) or release
    /// the draft-only screening head. Never reloads the model. No-op (returns false) for other head precisions.
    @discardableResult
    public func setFastDraftHead(_ enabled: Bool) throws -> Bool {
        if !enabled { releaseFastDraftHead(); return false }
        if fastHead != nil { return true }
        guard case .affine(let srcBits, let scl, let bia) = head.kind, srcBits == 8 || srcBits == 4 else { return false }
        let t0 = DispatchTime.now().uptimeNanoseconds
        let fullV = config.vocabSize, D = config.hiddenSize
        let bits = (srcBits == 4) ? (options.fastDraftHeadBits == 1 ? 1 : 2)
                                  : (options.fastDraftHeadBits == 4 ? 4 : (options.fastDraftHeadBits == 1 ? 1 : 2))
        let V = (options.fastDraftHeadVocabLimit > 0 && options.fastDraftHeadVocabLimit < fullV)
            ? options.fastDraftHeadVocabLimit : fullV
        let passes = max(1, options.fastDraftHeadPasses), cands = max(1, min(8, options.fastDraftHeadCandidates))
        let w = try context.makeBuffer(length: V * D * bits / 8, label: "fastDraftHead.weight")
        let sc = try context.makeBuffer(length: V * (D / 64) * 2, label: "fastDraftHead.scales")
        let bi = try context.makeBuffer(length: V * (D / 64) * 2, label: "fastDraftHead.biases")
        let rowsTG = KernelEncoder.shortlistRowsPerTG(bits: bits, passes: passes)
        let nCand = (V + rowsTG - 1) / rowsTG * cands
        let draftV = V
        let draftNCand = nCand
        let maxExtra = draftV < fullV ? 512 : 0
        let cand = try context.makeBuffer(length: (nCand + maxExtra) * 4, label: "fastDraftHead.cand")
        let draftCand = try context.makeBuffer(length: (draftNCand + maxExtra) * 4, label: "fastDraftHead.draftCand")
        try context.run { e in
            try e.lmHeadRequant(srcWeight: head.weight, srcScales: scl, srcBiases: bia, dstWeight: BufferRef(w),
                                dstScales: BufferRef(sc), dstBiases: BufferRef(bi), rows: V, inDim: D, bits: bits,
                                iters: 3, srcBits: srcBits)
        }
        let f = FastDraftHead(bits: bits, passes: passes, cands: cands, vocabLimit: V, nCand: nCand,
                              draftVocabLimit: draftV, draftNCand: draftNCand, maxExtraCands: maxExtra,
                              weight: w, scales: sc, biases: bi, cand: cand, draftCand: draftCand,
                              buildSeconds: Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9)
        if options.pinResidency { context.makeResident(f.buffers) }
        fastHead = f
        return true
    }

    private func releaseFastDraftHead() {
        guard let f = fastHead else { return }
        if options.pinResidency { context.removeResident(f.buffers) }
        fastHead = nil
    }

    // MARK: Opt-in runtime GPU dense weight shadow (never touches official weights on disk)

    public var denseShadowBytes: Int { shadowBuffers.reduce(0) { $0 + $1.length } }
    public private(set) var denseShadowBuildSeconds: Double = 0

    /// Build or release runtime 2-bit / 3-bit GPU shadows for `shared_experts` and/or `GDP.wqkv_gate` from the
    /// already-loaded official 4-bit weights. Live toggleable (`0` restores official 4-bit instantly).
    public func setDenseShadow(sharedBits: Int, gdpBits: Int) throws {
        let sb = (sharedBits == 2 || sharedBits == 3) ? sharedBits : 0
        let gb = (gdpBits == 2 || gdpBits == 3) ? gdpBits : 0
        if sb == shadowSharedBits && gb == shadowGDPBits { return }
        releaseDenseShadows()
        guard sb != 0 || gb != 0 else { return }
        let t0 = DispatchTime.now().uptimeNanoseconds
        var jobs: [(src: Linear, dstW: MTLBuffer, dstS: MTLBuffer, dstB: MTLBuffer, bits: Int)] = []
        var newBufs: [MTLBuffer] = []

        func allocShadow(for lin: Linear, bits: Int, label: String) throws -> Linear? {
            guard case .affine(let srcBits, _, _) = lin.kind, srcBits == 4, lin.inDim % 64 == 0 else { return nil }
            let nGrp = lin.inDim / 64
            let wBytes = bits == 3 ? (lin.outDim * nGrp * 6 * 4) : (lin.outDim * lin.inDim * bits / 8)
            let sbBytes = lin.outDim * nGrp * 2
            let w = try context.makeBuffer(length: wBytes, label: "\(label).q\(bits).w")
            let s = try context.makeBuffer(length: sbBytes, label: "\(label).q\(bits).s")
            let b = try context.makeBuffer(length: sbBytes, label: "\(label).q\(bits).b")
            newBufs.append(contentsOf: [w, s, b])
            jobs.append((lin, w, s, b, bits))
            return Linear(weight: BufferRef(w),
                          kind: .affine(bits: bits, scales: BufferRef(s), biases: BufferRef(b)),
                          inDim: lin.inDim, outDim: lin.outDim, byteCount: wBytes + 2 * sbBytes)
        }

        for layer in layers {
            let idx = layer.spec.index
            if sb != 0, let m = layer.moe {
                if let w1 = try allocShadow(for: m.sharedW1, bits: sb, label: "L\(idx).sh.w1") { shadowSharedW1[idx] = w1 }
                if let w2 = try allocShadow(for: m.sharedW2, bits: sb, label: "L\(idx).sh.w2") { shadowSharedW2[idx] = w2 }
            }
            if gb != 0, let g = layer.gdp {
                if let q = try allocShadow(for: g.wqkvg, bits: gb, label: "L\(idx).gdp.wqkvg") { shadowGDPWqkvg[idx] = q }
            }
        }
        if !jobs.isEmpty {
            try context.run { e in
                for j in jobs {
                    guard case .affine(_, let ss, let sb_) = j.src.kind else { continue }
                    if j.bits == 3 {
                        try e.denseRequantQ4ToQ3(srcWeight: j.src.weight, srcScales: ss, srcBiases: sb_,
                                                 dstWeight: BufferRef(j.dstW), dstScales: BufferRef(j.dstS),
                                                 dstBiases: BufferRef(j.dstB), rows: j.src.outDim, inDim: j.src.inDim, iters: 3)
                    } else {
                        try e.lmHeadRequant(srcWeight: j.src.weight, srcScales: ss, srcBiases: sb_,
                                            dstWeight: BufferRef(j.dstW), dstScales: BufferRef(j.dstS),
                                            dstBiases: BufferRef(j.dstB), rows: j.src.outDim, inDim: j.src.inDim,
                                            bits: j.bits, iters: 3, srcBits: 4)
                    }
                }
            }
        }
        shadowBuffers = newBufs
        shadowSharedBits = sb
        shadowGDPBits = gb
        if options.pinResidency && !newBufs.isEmpty { context.makeResident(newBufs) }
        denseShadowBuildSeconds = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
    }

    private func releaseDenseShadows() {
        if options.pinResidency && !shadowBuffers.isEmpty { context.removeResident(shadowBuffers) }
        shadowBuffers = []
        shadowSharedW1.removeAll()
        shadowSharedW2.removeAll()
        shadowGDPWqkvg.removeAll()
        shadowSharedBits = 0
        shadowGDPBits = 0
    }

    deinit { releaseResources() }

    // MARK: State

    /// Clear KV caches and recurrent states.
    public func reset() {
        position = 0
        mtpPosition = 0
        pendingReplayRows = nil
        pendingHistoryRow = nil
        pendingConvKeep = nil
        pendingConvBranchStart = 1
        pendingTreeReplay = nil
        pendingMQATreeCopy = nil
        invalidateLive()
        for l in layers {
            if let g = l.gdp {
                memset(g.convState.contents(), 0, g.convState.length)
                memset(g.state.contents(), 0, g.state.length)
            }
        }
    }

    // MARK: HotSession prefix cache

    private func invalidateLive() {
        liveTokens = []
        liveMTPAligned = false
        sessionPool.setLiveTokens(0)
    }

    /// Prefix-cache counters (thread-safe; readable while a request runs).
    public var hotSessionStats: HotSessionStats { sessionPool.stats }

    /// Buffers (and byte counts) of a snapshot covering `rows` trunk tokens, `mtpRows` MTP KV rows and `pendingRows`
    /// hidden rows awaiting their MTP feed. Shared by capture / restore / file validation.
    private func snapshotLayout(rows: Int, mtpRows: Int, pendingRows: Int) -> [(MTLBuffer, Int)] {
        let c = config
        var out: [(MTLBuffer, Int)] = []
        func kv(_ a: MQALayer, _ n: Int) {
            out.append((a.kCache, n * c.headDim * 4))
            out.append((a.vCache, n * c.vHeadDim * 4))
            if let ix = a.indexer { out.append((ix.keyCache, n * ix.dim * 4)) }
        }
        for l in layers {
            if let g = l.gdp { out.append((g.convState, g.convState.length)); out.append((g.state, g.state.length)) }
            if let a = l.mqa { kv(a, rows) }
        }
        if let m = mtp { kv(m.mqa, mtpRows) }
        out.append((scratch.hidden, pendingRows * c.hiddenSize * 4))
        return out
    }

    /// Run a pending GDP replay or lazy GPU history/conv restore so the recurrent state buffers hold the committed state.
    private func flushPendingReplay() throws {
        guard pendingReplayRows != nil || pendingHistoryRow != nil || pendingConvKeep != nil
            || pendingTreeReplay != nil || pendingMQATreeCopy != nil else { return }
        let s = try makeSession()
        try encodePendingReplay(s)
        try s.end()
        gpuSecondsTotal += s.gpuSeconds
    }

    /// CPU copy of the current state, which must hold exactly `tokens` (GPU idle; buffers are shared storage).
    func captureSnapshot(kind: SessionSnapshot.Kind, tokens: [Int], mtpAligned: Bool) throws -> SessionSnapshot {
        precondition(tokens.count == position, "snapshot tokens (\(tokens.count)) != position (\(position))")
        try flushPendingReplay()
        let aligned = mtpAligned && mtp != nil
        let mtpRows = aligned ? mtpPosition : 0
        let layout = snapshotLayout(rows: position, mtpRows: mtpRows, pendingRows: aligned ? position - mtpPosition : 0)
        let blobs = layout.map { Data(bytes: $0.0.contents(), count: $0.1) }
        return SessionSnapshot(kind: kind, tokens: tokens, mtpPosition: mtpRows, mtpAligned: aligned, blobs: blobs)
    }

    /// Copy a snapshot back into the GPU buffers (validated against this engine's layout before anything changes).
    func restoreSnapshot(_ s: SessionSnapshot) throws {
        guard s.tokens.count < options.maxContext, s.mtpPosition <= s.tokens.count else {
            throw SessionFileError.corrupt("\(s.tokens.count) tokens exceed context \(options.maxContext)")
        }
        let layout = snapshotLayout(rows: s.tokens.count, mtpRows: s.mtpPosition, pendingRows: s.pendingMTPRows)
        guard layout.count == s.blobs.count, zip(layout, s.blobs).allSatisfy({ $0.0.1 == $0.1.count }),
              s.pendingMTPRows <= maxRows, !s.mtpAligned || mtp != nil else {
            throw SessionFileError.corrupt("state layout does not match this engine")
        }
        pendingReplayRows = nil
        pendingHistoryRow = nil
        pendingConvKeep = nil
        pendingConvBranchStart = 1
        pendingTreeReplay = nil
        pendingMQATreeCopy = nil
        for ((buf, n), blob) in zip(layout, s.blobs) where n > 0 {
            blob.withUnsafeBytes { _ = memcpy(buf.contents(), $0.baseAddress!, n) }
        }
        position = s.tokens.count
        mtpPosition = s.mtpPosition
        liveTokens = s.tokens
        liveMTPAligned = s.mtpAligned
    }

    /// Position the engine at the longest exactly reusable prefix of `prompt`: the live GPU state in place (zero copy)
    /// or a restored pool snapshot; otherwise reset. The displaced live state is snapshotted into the pool first.
    private func resumeFromCache(_ prompt: [Int], requireMTP: Bool) throws -> (tokens: Int, source: String) {
        if !liveTokens.isEmpty, liveTokens.count < prompt.count, !requireMTP || liveMTPAligned, prompt.starts(with: liveTokens) {
            sessionPool.record(live: true, cached: liveTokens.count)
            return (liveTokens.count, "live")
        }
        if !liveTokens.isEmpty {
            sessionPool.insert(try captureSnapshot(kind: .session, tokens: liveTokens, mtpAligned: liveMTPAligned))
        }
        if let s = sessionPool.bestMatch(for: prompt, requireMTP: requireMTP) {
            try restoreSnapshot(s)
            sessionPool.record(pool: true, cached: s.tokens.count)
            return (s.tokens.count, "pool")
        }
        reset()
        sessionPool.record(cached: 0)
        return (0, "")
    }

    /// FNV-1a of the model config + MTP presence: `.m5session` files only load into an identical engine layout.
    var sessionChecksum: UInt64 {
        let enc = JSONEncoder()
        enc.outputFormatting = .sortedKeys
        let cfg = (try? enc.encode(config)) ?? Data()
        return SessionFile.fnv1a(Array(cfg) + Array("|mtp=\(mtp != nil)|layers=\(layers.count)".utf8))
    }

    /// Serialize the live session (tokens + full GPU state) to a `.m5session` file (atomic write).
    public func saveSession(to path: String) throws {
        generationLock.lock(); defer { generationLock.unlock() }
        guard !liveTokens.isEmpty else { throw SessionFileError.noLiveSession }
        let s = try captureSnapshot(kind: .session, tokens: liveTokens, mtpAligned: liveMTPAligned)
        try SessionFile.encode(s, checksum: sessionChecksum).write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    /// Restore a `.m5session` file as the live session (magic / version / config checksum / layout checked first).
    /// The current live session is kept in the pool. Returns the restored token sequence.
    @discardableResult
    public func loadSession(from path: String) throws -> [Int] {
        generationLock.lock(); defer { generationLock.unlock() }
        let s = try SessionFile.decode(try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe),
                                       checksum: sessionChecksum)
        if !liveTokens.isEmpty {
            sessionPool.insert(try captureSnapshot(kind: .session, tokens: liveTokens, mtpAligned: liveMTPAligned))
        }
        try restoreSnapshot(s)
        sessionPool.setLiveTokens(liveTokens.count)
        return s.tokens
    }

    public var expertCacheMetrics: CacheMetrics? {
        var total: CacheMetrics?
        for l in layers {
            if case .streamed(let s, _) = l.moe?.experts { total = (total ?? CacheMetrics()) + s.cache.snapshot }
        }
        return total
    }

    /// Save warm hot-expert lists per streamed layer to a compact JSON file (eliminates cold-start thrashing).
    public func saveWarmExperts(to path: String) throws {
        var map: [String: [Int]] = [:]
        for l in layers {
            if case .streamed(let s, _) = l.moe?.experts {
                map[String(s.layerIdx)] = s.residentExpertsByHeat()
            }
        }
        let data = try JSONEncoder().encode(map)
        try data.write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    /// Preload warm hot-expert lists into each streamed layer's LFRU hot slab.
    public func loadWarmExperts(from path: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        let map = try JSONDecoder().decode([String: [Int]].self, from: data)
        for l in layers {
            if case .streamed(let s, _) = l.moe?.experts, let ids = map[String(s.layerIdx)] {
                try s.warmLoad(experts: ids)
            }
        }
    }

    // MARK: Encoding helpers

    /// Command-buffer session configured for the current per-request kernel selection.
    func makeSession() throws -> GPUSession {
        try GPUSession(context, lowLatency: lowLatency, qmvMaxRows: fastMoEKernel ? 4 : 8,
                       fastQMV: fastMoEKernel, useTiledQMM: fastMoEKernel, halfQ4Math: fastHalfMath)
    }

    @inline(__always) func ref(_ b: MTLBuffer, floats: Int = 0) -> BufferRef { BufferRef(b, offset: floats * 4) }

    func writeTokens(_ tokens: [Int32], to b: MTLBuffer) {
        tokens.withUnsafeBytes { _ = memcpy(b.contents(), $0.baseAddress!, $0.count) }
    }

    func encodeEmbed(_ s: GPUSession, tokens: BufferRef, out: BufferRef, rows T: Int) throws {
        let D = config.hiddenSize
        switch embed.kind {
        case .affine(let bits, let sc, let bi):
            try s.ke.embedAffine(tokens: tokens, weight: embed.weight, scales: sc, biases: bi, out: out, nTokens: T,
                                 dim: D, bits: bits, groupSize: 64)
        case .bf16:
            try s.ke.embedBF16(tokens: tokens, weight: embed.weight, out: out, nTokens: T, dim: D)
        }
    }

    /// Main trunk for `T` tokens at `position`; writes `hidden [T, D]`.
    /// When `treeSplit > 0`, rows `0..<treeSplit` form branch A (`x0, a1..`) and rows `treeSplit..<T` form branch B (`b1..`) forked from `x0`.
    func encodeForward(_ s: GPUSession, rows T: Int, capture: Bool, treeSplit: Int = 0,
                       hook: ((_ stage: String, _ session: GPUSession) throws -> Void)? = nil) throws {
        let c = config
        let D = c.hiddenSize, S = c.numResidualStreams
        let sc = scratch
        try encodePendingReplay(s)
        try encodeEmbed(s, tokens: ref(sc.tokens), out: ref(sc.h), rows: T)
        try hook?("embed", s)
        try s.ke.broadcastStreams(h: ref(sc.h), streams: ref(sc.streams), rows: T, streamsCount: S, dim: D)
        var sharedSel: Int? = nil
        for layer in layers {
            // 1. Zero-Sync Resident-Only GPU-Direct Fast Path (`expertCacheBias < 0` during warm decode):
            // Routes directly among hot-slab experts on GPU via `slotLUT` (writing slot indices to `moeIds`),
            // executing the entire 87-layer forward in ONE Metal command buffer with ZERO CPU syncs & ZERO preads!
            if allowZeroSyncResident && expertCacheBias < 0,
               let m = layer.moe, let sr = m.shortcutRead, let sn = m.shortcutNorm,
               let fwr = layer.ffnWR, let pn = layer.postNorm,
               case .streamed(let st, let signs) = m.experts, st.slab.layout.mode == "oqh2",
               st.isCacheWarm, let (sgn1, sgn2) = signs {
                let K = c.numExpertsPerTok, L = c.moeLatentSize, I = c.moeIntermediateSize
                let lim = c.activationTanhClampScale
                let slab = st.slab, rec = slab.recordBytes, lay = slab.layout
                guard let w1w = slab.segmentRef("w1.weight"), let w1rs = slab.segmentRef("w1.rscale"),
                      let w2w = slab.segmentRef("w2.weight"), let w2rs = slab.segmentRef("w2.rscale") else {
                    throw SafetensorsError.missingTensor("packed oqh2 layer \(st.layerIdx) segments/signs")
                }
                let rowIdx = slab.segmentRef("w1.row_idx")
                let packedRows = lay.packedHiddenDims ?? I
                try s.ke.wideRead2RMS(streams: ref(sc.streams), readLogit1: layer.attnWR.read, weight1: layer.inputNorm,
                                      readLogit2: sr, weight2: sn, out1: ref(sc.mixIn), out2: ref(sc.shortIn),
                                      rows: T, streamsCount: S, dim: D, eps: eps)
                if let g = layer.gdp {
                    try encodeGDP(s, g, layerIdx: layer.spec.index, rows: T, capture: capture, treeSplit: treeSplit)
                } else if let a = layer.mqa {
                    try encodeMQA(s, a, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: position, sharedSel: &sharedSel, treeSplit: treeSplit)
                }
                try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.mixOut), writeLogit: layer.attnWR.write,
                                   retentionLogit: layer.attnWR.retention, rows: T, streamsCount: S, dim: D,
                                   maxForget: c.wideResidualMaxForget)
                try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                                     rows: T, streamsCount: S, dim: D, eps: eps)
                try m.gate.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.moeLogits), rows: T)
                // Layer-adaptive MoE budget when `routerMaxK > 0`: protect early pruned layers (2-3x cheaper!) with +1
                // active expert and the edge boundary MoE layers (first 2 & final 2) with +2 active experts & J>=2,
                // keeping unique experts compact (~5.5-6.5) across the 18 heavy unpruned middle layers.
                let isEdge = (layer.spec.index <= 4) || (layer.spec.index >= c.numHiddenLayers - 5)
                let isEarlyPruned = (rowIdx != nil)
                let layerMaxK = routerMaxK > 0 ? min(K, routerMaxK + (isEdge ? 2 : (isEarlyPruned ? 1 : 0))) : 0
                let layerMinK = routerMaxK > 0 ? min(layerMaxK, routerMinK + (isEdge ? 1 : 0)) : routerMinK
                let layerJ = (routerMaxK > 0 && isEdge) ? max(2, expertBlockExactJ) : expertBlockExactJ
                try s.ke.routerTopK(logits: ref(sc.moeLogits), bias: m.routerBias, outIds: ref(sc.moeIds), outWeights: ref(sc.moeW),
                                    rows: T, numExperts: c.nRoutedExperts, topK: K, scale: c.routedScalingFactor,
                                    sigmoid: c.scoringFunc == "sigmoid", biasOnLogits: c.routerBiasSpace == "logit",
                                    normTopK: c.normTopkProb, topP: routerTopP, minK: layerMinK,
                                    slotLUT: st.slotLUTRef, cacheBias: -1.0, exactTopJ: 0,
                                    blockBias: expertBlockBias, blockExactJ: layerJ, maxK: layerMaxK, treeSplit: treeSplit)
                try m.down.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.routedIn), rows: T)
                try s.ke.oqhHadamard256(x: ref(sc.routedIn), signs: sgn1, out: ref(sc.routedRot), rows: T, dim: L)
                let shW1 = shadowSharedW1[layer.spec.index] ?? m.sharedW1
                let shW2 = shadowSharedW2[layer.spec.index] ?? m.sharedW2
                try shW1.encode(s.ke, x: ref(sc.ffnIn), out: ref(sc.sharedH), rows: T)
                try s.ke.clampedReLU2(x: ref(sc.sharedH), out: ref(sc.sharedH), count: T * shW1.outDim, clamp: lim)
                try shW2.encode(s.ke, x: ref(sc.sharedH), out: ref(sc.ffnOut), rows: T, accumulate: false)
                var table: MoEGroupTable?
                if fastMoEKernel && T > 1 {
                    try s.ke.moeExpertGroup(indices: ref(sc.moeIds), scores: ref(sc.moeW), table: moeTable,
                                            nSlots: T * K, nTok: T)
                    table = moeTable
                }
                if rowIdx != nil { try s.ke.zeroF32(out: ref(sc.moeH), count: T * K * I) }
                try s.ke.oqh2W1Fast(x: ref(sc.routedRot), weight: w1w, rscale: w1rs, rowIdx: rowIdx,
                                    indices: ref(sc.moeIds), scores: ref(sc.moeW), out: ref(sc.moeH),
                                    inDim: L, outDim: I, packedRows: packedRows, topK: K, nTok: T, limit: lim,
                                    wStride: rec / 4, rsStride: rec / 2, idxStride: rowIdx != nil ? rec / 2 : 0,
                                    table: table, halfMath: fastHalfMath)
                try s.ke.oqhHadamard256(x: ref(sc.moeH), signs: sgn2, out: ref(sc.moeH), rows: T * K, dim: I, scores: ref(sc.moeW))
                try s.ke.oqh2W2Fast(h: ref(sc.moeH), weight: w2w, rscale: w2rs,
                                    indices: ref(sc.moeIds), scores: ref(sc.moeW), part: ref(sc.moePart),
                                    inDim: I, outDim: L, topK: K, nTok: T, wStride: rec / 4, rsStride: rec / 2,
                                    table: table, halfMath: fastHalfMath)
                try s.ke.moeWSumRMSNorm(part: ref(sc.moePart), scores: ref(sc.moeW), weight: m.expertNorm,
                                        raw: ref(sc.routedOut), out: ref(sc.routedNormed), rows: T, dim: L, topK: K, eps: eps)
                try m.up.encode(s.ke, x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T, accumulate: true)
                try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                   retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                                   maxForget: c.wideResidualMaxForget)
                try hook?("layer\(layer.spec.index)", s)
                continue
            }
            // 2. Shortcut-MoE full async GPU+NVMe overlap (100% exact): hoist router before GDP/MQA attention
            // and run cold NVMe pread(2)s concurrently with attention + wideWrite + down_proj + shared_experts!
            if asyncExpertOverlap, let m = layer.moe, let sr = m.shortcutRead, let sn = m.shortcutNorm,
               let fwr = layer.ffnWR, let pn = layer.postNorm,
               case .streamed(let st, let signs) = m.experts, st.slab.layout.mode == "oqh2",
               let (sgn1, sgn2) = signs {
                let K = c.numExpertsPerTok, L = c.moeLatentSize, I = c.moeIntermediateSize
                let lim = c.activationTanhClampScale
                try s.ke.wideRead2RMS(streams: ref(sc.streams), readLogit1: layer.attnWR.read, weight1: layer.inputNorm,
                                      readLogit2: sr, weight2: sn, out1: ref(sc.mixIn), out2: ref(sc.shortIn),
                                      rows: T, streamsCount: S, dim: D, eps: eps)
                try m.gate.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.moeLogits), rows: T)
                // Soft micro-refresh ONLY on periodic decode refresh rounds (never during prompt prefill!).
                let isSoftRefresh = (softRefreshActive && expertCacheBias < 0 && !allowZeroSyncResident && st.isCacheWarm)
                let useCB = (expertCacheBias > 0 && st.isCacheWarm) || isSoftRefresh
                let cbVal: Float = isSoftRefresh ? 3.5 : expertCacheBias
                let cbTopJ = isSoftRefresh ? 2 : expertCacheExactTopJ
                try s.ke.routerTopK(logits: ref(sc.moeLogits), bias: m.routerBias, outIds: ref(sc.moeIds), outWeights: ref(sc.moeW),
                                    rows: T, numExperts: c.nRoutedExperts, topK: K, scale: c.routedScalingFactor,
                                    sigmoid: c.scoringFunc == "sigmoid", biasOnLogits: c.routerBiasSpace == "logit",
                                    normTopK: c.normTopkProb, topP: routerTopP, minK: routerMinK,
                                    slotLUT: useCB ? st.slotLUTRef : nil,
                                    cacheBias: useCB ? cbVal : 0, exactTopJ: cbTopJ,
                                    blockBias: allowZeroSyncResident || expertCacheBias >= 0 || isSoftRefresh ? expertBlockBias : 0,
                                    blockExactJ: expertBlockExactJ, maxK: routerMaxK, treeSplit: treeSplit)
                try s.sync()

                let idsP = sc.moeIds.contents().assumingMemoryBound(to: Int32.self)
                let scP = sc.moeW.contents().assumingMemoryBound(to: Float.self)
                let slotsP = sc.moeSlotIds.contents().assumingMemoryBound(to: Int32.self)
                let allIds = Array(UnsafeBufferPointer(start: idsP, count: T * K))
                let allScores = Array(UnsafeBufferPointer(start: scP, count: T * K))

                let slab = st.slab, rec = slab.recordBytes, lay = slab.layout
                guard let w1w = slab.segmentRef("w1.weight"), let w1rs = slab.segmentRef("w1.rscale"),
                      let w2w = slab.segmentRef("w2.weight"), let w2rs = slab.segmentRef("w2.rscale") else {
                    throw SafetensorsError.missingTensor("packed oqh2 layer \(st.layerIdx) segments/signs")
                }
                let rowIdx = slab.segmentRef("w1.row_idx")
                let packedRows = lay.packedHiddenDims ?? I
                let coldSlab = st.sharedColdSlab
                let coldRec = coldSlab?.recordBytes ?? rec
                let cw1w = coldSlab?.segmentRef("w1.weight", layout: lay)
                let cw1rs = coldSlab?.segmentRef("w1.rscale", layout: lay)
                let cw1ri = coldSlab?.segmentRef("w1.row_idx", layout: lay)
                let cw2w = coldSlab?.segmentRef("w2.weight", layout: lay)
                let cw2rs = coldSlab?.segmentRef("w2.rscale", layout: lay)
                let hotLimit: Int? = coldSlab != nil ? st.hotSlots : nil

                if st.coldMissCount(for: allIds, scores: allScores) <= st.coldSlots {
                    let (mapped, jobs) = try st.planResolve(expertIds: allIds, scores: allScores, forcePromote: prefillForcePromote)
                    for i in 0..<mapped.count { slotsP[i] = mapped[i] }
                    // Start NVMe preads asynchronously right before encoding CB_B!
                    let ioHandle = st.streamer.loadAsync(layer: st.layerIdx, jobs: jobs, hotSlab: slab, coldSlab: coldSlab)

                    // CB_B: GDP/MQA attention + wideWrite + ffnWR + m.down + Hadamard + shared_experts (overlaps pread!)
                    if let g = layer.gdp {
                        try encodeGDP(s, g, layerIdx: layer.spec.index, rows: T, capture: capture, treeSplit: treeSplit)
                    } else if let a = layer.mqa {
                        try encodeMQA(s, a, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: position, sharedSel: &sharedSel, treeSplit: treeSplit)
                    }
                    try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.mixOut), writeLogit: layer.attnWR.write,
                                       retentionLogit: layer.attnWR.retention, rows: T, streamsCount: S, dim: D,
                                       maxForget: c.wideResidualMaxForget)
                    try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                                         rows: T, streamsCount: S, dim: D, eps: eps)
                    try m.down.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.routedIn), rows: T)
                    try s.ke.oqhHadamard256(x: ref(sc.routedIn), signs: sgn1, out: ref(sc.routedRot), rows: T, dim: L)
                    let shW1 = shadowSharedW1[layer.spec.index] ?? m.sharedW1
                    let shW2 = shadowSharedW2[layer.spec.index] ?? m.sharedW2
                    try shW1.encode(s.ke, x: ref(sc.ffnIn), out: ref(sc.sharedH), rows: T)
                    try s.ke.clampedReLU2(x: ref(sc.sharedH), out: ref(sc.sharedH), count: T * shW1.outDim, clamp: lim)
                    try shW2.encode(s.ke, x: ref(sc.sharedH), out: ref(sc.ffnOut), rows: T, accumulate: false)
                    // Only split the command buffer when there are actual NVMe preads in flight!
                    if let io = ioHandle {
                        try s.commitAsync()
                        try io.wait()
                    }

                    // CB_C: routed oQh2 experts + wsum/norm + m.up(accumulate into ffnOut) + ffnWR.wideWrite
                    var table: MoEGroupTable?
                    if fastMoEKernel && T > 1 {
                        try s.ke.moeExpertGroup(indices: ref(sc.moeSlotIds), scores: ref(sc.moeW), table: moeTable,
                                                nSlots: T * K, nTok: T)
                        table = moeTable
                    }
                    if rowIdx != nil { try s.ke.zeroF32(out: ref(sc.moeH), count: T * K * I) }
                    try s.ke.oqh2W1Fast(x: ref(sc.routedRot), weight: w1w, rscale: w1rs, rowIdx: rowIdx,
                                        indices: ref(sc.moeSlotIds), scores: ref(sc.moeW), out: ref(sc.moeH),
                                        inDim: L, outDim: I, packedRows: packedRows, topK: K, nTok: T, limit: lim,
                                        wStride: rec / 4, rsStride: rec / 2, idxStride: rowIdx != nil ? rec / 2 : 0,
                                        table: table, hotSlots: hotLimit, coldWeight: cw1w, coldRscale: cw1rs,
                                        coldRowIdx: cw1ri, coldWStride: coldRec / 4, coldRSStride: coldRec / 2,
                                        coldIdxStride: cw1ri != nil ? coldRec / 2 : 0, halfMath: fastHalfMath)
                    try s.ke.oqhHadamard256(x: ref(sc.moeH), signs: sgn2, out: ref(sc.moeH), rows: T * K, dim: I, scores: ref(sc.moeW))
                    try s.ke.oqh2W2Fast(h: ref(sc.moeH), weight: w2w, rscale: w2rs,
                                        indices: ref(sc.moeSlotIds), scores: ref(sc.moeW), part: ref(sc.moePart),
                                        inDim: I, outDim: L, topK: K, nTok: T, wStride: rec / 4, rsStride: rec / 2,
                                        table: table, hotSlots: hotLimit, coldWeight: cw2w, coldRscale: cw2rs,
                                        coldWStride: coldRec / 4, coldRSStride: coldRec / 2, halfMath: fastHalfMath)
                    try s.ke.moeWSumRMSNorm(part: ref(sc.moePart), scores: ref(sc.moeW), weight: m.expertNorm,
                                            raw: ref(sc.routedOut), out: ref(sc.routedNormed), rows: T, dim: L, topK: K, eps: eps)
                    try m.up.encode(s.ke, x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T, accumulate: true)
                    try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                       retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                                       maxForget: c.wideResidualMaxForget)
                    try hook?("layer\(layer.spec.index)", s)
                    continue
                }
            }
            if let m = layer.moe, let sr = m.shortcutRead, let sn = m.shortcutNorm {
                try s.ke.wideRead2RMS(streams: ref(sc.streams), readLogit1: layer.attnWR.read, weight1: layer.inputNorm,
                                      readLogit2: sr, weight2: sn, out1: ref(sc.mixIn), out2: ref(sc.shortIn),
                                      rows: T, streamsCount: S, dim: D, eps: eps)
            } else {
                try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: layer.attnWR.read, weight: layer.inputNorm,
                                     out: ref(sc.mixIn), rows: T, streamsCount: S, dim: D, eps: eps)
            }
            if let g = layer.gdp {
                try encodeGDP(s, g, layerIdx: layer.spec.index, rows: T, capture: capture, treeSplit: treeSplit)
            } else if let a = layer.mqa {
                try encodeMQA(s, a, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: position, sharedSel: &sharedSel, treeSplit: treeSplit)
            }
            try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.mixOut), writeLogit: layer.attnWR.write,
                               retentionLogit: layer.attnWR.retention, rows: T, streamsCount: S, dim: D,
                               maxForget: c.wideResidualMaxForget)
            if let fwr = layer.ffnWR, let pn = layer.postNorm {
                try encodeFFN(s, layer, fwr: fwr, postNorm: pn, rows: T, treeSplit: treeSplit)
            }
            try hook?("layer\(layer.spec.index)", s)
        }
        try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: readout, weight: finalNorm, out: ref(sc.hidden),
                             rows: T, streamsCount: S, dim: D, eps: eps)
    }

    func encodeFFN(_ s: GPUSession, _ layer: DecoderLayer, fwr: WideRes, postNorm pn: BufferRef, rows T: Int, treeSplit: Int = 0) throws {
        let c = config
        let D = c.hiddenSize, S = c.numResidualStreams
        let sc = scratch
        try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                             rows: T, streamsCount: S, dim: D, eps: eps)
        if let (w1, w2) = layer.dense {
            try w1.encode(s.ke, x: ref(sc.ffnIn), out: ref(sc.denseH), rows: T)
            try s.ke.clampedReLU2(x: ref(sc.denseH), out: ref(sc.denseH), count: T * w1.outDim, clamp: c.activationTanhClampScale)
            try w2.encode(s.ke, x: ref(sc.denseH), out: ref(sc.ffnOut), rows: T)
        } else if let m = layer.moe {
            try encodeMoE(s, m, ffnIn: ref(sc.ffnIn), shortIn: ref(m.shortcutRead != nil ? sc.shortIn : sc.ffnIn),
                          out: ref(sc.ffnOut), rows: T, layerIdx: layer.spec.index, treeSplit: treeSplit)
        }
        try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                           retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D, maxForget: c.wideResidualMaxForget)
    }

    func encodeGDP(_ s: GPUSession, _ g: GDPLayer, layerIdx: Int, rows T: Int, capture: Bool, treeSplit: Int = 0) throws {
        let c = config
        let sc = scratch
        let C = c.gdpConvDim, OD = c.gdpOutDim, W = C + OD, K = c.linearConvKernelDim
        // Tree rounds always use post-t0 snapshot (`store = 4`) + replay (`wideConvOut`, `wideDB`).
        let replay = capture && (T > historyRows || treeSplit > 0)
        let convOut = replay ? ref(g.wideConvOut) : ref(sc.gdpConvOut)
        let db = replay ? ref(g.wideDB) : ref(sc.gdpDB)
        let wqkvg = shadowGDPWqkvg[layerIdx] ?? g.wqkvg
        try wqkvg.encode(s.ke, x: ref(sc.mixIn), out: ref(sc.gdpQKVG), rows: T)
        try g.wdb.encode(s.ke, x: ref(sc.mixIn), out: db, rows: T)
        if capture {
            if K > 1 {
                try s.ke.copyRows(src: ref(g.convState), dst: ref(g.convBackup), rows: K - 1, cols: C, srcStride: C, dstStride: C)
            }
            try s.ke.copyRows(src: ref(sc.gdpQKVG), dst: ref(g.convInputSave), rows: T, cols: C, srcStride: W, dstStride: C)
        }
        try s.ke.gdpConv1dSiLU(convState: ref(g.convState), x: ref(sc.gdpQKVG), weight: g.conv, out: convOut,
                               channels: C, seqLen: T, kernelSize: K, xStride: W, outStride: C, treeSplit: treeSplit)
        let storeMode: UInt32 = !capture ? 0 : (treeSplit > 0 ? 4 : (replay ? 2 : 1))
        let p = gdpParams(seqLen: T, store: storeMode, treeSplit: treeSplit)
        try s.ke.gdpRecurrence(qkv: convOut, decayBeta: db, aLog: g.aLog, dtBias: g.dtBias,
                               state: ref(g.state), y: ref(sc.gdpY), history: capture ? ref(replay ? g.snapshot : g.history) : nil,
                               params: p, dk: c.linearKeyHeadDim)
        try s.ke.rmsNormGated64(x: ref(sc.gdpY), gate: ref(sc.gdpQKVG, floats: C), weight: g.oNorm, out: ref(sc.gdpNormed),
                                rows: T, groups: OD / 64, eps: eps, xStride: OD, gateStride: W, outStride: OD)
        try g.oProj.encode(s.ke, x: ref(sc.gdpNormed), out: ref(sc.mixOut), rows: T)
    }

    func gdpParams(seqLen T: Int, store: UInt32, treeSplit: Int = 0) -> GDPParams {
        let c = config
        return GDPParams(seqLen: UInt32(T), nHeads: UInt32(c.linearNumValueHeads), dv: UInt32(c.linearValueHeadDim),
                         hSteps: UInt32(c.linearNumHouseholder), qkvStride: UInt32(c.gdpConvDim), qOff: 0, kOff: UInt32(c.gdpQDim),
                         vOff: UInt32(c.gdpQDim + c.gdpKDim), dbStride: UInt32(c.gdpDecayBetaDim), yStride: UInt32(c.gdpOutDim),
                         storeHistory: store, hasLowerBound: c.linearDecayLowerBound != nil ? 1 : 0,
                         lowerBound: c.linearDecayLowerBound ?? 0, treeSplit: UInt32(treeSplit))
    }

    /// Restore `g.state` on GPU from `g.history[row]` (lazy exact rollback, avoiding 52MB CPU memcpy) or replay
    /// the accepted prefix of a wide/tree verify block from snapshots. Encoded lazily into the next trunk CB.
    func encodePendingReplay(_ s: GPUSession) throws {
        if let copy = pendingMQATreeCopy {
            pendingMQATreeCopy = nil
            let HD = config.headDim, VD = config.vHeadDim
            for l in layers {
                guard let a = l.mqa else { continue }
                try s.ke.copyRows(src: ref(a.kCache, floats: (copy.base + copy.srcOff) * HD),
                                  dst: ref(a.kCache, floats: (copy.base + 1) * HD),
                                  rows: copy.count, cols: HD, srcStride: HD, dstStride: HD)
                try s.ke.copyRows(src: ref(a.vCache, floats: (copy.base + copy.srcOff) * VD),
                                  dst: ref(a.vCache, floats: (copy.base + 1) * VD),
                                  rows: copy.count, cols: VD, srcStride: VD, dstStride: VD)
                if let ix = a.indexer {
                    try s.ke.copyRows(src: ref(ix.keyCache, floats: (copy.base + copy.srcOff) * ix.dim),
                                      dst: ref(ix.keyCache, floats: (copy.base + 1) * ix.dim),
                                      rows: copy.count, cols: ix.dim, srcStride: ix.dim, dstStride: ix.dim)
                }
            }
        }
        if let keep = pendingConvKeep {
            pendingConvKeep = nil
            let bs = pendingConvBranchStart
            pendingConvBranchStart = 1
            let c = config, C = c.gdpConvDim, K = c.linearConvKernelDim
            if K > 1 {
                for l in layers {
                    guard let g = l.gdp else { continue }
                    for j in 0..<(K - 1) {
                        let r = keep + j
                        let srcBuf: BufferRef
                        if r < K - 1 {
                            srcBuf = ref(g.convBackup, floats: r * C)
                        } else if r == K - 1 {
                            srcBuf = ref(g.convInputSave, floats: 0)
                        } else {
                            let rowIdx = bs + (r - K)
                            srcBuf = ref(g.convInputSave, floats: rowIdx * C)
                        }
                        try s.ke.copyRows(src: srcBuf, dst: ref(g.convState, floats: j * C), rows: 1, cols: C, srcStride: C, dstStride: C)
                    }
                }
            }
        }
        if let row = pendingHistoryRow {
            pendingHistoryRow = nil
            let c = config
            let stateN = c.linearNumValueHeads * c.linearValueHeadDim * c.linearKeyHeadDim
            for l in layers {
                guard let g = l.gdp else { continue }
                try s.ke.copyRows(src: ref(g.history, floats: row * stateN), dst: ref(g.state),
                                  rows: 1, cols: stateN, srcStride: stateN, dstStride: stateN)
            }
        }
        if let tr = pendingTreeReplay {
            pendingTreeReplay = nil
            let C = config.gdpConvDim, DB = config.gdpDecayBetaDim
            let p = gdpParams(seqLen: tr.count, store: 3)
            for l in layers {
                guard let g = l.gdp else { continue }
                try s.ke.gdpRecurrence(qkv: ref(g.wideConvOut, floats: tr.startRow * C),
                                       decayBeta: ref(g.wideDB, floats: tr.startRow * DB),
                                       aLog: g.aLog, dtBias: g.dtBias, state: ref(g.state), y: ref(scratch.gdpY),
                                       history: ref(g.snapshot), params: p, dk: config.linearKeyHeadDim)
            }
            return
        }
        guard let keep = pendingReplayRows else { return }
        pendingReplayRows = nil
        let p = gdpParams(seqLen: keep, store: 3)
        for l in layers {
            guard let g = l.gdp else { continue }
            try s.ke.gdpRecurrence(qkv: ref(g.wideConvOut), decayBeta: ref(g.wideDB), aLog: g.aLog, dtBias: g.dtBias,
                                   state: ref(g.state), y: ref(scratch.gdpY), history: ref(g.snapshot), params: p,
                                   dk: config.linearKeyHeadDim)
        }
    }

    func encodeMQA(_ s: GPUSession, _ a: MQALayer, x: BufferRef, out: BufferRef, rows T: Int, base: Int,
                   sharedSel: inout Int?, lastRowOnly: Bool = false, treeSplit: Int = 0) throws {
        let c = config
        let sc = scratch
        let HD = c.headDim, VD = c.vHeadDim, QS = c.mqaQKVSize, H = c.numAttentionHeads
        let kvLen = base + T
        guard kvLen <= options.maxContext else { throw MetalError.unsupported("context overflow (\(kvLen) > \(options.maxContext))") }
        try a.qkv.encode(s.ke, x: x, out: ref(sc.mqaQKV), rows: T)
        try s.ke.copyRows(src: ref(sc.mqaQKV, floats: c.mqaQSize), dst: ref(a.kCache, floats: base * HD), rows: T, cols: HD,
                          srcStride: QS, dstStride: HD)
        try s.ke.copyRows(src: ref(sc.mqaQKV, floats: c.mqaQSize + HD), dst: ref(a.vCache, floats: base * VD), rows: T,
                          cols: VD, srcStride: QS, dstStride: VD)
        var nSel = 0
        if let ix = a.indexer {
            let D = c.hiddenSize
            let needScores = kvLen > ix.topK
            // Always update indexer keyCache so sparse selection stays exact once kvLen crosses ix.topK,
            // but skip dead qNorm / wqB / idxW projections while kvLen <= ix.topK (100% zero-loss!).
            if needScores {
                try s.ke.layerNorm(x: x, weight: ix.qNormW, bias: ix.qNormB, out: ref(sc.idxNormed), rows: T, dim: D, eps: ix.eps)
                try ix.wqB.encode(s.ke, x: ref(sc.idxNormed), out: ref(sc.idxQ), rows: T)
            }
            if let fused = ix.wkWProj {
                let fuseDim = ix.dim + ix.heads
                try fused.encode(s.ke, x: x, out: ref(sc.idxNormed), rows: T, outStride: fuseDim)
                try s.ke.layerNorm(x: ref(sc.idxNormed), weight: ix.kNormW, bias: ix.kNormB,
                                   out: ref(ix.keyCache, floats: base * ix.dim),
                                   rows: T, dim: ix.dim, eps: ix.eps, inStride: fuseDim, outStride: ix.dim)
                if needScores {
                    try s.ke.copyRows(src: ref(sc.idxNormed, floats: ix.dim), dst: ref(sc.idxW),
                                      rows: T, cols: ix.heads, srcStride: fuseDim, dstStride: ix.heads)
                }
            } else {
                try ix.wk!.encode(s.ke, x: x, out: ref(sc.idxNormed), rows: T, outStride: ix.dim)
                try s.ke.layerNorm(x: ref(sc.idxNormed), weight: ix.kNormW, bias: ix.kNormB,
                                   out: ref(ix.keyCache, floats: base * ix.dim),
                                   rows: T, dim: ix.dim, eps: ix.eps, inStride: ix.dim, outStride: ix.dim)
                if needScores {
                    try ix.wProj!.encode(s.ke, x: x, out: ref(sc.idxW), rows: T)
                }
            }
            if needScores {
                let ws = 1 / (Float(ix.dim).squareRoot() * Float(ix.heads).squareRoot())
                let idxParams = IndexerParams(nHeads: UInt32(ix.heads), headDim: UInt32(ix.dim),
                                              kvLen: UInt32(kvLen), qLen: UInt32(T), kvStride: UInt32(ix.dim),
                                              qStride: UInt32(ix.heads * ix.dim), wStride: UInt32(ix.heads),
                                              wScale: ws, treeSplit: UInt32(treeSplit))
                if fastMoEKernel && ix.dim == 128 && T >= 8 {
                    try s.ke.indexerScoresTiled(q: ref(sc.idxQ), keys: ref(ix.keyCache), weights: ref(sc.idxW),
                                                out: ref(sc.idxScores), params: idxParams)
                } else {
                    try s.ke.indexerScores(q: ref(sc.idxQ), keys: ref(ix.keyCache), weights: ref(sc.idxW),
                                           out: ref(sc.idxScores), params: idxParams)
                }
                try s.sync()
                selectTopK(scores: sc.idxScores.contents().assumingMemoryBound(to: Float.self), rows: T, kvLen: kvLen,
                           k: ix.topK, out: sc.sel.contents().assumingMemoryBound(to: Int32.self))
                nSel = ix.topK
                sharedSel = nSel
            } else {
                sharedSel = nil
            }
        } else if a.useSparse, let ns = sharedSel {
            nSel = ns
        }
        let onlyLast = lastRowOnly && T > 1 && nSel == 0
        let sdpaQ = onlyLast ? ref(sc.mqaQKV, floats: (T - 1) * QS) : ref(sc.mqaQKV)
        let sdpaRows = onlyLast ? 1 : T
        let sdpaParams = SDPAParams(nHeads: UInt32(H), headDim: UInt32(HD), kvLen: UInt32(kvLen), qLen: UInt32(sdpaRows),
                                    nSel: UInt32(nSel), scale: 1 / Float(HD).squareRoot(), qStride: UInt32(QS),
                                    outStride: UInt32(H * VD), kvStride: UInt32(HD), treeSplit: UInt32(onlyLast ? 0 : treeSplit))
        if fastMoEKernel && H % 16 == 0 && HD == 256 && VD == 256 && sdpaRows >= 4 {
            try s.ke.mqaSDPASimdgroup(q: sdpaQ, keys: ref(a.kCache), values: ref(a.vCache),
                                      selected: nSel > 0 ? ref(sc.sel) : nil, out: ref(sc.mqaAttn), params: sdpaParams)
        } else {
            try s.ke.mqaSDPA(q: sdpaQ, keys: ref(a.kCache), values: ref(a.vCache),
                             selected: nSel > 0 ? ref(sc.sel) : nil, out: ref(sc.mqaAttn), params: sdpaParams)
        }
        let oOut = onlyLast ? out.advanced(byBytes: (T - 1) * c.hiddenSize * 4) : out
        try a.o.encode(s.ke, x: ref(sc.mqaAttn), out: oOut, rows: sdpaRows)
    }

    /// CPU exact top-k per row (ties -> lower index), -inf entries sort last.
    func selectTopK(scores: UnsafePointer<Float>, rows: Int, kvLen: Int, k: Int, out: UnsafeMutablePointer<Int32>) {
        for r in 0..<rows {
            let row = scores + r * kvLen
            var idx = Array(0..<kvLen)
            idx.sort { row[$0] > row[$1] || (row[$0] == row[$1] && $0 < $1) }
            for j in 0..<k { out[r * k + j] = Int32(j < idx.count ? idx[j] : -1) }
        }
    }

    func encodeMoE(_ s: GPUSession, _ m: MoELayer, ffnIn: BufferRef, shortIn: BufferRef, out: BufferRef,
                   rows T: Int, isMTP: Bool = false, layerIdx: Int = -1, treeSplit: Int = 0) throws {
        let c = config
        let sc = scratch
        let K = c.numExpertsPerTok, L = c.moeLatentSize, I = c.moeIntermediateSize
        try m.gate.encode(s.ke, x: shortIn, out: ref(sc.moeLogits), rows: T)
        var slotLUT: BufferRef? = nil
        var activeBias: Float = 0
        var zeroSyncLayer = false
        if !isMTP, case .streamed(let st, _) = m.experts, st.isCacheWarm {
            if allowZeroSyncResident && expertCacheBias < 0 {
                slotLUT = st.slotLUTRef
                activeBias = -1.0
                zeroSyncLayer = true
            } else if expertCacheBias > 0 {
                slotLUT = st.slotLUTRef
                activeBias = expertCacheBias
            }
        }
        try s.ke.routerTopK(logits: ref(sc.moeLogits), bias: m.routerBias, outIds: ref(sc.moeIds), outWeights: ref(sc.moeW),
                            rows: T, numExperts: c.nRoutedExperts, topK: K, scale: c.routedScalingFactor,
                            sigmoid: c.scoringFunc == "sigmoid", biasOnLogits: c.routerBiasSpace == "logit",
                            normTopK: c.normTopkProb,
                            topP: isMTP ? 1.0 : routerTopP,
                            minK: isMTP ? K : routerMinK,
                            slotLUT: slotLUT, cacheBias: activeBias, exactTopJ: zeroSyncLayer ? 0 : expertCacheExactTopJ,
                            blockBias: isMTP ? 0 : expertBlockBias, blockExactJ: expertBlockExactJ,
                            maxK: isMTP ? 0 : routerMaxK, treeSplit: isMTP ? 0 : treeSplit)
        try m.down.encode(s.ke, x: shortIn, out: ref(sc.routedIn), rows: T)
        let lim = c.activationTanhClampScale

        // Fast path: 2-bit affine experts (resident or streamed); oQh2 always emits per-slot partials for moeWSumRMSNorm.
        var isOqh2 = false
        var fast = fastMoEKernel
        switch m.experts {
        case .mxfp4: fast = false
        case .oqh2: isOqh2 = true; fast = false
        case .streamed(let st, _):
            if st.slab.layout.mode == "oqh2" { isOqh2 = true; fast = false }
            else if st.slab.layout.mode == "mxfp4" || st.slab.layout.bits != 2 { fast = false }
        case .affine2: break
        }
        let usesPart = fast || isOqh2

        func fastExperts(n: Int, x: BufferRef, idx: BufferRef, sco: BufferRef, h: BufferRef, part: BufferRef,
                         w1: (BufferRef, BufferRef, BufferRef), w2: (BufferRef, BufferRef, BufferRef),
                         s1: (Int, Int), s2: (Int, Int)) throws {
            var table: MoEGroupTable?
            if n > 1 {
                try s.ke.moeExpertGroup(indices: idx, scores: sco, table: moeTable, nSlots: n * K, nTok: n)
                table = moeTable
            }
            try s.ke.affine2W1Fast(x: x, weight: w1.0, scales: w1.1, biases: w1.2, indices: idx, scores: sco, out: h,
                                   inDim: L, outDim: I, topK: K, nTok: n, limit: lim, wStride: s1.0, sStride: s1.1, table: table)
            try s.ke.affine2W2Fast(h: h, weight: w2.0, scales: w2.1, biases: w2.2, indices: idx, scores: sco, part: part,
                                   inDim: I, outDim: L, topK: K, nTok: n, wStride: s2.0, sStride: s2.1, table: table)
        }

        func oqh2Experts(n: Int, x: BufferRef, xRot: BufferRef, idx: BufferRef, sco: BufferRef, h: BufferRef, part: BufferRef,
                         w1: (BufferRef, BufferRef), w2: (BufferRef, BufferRef), rowIdx: BufferRef?, packedRows: Int,
                         signs1: BufferRef, signs2: BufferRef, s1: (Int, Int), s2: (Int, Int), idxStride: Int,
                         hotSlots: Int? = nil, cw1: (BufferRef, BufferRef)? = nil, cw2: (BufferRef, BufferRef)? = nil,
                         crowIdx: BufferRef? = nil, coldRec: Int = 0) throws {
            try s.ke.oqhHadamard256(x: x, signs: signs1, out: xRot, rows: n, dim: L)
            var table: MoEGroupTable?
            if fastMoEKernel && n > 1 {
                try s.ke.moeExpertGroup(indices: idx, scores: sco, table: moeTable, nSlots: n * K, nTok: n)
                table = moeTable
            }
            if rowIdx != nil {
                try s.ke.zeroF32(out: h, count: n * K * I)
            }
            try s.ke.oqh2W1Fast(x: xRot, weight: w1.0, rscale: w1.1, rowIdx: rowIdx, indices: idx, scores: sco, out: h,
                                inDim: L, outDim: I, packedRows: packedRows, topK: K, nTok: n, limit: lim,
                                wStride: s1.0, rsStride: s1.1, idxStride: idxStride, table: table,
                                hotSlots: hotSlots, coldWeight: cw1?.0, coldRscale: cw1?.1, coldRowIdx: crowIdx,
                                coldWStride: coldRec / 4, coldRSStride: coldRec / 2,
                                coldIdxStride: crowIdx != nil ? coldRec / 2 : 0, halfMath: fastHalfMath)
            try s.ke.oqhHadamard256(x: h, signs: signs2, out: h, rows: n * K, dim: I, scores: sco)
            try s.ke.oqh2W2Fast(h: h, weight: w2.0, rscale: w2.1, indices: idx, scores: sco, part: part,
                                inDim: I, outDim: L, topK: K, nTok: n, wStride: s2.0, rsStride: s2.1, table: table,
                                hotSlots: hotSlots, coldWeight: cw2?.0, coldRscale: cw2?.1,
                                coldWStride: coldRec / 4, coldRSStride: coldRec / 2, halfMath: fastHalfMath)
        }

        func experts(rows: Range<Int>, indices: MTLBuffer) throws {
            let n = rows.count, r0 = rows.lowerBound
            let x = ref(sc.routedIn, floats: r0 * L), idx = ref(indices, floats: r0 * K), sco = ref(sc.moeW, floats: r0 * K)
            let h = ref(sc.moeH, floats: r0 * K * I), o = ref(sc.routedOut, floats: r0 * L)
            if isOqh2 {
                let xRot = ref(sc.routedRot, floats: r0 * L)
                let part = ref(sc.moePart, floats: r0 * K * L)
                switch m.experts {
                case .oqh2(let w1, let w2, let sgn1, let sgn2, let s1, let s2):
                    try oqh2Experts(n: n, x: x, xRot: xRot, idx: idx, sco: sco, h: h, part: part, w1: w1, w2: w2,
                                    rowIdx: nil, packedRows: I, signs1: sgn1, signs2: sgn2, s1: s1, s2: s2, idxStride: 0)
                case .streamed(let st, let signs):
                    let slab = st.slab, rec = slab.recordBytes, lay = slab.layout
                    guard let (sgn1, sgn2) = signs,
                          let w1w = slab.segmentRef("w1.weight"), let w1rs = slab.segmentRef("w1.rscale"),
                          let w2w = slab.segmentRef("w2.weight"), let w2rs = slab.segmentRef("w2.rscale") else {
                        throw SafetensorsError.missingTensor("packed oqh2 layer \(st.layerIdx) segments/signs")
                    }
                    let rowIdx = slab.segmentRef("w1.row_idx")
                    let packedRows = lay.packedHiddenDims ?? I
                    let cs = st.sharedColdSlab
                    let cw1: (BufferRef, BufferRef)? = cs.flatMap { c in
                        guard let a = c.segmentRef("w1.weight", layout: lay), let b = c.segmentRef("w1.rscale", layout: lay) else { return nil }
                        return (a, b)
                    }
                    let cw2: (BufferRef, BufferRef)? = cs.flatMap { c in
                        guard let a = c.segmentRef("w2.weight", layout: lay), let b = c.segmentRef("w2.rscale", layout: lay) else { return nil }
                        return (a, b)
                    }
                    try oqh2Experts(n: n, x: x, xRot: xRot, idx: idx, sco: sco, h: h, part: part,
                                    w1: (w1w, w1rs), w2: (w2w, w2rs), rowIdx: rowIdx, packedRows: packedRows,
                                    signs1: sgn1, signs2: sgn2, s1: (rec / 4, rec / 2), s2: (rec / 4, rec / 2),
                                    idxStride: rowIdx != nil ? rec / 2 : 0,
                                    hotSlots: cs != nil ? st.hotSlots : nil, cw1: cw1, cw2: cw2,
                                    crowIdx: cs?.segmentRef("w1.row_idx", layout: lay), coldRec: cs?.recordBytes ?? 0)
                default: break
                }
                return
            }
            if fast {
                let part = ref(sc.moePart, floats: r0 * K * L)
                switch m.experts {
                case .affine2(let w1, let w2, let s1, let s2):
                    try fastExperts(n: n, x: x, idx: idx, sco: sco, h: h, part: part, w1: w1, w2: w2, s1: s1, s2: s2)
                case .streamed(let st, _):
                    let slab = st.slab, rec = slab.recordBytes
                    guard let w1w = slab.segmentRef("w1.weight"), let w1s = slab.segmentRef("w1.scales"),
                          let w1b = slab.segmentRef("w1.biases"), let w2w = slab.segmentRef("w2.weight"),
                          let w2s = slab.segmentRef("w2.scales"), let w2b = slab.segmentRef("w2.biases") else {
                        throw SafetensorsError.missingTensor("packed layer \(st.layerIdx) segments")
                    }
                    try fastExperts(n: n, x: x, idx: idx, sco: sco, h: h, part: part, w1: (w1w, w1s, w1b), w2: (w2w, w2s, w2b),
                                    s1: (rec / 4, rec / 2), s2: (rec / 4, rec / 2))
                case .mxfp4, .oqh2: break
                }
                return
            }
            switch m.experts {
            case .affine2(let w1, let w2, let s1, let s2):
                try s.ke.affine2ReLU2W1(x: x, weight: w1.0, scales: w1.1, biases: w1.2, indices: idx, scores: sco, out: h,
                                        inDim: L, outDim: I, topK: K, nTok: n, limit: lim, wStride: s1.0, sStride: s1.1)
                try s.ke.affine2W2WeightedSum(h: h, weight: w2.0, scales: w2.1, biases: w2.2, indices: idx, scores: sco, out: o,
                                              inDim: I, outDim: L, topK: K, nTok: n, wStride: s2.0, sStride: s2.1)
            case .mxfp4(let w1, let w2, let s1, let s2):
                if fastMoEKernel && L % 32 == 0 && I % 32 == 0
                    && w1.0.offset % 16 == 0 && w2.0.offset % 16 == 0 && s1.0 % 4 == 0 && s2.0 % 4 == 0 {
                    try s.ke.mxfp4ReLU2W1Fast(x: x, weight: w1.0, scales: w1.1, indices: idx, scores: sco, out: h,
                                              inDim: L, outDim: I, topK: K, nTok: n, limit: lim, wStride: s1.0, sStride: s1.1)
                    try s.ke.mxfp4W2WeightedSumFast(h: h, weight: w2.0, scales: w2.1, indices: idx, scores: sco, out: o,
                                                    inDim: I, outDim: L, topK: K, nTok: n, wStride: s2.0, sStride: s2.1)
                } else {
                    try s.ke.mxfp4ReLU2W1(x: x, weight: w1.0, scales: w1.1, indices: idx, scores: sco, out: h, inDim: L, outDim: I,
                                          topK: K, nTok: n, limit: lim, wStride: s1.0, sStride: s1.1)
                    try s.ke.mxfp4W2WeightedSum(h: h, weight: w2.0, scales: w2.1, indices: idx, scores: sco, out: o, inDim: I,
                                                outDim: L, topK: K, nTok: n, wStride: s2.0, sStride: s2.1)
                }
            case .oqh2: break
            case .streamed(let st, _):
                let slab = st.slab, rec = slab.recordBytes
                guard let w1w = slab.segmentRef("w1.weight"), let w1s = slab.segmentRef("w1.scales"),
                      let w2w = slab.segmentRef("w2.weight"), let w2s = slab.segmentRef("w2.scales") else {
                    throw SafetensorsError.missingTensor("packed layer \(st.layerIdx) segments")
                }
                if st.slab.layout.mode == "mxfp4" {
                    if fastMoEKernel && L % 32 == 0 && I % 32 == 0
                        && w1w.offset % 16 == 0 && w2w.offset % 16 == 0 && (rec / 4) % 4 == 0 {
                        try s.ke.mxfp4ReLU2W1Fast(x: x, weight: w1w, scales: w1s, indices: idx, scores: sco, out: h,
                                                  inDim: L, outDim: I, topK: K, nTok: n, limit: lim, wStride: rec / 4, sStride: rec)
                        try s.ke.mxfp4W2WeightedSumFast(h: h, weight: w2w, scales: w2s, indices: idx, scores: sco, out: o,
                                                        inDim: I, outDim: L, topK: K, nTok: n, wStride: rec / 4, sStride: rec)
                    } else {
                        try s.ke.mxfp4ReLU2W1(x: x, weight: w1w, scales: w1s, indices: idx, scores: sco, out: h, inDim: L, outDim: I,
                                              topK: K, nTok: n, limit: lim, wStride: rec / 4, sStride: rec)
                        try s.ke.mxfp4W2WeightedSum(h: h, weight: w2w, scales: w2s, indices: idx, scores: sco, out: o, inDim: I,
                                                    outDim: L, topK: K, nTok: n, wStride: rec / 4, sStride: rec)
                    }
                } else {
                    guard st.slab.layout.bits == 2, let w1b = slab.segmentRef("w1.biases"), let w2b = slab.segmentRef("w2.biases") else {
                        throw MetalError.unsupported("streamed layer \(st.layerIdx): \(st.slab.layout.bits)-bit affine experts")
                    }
                    try s.ke.affine2ReLU2W1(x: x, weight: w1w, scales: w1s, biases: w1b, indices: idx, scores: sco, out: h,
                                            inDim: L, outDim: I, topK: K, nTok: n, limit: lim, wStride: rec / 4, sStride: rec / 2)
                    try s.ke.affine2W2WeightedSum(h: h, weight: w2w, scales: w2s, biases: w2b, indices: idx, scores: sco, out: o,
                                                  inDim: I, outDim: L, topK: K, nTok: n, wStride: rec / 4, sStride: rec / 2)
                }
            }
        }

        if case .streamed(let st, _) = m.experts {
            if zeroSyncLayer {
                try experts(rows: 0..<T, indices: sc.moeIds)
            } else {
                try s.sync()
                let ids = sc.moeIds.contents().assumingMemoryBound(to: Int32.self)
                let scP = sc.moeW.contents().assumingMemoryBound(to: Float.self)
                let slots = sc.moeSlotIds.contents().assumingMemoryBound(to: Int32.self)
                let all = Array(UnsafeBufferPointer(start: ids, count: T * K))
                let scores = Array(UnsafeBufferPointer(start: scP, count: T * K))
                if st.coldMissCount(for: all, scores: scores) <= st.coldSlots {
                    let mapped = try st.resolve(expertIds: all, scores: scores, forcePromote: prefillForcePromote)
                    for i in 0..<mapped.count { slots[i] = mapped[i] }
                    try experts(rows: 0..<T, indices: sc.moeSlotIds)
                } else {
                    for r in 0..<T {
                        if r > 0 { try s.sync() }
                        let mapped = try st.resolve(expertIds: Array(all[(r * K)..<((r + 1) * K)]),
                                                    scores: Array(scores[(r * K)..<((r + 1) * K)]),
                                                    forcePromote: prefillForcePromote)
                        for i in 0..<K { slots[r * K + i] = mapped[i] }
                        try experts(rows: r..<(r + 1), indices: sc.moeSlotIds)
                    }
                }
            }
        } else {
            try experts(rows: 0..<T, indices: sc.moeIds)
        }
        if usesPart {
            try s.ke.moeWSumRMSNorm(part: ref(sc.moePart), scores: ref(sc.moeW), weight: m.expertNorm, raw: ref(sc.routedOut),
                                    out: ref(sc.routedNormed), rows: T, dim: L, topK: K, eps: eps)
        } else {
            try s.ke.rmsNorm(x: ref(sc.routedOut), weight: m.expertNorm, out: ref(sc.routedNormed), rows: T, dim: L, eps: eps)
        }
        try m.up.encode(s.ke, x: ref(sc.routedNormed), out: out, rows: T)
        let shW1 = (!isMTP && layerIdx >= 0) ? (shadowSharedW1[layerIdx] ?? m.sharedW1) : m.sharedW1
        let shW2 = (!isMTP && layerIdx >= 0) ? (shadowSharedW2[layerIdx] ?? m.sharedW2) : m.sharedW2
        try shW1.encode(s.ke, x: ffnIn, out: ref(sc.sharedH), rows: T)
        try s.ke.clampedReLU2(x: ref(sc.sharedH), out: ref(sc.sharedH), count: T * shW1.outDim, clamp: lim)
        try shW2.encode(s.ke, x: ref(sc.sharedH), out: out, rows: T, accumulate: true)
    }

    /// Fused 2-stage lm_head argmax (+ top-1 prob) for `rows` hidden rows -> `outIdx/outProb[outRow...]`.
    /// 8-bit heads run up to 8 rows per weight pass (wide verify blocks); per-row math is identical for every M.
    func encodeArgmax(_ s: GPUSession, x: BufferRef, rows: Int, outRow: Int = 0, computeProb: Bool = false) throws {
        guard case .affine(let bits, let scl, let bia) = head.kind else {
            throw MetalError.unsupported("fused argmax needs an affine-quantized lm_head")
        }
        let D = config.hiddenSize
        // fast multi-row kernels: 8-bit uses 4-rows/SG in chunks of <= 4; 4-bit uses 4-rows/SG in chunks of <= 8
        let fastQ8 = fastMoEKernel && bits == 8
        let fastQ4 = fastMoEKernel && bits == 4
        let maxM = fastQ4 ? 8 : (fastQ8 ? 4 : (bits == 8 ? 8 : 4))
        var r = 0
        while r < rows {
            let m = min(maxM, rows - r)
            let xr = x.advanced(byBytes: r * D * 4)
            let parts: Int
            if useFastVerifyHead && fastQ4 && !computeProb && m >= 2 && D % 64 == 0,
               let colE = lmHeadColEnergy, D / 64 > 32 {
                // Zero-extra-RAM Sub-K official 4-bit screening across ALL 262,144 tokens (0 banned tokens, 0 MB extra RAM!)
                // + exact full-D official 4-bit rescoring of top-2048 shortlisted candidates.
                let stride = 4096
                let nSub = 24
                let sgPasses = config.vocabSize > 131_072 ? 16 : 8
                try s.ke.selectTopGroups64(x: xr, colEnergy: BufferRef(colE), outGroups: ref(scratch.lmHeadGroups),
                                           rows: m, inDim: D, nSub: nSub)
                let nc = try s.ke.lmHeadShortlistQ4SubKSG(x: xr, weight: head.weight, scales: scl, biases: bia,
                                                          groupIds: ref(scratch.lmHeadGroups), cand: ref(scratch.verifyCand),
                                                          rows: m, inDim: D, vocab: config.vocabSize, passes: sgPasses,
                                                          nSubGroups: nSub, candStride: stride)
                parts = try s.ke.lmHeadRescoreQ4Multi(x: xr, weight: head.weight, scales: scl, biases: bia,
                                                      cand: ref(scratch.verifyCand),
                                                      extraCand: ref(scratch.verifyCand),
                                                      partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx),
                                                      partSum: ref(scratch.partSum), rows: m, inDim: D, nCand: nc,
                                                      nExtra: 0, candStride: stride, perTG: 16)
            } else if fastQ4 && fastHalfMath && !computeProb && m >= 4 && D % 64 == 0 {
                parts = try s.ke.lmHeadStage1Q4SG(x: xr, weight: head.weight, scales: scl, biases: bia, partMax: ref(scratch.partMax),
                                                  partIdx: ref(scratch.partIdx), partSum: ref(scratch.partSum), rows: m, inDim: D,
                                                  vocab: config.vocabSize, passes: options.lmHeadPasses)
            } else if fastQ4 && m > 1 {
                parts = try s.ke.lmHeadStage1FastQ4(x: xr, weight: head.weight, scales: scl, biases: bia, partMax: ref(scratch.partMax),
                                                   partIdx: ref(scratch.partIdx), partSum: ref(scratch.partSum), rows: m, inDim: D,
                                                   vocab: config.vocabSize, passes: options.lmHeadPasses, computeProb: computeProb,
                                                   halfMath: fastHalfMath)
            } else if fastQ8 && m > 1 {
                parts = try s.ke.lmHeadStage1FastQ8(x: xr, weight: head.weight, scales: scl, biases: bia, partMax: ref(scratch.partMax),
                                                   partIdx: ref(scratch.partIdx), partSum: ref(scratch.partSum), rows: m, inDim: D,
                                                   vocab: config.vocabSize, passes: options.lmHeadPasses, computeProb: computeProb)
            } else {
                parts = try s.ke.lmHeadStage1(bits: bits, x: xr, weight: head.weight, scales: scl,
                                              biases: bia, partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx),
                                              partSum: ref(scratch.partSum), rows: m, inDim: D, vocab: config.vocabSize,
                                              passes: options.lmHeadPasses, computeProb: computeProb)
            }
            try s.ke.lmHeadStage2(partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx), partSum: ref(scratch.partSum),
                                  outIdx: ref(scratch.outIdx, floats: outRow + r), outProb: ref(scratch.outProb, floats: outRow + r),
                                  rows: m, nParts: parts, computeProb: computeProb)
            r += m
        }
    }

    /// Single-row MTP draft argmax + top-1 prob: fast screening head (shortlist + exact 8-bit/4-bit rescoring) when
    /// enabled, else the full official head. With `diagnose`, also writes the full head's argmax at `outRow + maxRows`.
    func encodeDraftArgmax(_ s: GPUSession, x: BufferRef, outRow: Int, computeProb: Bool = true, diagnose: Bool = false) throws {
        guard useFastDraftHead, let f = fastHead, case .affine(let srcBits, let scl, let bia) = head.kind else {
            try encodeArgmax(s, x: x, rows: 1, outRow: outRow, computeProb: computeProb)
            return
        }
        let D = config.hiddenSize
        let nc = try s.ke.lmHeadShortlist(bits: f.bits, x: x, weight: BufferRef(f.weight), scales: BufferRef(f.scales),
                                          biases: BufferRef(f.biases), cand: BufferRef(f.draftCand), inDim: D,
                                          vocab: f.draftVocabLimit, passes: f.passes, cands: f.cands)
        let n = try s.ke.lmHeadRescore(x: x, weight: head.weight, scales: scl, biases: bia, cand: BufferRef(f.draftCand),
                                       partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx), partSum: ref(scratch.partSum),
                                       inDim: D, nCand: nc + fastHeadExtraCount, perTG: 16, computeProb: computeProb, bits: srcBits)
        try s.ke.lmHeadStage2(partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx), partSum: ref(scratch.partSum),
                              outIdx: ref(scratch.outIdx, floats: outRow), outProb: ref(scratch.outProb, floats: outRow),
                              rows: 1, nParts: n, computeProb: computeProb)
        if diagnose { try encodeArgmax(s, x: x, rows: 1, outRow: outRow + maxRows, computeProb: false) }
    }

    /// Single-row MTP draft top-2: writes global #1 to `outIdx[outRow]` and distinct #2 to `outIdx[outRow + 1]`.
    func encodeDraftTop2(_ s: GPUSession, x: BufferRef, outRow: Int) throws {
        guard useFastDraftHead, let f = fastHead, case .affine(let srcBits, let scl, let bia) = head.kind, srcBits == 4 else {
            throw MetalError.unsupported("encodeDraftTop2 requires 4-bit head + FastDraftHead")
        }
        let D = config.hiddenSize
        let nc = try s.ke.lmHeadShortlist(bits: f.bits, x: x, weight: BufferRef(f.weight), scales: BufferRef(f.scales),
                                          biases: BufferRef(f.biases), cand: BufferRef(f.draftCand), inDim: D,
                                          vocab: f.draftVocabLimit, passes: f.passes, cands: f.cands)
        let nParts = try s.ke.lmHeadRescoreQ4Top2(x: x, weight: head.weight, scales: scl, biases: bia,
                                                  cand: BufferRef(f.draftCand), partMax: ref(scratch.partMax),
                                                  partIdx: ref(scratch.partIdx), inDim: D, nCand: nc + fastHeadExtraCount, perTG: 16)
        try s.ke.lmHeadStage2Top2(partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx),
                                  outIdx: ref(scratch.outIdx, floats: outRow), nParts: nParts)
    }

    func readOutIdx(_ n: Int) -> [Int] {
        let p = scratch.outIdx.contents().assumingMemoryBound(to: Int32.self)
        return (0..<n).map { Int(p[$0]) }
    }

    /// MTP draft head over `T` (token, hidden) pairs; output rows in `mtpOut`, last row copied to `mtpPrev`.
    func encodeMTP(_ s: GPUSession, tokens: BufferRef, hidden: BufferRef, rows T: Int) throws {
        guard let m = mtp else { return }
        let D = config.hiddenSize
        let sc = scratch
        try encodeEmbed(s, tokens: tokens, out: ref(sc.mtpE), rows: T)
        if let ne = m.normE, let nh = m.normH {
            try s.ke.rmsNorm(x: ref(sc.mtpE), weight: ne, out: ref(sc.mtpCat), rows: T, dim: D, eps: eps, outStride: 2 * D)
            try s.ke.rmsNorm(x: hidden, weight: nh, out: ref(sc.mtpCat, floats: D), rows: T, dim: D, eps: eps, outStride: 2 * D)
        } else {
            try s.ke.copyRows(src: ref(sc.mtpE), dst: ref(sc.mtpCat), rows: T, cols: D, srcStride: D, dstStride: 2 * D)
            try s.ke.copyRows(src: hidden, dst: ref(sc.mtpCat, floats: D), rows: T, cols: D, srcStride: D, dstStride: 2 * D)
        }
        try m.eagle.encode(s.ke, x: ref(sc.mtpCat), out: ref(sc.mtpX), rows: T)
        try s.ke.rmsNorm(x: ref(sc.mtpX), weight: m.inputNorm, out: ref(sc.mixIn), rows: T, dim: D, eps: eps)
        var noSel: Int? = nil
        try encodeMQA(s, m.mqa, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: mtpPosition, sharedSel: &noSel, lastRowOnly: true)
        // MTP has a single layer with stateless FFN: only the final row `T - 1` is ever consumed (`mtpOut[T-1]` / `mtpPrev`),
        // so running MoE + post-norm on rows `0 ..< T-1` is pure dead work. Skipping them is 100% bit-exact (-1.4 ms/round!).
        let lastOff = (T - 1) * D
        try s.ke.add(a: ref(sc.mtpX, floats: lastOff), b: ref(sc.mixOut, floats: lastOff), out: ref(sc.mtpResid), count: D)
        try s.ke.rmsNorm(x: ref(sc.mtpResid), weight: m.postNorm, out: ref(sc.ffnIn), rows: 1, dim: D, eps: eps)
        var routedIn = ref(sc.ffnIn)
        if m.shortcut, let sn = m.moe.shortcutNorm {
            // Shortcut MoE routes on the *pre-attention* residual (`shortcut_in = residual` is captured before
            // self_attn in `MistralLarge5MTPDecoderLayer`), not on residual + attn_out.
            try s.ke.rmsNorm(x: ref(sc.mtpX, floats: lastOff), weight: sn, out: ref(sc.shortIn), rows: 1, dim: D, eps: eps)
            routedIn = ref(sc.shortIn)
        }
        try encodeMoE(s, m.moe, ffnIn: ref(sc.ffnIn), shortIn: routedIn, out: ref(sc.ffnOut), rows: 1, isMTP: true)
        try s.ke.add(a: ref(sc.mtpResid), b: ref(sc.ffnOut), out: ref(sc.mtpTmp), count: D)
        try s.ke.rmsNorm(x: ref(sc.mtpTmp), weight: m.norm, out: ref(sc.mtpOut, floats: lastOff), rows: 1, dim: D, eps: eps)
        try s.ke.copyRows(src: ref(sc.mtpOut, floats: lastOff), dst: ref(sc.mtpPrev), rows: 1, cols: D, srcStride: D, dstStride: D)
    }

    /// Rewind the main state after a `capture` forward of `T` rows, keeping the first `keep` rows.
    func rollback(keep: Int, of T: Int) {
        guard keep < T else { return }
        position -= (T - keep)
        let c = config
        let K = c.linearConvKernelDim
        let replay = T > historyRows
        if replay {
            pendingReplayRows = keep
            pendingHistoryRow = nil
        } else {
            // Defer the 52 MB recurrent-state & 6 MB conv-state copy to GPU (`copyRows` at the start of the next trunk CB, 0 ms CPU stall!).
            pendingHistoryRow = keep - 1
            pendingReplayRows = nil
        }
        pendingConvKeep = K > 1 ? keep : nil
        pendingConvBranchStart = 1
        pendingTreeReplay = nil
        pendingMQATreeCopy = nil
    }

    /// Rewind the main state after a 2-branch tree verify of `T` rows (`treeSplit > 0`), keeping `x0` + `keepDrafts`
    /// tokens from `branchStart` (`1` for branch A, `treeSplit` for branch B).
    func rollbackTree(keepDrafts k: Int, branchStart bs: Int, of T: Int, treeSplit ts: Int) {
        let savedBase = position - T
        position = savedBase + 1 + k
        let K = config.linearConvKernelDim
        pendingReplayRows = nil
        pendingHistoryRow = nil
        pendingConvKeep = K > 1 ? (1 + k) : nil
        pendingConvBranchStart = bs
        pendingTreeReplay = (startRow: bs, count: k)
        pendingMQATreeCopy = (bs == ts && k > 0) ? (base: savedBase, srcOff: ts, count: k) : nil
    }

    // MARK: Public compute API

    /// Run the trunk over `tokens` (appended to the current state) and return greedy argmax per row.
    public func forwardArgmax(_ tokens: [Int]) throws -> [Int] {
        invalidateLive()
        var out: [Int] = []
        var i = 0
        while i < tokens.count {
            let chunk = Array(tokens[i..<min(tokens.count, i + chunkRows)]).map { Int32($0) }
            writeTokens(chunk, to: scratch.tokens)
            let s = try makeSession()
            try encodeForward(s, rows: chunk.count, capture: false)
            try encodeArgmax(s, x: ref(scratch.hidden), rows: chunk.count)
            try s.end()
            gpuSecondsTotal += s.gpuSeconds
            position += chunk.count
            out += readOutIdx(chunk.count)
            i += chunk.count
        }
        return out
    }

    /// Diagnostic forward from an empty state. For the final `T <= chunkRows` prompt rows returns `embed [T, D]`,
    /// `layerN [T, S, D]` (wide-residual streams after every block), `hidden [T, D]` and the last row's FP32
    /// `logits [V]`. Earlier rows are prefilled normally. Leaves the engine reset.
    public func debugTrace(tokens: [Int]) throws -> [(name: String, values: [Float])] {
        generationLock.lock(); defer { generationLock.unlock() }
        guard !tokens.isEmpty else { throw MetalError.unsupported("debugTrace needs at least one token") }
        reset()
        defer { reset() }
        // Prefill everything but the final chunk normally; trace the final (<= chunkRows) chunk.
        let lastStart = (tokens.count - 1) / chunkRows * chunkRows
        var i = 0
        while i < lastStart {
            let chunk = tokens[i..<(i + chunkRows)].map { Int32($0) }
            writeTokens(chunk, to: scratch.tokens)
            let s = try makeSession()
            try encodeForward(s, rows: chunk.count, capture: false)
            try s.end()
            position += chunk.count
            i += chunk.count
        }
        let tail = Array(tokens[lastStart...])
        let T = tail.count, D = config.hiddenSize, S = config.numResidualStreams
        writeTokens(tail.map { Int32($0) }, to: scratch.tokens)
        var out: [(name: String, values: [Float])] = []
        func grab(_ b: MTLBuffer, _ n: Int) -> [Float] {
            Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Float.self), count: n))
        }
        let s = try makeSession()
        try encodeForward(s, rows: T, capture: false) { stage, sess in
            try sess.sync()
            out.append((stage, stage == "embed" ? grab(self.scratch.h, T * D) : grab(self.scratch.streams, T * S * D)))
        }
        try head.encode(s.ke, x: ref(scratch.hidden, floats: (T - 1) * D), out: ref(scratch.logits), rows: 1)
        try s.end()
        out.append(("hidden", grab(scratch.hidden, T * D)))
        out.append(("logits", grab(scratch.logits, config.vocabSize)))
        return out
    }

    /// Final normed hidden states of the last forward (rows x hidden).
    public func lastHidden(rows: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: scratch.hidden.contents().assumingMemoryBound(to: Float.self), count: rows * config.hiddenSize))
    }

    /// Teacher-forced full FP32 logit evaluation on `tokens[evalStart..<tokens.count]`: returns one `[V]` logit
    /// vector per evaluated position (for exact KL-divergence / Top-1 quality auditing across routing & math modes).
    public func evalLogits(tokens: [Int], evalStart: Int, options o: GenerationOptions) throws -> [[Float]] {
        generationLock.lock(); defer { generationLock.unlock() }
        guard !isReleased else { throw MetalError.unsupported("engine unloaded") }
        guard evalStart >= 0 && evalStart < tokens.count else { throw MetalError.unsupported("invalid evalStart") }
        fastMoEKernel = o.fastMoEKernel
        lowLatency = o.lowLatencyScheduling
        fastHalfMath = o.fastHalfMath
        asyncExpertOverlap = o.asyncExpertOverlap
        routerTopP = o.routerTopP
        routerMinK = o.routerMinK
        routerMaxK = o.routerMaxK
        expertCacheBias = o.expertCacheBias
        expertCacheExactTopJ = o.expertCacheExactTopJ
        expertBlockBias = 0.0
        expertBlockExactJ = o.expertBlockExactJ
        try setDenseShadow(sharedBits: o.denseShadowSharedBits, gdpBits: o.denseShadowGDPBits)
        allowZeroSyncResident = false
        prefillForcePromote = (o.expertCacheBias < 0)
        reset()
        defer { reset(); allowZeroSyncResident = false; prefillForcePromote = false; expertBlockBias = 0.0; routerMaxK = 0 }
        let D = config.hiddenSize, V = config.vocabSize
        // Prefill prefix up to evalStart (always exact/LFRU warming, matching generateCore prefill)
        var i = 0
        while i < evalStart {
            let end = min(evalStart, i + chunkRows)
            writeTokens(tokens[i..<end].map(Int32.init), to: scratch.tokens)
            let s = try makeSession()
            try encodeForward(s, rows: end - i, capture: false)
            try s.end()
            position += end - i
            i = end
        }
        // Evaluate each target position in T=4 verify-sized chunks (exact match to decode block coalescing!)
        prefillForcePromote = false
        allowZeroSyncResident = (o.expertCacheBias < 0)
        expertBlockBias = o.expertBlockBias
        var out: [[Float]] = []
        out.reserveCapacity(tokens.count - evalStart)
        let evalChunk = max(1, min(1 + (o.mtpDepthOverride ?? (mtp?.depth ?? 3)), chunkRows))
        while i < tokens.count {
            let end = min(tokens.count, i + evalChunk)
            let n = end - i
            writeTokens(tokens[i..<end].map(Int32.init), to: scratch.tokens)
            let s = try makeSession()
            try encodeForward(s, rows: n, capture: false)
            for r in 0..<n {
                try head.encode(s.ke, x: ref(scratch.hidden, floats: r * D), out: ref(scratch.logits), rows: 1)
                try s.sync()
                let p = scratch.logits.contents().assumingMemoryBound(to: Float.self)
                out.append(Array(UnsafeBufferPointer(start: p, count: V)))
            }
            try s.end()
            position += n
            i = end
        }
        return out
    }

    /// Diagnostic: teacher-forces `prompt + generated` through trunk + MTP and reports how often `generated[i+1]`
    /// falls in MTP's exact Top-1 / Top-2 / Top-3 / Top-4 / Top-8 predictions (quantifies exact tree-speculation headroom).
    public func measureMTPTopKRecall(prompt: [Int], generated: [Int], options o: GenerationOptions)
        throws -> (total: Int, top1: Double, top2: Double, top3: Double, top4: Double, top8: Double)
    {
        generationLock.lock(); defer { generationLock.unlock() }
        guard !isReleased, mtp != nil else { return (0, 0, 0, 0, 0, 0) }
        fastMoEKernel = o.fastMoEKernel; lowLatency = o.lowLatencyScheduling; fastHalfMath = o.fastHalfMath
        routerTopP = o.routerTopP; routerMinK = o.routerMinK; routerMaxK = o.routerMaxK
        expertCacheBias = o.expertCacheBias; expertCacheExactTopJ = o.expertCacheExactTopJ
        expertBlockBias = 0; expertBlockExactJ = o.expertBlockExactJ
        allowZeroSyncResident = (o.expertCacheBias < 0)
        reset()
        defer { reset(); allowZeroSyncResident = false; routerMaxK = 0 }
        let V = config.vocabSize
        var h1 = 0, h2 = 0, h3 = 0, h4 = 0, h8 = 0, tot = 0
        // Prefill prompt
        var i = 0
        while i < prompt.count {
            let end = min(prompt.count, i + chunkRows)
            writeTokens(prompt[i..<end].map(Int32.init), to: scratch.tokens)
            let s = try makeSession()
            try encodeForward(s, rows: end - i, capture: false)
            if end < prompt.count {
                writeTokens(prompt[(i + 1)...end].map(Int32.init), to: scratch.mtpTokens)
                try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden), rows: end - i)
                mtpPosition += end - i
            } else if !generated.isEmpty {
                var nxt = Array(prompt[(i + 1)..<end]).map(Int32.init)
                nxt.append(Int32(generated[0]))
                writeTokens(nxt, to: scratch.mtpTokens)
                try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden), rows: end - i)
                mtpPosition += end - i
            }
            try s.end()
            position += end - i
            i = end
        }
        // Step through generated[0..<n-1], comparing MTP logits for generated[t+1]
        for t in 0..<max(0, generated.count - 1) {
            let target = generated[t + 1]
            let s = try makeSession()
            // MTP output from previous feed is in scratch.mtpPrev -> compute full exact logits
            try head.encode(s.ke, x: ref(scratch.mtpPrev), out: ref(scratch.logits), rows: 1)
            // Advance trunk & MTP by 1 token
            writeTokens([Int32(generated[t])], to: scratch.tokens)
            try encodeForward(s, rows: 1, capture: false)
            writeTokens([Int32(target)], to: scratch.mtpTokens)
            try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden), rows: 1)
            try s.end()
            position += 1; mtpPosition += 1
            let p = scratch.logits.contents().assumingMemoryBound(to: Float.self)
            let tv = p[target]
            var higher = 0
            for v in 0..<V where p[v] > tv { higher += 1; if higher >= 8 { break } }
            tot += 1
            if higher < 1 { h1 += 1 }
            if higher < 2 { h2 += 1 }
            if higher < 3 { h3 += 1 }
            if higher < 4 { h4 += 1 }
            if higher < 8 { h8 += 1 }
        }
        let d = Double(max(1, tot))
        return (tot, Double(h1) / d, Double(h2) / d, Double(h3) / d, Double(h4) / d, Double(h8) / d)
    }
    /// Prints exact ms breakdown across every component plus unique-expert count and `nm` histogram across all 36 MoE layers.
    public func profileDecodeBlock(prompt: [Int], rows T: Int, options o: GenerationOptions) throws {
        generationLock.lock(); defer { generationLock.unlock() }
        guard !isReleased else { throw MetalError.unsupported("engine unloaded") }
        fastMoEKernel = o.fastMoEKernel
        lowLatency = o.lowLatencyScheduling
        fastHalfMath = o.fastHalfMath
        asyncExpertOverlap = o.asyncExpertOverlap
        routerTopP = o.routerTopP
        routerMinK = o.routerMinK
        routerMaxK = o.routerMaxK
        expertCacheBias = o.expertCacheBias
        expertCacheExactTopJ = o.expertCacheExactTopJ
        expertBlockBias = o.expertBlockBias
        expertBlockExactJ = o.expertBlockExactJ
        allowZeroSyncResident = false
        reset()
        defer { reset(); allowZeroSyncResident = false; expertBlockBias = 0.0; routerMaxK = 0; useFastVerifyHead = false }
        if o.fastDraftHead && mtp != nil { _ = try setFastDraftHead(true) }
        useFastDraftHead = o.fastDraftHead && fastHead != nil
        useFastVerifyHead = o.fastVerifyHead && lmHeadColEnergy != nil

        // Prefill prompt except last T tokens so state is realistic
        let preLen = max(1, prompt.count - T)
        var i = 0
        while i < preLen {
            let end = min(preLen, i + chunkRows)
            writeTokens(prompt[i..<end].map(Int32.init), to: scratch.tokens)
            let s = try makeSession()
            try encodeForward(s, rows: end - i, capture: false)
            if mtp != nil {
                let nxt = (i..<end).map { j in Int32(j + 1 < prompt.count ? prompt[j + 1] : prompt[j]) }
                writeTokens(nxt, to: scratch.mtpTokens)
                try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden), rows: end - i)
                mtpPosition += end - i
            }
            try s.end()
            position += end - i
            i = end
        }

        // Now profile ONE warm T-row forward broken down by op category (each category timed with separate GPU commits
        // AND compared against the single-CB total so we see exact GPU compute + barrier/launch overhead).
        let block = (0..<T).map { Int32(prompt[min(prompt.count - 1, preLen + $0)]) }
        writeTokens(block, to: scratch.tokens)
        allowZeroSyncResident = (o.expertCacheBias < 0)

        // 1. Single-CB whole forward + argmax (ground truth wall & GPU ms)
        let savedPos = position
        func runWhole(capture: Bool) throws -> Double {
            position = savedPos
            let s = try makeSession()
            try encodeForward(s, rows: T, capture: capture)
            try encodeArgmax(s, x: ref(scratch.hidden), rows: T)
            try s.end()
            return s.gpuSeconds * 1000.0
        }
        _ = try runWhole(capture: true) // warmup pipelines
        let wholeCapMs = try runWhole(capture: true)
        let wholeNoCapMs = try runWhole(capture: false)

        // CPU rollback cost (52.4 MB memcpy on 40 GDP layers)
        position = savedPos + T
        let rb0 = DispatchTime.now().uptimeNanoseconds
        rollback(keep: max(1, T - 1), of: T)
        let rollbackMs = Double(DispatchTime.now().uptimeNanoseconds - rb0) / 1e9 * 1000.0
        position = savedPos

        // 2. Per-component GPU breakdown across all 52 layers (zero-sync resident path)
        var tMap: [String: Double] = [:]
        func measure(_ key: String, _ body: (GPUSession) throws -> Void) throws {
            let s = try makeSession()
            try body(s)
            try s.end()
            tMap[key, default: 0] += s.gpuSeconds * 1000.0
        }
        let c = config, D = c.hiddenSize, S = c.numResidualStreams, sc = scratch
        let K = c.numExpertsPerTok, L = c.moeLatentSize, I = c.moeIntermediateSize, lim = c.activationTanhClampScale
        var totalUniqE = 0
        var totalActiveSlots = 0
        var moeLayers = 0
        var nmHist = [Int](repeating: 0, count: T + 1)

        try measure("01.embed+bcast") { s in
            try encodeEmbed(s, tokens: ref(sc.tokens), out: ref(sc.h), rows: T)
            try s.ke.broadcastStreams(h: ref(sc.h), streams: ref(sc.streams), rows: T, streamsCount: S, dim: D)
        }
        var sharedSel: Int? = nil
        for layer in layers {
            try measure("02.wideRead+Write") { s in
                if let m = layer.moe, let sr = m.shortcutRead, let sn = m.shortcutNorm {
                    try s.ke.wideRead2RMS(streams: ref(sc.streams), readLogit1: layer.attnWR.read, weight1: layer.inputNorm,
                                          readLogit2: sr, weight2: sn, out1: ref(sc.mixIn), out2: ref(sc.shortIn),
                                          rows: T, streamsCount: S, dim: D, eps: eps)
                } else {
                    try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: layer.attnWR.read, weight: layer.inputNorm,
                                         out: ref(sc.mixIn), rows: T, streamsCount: S, dim: D, eps: eps)
                }
            }
            if let g = layer.gdp {
                let C = c.gdpConvDim, OD = c.gdpOutDim, W = C + OD, KK = c.linearConvKernelDim
                try measure("03.GDP.wqkvg (40L)") { s in try g.wqkvg.encode(s.ke, x: ref(sc.mixIn), out: ref(sc.gdpQKVG), rows: T) }
                try measure("04.GDP.wdb_bf16 (40L)") { s in try g.wdb.encode(s.ke, x: ref(sc.mixIn), out: ref(sc.gdpDB), rows: T) }
                try measure("05.GDP.conv+rec+norm") { s in
                    if KK > 1 { try s.ke.copyRows(src: ref(g.convState), dst: ref(g.convBackup), rows: KK - 1, cols: C, srcStride: C, dstStride: C) }
                    try s.ke.copyRows(src: ref(sc.gdpQKVG), dst: ref(g.convInputSave), rows: T, cols: C, srcStride: W, dstStride: C)
                    try s.ke.gdpConv1dSiLU(convState: ref(g.convState), x: ref(sc.gdpQKVG), weight: g.conv, out: ref(sc.gdpConvOut),
                                           channels: C, seqLen: T, kernelSize: KK, xStride: W, outStride: C)
                    let p = gdpParams(seqLen: T, store: T <= historyRows ? 1 : 2)
                    try s.ke.gdpRecurrence(qkv: ref(sc.gdpConvOut), decayBeta: ref(sc.gdpDB), aLog: g.aLog, dtBias: g.dtBias,
                                           state: ref(g.state), y: ref(sc.gdpY), history: ref(T <= historyRows ? g.history : g.snapshot),
                                           params: p, dk: c.linearKeyHeadDim)
                    try s.ke.rmsNormGated64(x: ref(sc.gdpY), gate: ref(sc.gdpQKVG, floats: C), weight: g.oNorm, out: ref(sc.gdpNormed),
                                            rows: T, groups: OD / 64, eps: eps, xStride: OD, gateStride: W, outStride: OD)
                }
                try measure("06.GDP.o_proj (40L)") { s in try g.oProj.encode(s.ke, x: ref(sc.gdpNormed), out: ref(sc.mixOut), rows: T) }
            } else if let a = layer.mqa {
                try measure("07.MQA.all (12L)") { s in
                    try encodeMQA(s, a, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: savedPos, sharedSel: &sharedSel)
                }
            }
            try measure("02.wideRead+Write") { s in
                try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.mixOut), writeLogit: layer.attnWR.write,
                                   retentionLogit: layer.attnWR.retention, rows: T, streamsCount: S, dim: D,
                                   maxForget: c.wideResidualMaxForget)
                if let fwr = layer.ffnWR, let pn = layer.postNorm {
                    try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                                         rows: T, streamsCount: S, dim: D, eps: eps)
                }
            }
            if let (w1, w2) = layer.dense, let fwr = layer.ffnWR {
                try measure("08.DenseFFN (4L)") { s in
                    try w1.encode(s.ke, x: ref(sc.ffnIn), out: ref(sc.denseH), rows: T)
                    try s.ke.clampedReLU2(x: ref(sc.denseH), out: ref(sc.denseH), count: T * w1.outDim, clamp: lim)
                    try w2.encode(s.ke, x: ref(sc.denseH), out: ref(sc.ffnOut), rows: T)
                }
                try measure("02.wideRead+Write") { s in
                    try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                       retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D, maxForget: c.wideResidualMaxForget)
                }
            } else if let m = layer.moe, let fwr = layer.ffnWR,
                      case .streamed(let st, let signs) = m.experts, let (sgn1, sgn2) = signs {
                let slab = st.slab, rec = slab.recordBytes, lay = slab.layout
                let w1w = slab.segmentRef("w1.weight")!, w1rs = slab.segmentRef("w1.rscale")!
                let w2w = slab.segmentRef("w2.weight")!, w2rs = slab.segmentRef("w2.rscale")!
                let rowIdx = slab.segmentRef("w1.row_idx"), packedRows = lay.packedHiddenDims ?? I
                try measure("09.MoE.gate+router+dn") { s in
                    try m.gate.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.moeLogits), rows: T)
                    try s.ke.routerTopK(logits: ref(sc.moeLogits), bias: m.routerBias, outIds: ref(sc.moeIds), outWeights: ref(sc.moeW),
                                        rows: T, numExperts: c.nRoutedExperts, topK: K, scale: c.routedScalingFactor,
                                        sigmoid: c.scoringFunc == "sigmoid", biasOnLogits: c.routerBiasSpace == "logit",
                                        normTopK: c.normTopkProb, topP: routerTopP, minK: routerMinK,
                                        slotLUT: st.slotLUTRef, cacheBias: -1.0, exactTopJ: 0,
                                        blockBias: expertBlockBias, blockExactJ: expertBlockExactJ, maxK: routerMaxK)
                    try m.down.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.routedIn), rows: T)
                    try s.ke.oqhHadamard256(x: ref(sc.routedIn), signs: sgn1, out: ref(sc.routedRot), rows: T, dim: L)
                    if T > 1 { try s.ke.moeExpertGroup(indices: ref(sc.moeIds), scores: ref(sc.moeW), table: moeTable, nSlots: T * K, nTok: T) }
                }
                // Inspect exact unique experts & member-count histogram!
                moeLayers += 1
                let idsP = sc.moeIds.contents().assumingMemoryBound(to: Int32.self)
                let wP = sc.moeW.contents().assumingMemoryBound(to: Float.self)
                var counts: [Int32: Int] = [:]
                for slot in 0..<(T * K) where wP[slot] > 0 {
                    counts[idsP[slot], default: 0] += 1
                    totalActiveSlots += 1
                }
                totalUniqE += counts.count
                for (_, cnt) in counts { nmHist[min(T, cnt)] += 1 }

                try measure("10.MoE.shared (36L)") { s in
                    try m.sharedW1.encode(s.ke, x: ref(sc.ffnIn), out: ref(sc.sharedH), rows: T)
                    try s.ke.clampedReLU2(x: ref(sc.sharedH), out: ref(sc.sharedH), count: T * m.sharedW1.outDim, clamp: lim)
                    try m.sharedW2.encode(s.ke, x: ref(sc.sharedH), out: ref(sc.ffnOut), rows: T, accumulate: false)
                }
                try measure("11.MoE.oQh2.W1 (36L)") { s in
                    if rowIdx != nil { try s.ke.zeroF32(out: ref(sc.moeH), count: T * K * I) }
                    try s.ke.oqh2W1Fast(x: ref(sc.routedRot), weight: w1w, rscale: w1rs, rowIdx: rowIdx,
                                        indices: ref(sc.moeIds), scores: ref(sc.moeW), out: ref(sc.moeH),
                                        inDim: L, outDim: I, packedRows: packedRows, topK: K, nTok: T, limit: lim,
                                        wStride: rec / 4, rsStride: rec / 2, idxStride: rowIdx != nil ? rec / 2 : 0,
                                        table: T > 1 ? moeTable : nil, halfMath: fastHalfMath)
                }
                try measure("12.MoE.oQh2.Had2+W2") { s in
                    try s.ke.oqhHadamard256(x: ref(sc.moeH), signs: sgn2, out: ref(sc.moeH), rows: T * K, dim: I, scores: ref(sc.moeW))
                    try s.ke.oqh2W2Fast(h: ref(sc.moeH), weight: w2w, rscale: w2rs,
                                        indices: ref(sc.moeIds), scores: ref(sc.moeW), part: ref(sc.moePart),
                                        inDim: I, outDim: L, topK: K, nTok: T, wStride: rec / 4, rsStride: rec / 2,
                                        table: T > 1 ? moeTable : nil, halfMath: fastHalfMath)
                }
                try measure("13.MoE.wsum+up (36L)") { s in
                    try s.ke.moeWSumRMSNorm(part: ref(sc.moePart), scores: ref(sc.moeW), weight: m.expertNorm,
                                            raw: ref(sc.routedOut), out: ref(sc.routedNormed), rows: T, dim: L, topK: K, eps: eps)
                    try m.up.encode(s.ke, x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T, accumulate: true)
                }
                try measure("02.wideRead+Write") { s in
                    try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                       retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D, maxForget: c.wideResidualMaxForget)
                }
            }
        }
        try measure("14.finalNorm+lmHead") { s in
            try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: readout, weight: finalNorm, out: ref(sc.hidden),
                                 rows: T, streamsCount: S, dim: D, eps: eps)
            try encodeArgmax(s, x: ref(sc.hidden), rows: T)
        }

        // 3. Profile MTP draft (feed T=3 + 2x step T=1 + 3x draftArgmax)
        var mtpFeedMs = 0.0, mtpStepMs = 0.0, draftHeadMs = 0.0
        if mtp != nil {
            let feedN = min(3, T)
            writeTokens(Array(block.prefix(feedN)), to: scratch.mtpTokens)
            let savedMTP = mtpPosition
            do {
                let s = try makeSession()
                try encodeMTP(s, tokens: ref(sc.mtpTokens), hidden: ref(sc.hidden), rows: feedN)
                try s.end(); mtpFeedMs = s.gpuSeconds * 1000.0
            }
            do {
                let s = try makeSession()
                try encodeDraftArgmax(s, x: ref(sc.mtpOut, floats: (feedN - 1) * D), outRow: 0)
                try s.end(); draftHeadMs = s.gpuSeconds * 1000.0
            }
            do {
                let s = try makeSession()
                try encodeMTP(s, tokens: ref(sc.outIdx), hidden: ref(sc.mtpPrev), rows: 1)
                try s.end(); mtpStepMs = s.gpuSeconds * 1000.0
            }
            mtpPosition = savedMTP
        }

        let sumMs = tMap.values.reduce(0, +)
        print(String(format: "=== PROFILE T=%d (topP=%.2f minK=%d blk=%.1f J=%d half=%@) ===",
                     T, o.routerTopP, o.routerMinK, o.expertBlockBias, o.expertBlockExactJ, o.fastHalfMath ? "on" : "off"))
        print(String(format: "  Single-CB verify+lmHead: %.2f ms (capture=on) | %.2f ms (capture=off) | CPU rollback: %.2f ms",
                     wholeCapMs, wholeNoCapMs, rollbackMs))
        let avgUniq = Double(totalUniqE) / Double(max(1, moeLayers))
        let avgAct = Double(totalActiveSlots) / Double(max(1, moeLayers) * T)
        let histStr = (1...T).map { m in String(format: "nm=%d:%.1f", m, Double(nmHist[m]) / Double(max(1, moeLayers))) }.joined(separator: " ")
        print(String(format: "  Routing across 36L: %.2f active E/tok | %.2f uniq E/layer [%@]", avgAct, avgUniq, histStr))
        for k in tMap.keys.sorted() {
            let v = tMap[k]!
            print(String(format: "  %-22s %6.2f ms (%4.1f%%)", (k as NSString).utf8String!, v, 100.0 * v / max(0.001, sumMs)))
        }
        print(String(format: "  %-22s %6.2f ms", ("SUM (isolated CBs)" as NSString).utf8String!, sumMs))
        if mtp != nil {
            print(String(format: "  MTP draft: feed(T=%d)=%.2fms + 2x step(T=1)=%.2fms + 3x head=%.2fms -> %.2f ms total",
                         min(3, T), mtpFeedMs, 2 * mtpStepMs, 3 * draftHeadMs, mtpFeedMs + 2 * mtpStepMs + 3 * draftHeadMs))
        }
    }

    // MARK: Generation

    /// Synchronous generation core. Returns generated token ids.
    @discardableResult
    public func generateTokens(prompt: [Int], options o: GenerationOptions,
                               onEvent: ((GenerationEvent) -> Void)? = nil) throws -> (tokens: [Int], telemetry: TelemetrySnapshot) {
        try generateCore(prompt: prompt, options: o, cancel: nil, emit: onEvent ?? { _ in })
    }

    /// Synchronous generation with cooperative cancellation (`isCancelled` is polled after every emitted token).
    @discardableResult
    public func generateTokens(prompt: [Int], options o: GenerationOptions, isCancelled: @escaping () -> Bool,
                               onEvent: ((GenerationEvent) -> Void)? = nil) throws -> (tokens: [Int], telemetry: TelemetrySnapshot) {
        try generateCore(prompt: prompt, options: o, cancel: isCancelled, emit: onEvent ?? { _ in })
    }

    func generateCore(prompt: [Int], options o: GenerationOptions, cancel: (() -> Bool)?,
                      emit: (GenerationEvent) -> Void) throws -> (tokens: [Int], telemetry: TelemetrySnapshot) {
        generationLock.lock(); defer { generationLock.unlock() }
        guard !isReleased else { throw MetalError.unsupported("engine unloaded") }
        guard !prompt.isEmpty else { throw MetalError.unsupported("empty prompt") }
        // Low-latency scheduling: run this decode at user-interactive QoS (restored afterwards).
        let ll = o.lowLatencyScheduling
        let savedQoS = qos_class_self()
        if ll && savedQoS != QOS_CLASS_USER_INTERACTIVE { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) }
        defer { if ll && savedQoS != QOS_CLASS_USER_INTERACTIVE { pthread_set_qos_class_self_np(savedQoS, 0) } }
        gpuSecondsTotal = 0
        let streamedBytes0 = streamer?.stats.bytes ?? 0
        let streamedSec0 = streamer?.stats.seconds ?? 0
        var tel = TelemetrySnapshot()
        tel.promptTokens = prompt.count
        tel.activeGBPerToken = config.estimateActiveBytesPerToken().totalGB
        let greedy = o.temperature <= 0
        let useMTP = greedy && o.useMTP && mtp != nil
        let usePLD = greedy && o.usePLD && maxRows > 1
        let adaptive = o.adaptiveMTP
        // Per-request kernel & routing selection; the draft head is built lazily (from the loaded lm_head) / released here.
        fastMoEKernel = o.fastMoEKernel
        lowLatency = ll
        fastHalfMath = o.fastHalfMath
        asyncExpertOverlap = o.asyncExpertOverlap
        routerTopP = o.routerTopP
        routerMinK = o.routerMinK
        routerMaxK = o.routerMaxK
        expertCacheBias = o.expertCacheBias
        expertCacheExactTopJ = o.expertCacheExactTopJ
        expertBlockBias = 0.0
        expertBlockExactJ = o.expertBlockExactJ
        try setDenseShadow(sharedBits: o.denseShadowSharedBits, gdpBits: o.denseShadowGDPBits)
        allowZeroSyncResident = false
        prefillForcePromote = (o.expertCacheBias < 0)
        softRefreshActive = false
        defer { allowZeroSyncResident = false; prefillForcePromote = false; softRefreshActive = false; expertBlockBias = 0.0; routerMaxK = 0; useFastVerifyHead = false }
        if !o.fastDraftHead { try setFastDraftHead(false) } else if useMTP { try setFastDraftHead(true) }
        fastHeadExtraCount = 0
        fastHeadExtraSet.removeAll(keepingCapacity: true)
        var fastDraftUsable = o.fastDraftHead && fastHead != nil
        if fastDraftUsable, let f = fastHead, f.draftVocabLimit < config.vocabSize {
            // Seed exact-rescore extra candidate slots with prompt tokens >= draftVocabLimit; auto-bypass draft-head
            // prefix cap if >20% of prompt tokens are high-ID (e.g. non-Latin multilingual prompts).
            var highToks = 0
            let pCand = f.cand.contents().assumingMemoryBound(to: Int32.self)
            let pDraftCand = f.draftCand.contents().assumingMemoryBound(to: Int32.self)
            for t in prompt where t >= f.draftVocabLimit && t < config.vocabSize {
                highToks += 1
                if fastHeadExtraCount < f.maxExtraCands && fastHeadExtraSet.insert(t).inserted {
                    pCand[f.nCand + fastHeadExtraCount] = Int32(t)
                    pDraftCand[f.draftNCand + fastHeadExtraCount] = Int32(t)
                    fastHeadExtraCount += 1
                }
            }
            if prompt.count >= 8 && highToks * 5 > prompt.count { fastDraftUsable = false }
        }
        useFastDraftHead = o.fastDraftHead && fastDraftUsable
        useFastVerifyHead = o.fastVerifyHead && lmHeadColEnergy != nil
        tel.fastDraftHeadActive = useMTP && useFastDraftHead
        tel.fastMoEActive = o.fastMoEKernel
        let diagnose = o.diagnoseDraftHead && useFastDraftHead
        var rng = SplitMix64(seed: o.seed)
        let maxCtx = options.maxContext
        guard prompt.count < maxCtx else { throw MetalError.unsupported("prompt (\(prompt.count)) exceeds context \(maxCtx)") }

        var decoder = tokenizer.map { TekkenTokenizer.StreamDecoder(tokenizer: $0) }
        var think = MistralOutputParser()
        var generated: [Int] = []
        generated.reserveCapacity(o.maxTokens)
        var finish: FinishReason = .maxTokens
        let D = config.hiddenSize
        @inline(__always) func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
        func session() throws -> GPUSession { try makeSession() }
        var draftGPU = 0.0, verifyGPU = 0.0
        func finishSession(_ s: GPUSession, draft: Bool? = nil) throws {
            try s.end()
            gpuSecondsTotal += s.gpuSeconds
            if let d = draft { if d { draftGPU += s.gpuSeconds } else { verifyGPU += s.gpuSeconds } }
        }
        var rowsHist = [Int](repeating: 0, count: 33)
        var rowsGPU = [Double](repeating: 0, count: 33)
        let outIdxP = scratch.outIdx.contents().assumingMemoryBound(to: Int32.self)
        let outProbP = scratch.outProb.contents().assumingMemoryBound(to: Float.self)

        func emitToken(_ t: Int) -> Bool {
            generated.append(t)
            if (useFastDraftHead || useFastVerifyHead), let f = fastHead, t >= f.draftVocabLimit && t < config.vocabSize,
               fastHeadExtraCount < f.maxExtraCands, fastHeadExtraSet.insert(t).inserted {
                if f.vocabLimit < config.vocabSize {
                    f.cand.contents().assumingMemoryBound(to: Int32.self)[f.nCand + fastHeadExtraCount] = Int32(t)
                }
                f.draftCand.contents().assumingMemoryBound(to: Int32.self)[f.draftNCand + fastHeadExtraCount] = Int32(t)
                fastHeadExtraCount += 1
            }
            var text = ""
            if var d = decoder { text = d.push(t); decoder = d }
            emit(.token(id: t, text: text))
            if let tk = tokenizer {
                // [THINK] / [/THINK] / [TOOL_CALLS] / [ARGS] / [CALL_ID] are special (skipped by the stream
                // decoder): feed their literal text so tool calls are never silently swallowed.
                for p in think.push(token: t, text: text, tokenizer: tk) { emitPiece(p) }
            }
            if o.stopOnEOS && t == config.eosTokenId { finish = .eos; return false }
            if generated.count >= o.maxTokens { finish = .maxTokens; return false }
            if cancel?() == true { finish = .cancelled; return false }
            if position + 1 >= maxCtx { finish = .contextFull; return false }
            if o.telemetryInterval > 0 && generated.count % o.telemetryInterval == 0 {
                // live NVMe / LFRU counters (cumulative since load), not only at `.finished`
                updateStreamingTelemetry()
                emit(.telemetry(tel))
            }
            return true
        }
        func updateStreamingTelemetry() {
            tel.expertCache = expertCacheMetrics
            if let st = streamer?.stats {
                tel.streamedBytes = st.bytes - streamedBytes0
                let dt = st.seconds - streamedSec0
                tel.streamedGBps = dt > 0 ? Double(tel.streamedBytes) / dt / 1e9 : 0
            }
        }
        func emitPiece(_ p: MistralOutputParser.Piece) {
            switch p {
            case .reasoning(let s): emit(.reasoning(s))
            case .content(let s): emit(.content(s))
            case .toolCall(let c): emit(.toolCall(c))
            }
        }
        func sampleLast(_ s: GPUSession, row: Int) throws {
            try head.encode(s.ke, x: ref(scratch.hidden, floats: row * D), out: ref(scratch.logits), rows: 1)
        }

        // MTP bookkeeping: after every target pass the committed (hidden_j, next_j) pairs are fed to the MTP
        // layer lazily, as the first work of the *next* command buffer (draft or verify), so feeding never costs
        // its own commit. `mtpTokens` holds the pending tokens; their hidden rows stay in `scratch.hidden`.
        var pendingFeedRows = 0
        func encodePendingFeed(_ s: GPUSession) throws {
            guard pendingFeedRows > 0 else { return }
            try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden), rows: pendingFeedRows)
            mtpPosition += pendingFeedRows
            pendingFeedRows = 0
        }

        // ---- prefix cache: resume from the live state / a pool snapshot (or reset), then prefill only the suffix
        let t0 = now()
        var cacheNs: UInt64 = 0
        var resume = 0
        if o.usePrefixCache && prompt.count > 1 {
            let tc = now()
            (resume, tel.prefixCacheSource) = try resumeFromCache(prompt, requireMTP: useMTP)
            cacheNs += now() - tc
        } else {
            reset()
        }
        tel.cachedPrefixTokens = resume
        invalidateLive()   // the state now diverges from any recorded token sequence until generation completes
        if useMTP && position > mtpPosition {
            // Feed the resumed state's pending (hidden_j, token_{j+1}) MTP pairs: the next tokens come from this prompt,
            // exactly as a cold prefill feeds them.
            let n = position - mtpPosition
            writeTokens(prompt[(mtpPosition + 1)...position].map { Int32($0) }, to: scratch.mtpTokens)
            let s = try session()
            try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden), rows: n)
            try finishSession(s)
            mtpPosition += n
        }

        // ---- prefill (interior chunks up to `chunkRows`, while keeping the rewind snapshot aligned at 8-token
        // granularity so Retry / edited history re-prefills at most 8 tokens)
        var first = 0
        var lastFeedRows = 0
        let prefillStep = fastMoEKernel ? chunkRows : min(8, chunkRows)
        let lastStart = (prompt.count - 1) / 8 * 8
        var i = resume
        let cacheBeforePrefill = expertCacheMetrics
        while i < prompt.count {
            if o.usePrefixCache && i == lastStart && i > 0
                && (i > resume || sessionPool.rewindTokens.map { !prompt.starts(with: $0) || $0.count != i } ?? true) {
                // Rewind point: Retry / Stop + resend of this prompt re-prefills only the final chunk.
                let tc = now()
                sessionPool.insert(try captureSnapshot(kind: .rewind, tokens: Array(prompt[..<i]), mtpAligned: useMTP))
                cacheNs += now() - tc
            }
            var end = min(prompt.count, (i / prefillStep + 1) * prefillStep)
            if i < lastStart && end > lastStart { end = lastStart }
            let chunk = prompt[i..<end].map { Int32($0) }
            let isLast = end == prompt.count
            writeTokens(chunk, to: scratch.tokens)
            let s = try session()
            try encodeForward(s, rows: chunk.count, capture: false)
            if isLast {
                if greedy { try encodeArgmax(s, x: ref(scratch.hidden, floats: (chunk.count - 1) * D), rows: 1) }
                else { try sampleLast(s, row: chunk.count - 1) }
            } else if useMTP {
                writeTokens(prompt[(i + 1)...end].map { Int32($0) }, to: scratch.mtpTokens)
                try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden), rows: chunk.count)
            }
            try finishSession(s)
            position += chunk.count
            if !isLast && useMTP { mtpPosition += chunk.count }
            if isLast {
                first = greedy ? Int(outIdxP[0])
                    : Sampler.sample(scratch.logits.contents().assumingMemoryBound(to: Float.self), count: config.vocabSize,
                                     temperature: o.temperature, topP: o.topP, rng: &rng)
                if useMTP {
                    var nexts = Array(prompt[(i + 1)..<end]).map { Int32($0) }
                    nexts.append(Int32(first))
                    writeTokens(nexts, to: scratch.mtpTokens)
                    pendingFeedRows = chunk.count
                    lastFeedRows = chunk.count
                }
            }
            i = end
        }
        tel.prefillSeconds = Double(now() - t0) / 1e9
        tel.prefixCacheSeconds = Double(cacheNs) / 1e9
        emit(.promptProcessed(tokens: prompt.count, seconds: tel.prefillSeconds))
        let cacheAfterPrefill = expertCacheMetrics
        let prefillHits = (cacheAfterPrefill?.hits ?? 0) - (cacheBeforePrefill?.hits ?? 0)
        let prefillMisses = (cacheAfterPrefill?.misses ?? 0) - (cacheBeforePrefill?.misses ?? 0)
        let prefillTotal = prefillHits + prefillMisses
        // Only run 1 opening NVMe sync warm-up verify round when cache is cold (< 78% prefill hit rate).
        let needWarmOpening = (o.expertCacheBias < 0) && tel.cachedPrefixTokens == 0
            && prefillTotal > 0 && prefillHits * 100 < prefillTotal * 78

        // ---- decode
        let t1 = now()
        var next = first
        var running = emitToken(next)
        let drafter = usePLD ? SeamAwareNgramDrafter(history: prompt) : nil
        var pld = PLDController()
        var consecStalls = 0, cooldownRem = 0, cooldownLen = 1
        var lastP1: Float = 1
        let mtpDepth = max(1, min(o.mtpDepthOverride ?? (mtp?.depth ?? 3), maxRows - 1))
        var committed: [Int] = []   // decode tokens written into the KV / recurrent state

        while running {
            let budget = o.maxTokens - generated.count
            let ctxRoom = maxCtx - position - 2
            var drafts: [Int] = []
            var usedPLD = false, usedMTP = false

            // Precompute zero-sync verify flags so non-adaptive MTP can fuse Draft + Verify into 1 single GPU command buffer!
            let refreshDue = o.expertCacheRefreshEvery > 0 && tel.verifyRounds > 0
                && (tel.verifyRounds % o.expertCacheRefreshEvery == 0)
            let warmOpening = needWarmOpening && tel.verifyRounds < 1
            prefillForcePromote = warmOpening || refreshDue
            softRefreshActive = refreshDue
            allowZeroSyncResident = (o.expertCacheBias < 0) && !refreshDue && !warmOpening
            expertBlockBias = o.expertBlockBias

            var fusedSession: GPUSession? = nil
            var fusedSteps = 0
            var treeSplit = 0
            var treeBranchA = 0
            var treeBranchB = 0

            if greedy && (useMTP || usePLD) {
                // A. zero-cost seam-aware prompt lookup
                if let provide = testDraftProvider, usePLD {
                    let limit = min(maxRows - 1, budget, ctxRoom)
                    if limit > 0 { drafts = Array(provide(generated.count, limit).prefix(limit)); usedPLD = !drafts.isEmpty }
                } else if let d = drafter {
                    let limit = min(maxRows - 1, budget, ctxRoom)
                    if limit > 0, let p = d.propose(anchor: next, count: limit) {
                        drafts = Array(p.tokens.prefix(pld.cap(for: p, limit: limit, mtpAvailable: useMTP)))
                        usedPLD = !drafts.isEmpty
                        if drafts.count > 7 { tel.wideCopyRounds += 1 }
                    }
                }
                // B. MTP draft chain or 2-branch Eagle-2 tree (fast draft head; confidence-gated early stop or 1-CB fused draft+verify)
                if drafts.isEmpty, useMTP {
                    let depth = min(mtpDepth, budget, ctxRoom)
                    if adaptive && cooldownRem > 0 {
                        cooldownRem -= 1
                        tel.cooldownSkips += 1
                    } else if depth > 0 {
                        usedMTP = true
                        let committedMTP: Int
                        let bBMax = max(1, min(2, o.treeMTPBranchB))
                        let canTree: Bool = {
                            guard o.treeMTP && !adaptive && !diagnose && useFastDraftHead && fastHead != nil else { return false }
                            if case .affine(let b, _, _) = head.kind, b == 4 { return min(depth, 7 - bBMax) >= 2 && min(bBMax, budget, ctxRoom) >= 1 }
                            return false
                        }()
                        let fuseDV = !adaptive && !diagnose && allowZeroSyncResident
                        if fuseDV { writeTokens([Int32(next)], to: scratch.tokens) }
                        var s = try session()
                        try encodePendingFeed(s)
                        committedMTP = mtpPosition
                        if canTree {
                            let bA = min(depth, 7 - bBMax)
                            let bB = min(bBMax, budget, ctxRoom, 7 - bA)
                            // Save root mtpPrev only if Branch B needs an extra MTP step (`bB >= 2`), then extract exact top-2 [a1, b1]
                            if bB >= 2 {
                                try s.ke.copyRows(src: ref(scratch.mtpPrev), dst: ref(scratch.mtpRootPrev), rows: 1, cols: D, srcStride: D, dstStride: D)
                            }
                            try encodeDraftTop2(s, x: ref(scratch.mtpOut, floats: (lastFeedRows - 1) * D), outRow: maxRows)
                            try s.ke.copyU32(src: ref(scratch.outIdx, floats: maxRows), dst: ref(scratch.outIdx), count: 1)
                            var steps = 1
                            while steps < bA {
                                try encodeMTP(s, tokens: ref(scratch.outIdx, floats: steps - 1), hidden: ref(scratch.mtpPrev), rows: 1)
                                mtpPosition += 1
                                try encodeDraftArgmax(s, x: ref(scratch.mtpOut), outRow: steps, computeProb: false, diagnose: false)
                                steps += 1
                            }
                            // Branch B: rewind MTP position to committedMTP, seed with b1 = outIdx[maxRows + 1] (zero extra MTP calls when bB == 1!)
                            mtpPosition = committedMTP
                            try s.ke.copyU32(src: ref(scratch.outIdx, floats: maxRows + 1), dst: ref(scratch.outIdx, floats: bA), count: 1)
                            var bSteps = 1
                            while bSteps < bB {
                                let hidRef = (bSteps == 1) ? ref(scratch.mtpRootPrev) : ref(scratch.mtpPrev)
                                try encodeMTP(s, tokens: ref(scratch.outIdx, floats: bA + bSteps - 1), hidden: hidRef, rows: 1)
                                mtpPosition += 1
                                try encodeDraftArgmax(s, x: ref(scratch.mtpOut), outRow: bA + bSteps, computeProb: false, diagnose: false)
                                bSteps += 1
                            }
                            mtpPosition = committedMTP
                            treeBranchA = bA; treeBranchB = bB; treeSplit = 1 + bA
                            let totalDrafts = bA + bB
                            if fuseDV {
                                try s.ke.copyU32(src: ref(scratch.outIdx), dst: ref(scratch.tokens, floats: 1), count: totalDrafts)
                                fusedSession = s
                                fusedSteps = totalDrafts
                            } else {
                                try finishSession(s, draft: true)
                                for j in 0..<totalDrafts { drafts.append(Int(outIdxP[j])) }
                            }
                        } else {
                        try encodeDraftArgmax(s, x: ref(scratch.mtpOut, floats: (lastFeedRows - 1) * D), outRow: 0, computeProb: adaptive, diagnose: diagnose)
                        var steps = 1
                        if !adaptive {
                            // one command buffer: feed + d1 + chained d2..d_depth (argmax output feeds the next embedding)
                            while steps < depth {
                                try encodeMTP(s, tokens: ref(scratch.outIdx, floats: steps - 1), hidden: ref(scratch.mtpPrev), rows: 1)
                                mtpPosition += 1
                                try encodeDraftArgmax(s, x: ref(scratch.mtpOut), outRow: steps, computeProb: false, diagnose: diagnose)
                                steps += 1
                            }
                            if fuseDV {
                                // Zero-sync 1-CB fused Draft + Verify: copy drafted token IDs directly into scratch.tokens[1...steps] on GPU!
                                try s.ke.copyU32(src: ref(scratch.outIdx), dst: ref(scratch.tokens, floats: 1), count: steps)
                                fusedSession = s
                                fusedSteps = steps
                            } else {
                                try finishSession(s, draft: true)
                            }
                        } else if depth >= 4 && o.minFirstProb <= 0 {
                            // 2-stage chained adaptive MTP: draft d1..d3 in 1 CB, then extend d4..d_depth ONLY if cumP >= minContinueProb!
                            let s1 = min(3, depth)
                            while steps < s1 {
                                try encodeMTP(s, tokens: ref(scratch.outIdx, floats: steps - 1), hidden: ref(scratch.mtpPrev), rows: 1)
                                mtpPosition += 1
                                try encodeDraftArgmax(s, x: ref(scratch.mtpOut), outRow: steps, diagnose: diagnose)
                                steps += 1
                            }
                            try finishSession(s, draft: true)
                            var cumP: Float = 1.0
                            for j in 0..<steps { cumP *= outProbP[j] }
                            lastP1 = outProbP[0]
                            if cumP >= o.minContinueProb && steps < depth {
                                s = try session()
                                while steps < depth {
                                    try encodeMTP(s, tokens: ref(scratch.outIdx, floats: steps - 1), hidden: ref(scratch.mtpPrev), rows: 1)
                                    mtpPosition += 1
                                    try encodeDraftArgmax(s, x: ref(scratch.mtpOut), outRow: steps, diagnose: diagnose)
                                    steps += 1
                                }
                                try finishSession(s, draft: true)
                            } else if steps < depth {
                                tel.mtpEarlyStops += 1
                            }
                        } else {
                            try finishSession(s, draft: true)
                            var cumP = outProbP[0]
                            lastP1 = cumP
                            if cumP < o.minFirstProb { steps = 0; tel.mtpZeroDraftRounds += 1 }
                            while steps > 0 && steps < depth {
                                if cumP < o.minContinueProb { tel.mtpEarlyStops += 1; break }
                                s = try session()
                                try encodeMTP(s, tokens: ref(scratch.outIdx, floats: steps - 1), hidden: ref(scratch.mtpPrev), rows: 1)
                                mtpPosition += 1
                                try encodeDraftArgmax(s, x: ref(scratch.mtpOut), outRow: steps, diagnose: diagnose)
                                try finishSession(s, draft: true)
                                cumP *= outProbP[steps]
                                steps += 1
                            }
                        }
                        mtpPosition = committedMTP
                        if fusedSession == nil {
                            for j in 0..<steps { drafts.append(Int(outIdxP[j])) }
                            usedMTP = steps > 0
                            if diagnose {
                                tel.draftHeadChecks += steps
                                for j in 0..<steps where outIdxP[j] != outIdxP[j + maxRows] { tel.draftHeadMismatches += 1 }
                            }
                        }
                        }
                    }
                }
            }

            // C. target verification of [next, drafts...] (+ exact rollback of rejected rows)
            let T: Int
            let s: GPUSession
            if let fs = fusedSession {
                T = 1 + fusedSteps
                s = fs
            } else {
                let block = [Int32(next)] + drafts.map { Int32($0) }
                T = block.count
                writeTokens(block, to: scratch.tokens)
                s = try session()
                try encodePendingFeed(s)
            }
            if greedy {
                try encodeForward(s, rows: T, capture: T > 1, treeSplit: treeSplit)
                try encodeArgmax(s, x: ref(scratch.hidden), rows: T)
                let nDrafts = fusedSession != nil ? fusedSteps : drafts.count
                if !usedPLD && treeSplit == 0 && o.acceptMargin > 0 && nDrafts > 0, case .affine(let bits, let scl, let bia) = head.kind, bits == 4 {
                    // Exact 4-bit logit evaluation of neural MTP drafted tokens (`scratch.tokens[1..<T]`) for near-tie verification.
                    // Never applied to PLD n-gram copy drafts (prevents accepting repetition loops!).
                    try s.ke.lmHeadScoreTokensQ4(x: ref(scratch.hidden), weight: head.weight, scales: scl, biases: bia,
                                                 tokenIds: ref(scratch.tokens, floats: 1), outLogits: ref(scratch.draftLogits),
                                                 rows: nDrafts, inDim: D)
                }
            } else {
                try encodeForward(s, rows: 1, capture: false)
                try sampleLast(s, row: 0)
            }
            try finishSession(s, draft: false)
            if fusedSession != nil {
                let tokP = scratch.tokens.contents().assumingMemoryBound(to: Int32.self)
                for j in 0..<fusedSteps { drafts.append(Int(tokP[1 + j])) }
            }
            position += T
            tel.verifyRounds += 1
            rowsHist[min(T, 32)] += 1
            rowsGPU[min(T, 32)] += s.gpuSeconds
            var k = 0
            let newNext: Int
            var acceptedDrafts: [Int] = []
            if greedy {
                if treeSplit > 0 {
                    // 2-branch Eagle-2 tree verification (100% strict greedy):
                    // Branch A: drafts[0..<treeBranchA] at block rows 1..<treeSplit
                    // Branch B: drafts[treeBranchA..<treeBranchA+treeBranchB] at block rows treeSplit..<T
                    let y0 = Int(outIdxP[0])
                    if y0 == drafts[0] {
                        k = 1
                        while k < treeBranchA && Int32(drafts[k]) == outIdxP[k] { k += 1 }
                        acceptedDrafts = Array(drafts[0..<k])
                        newNext = Int(outIdxP[k])
                        rollbackTree(keepDrafts: k, branchStart: 1, of: T, treeSplit: treeSplit)
                    } else if treeBranchB > 0 && y0 == drafts[treeBranchA] {
                        // Branch B rescue!
                        k = 1
                        while k < treeBranchB && Int32(drafts[treeBranchA + k]) == outIdxP[treeSplit + k - 1] { k += 1 }
                        acceptedDrafts = Array(drafts[treeBranchA..<(treeBranchA + k)])
                        newNext = Int(outIdxP[treeSplit + k - 1])
                        // Compact Branch B hidden rows into contiguous scratch.hidden[1..k] for next round's encodePendingFeed!
                        let hp = scratch.hidden.contents()
                        _ = memcpy(hp + D * 4, hp + treeSplit * D * 4, k * D * 4)
                        rollbackTree(keepDrafts: k, branchStart: treeSplit, of: T, treeSplit: treeSplit)
                    } else {
                        k = 0
                        newNext = y0
                        rollbackTree(keepDrafts: 0, branchStart: 1, of: T, treeSplit: treeSplit)
                    }
                } else {
                    let dLogP = scratch.draftLogits.contents().assumingMemoryBound(to: Float.self)
                    let allowMargin = !usedPLD && o.acceptMargin > 0
                    while k < drafts.count && (Int32(drafts[k]) == outIdxP[k]
                        || (allowMargin && k < 2 && dLogP[k] >= outProbP[k] - o.acceptMargin)) {
                        k += 1
                    }
                    acceptedDrafts = Array(drafts.prefix(k))
                    rollback(keep: k + 1, of: T)
                    newNext = Int(outIdxP[k])
                }
            } else {
                newNext = Sampler.sample(scratch.logits.contents().assumingMemoryBound(to: Float.self), count: config.vocabSize,
                                         temperature: o.temperature, topP: o.topP, rng: &rng)
            }
            if usedPLD {
                tel.pldRounds += 1; tel.pldDrafted += drafts.count; tel.pldAccepted += k
                pld.update(drafted: drafts.count, accepted: k)
            } else if usedMTP {
                tel.mtpRounds += 1
                tel.mtpDrafted += (treeSplit > 0 ? treeBranchA : drafts.count)
                tel.mtpAccepted += k
                pld.streak = 0
                // high-entropy stall: rejected *and* low-confidence first draft, three rounds in a row
                if k == 0 && lastP1 < 0.5 {
                    consecStalls += 1
                    if consecStalls >= 3 { cooldownRem = cooldownLen; cooldownLen = min(cooldownLen * 2, 4); consecStalls = 0 }
                } else if k > 0 {
                    consecStalls = 0; cooldownLen = 1
                }
            }
            committed.append(next)
            committed += acceptedDrafts
            if let d = drafter { d.extend([next] + acceptedDrafts) }
            if useMTP {
                // queue the (hidden_j, next_j) pairs of the kept rows for the MTP layer (exact committed tokens!)
                var feed = [Int32](repeating: 0, count: k + 1)
                for j in 0..<k { feed[j] = Int32(acceptedDrafts[j]) }
                feed[k] = Int32(newNext)
                writeTokens(feed, to: scratch.mtpTokens)
                pendingFeedRows = k + 1
                lastFeedRows = k + 1
            }
            for j in 0..<k where running { running = emitToken(acceptedDrafts[j]) }
            if running { running = emitToken(newNext) }
            next = newNext
            tel.generatedTokens = generated.count
            tel.decodeSeconds = Double(now() - t1) / 1e9
        }
        if var d = decoder { let tail = d.flush(); if !tail.isEmpty { for p in think.push(tail) { emitPiece(p) } } }
        for p in think.finish() { emitPiece(p) }
        if finish == .eos && think.toolCallCount > 0 { finish = .toolCalls }
        tel.generatedTokens = generated.count
        tel.decodeSeconds = Double(now() - t1) / 1e9
        tel.gpuSeconds = gpuSecondsTotal
        tel.draftGPUSeconds = draftGPU
        tel.verifyGPUSeconds = verifyGPU
        tel.verifyRowsHistogram = rowsHist
        tel.verifyGPUSecondsByRows = rowsGPU
        updateStreamingTelemetry()
        tel.gpuAllocatedBytes = context.device.currentAllocatedSize
        // The live state now holds exactly prompt + committed (the final emitted token is the next anchor, not yet in
        // the state); MTP stays aligned only if this request fed it.
        liveTokens = prompt + committed
        precondition(liveTokens.count == position, "live tokens \(liveTokens.count) != position \(position)")
        liveMTPAligned = useMTP
        sessionPool.setLiveTokens(liveTokens.count)
        emit(.finished(reason: finish, telemetry: tel))
        return (generated, tel)
    }

    /// Streaming generation from raw prompt tokens.
    public func generate(promptTokens: [Int], options: GenerationOptions = GenerationOptions()) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let cancel = CancelFlag()
            continuation.onTermination = { _ in cancel.set() }
            let thread = Thread { [self] in
                do {
                    _ = try self.generateCore(prompt: promptTokens, options: options, cancel: { cancel.isSet }) {
                        continuation.yield($0)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            thread.name = "mistral-fast.generate"
            thread.qualityOfService = options.lowLatencyScheduling ? .userInteractive : .userInitiated
            thread.start()
        }
    }

    /// Streaming chat generation (Mistral 5 template with `reasoning_effort`).
    public func generate(messages: [ChatMessage], options: GenerationOptions = GenerationOptions()) -> AsyncThrowingStream<GenerationEvent, Error> {
        guard let tk = tokenizer else {
            return AsyncThrowingStream { $0.finish(throwing: TokenizerError.load("engine has no tokenizer")) }
        }
        return generate(promptTokens: tk.encodeChat(messages, reasoningEffort: options.reasoningEffort), options: options)
    }
}
