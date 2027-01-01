import Foundation
import Metal

public struct EngineOptions: Sendable {
    /// Longest conversation in tokens. The KV / indexer caches start at `contextGrowthStep` rows and grow towards this,
    /// as far as GPU memory allows (`MistralEngine.contextLimit`).
    public var maxContext: Int = 32_768
    /// Context caches are sized in multiples of this many tokens (`>= maxContext` allocates everything at load).
    public var contextGrowthStep: Int = 8_192
    /// Store the main layers' context caches as FP8 rows, the format Mistral runs them with, at about a third of the
    /// memory (`MistralModelConfig.supportsFP8Cache`; other shapes stay FP32). The MTP layer's cache is always FP32.
    public var fp8Cache: Bool = true
    /// Scratch rows = widest verify block (anchor + up to 31 PLD drafts). Activation scratch is tiny
    /// (32 x 3072 x 4 B per buffer); GDP rollback for blocks wider than `historyRows` uses snapshot + replay,
    /// so this does not scale the 786 KB-per-row GDP history.
    public var maxBatchRows: Int = 32
    /// Prompt tokens read per chunk (up to 1,024), separate from `maxBatchRows` so that a longer chunk doesn't enlarge verify
    /// blocks. Longer chunks are faster because more tokens share each expert's weights, and give bit-identical results
    /// (see `MistralEngine.blockRows`). On Nano 512 is only 2% faster than 256, and Stop waits for the chunk to finish.
    /// A `maxBatchRows` below 32 caps it, and so do streamed experts: 2-bit ones at 8, while oQh2 and MXFP4 use
    /// `streamedPrefillChunkRows`.
    public var prefillChunkRows: Int = 256
    /// The same for oQh2 (Flash) and MXFP4 (Nano's original weights) experts streamed from the SSD. A chunk reads each expert it needs once, so longer ones read
    /// far less: 181 GB for a 2,345-token prompt instead of 804 GB in chunks of 32. The activation buffers take
    /// 1.2 MB per token.
    public var streamedPrefillChunkRows: Int = 1_024
    /// Read two neighbouring prompt chunks of streamed oQh2 (Flash) or MXFP4 (Nano's original weights) experts layer by layer,
    /// so an expert both need is read once (`MistralEngine.encodePromptPair`). Same results: a 2,345-token prompt reads 138 GB instead of 181. A second set
    /// of buffers takes about 0.2 MB per token of a chunk (`MistralModelConfig.chunkPairBytes`).
    public var pairPromptChunks = true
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
    /// Long prompt chunks of MXFP4 experts: how many experts to read from the SSD while the GPU works on as many others
    /// (`PromptStaging`). All layers share the two sets.
    public var promptStagingSlots: Int = 32
    public var noCacheStreaming: Bool = true
    /// Share a single global cold staging slab across all streamed oQh2 layers (frees ~3.5 GiB on Flash 422B).
    public var sharedColdSlab: Bool = true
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
    /// Sparse interior token positions at which prefill saves `.checkpoint` snapshots for prefix reuse.
    public var checkpointMilestones: [Int] = [4_096, 16_384, 32_768]
    /// Number of KV rows per immutable `SnapshotPage` when sharing append-only KV pages across snapshots.
    public var kvPageRows: Int = 2_048
    /// Persist evicted / promoted session snapshots on disk for cross-restart prefix reuse.
    public var diskSessionCacheEnabled: Bool = false
    /// Maximum total bytes retained by `DiskSessionStore` (LRU eviction). Applies to every program using the folder.
    public var diskSessionCacheMaxBytes: Int = 8 * 1024 * 1024 * 1024
    /// Keep the limit another program or an earlier run already set for the folder, if there is one.
    public var diskSessionCacheKeepsSharedLimit: Bool = false
    /// Optional override directory for `DiskSessionStore` (defaults to `~/Library/Caches/Chatporteur/Sessions`).
    public var diskSessionCacheDirectory: String? = nil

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
    /// True once `end()` has waited for all of this session's GPU work.
    private(set) var ended = false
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
    @discardableResult
    func commitAsync() throws -> MTLCommandBuffer {
        if encodingActive {
            encodingActive = false
            ke.encoder.endEncoding()
        }
        let committed = cb
        cb.commit()
        inFlight.append(cb)
        (cb, ke) = try Self.make(ctx, lowLatency, qmvMaxRows, fastQMV, useTiledQMM, halfQ4Math)
        encodingActive = true
        return committed
    }

    private func flush(midSync: Bool = false) throws {
        if encodingActive {
            encodingActive = false
            ke.encoder.endEncoding()
        }
        MetalContext.commitAndWait(cb, lowLatency: lowLatency, kind: midSync ? .midSync : .sessionEnd)
        try collectInFlight()
        if let e = cb.error { throw MetalError.commandBuffer("\(e)") }
        gpuSeconds += max(0, cb.gpuEndTime - cb.gpuStartTime)
    }

    func sync() throws {
        try flush(midSync: true)
        (cb, ke) = try Self.make(ctx, lowLatency, qmvMaxRows, fastQMV, useTiledQMM, halfQ4Math)
        encodingActive = true
    }

    func end() throws {
        try flush(midSync: false)
        ended = true
    }

    deinit {
        if encodingActive { ke.encoder.endEncoding() }
        // A session abandoned by an error may still have committed work. Buffers are unretained, so let it finish
        // before anything reallocates them.
        for b in inFlight { b.waitUntilCompleted() }
    }
}

/// Where long prompt chunks put MXFP4 experts that a layer's own slots have no room for. The SSD fills one half while the
/// GPU computes with the other. One layer uses it at a time.
final class PromptStaging {
    let slab: SharedColdSlab
    let perHalf: Int
    /// Slot numbers by half, then by chunk of a pair. The CPU writes one half's while the GPU reads the other's.
    let slotIds: [[MTLBuffer]]

    init(context: MetalContext, recordBytes: Int, perHalf: Int, chunks: Int, slotsPerChunk: Int) throws {
        self.perHalf = perHalf
        slab = try SharedColdSlab(context: context, recordBytes: recordBytes, slots: 2 * perHalf)
        slotIds = try (0..<2).map { _ in
            try (0..<chunks).map { _ in try context.makeBuffer(length: slotsPerChunk * 4, label: "staging.slots") }
        }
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

/// Certified-head survivors and their exact logits for each verify row, read by the CPU sampler.
struct SampleCandidates {
    /// Rows with more survivors fall back to their full logits.
    static let perRow = 8192
    let ids, logits, meta: MTLBuffer
}

/// Mathematically certified 4-bit AMX screening + exact FP32 Q8/Q4 rescoring head (100% provably bit-exact greedy).
/// Kept separate from `FastDraftHead` so MTP drafting and residency tests remain isolated.
final class CertifiedVerifyHead {
    let srcBits, vocab, maxCands: Int
    let hasMean: Bool
    let muNorm: Float
    let weight, scales, biases, mu: MTLBuffer?
    let errEff, ubBuf, candBuf, metaBuf: MTLBuffer
    let buildSeconds: Double
    var pinnedBuffers: [MTLBuffer] { [weight, scales, biases, mu, errEff].compactMap { $0 } }
    var bytes: Int {
        ([weight, scales, biases, mu].compactMap { $0 } + [errEff, ubBuf, candBuf, metaBuf]).reduce(0) { $0 + $1.length }
    }

    init(srcBits: Int, vocab: Int, maxCands: Int, hasMean: Bool, muNorm: Float,
         weight: MTLBuffer?, scales: MTLBuffer?, biases: MTLBuffer?, mu: MTLBuffer?,
         errEff: MTLBuffer, ubBuf: MTLBuffer, candBuf: MTLBuffer, metaBuf: MTLBuffer,
         buildSeconds: Double) {
        self.srcBits = srcBits; self.vocab = vocab; self.maxCands = maxCands
        self.hasMean = hasMean; self.muNorm = muNorm
        self.weight = weight; self.scales = scales; self.biases = biases; self.mu = mu
        self.errEff = errEff; self.ubBuf = ubBuf; self.candBuf = candBuf; self.metaBuf = metaBuf
        self.buildSeconds = buildSeconds
    }
}

/// Settings that can change the hidden/KV/recurrent state produced by a prefix.
/// Decode-only choices (sampling, MTP depth, PLD, scheduling) intentionally do not participate.
public struct PrefixStateProfile: Equatable, Sendable {
    let fastMoEKernel: Bool
    let fastHalfMath: Bool
    let routerTopP: Float
    let routerMinK: Int
    let routerMaxK: Int
    let promptExpertFloor: Int
    let expertCacheBias: Float
    let expertCacheExactTopJ: Int
    let expertCacheRefreshEvery: Int
    let expertBlockBias: Float
    let expertBlockExactJ: Int
    let denseShadowSharedBits: Int
    let denseShadowGDPBits: Int
    let loraKey: String

    public init(_ o: GenerationOptions, loraKey: String = "") {
        fastMoEKernel = o.fastMoEKernel
        fastHalfMath = o.fastHalfMath
        routerTopP = o.routerTopP; routerMinK = o.routerMinK; routerMaxK = o.routerMaxK
        promptExpertFloor = o.promptExpertFloor
        expertCacheBias = o.expertCacheBias; expertCacheExactTopJ = o.expertCacheExactTopJ
        expertCacheRefreshEvery = o.expertCacheRefreshEvery
        expertBlockBias = o.expertBlockBias; expertBlockExactJ = o.expertBlockExactJ
        denseShadowSharedBits = o.denseShadowSharedBits; denseShadowGDPBits = o.denseShadowGDPBits
        self.loraKey = loraKey
    }

    private static func bits(_ v: Float) -> UInt32 { (v == 0 ? 0 : v).bitPattern }

    /// Locale-independent canonical serialization of every field (uses `.bitPattern` for floats).
    public var canonicalKey: String {
        var parts = [
            "moe=\(fastMoEKernel ? 1 : 0)",
            "hm=\(fastHalfMath ? 1 : 0)",
            "rtp=\(Self.bits(routerTopP))",
            "rmk=\(routerMinK)",
            "rxk=\(routerMaxK)",
            "pef=\(promptExpertFloor)",
            "ecb=\(Self.bits(expertCacheBias))",
            "ecj=\(expertCacheExactTopJ)",
            "ecr=\(expertCacheRefreshEvery)",
            "ebb=\(Self.bits(expertBlockBias))",
            "ebj=\(expertBlockExactJ)",
            "dss=\(denseShadowSharedBits)",
            "dsg=\(denseShadowGDPBits)",
        ]
        if !loraKey.isEmpty { parts.append("lora=\(loraKey)") }
        return parts.joined(separator: ",")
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
        let keyRows: ContextRowBuffer
        var keyCache: MTLBuffer { keyRows.buffer }
    }

    struct MQALayer {
        let qkv: Linear, o: Linear
        let indexer: Indexer?
        let useSparse: Bool
        let kv: KVRows
        /// Every context cache of this layer: keys and values, then indexer keys.
        var rowBuffers: [ContextRowBuffer] {
            let ix = indexer.map { [$0.keyRows] } ?? []
            switch kv {
            case .fp32(let k, let v): return [k, v] + ix
            case .fp8(let rows): return [rows] + ix
            }
        }
    }

    enum KVRows {
        case fp32(k: ContextRowBuffer, v: ContextRowBuffer)
        /// Keys and values in one `FP8Cache.kvRowBytes` row; the layer's indexer keys are FP8 too.
        case fp8(ContextRowBuffer)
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

    /// The `var`s are what a prompt chunk still needs while its neighbour runs (`encodePromptPair`). The order is the
    /// initializer's.
    struct Scratch {
        var tokens: MTLBuffer
        let mtpTokens: MTLBuffer
        var streams: MTLBuffer
        let h, mixIn, shortIn, ffnIn, mixOut: MTLBuffer
        var ffnOut, hidden: MTLBuffer
        let gdpQKVG, gdpDB, gdpConvOut, gdpY, gdpNormed: MTLBuffer
        let mqaQKV, mqaAttn, mqaSplitO, mqaSplitM, mqaSplitL, idxNormed, idxQ, idxW, idxScores: MTLBuffer
        var sel: MTLBuffer
        let denseH, moeLogits: MTLBuffer
        var moeIds, moeW, moeSlotIds: MTLBuffer
        var routedIn: MTLBuffer
        var routedRot: MTLBuffer
        let moeH, routedOut, routedNormed, sharedH: MTLBuffer
        let partMax, partIdx, partSum, outIdx, outProb, logits: MTLBuffer
        let verifyCand, lmHeadGroups, draftLogits: MTLBuffer
        let moeGroup, moeTiles: MTLBuffer
        var moePart: MTLBuffer
        let routerStats: MTLBuffer
        let mtpE, mtpCat, mtpX, mtpResid, mtpTmp, mtpOut, mtpPrev, mtpRootPrev: MTLBuffer
        var visionRowMap: MTLBuffer
        let mtpVisionRowMap: MTLBuffer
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
    /// Rows currently allocated in every KV / indexer cache (`<= options.maxContext`); see `reserveContext`.
    public private(set) var contextCapacity: Int
    /// Most rows the context caches can grow to in GPU memory, whatever `maxContext` is. Measured at load and at the start
    /// of every request.
    public private(set) var contextRowsThatFit = Int.max
    /// Longest conversation this engine can hold: `maxContext`, or less if GPU memory runs out first.
    public var contextLimit: Int {
        contextRowsThatFit >= options.maxContext ? options.maxContext : max(1, contextRowsThatFit - contextMargin)
    }
    /// What replies have allocated so far besides the context caches: buffers the engine creates on first use.
    private var replyBufferBytes = 0
    /// GPU memory this process may use. Past it, macOS fails command buffers. Settable for tests.
    var gpuMemoryLimit: Int { didSet { measureContextRowsThatFit() } }
    private weak var lastSession: GPUSession?

    let specs: [LayerSpec]
    let layers: [DecoderLayer]
    let embed: Linear
    let head: Linear
    let finalNorm: BufferRef
    let readout: BufferRef
    let mtp: MTPHead?
    private(set) var scratch: Scratch
    /// The buffers of a pair's other chunk; everything not listed as `var` in `Scratch` is shared. They trade places after
    /// each pair, because `scratch.hidden` must hold the latest rows.
    private(set) var pairScratch: Scratch?
    /// For long prompt chunks of MXFP4 experts.
    let promptStaging: PromptStaging?
    /// Widest verify block.
    let maxRows: Int
    /// Prefill / `forwardArgmax` chunk rows. May exceed `maxRows`.
    let chunkRows: Int
    /// Whether the main layers' context caches are FP8 (`EngineOptions.fp8Cache`).
    public let usesFP8Cache: Bool
    /// Rows in every activation buffer.
    let scratchRows: Int
    /// Prompts are read in whole blocks of this many tokens, one or more per chunk. With 2-bit experts, every kernel
    /// a chunk of whole blocks takes computes a row the same way whatever else is in the chunk, so the chunk size doesn't
    /// change the results by even a bit.
    /// The sparse-attention indexer also scores one block at a time: its buffer has a float per row and context token,
    /// which `MistralModelConfig.kvCacheBytes` counts for 32 rows.
    public static let blockRows = 32
    /// Slots `moe_expert_tiles` can tell apart. Streamed experts are numbered by slab slot: hot ones, then staged ones.
    static let maxExpertSlots = 1_024
    let historyRows: Int
    let eps: Float
    let moeTable: MoEGroupTable
    let moeTiles: MoETileTable

    // Per-request kernel & routing selections (set from GenerationOptions by `generateCore`).
    /// Fast multi-row / grouped 2-bit MoE kernels (also used by `forwardArgmax` / `debugTrace`).
    public var fastMoEKernel = true
    var lowLatency = false
    var useFastDraftHead = false
    var useFastVerifyHead = false
    var useCertifiedVerifyHead = true
    var fastHalfMath = false
    var asyncExpertOverlap = true
    var routerTopP: Float = 1.0
    var routerMinK: Int = 10
    var routerMaxK: Int = 0
    var promptExpertFloor: Int = 0
    var expertCacheBias: Float = 0.0
    var expertCacheExactTopJ: Int = 3
    var expertBlockBias: Float = 0.0
    var expertBlockExactJ: Int = 2
    var allowZeroSyncResident: Bool = false
    /// Allows zero-sync RAM-only Turbo drafting at `warmFraction >= 0.55` during exact self-speculation
    /// (decoding with `--zero-sync` alone keeps the stricter `isCacheWarm` 80% threshold).
    var allowPartialResidentDraft: Bool = false
    var softRefreshActive: Bool = false
    /// Specific MoE layer indices scheduled for selective async soft-refresh on the current decode round.
    var refreshLayers: Set<Int> = []
    /// When true, `refreshLayers` run exact full top-K routing (used on `T = 1` starved-row healing retries).
    var starveExactRefresh: Bool = false
    /// Bitmask of MoE layer indices that actually executed zero-sync resident routing (and wrote `routerStats`) in the last forward.
    var zeroSyncRanMask: UInt64 = 0
    /// Which of `(g.state, g.snapshot)` currently holds the committed state (`0 = state, 1 = snapshot`).
    /// The other buffer holds the pre-block (linear) or post-t0 (tree) checkpoint.
    private var activeGDPBuf: Int = 0
    /// Which half of `g.wideConvOut` / `g.wideDB` (`0` = rows `0..<half`, `1` = rows `half..<2*half`) holds the last captured block.
    private var activeWideBank: Int = 0
    /// Pending GDP replay from `gdpSnap(g)` over `wideConvOut/wideDB[activeWideBank][startRow ..< startRow + count]`.
    private var pendingGDPReplay: (startRow: Int, count: Int)?
    /// History row index (`keep - 1`) to restore from `g.history` -> `gdpState(g)` on the GPU before the next trunk pass.
    private var pendingHistoryRow: Int?
    /// Accepted-prefix `keep` count for deferred GPU `convState` restore (0-CPU-stall rollback!).
    private var pendingConvKeep: Int?
    private var pendingConvBranchStart: Int = 1
    /// When branch B wins a 2-branch tree verify round, compact its accepted KV rows from `base + srcOff` -> `base + 1`.
    private var pendingMQATreeCopy: (base: Int, srcOff: Int, count: Int)?
    private(set) var fastHead: FastDraftHead?
    private(set) var certifiedHead: CertifiedVerifyHead?
    /// Lazily allocated multi-row logits buffer (`<= verifyLogitsMaxRows * vocabSize * 4` B) for speculative sampling
    /// and repetition-penalized verify rounds.
    private var verifyLogitsBuffer: MTLBuffer?
    private static let verifyLogitsMaxRows = 8
    /// Exact logits of the tokens each verify row can sample. Allocated by the first sampled request that uses them.
    private var sampleCandidates: SampleCandidates?
    /// Widest logit range the certified head screens for sampling. Beyond it too many tokens qualify to be worth it.
    private static let maxCertifiedMargin: Float = 8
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
    /// Gates whether loaded dense shadows are active in the current forward pass (false during exact self-spec verify).
    private var useDenseShadows = true
    /// Optional hot-swappable runtime PEFT LoRA adapter (BF16 Metal buffers, zero base-weight mutation).
    private var activeLoRA: LoadedLoRAAdapter?
    private var activeLoRAScale: Float = 1.0
    /// Strength set by `setLoRAScale` that `lockEngine` has yet to apply. Guarded by `loraScaleLock`.
    private var requestedLoRAScale: Float?
    private let loraScaleLock = NSLock()
    private var loraMidBuf: MTLBuffer?
    private var currentLoRAKey: String {
        guard let lora = activeLoRA, activeLoRAScale != 0 else { return "" }
        let s = activeLoRAScale == 0 ? Float(0) : activeLoRAScale
        return "\(lora.fingerprint)@\(s.bitPattern)"
    }
    /// Lazily allocated GPU checkpoint buffers for exact GDP state during Resident-Expert Self-Speculation (~58 MB on 422B).
    private var selfSpecStateBuf: MTLBuffer?
    private var selfSpecConvBuf: MTLBuffer?
    /// Active Turbo-guided speculative NVMe prefetcher during a self-speculation verify round (nil otherwise).
    private var selfSpecPrefetcher: SelfSpecPrefetcher?
    private var activePrefetcher: SelfSpecPrefetcher?
    /// Tests only: replaces prompt-lookup proposals with `(generatedCount, maxDrafts) -> drafts` (still verified).
    var testDraftProvider: ((Int, Int) -> [Int])?
    /// Tests only: replaces the first tokens of each reply as they are emitted. The model state keeps its own tokens.
    var testReply: [Int] = []
    /// Tests only: runs inside each self-speculation draft pass, after the prefetcher started; may throw.
    var testSelfSpecDraftFault: (() throws -> Void)?
    /// Tests only: the background prefetcher still has a live worker.
    var isSelfSpecPrefetcherRunning: Bool { selfSpecPrefetcher?.isRunning ?? false }

    /// Tokens currently in the main KV / recurrent state.
    public internal(set) var position = 0
    private(set) var mtpPosition = 0
    /// Exact token sequence held by the live GPU state (`count == position`); empty = unknown / invalid.
    private(set) var liveTokens: [Int] = []
    /// Media spans embedded inside `liveTokens` (empty for text-only conversations).
    private(set) var liveMediaSpans: [MediaSpan] = []
    /// True if the reply that produced `liveTokens` emitted `[THINK]` reasoning tokens.
    private var liveContainsThink = false
    /// True if `liveTokens` include part of a message that isn't sent yet. The state is dropped when it is displaced.
    private var liveIsDraft = false
    /// Optional streaming Pixtral vision encoder + multimodal projector (nil for text-only checkpoints like Flash).
    public let visionEncoder: PixtralVisionEncoder?
    /// Transient GPU buffer holding encoded vision embeddings during multimodal prefill.
    private var activeVisionEmbeds: MTLBuffer?
    /// Prompt position -> row index inside `activeVisionEmbeds`.
    private var activeVisionPosMap: [Int: Int] = [:]
    /// The MTP KV cache tracks `liveTokens` (rows `< mtpPosition` fed; the rest pending in `scratch.hidden[0...]`).
    private var liveMTPAligned = false
    /// Profile that produced `liveTokens` and every pooled prefix snapshot. Nil means the state provenance is unknown.
    private var livePrefixStateProfile: PrefixStateProfile?
    /// CPU snapshots for multi-turn / multi-chat prefix reuse (see `HotSessionCache.swift`).
    public let sessionPool: HotSessionPool
    /// Serializes changes to the disk cache settings. They don't wait for a running generation.
    private let diskConfigLock = NSLock()
    private let diskStoreLock = NSLock()
    private var _diskSessionStore: DiskSessionStore?
    /// Moves on when the disk cache is cleared or switched on. State made before then stays in RAM.
    private var _diskPeriod: UInt64 = 0
    private var _onDiskSessionCacheChange: (@Sendable () -> Void)?
    /// `currentDiskPeriod()` when the request that made the live state began.
    private var liveDiskPeriod = DiskPeriod()
    /// Chat the live state belongs to.
    private var liveOwner: String?
    /// Deleted chats: nothing made for them is kept or saved any more. Guarded by `diskStoreLock`.
    private var _forgottenOwners = Set<String>()
    private var _diskCacheDirectory: URL
    private var _poolChecksum: UInt64?
    private let sessionChecksumBase: UInt64
    var diskSessionStore: DiskSessionStore? {
        diskStoreLock.lock(); defer { diskStoreLock.unlock() }
        return _diskSessionStore
    }
    private let generationLock = NSLock()
    private var isReleased = false
    private let lastUseLock = NSLock()
    private var _lastUse = -Double.infinity
    /// When the last reply ended, in seconds of system uptime.
    public var lastUse: Double { lastUseLock.withLock { _lastUse } }
    private var gpuSecondsTotal = 0.0

    public var hasMTP: Bool { mtp != nil }
    public var supportsVision: Bool { visionEncoder != nil }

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
    /// Loading throws `CancellationError` soon after `isCancelled`, which runs on several threads, turns true.
    public static func load(modelDirectory: String, options: EngineOptions = EngineOptions(),
                            context: MetalContext? = nil,
                            isCancelled: @Sendable () -> Bool = { false }) throws -> MistralEngine {
        let ctx = try context ?? MetalContext.shared()
        let cfg = try MistralModelConfig.load(path: modelDirectory)
        let reader = try SafetensorsReader(path: modelDirectory)
        let tok = try? TekkenTokenizer(modelDirectory: modelDirectory)
        return try load(reader: reader, config: cfg, tokenizer: tok, options: options, context: ctx, isCancelled: isCancelled)
    }

    /// Load from an opened checkpoint reader. With `packedExpertsDirectory`, the `switch_mlp` tensors of every layer in
    /// the packed manifest are excluded up front: never copied, never mapped into a Metal buffer, never pinned — the
    /// LFRU slabs replace them, so resident memory drops by (almost) their full size.
    public static func load(reader: SafetensorsReader, config cfg: MistralModelConfig, tokenizer tok: TekkenTokenizer? = nil,
                            options: EngineOptions = EngineOptions(), context ctx: MetalContext,
                            isCancelled: @Sendable () -> Bool = { false }) throws -> MistralEngine {
        return try MistralEngine(config: cfg, weights: SafetensorsWeightStore(reader: reader, context: ctx),
                                 tokenizer: tok, options: options, context: ctx, isCancelled: isCancelled)
    }

    public init(config: MistralModelConfig, weights: WeightStore, tokenizer: TekkenTokenizer? = nil,
                options: EngineOptions = EngineOptions(), context: MetalContext,
                isCancelled: @Sendable () -> Bool = { false }) throws {
        guard options.maxContext <= config.maxPositionEmbeddings else {
            throw MetalError.unsupported("a context of \(options.maxContext) tokens is more than this model supports (\(config.maxPositionEmbeddings))")
        }
        self.config = config
        self.context = context
        self.gpuMemoryLimit = Int(clamping: context.device.recommendedMaxWorkingSetSize)
        self.tokenizer = tokenizer
        self.options = options
        self.weights = weights
        self.specs = config.layerSpecs
        self.maxRows = max(1, min(32, options.maxBatchRows))
        self.historyRows = max(0, min(options.historyRows, maxRows))
        self.eps = config.rmsNormEps
        self.usesFP8Cache = options.fp8Cache && config.supportsFP8Cache
        // Snapshots hold a copy of the context caches in RAM. Whatever `maxContext` is, together they may use no more
        // than full slots would at 32k tokens; past that, the least recently used conversation is dropped.
        let gdpFloats = config.gdpOutDim * config.linearKeyHeadDim
            + max(1, config.linearConvKernelDim - 1) * config.gdpConvDim
        let snapshotBytes = config.kvCacheBytes(maxContext: 32_768, maxRows: 0, fp8: usesFP8Cache)
            + config.layerSpecs.filter(\.isLinear).count * gdpFloats * 4 + 32_768 * 8 + maxRows * config.hiddenSize * 4
        self.sessionPool = HotSessionPool(maxSessionSlots: options.sessionSlots,
                                          maxBytes: (max(0, options.sessionSlots) + 1) * snapshotBytes)
        let diskDir = options.diskSessionCacheDirectory.map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? DiskSessionStore.defaultDirectory
        self._diskCacheDirectory = diskDir
        if options.diskSessionCacheEnabled && options.diskSessionCacheMaxBytes > 0 {
            self._diskSessionStore = DiskSessionStore(directory: diskDir, maxBytes: options.diskSessionCacheMaxBytes,
                                                      keepsSharedLimit: options.diskSessionCacheKeepsSharedLimit)
        }
        let ctx = context
        let w = weights
        let S = config.numResidualStreams
        let D = config.hiddenSize
        let maxCtx = options.maxContext
        let startRows = Self.contextRows(for: 1, options: options)
        self.contextCapacity = startRows

        func f32(_ name: String, transform: ((Float) -> Float)? = nil) throws -> BufferRef {
            let vals = try w.floats(name)
            return BufferRef(try ctx.makeBuffer(array: transform.map { vals.map($0) } ?? vals, label: name))
        }
        func optF32(_ name: String, transform: ((Float) -> Float)? = nil) throws -> BufferRef? {
            w.has(name) ? try f32(name, transform: transform) : nil
        }
        func lin(_ name: String) throws -> Linear { try Linear.load(w, name, context: ctx) }
        func zeros(_ n: Int, _ label: String) throws -> MTLBuffer {
            let b = try ctx.makeBuffer(length: n * 4, label: label)
            memset(b.contents(), 0, b.length)
            return b
        }
        let maxForget = config.wideResidualMaxForget
        func wideRes(_ p: String) throws -> WideRes {
            WideRes(read: try f32("\(p).read_logit") { 1.0 / (1.0 + expf(-$0)) },
                    write: try f32("\(p).write_logit") { 2.0 / (1.0 + expf(-$0)) },
                    retention: try f32("\(p).retention_logit") { 1.0 - maxForget / (1.0 + expf($0)) })
        }

        var streamer: PreadExpertStreamer?
        if let dir = options.packedExpertsDirectory {
            let st = try PreadExpertStreamer(directory: dir, noCache: options.noCacheStreaming)
            try PackedExperts.checkLayouts(st.manifest, in: dir, config: config)
            streamer = st
        }
        self.streamer = streamer
        let allOqh2 = streamer.map { !$0.manifest.layers.isEmpty && $0.manifest.layers.values.allSatisfy { $0.mode == "oqh2" } } ?? false
        let allMXFP4 = streamer.map { PackedExperts.allMXFP4($0.manifest) } ?? false
        let longChunks = allOqh2 || allMXFP4
        let wanted = longChunks ? options.streamedPrefillChunkRows : min(options.prefillChunkRows, streamer == nil ? 1_024 : 8)
        let rows = max(1, min(1_024, wanted, maxRows < Self.blockRows ? maxRows : .max))
        var chunkRows = rows > Self.blockRows ? rows / Self.blockRows * Self.blockRows : rows
        let useSharedCold = options.sharedColdSlab && allOqh2
        var coldSlots: Int
        if let cs = options.coldSlots {
            coldSlots = min(cs, Self.maxExpertSlots - config.nRoutedExperts)
        } else if useSharedCold {
            coldSlots = PackedExperts.sharedColdSlots(config: config)
        } else if let st = streamer {
            coldSlots = PackedExperts.defaultColdSlots(config: config, manifest: st.manifest, maxRows: maxRows)
        } else {
            coldSlots = config.numExpertsPerTok * max(1, min(8, maxRows))
        }
        var sharedCold: SharedColdSlab? = nil
        /// Whether there is room for what makes long chunks of streamed experts faster still: pairs, and staging for MXFP4.
        var chunkExtras = true

        var hotSlotsByLayer: [Int: Int] = [:]
        var avgHotSlots = options.hotSlots
        if let st = streamer, let rawBudget = options.ramBudgetGB {
            guard rawBudget.isFinite, rawBudget > 0, options.earlyLayerBoost.isFinite, options.earlyLayerBoost > 0 else {
                throw MetalError.unsupported("RAM budget and early-layer boost must be positive finite numbers.")
            }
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
            let willLoadMTP = options.loadMTP && config.mtp != nil && w.has("mtp.eagle_linear.weight")
            let kvBytes = config.kvCacheBytes(maxContext: maxCtx, includeMTP: willLoadMTP, maxRows: maxRows,
                                              fp8: usesFP8Cache)
            let verifyRows = maxRows
            func plan(chunk: Int, extras: Bool) -> [Int: Int]? {
                var chunkBytes = config.longChunkBytes(rows: max(verifyRows, chunk))
                if extras && options.pairPromptChunks && longChunks { chunkBytes += config.chunkPairBytes(rows: chunk) }
                if extras && allMXFP4 && chunk > Self.blockRows {
                    chunkBytes += PackedExperts.promptStagingBytes(st.manifest, slots: options.promptStagingSlots)
                }
                let headroom = PackedExperts.headroomBytes(forKVCacheBytes: kvBytes, chunkBytes: chunkBytes)
                return PackedExperts.feasiblePerLayerHotSlots(
                    ramBudgetGB: budget, config: config, manifest: st.manifest,
                    nonStreamedBytes: nonStreamed, coldSlots: coldSlots,
                    sharedColdSlab: useSharedCold, earlyBoost: options.earlyLayerBoost, headroomBytes: headroom)
            }
            var slots = plan(chunk: chunkRows, extras: true)
            if slots == nil && allMXFP4 {
                chunkExtras = false
                slots = plan(chunk: chunkRows, extras: false)
            }
            if slots == nil && !allOqh2 && chunkRows > 8 {
                chunkRows = 8   // no room for long chunks, but the model still fits
                slots = plan(chunk: 8, extras: false)
            }
            guard let plan = slots else { throw PackedExperts.InfeasibleRAMBudget(budgetGiB: budget) }
            hotSlotsByLayer = plan
            if options.coldSlots == nil {
                PackedExperts.retainInlineExperts(config: config, manifest: st.manifest, hot: &hotSlotsByLayer, cold: &coldSlots)
            }
            if !hotSlotsByLayer.isEmpty {
                avgHotSlots = hotSlotsByLayer.values.reduce(0, +) / hotSlotsByLayer.count
            }
        }
        self.chunkRows = chunkRows
        self.scratchRows = max(maxRows, chunkRows)
        // Validate the plan and the pack before copying any weights or allocating the staging slab. Excluding the
        // checkpoint's experts leaves the pack as their only source, so it has to be this checkpoint's pack.
        var packOnly: [PackedLayer] = []
        if let st = streamer { packOnly = try PackedExperts.verify(st.manifest, in: st.directory, against: w) }
        let weightsID = try CheckpointIdentity.fingerprint(weights: w, packDirectory: streamer?.directory, packOnly: packOnly)
        if let store = w as? SafetensorsWeightStore {
            if let st = streamer { store.reader.exclude(PackedExperts.streamedTensorNames(st.manifest)) }
            try store.reader.prefetchAlignedCopies(context: ctx, include: { options.loadMTP || !$0.hasPrefix("mtp.") },
                                                     isCancelled: isCancelled)
        }
        if useSharedCold, let st = streamer {
            let maxRec = st.manifest.layers.values.map(\.recordBytes).max() ?? PackedExperts.pageSize
            sharedCold = try SharedColdSlab(context: ctx, recordBytes: maxRec, slots: coldSlots)
        }
        self.sharedColdSlab = sharedCold
        self.plannedHotSlots = streamer == nil ? 0 : avgHotSlots
        self.plannedColdSlots = streamer == nil ? 0 : coldSlots

        func mqa(_ p: String, hasIndexer: Bool, sparse: Bool, topK: Int?, heads: Int, dim: Int, ieps: Float,
                 fp8: Bool) throws -> MQALayer {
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
                             keyRows: try ContextRowBuffer(context: ctx, rows: startRows,
                                                           rowBytes: fp8 ? FP8Cache.indexerRowBytes : dim * 4,
                                                           label: "\(p).indexer.kcache"))
            }
            return MQALayer(qkv: try lin("\(p).self_attn.qkv_proj"), o: try lin("\(p).self_attn.o_proj"), indexer: ix,
                            useSparse: sparse,
                            kv: fp8
                                ? .fp8(try ContextRowBuffer(context: ctx, rows: startRows, rowBytes: FP8Cache.kvRowBytes,
                                                            label: "\(p).kvcache"))
                                : .fp32(k: try ContextRowBuffer(context: ctx, rows: startRows, rowBytes: config.headDim * 4,
                                                                label: "\(p).kcache"),
                                        v: try ContextRowBuffer(context: ctx, rows: startRows, rowBytes: config.vHeadDim * 4,
                                                                label: "\(p).vcache")))
        }

        func moe(_ p: String, layerIdx: Int?, wideShortcut: Bool) throws -> MoELayer {
            let sw = (w.has("\(p).mlp.switch_mlp.w1.weight") || w.has("\(p).mlp.switch_mlp.w1.oqh_signs"))
                ? "\(p).mlp.switch_mlp" : "\(p).mlp.experts"
            var experts: Experts
            if let li = layerIdx, let st = streamer, let lay = st.layout(li) {
                let layerHot = hotSlotsByLayer[li] ?? avgHotSlots
                let sl = try StreamedExpertLayer(context: ctx, streamer: st, layer: li, hotSlots: layerHot,
                                                 coldSlots: coldSlots,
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
            return MoELayer(shortcutRead: wideShortcut ? try optF32("\(p).mlp.shortcut_wide_residual.read_logit") { 1.0 / (1.0 + expf(-$0)) } : nil,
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
            if isCancelled() { throw CancellationError() }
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
                               snapshot: try zeros(stateN, "\(p).gdp_snap"),
                               wideConvOut: try zeros(maxRows * C, "\(p).gdp_wide_conv"),
                               wideDB: try zeros(maxRows * config.gdpDecayBetaDim, "\(p).gdp_wide_db"))
            } else {
                mq = try mqa(p, hasIndexer: spec.hasIndexer, sparse: spec.useSparse, topK: config.indexTopk,
                             heads: config.indexNHeads, dim: config.indexHeadDim, ieps: config.indexerNormEps,
                             fp8: usesFP8Cache)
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
        readout = try f32("model.wide_residual_readout.read_logit") { 1.0 / (1.0 + expf(-$0)) }

        // MTP head
        if options.loadMTP, let m = config.mtp, w.has("mtp.eagle_linear.weight") {
            let lp = "mtp.layers.0"
            mtp = MTPHead(eagle: try lin("mtp.eagle_linear"), normE: try optF32("mtp.norm_e.weight"),
                          normH: try optF32("mtp.norm_h.weight"), norm: try f32("mtp.norm.weight"),
                          inputNorm: try f32("\(lp).input_layernorm.weight"),
                          postNorm: try f32("\(lp).post_attention_layernorm.weight"),
                          mqa: try mqa(lp, hasIndexer: m.dsaTopK != nil, sparse: m.dsaTopK != nil, topK: m.dsaTopK,
                                       heads: m.dsaHeads, dim: m.dsaHeadDim, ieps: m.dsaNormEps, fp8: false),
                          moe: try moe(lp, layerIdx: nil, wideShortcut: false), shortcut: m.shortcutMoE,
                          depth: max(1, min(m.depth, maxRows - 1)))
        } else {
            mtp = nil
        }
        self.sessionChecksumBase = Self.computeSessionChecksumBase(config: config, weightsID: weightsID,
                                                                   hasMTP: mtp != nil, layerCount: layers.count,
                                                                   fp8Cache: usesFP8Cache)

        // Scratch
        let R = scratchRows
        let kTop = config.numExpertsPerTok
        let groupRows = min(R, 1_024 / max(1, kTop))   // the grouped expert kernels take 1,024 slots
        let maxIdxTop = max(config.indexTopk ?? 1, config.mtp?.dsaTopK ?? 1)
        let idxQ = max(config.indexNHeads * config.indexHeadDim, (config.mtp?.dsaHeads ?? 1) * (config.mtp?.dsaHeadDim ?? 1))
        let bitsList = [4, 6, 8]
        let maxParts = bitsList.map { KernelEncoder.lmHeadPartitions(vocab: config.vocabSize, bits: $0, m: 2, passes: options.lmHeadPasses) }.max()!
        let maxParts1 = bitsList.map { KernelEncoder.lmHeadPartitions(vocab: config.vocabSize, bits: $0, m: 1, passes: options.lmHeadPasses) }.max()!
        let certPasses = max(16, options.lmHeadPasses)
        let certParts = ((config.vocabSize + 16 * certPasses - 1) / (16 * certPasses)) * 8
        let partsN = max(maxParts * 8, maxParts1, certParts, 4096)
        let mqaSplitCap = (config.numAttentionHeads >= 16 && config.headDim == 256 && config.vHeadDim == 256)
            ? (3 * config.numAttentionHeads * 16) : 1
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
            mqaSplitO: try b(mqaSplitCap * 256, "mqaSplitO"), mqaSplitM: try b(mqaSplitCap, "mqaSplitM"),
            mqaSplitL: try b(mqaSplitCap, "mqaSplitL"),
            idxNormed: try b(R * D, "idxNormed"), idxQ: try b(R * idxQ, "idxQ"),
            idxW: try b(R * max(8, config.indexNHeads, config.mtp?.dsaHeads ?? 8), "idxW"),
            idxScores: try b(min(R, Self.blockRows) * maxCtx, "idxScores"), sel: try b(R * maxIdxTop, "sel"),
            denseH: try b(R * max(config.intermediateSize, 1), "denseH"), moeLogits: try b(R * config.nRoutedExperts, "moeLogits"),
            moeIds: try b(R * kTop, "moeIds"), moeW: try b(R * kTop, "moeW"), moeSlotIds: try b(R * kTop, "moeSlots"),
            routedIn: try b(R * config.moeLatentSize, "routedIn"), routedRot: try b(R * config.moeLatentSize, "routedRot"),
            moeH: try b(R * kTop * config.moeIntermediateSize, "moeH"),
            routedOut: try b(R * config.moeLatentSize, "routedOut"), routedNormed: try b(R * config.moeLatentSize, "routedNormed"),
            sharedH: try b(R * config.moeIntermediateSize * config.nSharedExperts, "sharedH"),
            partMax: try b(partsN, "pmax"), partIdx: try b(partsN, "pidx"), partSum: try b(partsN, "psum"),
            outIdx: try b(2 * R, "outIdx"), outProb: try b(2 * R, "outProb"), logits: try b(config.vocabSize, "logits"),
            verifyCand: try b(8 * 4096, "verifyCand"), lmHeadGroups: try b(128, "lmHeadGroups"), draftLogits: try b(R, "draftLogits"),
            moeGroup: try b(MoEGroupTable.byteCount(maxSlots: groupRows * kTop, maxTok: groupRows) / 4 + 1, "moeGroup"),
            moeTiles: try b(MoETileTable.byteCount(maxSlots: R * kTop) / 4, "moeTiles"),
            moePart: try b(R * kTop * config.moeLatentSize, "moePart"),
            routerStats: try zeros(max(1, config.numHiddenLayers) * 192, "routerStats"),
            mtpE: try b(R * D, "mtpE"), mtpCat: try b(R * 2 * D, "mtpCat"), mtpX: try b(R * D, "mtpX"),
            mtpResid: try b(R * D, "mtpResid"), mtpTmp: try b(R * D, "mtpTmp"), mtpOut: try b(R * D, "mtpOut"),
            mtpPrev: try b(D, "mtpPrev"), mtpRootPrev: try b(D, "mtpRootPrev"),
            visionRowMap: try b(R, "visionRowMap"), mtpVisionRowMap: try b(R, "mtpVisionRowMap"))
        moeTable = MoEGroupTable.carve(scratch.moeGroup, maxSlots: groupRows * kTop, maxTok: groupRows)
        moeTiles = MoETileTable.carve(scratch.moeTiles, maxSlots: R * kTop)
        if let st = streamer, allMXFP4, chunkExtras, chunkRows > Self.blockRows, options.promptStagingSlots > 0 {
            promptStaging = try PromptStaging(
                context: ctx, recordBytes: st.manifest.layers.values.map(\.recordBytes).max() ?? PackedExperts.pageSize,
                perHalf: min(options.promptStagingSlots, Self.maxExpertSlots / 2), chunks: options.pairPromptChunks ? 2 : 1,
                slotsPerChunk: R * kTop)
        } else {
            promptStaging = nil
        }
        if options.pairPromptChunks && (allOqh2 || promptStaging != nil) && chunkRows > Self.blockRows {
            var other = scratch
            other.tokens = try b(R, "pair.tokens")
            other.streams = try b(R * S * D, "pair.streams")
            other.ffnOut = try b(R * D, "pair.ffnOut")
            other.hidden = try b(R * D, "pair.hidden")
            other.sel = try b(R * maxIdxTop, "pair.sel")
            other.moeIds = try b(R * kTop, "pair.moeIds")
            other.moeW = try b(R * kTop, "pair.moeW")
            other.moeSlotIds = try b(R * kTop, "pair.moeSlots")
            // What the experts read: rotated for oQh2, as it is for MXFP4.
            if allOqh2 { other.routedRot = try b(R * config.moeLatentSize, "pair.routedRot") }
            else { other.routedIn = try b(R * config.moeLatentSize, "pair.routedIn") }
            other.moePart = try b(R * kTop * config.moeLatentSize, "pair.moePart")
            other.visionRowMap = try b(R, "pair.visionRowMap")
            pairScratch = other
        }
        if let st = weights as? SafetensorsWeightStore {
            visionEncoder = PixtralVisionEncoder(config: config, source: .safetensors(st.reader), context: ctx)
        } else {
            visionEncoder = PixtralVisionEncoder(config: config, source: .store(weights), context: ctx)
        }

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

        if isCancelled() { throw CancellationError() }   // pinning reads the mapped weights and can't be interrupted
        if options.pinResidency {
            var pins = weights.allBuffers
            if let scs = sharedCold { pins.append(scs.buffer) }
            if let ps = promptStaging { pins.append(ps.slab.buffer) }
            for l in layers { if case .streamed(let s, _) = l.moe?.experts { pins.append(s.slab.buffer) } }
            ctx.makeResident(pins)
            pinnedBuffers = pins
        }
        if config.numHiddenLayers >= 16 {
            ctx.prewarmCommonPipelines()
        }
        wireDiskEvictionHook()
        measureContextRowsThatFit()
    }

    /// Unpin this engine's weights from the shared residency set. Idempotent; also called from `deinit`.
    /// Acquires `generationLock` so any in-flight generation finishes cleanly before residency is released.
    public func releaseResources() {
        generationLock.lock()
        defer { generationLock.unlock() }
        isReleased = true
        releaseFastDraftHead()
        releaseCertifiedVerifyHead()
        releaseDenseShadows()
        activeLoRA = nil
        activeLoRAScale = 1.0
        loraMidBuf = nil
        visionEncoder?.clearCache()
        activeVisionEmbeds = nil
        activeVisionPosMap.removeAll()
        verifyLogitsBuffer = nil
        if options.pinResidency {
            let ssBufs = [selfSpecStateBuf, selfSpecConvBuf].compactMap { $0 }
            if !ssBufs.isEmpty { context.removeResident(ssBufs) }
        }
        selfSpecStateBuf = nil
        selfSpecConvBuf = nil
        selfSpecPrefetcher?.stopAndWait()
        selfSpecPrefetcher = nil
        activePrefetcher = nil
        currentDiskStore()?.flush()
        guard !pinnedBuffers.isEmpty else { return }
        context.removeResident(pinnedBuffers)
        pinnedBuffers = []
    }

    private func ensureVerifyLogits(rows: Int) throws -> MTLBuffer {
        if rows <= 1 { return scratch.logits }
        let cap = max(1, min(maxRows, Self.verifyLogitsMaxRows))
        let needed = min(rows, cap) * config.vocabSize * 4
        if let b = verifyLogitsBuffer, b.length >= needed { return b }
        let b = try context.makeBuffer(length: cap * config.vocabSize * 4, label: "scratch.verifyLogits")
        verifyLogitsBuffer = b
        return b
    }

    private func ensureSampleCandidates() throws -> SampleCandidates {
        if let c = sampleCandidates { return c }
        let n = maxRows * SampleCandidates.perRow * 4
        let c = SampleCandidates(ids: try context.makeBuffer(length: n, label: "sample.ids"),
                                 logits: try context.makeBuffer(length: n, label: "sample.logits"),
                                 meta: try context.makeBuffer(length: (maxRows + 7) / 8 * 256, label: "sample.meta"))
        sampleCandidates = c
        return c
    }

    private func ensureSelfSpecBuffers() throws {
        let nGDP = layers.reduce(0) { $0 + ($1.gdp != nil ? 1 : 0) }
        guard nGDP > 0 else { return }
        var added: [MTLBuffer] = []
        let stateN = config.linearNumValueHeads * config.linearValueHeadDim * config.linearKeyHeadDim
        if selfSpecStateBuf == nil {
            let b = try context.makeBuffer(length: nGDP * stateN * 4, label: "selfSpec.gdpState")
            selfSpecStateBuf = b
            added.append(b)
        }
        let K = config.linearConvKernelDim
        if K > 1 && selfSpecConvBuf == nil {
            let convN = (K - 1) * config.gdpConvDim
            let b = try context.makeBuffer(length: nGDP * convN * 4, label: "selfSpec.gdpConv")
            selfSpecConvBuf = b
            added.append(b)
        }
        if options.pinResidency && !added.isEmpty { context.makeResident(added) }
    }

    /// GPU-to-GPU checkpoint of exact GDP `state` and `convState` before RAM-only Turbo self-speculation (~0.2 ms).
    private func encodeSelfSpecSave(_ s: GPUSession) throws {
        guard let sb = selfSpecStateBuf else { return }
        let stateN = config.linearNumValueHeads * config.linearValueHeadDim * config.linearKeyHeadDim
        let K = config.linearConvKernelDim, C = config.gdpConvDim
        let cb = selfSpecConvBuf
        var gi = 0
        for l in layers {
            guard let g = l.gdp else { continue }
            try s.ke.copyRows(src: ref(gdpState(g)), dst: ref(sb, floats: gi * stateN),
                              rows: 1, cols: stateN, srcStride: stateN, dstStride: stateN)
            if K > 1, let cb {
                try s.ke.copyRows(src: ref(g.convState), dst: ref(cb, floats: gi * (K - 1) * C),
                                  rows: K - 1, cols: C, srcStride: C, dstStride: C)
            }
            gi += 1
        }
    }

    /// GPU-to-GPU restore of exact GDP `state` and `convState` before batched exact Flash verification (~0.2 ms).
    private func encodeSelfSpecRestore(_ s: GPUSession) throws {
        guard let sb = selfSpecStateBuf else { return }
        let stateN = config.linearNumValueHeads * config.linearValueHeadDim * config.linearKeyHeadDim
        let K = config.linearConvKernelDim, C = config.gdpConvDim
        let cb = selfSpecConvBuf
        var gi = 0
        for l in layers {
            guard let g = l.gdp else { continue }
            try s.ke.copyRows(src: ref(sb, floats: gi * stateN), dst: ref(gdpState(g)),
                              rows: 1, cols: stateN, srcStride: stateN, dstStride: stateN)
            if K > 1, let cb {
                try s.ke.copyRows(src: ref(cb, floats: gi * (K - 1) * C), dst: ref(g.convState),
                                  rows: K - 1, cols: C, srcStride: C, dstStride: C)
            }
            gi += 1
        }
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

    // MARK: Certified exact verify lm_head (lazy, runtime toggle)

    public var certifiedVerifyHeadBytes: Int { certifiedHead?.bytes ?? 0 }
    public var isCertifiedVerifyHeadBuilt: Bool { certifiedHead != nil }
    public var certifiedVerifyHeadBuildSeconds: Double { certifiedHead?.buildSeconds ?? 0 }

    /// Build or release the mathematically certified exact verify head (4-bit MSE-refit for 8-bit `lm_head`,
    /// or zero-extra-weight-RAM AMX certified bounds for 4-bit `lm_head`). Provably 100% bit-exact greedy.
    @discardableResult
    public func setCertifiedVerifyHead(_ enabled: Bool) throws -> Bool {
        if !enabled { releaseCertifiedVerifyHead(); return false }
        if certifiedHead != nil { return true }
        guard case .affine(let srcBits, let scl, let bia) = head.kind,
              srcBits == 8 || srcBits == 4, config.hiddenSize % 64 == 0, config.vocabSize > 0 else { return false }
        let t0 = DispatchTime.now().uptimeNanoseconds
        let V = config.vocabSize, D = config.hiddenSize, maxCands = 8192
        let errEff = try context.makeBuffer(length: V * 2, label: "certifiedHead.errEff")
        let ubBuf = try context.makeBuffer(length: 8 * V * 2, label: "certifiedHead.ub")
        let candBuf = try context.makeBuffer(length: 8 * maxCands * 4, label: "certifiedHead.cand")
        let metaBuf = try context.makeBuffer(length: 256, label: "certifiedHead.meta")
        let w4: MTLBuffer?, s4: MTLBuffer?, b4: MTLBuffer?, muBuf: MTLBuffer?
        let hasMean: Bool
        let muNorm: Float
        if srcBits == 8 {
            let mu = try context.makeBuffer(length: D * 4, label: "certifiedHead.mu")
            let w = try context.makeBuffer(length: V * D / 2, label: "certifiedHead.q4.weight")
            let sc = try context.makeBuffer(length: V * (D / 64) * 2, label: "certifiedHead.q4.scales")
            let bi = try context.makeBuffer(length: V * (D / 64) * 2, label: "certifiedHead.q4.biases")
            try context.run { e in
                try e.lmHeadColMeanQ8(srcWeight: head.weight, srcScales: scl, srcBiases: bia,
                                      muOut: BufferRef(mu), rows: V, inDim: D)
                try e.lmHeadRequantQ8CertQ4(srcWeight: head.weight, srcScales: scl, srcBiases: bia, mu: BufferRef(mu),
                                            dstWeight: BufferRef(w), dstScales: BufferRef(sc), dstBiases: BufferRef(bi),
                                            errEff: BufferRef(errEff), rows: V, inDim: D, iters: 3)
            }
            let mp = mu.contents().assumingMemoryBound(to: Float.self)
            var ms = 0.0
            for i in 0..<D { let v = Double(mp[i]); ms += v * v }
            w4 = w; s4 = sc; b4 = bi; muBuf = mu; hasMean = true; muNorm = Float(ms.squareRoot())
        } else {
            try context.run { e in
                try e.lmHeadNormsQ4Cert(srcWeight: head.weight, srcScales: scl, srcBiases: bia,
                                        errEff: BufferRef(errEff), rows: V, inDim: D)
            }
            w4 = nil; s4 = nil; b4 = nil; muBuf = nil; hasMean = false; muNorm = 0
        }
        let ch = CertifiedVerifyHead(
            srcBits: srcBits, vocab: V, maxCands: maxCands, hasMean: hasMean, muNorm: muNorm,
            weight: w4, scales: s4, biases: b4, mu: muBuf,
            errEff: errEff, ubBuf: ubBuf, candBuf: candBuf, metaBuf: metaBuf,
            buildSeconds: Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9)
        if options.pinResidency { context.makeResident(ch.pinnedBuffers) }
        certifiedHead = ch
        return true
    }

    private func releaseCertifiedVerifyHead() {
        guard let ch = certifiedHead else { return }
        if options.pinResidency { context.removeResident(ch.pinnedBuffers) }
        certifiedHead = nil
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

    // MARK: Runtime PEFT LoRA

    /// Currently attached runtime LoRA adapter and scale (nil when running the base model).
    public var loadedLoRA: (adapter: LoadedLoRAAdapter, scale: Float)? {
        lockEngine(); defer { generationLock.unlock() }
        return activeLoRA.map { ($0, activeLoRAScale) }
    }

    /// Hot-swap a runtime PEFT LoRA adapter without reloading the base model weights.
    /// Pass `nil` to return to the untouched base model. Waits for a running generation, so call it off the main thread.
    public func setLoRA(_ adapter: LoadedLoRAAdapter?, scale: Float = 1.0) throws {
        lockEngine(); defer { generationLock.unlock() }
        guard !isReleased else { throw MetalError.unsupported("engine unloaded") }
        let oldKey = currentLoRAKey
        if let adapter {
            let needed = scratchRows * max(1, adapter.maxRank) * 4
            if loraMidBuf == nil || loraMidBuf!.length < needed {
                loraMidBuf = try context.makeBuffer(length: needed, label: "lora.mid")
            }
            activeLoRA = adapter
            activeLoRAScale = scale
        } else {
            activeLoRA = nil
            activeLoRAScale = 1.0
        }
        discardState(ifLoRAChangedFrom: oldKey)
    }

    /// Change the adapter's strength from the next request on, without reloading any weights. Returns at once, even during a
    /// generation, so the main thread can call it.
    public func setLoRAScale(_ scale: Float) {
        loraScaleLock.withLock { requestedLoRAScale = scale }
    }

    /// Take `generationLock` and apply a strength that was set since it was last taken.
    private func lockEngine() {
        generationLock.lock()
        let requested = loraScaleLock.withLock {
            defer { requestedLoRAScale = nil }
            return requestedLoRAScale
        }
        guard let requested else { return }
        let oldKey = currentLoRAKey
        activeLoRAScale = requested
        discardState(ifLoRAChangedFrom: oldKey)
    }

    /// Stop macOS from moving the model out of memory while the GPU does something else. Safe during a reply and after
    /// unloading. Blocks until the model is in memory, so never call it on the main thread.
    public func keepInMemory() { context.touchResident() }

    /// Let macOS move up to `bytes` of the model out while another model works. Call it inside `withExclusiveGPU`.
    public func makeRoom(bytes: Int) { context.makeRoom(bytes: bytes) }

    /// Protect the whole model again. Call it inside `withExclusiveGPU`.
    public func takeBackRoom() { if !isReleased { context.takeBackRoom() } }

    /// Runs other GPU work while no reply, API request or preparation uses the model, and keeps them waiting meanwhile.
    /// Blocks until a running reply ends, so never call it on the main thread.
    public func withExclusiveGPU<T>(_ body: () throws -> T) rethrows -> T {
        generationLock.lock()
        defer { generationLock.unlock() }
        return try body()
    }

    /// State computed with another adapter or strength can't be continued, and neither can the snapshots made from it.
    private func discardState(ifLoRAChangedFrom oldKey: String) {
        guard currentLoRAKey != oldKey else { return }
        sessionPool.removeAll()
        livePrefixStateProfile = nil
        reset()
    }

    @inline(__always)
    private func encodeLoRA(_ ke: KernelEncoder, _ target: LoRATarget, x: BufferRef, out: BufferRef,
                            rows: Int, xStride: Int? = nil, outStride: Int? = nil, outOffset: Int = 0) throws {
        guard let lora = activeLoRA, activeLoRAScale != 0, let mid = loraMidBuf,
              let pair = lora.projections[target] else { return }
        let effScale = pair.baseScale * activeLoRAScale
        guard effScale != 0 else { return }
        try ke.loraDownBF16(x: x, a: BufferRef(pair.a), mid: ref(mid), rows: rows,
                            inDim: pair.inDim, rank: pair.rank, xStride: xStride)
        try ke.loraUpAddBF16(mid: ref(mid), b: BufferRef(pair.b), out: out, rows: rows,
                             rank: pair.rank, outDim: pair.outDim, outStride: outStride,
                             outOffset: outOffset, scale: effScale)
    }

    // MARK: State

    @inline(__always) private func gdpState(_ g: GDPLayer) -> MTLBuffer { activeGDPBuf == 0 ? g.state : g.snapshot }
    @inline(__always) private func gdpSnap(_ g: GDPLayer) -> MTLBuffer { activeGDPBuf == 0 ? g.snapshot : g.state }
    private var wideHalfRows: Int { maxRows / 2 }

    /// Clear KV caches and recurrent states.
    public func reset() {
        position = 0
        mtpPosition = 0
        activeGDPBuf = 0
        activeWideBank = 0
        pendingGDPReplay = nil
        pendingHistoryRow = nil
        pendingConvKeep = nil
        pendingConvBranchStart = 1
        pendingMQATreeCopy = nil
        invalidateLive()
        for l in layers {
            if let g = l.gdp {
                memset(g.convState.contents(), 0, g.convState.length)
                memset(g.state.contents(), 0, g.state.length)
                memset(g.snapshot.contents(), 0, g.snapshot.length)
            }
        }
    }

    // MARK: Context cache size

    /// `rows` rounded up to the growth step, at least one step and at most `maxContext`.
    private static func contextRows(for rows: Int, options: EngineOptions) -> Int {
        let step = max(1, options.contextGrowthStep)
        return min(options.maxContext, (max(1, rows) + step - 1) / step * step)
    }

    /// Rows one session can write past the committed position: a verify block plus the drafts and MTP feeds around it.
    private var contextMargin: Int { 2 * maxRows + 16 }

    private var contextRowBytes: Int { config.kvCacheBytes(maxContext: 1, includeMTP: mtp != nil, maxRows: 0, fp8: usesFP8Cache) }

    /// Everything allocated on the GPU except the context caches.
    private var allocatedWithoutContext: Int { context.device.currentAllocatedSize - contextCapacity * contextRowBytes }

    /// GPU memory the context caches must leave free. Measured on resident Nano (2026-12-23, limit 37.44 GiB): replies
    /// allocate 0.47 GiB of buffers on first use, are 40% slower 0.35 GiB below the limit and fail 0.17 GiB below it.
    var contextReserveBytes: Int { (512 << 20) + max(0, (512 << 20) - replyBufferBytes) }

    /// Update `contextRowsThatFit` from what is allocated now. GPU must be idle.
    private func measureContextRowsThatFit() {
        let rowBytes = contextRowBytes, other = allocatedWithoutContext
        // Without a known limit, or with weights already past it, macOS is paging and there is no line to stop at.
        guard gpuMemoryLimit > 0, other <= gpuMemoryLimit, rowBytes > 0 else { contextRowsThatFit = .max; return }
        // Growing replaces one cache at a time, so the old copy of the widest one has to fit too.
        // The MTP layer's caches are always FP32.
        let copyBytes = usesFP8Cache && mtp == nil ? max(FP8Cache.kvRowBytes, FP8Cache.indexerRowBytes)
            : max(config.headDim, config.vHeadDim, config.indexHeadDim) * 4
        let step = max(1, options.contextGrowthStep)
        let rows = max(0, gpuMemoryLimit - other - contextReserveBytes) / (rowBytes + copyBytes) / step * step
        contextRowsThatFit = max(contextCapacity, rows)
    }

    /// Make room for `rows` tokens (clamped to `maxContext`). Only grows. GPU must be idle.
    private func reserveContext(rows: Int) throws {
        let target = Self.contextRows(for: rows, options: options)
        if target > contextCapacity { try resizeContext(to: target) }
    }

    /// Give memory back when a much shorter conversation starts. Keeps every row the current state can still read.
    private func trimContext(for rows: Int) throws {
        let target = Self.contextRows(for: max(rows, position, mtpPosition) + contextMargin, options: options)
        if contextCapacity > 2 * target { try resizeContext(to: target) }
    }

    /// Encoding an image needs up to 1 GiB of GPU memory, which a long conversation may be using. If there isn't enough
    /// left, move the state to ordinary memory and shrink the caches. Returns what to restore afterwards. GPU must be idle.
    private func parkContext(toFree bytes: Int, tokens: [Int], mediaSpans: [MediaSpan], mtpAligned: Bool) throws -> SessionSnapshot? {
        let free = gpuMemoryLimit - context.device.currentAllocatedSize, smallest = Self.contextRows(for: 1, options: options)
        // Below 0.35 GiB everything slows down. With weights past the limit, macOS is paging and shrinking wouldn't help.
        guard bytes > 0, gpuMemoryLimit > 0, free >= 0, free < bytes + (384 << 20), contextCapacity > smallest else { return nil }
        let parked = position > 0 ? try captureSnapshot(kind: .session, tokens: tokens, mediaSpans: mediaSpans, mtpAligned: mtpAligned) : nil
        let (owner, period) = (liveOwner, liveDiskPeriod)
        reset()
        (liveOwner, liveDiskPeriod) = (owner, period)
        try resizeContext(to: smallest)
        return parked
    }

    private func resizeContext(to rows: Int) throws {
        guard lastSession?.ended ?? true else {
            throw MetalError.commandBuffer("context cache resized while GPU work is open")
        }
        // Buffers are never smaller than `contextCapacity`, even if an allocation fails part-way.
        contextCapacity = min(contextCapacity, rows)
        for a in layers.compactMap(\.mqa) + (mtp.map { [$0.mqa] } ?? []) {
            for b in a.rowBuffers { try b.resize(context: context, rows: rows) }
        }
        contextCapacity = rows
    }

    // MARK: HotSession prefix cache

    private func invalidateLive() {
        liveTokens = []
        liveMediaSpans = []
        liveMTPAligned = false
        liveContainsThink = false
        liveIsDraft = false
        sessionPool.setLiveTokens(0)
    }

    private func currentDiskStore() -> DiskSessionStore? {
        diskStoreLock.lock(); defer { diskStoreLock.unlock() }
        return _diskSessionStore
    }

    private func currentPoolChecksum() -> UInt64? {
        diskStoreLock.lock(); defer { diskStoreLock.unlock() }
        return _poolChecksum
    }

    private func setPoolChecksum(_ checksum: UInt64?) {
        diskStoreLock.lock()
        _poolChecksum = checksum
        diskStoreLock.unlock()
    }

    private func currentDiskPeriod() -> DiskPeriod {
        diskStoreLock.lock()
        let period = _diskPeriod, store = _diskSessionStore
        diskStoreLock.unlock()
        return DiskPeriod(engine: period, folder: store?.epoch)
    }

    private func isForgotten(_ owner: String?) -> Bool {
        guard let owner else { return false }
        diskStoreLock.lock(); defer { diskStoreLock.unlock() }
        return _forgottenOwners.contains(owner)
    }

    /// Keep a snapshot in RAM unless its chat was deleted.
    private func keepInPool(_ s: SessionSnapshot) {
        guard !isForgotten(s.owner) else { return }
        sessionPool.insert(s)
        if let owner = s.owner, isForgotten(owner) { sessionPool.remove(owner: owner) }   // deleted just now
    }

    /// Delete everything kept for a chat, in RAM and on disk, and stop saving it. Returns without waiting for a running
    /// reply or for the SSD.
    public func forgetSessions(owner: String) {
        diskStoreLock.lock()
        _forgottenOwners.insert(owner)
        let store = _diskSessionStore
        diskStoreLock.unlock()
        store?.forget(owner: owner)
        sessionPool.remove(owner: owner)
    }

    /// Queue a snapshot for the disk cache, unless its chat was deleted, or the cache was cleared or switched on after the
    /// request that made it began. Holding the lock keeps any of these from slipping in between the check and the save.
    /// The store itself checks for programs that clear the folder.
    private func saveToDisk(_ snapshot: SessionSnapshot, checksum: UInt64) {
        diskStoreLock.lock(); defer { diskStoreLock.unlock() }
        guard snapshot.diskPeriod.engine == _diskPeriod, let epoch = snapshot.diskPeriod.folder,
              snapshot.owner.map(_forgottenOwners.contains) != true else { return }
        _diskSessionStore?.saveAsync(snapshot, checksum: checksum, epoch: epoch)
    }

    private func wireDiskEvictionHook() {
        sessionPool.onEvict = { [weak self] snapshot in
            guard let self, let checksum = self.currentPoolChecksum() else { return }
            self.saveToDisk(snapshot, checksum: checksum)
        }
        if let store = currentDiskStore() { observe(store) }
    }

    /// Called on a background queue after sessions were saved to disk or removed from it.
    public var onDiskSessionCacheChange: (@Sendable () -> Void)? {
        get { diskStoreLock.lock(); defer { diskStoreLock.unlock() }; return _onDiskSessionCacheChange }
        set { diskStoreLock.lock(); _onDiskSessionCacheChange = newValue; diskStoreLock.unlock() }
    }

    private func observe(_ store: DiskSessionStore) {
        store.onChange = { [weak self] in self?.onDiskSessionCacheChange?() }
    }

    /// Reconfigure the bounded on-disk session cache live without reloading weights. Chats from before it was switched on
    /// are not saved until they are continued. `maxBytes` becomes the limit for every program using the folder, unless
    /// `keepsSharedLimit` is set and it has one. Can wait for session files being written, so call it off the main thread.
    public func configureDiskSessionCache(enabled: Bool, maxBytes: Int, directory: String? = nil, keepsSharedLimit: Bool = false) {
        diskConfigLock.lock(); defer { diskConfigLock.unlock() }
        let targetDir = directory.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? DiskSessionStore.defaultDirectory
        let old = currentDiskStore()
        var next: DiskSessionStore?
        if enabled && maxBytes > 0 {
            if let old, old.directory.standardizedFileURL == targetDir.standardizedFileURL {
                // The same store still knows which pages are on disk already.
                if !keepsSharedLimit, old.maxBytes != maxBytes { old.setMaxBytes(maxBytes); old.flush() }
                return
            }
            old?.flush()
            let store = DiskSessionStore(directory: targetDir, maxBytes: maxBytes, keepsSharedLimit: keepsSharedLimit)
            observe(store)
            next = store
        }
        diskStoreLock.lock()
        if old == nil && next != nil { _diskPeriod += 1 }
        _diskCacheDirectory = targetDir
        _diskSessionStore = next
        diskStoreLock.unlock()
        old?.flush()
    }

    /// Remove all cached on-disk session files and reset disk-cache usage counters. What RAM still holds of them is not
    /// saved again unless the chat is continued. Can wait for a session file being written, so call it off the main thread.
    public func clearDiskSessionCache() {
        diskConfigLock.lock(); defer { diskConfigLock.unlock() }
        let (store, dir): (DiskSessionStore?, URL) = {
            diskStoreLock.lock(); defer { diskStoreLock.unlock() }
            _diskPeriod += 1
            return (_diskSessionStore, _diskCacheDirectory)
        }()
        if let store {
            store.clear()
        } else {
            DiskSessionStore.clearDirectory(dir)
        }
    }

    /// Prefix-cache counters (thread-safe; readable while a request runs).
    public var hotSessionStats: HotSessionStats {
        var s = sessionPool.stats
        if let store = currentDiskStore() {
            let d = store.stats
            s.diskEnabled = true
            s.diskEntries = d.entries
            s.diskBytes = d.bytes
            s.diskMaxBytes = d.maxBytes
        }
        return s
    }

    private struct SnapshotBufferEntry {
        let buf: MTLBuffer
        let bytes: Int
        /// Bytes per KV row for append-only K/V/indexer caches; 0 for mutable GDP states and pending hidden rows.
        let rowBytes: Int
        let isMTP: Bool
    }

    /// Buffers (and byte counts / row strides) of a snapshot covering `rows` trunk tokens, `mtpRows` MTP KV rows
    /// and `pendingRows` hidden rows awaiting their MTP feed. Shared by capture / restore / file validation.
    private func snapshotLayout(rows: Int, mtpRows: Int, pendingRows: Int) -> [SnapshotBufferEntry] {
        let c = config
        var out: [SnapshotBufferEntry] = []
        func kv(_ a: MQALayer, _ n: Int, isMTP: Bool) {
            for b in a.rowBuffers {
                out.append(SnapshotBufferEntry(buf: b.buffer, bytes: n * b.rowBytes, rowBytes: b.rowBytes, isMTP: isMTP))
            }
        }
        for l in layers {
            if let g = l.gdp {
                out.append(SnapshotBufferEntry(buf: g.convState, bytes: g.convState.length, rowBytes: 0, isMTP: false))
                out.append(SnapshotBufferEntry(buf: gdpState(g), bytes: g.state.length, rowBytes: 0, isMTP: false))
            }
            if let a = l.mqa { kv(a, rows, isMTP: false) }
        }
        if let m = mtp { kv(m.mqa, mtpRows, isMTP: true) }
        out.append(SnapshotBufferEntry(buf: scratch.hidden, bytes: pendingRows * c.hiddenSize * 4, rowBytes: 0, isMTP: false))
        return out
    }

    /// Run a pending GDP replay or lazy GPU history/conv restore so the recurrent state buffers hold the committed state.
    private func flushPendingReplay() throws {
        guard pendingGDPReplay != nil || pendingHistoryRow != nil || pendingConvKeep != nil
            || pendingMQATreeCopy != nil else { return }
        let s = try makeSession()
        try encodePendingReplay(s)
        try s.end()
        gpuSecondsTotal += s.gpuSeconds
    }

    struct PromptInterrupted: Error {}

    /// The recurrent states, which every prompt chunk overwrites. Context rows are only appended, so putting these back is
    /// enough to undo a chunk that stopped halfway.
    private func recurrentStates() throws -> [(MTLBuffer, Data)] {
        try flushPendingReplay()
        return layers.compactMap(\.gdp).flatMap { [$0.convState, gdpState($0)] }.map {
            ($0, Data(bytes: $0.contents(), count: $0.length))
        }
    }

    /// CPU copy of the current state, which must hold exactly `tokens` (GPU idle; buffers are shared storage).
    /// Full append-only KV pages covered by an existing prefix snapshot in `sessionPool` are reused by reference.
    func captureSnapshot(kind: SessionSnapshot.Kind, tokens: [Int], mediaSpans: [MediaSpan] = [],
                         mtpAligned: Bool) throws -> SessionSnapshot {
        precondition(tokens.count == position, "snapshot tokens (\(tokens.count)) != position (\(position))")
        try flushPendingReplay()
        let aligned = mtpAligned && mtp != nil
        let mtpRows = aligned ? mtpPosition : 0
        let layout = snapshotLayout(rows: position, mtpRows: mtpRows, pendingRows: aligned ? position - mtpPosition : 0)
        let pageRows = max(1, options.kvPageRows)
        let donor = sessionPool.longestPrefixForSharing(of: tokens, mediaSpans: mediaSpans)
        let canShareDonor = donor.map { $0.pagedBlobs.count == layout.count } ?? false
        let donorTrunkRows = donor?.tokens.count ?? 0
        // MTP KV row `j` depends on `tokens[j + 1]`, so only rows strictly before `donor.tokens.count - 1`
        // are guaranteed independent of whatever token follows the donor prefix.
        let donorMTPRows: Int
        if let d = donor, aligned && d.mtpAligned {
            donorMTPRows = min(d.mtpPosition, max(0, d.tokens.count - 1))
        } else {
            donorMTPRows = 0
        }
        let pagedBlobs: [SnapshotBlob] = autoreleasepool {
            var out: [SnapshotBlob] = []
            out.reserveCapacity(layout.count)
            for (idx, entry) in layout.enumerated() {
                guard entry.bytes > 0 else {
                    out.append(SnapshotBlob(pages: []))
                    continue
                }
                if entry.rowBytes == 0 {
                    out.append(SnapshotBlob(data: Data(bytes: entry.buf.contents(), count: entry.bytes)))
                    continue
                }
                let totalRows = entry.bytes / entry.rowBytes
                let numPages = (totalRows + pageRows - 1) / pageRows
                let donorRows = entry.isMTP ? donorMTPRows : donorTrunkRows
                let donorBlob = canShareDonor ? donor?.pagedBlobs[idx] : nil
                var pages: [SnapshotPage] = []
                pages.reserveCapacity(numPages)
                let base = entry.buf.contents()
                for p in 0..<numPages {
                    let rowStart = p * pageRows
                    let rowCount = min(pageRows, totalRows - rowStart)
                    let pageLen = rowCount * entry.rowBytes
                    let isFull = rowCount == pageRows
                    if isFull, (p + 1) * pageRows <= donorRows,
                       let dBlob = donorBlob, p < dBlob.pages.count, dBlob.pages[p].data.count == pageLen {
                        pages.append(dBlob.pages[p])
                    } else {
                        let ptr = base.advanced(by: rowStart * entry.rowBytes)
                        pages.append(SnapshotPage(data: Data(bytes: ptr, count: pageLen), isShareable: isFull))
                    }
                }
                out.append(SnapshotBlob(pages: pages))
            }
            return out
        }
        var snapshot = SessionSnapshot(kind: kind, tokens: tokens, mediaSpans: mediaSpans,
                                       mtpPosition: mtpRows, mtpAligned: aligned, pagedBlobs: pagedBlobs)
        snapshot.diskPeriod = liveDiskPeriod
        snapshot.owner = liveOwner
        return snapshot
    }

    /// Whether this engine can hold a snapshot. Another one with the same weights may use larger batches or contexts.
    private func canRestore(_ s: SessionSnapshot) -> Bool {
        guard s.tokens.count < options.maxContext, s.mtpPosition <= s.tokens.count,
              s.pendingMTPRows <= scratchRows, !s.mtpAligned || mtp != nil else { return false }
        let layout = snapshotLayout(rows: s.tokens.count, mtpRows: s.mtpPosition, pendingRows: s.pendingMTPRows)
        return layout.count == s.pagedBlobs.count && zip(layout, s.pagedBlobs).allSatisfy { $0.0.bytes == $0.1.byteCount }
    }

    /// Copy a snapshot back into the GPU buffers (validated against this engine's layout before anything changes).
    func restoreSnapshot(_ s: SessionSnapshot) throws {
        guard s.tokens.count < options.maxContext, s.mtpPosition <= s.tokens.count else {
            throw SessionFileError.corrupt("\(s.tokens.count) tokens exceed context \(options.maxContext)")
        }
        guard canRestore(s) else { throw SessionFileError.corrupt("state layout does not match this engine") }
        activeGDPBuf = 0
        activeWideBank = 0
        pendingGDPReplay = nil
        pendingHistoryRow = nil
        pendingConvKeep = nil
        pendingConvBranchStart = 1
        pendingMQATreeCopy = nil
        try reserveContext(rows: s.tokens.count + contextMargin)
        let targetLayout = snapshotLayout(rows: s.tokens.count, mtpRows: s.mtpPosition, pendingRows: s.pendingMTPRows)
        autoreleasepool {
            for (entry, blob) in zip(targetLayout, s.pagedBlobs) where entry.bytes > 0 {
                var offset = 0
                let dst = entry.buf.contents()
                for page in blob.pages {
                    let len = page.data.count
                    if len > 0 {
                        page.data.withUnsafeBytes { _ = memcpy(dst.advanced(by: offset), $0.baseAddress!, len) }
                        offset += len
                    }
                }
            }
        }
        position = s.tokens.count
        mtpPosition = s.mtpPosition
        liveTokens = s.tokens
        liveMediaSpans = s.mediaSpans
        liveMTPAligned = s.mtpAligned
        liveContainsThink = false
        liveIsDraft = false
    }

    /// Whether the live state is worth a snapshot when another request takes its place.
    private var keepsDisplacedState: Bool { !liveTokens.isEmpty && !liveContainsThink && !liveIsDraft && !isForgotten(liveOwner) }

    /// Tokens a disk snapshot must save over the best one in RAM to be worth reading. On an M4 Pro, Nano restores 1,500 to
    /// 6,500 tokens from the SSD in 40 to 60 ms, and reads 32 prompt tokens in about 125 ms.
    private static let minDiskPrefixGain = 32

    /// Position the engine at the longest exactly reusable prefix of `prompt`: the live GPU state in place (zero copy),
    /// or the longer of a pool snapshot and a disk snapshot; otherwise reset. The displaced live state is snapshotted into
    /// the pool (and persisted to disk when enabled) first unless it contains `[THINK]` reasoning tokens (which would
    /// overwrite the retained pre-`[THINK]` anchor).
    private func resumeFromCache(_ prompt: [Int], mediaSpans: [MediaSpan] = [],
                                 profile: PrefixStateProfile, owner: String?, diskPeriod: DiskPeriod,
                                 requireMTP: Bool) throws -> (tokens: Int, source: String, snapshot: SessionSnapshot?) {
        let checksum = sessionChecksum(for: profile)
        if !liveTokens.isEmpty, liveTokens.count < prompt.count, !requireMTP || liveMTPAligned,
           prompt.starts(with: liveTokens),
           MediaSpan.prefixMatches(liveMediaSpans, length: liveTokens.count, in: mediaSpans) {
            sessionPool.record(live: true, cached: liveTokens.count)
            return (liveTokens.count, "live", nil)
        }
        if keepsDisplacedState {
            let displaced = try captureSnapshot(kind: .session, tokens: liveTokens,
                                                mediaSpans: liveMediaSpans, mtpAligned: liveMTPAligned)
            keepInPool(displaced)
            saveToDisk(displaced, checksum: checksum)
        }
        let pooled = sessionPool.bestMatch(for: prompt, mediaSpans: mediaSpans, requireMTP: requireMTP)
        // The pool may only have a short shared prefix left of a chat that is on disk in full.
        let atLeast = pooled.map { $0.tokens.count + Self.minDiskPrefixGain } ?? 0
        if let store = currentDiskStore(),
           var s = store.bestMatch(for: prompt, mediaSpans: mediaSpans, checksum: checksum, requireMTP: requireMTP,
                                   longerThan: atLeast, accepts: canRestore) {
            try restoreSnapshot(s)
            // Keep it at hand: the next snapshot shares its pages instead of copying and saving them again. They are
            // mapped from the SSD, so the system can reclaim that memory.
            s.owner = owner
            s.diskPeriod = diskPeriod
            keepInPool(s)
            sessionPool.record(disk: true, cached: s.tokens.count)
            return (s.tokens.count, "disk", s)
        }
        if let s = pooled {
            try restoreSnapshot(s)
            sessionPool.record(pool: true, cached: s.tokens.count)
            return (s.tokens.count, "pool", s)
        }
        reset()
        sessionPool.record(cached: 0)
        return (0, "", nil)
    }

    private static func computeSessionChecksumBase(config: MistralModelConfig, weightsID: String, hasMTP: Bool,
                                                   layerCount: Int, fp8Cache: Bool) -> UInt64 {
        let enc = JSONEncoder()
        enc.outputFormatting = .sortedKeys
        let cfg = (try? enc.encode(config)) ?? Data()
        // Saved rows are only valid for the cache format they were written in.
        let cache = fp8Cache ? "|cache=fp8-e4m3-128" : ""
        return SessionFile.fnv1a(Array(cfg)
            + Array("|weights=\(weightsID)|mtp=\(hasMTP)|layers=\(layerCount)\(cache)|profile=".utf8))
    }

    /// FNV-1a of the model config + learned weights + MTP presence + layer count + `PrefixStateProfile`.
    func sessionChecksum(for profile: PrefixStateProfile) -> UInt64 {
        SessionFile.fnv1a(profile.canonicalKey.utf8, seed: sessionChecksumBase)
    }

    /// FNV-1a of the model config + learned weights + MTP presence + active prefix state profile.
    var sessionChecksum: UInt64 {
        lockEngine(); defer { generationLock.unlock() }
        return sessionChecksum(for: livePrefixStateProfile ?? PrefixStateProfile(GenerationOptions(), loraKey: currentLoRAKey))
    }

    /// Serialize the live session (tokens + full GPU state) to a `.m5session` file (atomic write).
    public func saveSession(to path: String, profile: PrefixStateProfile? = nil) throws {
        lockEngine(); defer { generationLock.unlock() }
        guard !liveTokens.isEmpty else { throw SessionFileError.noLiveSession }
        let saveProfile = profile ?? livePrefixStateProfile ?? PrefixStateProfile(GenerationOptions(), loraKey: currentLoRAKey)
        let s = try captureSnapshot(kind: .session, tokens: liveTokens, mediaSpans: liveMediaSpans, mtpAligned: liveMTPAligned)
        try SessionFile.encode(s, checksum: sessionChecksum(for: saveProfile)).write(to: URL(fileURLWithPath: path), options: .atomic)
    }

    /// Restore a `.m5session` file as the live session (magic / version / config + profile checksum / layout checked first).
    /// The current live session is kept in the pool when compatible. Returns the restored token sequence.
    @discardableResult
    public func loadSession(from path: String, profile: PrefixStateProfile? = nil) throws -> [Int] {
        lockEngine(); defer { generationLock.unlock() }
        let expectedProfile = profile ?? livePrefixStateProfile ?? PrefixStateProfile(GenerationOptions(), loraKey: currentLoRAKey)
        let expectedChecksum = sessionChecksum(for: expectedProfile)
        let s = try SessionFile.decode(try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe),
                                       checksum: expectedChecksum)
        if let prior = livePrefixStateProfile, prior != expectedProfile {
            // Never mix snapshots from different profiles inside `sessionPool` or persist them under the wrong checksum.
            sessionPool.removeAll()
        } else if keepsDisplacedState {
            let displaced = try captureSnapshot(kind: .session, tokens: liveTokens,
                                                mediaSpans: liveMediaSpans, mtpAligned: liveMTPAligned)
            keepInPool(displaced)
            if let prior = livePrefixStateProfile {
                saveToDisk(displaced, checksum: sessionChecksum(for: prior))
            }
        }
        try restoreSnapshot(s)
        liveDiskPeriod = currentDiskPeriod()
        liveOwner = nil
        livePrefixStateProfile = expectedProfile
        setPoolChecksum(expectedChecksum)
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
    /// Every GPU pass starts here, with the previous one finished, so this is where the context caches may grow.
    func makeSession() throws -> GPUSession {
        try reserveContext(rows: max(position, mtpPosition) + contextMargin)
        let s = try GPUSession(context, lowLatency: lowLatency, qmvMaxRows: fastMoEKernel ? 4 : 8,
                               fastQMV: fastMoEKernel, useTiledQMM: fastMoEKernel, halfQ4Math: fastHalfMath)
        lastSession = s
        return s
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

    func encodeVisionScatter(_ s: GPUSession, target: BufferRef, rowMapBuf: MTLBuffer,
                             tokenStartPos: Int?, rows T: Int) throws {
        guard let vBuf = activeVisionEmbeds, let startPos = tokenStartPos, !activeVisionPosMap.isEmpty else { return }
        let p = rowMapBuf.contents().assumingMemoryBound(to: Int32.self)
        var any = false
        for r in 0..<T {
            if let srcRow = activeVisionPosMap[startPos + r] {
                p[r] = Int32(srcRow)
                any = true
            } else {
                p[r] = -1
            }
        }
        guard any else { return }
        try s.ke.scatterVisionEmbeds(h: target, visionEmbeds: BufferRef(vBuf), rowMap: BufferRef(rowMapBuf),
                                     rows: T, dim: config.hiddenSize)
    }

    /// Main trunk for `T` tokens at `position`; writes `hidden [T, D]`.
    /// When `treeSplit > 0`, rows `0..<treeSplit` form branch A (`x0, a1..`) and rows `treeSplit..<T` form branch B (`b1..`) forked from `x0`.
    /// When `discardGDPState == true` (single-shot self-speculation Turbo draft), GDP reads the exact committed state
    /// (with pending prefix replay + conv rollback folded in registers) without mutating committed GDP/conv buffers!
    /// `goOn` is asked before every layer, with the number of finished ones. If it says no, this throws `PromptInterrupted`
    /// before `hidden` is written.
    func encodeForward(_ s: GPUSession, rows T: Int, capture: Bool, treeSplit: Int = 0,
                       discardGDPState: Bool = false,
                       tokenStartPos: Int? = nil,
                       goOn: (_ layersDone: Int) -> Bool = { _ in true },
                       hook: ((_ stage: String, _ session: GPUSession) throws -> Void)? = nil) throws {
        let c = config
        let D = c.hiddenSize, S = c.numResidualStreams
        let sc = scratch
        zeroSyncRanMask = 0
        try encodePendingMQATreeCopy(s)
        let prevOverlapsBank1 = pendingGDPReplay.map { activeWideBank == 0 && ($0.startRow + $0.count) > wideHalfRows } ?? false
        if pendingHistoryRow != nil || (!discardGDPState && capture && pendingGDPReplay != nil
                                        && ((T <= historyRows && treeSplit == 0) || T > wideHalfRows || prevOverlapsBank1)) {
            try encodePendingReplay(s)
        }
        let roundPrevReplay = pendingGDPReplay
        let roundConvKeep = pendingConvKeep
        let roundConvBranch = pendingConvBranchStart
        let roundOldWideBank = activeWideBank
        let roundNewWideBank = (!discardGDPState && capture && T <= wideHalfRows) ? (1 - activeWideBank) : 0
        try encodeEmbed(s, tokens: ref(sc.tokens), out: ref(sc.h), rows: T)
        try encodeVisionScatter(s, target: ref(sc.h), rowMapBuf: sc.visionRowMap, tokenStartPos: tokenStartPos, rows: T)
        try hook?("embed", s)
        try s.ke.broadcastStreams(h: ref(sc.h), streams: ref(sc.streams), rows: T, streamsCount: S, dim: D)
        var sharedSel: Int? = nil
        for (layersDone, layer) in layers.enumerated() {
            guard goOn(layersDone) else { throw PromptInterrupted() }
            // 1. Zero-Sync Resident-Only GPU-Direct Fast Path (`expertCacheBias < 0` during warm decode):
            // Routes directly among hot-slab experts on GPU via `slotLUT` (writing slot indices to `moeIds`),
            // executing the entire 87-layer forward in ONE Metal command buffer with ZERO CPU syncs & ZERO preads!
            if allowZeroSyncResident && expertCacheBias < 0 && !refreshLayers.contains(layer.spec.index),
               let m = layer.moe, let sr = m.shortcutRead, let sn = m.shortcutNorm,
               let fwr = layer.ffnWR, let pn = layer.postNorm,
               case .streamed(let st, let signs) = m.experts, st.slab.layout.mode == "oqh2",
               (allowPartialResidentDraft ? (st.warmFraction >= 0.55) : st.isCacheWarm), let (sgn1, sgn2) = signs {
                let K = c.numExpertsPerTok, L = c.moeLatentSize, I = c.moeIntermediateSize
                let lim = c.activationTanhClampScale
                let expertWeights = try Oqh2Weights(st, hiddenDim: I)
                try s.ke.wideRead2RMS(streams: ref(sc.streams), readLogit1: layer.attnWR.read, weight1: layer.inputNorm,
                                      readLogit2: sr, weight2: sn, out1: ref(sc.mixIn), out2: ref(sc.shortIn),
                                      rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
                if let g = layer.gdp {
                    try encodeGDP(s, g, layerIdx: layer.spec.index, rows: T, capture: capture, treeSplit: treeSplit,
                                  roundPrevReplay: roundPrevReplay, roundConvKeep: roundConvKeep,
                                  roundConvBranch: roundConvBranch, roundOldWideBank: roundOldWideBank,
                                  roundNewWideBank: roundNewWideBank, discardGDPState: discardGDPState)
                } else if let a = layer.mqa {
                    try encodeMQA(s, a, layerIdx: layer.spec.index, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: position, sharedSel: &sharedSel, treeSplit: treeSplit)
                }
                try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.mixOut), writeLogit: layer.attnWR.write,
                                   retentionLogit: layer.attnWR.retention, rows: T, streamsCount: S, dim: D,
                                   maxForget: c.wideResidualMaxForget, precomputed: true)
                try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                                     rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
                try m.gate.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.moeLogits), rows: T)
                // Layer-adaptive MoE budget when `routerMaxK > 0`: protect early pruned layers (2-3x cheaper!) with +1
                // active expert and the edge boundary MoE layers (first 2 & final 2) with +2 active experts & J>=2,
                // keeping unique experts compact (~5.5-6.5) across the 18 heavy unpruned middle layers.
                let isEdge = (layer.spec.index <= 4) || (layer.spec.index >= c.numHiddenLayers - 5)
                let isEarlyPruned = (expertWeights.rowIdx != nil)
                let layerMaxK = starveExactRefresh ? 0 : (routerMaxK > 0 ? min(K, routerMaxK + (isEdge ? 2 : (isEarlyPruned ? 1 : 0))) : 0)
                let layerMinK = starveExactRefresh ? K : (routerMaxK > 0 ? min(layerMaxK, routerMinK + (isEdge ? 1 : 0)) : routerMinK)
                let layerTrueMaxK = (starveExactRefresh || layerMaxK >= 4) ? K : layerMaxK
                let layerJ = (routerMaxK > 0 && isEdge) ? max(2, expertBlockExactJ) : expertBlockExactJ
                try s.ke.routerTopK(logits: ref(sc.moeLogits), bias: m.routerBias, outIds: ref(sc.moeIds), outWeights: ref(sc.moeW),
                                    rows: T, numExperts: c.nRoutedExperts, topK: K, scale: c.routedScalingFactor,
                                    sigmoid: c.scoringFunc == "sigmoid", biasOnLogits: c.routerBiasSpace == "logit",
                                    normTopK: c.normTopkProb, topP: starveExactRefresh ? 1.0 : routerTopP, minK: layerMinK,
                                    slotLUT: st.slotLUTRef, cacheBias: -1.0, exactTopJ: 0,
                                    blockBias: expertBlockBias, blockExactJ: layerJ, maxK: layerMaxK, treeSplit: treeSplit,
                                    trueMaxK: layerTrueMaxK,
                                    routerStats: ref(sc.routerStats, floats: layer.spec.index * 192),
                                    slotHits: st.slotHitsRef)
                if layer.spec.index < 64 { zeroSyncRanMask |= (UInt64(1) << UInt64(layer.spec.index)) }
                try m.down.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.routedIn), rows: T)
                try encodeLoRA(s.ke, .moeDown(layer.spec.index), x: ref(sc.shortIn), out: ref(sc.routedIn), rows: T)
                try s.ke.oqhHadamard256(x: ref(sc.routedIn), signs: sgn1, out: ref(sc.routedRot), rows: T, dim: L)
                let shW1 = (useDenseShadows ? shadowSharedW1[layer.spec.index] : nil) ?? m.sharedW1
                let shW2 = (useDenseShadows ? shadowSharedW2[layer.spec.index] : nil) ?? m.sharedW2
                try shW1.encode(s.ke, x: ref(sc.ffnIn), out: ref(sc.sharedH), rows: T)
                try encodeLoRA(s.ke, .sharedW1(layer.spec.index), x: ref(sc.ffnIn), out: ref(sc.sharedH), rows: T)
                try s.ke.clampedReLU2(x: ref(sc.sharedH), out: ref(sc.sharedH), count: T * shW1.outDim, clamp: lim)
                try shW2.encode(s.ke, x: ref(sc.sharedH), out: ref(sc.ffnOut), rows: T, accumulate: false)
                try encodeLoRA(s.ke, .sharedW2(layer.spec.index), x: ref(sc.sharedH), out: ref(sc.ffnOut), rows: T)
                try encodeOqh2Experts(s, rows: T, xRot: ref(sc.routedRot), idx: ref(sc.moeIds), sco: ref(sc.moeW), h: ref(sc.moeH),
                                      part: ref(sc.moePart), weights: expertWeights, signs2: sgn2, skipOtherWaves: false)
                try s.ke.moeWSumRMSNorm(part: ref(sc.moePart), scores: ref(sc.moeW), weight: m.expertNorm,
                                        raw: ref(sc.routedOut), out: ref(sc.routedNormed), rows: T, dim: L, topK: K, eps: eps)
                try m.up.encode(s.ke, x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T, accumulate: true)
                try encodeLoRA(s.ke, .moeUp(layer.spec.index), x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T)
                try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                   retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                                   maxForget: c.wideResidualMaxForget, precomputed: true)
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
                                      rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
                try m.gate.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.moeLogits), rows: T)
                // Selective exact top-K healing on `T=1` starved-row retries; soft micro-refresh on periodic/forward refresh.
                let isExactStarve = starveExactRefresh && refreshLayers.contains(layer.spec.index)
                let isSoftRefresh = !isExactStarve && (softRefreshActive || refreshLayers.contains(layer.spec.index))
                    && expertCacheBias < 0 && promptExpertFloor == 0 && st.isCacheWarm
                let useCB = !isExactStarve && ((expertCacheBias > 0 && st.isCacheWarm) || isSoftRefresh)
                let cbVal: Float = isSoftRefresh ? 3.5 : expertCacheBias
                let cbTopJ = isSoftRefresh ? 2 : expertCacheExactTopJ
                let fullTopK = isExactStarve || promptExpertFloor > 0
                try s.ke.routerTopK(logits: ref(sc.moeLogits), bias: m.routerBias, outIds: ref(sc.moeIds), outWeights: ref(sc.moeW),
                                    rows: T, numExperts: c.nRoutedExperts, topK: K, scale: c.routedScalingFactor,
                                    sigmoid: c.scoringFunc == "sigmoid", biasOnLogits: c.routerBiasSpace == "logit",
                                    normTopK: c.normTopkProb, topP: fullTopK ? 1.0 : routerTopP, minK: fullTopK ? K : routerMinK,
                                    slotLUT: useCB ? st.slotLUTRef : nil,
                                    cacheBias: useCB ? cbVal : 0, exactTopJ: cbTopJ,
                                    blockBias: fullTopK ? 0 : (allowZeroSyncResident || expertCacheBias >= 0 || isSoftRefresh ? expertBlockBias : 0),
                                    blockExactJ: expertBlockExactJ, maxK: fullTopK ? 0 : routerMaxK, treeSplit: treeSplit)
                try s.sync()

                let idsP = sc.moeIds.contents().assumingMemoryBound(to: Int32.self)
                let scP = sc.moeW.contents().assumingMemoryBound(to: Float.self)
                let slotsP = sc.moeSlotIds.contents().assumingMemoryBound(to: Int32.self)
                let allIds = Array(UnsafeBufferPointer(start: idsP, count: T * K))
                var allScores = Array(UnsafeBufferPointer(start: scP, count: T * K))
                if promptExpertFloor > 0 && promptExpertFloor < K {
                    st.cache.retainAvailableExperts(ids: allIds, scores: &allScores, topK: K,
                                                    floor: promptExpertFloor, normalize: c.normTopkProb)
                    scP.update(from: allScores, count: allScores.count)
                }

                let slab = st.slab, lay = slab.layout, coldSlab = st.sharedColdSlab
                let expertWeights = try Oqh2Weights(st, hiddenDim: I)

                func encodeOverlapCB_B() throws {
                    if let g = layer.gdp {
                        try encodeGDP(s, g, layerIdx: layer.spec.index, rows: T, capture: capture, treeSplit: treeSplit,
                                      roundPrevReplay: roundPrevReplay, roundConvKeep: roundConvKeep,
                                      roundConvBranch: roundConvBranch, roundOldWideBank: roundOldWideBank,
                                      roundNewWideBank: roundNewWideBank, discardGDPState: discardGDPState)
                    } else if let a = layer.mqa {
                        try encodeMQA(s, a, layerIdx: layer.spec.index, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: position, sharedSel: &sharedSel, treeSplit: treeSplit)
                    }
                    try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.mixOut), writeLogit: layer.attnWR.write,
                                       retentionLogit: layer.attnWR.retention, rows: T, streamsCount: S, dim: D,
                                       maxForget: c.wideResidualMaxForget, precomputed: true)
                    try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                                         rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
                    try m.down.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.routedIn), rows: T)
                    try encodeLoRA(s.ke, .moeDown(layer.spec.index), x: ref(sc.shortIn), out: ref(sc.routedIn), rows: T)
                    try s.ke.oqhHadamard256(x: ref(sc.routedIn), signs: sgn1, out: ref(sc.routedRot), rows: T, dim: L)
                    let shW1 = (useDenseShadows ? shadowSharedW1[layer.spec.index] : nil) ?? m.sharedW1
                    let shW2 = (useDenseShadows ? shadowSharedW2[layer.spec.index] : nil) ?? m.sharedW2
                    try shW1.encode(s.ke, x: ref(sc.ffnIn), out: ref(sc.sharedH), rows: T)
                    try encodeLoRA(s.ke, .sharedW1(layer.spec.index), x: ref(sc.ffnIn), out: ref(sc.sharedH), rows: T)
                    try s.ke.clampedReLU2(x: ref(sc.sharedH), out: ref(sc.sharedH), count: T * shW1.outDim, clamp: lim)
                    try shW2.encode(s.ke, x: ref(sc.sharedH), out: ref(sc.ffnOut), rows: T, accumulate: false)
                    try encodeLoRA(s.ke, .sharedW2(layer.spec.index), x: ref(sc.sharedH), out: ref(sc.ffnOut), rows: T)
                }

                func encodeOqhWave(passIndicesToHadamard: Bool) throws {
                    try encodeOqh2Experts(s, rows: T, xRot: ref(sc.routedRot), idx: ref(sc.moeSlotIds), sco: ref(sc.moeW),
                                          h: ref(sc.moeH), part: ref(sc.moePart), weights: expertWeights, signs2: sgn2,
                                          skipOtherWaves: passIndicesToHadamard)
                }

                if st.maxColdStagingNeeded(for: allIds, scores: allScores) <= st.coldSlots {
                    let mapped: [Int32]
                    let jobs: [PreadExpertStreamer.LoadJob]
                    var claimedInFlight: [Int: Int] = [:]
                    var deferredPromotes: [(expert: Int, hotSlot: Int, coldSlot: Int)] = []
                    var usedPF: SelfSpecPrefetcher? = nil
                    if let pf = activePrefetcher, coldSlab != nil {
                        pf.releaseLayersBefore(st.layerIdx)
                        var missed: [Int] = []
                        var seenM = Set<Int>()
                        for (idx, raw) in allIds.enumerated() {
                            if allScores[idx] == 0 { continue }
                            let e = Int(raw)
                            if e >= 0 && seenM.insert(e).inserted && st.cache.slot(of: e) < 0 {
                                missed.append(e)
                            }
                        }
                        let claimed = pf.claim(layer: st.layerIdx, missedExperts: missed)
                        let unpredicted = missed.count - claimed.ready.count - claimed.inFlight.count
                        if pf.canStage(unpredictedMisses: unpredicted) {
                            let r = try st.planResolvePrefetched(
                                expertIds: allIds, scores: allScores,
                                prefetchedReady: claimed.ready, prefetchedInFlight: claimed.inFlight,
                                coldCap: pf.fallbackSlots)
                            mapped = r.slots; jobs = r.jobs; deferredPromotes = r.deferredPromotes
                            claimedInFlight = claimed.inFlight
                            usedPF = pf
                        } else {
                            pf.stopAndWait()
                            activePrefetcher = nil
                            let r = try st.planResolve(expertIds: allIds, scores: allScores)
                            mapped = r.slots; jobs = r.jobs
                        }
                    } else {
                        let r = try st.planResolve(expertIds: allIds, scores: allScores)
                        mapped = r.slots; jobs = r.jobs
                    }
                    for i in 0..<mapped.count { slotsP[i] = mapped[i] }
                    // Start NVMe preads asynchronously right before encoding CB_B!
                    // Only pause background prefetcher when >= 4 urgent misses saturate NVMe QD alone.
                    if jobs.count >= 4 { usedPF?.setUrgentIO(true) }
                    let ioHandle = st.streamer.loadAsync(layer: st.layerIdx, jobs: jobs, hotSlab: slab, coldSlab: coldSlab)
                    do {
                        // CB_B: GDP/MQA attention + wideWrite + ffnWR + m.down + Hadamard + shared_experts (overlaps pread!)
                        try encodeOverlapCB_B()
                        // Only split the command buffer when there are actual NVMe preads (or in-flight prefetches) to wait for!
                        if ioHandle != nil || !claimedInFlight.isEmpty {
                            try s.commitAsync()
                            if let io = ioHandle {
                                defer { usedPF?.setUrgentIO(false) }
                                try io.wait()
                            }
                            if let pf = usedPF, !claimedInFlight.isEmpty {
                                let failed = pf.waitInFlight(layer: st.layerIdx, experts: Array(claimedInFlight.keys))
                                if !failed.isEmpty {
                                    var fixJobs: [PreadExpertStreamer.LoadJob] = []
                                    for e in failed {
                                        if let dp = deferredPromotes.first(where: { $0.expert == e }) {
                                            fixJobs.append(.init(expert: e, slot: dp.hotSlot, isCold: false))
                                        } else if let pfSlot = claimedInFlight[e] {
                                            fixJobs.append(.init(expert: e, slot: pfSlot, isCold: true))
                                        }
                                    }
                                    if !fixJobs.isEmpty {
                                        try st.streamer.load(layer: st.layerIdx, jobs: fixJobs, hotSlab: slab, coldSlab: coldSlab)
                                    }
                                }
                                if let cs = coldSlab {
                                    let failedSet = Set(failed)
                                    for dp in deferredPromotes where !failedSet.contains(dp.expert) {
                                        memcpy(slab.pointer(slot: dp.hotSlot), cs.pointer(slot: dp.coldSlot), lay.readBytes(expert: dp.expert))
                                    }
                                }
                            }
                        }
                    } catch {
                        // Other reads may still be filling these slots, so let them finish before the slots are reused.
                        try? ioHandle?.wait()
                        st.discardLatestPromotions()
                        throw error
                    }

                    // CB_C: routed oQh2 experts + wsum/norm + m.up(accumulate into ffnOut) + ffnWR.wideWrite
                    try encodeOqhWave(passIndicesToHadamard: false)
                    try s.ke.moeWSumRMSNorm(part: ref(sc.moePart), scores: ref(sc.moeW), weight: m.expertNorm,
                                            raw: ref(sc.routedOut), out: ref(sc.routedNormed), rows: T, dim: L, topK: K, eps: eps)
                    try m.up.encode(s.ke, x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T, accumulate: true)
                    try encodeLoRA(s.ke, .moeUp(layer.spec.index), x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T)
                    try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                       retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                                       maxForget: c.wideResidualMaxForget, precomputed: true)
                    try hook?("layer\(layer.spec.index)", s)
                    continue
                } else {
                    // Wave-Batched Prefill (`T` up to 32 when cold misses exceed `coldSlots`, 100% bit-exact!):
                    // Wave 0 overlaps hot promotions + first cold batch with CB_B; Waves 1+ saturate NVMe at
                    // ascending-LBA batch=`coldSlots` while preserving prior waves' `moePart` slots untouched.
                    if let pf = activePrefetcher {
                        pf.stopAndWait()
                        activePrefetcher = nil
                    }
                    let waves = st.planResolveWaves(expertIds: allIds, scores: allScores)
                    let w0 = waves[0]
                    for i in 0..<w0.slots.count { slotsP[i] = w0.slots[i] }
                    let ioHandle = st.streamer.loadAsync(layer: st.layerIdx, jobs: w0.jobs, hotSlab: slab, coldSlab: coldSlab)
                    do {
                        try encodeOverlapCB_B()
                        if let io = ioHandle {
                            try s.commitAsync()
                            try io.wait()
                        }
                    } catch {
                        try? ioHandle?.wait()
                        st.discardLatestPromotions()
                        throw error
                    }
                    try encodeOqhWave(passIndicesToHadamard: true)
                    for wIdx in 1..<waves.count {
                        try s.sync()
                        let wave = waves[wIdx]
                        try st.load(wave.jobs)
                        for i in 0..<wave.slots.count { slotsP[i] = wave.slots[i] }
                        try encodeOqhWave(passIndicesToHadamard: true)
                    }
                    try s.ke.moeWSumRMSNorm(part: ref(sc.moePart), scores: ref(sc.moeW), weight: m.expertNorm,
                                            raw: ref(sc.routedOut), out: ref(sc.routedNormed), rows: T, dim: L, topK: K, eps: eps)
                    try m.up.encode(s.ke, x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T, accumulate: true)
                    try encodeLoRA(s.ke, .moeUp(layer.spec.index), x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T)
                    try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                       retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                                       maxForget: c.wideResidualMaxForget, precomputed: true)
                    try hook?("layer\(layer.spec.index)", s)
                    continue
                }
            }
            if let m = layer.moe, let sr = m.shortcutRead, let sn = m.shortcutNorm {
                try s.ke.wideRead2RMS(streams: ref(sc.streams), readLogit1: layer.attnWR.read, weight1: layer.inputNorm,
                                      readLogit2: sr, weight2: sn, out1: ref(sc.mixIn), out2: ref(sc.shortIn),
                                      rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
            } else {
                try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: layer.attnWR.read, weight: layer.inputNorm,
                                     out: ref(sc.mixIn), rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
            }
            func encodeMixer() throws {
                if let g = layer.gdp {
                    try encodeGDP(s, g, layerIdx: layer.spec.index, rows: T, capture: capture, treeSplit: treeSplit,
                                  roundPrevReplay: roundPrevReplay, roundConvKeep: roundConvKeep,
                                  roundConvBranch: roundConvBranch, roundOldWideBank: roundOldWideBank,
                                  roundNewWideBank: roundNewWideBank, discardGDPState: discardGDPState)
                } else if let a = layer.mqa {
                    try encodeMQA(s, a, layerIdx: layer.spec.index, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: position, sharedSel: &sharedSel, treeSplit: treeSplit)
                }
                try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.mixOut), writeLogit: layer.attnWR.write,
                                   retentionLogit: layer.attnWR.retention, rows: T, streamsCount: S, dim: D,
                                   maxForget: c.wideResidualMaxForget, precomputed: true)
            }
            // 3. Nano's streamed experts: the router reads the streams before attention changes them, so it can go first, and
            // attention runs while the SSD delivers the experts it picked.
            if asyncExpertOverlap, !(allowZeroSyncResident && expertCacheBias < 0), let m = layer.moe, m.shortcutRead != nil,
               m.shortcutNorm != nil, let fwr = layer.ffnWR, let pn = layer.postNorm, case .streamed = m.experts {
                func encodeMixerAndRead() throws {
                    try encodeMixer()
                    try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                                         rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
                }
                try encodeMoE(s, m, ffnIn: ref(sc.ffnIn), shortIn: ref(sc.shortIn), out: ref(sc.ffnOut), rows: T,
                              layerIdx: layer.spec.index, treeSplit: treeSplit, meanwhile: encodeMixerAndRead)
                try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                   retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                                   maxForget: c.wideResidualMaxForget, precomputed: true)
                try hook?("layer\(layer.spec.index)", s)
                continue
            }
            try encodeMixer()
            if let fwr = layer.ffnWR, let pn = layer.postNorm {
                try encodeFFN(s, layer, fwr: fwr, postNorm: pn, rows: T, treeSplit: treeSplit)
            }
            try hook?("layer\(layer.spec.index)", s)
        }
        try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: readout, weight: finalNorm, out: ref(sc.hidden),
                             rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
        if !discardGDPState {
            pendingGDPReplay = nil
            pendingConvKeep = nil
            pendingConvBranchStart = 1
            if capture && (T > historyRows || treeSplit > 0) {
                activeWideBank = roundNewWideBank
                if treeSplit == 0 || roundPrevReplay != nil { activeGDPBuf ^= 1 }
            }
        }
    }

    /// Whether this request can read prompt chunks in pairs: standard routing of streamed oQh2 or MXFP4 experts, without an
    /// adapter.
    private var canPairPromptChunks: Bool {
        pairScratch != nil && fastMoEKernel && asyncExpertOverlap && activeLoRA == nil && !allowZeroSyncResident
            && expertCacheBias == 0 && !softRefreshActive && refreshLayers.isEmpty
            && (promptExpertFloor == 0 || promptExpertFloor >= config.numExpertsPerTok)
            && layers.allSatisfy { l in
                guard let m = l.moe else { return true }
                guard case .streamed(_, let signs) = m.experts else { return false }
                return (signs != nil || (promptStaging != nil && mxfp4Tiles(for: m.experts) != nil)) && m.shortcutRead != nil && m.shortcutNorm != nil && l.ffnWR != nil && l.postNorm != nil
            }
    }

    /// The main trunk for two neighbouring prompt chunks: the first in `scratch`, the second in `other`. Both finish a layer
    /// before the next one starts, and each expert is read once for both. Layer `n` of the second chunk needs only what
    /// layer `n` of the first one left behind, so this gives exactly what two calls of `encodeForward` give.
    ///
    /// Leaves both `hidden`. Stops like `encodeForward` does; the caller then restores the recurrent states.
    private func encodePromptPair(_ s: GPUSession, with other: Scratch, rows: (Int, Int), start: Int,
                                  goOn: (_ layersDone: Int) -> Bool) throws {
        let c = config
        let D = c.hiddenSize, S = c.numResidualStreams, K = c.numExpertsPerTok, L = c.moeLatentSize, I = c.moeIntermediateSize
        let own = scratch
        defer { scratch = own }
        let parts = [(sc: own, rows: rows.0, base: start), (sc: other, rows: rows.1, base: start + rows.0)]
        var sharedSel: [Int?] = [nil, nil]
        /// Runs `body` for the first chunk, then the second. The encoders it calls find their chunk's buffers in `scratch`.
        func each(_ body: (_ sc: Scratch, _ rows: Int, _ base: Int, _ index: Int) throws -> Void) throws {
            for (k, p) in parts.enumerated() {
                scratch = p.sc
                try body(p.sc, p.rows, p.base, k)
            }
        }
        func encodeMixer(_ layer: DecoderLayer, rows T: Int, base: Int, index: Int) throws {
            let sc = scratch
            if let g = layer.gdp {
                try encodeGDP(s, g, layerIdx: layer.spec.index, rows: T, capture: false)
            } else if let a = layer.mqa {
                try encodeMQA(s, a, layerIdx: layer.spec.index, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: base,
                              sharedSel: &sharedSel[index])
            }
            try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.mixOut), writeLogit: layer.attnWR.write,
                               retentionLogit: layer.attnWR.retention, rows: T, streamsCount: S, dim: D,
                               maxForget: c.wideResidualMaxForget, precomputed: true)
        }

        try each { sc, T, base, _ in
            try encodeEmbed(s, tokens: ref(sc.tokens), out: ref(sc.h), rows: T)
            try encodeVisionScatter(s, target: ref(sc.h), rowMapBuf: sc.visionRowMap, tokenStartPos: base, rows: T)
            try s.ke.broadcastStreams(h: ref(sc.h), streams: ref(sc.streams), rows: T, streamsCount: S, dim: D)
        }
        for (layersDone, layer) in layers.enumerated() {
            guard goOn(layersDone) else { throw PromptInterrupted() }
            guard let m = layer.moe else {
                try each { sc, T, base, k in
                    try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: layer.attnWR.read, weight: layer.inputNorm,
                                         out: ref(sc.mixIn), rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
                    try encodeMixer(layer, rows: T, base: base, index: k)
                    if let fwr = layer.ffnWR, let pn = layer.postNorm { try encodeFFN(s, layer, fwr: fwr, postNorm: pn, rows: T) }
                }
                continue
            }
            guard let sr = m.shortcutRead, let sn = m.shortcutNorm, let fwr = layer.ffnWR, let pn = layer.postNorm,
                  case .streamed(let st, let signs) = m.experts else {
                throw MetalError.unsupported("layer \(layer.spec.index) can't be read in pairs")
            }
            func encodeInputs(_ sc: Scratch, _ T: Int) throws {
                try s.ke.wideRead2RMS(streams: ref(sc.streams), readLogit1: layer.attnWR.read, weight1: layer.inputNorm,
                                      readLogit2: sr, weight2: sn, out1: ref(sc.mixIn), out2: ref(sc.shortIn),
                                      rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
            }
            // The router reads the streams before attention changes them, so both chunks can be routed first.
            let fullTopK = promptExpertFloor > 0
            try each { sc, T, _, _ in
                try encodeInputs(sc, T)
                try m.gate.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.moeLogits), rows: T)
                try s.ke.routerTopK(logits: ref(sc.moeLogits), bias: m.routerBias, outIds: ref(sc.moeIds), outWeights: ref(sc.moeW),
                                    rows: T, numExperts: c.nRoutedExperts, topK: K, scale: c.routedScalingFactor,
                                    sigmoid: c.scoringFunc == "sigmoid", biasOnLogits: c.routerBiasSpace == "logit",
                                    normTopK: c.normTopkProb, topP: fullTopK ? 1.0 : routerTopP, minK: fullTopK ? K : routerMinK,
                                    slotLUT: nil, cacheBias: 0, exactTopJ: expertCacheExactTopJ,
                                    blockBias: fullTopK ? 0 : expertBlockBias, blockExactJ: expertBlockExactJ,
                                    maxK: fullTopK ? 0 : routerMaxK, treeSplit: 0)
            }
            try s.sync()

            var ids: [Int32] = [], scores: [Float] = []
            for p in parts {
                let n = p.rows * K
                ids += UnsafeBufferPointer(start: p.sc.moeIds.contents().assumingMemoryBound(to: Int32.self), count: n)
                scores += UnsafeBufferPointer(start: p.sc.moeW.contents().assumingMemoryBound(to: Float.self), count: n)
            }
            /// Everything that needs no routed expert. It runs while the first ones are read.
            func encodeWithoutExperts() throws {
                try each { sc, T, base, k in
                    try encodeInputs(sc, T)
                    try encodeMixer(layer, rows: T, base: base, index: k)
                    try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                                         rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
                    try m.down.encode(s.ke, x: ref(sc.shortIn), out: ref(sc.routedIn), rows: T)
                    if let signs { try s.ke.oqhHadamard256(x: ref(sc.routedIn), signs: signs.0, out: ref(sc.routedRot), rows: T, dim: L) }
                    let shW1 = (useDenseShadows ? shadowSharedW1[layer.spec.index] : nil) ?? m.sharedW1
                    let shW2 = (useDenseShadows ? shadowSharedW2[layer.spec.index] : nil) ?? m.sharedW2
                    try shW1.encode(s.ke, x: ref(sc.ffnIn), out: ref(sc.sharedH), rows: T)
                    try s.ke.clampedReLU2(x: ref(sc.sharedH), out: ref(sc.sharedH), count: T * shW1.outDim, clamp: c.activationTanhClampScale)
                    try shW2.encode(s.ke, x: ref(sc.sharedH), out: ref(sc.ffnOut), rows: T, accumulate: false)
                }
            }
            func encodeOutputs() throws {
                try each { sc, T, _, _ in
                    try s.ke.moeWSumRMSNorm(part: ref(sc.moePart), scores: ref(sc.moeW), weight: m.expertNorm, raw: ref(sc.routedOut),
                                            out: ref(sc.routedNormed), rows: T, dim: L, topK: K, eps: eps)
                    try m.up.encode(s.ke, x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T, accumulate: true)
                    try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                       retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                                       maxForget: c.wideResidualMaxForget, precomputed: true)
                }
            }
            guard let signs else {
                guard let staging = promptStaging, let own = mxfp4Tiles(for: m.experts),
                      let staged = mxfp4Tiles(in: staging.slab, layout: st.slab.layout) else {
                    throw MetalError.unsupported("layer \(layer.spec.index) can't be read in pairs")
                }
                try encodeStagedExperts(s, st, staging, expertIds: ids, scores: scores, slotCounts: parts.map { $0.rows * K },
                                        firstSlots: parts.map(\.sc.moeSlotIds), meanwhile: encodeWithoutExperts) { k, slots, isStaged in
                    let p = parts[k]
                    try encodeMXFP4Tiles(s, rows: p.rows, x: ref(p.sc.routedIn), idx: ref(slots), sco: ref(p.sc.moeW),
                                         h: ref(p.sc.moeH), part: ref(p.sc.moePart), weights: isStaged ? staged : own)
                }
                try encodeOutputs()
                continue
            }
            let waves = st.planResolveWaves(expertIds: ids, scores: scores), weights = try Oqh2Weights(st, hiddenDim: I)
            /// The CPU writes these, so the GPU must be done with the wave before.
            func writeSlots(_ wave: StreamedExpertLayer.PrefillWave) {
                var at = 0
                for p in parts {
                    let dst = p.sc.moeSlotIds.contents().assumingMemoryBound(to: Int32.self)
                    for i in 0..<(p.rows * K) { dst[i] = wave.slots[at + i] }
                    at += p.rows * K
                }
            }
            writeSlots(waves[0])
            let io = st.streamer.loadAsync(layer: st.layerIdx, jobs: waves[0].jobs, hotSlab: st.slab, coldSlab: st.sharedColdSlab)
            do {
                try encodeWithoutExperts()
                if let io {
                    try s.commitAsync()
                    try io.wait()
                }
            } catch {
                try? io?.wait()
                st.discardLatestPromotions()
                throw error
            }
            for (w, wave) in waves.enumerated() {
                if w > 0 {
                    try s.sync()
                    try st.load(wave.jobs)
                    writeSlots(wave)
                }
                try each { sc, T, _, _ in
                    try encodeOqh2Experts(s, rows: T, xRot: ref(sc.routedRot), idx: ref(sc.moeSlotIds), sco: ref(sc.moeW),
                                          h: ref(sc.moeH), part: ref(sc.moePart), weights: weights, signs2: signs.1, skipOtherWaves: true)
                }
            }
            try encodeOutputs()
        }
        try each { sc, T, _, _ in
            try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: readout, weight: finalNorm, out: ref(sc.hidden),
                                 rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
        }
    }

    func encodeFFN(_ s: GPUSession, _ layer: DecoderLayer, fwr: WideRes, postNorm pn: BufferRef, rows T: Int, treeSplit: Int = 0) throws {
        let c = config
        let D = c.hiddenSize, S = c.numResidualStreams
        let sc = scratch
        try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                             rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
        if let (w1, w2) = layer.dense {
            try w1.encode(s.ke, x: ref(sc.ffnIn), out: ref(sc.denseH), rows: T)
            try encodeLoRA(s.ke, .denseW1(layer.spec.index), x: ref(sc.ffnIn), out: ref(sc.denseH), rows: T)
            try s.ke.clampedReLU2(x: ref(sc.denseH), out: ref(sc.denseH), count: T * w1.outDim, clamp: c.activationTanhClampScale)
            try w2.encode(s.ke, x: ref(sc.denseH), out: ref(sc.ffnOut), rows: T)
            try encodeLoRA(s.ke, .denseW2(layer.spec.index), x: ref(sc.denseH), out: ref(sc.ffnOut), rows: T)
        } else if let m = layer.moe {
            try encodeMoE(s, m, ffnIn: ref(sc.ffnIn), shortIn: ref(m.shortcutRead != nil ? sc.shortIn : sc.ffnIn),
                          out: ref(sc.ffnOut), rows: T, layerIdx: layer.spec.index, treeSplit: treeSplit)
        }
        try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                           retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                           maxForget: c.wideResidualMaxForget, precomputed: true)
    }

    func encodeGDP(_ s: GPUSession, _ g: GDPLayer, layerIdx: Int, rows T: Int, capture: Bool, treeSplit: Int = 0,
                   roundPrevReplay: (startRow: Int, count: Int)? = nil, roundConvKeep: Int? = nil,
                   roundConvBranch: Int = 1, roundOldWideBank: Int = 0, roundNewWideBank: Int = 0,
                   discardGDPState: Bool = false) throws {
        let c = config
        let sc = scratch
        let C = c.gdpConvDim, OD = c.gdpOutDim, DB = c.gdpDecayBetaDim, W = C + OD, K = c.linearConvKernelDim
        // Linear wide blocks and tree rounds use ping-pong snapshot + in-register prefix replay (`wideConvOut`, `wideDB`).
        let replay = !discardGDPState && capture && (T > historyRows || treeSplit > 0)
        let convOut = replay ? ref(g.wideConvOut, floats: roundNewWideBank * wideHalfRows * C) : ref(sc.gdpConvOut)
        let db = replay ? ref(g.wideDB, floats: roundNewWideBank * wideHalfRows * DB) : ref(sc.gdpDB)
        let prevQKV = roundPrevReplay.map { ref(g.wideConvOut, floats: (roundOldWideBank * wideHalfRows + $0.startRow) * C) }
        let prevDB = roundPrevReplay.map { ref(g.wideDB, floats: (roundOldWideBank * wideHalfRows + $0.startRow) * DB) }
        let wqkvg = (useDenseShadows ? shadowGDPWqkvg[layerIdx] : nil) ?? g.wqkvg
        try wqkvg.encode(s.ke, x: ref(sc.mixIn), out: ref(sc.gdpQKVG), rows: T)
        if activeLoRA != nil {
            // Adapters can target separate projections even though the base model
            // stores Q, K, V and the output gate consecutively in each row.
            let input = ref(sc.mixIn), output = ref(sc.gdpQKVG)
            try encodeLoRA(s.ke, .gdpQKVGate(layerIdx), x: input, out: output, rows: T)
            try encodeLoRA(s.ke, .gdpQKV(layerIdx), x: input, out: output, rows: T, outStride: W)
            try encodeLoRA(s.ke, .gdpQ(layerIdx), x: input, out: output, rows: T, outStride: W)
            try encodeLoRA(s.ke, .gdpK(layerIdx), x: input, out: output, rows: T, outStride: W, outOffset: c.gdpQDim)
            try encodeLoRA(s.ke, .gdpV(layerIdx), x: input, out: output, rows: T, outStride: W, outOffset: c.gdpQDim + c.gdpKDim)
            try encodeLoRA(s.ke, .gdpGate(layerIdx), x: input, out: output, rows: T, outStride: W, outOffset: C)
        }
        try g.wdb.encode(s.ke, x: ref(sc.mixIn), out: db, rows: T)
        try encodeLoRA(s.ke, .gdpDecayBeta(layerIdx), x: ref(sc.mixIn), out: db, rows: T)
        let convFlags: UInt32 = (discardGDPState ? 1 : 0)
            | ((!discardGDPState && capture) ? 2 : 0)
            | ((roundConvKeep != nil && K > 1) ? 4 : 0)
        try s.ke.gdpConv1dSiLU(convState: ref(g.convState), x: ref(sc.gdpQKVG), weight: g.conv, out: convOut,
                               channels: C, seqLen: T, kernelSize: K, xStride: W, outStride: C, treeSplit: treeSplit,
                               flags: convFlags, rbKeep: roundConvKeep ?? 0, rbBranch: roundConvBranch,
                               convBackup: ref(g.convBackup), convInSave: ref(g.convInputSave))
        let storeMode: UInt32 = discardGDPState ? 5 : (!capture ? 0 : (treeSplit > 0 ? 4 : (replay ? 2 : 1)))
        let writePreSnap: UInt32 = (storeMode == 2 && roundPrevReplay != nil) ? 1 : 0
        let p = gdpParams(seqLen: T, store: storeMode, treeSplit: treeSplit,
                          prevLen: roundPrevReplay?.count ?? 0, writePreSnap: writePreSnap)
        try s.ke.gdpRecurrence(qkv: convOut, decayBeta: db, aLog: g.aLog, dtBias: g.dtBias,
                               state: ref(gdpState(g)), y: ref(sc.gdpY),
                               history: storeMode == 1 ? ref(g.history) : ref(gdpSnap(g)),
                               params: p, dk: c.linearKeyHeadDim, prevQKV: prevQKV, prevDB: prevDB)
        try s.ke.rmsNormGated64(x: ref(sc.gdpY), gate: ref(sc.gdpQKVG, floats: C), weight: g.oNorm, out: ref(sc.gdpNormed),
                                rows: T, groups: OD / 64, eps: eps, xStride: OD, gateStride: W, outStride: OD)
        try g.oProj.encode(s.ke, x: ref(sc.gdpNormed), out: ref(sc.mixOut), rows: T)
        try encodeLoRA(s.ke, .gdpO(layerIdx), x: ref(sc.gdpNormed), out: ref(sc.mixOut), rows: T)
    }

    func gdpParams(seqLen T: Int, store: UInt32, treeSplit: Int = 0,
                   prevLen: Int = 0, writePreSnap: UInt32 = 1) -> GDPParams {
        let c = config
        return GDPParams(seqLen: UInt32(T), nHeads: UInt32(c.linearNumValueHeads), dv: UInt32(c.linearValueHeadDim),
                         hSteps: UInt32(c.linearNumHouseholder), qkvStride: UInt32(c.gdpConvDim), qOff: 0, kOff: UInt32(c.gdpQDim),
                         vOff: UInt32(c.gdpQDim + c.gdpKDim), dbStride: UInt32(c.gdpDecayBetaDim), yStride: UInt32(c.gdpOutDim),
                         storeHistory: store, hasLowerBound: c.linearDecayLowerBound != nil ? 1 : 0,
                         lowerBound: c.linearDecayLowerBound ?? 0, treeSplit: UInt32(treeSplit),
                         prevLen: UInt32(prevLen), writePreSnap: writePreSnap)
    }

    /// Compact Branch-B accepted MQA KV/indexer rows into contiguous `[base + 1 ...]` before the next forward pass.
    func encodePendingMQATreeCopy(_ s: GPUSession) throws {
        guard let copy = pendingMQATreeCopy else { return }
        pendingMQATreeCopy = nil
        for l in layers {
            for b in l.mqa?.rowBuffers ?? [] {
                try s.ke.fp8CopyRows(src: b.row(copy.base + copy.srcOff), dst: b.row(copy.base + 1),
                                     rows: copy.count, rowBytes: b.rowBytes)
            }
        }
    }

    /// Standalone flush of pending MQA tree copy, convState rollback, legacy history restore, or GDP prefix replay
    /// into `gdpState(g)` (used only by `flushPendingReplay`, multi-round self-spec save, legacy `historyRows`, or wide-PLD bank collision).
    func encodePendingReplay(_ s: GPUSession) throws {
        try encodePendingMQATreeCopy(s)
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
                try s.ke.copyRows(src: ref(g.history, floats: row * stateN), dst: ref(gdpState(g)),
                                  rows: 1, cols: stateN, srcStride: stateN, dstStride: stateN)
            }
        }
        guard let rp = pendingGDPReplay else { return }
        pendingGDPReplay = nil
        let C = config.gdpConvDim, DB = config.gdpDecayBetaDim
        let bankOff = activeWideBank * wideHalfRows
        let p = gdpParams(seqLen: rp.count, store: 3)
        for l in layers {
            guard let g = l.gdp else { continue }
            try s.ke.gdpRecurrence(qkv: ref(g.wideConvOut, floats: (bankOff + rp.startRow) * C),
                                   decayBeta: ref(g.wideDB, floats: (bankOff + rp.startRow) * DB),
                                   aLog: g.aLog, dtBias: g.dtBias, state: ref(gdpState(g)), y: ref(scratch.gdpY),
                                   history: ref(gdpSnap(g)), params: p, dk: config.linearKeyHeadDim)
        }
    }

    func encodeMQA(_ s: GPUSession, _ a: MQALayer, layerIdx: Int = -1, x: BufferRef, out: BufferRef, rows T: Int, base: Int,
                   sharedSel: inout Int?, lastRowOnly: Bool = false, treeSplit: Int = 0, cacheOnly: Bool = false) throws {
        let c = config
        let sc = scratch
        let HD = c.headDim, VD = c.vHeadDim, QS = c.mqaQKVSize, H = c.numAttentionHeads
        let kvLen = base + T
        guard kvLen <= contextCapacity else { throw MetalError.unsupported("context overflow (\(kvLen) > \(contextCapacity))") }
        try a.qkv.encode(s.ke, x: x, out: ref(sc.mqaQKV), rows: T)
        if layerIdx >= 0 {
            try encodeLoRA(s.ke, .mqaQKV(layerIdx), x: x, out: ref(sc.mqaQKV), rows: T, outStride: QS, outOffset: 0)
            try encodeLoRA(s.ke, .mqaQ(layerIdx), x: x, out: ref(sc.mqaQKV), rows: T, outStride: QS, outOffset: 0)
            try encodeLoRA(s.ke, .mqaK(layerIdx), x: x, out: ref(sc.mqaQKV), rows: T, outStride: QS, outOffset: c.mqaQSize)
            try encodeLoRA(s.ke, .mqaV(layerIdx), x: x, out: ref(sc.mqaQKV), rows: T, outStride: QS, outOffset: c.mqaQSize + c.numKeyValueHeads * HD)
        }
        let newK = ref(sc.mqaQKV, floats: c.mqaQSize), newV = ref(sc.mqaQKV, floats: c.mqaQSize + HD)
        let fp8: Bool
        switch a.kv {
        case .fp32(let k, let v):
            fp8 = false
            try s.ke.copyRows(src: newK, dst: k.row(base), rows: T, cols: HD, srcStride: QS, dstStride: HD)
            try s.ke.copyRows(src: newV, dst: v.row(base), rows: T, cols: VD, srcStride: QS, dstStride: VD)
        case .fp8(let rows):
            fp8 = true
            try s.ke.fp8KVWrite(k: newK, v: newV, cache: rows.row(base), rows: T, srcStride: QS)
        }
        var nSel = 0
        if let ix = a.indexer {
            let D = c.hiddenSize
            let needScores = !cacheOnly && kvLen > ix.topK
            // Always update indexer keyCache so sparse selection stays exact once kvLen crosses ix.topK,
            // but skip dead qNorm / wqB / idxW projections while kvLen <= ix.topK (100% zero-loss!).
            if needScores {
                try s.ke.layerNorm(x: x, weight: ix.qNormW, bias: ix.qNormB, out: ref(sc.idxNormed), rows: T, dim: D, eps: ix.eps)
                try ix.wqB.encode(s.ke, x: ref(sc.idxNormed), out: ref(sc.idxQ), rows: T)
                // Mistral's FP8 indexer rounds its queries as well as its keys.
                if fp8 { try s.ke.fp8RoundInPlace(x: ref(sc.idxQ), count: T * ix.heads * ix.dim) }
            }
            func writeKeys(stride: Int) throws {
                if fp8 {
                    try s.ke.fp8IndexerKeyWrite(x: ref(sc.idxNormed), norm: (ix.kNormW, ix.kNormB, ix.eps),
                                                cache: ix.keyRows.row(base), rows: T, srcStride: stride)
                } else {
                    try s.ke.layerNorm(x: ref(sc.idxNormed), weight: ix.kNormW, bias: ix.kNormB, out: ix.keyRows.row(base),
                                       rows: T, dim: ix.dim, eps: ix.eps, inStride: stride, outStride: ix.dim)
                }
            }
            if let fused = ix.wkWProj {
                let fuseDim = ix.dim + ix.heads
                try fused.encode(s.ke, x: x, out: ref(sc.idxNormed), rows: T, outStride: fuseDim)
                try writeKeys(stride: fuseDim)
                if needScores {
                    try s.ke.copyRows(src: ref(sc.idxNormed, floats: ix.dim), dst: ref(sc.idxW),
                                      rows: T, cols: ix.heads, srcStride: fuseDim, dstStride: ix.heads)
                }
            } else {
                try ix.wk!.encode(s.ke, x: x, out: ref(sc.idxNormed), rows: T, outStride: ix.dim)
                try writeKeys(stride: ix.dim)
                if needScores {
                    try ix.wProj!.encode(s.ke, x: x, out: ref(sc.idxW), rows: T)
                }
            }
            if needScores {
                let ws = 1 / (Float(ix.dim).squareRoot() * Float(ix.heads).squareRoot())
                // Each block sees the keys up to its own last row. Later ones are masked for it anyway.
                for r0 in stride(from: 0, to: T, by: Self.blockRows) {
                    let n = min(Self.blockRows, T - r0), seen = base + r0 + n
                    let q = ref(sc.idxQ, floats: r0 * ix.heads * ix.dim), w = ref(sc.idxW, floats: r0 * ix.heads)
                    let sel = ref(sc.sel, floats: r0 * ix.topK)
                    let idxParams = IndexerParams(nHeads: UInt32(ix.heads), headDim: UInt32(ix.dim),
                                                  kvLen: UInt32(seen), qLen: UInt32(n), kvStride: UInt32(ix.dim),
                                                  qStride: UInt32(ix.heads * ix.dim), wStride: UInt32(ix.heads),
                                                  wScale: ws, treeSplit: UInt32(treeSplit))
                    let keys = ref(ix.keyCache), scores = ref(sc.idxScores)
                    switch (fastMoEKernel && ix.dim == 128, n >= 8, fp8) {
                    case (true, true, false): try s.ke.indexerScoresTiled(q: q, keys: keys, weights: w, out: scores, params: idxParams)
                    case (true, true, true): try s.ke.fp8IndexerScoresTiled(q: q, keys: keys, weights: w, out: scores, params: idxParams)
                    case (true, false, false): try s.ke.indexerScoresSmallT(q: q, keys: keys, weights: w, out: scores, params: idxParams)
                    case (true, false, true): try s.ke.fp8IndexerScoresSmallT(q: q, keys: keys, weights: w, out: scores, params: idxParams)
                    case (false, _, false): try s.ke.indexerScores(q: q, keys: keys, weights: w, out: scores, params: idxParams)
                    case (false, _, true): try s.ke.fp8IndexerScores(q: q, keys: keys, weights: w, out: scores, params: idxParams)
                    }
                    if fastMoEKernel {
                        try s.ke.indexerTopKRadix(scores: ref(sc.idxScores), outSel: sel, rows: n, kvLen: seen, topK: ix.topK)
                    } else {
                        try s.sync()
                        selectTopK(scores: sc.idxScores.contents().assumingMemoryBound(to: Float.self), rows: n, kvLen: seen,
                                   k: ix.topK, out: sel.pointer(as: Int32.self))
                    }
                }
                nSel = ix.topK
                sharedSel = nSel
            } else {
                sharedSel = nil
            }
        } else if a.useSparse, let ns = sharedSel {
            nSel = ns
        }
        if cacheOnly { return }  // KV and index keys are the only state consumed by the next MTP call.
        let onlyLast = lastRowOnly && T > 1 && nSel == 0
        let sdpaQ = onlyLast ? ref(sc.mqaQKV, floats: (T - 1) * QS) : ref(sc.mqaQKV)
        let sdpaRows = onlyLast ? 1 : T
        let sdpaParams = SDPAParams(nHeads: UInt32(H), headDim: UInt32(HD), kvLen: UInt32(kvLen), qLen: UInt32(sdpaRows),
                                    nSel: UInt32(nSel), scale: 1 / Float(HD).squareRoot(), qStride: UInt32(QS),
                                    outStride: UInt32(H * VD), kvStride: UInt32(HD), treeSplit: UInt32(onlyLast ? 0 : treeSplit))
        let activeKeys = nSel > 0 ? nSel : kvLen
        let selected = nSel > 0 ? ref(sc.sel) : nil, attn = ref(sc.mqaAttn)
        if fastMoEKernel && H % 16 == 0 && HD == 256 && VD == 256 && sdpaRows >= 4 {
            switch a.kv {
            case .fp32(let k, let v):
                try s.ke.mqaSDPASimdgroup(q: sdpaQ, keys: k.row(0), values: v.row(0), selected: selected, out: attn, params: sdpaParams)
            case .fp8(let rows):
                try s.ke.fp8MQASDPASimdgroup(q: sdpaQ, cache: rows.row(0), selected: selected, out: attn, params: sdpaParams)
            }
        } else if fastMoEKernel && H % 16 == 0 && HD == 256 && VD == 256 && sdpaRows < 4 && activeKeys >= 128 {
            let baseTGs = sdpaRows * (H / 16)
            let maxSplits = min(16, max(1, (activeKeys + 63) / 64))
            let nSplits = min(maxSplits, max(1, (40 + baseTGs - 1) / baseTGs))
            let partO = ref(sc.mqaSplitO), partM = ref(sc.mqaSplitM), partL = ref(sc.mqaSplitL)
            switch a.kv {
            case .fp32(let k, let v):
                try s.ke.mqaSDPASimdgroupSplitK(q: sdpaQ, keys: k.row(0), values: v.row(0), selected: selected,
                                                partO: partO, partM: partM, partL: partL, out: attn, params: sdpaParams,
                                                nSplits: nSplits)
            case .fp8(let rows):
                try s.ke.fp8MQASDPASimdgroupSplitK(q: sdpaQ, cache: rows.row(0), selected: selected,
                                                   partO: partO, partM: partM, partL: partL, out: attn, params: sdpaParams,
                                                   nSplits: nSplits)
            }
        } else {
            switch a.kv {
            case .fp32(let k, let v):
                try s.ke.mqaSDPA(q: sdpaQ, keys: k.row(0), values: v.row(0), selected: selected, out: attn, params: sdpaParams)
            case .fp8(let rows):
                try s.ke.fp8MQASDPA(q: sdpaQ, cache: rows.row(0), selected: selected, out: attn, params: sdpaParams)
            }
        }
        let oOut = onlyLast ? out.advanced(byBytes: (T - 1) * c.hiddenSize * 4) : out
        try a.o.encode(s.ke, x: ref(sc.mqaAttn), out: oOut, rows: sdpaRows)
        if layerIdx >= 0 {
            try encodeLoRA(s.ke, .mqaO(layerIdx), x: ref(sc.mqaAttn), out: oOut, rows: sdpaRows, outStride: c.hiddenSize)
        }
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

    /// Where the kernels find a layer's oQh2 experts: one array of slots, plus the shared staging slab of a streamed layer.
    struct Oqh2Weights {
        let w1: (BufferRef, BufferRef), w2: (BufferRef, BufferRef)
        let s1: (Int, Int), s2: (Int, Int)
        /// Rows stored per expert in W1. `rowIdx` says which ones when dead rows were pruned.
        let rows: Int
        var rowIdx: BufferRef? = nil
        var idxStride = 0
        var hotSlots: Int? = nil
        var cold1: (BufferRef, BufferRef)? = nil, cold2: (BufferRef, BufferRef)? = nil
        var coldRowIdx: BufferRef? = nil
        var coldRecord = 0

        init(w1: (BufferRef, BufferRef), w2: (BufferRef, BufferRef), s1: (Int, Int), s2: (Int, Int), rows: Int) {
            self.w1 = w1; self.w2 = w2; self.s1 = s1; self.s2 = s2; self.rows = rows
        }

        init(_ st: StreamedExpertLayer, hiddenDim: Int) throws {
            let slab = st.slab, rec = slab.recordBytes, lay = slab.layout
            guard let a = slab.segmentRef("w1.weight"), let b = slab.segmentRef("w1.rscale"),
                  let c = slab.segmentRef("w2.weight"), let d = slab.segmentRef("w2.rscale") else {
                throw SafetensorsError.missingTensor("packed oqh2 layer \(st.layerIdx) segments/signs")
            }
            self.init(w1: (a, b), w2: (c, d), s1: (rec / 4, rec / 2), s2: (rec / 4, rec / 2), rows: lay.packedHiddenDims ?? hiddenDim)
            rowIdx = slab.segmentRef("w1.row_idx")
            idxStride = rowIdx != nil ? rec / 2 : 0
            guard let cold = st.sharedColdSlab else { return }
            func pair(_ x: String, _ y: String) -> (BufferRef, BufferRef)? {
                guard let a = cold.segmentRef(x, layout: lay), let b = cold.segmentRef(y, layout: lay) else { return nil }
                return (a, b)
            }
            hotSlots = st.hotSlots
            cold1 = pair("w1.weight", "w1.rscale"); cold2 = pair("w2.weight", "w2.rscale")
            coldRowIdx = cold.segmentRef("w1.row_idx", layout: lay)
            coldRecord = cold.recordBytes
        }
    }

    /// Routed oQh2 experts from the rotated input to the per-slot partial sums in `part`. Slots with a negative index
    /// belong to another wave: they are skipped, and `skipOtherWaves` keeps the Hadamard step off them too.
    func encodeOqh2Experts(_ s: GPUSession, rows n: Int, xRot: BufferRef, idx: BufferRef, sco: BufferRef, h: BufferRef,
                           part: BufferRef, weights w: Oqh2Weights, signs2: BufferRef, skipOtherWaves: Bool) throws {
        let K = config.numExpertsPerTok, L = config.moeLatentSize, I = config.moeIntermediateSize
        let lim = config.activationTanhClampScale
        // Whole blocks of a prompt take the tiles, which always compute in FP32 and add in one order. See `blockRows`.
        let tiled = fastMoEKernel && n >= Self.blockRows, half = fastHalfMath && !tiled
        let coldW = w.coldRecord / 4, coldRS = w.coldRecord / 2, coldIdx = w.coldRowIdx != nil ? w.coldRecord / 2 : 0
        var table: MoEGroupTable?
        if tiled {
            try s.ke.moeExpertTiles(indices: idx, scores: sco, table: moeTiles, nSlots: n * K, experts: Self.maxExpertSlots,
                                    latentDim: L, hiddenDim: w.rows)
        } else if fastMoEKernel && n > 1 {
            try s.ke.moeExpertGroup(indices: idx, scores: sco, table: moeTable, nSlots: n * K, nTok: n)
            table = moeTable
        }
        if w.rowIdx != nil { try s.ke.zeroF32(out: h, count: half ? ((n * K * I + 1) / 2) : (n * K * I)) }
        if tiled {
            try s.ke.oqh2Tiles(w1: true, x: xRot, weight: w.w1.0, rscale: w.w1.1, rowIdx: w.rowIdx, out: h, inDim: L, outDim: I,
                               rows: w.rows, topK: K, limit: lim, wStride: w.s1.0, rsStride: w.s1.1, idxStride: w.idxStride,
                               hotSlots: w.hotSlots, coldWeight: w.cold1?.0, coldRscale: w.cold1?.1, coldRowIdx: w.coldRowIdx,
                               coldWStride: coldW, coldRSStride: coldRS, coldIdxStride: coldIdx, table: moeTiles)
        } else {
            try s.ke.oqh2W1Fast(x: xRot, weight: w.w1.0, rscale: w.w1.1, rowIdx: w.rowIdx, indices: idx, scores: sco, out: h,
                                inDim: L, outDim: I, packedRows: w.rows, topK: K, nTok: n, limit: lim,
                                wStride: w.s1.0, rsStride: w.s1.1, idxStride: w.idxStride, table: table,
                                hotSlots: w.hotSlots, coldWeight: w.cold1?.0, coldRscale: w.cold1?.1, coldRowIdx: w.coldRowIdx,
                                coldWStride: coldW, coldRSStride: coldRS, coldIdxStride: coldIdx, halfMath: half, halfH: half)
        }
        try s.ke.oqhHadamard256(x: h, signs: signs2, out: h, rows: n * K, dim: I, scores: sco,
                                indices: skipOtherWaves ? idx : nil, halfIO: half)
        if tiled {
            try s.ke.oqh2Tiles(w1: false, x: h, weight: w.w2.0, rscale: w.w2.1, rowIdx: nil, out: part, inDim: I, outDim: L,
                               rows: L, topK: K, limit: 0, wStride: w.s2.0, rsStride: w.s2.1, idxStride: 0,
                               hotSlots: w.hotSlots, coldWeight: w.cold2?.0, coldRscale: w.cold2?.1,
                               coldWStride: coldW, coldRSStride: coldRS, table: moeTiles)
        } else {
            try s.ke.oqh2W2Fast(h: h, weight: w.w2.0, rscale: w.w2.1, indices: idx, scores: sco, part: part,
                                inDim: I, outDim: L, topK: K, nTok: n, wStride: w.s2.0, rsStride: w.s2.1, table: table,
                                hotSlots: w.hotSlots, coldWeight: w.cold2?.0, coldRscale: w.cold2?.1,
                                coldWStride: coldW, coldRSStride: coldRS, halfMath: half, halfH: half)
        }
    }

    /// The buffers of one layer's MXFP4 experts, in memory or in the slab. Nil for other formats and for weights that aren't
    /// aligned to 16 bytes.
    private struct MXFP4Weights {
        let w1, w2: (BufferRef, BufferRef)
        let s1, s2: (Int, Int)

        init?(_ experts: Experts) {
            switch experts {
            case .mxfp4(let w1, let w2, let s1, let s2):
                (self.w1, self.w2, self.s1, self.s2) = ((w1.0, w1.1), (w2.0, w2.1), (s1.0, s1.1), (s2.0, s2.1))
            case .streamed(let st, _):
                let slab = st.slab, stride = (slab.recordBytes / 4, slab.recordBytes)
                guard slab.layout.mode == "mxfp4", let w1 = slab.segmentRef("w1.weight"), let r1 = slab.segmentRef("w1.scales"),
                      let w2 = slab.segmentRef("w2.weight"), let r2 = slab.segmentRef("w2.scales") else { return nil }
                (self.w1, self.w2, self.s1, self.s2) = ((w1, r1), (w2, r2), stride, stride)
            default: return nil
            }
            guard w1.0.offset % 16 == 0, w2.0.offset % 16 == 0, s1.0 % 4 == 0, s2.0 % 4 == 0 else { return nil }
        }

        /// The same for experts of a layer with this layout in the staging slab.
        init?(_ slab: SharedColdSlab, layout: PackedLayer) {
            guard layout.mode == "mxfp4", let w1 = slab.segmentRef("w1.weight", layout: layout),
                  let r1 = slab.segmentRef("w1.scales", layout: layout), let w2 = slab.segmentRef("w2.weight", layout: layout),
                  let r2 = slab.segmentRef("w2.scales", layout: layout),
                  w1.offset % 16 == 0, w2.offset % 16 == 0, slab.recordBytes % 16 == 0 else { return nil }
            let stride = (slab.recordBytes / 4, slab.recordBytes)
            (self.w1, self.w2, self.s1, self.s2) = ((w1, r1), (w2, r2), stride, stride)
        }
    }

    /// The weights if whole blocks of a prompt can take the tiles, else nil.
    private func mxfp4Tiles(for experts: Experts) -> MXFP4Weights? {
        guard fastMoEKernel, config.moeLatentSize % 32 == 0, config.moeIntermediateSize % 32 == 0 else { return nil }
        return MXFP4Weights(experts)
    }

    private func mxfp4Tiles(in slab: SharedColdSlab, layout: PackedLayer) -> MXFP4Weights? {
        guard fastMoEKernel, config.moeLatentSize % 32 == 0, config.moeIntermediateSize % 32 == 0 else { return nil }
        return MXFP4Weights(slab, layout: layout)
    }

    /// Routed MXFP4 experts for whole blocks of a prompt, up to the partial sums in `part`. Slots with a negative index are
    /// skipped.
    private func encodeMXFP4Tiles(_ s: GPUSession, rows n: Int, x: BufferRef, idx: BufferRef, sco: BufferRef, h: BufferRef,
                                  part: BufferRef, weights w: MXFP4Weights) throws {
        let K = config.numExpertsPerTok, L = config.moeLatentSize, I = config.moeIntermediateSize
        try s.ke.moeExpertTiles(indices: idx, scores: sco, table: moeTiles, nSlots: n * K, experts: Self.maxExpertSlots,
                                latentDim: L, hiddenDim: I)
        try s.ke.mxfp4Tiles(w1: true, x: x, weight: w.w1.0, scales: w.w1.1, out: h, inDim: L, outDim: I, topK: K,
                            limit: config.activationTanhClampScale, wStride: w.s1.0, sStride: w.s1.1, table: moeTiles)
        try s.ke.mxfp4Tiles(w1: false, x: h, weight: w.w2.0, scales: w.w2.1, out: part, inDim: I, outDim: L, topK: K, limit: 0,
                            wStride: w.s2.0, sStride: w.s2.1, table: moeTiles)
    }

    /// The routed experts of one layer for one or two long prompt chunks, without the GPU and the SSD waiting for each other.
    /// First come the experts in the layer's own slots: `meanwhile` runs while the missing ones are read. The others follow
    /// in groups, and while the GPU works on one group, the SSD delivers the next one.
    ///
    /// `expertIds` and `scores` hold all chunks one after the other, and `slotCounts` says how many belong to each.
    /// `experts` encodes one group for one chunk, and its last argument says whether the group is in the staging slab.
    private func encodeStagedExperts(_ s: GPUSession, _ st: StreamedExpertLayer, _ staging: PromptStaging,
                                     expertIds: [Int32], scores: [Float], slotCounts: [Int], firstSlots: [MTLBuffer],
                                     meanwhile: () throws -> Void,
                                     experts: (_ chunk: Int, _ slots: MTLBuffer, _ staged: Bool) throws -> Void) throws {
        let waves = st.planResolveWaves(expertIds: expertIds, scores: scores, staging: staging.perHalf)
        func write(_ wave: StreamedExpertLayer.PrefillWave, to buffers: [MTLBuffer]) {
            var at = 0
            for (count, buffer) in zip(slotCounts, buffers) {
                let dst = buffer.contents().assumingMemoryBound(to: Int32.self)
                for i in 0..<count { dst[i] = wave.slots[at + i] }
                at += count
            }
        }
        func read(_ wave: StreamedExpertLayer.PrefillWave) -> PreadExpertStreamer.AsyncLoadHandle? {
            st.streamer.loadAsync(layer: st.layerIdx, jobs: wave.jobs, hotSlab: st.slab, coldSlab: staging.slab)
        }
        write(waves[0], to: firstSlots)
        var io = read(waves[0])
        var lastUse: [MTLCommandBuffer?] = [nil, nil]   // the GPU work that reads each half
        do {
            try meanwhile()
            if io != nil { try s.commitAsync() }
            for w in waves.indices {
                try io?.wait()
                let half = (w + 1) % 2
                for k in slotCounts.indices { try experts(k, w == 0 ? firstSlots[k] : staging.slotIds[half][k], w > 0) }
                guard w + 1 < waves.count else { break }
                let work = try s.commitAsync()
                if w > 0 { lastUse[half] = work }
                if let busy = lastUse[w % 2] {
                    busy.waitUntilCompleted()
                    if let e = busy.error { throw MetalError.commandBuffer("\(e)") }
                }
                write(waves[w + 1], to: staging.slotIds[w % 2])
                io = read(waves[w + 1])
            }
        } catch {
            // A read may still be filling slots, so let it finish before they are reused.
            try? io?.wait()
            st.discardLatestPromotions()
            throw error
        }
    }

    func encodeMoE(_ s: GPUSession, _ m: MoELayer, ffnIn: BufferRef, shortIn: BufferRef, out: BufferRef,
                   rows T: Int, isMTP: Bool = false, layerIdx: Int = -1, treeSplit: Int = 0,
                   meanwhile: (() throws -> Void)? = nil) throws {
        let c = config
        let sc = scratch
        let K = c.numExpertsPerTok, L = c.moeLatentSize, I = c.moeIntermediateSize
        try m.gate.encode(s.ke, x: shortIn, out: ref(sc.moeLogits), rows: T)
        var slotLUT: BufferRef? = nil
        var activeBias: Float = 0
        var activeExactTopJ = expertCacheExactTopJ
        var zeroSyncLayer = false
        var isSoftRefresh = false
        var isExactStarve = false
        var layerMaxK = isMTP || promptExpertFloor > 0 ? 0 : routerMaxK
        var layerMinK = isMTP ? K : routerMinK
        var layerTrueMaxK = 0
        var layerJ = expertBlockExactJ
        var statsRef: BufferRef? = nil
        var hitsRef: BufferRef? = nil
        if !isMTP, case .streamed(let st, _) = m.experts,
           (allowPartialResidentDraft ? (st.warmFraction >= 0.55) : st.isCacheWarm) {
            if allowZeroSyncResident && expertCacheBias < 0 && !refreshLayers.contains(layerIdx) {
                slotLUT = st.slotLUTRef
                activeBias = -1.0
                activeExactTopJ = 0
                zeroSyncLayer = true
                let isEdge = layerIdx >= 0 && (layerIdx <= 4 || layerIdx >= c.numHiddenLayers - 5)
                let isEarlyPruned = (st.slab.segmentRef("w1.row_idx") != nil)
                layerMaxK = starveExactRefresh ? 0 : (routerMaxK > 0 ? min(K, routerMaxK + (isEdge ? 2 : (isEarlyPruned ? 1 : 0))) : 0)
                layerMinK = starveExactRefresh ? K : (routerMaxK > 0 ? min(layerMaxK, routerMinK + (isEdge ? 1 : 0)) : routerMinK)
                layerTrueMaxK = (starveExactRefresh || layerMaxK >= 4) ? K : layerMaxK
                layerJ = (routerMaxK > 0 && isEdge) ? max(2, expertBlockExactJ) : expertBlockExactJ
                if layerIdx >= 0 {
                    statsRef = ref(sc.routerStats, floats: layerIdx * 192)
                    if layerIdx < 64 { zeroSyncRanMask |= (UInt64(1) << UInt64(layerIdx)) }
                }
                hitsRef = st.slotHitsRef
            } else if starveExactRefresh && refreshLayers.contains(layerIdx) && expertCacheBias < 0 {
                isExactStarve = true
                layerMaxK = 0
                layerMinK = K
            } else if (softRefreshActive || refreshLayers.contains(layerIdx)) && expertCacheBias < 0 && promptExpertFloor == 0 {
                slotLUT = st.slotLUTRef
                activeBias = 3.5
                activeExactTopJ = 2
                isSoftRefresh = true
            } else if expertCacheBias > 0 {
                slotLUT = st.slotLUTRef
                activeBias = expertCacheBias
            }
        }
        let fullTopK = isMTP || promptExpertFloor > 0 || isExactStarve
        try s.ke.routerTopK(logits: ref(sc.moeLogits), bias: m.routerBias, outIds: ref(sc.moeIds), outWeights: ref(sc.moeW),
                            rows: T, numExperts: c.nRoutedExperts, topK: K, scale: c.routedScalingFactor,
                            sigmoid: c.scoringFunc == "sigmoid", biasOnLogits: c.routerBiasSpace == "logit",
                            normTopK: c.normTopkProb,
                            topP: (fullTopK || (zeroSyncLayer && starveExactRefresh)) ? 1.0 : routerTopP,
                            minK: layerMinK,
                            slotLUT: slotLUT, cacheBias: activeBias, exactTopJ: activeExactTopJ,
                            blockBias: fullTopK ? 0 : (zeroSyncLayer || expertCacheBias >= 0 || isSoftRefresh ? expertBlockBias : 0),
                            blockExactJ: layerJ, maxK: layerMaxK, treeSplit: isMTP ? 0 : treeSplit,
                            trueMaxK: layerTrueMaxK, routerStats: statsRef, slotHits: hitsRef)
        let lim = c.activationTanhClampScale
        func encodeShared(accumulate: Bool) throws {
            let shW1 = (useDenseShadows && !isMTP && layerIdx >= 0) ? (shadowSharedW1[layerIdx] ?? m.sharedW1) : m.sharedW1
            let shW2 = (useDenseShadows && !isMTP && layerIdx >= 0) ? (shadowSharedW2[layerIdx] ?? m.sharedW2) : m.sharedW2
            try shW1.encode(s.ke, x: ffnIn, out: ref(sc.sharedH), rows: T)
            if !isMTP && layerIdx >= 0 {
                try encodeLoRA(s.ke, .sharedW1(layerIdx), x: ffnIn, out: ref(sc.sharedH), rows: T)
            }
            try s.ke.clampedReLU2(x: ref(sc.sharedH), out: ref(sc.sharedH), count: T * shW1.outDim, clamp: lim)
            try shW2.encode(s.ke, x: ref(sc.sharedH), out: out, rows: T, accumulate: accumulate)
            if !isMTP && layerIdx >= 0 {
                try encodeLoRA(s.ke, .sharedW2(layerIdx), x: ref(sc.sharedH), out: out, rows: T)
            }
        }
        // The sum of the routed and the shared experts has the same bits in either order. An adapter adds more terms, and
        // then the order matters.
        let sharedFirst = meanwhile != nil && activeLoRA == nil
        /// Everything that doesn't need the routed experts.
        func encodeWithoutExperts() throws {
            try meanwhile?()
            try m.down.encode(s.ke, x: shortIn, out: ref(sc.routedIn), rows: T)
            if !isMTP && layerIdx >= 0 {
                try encodeLoRA(s.ke, .moeDown(layerIdx), x: shortIn, out: ref(sc.routedIn), rows: T)
            }
            if sharedFirst { try encodeShared(accumulate: false) }
        }
        // With `meanwhile`, this waits until the router has picked the experts, so that it overlaps their reads.
        if meanwhile == nil { try encodeWithoutExperts() }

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
        // Whole blocks of a prompt take the tiles, as on 2-bit Nano. See `blockRows`.
        var mxfp4: MXFP4Weights?
        if !isMTP && T >= Self.blockRows { mxfp4 = mxfp4Tiles(for: m.experts) }
        let usesPart = fast || isOqh2 || mxfp4 != nil

        func fastExperts(n: Int, x: BufferRef, idx: BufferRef, sco: BufferRef, h: BufferRef, part: BufferRef,
                         w1: (BufferRef, BufferRef, BufferRef), w2: (BufferRef, BufferRef, BufferRef),
                         s1: (Int, Int), s2: (Int, Int)) throws {
            if n >= Self.blockRows {
                // Streamed experts are numbered by slab slot, which can exceed the number of experts.
                try s.ke.moeExpertTiles(indices: idx, scores: sco, table: moeTiles, nSlots: n * K, experts: Self.maxExpertSlots,
                                        latentDim: L, hiddenDim: I)
                try s.ke.affine2Tiles(w1: true, x: x, weight: w1.0, scales: w1.1, biases: w1.2, out: h, inDim: L, outDim: I,
                                      topK: K, limit: lim, wStride: s1.0, sStride: s1.1, table: moeTiles)
                try s.ke.affine2Tiles(w1: false, x: h, weight: w2.0, scales: w2.1, biases: w2.2, out: part, inDim: I, outDim: L,
                                      topK: K, limit: 0, wStride: s2.0, sStride: s2.1, table: moeTiles)
                return
            }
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
                         weights: Oqh2Weights, signs1: BufferRef, signs2: BufferRef,
                         skipInputHadamard: Bool = false, passIndicesToHadamard: Bool = false) throws {
            if !skipInputHadamard {
                try s.ke.oqhHadamard256(x: x, signs: signs1, out: xRot, rows: n, dim: L)
            }
            try encodeOqh2Experts(s, rows: n, xRot: xRot, idx: idx, sco: sco, h: h, part: part, weights: weights,
                                  signs2: signs2, skipOtherWaves: passIndicesToHadamard)
        }

        func experts(rows: Range<Int>, indices: MTLBuffer,
                     skipInputHadamard: Bool = false, passIndicesToHadamard: Bool = false) throws {
            let n = rows.count, r0 = rows.lowerBound
            let x = ref(sc.routedIn, floats: r0 * L), idx = ref(indices, floats: r0 * K), sco = ref(sc.moeW, floats: r0 * K)
            let h = ref(sc.moeH, floats: r0 * K * I), o = ref(sc.routedOut, floats: r0 * L)
            if isOqh2 {
                let xRot = ref(sc.routedRot, floats: r0 * L)
                let part = ref(sc.moePart, floats: r0 * K * L)
                switch m.experts {
                case .oqh2(let w1, let w2, let sgn1, let sgn2, let s1, let s2):
                    try oqh2Experts(n: n, x: x, xRot: xRot, idx: idx, sco: sco, h: h, part: part,
                                    weights: Oqh2Weights(w1: w1, w2: w2, s1: s1, s2: s2, rows: I), signs1: sgn1, signs2: sgn2,
                                    skipInputHadamard: skipInputHadamard, passIndicesToHadamard: passIndicesToHadamard)
                case .streamed(let st, let signs):
                    guard let (sgn1, sgn2) = signs else {
                        throw SafetensorsError.missingTensor("packed oqh2 layer \(st.layerIdx) segments/signs")
                    }
                    try oqh2Experts(n: n, x: x, xRot: xRot, idx: idx, sco: sco, h: h, part: part,
                                    weights: try Oqh2Weights(st, hiddenDim: I), signs1: sgn1, signs2: sgn2,
                                    skipInputHadamard: skipInputHadamard, passIndicesToHadamard: passIndicesToHadamard)
                default: break
                }
                return
            }
            if let w = mxfp4 {
                try encodeMXFP4Tiles(s, rows: n, x: x, idx: idx, sco: sco, h: h, part: ref(sc.moePart, floats: r0 * K * L), weights: w)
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
                if meanwhile != nil { try encodeWithoutExperts() }
                try experts(rows: 0..<T, indices: sc.moeIds)
            } else {
                try s.sync()
                let ids = sc.moeIds.contents().assumingMemoryBound(to: Int32.self)
                let scP = sc.moeW.contents().assumingMemoryBound(to: Float.self)
                let slots = sc.moeSlotIds.contents().assumingMemoryBound(to: Int32.self)
                let all = Array(UnsafeBufferPointer(start: ids, count: T * K))
                var scores = Array(UnsafeBufferPointer(start: scP, count: T * K))
                if !isMTP && promptExpertFloor > 0 && promptExpertFloor < K {
                    st.cache.retainAvailableExperts(ids: all, scores: &scores, topK: K,
                                                    floor: promptExpertFloor, normalize: c.normTopkProb)
                    scP.update(from: scores, count: scores.count)
                }
                if st.maxColdStagingNeeded(for: all, scores: scores) <= st.coldSlots {
                    let (mapped, jobs) = try st.planResolve(expertIds: all, scores: scores)
                    for i in 0..<mapped.count { slots[i] = mapped[i] }
                    if meanwhile != nil {
                        let io = st.streamer.loadAsync(layer: st.layerIdx, jobs: jobs, hotSlab: st.slab, coldSlab: st.sharedColdSlab)
                        do {
                            try encodeWithoutExperts()
                            if let io {
                                try s.commitAsync()
                                try io.wait()
                            }
                        } catch {
                            // Other reads may still be filling these slots, so let them finish before the slots are reused.
                            try? io?.wait()
                            st.discardLatestPromotions()
                            throw error
                        }
                    } else {
                        try st.load(jobs)
                    }
                    try experts(rows: 0..<T, indices: sc.moeSlotIds)
                } else if meanwhile != nil, let staging = promptStaging, let own = mxfp4,
                          let staged = mxfp4Tiles(in: staging.slab, layout: st.slab.layout) {
                    try encodeStagedExperts(s, st, staging, expertIds: all, scores: scores, slotCounts: [T * K],
                                            firstSlots: [sc.moeSlotIds], meanwhile: encodeWithoutExperts) { _, slots, isStaged in
                        try encodeMXFP4Tiles(s, rows: T, x: ref(sc.routedIn), idx: ref(slots), sco: ref(sc.moeW), h: ref(sc.moeH),
                                             part: ref(sc.moePart), weights: isStaged ? staged : own)
                    }
                } else if isOqh2 || mxfp4 != nil {
                    if meanwhile != nil {
                        try encodeWithoutExperts()
                        try s.commitAsync()
                    }
                    let waves = st.planResolveWaves(expertIds: all, scores: scores)
                    for (wIdx, wave) in waves.enumerated() {
                        if wIdx > 0 { try s.sync() }
                        try st.load(wave.jobs)
                        for i in 0..<wave.slots.count { slots[i] = wave.slots[i] }
                        try experts(rows: 0..<T, indices: sc.moeSlotIds, skipInputHadamard: wIdx > 0, passIndicesToHadamard: true)
                    }
                } else {
                    // The rest of a prompt, up to 31 rows: as many rows at once as have room for their experts.
                    if meanwhile != nil {
                        try encodeWithoutExperts()
                        try s.commitAsync()
                    }
                    var r = 0
                    while r < T {
                        if r > 0 { try s.sync() }
                        func part<A>(_ a: [A], _ n: Int) -> [A] { Array(a[(r * K)..<((r + n) * K)]) }
                        var n = min(8, T - r)
                        while n > 1 && st.maxColdStagingNeeded(for: part(all, n), scores: part(scores, n)) > st.coldSlots { n -= 1 }
                        let mapped = try st.resolve(expertIds: part(all, n), scores: part(scores, n))
                        for i in 0..<mapped.count { slots[r * K + i] = mapped[i] }
                        try experts(rows: r..<(r + n), indices: sc.moeSlotIds)
                        r += n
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
        try m.up.encode(s.ke, x: ref(sc.routedNormed), out: out, rows: T, accumulate: sharedFirst)
        if !isMTP && layerIdx >= 0 {
            try encodeLoRA(s.ke, .moeUp(layerIdx), x: ref(sc.routedNormed), out: out, rows: T)
        }
        if !sharedFirst { try encodeShared(accumulate: true) }
    }

    /// Collects every token whose exact logit may lie within `margin` of its row's largest one (rows <= 8).
    /// `meta` gets five blocks of 8 values: |x|, x . mu, candidate count, overflow and threshold.
    private func encodeCertifiedCandidates(_ s: GPUSession, _ ch: CertifiedVerifyHead, x: BufferRef, rows m: Int,
                                           headScales scl: BufferRef, headBiases bia: BufferRef,
                                           cand: BufferRef, meta: BufferRef, maxCands: Int, margin: Float) throws {
        let D = config.hiddenSize
        let V = ch.vocab
        let passes = max(16, options.lmHeadPasses)
        func field(_ i: Int) -> BufferRef { meta.advanced(byBytes: i * 32) }
        let (xNorm, muDot, candCount, overflow, threshold) = (field(0), field(1), field(2), field(3), field(4))
        try s.ke.lmHeadCertNorms(x: x, mu: ch.mu.map { BufferRef($0) }, xNorm: xNorm, muDot: muDot,
                                 candCount: candCount, overflow: overflow, rows: m, inDim: D, muNorm: ch.muNorm)
        let q4W = ch.weight.map { BufferRef($0) } ?? head.weight
        let q4S = ch.scales.map { BufferRef($0) } ?? scl
        let q4B = ch.biases.map { BufferRef($0) } ?? bia
        let slackScale: Float = ch.hasMean ? (0.001 * ch.muNorm) : 0.0
        let nTg = try s.ke.lmHeadCertPass1Q4SG(x: x, weight: q4W, scales: q4S, biases: q4B,
                                               errEff: BufferRef(ch.errEff), xNorm: xNorm, ubOut: BufferRef(ch.ubBuf),
                                               tgMaxLb: ref(scratch.partMax), tgBestLow: ref(scratch.partSum),
                                               tgBestIdx: ref(scratch.partIdx), rows: m, inDim: D, vocab: V,
                                               passes: passes, slackScale: slackScale, slackAbs: 1e-3)
        try s.ke.lmHeadCertPass1b(bits: ch.srcBits, x: x, weight: head.weight, scales: scl, biases: bia,
                                  tgMaxLb: ref(scratch.partMax), tgBestLow: ref(scratch.partSum),
                                  tgBestIdx: ref(scratch.partIdx), muDot: muDot, overflow: overflow,
                                  thresholdOut: threshold, rows: m, inDim: D, nTg: nTg)
        try s.ke.lmHeadCertFilter(ubOut: BufferRef(ch.ubBuf), threshold: threshold, cand: cand,
                                  candCount: candCount, overflow: overflow, rows: m, vocab: V, maxCands: maxCands,
                                  margin: margin)
    }

    /// Exact logits of every token within `margin` of the top one, for each of `rows` hidden rows. Read them back with
    /// `sampleCandidateRow`.
    func encodeSampleCandidates(_ s: GPUSession, x: BufferRef, rows: Int, margin: Float) throws {
        guard let ch = certifiedHead, case .affine(_, let scl, let bia) = head.kind else {
            throw MetalError.unsupported("sampling candidates need the certified lm_head")
        }
        let c = try ensureSampleCandidates()
        let D = config.hiddenSize, cap = SampleCandidates.perRow
        for r in stride(from: 0, to: rows, by: 8) {
            let m = min(8, rows - r)
            let xr = x.advanced(byBytes: r * D * 4)
            let ids = ref(c.ids, floats: r * cap), meta = ref(c.meta, floats: r * 8)
            // The logits are compared again on the CPU, so leave room for their rounding.
            try encodeCertifiedCandidates(s, ch, x: xr, rows: m, headScales: scl, headBiases: bia, cand: ids, meta: meta,
                                          maxCands: cap, margin: margin + 1e-3)
            try s.ke.lmHeadCertScore(bits: ch.srcBits, x: xr, weight: head.weight, scales: scl, biases: bia, cand: ids,
                                     candCount: meta.advanced(byBytes: 64), overflow: meta.advanced(byBytes: 96),
                                     logits: ref(c.logits, floats: r * cap), rows: m, inDim: D, vocab: ch.vocab, maxCands: cap)
        }
    }

    /// Nil when the row had too many candidates or unusual values, and needs its full logits.
    func sampleCandidateRow(_ r: Int) -> (ids: UnsafePointer<Int32>, logits: UnsafePointer<Float>, count: Int)? {
        guard let c = sampleCandidates else { return nil }
        let cap = SampleCandidates.perRow
        let meta = c.meta.contents().assumingMemoryBound(to: UInt32.self) + r / 8 * 64 + r % 8
        let count = Int(meta[16])
        guard meta[24] == 0, count > 0, count <= cap else { return nil }
        return (UnsafePointer(c.ids.contents().assumingMemoryBound(to: Int32.self) + r * cap),
                UnsafePointer(c.logits.contents().assumingMemoryBound(to: Float.self) + r * cap), count)
    }

    /// 5-pass zero-CPU-sync mathematically certified exact argmax (100% provably bit-exact greedy).
    private func encodeCertifiedArgmax(_ s: GPUSession, _ ch: CertifiedVerifyHead, x: BufferRef, rows m: Int,
                                       outRow: Int, headScales scl: BufferRef, headBiases bia: BufferRef) throws {
        let D = config.hiddenSize
        let V = ch.vocab
        try encodeCertifiedCandidates(s, ch, x: x, rows: m, headScales: scl, headBiases: bia, cand: BufferRef(ch.candBuf),
                                      meta: ref(ch.metaBuf), maxCands: ch.maxCands, margin: 0)
        let candCount = ref(ch.metaBuf, floats: 16)
        let overflow = ref(ch.metaBuf, floats: 24)
        let rescoreParts = 256
        try s.ke.lmHeadCertRescore(bits: ch.srcBits, x: x, weight: head.weight, scales: scl, biases: bia,
                                   cand: BufferRef(ch.candBuf), candCount: candCount, overflow: overflow,
                                   partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx),
                                   partSum: ref(scratch.partSum), rows: m, inDim: D, vocab: V,
                                   maxCands: ch.maxCands, nParts: rescoreParts)
        try s.ke.lmHeadStage2(partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx),
                              partSum: ref(scratch.partSum), outIdx: ref(scratch.outIdx, floats: outRow),
                              outProb: ref(scratch.outProb, floats: outRow), rows: m, nParts: rescoreParts,
                              computeProb: false)
    }

    /// Fused 2-stage lm_head argmax (+ top-1 prob) for `rows` hidden rows -> `outIdx/outProb[outRow...]`.
    /// 8-bit heads run up to 8 rows per weight pass (wide verify blocks); per-row math is identical for every M.
    func encodeArgmax(_ s: GPUSession, x: BufferRef, rows: Int, outRow: Int = 0, computeProb: Bool = false) throws {
        let D = config.hiddenSize
        guard case .affine(let bits, let scl, let bia) = head.kind else {
            for r in stride(from: 0, to: rows, by: 4) {
                let m = min(4, rows - r)
                let parts = try s.ke.lmHeadStage1BF16(x: x.advanced(byBytes: r * D * 4), weight: head.weight,
                                                      partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx),
                                                      partSum: ref(scratch.partSum), rows: m, inDim: D, vocab: config.vocabSize,
                                                      passes: options.lmHeadPasses, computeProb: computeProb)
                try s.ke.lmHeadStage2(partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx), partSum: ref(scratch.partSum),
                                      outIdx: ref(scratch.outIdx, floats: outRow + r), outProb: ref(scratch.outProb, floats: outRow + r),
                                      rows: m, nParts: parts, computeProb: computeProb)
            }
            return
        }
        // fast multi-row kernels: 8-bit uses 4-rows/SG in chunks of <= 4; 4-bit uses 4-rows/SG in chunks of <= 8
        let fastQ8 = fastMoEKernel && bits == 8
        let fastQ4 = fastMoEKernel && bits == 4
        let subKFastVerify = useFastVerifyHead && fastQ4 && !computeProb && D % 64 == 0 && lmHeadColEnergy != nil && D / 64 > 32
        let cert = (useCertifiedVerifyHead && !computeProb && fastMoEKernel && D % 64 == 0 && !subKFastVerify)
            ? certifiedHead.flatMap { $0.srcBits == bits ? $0 : nil } : nil
        let maxM = cert != nil ? 8 : (fastQ4 ? 8 : (fastQ8 ? 4 : (bits == 8 ? 8 : 4)))
        var r = 0
        while r < rows {
            let m = min(maxM, rows - r)
            let xr = x.advanced(byBytes: r * D * 4)
            if let ch = cert, bits == 8 || m >= 2 {
                try encodeCertifiedArgmax(s, ch, x: xr, rows: m, outRow: outRow + r, headScales: scl, headBiases: bia)
                r += m
                continue
            }
            let parts: Int
            if subKFastVerify && m >= 2, let colE = lmHeadColEnergy {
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
    func encodeDraftArgmax(_ s: GPUSession, x: BufferRef, outRow: Int, computeProb: Bool = true, diagnose: Bool = false,
                           noise: DraftNoise? = nil) throws {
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
                                       inDim: D, nCand: nc + fastHeadExtraCount, perTG: 16, computeProb: computeProb, bits: srcBits, noise: noise)
        try s.ke.lmHeadStage2(partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx), partSum: ref(scratch.partSum),
                              outIdx: ref(scratch.outIdx, floats: outRow), outProb: ref(scratch.outProb, floats: outRow),
                              rows: 1, nParts: n, computeProb: computeProb)
        if diagnose { try encodeArgmax(s, x: x, rows: 1, outRow: outRow + maxRows, computeProb: false) }
    }

    /// Single-row MTP draft top-2: writes global #1 to `outIdx[outRow]` and distinct #2 to `outIdx[outRow + 1]`.
    func encodeDraftTop2(_ s: GPUSession, x: BufferRef, outRow: Int, noise: DraftNoise? = nil) throws {
        guard useFastDraftHead, let f = fastHead, case .affine(let srcBits, let scl, let bia) = head.kind,
              srcBits == 4 || srcBits == 8 else {
            throw MetalError.unsupported("encodeDraftTop2 requires 4-bit or 8-bit head + FastDraftHead")
        }
        let D = config.hiddenSize
        let nc = try s.ke.lmHeadShortlist(bits: f.bits, x: x, weight: BufferRef(f.weight), scales: BufferRef(f.scales),
                                          biases: BufferRef(f.biases), cand: BufferRef(f.draftCand), inDim: D,
                                          vocab: f.draftVocabLimit, passes: f.passes, cands: f.cands)
        let nParts = try s.ke.lmHeadRescoreTop2(bits: srcBits, x: x, weight: head.weight, scales: scl, biases: bia,
                                                cand: BufferRef(f.draftCand), partMax: ref(scratch.partMax),
                                                partIdx: ref(scratch.partIdx), inDim: D, nCand: nc + fastHeadExtraCount, perTG: 16, noise: noise)
        try s.ke.lmHeadStage2Top2(partMax: ref(scratch.partMax), partIdx: ref(scratch.partIdx),
                                  outIdx: ref(scratch.outIdx, floats: outRow), nParts: nParts)
    }

    func readOutIdx(_ n: Int) -> [Int] {
        let p = scratch.outIdx.contents().assumingMemoryBound(to: Int32.self)
        return (0..<n).map { Int(p[$0]) }
    }

    /// Feed `T` pairs into MTP. Only compute the last draft output (`mtpOut` and `mtpPrev`) when needed.
    func encodeMTP(_ s: GPUSession, tokens: BufferRef, hidden: BufferRef, rows T: Int,
                   tokenStartPos: Int? = nil, cacheOnly: Bool = false) throws {
        guard let m = mtp else { return }
        let D = config.hiddenSize
        let sc = scratch
        try encodeEmbed(s, tokens: tokens, out: ref(sc.mtpE), rows: T)
        try encodeVisionScatter(s, target: ref(sc.mtpE), rowMapBuf: sc.mtpVisionRowMap, tokenStartPos: tokenStartPos, rows: T)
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
        try encodeMQA(s, m.mqa, x: ref(sc.mixIn), out: ref(sc.mixOut), rows: T, base: mtpPosition,
                      sharedSel: &noSel, lastRowOnly: true, cacheOnly: cacheOnly)
        if cacheOnly { return }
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
    /// Note: when `T > historyRows`, ping-pong `storeMode == 2` skipped the final speculative write,
    /// so this queues `pendingGDPReplay = (0, keep)` even when `keep == T` (replayed in registers next round!).
    func rollback(keep: Int, of T: Int) {
        guard T > 1 else { return }
        let K = config.linearConvKernelDim
        let replay = T > historyRows
        if replay {
            pendingGDPReplay = (startRow: 0, count: keep)
            pendingHistoryRow = nil
        } else if keep < T {
            pendingHistoryRow = keep - 1
            pendingGDPReplay = nil
        }
        if keep < T {
            position -= (T - keep)
            pendingConvKeep = K > 1 ? keep : nil
        } else {
            pendingConvKeep = nil
        }
        pendingConvBranchStart = 1
        pendingMQATreeCopy = nil
    }

    /// Rewind the main state after a 2-branch tree verify of `T` rows (`treeSplit > 0`), keeping `x0` + `keepDrafts`
    /// tokens from `branchStart` (`1` for branch A, `treeSplit` for branch B).
    func rollbackTree(keepDrafts k: Int, branchStart bs: Int, of T: Int, treeSplit ts: Int) {
        let savedBase = position - T
        position = savedBase + 1 + k
        let K = config.linearConvKernelDim
        pendingHistoryRow = nil
        pendingConvKeep = K > 1 ? (1 + k) : nil
        pendingConvBranchStart = bs
        if k == 0 {
            // Post-t0 state is already exact in `gdpSnap(g)`: flip active buffer for ZERO replay!
            activeGDPBuf ^= 1
            pendingGDPReplay = nil
        } else {
            pendingGDPReplay = (startRow: bs, count: k)
        }
        pendingMQATreeCopy = (bs == ts && k > 0) ? (base: savedBase, srcOff: ts, count: k) : nil
    }

    /// End of the prompt chunk that starts at `start`: whole blocks if one fits before `limit`, else what is left of this one.
    func chunkEnd(from start: Int, limit: Int, chunk: Int) -> Int {
        let block = min(chunk, Self.blockRows)
        guard start % block == 0, start + block <= limit else { return min(limit, (start / block + 1) * block) }
        return min((start / chunk + 1) * chunk, limit / block * block)
    }

    // MARK: Public compute API

    /// Run the trunk over `tokens` (appended to the current state) and return greedy argmax per row.
    public func forwardArgmax(_ tokens: [Int]) throws -> [Int] {
        invalidateLive()
        try reserveContext(rows: position + tokens.count)   // a chunk can be longer than `contextMargin`
        var out: [Int] = []
        var i = 0
        while i < tokens.count {
            let chunk = tokens[i..<chunkEnd(from: i, limit: tokens.count, chunk: chunkRows)].map { Int32($0) }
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

    /// Diagnostic forward from an empty state. For the final `T <= blockRows` prompt rows returns `embed [T, D]`,
    /// `layerN [T, S, D]` (wide-residual streams after every block), `hidden [T, D]` and the last row's FP32
    /// `logits [V]`. Earlier rows are prefilled normally. Leaves the engine reset.
    public func debugTrace(tokens: [Int]) throws -> [(name: String, values: [Float])] {
        lockEngine(); defer { generationLock.unlock() }
        guard !tokens.isEmpty else { throw MetalError.unsupported("debugTrace needs at least one token") }
        reset()
        defer { reset() }
        // Prefill everything but the final block normally; trace that one.
        let block = min(chunkRows, Self.blockRows)
        let lastStart = (tokens.count - 1) / block * block
        var i = 0
        while i < lastStart {
            let chunk = tokens[i..<chunkEnd(from: i, limit: lastStart, chunk: chunkRows)].map { Int32($0) }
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
        try encodeForward(s, rows: T, capture: false, hook: { stage, sess in
            try sess.sync()
            out.append((stage, stage == "embed" ? grab(self.scratch.h, T * D) : grab(self.scratch.streams, T * S * D)))
        })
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
        lockEngine(); defer { generationLock.unlock() }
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
        allowPartialResidentDraft = false
        reset()
        defer { reset(); allowZeroSyncResident = false; expertBlockBias = 0.0; routerMaxK = 0 }
        try reserveContext(rows: tokens.count)   // a scored block can be longer than `contextMargin`
        let D = config.hiddenSize, V = config.vocabSize
        promptExpertFloor = o.promptExpertFloor
        defer { promptExpertFloor = 0 }
        var i = 0
        while i < evalStart {
            let end = chunkEnd(from: i, limit: evalStart, chunk: chunkRows)
            writeTokens(tokens[i..<end].map(Int32.init), to: scratch.tokens)
            let s = try makeSession()
            try encodeForward(s, rows: end - i, capture: false)
            try s.end()
            position += end - i
            i = end
        }
        // Evaluate each target position in T=4 verify-sized chunks (exact match to decode block coalescing!)
        promptExpertFloor = 0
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
        lockEngine(); defer { generationLock.unlock() }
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
            let end = chunkEnd(from: i, limit: prompt.count, chunk: chunkRows)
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
        lockEngine(); defer { generationLock.unlock() }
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
        defer { reset(); allowZeroSyncResident = false; expertBlockBias = 0.0; routerMaxK = 0; useFastVerifyHead = false; useCertifiedVerifyHead = true }
        if o.fastDraftHead && mtp != nil { _ = try setFastDraftHead(true) }
        if o.certifiedVerifyHead && o.fastMoEKernel && config.vocabSize >= 4096 { _ = try setCertifiedVerifyHead(true) }
        useFastDraftHead = o.fastDraftHead && fastHead != nil
        useFastVerifyHead = o.fastVerifyHead && lmHeadColEnergy != nil
        useCertifiedVerifyHead = o.certifiedVerifyHead

        // Prefill prompt except last T tokens so state is realistic
        let preLen = max(1, prompt.count - T)
        var i = 0
        while i < preLen {
            let end = chunkEnd(from: i, limit: preLen, chunk: chunkRows)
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
        // AND compared against the single-CB total to show exact GPU compute + barrier/launch overhead).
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

        // CPU rollback cost (deferred ping-pong bookkeeping)
        position = savedPos + T
        let rb0 = DispatchTime.now().uptimeNanoseconds
        rollback(keep: max(1, T - 1), of: T)
        let rollbackMs = Double(DispatchTime.now().uptimeNanoseconds - rb0) / 1e9 * 1000.0
        position = savedPos
        activeGDPBuf = 0
        activeWideBank = 0
        pendingGDPReplay = nil
        pendingHistoryRow = nil
        pendingConvKeep = nil
        pendingConvBranchStart = 1
        pendingMQATreeCopy = nil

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
                                          rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
                } else {
                    try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: layer.attnWR.read, weight: layer.inputNorm,
                                         out: ref(sc.mixIn), rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
                }
            }
            if let g = layer.gdp {
                let C = c.gdpConvDim, OD = c.gdpOutDim, W = C + OD, KK = c.linearConvKernelDim
                try measure("03.GDP.wqkvg (40L)") { s in try g.wqkvg.encode(s.ke, x: ref(sc.mixIn), out: ref(sc.gdpQKVG), rows: T) }
                try measure("04.GDP.wdb_bf16 (40L)") { s in try g.wdb.encode(s.ke, x: ref(sc.mixIn), out: ref(sc.gdpDB), rows: T) }
                try measure("05.GDP.conv+rec+norm") { s in
                    try s.ke.gdpConv1dSiLU(convState: ref(g.convState), x: ref(sc.gdpQKVG), weight: g.conv, out: ref(sc.gdpConvOut),
                                           channels: C, seqLen: T, kernelSize: KK, xStride: W, outStride: C,
                                           flags: 2, convBackup: ref(g.convBackup), convInSave: ref(g.convInputSave))
                    let p = gdpParams(seqLen: T, store: T <= historyRows ? 1 : 2, writePreSnap: 0)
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
                                   maxForget: c.wideResidualMaxForget, precomputed: true)
                if let fwr = layer.ffnWR, let pn = layer.postNorm {
                    try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: fwr.read, weight: pn, out: ref(sc.ffnIn),
                                         rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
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
                                       retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                                       maxForget: c.wideResidualMaxForget, precomputed: true)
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
                    if rowIdx != nil { try s.ke.zeroF32(out: ref(sc.moeH), count: fastHalfMath ? ((T * K * I + 1) / 2) : (T * K * I)) }
                    try s.ke.oqh2W1Fast(x: ref(sc.routedRot), weight: w1w, rscale: w1rs, rowIdx: rowIdx,
                                        indices: ref(sc.moeIds), scores: ref(sc.moeW), out: ref(sc.moeH),
                                        inDim: L, outDim: I, packedRows: packedRows, topK: K, nTok: T, limit: lim,
                                        wStride: rec / 4, rsStride: rec / 2, idxStride: rowIdx != nil ? rec / 2 : 0,
                                        table: T > 1 ? moeTable : nil, halfMath: fastHalfMath, halfH: fastHalfMath)
                }
                try measure("12.MoE.oQh2.Had2+W2") { s in
                    try s.ke.oqhHadamard256(x: ref(sc.moeH), signs: sgn2, out: ref(sc.moeH), rows: T * K, dim: I,
                                            scores: ref(sc.moeW), halfIO: fastHalfMath)
                    try s.ke.oqh2W2Fast(h: ref(sc.moeH), weight: w2w, rscale: w2rs,
                                        indices: ref(sc.moeIds), scores: ref(sc.moeW), part: ref(sc.moePart),
                                        inDim: I, outDim: L, topK: K, nTok: T, wStride: rec / 4, rsStride: rec / 2,
                                        table: T > 1 ? moeTable : nil, halfMath: fastHalfMath, halfH: fastHalfMath)
                }
                try measure("13.MoE.wsum+up (36L)") { s in
                    try s.ke.moeWSumRMSNorm(part: ref(sc.moePart), scores: ref(sc.moeW), weight: m.expertNorm,
                                            raw: ref(sc.routedOut), out: ref(sc.routedNormed), rows: T, dim: L, topK: K, eps: eps)
                    try m.up.encode(s.ke, x: ref(sc.routedNormed), out: ref(sc.ffnOut), rows: T, accumulate: true)
                }
                try measure("02.wideRead+Write") { s in
                    try s.ke.wideWrite(streams: ref(sc.streams), update: ref(sc.ffnOut), writeLogit: fwr.write,
                                       retentionLogit: fwr.retention, rows: T, streamsCount: S, dim: D,
                                       maxForget: c.wideResidualMaxForget, precomputed: true)
                }
            }
        }
        try measure("14.finalNorm+lmHead") { s in
            try s.ke.wideReadRMS(streams: ref(sc.streams), readLogit: readout, weight: finalNorm, out: ref(sc.hidden),
                                 rows: T, streamsCount: S, dim: D, eps: eps, precomputed: true)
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
        try generateCore(prompt: prompt, scheduledImages: [], options: o, cancel: nil, emit: onEvent ?? { _ in })
    }

    /// Synchronous generation with cooperative cancellation. `isCancelled` is polled before the request starts (it may
    /// have waited behind another one), between prompt chunks and after every emitted token. A request cancelled
    /// before its first token finishes with `.cancelled` and no tokens.
    @discardableResult
    public func generateTokens(prompt: [Int], options o: GenerationOptions, isCancelled: @escaping () -> Bool,
                               onEvent: ((GenerationEvent) -> Void)? = nil) throws -> (tokens: [Int], telemetry: TelemetrySnapshot) {
        try generateCore(prompt: prompt, scheduledImages: [], options: o, cancel: isCancelled, emit: onEvent ?? { _ in })
    }

    /// Synchronous multimodal generation (text + scheduled Pixtral images).
    @discardableResult
    public func generateTokens(prompt: MultimodalPrompt, options o: GenerationOptions,
                               isCancelled: (() -> Bool)? = nil,
                               onEvent: ((GenerationEvent) -> Void)? = nil) throws -> (tokens: [Int], telemetry: TelemetrySnapshot) {
        try generateCore(prompt: prompt.tokens, scheduledImages: prompt.images, options: o,
                         cancel: isCancelled, emit: onEvent ?? { _ in })
    }

    func generateCore(prompt: [Int], scheduledImages: [ScheduledImage] = [], options o: GenerationOptions,
                      cancel: (() -> Bool)?, emit: (GenerationEvent) -> Void) throws -> (tokens: [Int], telemetry: TelemetrySnapshot) {
        lockEngine(); defer { generationLock.unlock() }
        guard !isReleased else { throw MetalError.unsupported("engine unloaded") }
        guard !prompt.isEmpty else { throw MetalError.unsupported("empty prompt") }
        try streamer?.checkNotStalled()
        if !scheduledImages.isEmpty && visionEncoder == nil { throw VisionImageError.visionUnsupported }
        measureContextRowsThatFit()
        let allocatedBefore = allocatedWithoutContext
        defer { replyBufferBytes += allocatedWithoutContext - allocatedBefore }
        defer {
            activeVisionEmbeds = nil
            activeVisionPosMap.removeAll(keepingCapacity: false)
            lastUseLock.withLock { _lastUse = ProcessInfo.processInfo.systemUptime }
        }
        if cancel?() == true {
            // Cancelled while queued behind another request: leave the live state and prefix cache alone.
            var tel = TelemetrySnapshot()
            tel.promptTokens = prompt.count
            emit(.finished(reason: .cancelled, telemetry: tel))
            return ([], tel)
        }
        let requestedPrefixStateProfile = PrefixStateProfile(o, loraKey: currentLoRAKey)
        let requestedChecksum = sessionChecksum(for: requestedPrefixStateProfile)
        let requestDiskPeriod = currentDiskPeriod()
        if let prior = livePrefixStateProfile, prior != requestedPrefixStateProfile {
            // These options change model math/routing. A token-identical prefix is not a valid state match across
            // profiles, so discard both the live GPU state and all snapshots made from it before cache lookup.
            sessionPool.removeAll()
            reset()
        }
        // A rewind snapshot can be inserted before generation finishes, even if a later step throws.
        livePrefixStateProfile = requestedPrefixStateProfile
        setPoolChecksum(requestedChecksum)
        // Low-latency scheduling: run this decode at user-interactive QoS (restored afterwards).
        let ll = o.lowLatencyScheduling
        let savedQoS = qos_class_self()
        if ll && savedQoS != QOS_CLASS_USER_INTERACTIVE { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) }
        defer { if ll && savedQoS != QOS_CLASS_USER_INTERACTIVE { pthread_set_qos_class_self_np(savedQoS, 0) } }
        gpuSecondsTotal = 0
        let streamedBytes0 = streamer?.stats.bytes ?? 0
        let streamedSec0 = streamer?.stats.seconds ?? 0
        var tel = TelemetrySnapshot()
        let expertCacheAtRequestStart = expertCacheMetrics
        tel.promptTokens = prompt.count
        tel.activeGBPerToken = config.estimateActiveBytesPerToken().totalGB
        let pureGreedy = o.temperature <= 0 && o.repetitionPenalty <= 1.0
        let streamedLayers: [StreamedExpertLayer] = layers.compactMap {
            if case .streamed(let st, _) = $0.moe?.experts { return st }
            return nil
        }
        let useSelfSpec = o.selfSpeculate && o.fastMoEKernel && (!o.selfSpeculateUseMTP || o.useMTP)
            && o.selfSpeculateDepth > 0 && o.expertCacheBias >= 0
            && !streamedLayers.isEmpty && streamedLayers.allSatisfy { $0.slab.layout.mode == "oqh2" }
        if useSelfSpec {
            if o.selfSpeculatePrefetch && o.asyncExpertOverlap, let strm = streamer, let cs = sharedColdSlab {
                if selfSpecPrefetcher == nil {
                    selfSpecPrefetcher = SelfSpecPrefetcher(streamer: strm, coldSlab: cs, numLayers: config.numHiddenLayers)
                }
                selfSpecPrefetcher?.resetStats()
            }
        }
        let roundPrefetcher: SelfSpecPrefetcher? = (useSelfSpec && o.selfSpeculatePrefetch && o.asyncExpertOverlap) ? selfSpecPrefetcher : nil
        activePrefetcher = nil
        let useSelfSpecMTP = useSelfSpec && o.selfSpeculateUseMTP && mtp != nil
        let useMTP = (o.useMTP || useSelfSpecMTP) && mtp != nil
        let usePLD = o.usePLD && maxRows > 1
        let adaptive = o.adaptiveMTP
        // Per-request kernel & routing selection; the draft head is built lazily (from the loaded lm_head) / released here.
        let exactStreamedPrefill = (o.expertCacheBias < 0 && streamer != nil)
        fastMoEKernel = o.fastMoEKernel
        lowLatency = ll
        // Streamed Turbo prefill is NVMe-bound: run exact FP32 prefill (and opening/refresh rounds) so KV/GDP state
        // and Token 0 match standard Flash bit-for-bit, switching to fastHalfMath for warm zero-sync decode.
        fastHalfMath = exactStreamedPrefill ? false : o.fastHalfMath
        asyncExpertOverlap = o.asyncExpertOverlap
        routerTopP = o.routerTopP
        routerMinK = o.routerMinK
        routerMaxK = o.routerMaxK
        expertCacheBias = o.expertCacheBias
        expertCacheExactTopJ = o.expertCacheExactTopJ
        expertBlockBias = 0.0
        expertBlockExactJ = o.expertBlockExactJ
        let reqShadowShared = useSelfSpec ? max(o.denseShadowSharedBits, o.selfSpeculateDraftShadowSharedBits) : o.denseShadowSharedBits
        let reqShadowGDP = useSelfSpec ? max(o.denseShadowGDPBits, o.selfSpeculateDraftShadowGDPBits) : o.denseShadowGDPBits
        try setDenseShadow(sharedBits: reqShadowShared, gdpBits: reqShadowGDP)
        useDenseShadows = !useSelfSpec || o.denseShadowSharedBits > 0 || o.denseShadowGDPBits > 0
        allowZeroSyncResident = false
        allowPartialResidentDraft = false
        softRefreshActive = false
        refreshLayers = []
        starveExactRefresh = false
        let debugRouterStats = ProcessInfo.processInfo.environment["MF_DEBUG_ROUTER_STATS"] == "1"
        if o.expertCacheBias < 0 {
            for l in layers { if case .streamed(let st, _) = l.moe?.experts { st.clearSlotHits() } }
        }
        var zeroSyncRounds = 0
        defer {
            if zeroSyncRounds > 0 {
                for l in layers {
                    if case .streamed(let st, _) = l.moe?.experts {
                        let hits = st.consumeSlotHits()
                        if !hits.isEmpty { st.cache.recordResidentHits(hits, rounds: zeroSyncRounds) }
                    }
                }
            }
            allowZeroSyncResident = false; allowPartialResidentDraft = false
            softRefreshActive = false
            refreshLayers = []; starveExactRefresh = false; useDenseShadows = true
            // Stop the round's prefetcher itself: `activePrefetcher` is still nil when a draft pass throws, and a worker
            // left running would keep writing into staging slots the next request reads.
            roundPrefetcher?.stopAndWait(); activePrefetcher = nil
            expertBlockBias = 0.0; routerMaxK = 0; useFastVerifyHead = false; useCertifiedVerifyHead = true; fastHalfMath = false
        }
        if !o.fastDraftHead { try setFastDraftHead(false) } else if useMTP || useSelfSpec { try setFastDraftHead(true) }
        if o.certifiedVerifyHead && o.fastMoEKernel && config.vocabSize >= 4096 { _ = try setCertifiedVerifyHead(true) }
        useCertifiedVerifyHead = o.certifiedVerifyHead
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
        // Sampling needs exact logits only for the tokens it can pick. The certified head finds those, so a sampled reply
        // can use the same drafting and single command buffer as a greedy one. A repetition penalty can lower the top
        // logit, which would break the bound.
        let sampleMargin = Sampler.logitMargin(temperature: o.temperature, minP: o.minP)
        let certifiedSampling = o.temperature > 0 && o.repetitionPenalty <= 1 && o.certifiedVerifyHead && o.fastMoEKernel
            && certifiedHead != nil && sampleMargin <= Self.maxCertifiedMargin
        let shortVerify = pureGreedy || certifiedSampling   // no full logits needed
        /// The random numbers belong to a token's position, so a reply depends on the seed and not on how it was drafted.
        func sample(_ logits: UnsafePointer<Float>, ids: UnsafePointer<Int32>? = nil, count: Int, at index: Int,
                    temperature: Float, topP: Float) -> Int {
            Sampler.sample(logits, ids: ids, count: count, temperature: temperature, topP: topP, minP: o.minP,
                           seed: o.seed, index: index)
        }
        /// Lets the draft layer guess with the random numbers of the token `offset` places ahead.
        func draftNoise(_ offset: Int) -> DraftNoise? {
            certifiedSampling ? DraftNoise(temperature: o.temperature, seed: o.seed, index: generated.count + offset) : nil
        }
        let maxCtx = contextLimit
        guard prompt.count < maxCtx else {
            throw MetalError.unsupported(maxCtx < options.maxContext
                ? "This conversation has \(prompt.count) tokens, but GPU memory only has room for \(maxCtx). Start a new chat or shorten it."
                : "prompt (\(prompt.count)) exceeds context \(maxCtx)")
        }

        var decoder = tokenizer.map { TekkenTokenizer.StreamDecoder(tokenizer: $0) }
        var think = MistralOutputParser()
        if !o.forcedOutputPrefix.isEmpty { _ = think.push(o.forcedOutputPrefix) }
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

        var emittedThink = false
        func emitToken(_ sampled: Int) -> Bool {
            let t = generated.count < testReply.count ? testReply[generated.count] : sampled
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
            if (tokenizer?.thinkStartId.map { t == $0 } ?? false) || think.inThink {
                emittedThink = true
            }
            if o.stopOnEOS && t == config.eosTokenId { finish = .eos; return false }
            if generated.count >= o.maxTokens { finish = .maxTokens; return false }
            if cancel?() == true { finish = .cancelled; return false }
            // Count tokens, not `position`: a verified batch has already moved it past the tokens emitted here one by one.
            if prompt.count + generated.count >= maxCtx { finish = .contextFull; return false }
            if o.telemetryInterval > 0 && generated.count % o.telemetryInterval == 0 {
                // live NVMe / LFRU counters (cumulative since load), not only at `.finished`
                updateStreamingTelemetry()
                emit(.telemetry(tel))
            }
            return true
        }
        func updateStreamingTelemetry() {
            if let current = expertCacheMetrics {
                tel.expertCache = current - (expertCacheAtRequestStart ?? CacheMetrics())
            } else {
                tel.expertCache = nil
            }
            if let st = streamer?.stats {
                tel.streamedBytes = st.bytes - streamedBytes0
                let dt = st.seconds - streamedSec0
                tel.streamedGBps = dt > 0 ? Double(tel.streamedBytes) / dt / 1e9 : 0
            }
        }
        func emitPiece(_ p: MistralOutputParser.Piece) {
            switch p {
            case .reasoning(let s): emittedThink = true; emit(.reasoning(s))
            case .content(let s): emit(.content(s))
            case .toolCall(let c): emit(.toolCall(c))
            case .incompleteToolCall(let name, let arguments): emit(.incompleteToolCall(name: name, arguments: arguments))
            }
        }
        func sampleLast(_ s: GPUSession, row: Int) throws {
            try head.encode(s.ke, x: ref(scratch.hidden, floats: row * D), out: ref(scratch.logits), rows: 1)
        }
        func applyRecentPenalty(_ logits: UnsafeMutablePointer<Float>, extra: ArraySlice<Int> = [],
                                penalty: Float, window: Int) {
            guard penalty > 1.0, window > 0 else { return }
            let total = prompt.count + generated.count + extra.count
            let start = max(0, total - window)
            var seen = Set<Int>()
            seen.reserveCapacity(min(window, 256))
            let V = config.vocabSize
            @inline(__always) func penalize(_ id: Int) {
                if id >= 0 && id < V && seen.insert(id).inserted {
                    let v = logits[id]
                    if v.isFinite { logits[id] = v > 0 ? v / penalty : v * penalty }
                }
            }
            if start < prompt.count {
                for idx in start..<prompt.count { penalize(prompt[idx]) }
            }
            let genStart = max(0, start - prompt.count)
            if genStart < generated.count {
                for idx in genStart..<generated.count { penalize(generated[idx]) }
            }
            let exStart = max(0, start - prompt.count - generated.count)
            if exStart < extra.count {
                for idx in (extra.startIndex + exStart)..<extra.endIndex { penalize(extra[idx]) }
            }
        }
        func firstLoopTriggerIndex(in candidates: [Int]) -> Int? {
            guard o.loopBreaker, !candidates.isEmpty else { return nil }
            let keepTail = min(generated.count, max(LoopDetector.window, ReasoningLoopDetector.window))
            var buf = Array(generated.suffix(keepTail))
            buf.reserveCapacity(keepTail + candidates.count)
            for (j, tok) in candidates.enumerated() {
                buf.append(tok)
                if LoopDetector.detect(buf) != nil || isReasoningLoop(buf, count: generated.count + j + 1) { return j }
            }
            return nil
        }
        /// Whether the reasoning goes round the same few drafts. `tail` ends at token `count` of the reply.
        func isReasoningLoop(_ tail: [Int], count: Int) -> Bool {
            guard think.inThink, count % ReasoningLoopDetector.stride == 0, tail.count >= ReasoningLoopDetector.window,
                  let tk = tokenizer, let close = tk.thinkEndId else { return false }
            // Only this block's own reasoning counts, not the answer or an earlier block.
            let recent = tail.suffix(ReasoningLoopDetector.window)
            guard !recent.contains(where: { $0 == close || $0 == tk.thinkStartId }) else { return false }
            return ReasoningLoopDetector.detect(recent) { tk.tokenBytes($0).contains { (48...57).contains($0) } }
        }

        // MTP bookkeeping: after every target pass the committed (hidden_j, next_j) pairs are fed to the MTP
        // layer lazily, as the first work of the *next* command buffer (draft or verify), so feeding never costs
        // its own commit. `mtpTokens` holds the pending tokens; their hidden rows stay in `scratch.hidden`.
        var pendingFeedRows = 0
        var pendingFeedStartPos: Int? = nil
        func encodePendingFeed(_ s: GPUSession, cacheOnly: Bool = false) throws {
            guard pendingFeedRows > 0 else { return }
            try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden),
                          rows: pendingFeedRows, tokenStartPos: pendingFeedStartPos, cacheOnly: cacheOnly)
            mtpPosition += pendingFeedRows
            pendingFeedRows = 0
            pendingFeedStartPos = nil
        }

        // ---- prefix cache: resume from the live state / a pool snapshot (or reset), then prefill only the suffix
        let t0 = now()
        let mediaSpans = scheduledImages.map(\.span)
        tel.imageCount = scheduledImages.count
        var cacheNs: UInt64 = 0
        var resume = 0
        var resumedSnapshot: SessionSnapshot? = nil
        var promptAnchorSnapshot: SessionSnapshot? = nil
        if o.usePrefixCache && prompt.count > 1 {
            let tc = now()
            (resume, tel.prefixCacheSource, resumedSnapshot) = try resumeFromCache(
                prompt, mediaSpans: mediaSpans, profile: requestedPrefixStateProfile, owner: o.sessionOwner,
                diskPeriod: requestDiskPeriod, requireMTP: useMTP)
            cacheNs += now() - tc
        } else {
            reset()
        }
        tel.cachedPrefixTokens = resume
        try trimContext(for: prompt.count)
        invalidateLive()   // the state now diverges from any recorded token sequence until generation completes
        liveDiskPeriod = requestDiskPeriod
        liveOwner = o.sessionOwner

        // The draft layer's entry for a row depends on the token after it. State kept at the end of a prompt chunk may be
        // resumed by a prompt with another token there, so it leaves the last row unfed.
        var fedRows = 0   // rows of the last feed. Their hidden states are still in `scratch.hidden`.
        func takeBackLastFeed() {
            guard useMTP, fedRows > 0, mtpPosition == position else { return }
            let hidden = scratch.hidden.contents()
            if fedRows > 1 { memmove(hidden, hidden + (fedRows - 1) * D * 4, D * 4) }
            fedRows = 1
            mtpPosition -= 1
        }

        /// End a cancelled request. The state holds exactly `prompt[..<i]`. Keep it live so resending this prompt continues
        /// from here.
        func stopReading(at i: Int) -> (tokens: [Int], telemetry: TelemetrySnapshot) {
            precondition(i == position, "cancelled prefill at \(i) != position \(position)")
            tel.prefillSeconds = Double(now() - t0) / 1e9
            tel.prefixCacheSeconds = Double(cacheNs) / 1e9
            tel.gpuSeconds = gpuSecondsTotal
            updateStreamingTelemetry()
            tel.gpuAllocatedBytes = context.device.currentAllocatedSize
            takeBackLastFeed()
            liveTokens = Array(prompt[..<i])
            liveMediaSpans = mediaSpans.filter { $0.position < i }
            liveMTPAligned = useMTP
            liveContainsThink = false
            liveIsDraft = o.draft.map { i > $0.start } ?? false
            sessionPool.setLiveTokens(i)
            emit(.finished(reason: .cancelled, telemetry: tel))
            return ([], tel)
        }

        // Encode only images whose tokens are not already fully covered by the cached KV/GDP prefix.
        let neededStart = useMTP ? min(resume, mtpPosition + 1) : resume
        let unread = scheduledImages.filter { $0.span.position + $0.span.count > neededStart }
        if !unread.isEmpty, let venc = visionEncoder {
            let bytes = unread.filter { !venc.isCached($0.image) }.map { venc.workingBytes(tokens: $0.tokenPositions.count) }.max()
            let parked = try parkContext(toFree: bytes ?? 0, tokens: Array(prompt[..<resume]),
                                         mediaSpans: mediaSpans.filter { $0.position < resume }, mtpAligned: useMTP)
            var flatEmbeds: [Float] = []
            var posMap: [Int: Int] = [:]
            var nextRow = 0
            var stopped = false
            for si in unread {
                guard cancel?() != true, let enc = try venc.encode(image: si.image, isCancelled: { cancel?() == true }) else {
                    stopped = true
                    break
                }
                guard enc.tokenCount == si.tokenPositions.count else {
                    throw VisionImageError.invalidData("vision token count mismatch (\(enc.tokenCount) vs \(si.tokenPositions.count))")
                }
                tel.visionEncodeSeconds += enc.encodeSeconds
                flatEmbeds.append(contentsOf: enc.embeddings)
                for p in si.tokenPositions {
                    posMap[p] = nextRow
                    nextRow += 1
                }
            }
            if let parked {
                try restoreSnapshot(parked)
                invalidateLive()
            }
            if stopped { return stopReading(at: resume) }
            activeVisionEmbeds = try context.makeBuffer(array: flatEmbeds, label: "vision.activeEmbeds")
            activeVisionPosMap = posMap
        }
        // Size the caches for this prompt once instead of growing step by step while reading it.
        try reserveContext(rows: prompt.count + contextMargin)

        if useMTP && position > mtpPosition {
            // Feed the resumed state's pending (hidden_j, token_{j+1}) MTP pairs: the next tokens come from this prompt,
            // exactly as a cold prefill feeds them.
            let n = position - mtpPosition
            writeTokens(prompt[(mtpPosition + 1)...position].map { Int32($0) }, to: scratch.mtpTokens)
            let s = try session()
            try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden),
                          rows: n, tokenStartPos: mtpPosition + 1, cacheOnly: true)
            try finishSession(s)
            mtpPosition += n
            fedRows = n
        }

        // ---- prefill (whole blocks in chunks of up to `chunkRows`, while keeping the rewind snapshot aligned at 8-token
        // granularity so Retry / edited history re-prefills at most 8 tokens)
        var first = 0
        var lastFeedRows = 0
        let prefillStep = fastMoEKernel ? chunkRows : min(8, chunkRows)
        let lastStart = (prompt.count - 1) / 8 * 8
        // Where to keep the conversation before a draft. A block ends there, so the stop doesn't change how the prompt is read.
        let historyEnd = o.draft.flatMap { $0.keepsHistory && o.usePrefixCache ? ($0.start - 1) / Self.blockRows * Self.blockRows : nil } ?? 0
        // Build sorted unique sparse interior checkpoint targets (never straddling an image span).
        var checkpointTargets: [Int] = []
        if o.usePrefixCache {
            var cpSet = Set<Int>()
            for cp in o.checkpointPositions {
                if cp > resume && cp < lastStart && cp < prompt.count,
                   !mediaSpans.contains(where: { $0.position < cp && cp < $0.position + $0.count }) {
                    cpSet.insert(cp)
                }
            }
            for cp in options.checkpointMilestones {
                if cp > resume && cp < lastStart && cp < prompt.count,
                   !mediaSpans.contains(where: { $0.position < cp && cp < $0.position + $0.count }) {
                    cpSet.insert(cp)
                }
            }
            if o.inferBranchCheckpoint, mediaSpans.isEmpty, o.draft == nil, o.sessionOwner == nil,
               let cp = sessionPool.branchCheckpoint(for: prompt, after: resume, before: lastStart, scheduled: cpSet) {
                cpSet.insert(cp)
            }
            checkpointTargets = cpSet.sorted()
        }
        var cpIdx = 0
        var i = resume
        let cacheBeforePrefill = expertCacheMetrics
        promptExpertFloor = o.promptExpertFloor
        defer { promptExpertFloor = 0 }
        emit(.promptProgress(processed: resume, total: prompt.count))
        /// Undo a chunk that was stopped halfway.
        func restore(_ states: [(MTLBuffer, Data)]) {
            for (buffer, data) in states { data.withUnsafeBytes { _ = memcpy(buffer.contents(), $0.baseAddress!, data.count) } }
        }
        while i < prompt.count {
            let prefixMedia = mediaSpans.filter { $0.position < i }
            if cancel?() == true { return stopReading(at: i) }
            let rewindMatches = sessionPool.rewindTokens.map {
                prompt.starts(with: $0) && $0.count == i && (sessionPool.rewindMediaSpans ?? []) == prefixMedia
            } ?? false
            if o.usePrefixCache && i == lastStart && i > 0 {
                if i > resume || !rewindMatches {
                    // Rewind point: Retry / Stop + resend of this prompt re-prefills only the final chunk.
                    let tc = now()
                    let fed = mtpPosition
                    takeBackLastFeed()
                    let snap = try captureSnapshot(kind: .rewind, tokens: Array(prompt[..<i]),
                                                   mediaSpans: prefixMedia, mtpAligned: useMTP)
                    mtpPosition = fed   // for this prompt the entry is right
                    keepInPool(snap)
                    promptAnchorSnapshot = snap
                    cacheNs += now() - tc
                } else {
                    promptAnchorSnapshot = sessionPool.rewindSnapshot(matching: prompt[..<i], mediaSpans: prefixMedia)
                        ?? resumedSnapshot
                }
            }
            if i == historyEnd, i > 0, resumedSnapshot?.tokens.count != i || resumedSnapshot?.kind != .session {
                let tc = now()
                let fed = mtpPosition
                takeBackLastFeed()
                let snap = try captureSnapshot(kind: .session, tokens: Array(prompt[..<i]),
                                               mediaSpans: prefixMedia, mtpAligned: useMTP)
                mtpPosition = fed
                keepInPool(snap)
                saveToDisk(snap, checksum: requestedChecksum)
                cacheNs += now() - tc
            }
            var limit = o.usePrefixCache && i < lastStart ? lastStart : prompt.count
            if i < historyEnd { limit = min(limit, historyEnd) }
            while cpIdx < checkpointTargets.count && checkpointTargets[cpIdx] <= i { cpIdx += 1 }
            if o.usePrefixCache && cpIdx < checkpointTargets.count { limit = min(limit, checkpointTargets[cpIdx]) }
            var end = chunkEnd(from: i, limit: limit, chunk: prefillStep)
            var isCheckpointEnd = o.usePrefixCache && cpIdx < checkpointTargets.count && end == checkpointTargets[cpIdx]
            var alreadyRead = false
            // Two chunks at once, unless a snapshot is due between them.
            if let other = pairScratch, canPairPromptChunks, end < prompt.count, end % Self.blockRows == 0, end - i > Self.blockRows,
               !isCheckpointEnd, end != historyEnd, !(o.usePrefixCache && end == lastStart) {
                var nextLimit = o.usePrefixCache && end < lastStart ? lastStart : prompt.count
                if end < historyEnd { nextLimit = min(nextLimit, historyEnd) }
                if o.usePrefixCache && cpIdx < checkpointTargets.count { nextLimit = min(nextLimit, checkpointTargets[cpIdx]) }
                let half = end, nextEnd = chunkEnd(from: half, limit: nextLimit, chunk: prefillStep)
                if nextEnd - half >= Self.blockRows {
                    let states = try recurrentStates()
                    writeTokens(prompt[i..<half].map { Int32($0) }, to: scratch.tokens)
                    writeTokens(prompt[half..<nextEnd].map { Int32($0) }, to: other.tokens)
                    let s = try session()
                    do {
                        try encodePromptPair(s, with: other, rows: (half - i, nextEnd - half), start: i, goOn: { done in
                            if done > 0 {
                                emit(.promptProgress(processed: i + (nextEnd - i) * done / self.layers.count, total: prompt.count))
                            }
                            return cancel?() != true
                        })
                    } catch is PromptInterrupted {
                        try finishSession(s)
                        restore(states)
                        return stopReading(at: i)
                    }
                    if useMTP {
                        writeTokens(prompt[(i + 1)...half].map { Int32($0) }, to: scratch.mtpTokens)
                        try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden),
                                      rows: half - i, tokenStartPos: i + 1, cacheOnly: true)
                    }
                    try finishSession(s)
                    position += half - i
                    if useMTP { mtpPosition += half - i; fedRows = half - i }
                    // From here on this is the second chunk, as if the trunk had just read it.
                    pairScratch = scratch
                    scratch = other
                    i = half
                    end = nextEnd
                    isCheckpointEnd = o.usePrefixCache && cpIdx < checkpointTargets.count && end == checkpointTargets[cpIdx]
                    alreadyRead = true
                }
            }
            let chunk = prompt[i..<end].map { Int32($0) }
            let isLast = end == prompt.count
            if !alreadyRead { writeTokens(chunk, to: scratch.tokens) }
            // A long chunk of streamed experts can take many seconds, so it reports progress and can be stopped halfway.
            let slow = streamer != nil && chunk.count > Self.blockRows && !alreadyRead
            let states = slow ? try recurrentStates() : []
            let s = try session()
            if !alreadyRead { do {
                try encodeForward(s, rows: chunk.count, capture: false, tokenStartPos: i, goOn: { done in
                    guard slow else { return true }
                    if done > 0 { emit(.promptProgress(processed: i + chunk.count * done / self.layers.count, total: prompt.count)) }
                    return cancel?() != true
                })
            } catch is PromptInterrupted {
                try finishSession(s)
                restore(states)
                return stopReading(at: i)
            } }
            if isLast {
                if pureGreedy { try encodeArgmax(s, x: ref(scratch.hidden, floats: (chunk.count - 1) * D), rows: 1) }
                else { try sampleLast(s, row: chunk.count - 1) }
            } else if useMTP {
                let mtpRows = isCheckpointEnd ? chunk.count - 1 : chunk.count
                if mtpRows > 0 {
                    writeTokens(prompt[(i + 1)...(i + mtpRows)].map { Int32($0) }, to: scratch.mtpTokens)
                    try encodeMTP(s, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden),
                                  rows: mtpRows, tokenStartPos: i + 1, cacheOnly: true)
                }
            }
            try finishSession(s)
            position += chunk.count
            if !isLast && useMTP {
                mtpPosition += isCheckpointEnd ? chunk.count - 1 : chunk.count
                fedRows = isCheckpointEnd ? 1 : chunk.count
            }
            if isCheckpointEnd {
                // Capture sparse interior checkpoint before feeding `prompt[end]` into MTP row `end - 1`,
                // so a later prompt sharing `prompt[..<end]` with a different `prompt[end]` stays bit-exact.
                if useMTP && chunk.count > 1 {
                    let hPtr = scratch.hidden.contents()
                    memmove(hPtr, hPtr.advanced(by: (chunk.count - 1) * D * 4), D * 4)
                }
                if o.draft.map({ end <= $0.start }) ?? true {
                    let tc = now()
                    let cp = try captureSnapshot(kind: .checkpoint, tokens: Array(prompt[..<end]),
                                                 mediaSpans: mediaSpans.filter { $0.position < end }, mtpAligned: useMTP)
                    keepInPool(cp)
                    saveToDisk(cp, checksum: requestedChecksum)
                    cacheNs += now() - tc
                }
                if useMTP {
                    writeTokens([Int32(prompt[end])], to: scratch.mtpTokens)
                    let ms = try session()
                    try encodeMTP(ms, tokens: ref(scratch.mtpTokens), hidden: ref(scratch.hidden),
                                  rows: 1, tokenStartPos: end, cacheOnly: true)
                    try finishSession(ms)
                    mtpPosition += 1
                }
                cpIdx += 1
            }
            if isLast {
                if pureGreedy {
                    first = Int(outIdxP[0])
                } else {
                    let lp = scratch.logits.contents().assumingMemoryBound(to: Float.self)
                    if o.repetitionPenalty > 1.0 {
                        applyRecentPenalty(lp, penalty: o.repetitionPenalty, window: o.repetitionWindow)
                    }
                    first = sample(lp, count: config.vocabSize, at: 0, temperature: o.temperature, topP: o.topP)
                }
                if useMTP {
                    var nexts = Array(prompt[(i + 1)..<end]).map { Int32($0) }
                    nexts.append(Int32(first))
                    writeTokens(nexts, to: scratch.mtpTokens)
                    pendingFeedRows = chunk.count
                    pendingFeedStartPos = i + 1
                    lastFeedRows = chunk.count
                }
            }
            i = end
            if !isLast { emit(.promptProgress(processed: i, total: prompt.count)) }
        }
        tel.prefillSeconds = Double(now() - t0) / 1e9
        tel.prefixCacheSeconds = Double(cacheNs) / 1e9
        emit(.promptProcessed(tokens: prompt.count, seconds: tel.prefillSeconds))
        let cacheAfterPrefill = expertCacheMetrics
        let prefillHits = (cacheAfterPrefill?.hits ?? 0) - (cacheBeforePrefill?.hits ?? 0)
        let prefillMisses = (cacheAfterPrefill?.misses ?? 0) - (cacheBeforePrefill?.misses ?? 0)
        let prefillTotal = prefillHits + prefillMisses
        // Run 1 opening NVMe sync warm-up verify round whenever prefill was cold (< 78% hit rate), including
        // cold suffixes after a prefix cache hit (new topic/turn).
        let needWarmOpening = (o.expertCacheBias < 0)
            && prefillTotal > 0 && prefillHits * 100 < prefillTotal * 78

        // ---- decode
        let t1 = now()
        var next = first
        var running = emitToken(next)
        let drafter = usePLD ? SeamAwareNgramDrafter(history: prompt) : nil
        var pld = PLDController()
        var consecStalls = 0, cooldownRem = 0, cooldownLen = 1
        var lastP1: Float = 1
        // Large resident models start with two main drafts and one alternate in a single command buffer.
        // Sampled replies keep the plain chain, which was about 7% faster on Nano with shared sampler noise.
        let confidenceChain = o.confidenceMTP && adaptive && useMTP && streamedLayers.isEmpty
            && pureGreedy && useFastDraftHead && o.fastMoEKernel && !diagnose && !o.treeMTP
            && o.mtpDepthOverride == nil && maxRows >= 5 && o.acceptMargin == 0
            && o.minContinueProb == 0.1 && o.minFirstProb == 0.08
        let autoResidentTree = !confidenceChain && streamedLayers.isEmpty && config.numHiddenLayers >= 16 && o.autoResidentTreeMTP
            && !o.treeMTP && o.fastMoEKernel && pureGreedy && !diagnose && useFastDraftHead && fastHead != nil
            && o.minContinueProb <= 0.25 && o.minFirstProb <= 0.15
        let effectiveTreeMTP = o.treeMTP || autoResidentTree
        let adaptTree = autoResidentTree && adaptive && o.mtpDepthOverride == nil
            && o.treeMTPBranchB == 1 && maxRows >= 6
        var treeDepth = ResidentTreeDepth()
        let defaultDepth = confidenceChain ? 4 : (autoResidentTree ? 2 : (mtp?.depth ?? 3))
        let mtpDepth = max(1, min(o.mtpDepthOverride ?? defaultDepth, maxRows - 1))
        // On resident models (zero NVMe cost per draft row), checking per-step confidence at low default thresholds
        // rarely stops early while adding `depth` synchronous GPU-CPU barriers per round. Fuse the full chain/tree +
        // verify into 1 single command buffer instead (100% mathematically bit-exact; high explicit thresholds stay adaptive).
        let fuseResidentLowThresh = streamedLayers.isEmpty && o.fastMoEKernel && shortVerify && !diagnose
            && mtpDepth <= 7 && o.minContinueProb <= 0.25 && o.minFirstProb <= 0.15
        let effectiveAdaptive = adaptive && !fuseResidentLowThresh && !effectiveTreeMTP
        let maxFullLogitsDrafts = max(0, min(maxRows, Self.verifyLogitsMaxRows) - 1)
        var committed: [Int] = []   // decode tokens written into the KV / recurrent state; all of them were delivered
        var loopEscapeRemaining = 0
        var loopConsecutiveBreaks = 0
        var tokensSinceLastLoop = 0
        var loopBannedTokens: Set<Int> = []
        var forceThinkClose = false
        var nextRefreshLayers: Set<Int> = []
        var starveRetryPending = false
        var lastLayerRefresh: [Int: Int] = [:]
        var lastStarveRetryPos = -1

        let deepLayerStart = config.numHiddenLayers / 3
        let finalEdgeStart = config.numHiddenLayers - 5
        func firstStarvedDraftCut(rawK: Int, branchStart: Int, basePos: Int) -> (cut: Int, layers: Set<Int>, retryPos: Int)? {
            guard allowZeroSyncResident && rawK >= 1 && zeroSyncRanMask != 0 else { return nil }
            let rp = scratch.routerStats.contents().assumingMemoryBound(to: UInt32.self)
            for j in 1...rawK {
                let r = branchStart + j - 1
                guard r < 8 else { break }
                let tokenPos = basePos + j
                if tokenPos == lastStarveRetryPos { continue }
                var severeCount = 0
                var minMass: Double = 1.0
                var cands: [(Int, Double)] = []
                for l in layers {
                    let li = l.spec.index
                    guard li >= deepLayerStart && li < 64, (zeroSyncRanMask & (UInt64(1) << UInt64(li))) != 0 else { continue }
                    let base = li * 192 + r * 24
                    let mass = Double(rp[base]) / 65535.0
                    let rcnt = rp[base + 1]
                    let ms0 = Double(rp[base + 4]) / 65535.0
                    let t2m = rp[base + 7]
                    if mass < minMass { minMass = mass }
                    let isFinalEdge = li >= finalEdgeStart
                    let edgeStarved = isFinalEdge && (t2m & 1) != 0 && ms0 >= 0.20 && mass < 0.34
                    let severe = (mass < 0.28) || (rcnt <= 1) || ((t2m & 1) != 0 && ms0 >= 0.30 && mass < 0.42) || edgeStarved
                    if severe { severeCount += edgeStarved ? 2 : 1 }
                    if severe || mass < 0.42 { cands.append((li, mass)) }
                }
                if severeCount >= 4 || (severeCount >= 3 && minMass < 0.14) {
                    cands.sort { $0.1 < $1.1 }
                    return (j - 1, Set(cands.prefix(12).map(\.0)), tokenPos)
                }
            }
            return nil
        }

        // A chat that is nearly full leaves less room than `maxTokens`. The answer gets its share of that too.
        let reasoningLimit = o.reasoningLimit.map { min($0, maxCtx - prompt.count - (o.maxTokens - $0)) }

        while running {
            let budget = o.maxTokens - generated.count
            let ctxRoom = maxCtx - position - 2
            var drafts: [Int] = []
            var usedPLD = false, usedMTP = false, usedSelfSpec = false
            var needSelfSpecRestore = false

            if o.loopBreaker && !forceThinkClose && isReasoningLoop(generated, count: generated.count) {
                // Different words came between the drafts and the next draft was the same, so a nudge won't help.
                tel.loopBreaks += 1
                forceThinkClose = true
            } else if o.loopBreaker && loopEscapeRemaining == 0 && !forceThinkClose, let hit = LoopDetector.detect(generated) {
                tel.loopBreaks += 1
                loopConsecutiveBreaks += 1
                tokensSinceLastLoop = 0
                loopBannedTokens = [hit.nextToken]
                if think.inThink && loopConsecutiveBreaks >= 3, tokenizer?.thinkEndId != nil {
                    forceThinkClose = true
                } else {
                    loopEscapeRemaining = min(max(hit.period, 8), 24)
                }
            }
            if think.inThink, tokenizer?.thinkEndId != nil,
               o.reasoningStop?.isRequested == true || reasoningLimit.map({ generated.count >= $0 }) == true {
                forceThinkClose = true
            }
            let escaping = loopEscapeRemaining > 0 || forceThinkClose
            let useFullLogits = !shortVerify || escaping

            // Precompute zero-sync verify flags so non-adaptive MTP can fuse Draft + Verify into 1 single GPU command buffer!
            let refreshDue = o.expertCacheRefreshEvery > 0 && tel.verifyRounds > 0
                && (tel.verifyRounds % o.expertCacheRefreshEvery == 0)
            let warmOpening = needWarmOpening && tel.verifyRounds < 1
            promptExpertFloor = warmOpening ? o.promptExpertFloor : 0
            softRefreshActive = refreshDue
            allowZeroSyncResident = (o.expertCacheBias < 0) && !refreshDue && !warmOpening
            refreshLayers = allowZeroSyncResident ? nextRefreshLayers : []
            let isStarveRetry = allowZeroSyncResident && starveRetryPending && !refreshLayers.isEmpty
            starveExactRefresh = isStarveRetry
            nextRefreshLayers.removeAll(keepingCapacity: true)
            starveRetryPending = false
            fastHalfMath = (exactStreamedPrefill && (warmOpening || refreshDue || isStarveRetry)) ? false : o.fastHalfMath
            expertBlockBias = o.expertBlockBias

            var fusedSession: GPUSession? = nil
            var fusedSteps = 0
            var treeSplit = 0
            var treeBranchA = 0
            var treeBranchB = 0
            let draftCap = shortVerify ? (maxRows - 1) : maxFullLogitsDrafts

            if !escaping && !isStarveRetry && (useMTP || usePLD || useSelfSpec) && draftCap > 0 {
                // A. zero-cost seam-aware prompt lookup
                if let provide = testDraftProvider, usePLD {
                    let limit = min(draftCap, budget, ctxRoom)
                    if limit > 0 { drafts = Array(provide(generated.count, limit).prefix(limit)); usedPLD = !drafts.isEmpty }
                } else if let d = drafter {
                    let limit = min(draftCap, budget, ctxRoom)
                    if limit > 0, let p = d.propose(anchor: next, count: limit) {
                        drafts = Array(p.tokens.prefix(pld.cap(for: p, limit: limit, mtpAvailable: useMTP || useSelfSpec)))
                        usedPLD = !drafts.isEmpty
                        if drafts.count > 7 { tel.wideCopyRounds += 1 }
                    }
                }
                // A2. Resident-Expert Self-Speculation: draft in RAM with zero-sync resident Turbo (0 MB SSD reads),
                // then restore exact GDP state (or zero-copy discard in single-shot mode!) and run one batched 100% exact FP32 Flash verify pass!
                if drafts.isEmpty, useSelfSpec {
                    let specLimit = min(o.selfSpeculateDepth, draftCap, max(0, budget - 1), ctxRoom)
                    if specLimit > 0 && streamedLayers.allSatisfy({ $0.warmFraction >= 0.55 }) {
                        let tDraft0 = now()
                        let isSingleShotDraft = useSelfSpecMTP ? (o.selfSpeculateMinDrafts == 1 || specLimit == 1) : (specLimit == 1)
                        let savedPos = position
                        let savedActiveGDPBuf = activeGDPBuf
                        let savedActiveWideBank = activeWideBank
                        var committedMTP = mtpPosition
                        let savedAllowZeroSync = allowZeroSyncResident
                        let savedPartialDraft = allowPartialResidentDraft
                        let savedCacheBias = expertCacheBias
                        let savedFastHalf = fastHalfMath
                        let savedRouterTopP = routerTopP
                        let savedRouterMinK = routerMinK
                        let savedRouterMaxK = routerMaxK
                        let savedBlockBias = expertBlockBias
                        let savedFastVerifyHead = useFastVerifyHead
                        let savedPromptFloor = promptExpertFloor
                        let savedSoftRefresh = softRefreshActive
                        let savedRefreshLayers = refreshLayers
                        let savedStarveExact = starveExactRefresh
                        let savedUseDenseShadows = useDenseShadows
                        defer {
                            allowZeroSyncResident = savedAllowZeroSync
                            allowPartialResidentDraft = savedPartialDraft
                            expertCacheBias = savedCacheBias
                            fastHalfMath = savedFastHalf
                            routerTopP = savedRouterTopP
                            routerMinK = savedRouterMinK
                            routerMaxK = savedRouterMaxK
                            expertBlockBias = savedBlockBias
                            useFastVerifyHead = savedFastVerifyHead
                            promptExpertFloor = savedPromptFloor
                            softRefreshActive = savedSoftRefresh
                            refreshLayers = savedRefreshLayers
                            starveExactRefresh = savedStarveExact
                            useDenseShadows = savedUseDenseShadows
                            if !isSingleShotDraft {
                                activeGDPBuf = savedActiveGDPBuf
                                activeWideBank = savedActiveWideBank
                                pendingGDPReplay = nil
                                pendingHistoryRow = nil
                                pendingConvKeep = nil
                                pendingConvBranchStart = 1
                                pendingMQATreeCopy = nil
                            }
                            pendingFeedRows = 0
                            pendingFeedStartPos = nil
                            lastFeedRows = 0
                            position = savedPos
                            mtpPosition = committedMTP
                            tel.selfSpecDraftSeconds += Double(now() - tDraft0) / 1e9
                        }

                        allowZeroSyncResident = true
                        allowPartialResidentDraft = true
                        expertCacheBias = -1.0
                        fastHalfMath = true
                        routerTopP = o.selfSpeculateDraftTopP
                        routerMinK = 4
                        routerMaxK = o.selfSpeculateDraftMaxK > 0 ? o.selfSpeculateDraftMaxK : 5
                        expertBlockBias = useSelfSpecMTP ? o.selfSpeculateDraftBlockBias : 0.0
                        useFastVerifyHead = o.selfSpeculateDraftFastHead && lmHeadColEnergy != nil
                        promptExpertFloor = 0
                        softRefreshActive = false
                        refreshLayers = []
                        starveExactRefresh = false
                        useDenseShadows = (shadowSharedBits > 0 || shadowGDPBits > 0)
                        roundPrefetcher?.beginRound()
                        try testSelfSpecDraftFault?()

                        let pfMaxRank = max(1, min(config.numExpertsPerTok, o.selfSpeculatePrefetchMaxRank))
                        func enqueueDraftMisses(rows: [Int], layerRange: ClosedRange<Int>? = nil, highPriority: Bool = false) {
                            guard let pf = roundPrefetcher, zeroSyncRanMask != 0, !rows.isEmpty else { return }
                            let rp = scratch.routerStats.contents().assumingMemoryBound(to: UInt32.self)
                            var buf: [Int] = []
                            buf.reserveCapacity(16)
                            for l in layers {
                                let li = l.spec.index
                                if let lr = layerRange, !lr.contains(li) { continue }
                                guard li < 64, (zeroSyncRanMask & (UInt64(1) << UInt64(li))) != 0 else { continue }
                                buf.removeAll(keepingCapacity: true)
                                for r in rows where r >= 0 && r < 8 {
                                    let mBase = li * 192 + r * 24 + 8
                                    let rankCap = (r <= 1) ? config.numExpertsPerTok : pfMaxRank
                                    for j in 0..<16 {
                                        let v = rp[mBase + j]
                                        if v == 0xFFFF_FFFF { break }
                                        let rank = Int(v >> 24)
                                        if rank < rankCap { buf.append(Int(v & 0x00FF_FFFF)) }
                                    }
                                }
                                if !buf.isEmpty { pf.enqueue(layer: li, experts: buf, highPriority: highPriority) }
                            }
                        }
                        // Mid-draft streaming prefetch checkpoints: flush GPU at 4 evenly spaced MoE milestones
                        // (e.g. L=7, 17, 29, 41 on 52L Flash) so 100%-guaranteed row-0 misses stream continuously
                        // from ~10 ms across the entire ~90 ms Turbo draft pass with zero wasted reads!
                        let nL = config.numHiddenLayers
                        let pfCheckpoints: [(layer: Int, prevEnd: Int)] = {
                            guard roundPrefetcher != nil && nL >= 24 else { return [] }
                            let moeIds = streamedLayers.map(\.layerIdx).sorted()
                            let m = moeIds.count
                            guard m >= 12 else { return [(nL / 5, 0), (nL / 2, nL / 5 + 1)] }
                            let rawCuts = [
                                moeIds[m / 10],
                                moeIds[(m * 32) / 100],
                                moeIds[(m * 57) / 100],
                                moeIds[(m * 81) / 100],
                            ]
                            var cps: [(Int, Int)] = []
                            var prev = 0
                            for cut in rawCuts where cut >= prev {
                                cps.append((cut, prev))
                                prev = cut + 1
                            }
                            return cps
                        }()
                        func makeMidDraftHook(highPriority: Bool) -> ((String, GPUSession) throws -> Void)? {
                            guard !pfCheckpoints.isEmpty else { return nil }
                            return { stage, sess in
                                guard stage.hasPrefix("layer"), let li = Int(stage.dropFirst(5)) else { return }
                                for cp in pfCheckpoints where cp.layer == li {
                                    try sess.sync()
                                    enqueueDraftMisses(rows: [0], layerRange: cp.prevEnd...li, highPriority: highPriority)
                                    break
                                }
                            }
                        }

                        let needProb = o.selfSpeculateMinProb > 0
                        let needMass = o.selfSpeculateMinMass > 0
                        func isDraftRowStarved(_ r: Int) -> Bool {
                            guard needMass && r < 8 && zeroSyncRanMask != 0 else { return false }
                            let rp = scratch.routerStats.contents().assumingMemoryBound(to: UInt32.self)
                            var sumMass = 0.0, cnt = 0, severe = 0
                            for l in layers {
                                let li = l.spec.index
                                guard li >= deepLayerStart && li < 64, (zeroSyncRanMask & (UInt64(1) << UInt64(li))) != 0 else { continue }
                                let base = li * 192 + r * 24
                                let mass = Double(rp[base]) / 65535.0
                                let rcnt = rp[base + 1]
                                let ms0 = Double(rp[base + 4]) / 65535.0
                                let t2m = rp[base + 7]
                                sumMass += mass; cnt += 1
                                if mass < 0.28 || rcnt <= 1 || ((t2m & 1) != 0 && ms0 >= 0.30 && mass < 0.42) { severe += 1 }
                            }
                            if cnt == 0 { return false }
                            return (sumMass / Double(cnt)) < Double(o.selfSpeculateMinMass) || severe >= 4
                        }

                        var cur = next
                        var didSave = false
                        if useSelfSpecMTP {
                            // 3-Tier Hierarchical Drafting: MTP -> Resident-Only 52L Turbo (1-CB fused in RAM!) -> Exact 422B Flash!
                            let canDraftTreeBase: Bool = {
                                guard useFastDraftHead && fastHead != nil else { return false }
                                if case .affine(let b, _, _) = head.kind, b == 4 { return true }
                                return false
                            }()
                            while drafts.count < specLimit {
                                let isFirstDraftRound = drafts.isEmpty
                                let remaining = specLimit - drafts.count
                                let canInnerMTP = remaining >= 2 && (position + 8 < maxCtx)
                                let sD = try session()
                                if !didSave {
                                    if !isSingleShotDraft {
                                        try ensureSelfSpecBuffers()
                                        try encodePendingReplay(sD)
                                        try encodeSelfSpecSave(sD)
                                        needSelfSpecRestore = true
                                    }
                                    if pendingFeedRows > 0 { lastFeedRows = pendingFeedRows }
                                    try encodePendingFeed(sD)
                                    committedMTP = mtpPosition
                                    didSave = true
                                } else if canInnerMTP {
                                    if pendingFeedRows > 0 { lastFeedRows = pendingFeedRows }
                                    try encodePendingFeed(sD)
                                }
                                let innerBaseMTP = mtpPosition
                                var innerT = 1
                                var innerTreeSplit = 0
                                var innerBA = 0, innerBB = 0
                                writeTokens([Int32(cur)], to: scratch.tokens)
                                if canInnerMTP {
                                    let feedRow = max(0, lastFeedRows - 1)
                                    let maxBA = min(remaining - 1, 5, maxCtx - position - 3)
                                    if canDraftTreeBase && maxBA >= 2 {
                                        innerBA = maxBA
                                        innerBB = 1
                                        try encodeDraftTop2(sD, x: ref(scratch.mtpOut, floats: feedRow * D), outRow: maxRows)
                                        try sD.ke.copyU32(src: ref(scratch.outIdx, floats: maxRows), dst: ref(scratch.outIdx), count: 1)
                                        var stp = 1
                                        while stp < innerBA {
                                            try encodeMTP(sD, tokens: ref(scratch.outIdx, floats: stp - 1), hidden: ref(scratch.mtpPrev), rows: 1)
                                            mtpPosition += 1
                                            try encodeDraftArgmax(sD, x: ref(scratch.mtpOut), outRow: stp, computeProb: false, diagnose: false)
                                            stp += 1
                                        }
                                        mtpPosition = innerBaseMTP
                                        try sD.ke.copyU32(src: ref(scratch.outIdx, floats: maxRows + 1), dst: ref(scratch.outIdx, floats: innerBA), count: 1)
                                        innerTreeSplit = 1 + innerBA
                                        let nD = innerBA + innerBB
                                        try sD.ke.copyU32(src: ref(scratch.outIdx), dst: ref(scratch.tokens, floats: 1), count: nD)
                                        innerT = 1 + nD
                                    } else {
                                        innerBA = max(1, min(remaining - 1, 5, maxCtx - position - 2))
                                        try encodeDraftArgmax(sD, x: ref(scratch.mtpOut, floats: feedRow * D), outRow: 0, computeProb: false, diagnose: false)
                                        var stp = 1
                                        while stp < innerBA {
                                            try encodeMTP(sD, tokens: ref(scratch.outIdx, floats: stp - 1), hidden: ref(scratch.mtpPrev), rows: 1)
                                            mtpPosition += 1
                                            try encodeDraftArgmax(sD, x: ref(scratch.mtpOut), outRow: stp, computeProb: false, diagnose: false)
                                            stp += 1
                                        }
                                        mtpPosition = innerBaseMTP
                                        try sD.ke.copyU32(src: ref(scratch.outIdx), dst: ref(scratch.tokens, floats: 1), count: innerBA)
                                        innerT = 1 + innerBA
                                    }
                                }
                                try encodeForward(sD, rows: innerT, capture: !isSingleShotDraft && innerT > 1,
                                                  treeSplit: innerTreeSplit, discardGDPState: isSingleShotDraft,
                                                  hook: makeMidDraftHook(highPriority: isFirstDraftRound))
                                if innerT == 1 && useFastDraftHead && fastHead != nil {
                                    try encodeDraftArgmax(sD, x: ref(scratch.hidden), outRow: 0, computeProb: needProb, diagnose: false)
                                } else {
                                    try encodeArgmax(sD, x: ref(scratch.hidden), rows: innerT, computeProb: needProb)
                                }
                                try finishSession(sD, draft: true)
                                position += innerT

                                let tokP = scratch.tokens.contents().assumingMemoryBound(to: Int32.self)
                                var innerAcc: [Int] = []
                                var innerRows: [Int] = [0]
                                let innerNext: Int
                                var innerBranchStart = 1
                                if innerT == 1 {
                                    innerNext = Int(outIdxP[0])
                                } else if innerTreeSplit > 0 {
                                    let y0 = Int(outIdxP[0])
                                    if y0 == Int(tokP[1]) {
                                        var rk = 1
                                        while rk < innerBA && tokP[1 + rk] == outIdxP[rk] { rk += 1 }
                                        for j in 0..<rk { innerAcc.append(Int(tokP[1 + j])); innerRows.append(1 + j) }
                                        innerNext = Int(outIdxP[rk])
                                        if !isSingleShotDraft { rollbackTree(keepDrafts: rk, branchStart: 1, of: innerT, treeSplit: innerTreeSplit) }
                                    } else if innerBB > 0 && y0 == Int(tokP[innerTreeSplit]) {
                                        innerAcc.append(Int(tokP[innerTreeSplit]))
                                        innerRows.append(innerTreeSplit)
                                        innerNext = Int(outIdxP[innerTreeSplit])
                                        if !isSingleShotDraft {
                                            let hp = scratch.hidden.contents()
                                            _ = memcpy(hp + D * 4, hp + innerTreeSplit * D * 4, D * 4)
                                            rollbackTree(keepDrafts: 1, branchStart: innerTreeSplit, of: innerT, treeSplit: innerTreeSplit)
                                        }
                                        innerBranchStart = innerTreeSplit
                                    } else {
                                        innerNext = y0
                                        if !isSingleShotDraft { rollbackTree(keepDrafts: 0, branchStart: 1, of: innerT, treeSplit: innerTreeSplit) }
                                    }
                                } else {
                                    var rk = 0
                                    while rk < innerBA && tokP[1 + rk] == outIdxP[rk] { rk += 1 }
                                    for j in 0..<rk { innerAcc.append(Int(tokP[1 + j])); innerRows.append(1 + j) }
                                    innerNext = Int(outIdxP[rk])
                                    if !isSingleShotDraft { rollback(keep: rk + 1, of: innerT) }
                                }

                                // Candidate sequence produced by this RAM Turbo round: innerAcc + [innerNext]
                                // Row `innerRows[j]` predicted token `produced[j]`.
                                let produced = innerAcc + [innerNext]
                                var stopEarly = false
                                var hitEOS = false
                                var addedHere = 0
                                for (j, tok) in produced.enumerated() {
                                    guard drafts.count < specLimit else { break }
                                    let r = innerRows[j]
                                    if (needMass && isDraftRowStarved(r)) || (needProb && outProbP[r] < o.selfSpeculateMinProb) {
                                        tel.selfSpecEarlyStops += 1
                                        stopEarly = true
                                        break
                                    }
                                    drafts.append(tok)
                                    addedHere += 1
                                    if o.stopOnEOS && tok == config.eosTokenId { hitEOS = true; break }
                                }
                                // Immediately feed Turbo's predicted missing experts to background NVMe prefetcher
                                // (guaranteed row-0 misses at high priority ahead of speculative rows 1..k!)
                                // so NVMe runs concurrently with the next RAM draft round AND with Exact Verify!
                                let rowsToPF = Array(innerRows.prefix(min(innerRows.count, addedHere + 1)))
                                if rowsToPF.contains(0) {
                                    enqueueDraftMisses(rows: [0], highPriority: isFirstDraftRound)
                                }
                                let specRows = rowsToPF.filter { $0 != 0 }
                                if !specRows.isEmpty {
                                    enqueueDraftMisses(rows: specRows, highPriority: false)
                                }
                                let hitMinDrafts = o.selfSpeculateMinDrafts > 0 && drafts.count >= o.selfSpeculateMinDrafts
                                if isSingleShotDraft || stopEarly || hitEOS || hitMinDrafts || drafts.count >= specLimit { break }
                                // Queue inner Turbo MTP feed for the next RAM draft round
                                let keepN = innerAcc.count + 1
                                var feed = [Int32](repeating: 0, count: keepN)
                                for j in 0..<innerAcc.count { feed[j] = Int32(innerAcc[j]) }
                                feed[innerAcc.count] = Int32(innerNext)
                                writeTokens(feed, to: scratch.mtpTokens)
                                pendingFeedRows = keepN
                                pendingFeedStartPos = nil
                                lastFeedRows = keepN
                                _ = innerBranchStart
                                cur = innerNext
                            }
                        } else {
                            // 2-Tier Drafting: single-token T=1 Resident-Only 52L Turbo -> Exact 422B Flash
                            for _ in 0..<specLimit {
                                let isFirstDraftRound = drafts.isEmpty
                                writeTokens([Int32(cur)], to: scratch.tokens)
                                let sD = try session()
                                if !didSave {
                                    if !isSingleShotDraft {
                                        try ensureSelfSpecBuffers()
                                        try encodePendingReplay(sD)
                                        try encodeSelfSpecSave(sD)
                                        needSelfSpecRestore = true
                                    }
                                    if useMTP { try encodePendingFeed(sD) }
                                    committedMTP = mtpPosition
                                    didSave = true
                                }
                                try encodeForward(sD, rows: 1, capture: false, discardGDPState: isSingleShotDraft,
                                                  hook: makeMidDraftHook(highPriority: isFirstDraftRound))
                                if useFastDraftHead && fastHead != nil {
                                    try encodeDraftArgmax(sD, x: ref(scratch.hidden), outRow: 0, computeProb: needProb, diagnose: false)
                                } else {
                                    try encodeArgmax(sD, x: ref(scratch.hidden), rows: 1, outRow: 0, computeProb: needProb)
                                }
                                try finishSession(sD, draft: true)
                                position += 1
                                enqueueDraftMisses(rows: [0], highPriority: isFirstDraftRound)
                                let tok = Int(outIdxP[0])
                                if (needMass && isDraftRowStarved(0)) || (needProb && outProbP[0] < o.selfSpeculateMinProb) {
                                    tel.selfSpecEarlyStops += 1
                                    break
                                }
                                drafts.append(tok)
                                cur = tok
                                if o.stopOnEOS && tok == config.eosTokenId { break }
                            }
                        }
                        usedSelfSpec = !drafts.isEmpty
                        if let pf = roundPrefetcher {
                            pf.finishDrafting()
                            activePrefetcher = pf
                        }
                    }
                }
                // B. MTP draft chain or 2-branch Eagle-2 tree (fast draft head; confidence-gated early stop or 1-CB fused draft+verify)
                if drafts.isEmpty, useMTP && !useSelfSpec {
                    // The cold opening streams every selected expert for each draft,
                    // even rejected ones. Check one proposal before resident decoding.
                    let openingCap = warmOpening && o.promptExpertFloor >= config.numExpertsPerTok ? 1 : mtpDepth
                    let extend = adaptTree && treeDepth.canExtend(remaining: budget, contextRoom: ctxRoom)
                    let depth = min(extend ? 4 : openingCap, draftCap, budget, ctxRoom)
                    if effectiveAdaptive && cooldownRem > 0 {
                        cooldownRem -= 1
                        tel.cooldownSkips += 1
                    } else if depth > 0 {
                        usedMTP = true
                        let committedMTP: Int
                        let bBMax = max(1, min(2, o.treeMTPBranchB))
                        let canTree: Bool = {
                            guard shortVerify && effectiveTreeMTP && !effectiveAdaptive && !diagnose && useFastDraftHead && fastHead != nil else { return false }
                            // Both branches occupy KV rows until the losing one is rolled back, and rows of one batch.
                            let rows = 1 + min(depth, 7 - bBMax) + min(bBMax, budget, ctxRoom)
                            guard position + rows <= maxCtx, rows <= maxRows else { return false }
                            if case .affine(let b, _, _) = head.kind, b == 4 || b == 8 { return min(depth, 7 - bBMax) >= 2 && min(bBMax, budget, ctxRoom) >= 1 }
                            return false
                        }()
                        let canFuseForward = streamedLayers.isEmpty || (allowZeroSyncResident && refreshLayers.isEmpty)
                        let fuseDV = shortVerify && !effectiveAdaptive && !diagnose && canFuseForward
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
                            try encodeDraftTop2(s, x: ref(scratch.mtpOut, floats: (lastFeedRows - 1) * D), outRow: maxRows, noise: draftNoise(0))
                            try s.ke.copyU32(src: ref(scratch.outIdx, floats: maxRows), dst: ref(scratch.outIdx), count: 1)
                            var steps = 1
                            while steps < bA {
                                try encodeMTP(s, tokens: ref(scratch.outIdx, floats: steps - 1), hidden: ref(scratch.mtpPrev), rows: 1)
                                mtpPosition += 1
                                try encodeDraftArgmax(s, x: ref(scratch.mtpOut), outRow: steps, computeProb: false, diagnose: false, noise: draftNoise(steps))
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
                                try encodeDraftArgmax(s, x: ref(scratch.mtpOut), outRow: bA + bSteps, computeProb: false, diagnose: false,
                                                          noise: draftNoise(bSteps))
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
                        let probe = confidenceChain && depth >= 2
                        try encodeDraftArgmax(s, x: ref(scratch.mtpOut, floats: (lastFeedRows - 1) * D), outRow: 0, computeProb: effectiveAdaptive || probe, diagnose: diagnose,
                                              noise: effectiveAdaptive ? nil : draftNoise(0))
                        var steps = 1
                        if !effectiveAdaptive {
                            // Normally the whole chain is fused. In confidence mode, read back two scores once
                            // before committing the expensive target rows. Extra drafts run in the verify buffer.
                            var limit = depth
                            var finished = false
                            while steps < limit {
                                try encodeMTP(s, tokens: ref(scratch.outIdx, floats: steps - 1), hidden: ref(scratch.mtpPrev), rows: 1)
                                mtpPosition += 1
                                try encodeDraftArgmax(s, x: ref(scratch.mtpOut), outRow: steps, computeProb: probe && steps == 1, diagnose: diagnose, noise: draftNoise(steps))
                                steps += 1
                                if probe && steps == 2 {
                                    try finishSession(s, draft: true)
                                    limit = min(depth, ConfidenceDraft.depth(first: outProbP[0], second: outProbP[1]))
                                    if limit < depth { tel.mtpEarlyStops += 1 }
                                    if limit == 0 { tel.mtpZeroDraftRounds += 1 }
                                    if limit <= steps {
                                        steps = limit
                                        finished = true
                                        break
                                    }
                                    s = try session()
                                }
                            }
                            if !finished && fuseDV {
                                // Zero-sync 1-CB fused Draft + Verify: copy drafted token IDs directly into scratch.tokens[1...steps] on GPU!
                                try s.ke.copyU32(src: ref(scratch.outIdx), dst: ref(scratch.tokens, floats: 1), count: steps)
                                fusedSession = s
                                fusedSteps = steps
                            } else if !finished {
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
                if needSelfSpecRestore {
                    try encodeSelfSpecRestore(s)
                    needSelfSpecRestore = false
                }
                // A prompt lookup supplied the proposals. Keep MTP's cache current for the next round,
                // which will feed the accepted rows before reading another draft.
                try encodePendingFeed(s, cacheOnly: usedPLD)
            }
            var verifyBuf = scratch.logits
            if !useFullLogits {
                try encodeForward(s, rows: T, capture: T > 1, treeSplit: treeSplit)
                if pureGreedy { try encodeArgmax(s, x: ref(scratch.hidden), rows: T) }
                else { try encodeSampleCandidates(s, x: ref(scratch.hidden), rows: T, margin: sampleMargin) }
                let nDrafts = fusedSession != nil ? fusedSteps : drafts.count
                if pureGreedy && !usedPLD && treeSplit == 0 && o.acceptMargin > 0 && nDrafts > 0, case .affine(let bits, let scl, let bia) = head.kind, bits == 4 {
                    // Exact 4-bit logit evaluation of neural MTP drafted tokens (`scratch.tokens[1..<T]`) for near-tie verification.
                    // Never applied to PLD n-gram copy drafts (prevents accepting repetition loops!).
                    try s.ke.lmHeadScoreTokensQ4(x: ref(scratch.hidden), weight: head.weight, scales: scl, biases: bia,
                                                 tokenIds: ref(scratch.tokens, floats: 1), outLogits: ref(scratch.draftLogits),
                                                 rows: nDrafts, inDim: D)
                }
            } else if forceThinkClose {
                try encodeForward(s, rows: 1, capture: false)
            } else if T == 1 {
                try encodeForward(s, rows: 1, capture: false)
                try sampleLast(s, row: 0)
            } else {
                verifyBuf = try ensureVerifyLogits(rows: T)
                try encodeForward(s, rows: T, capture: true)
                try head.encode(s.ke, x: ref(scratch.hidden), out: ref(verifyBuf), rows: T)
            }
            try finishSession(s, draft: false)
            if let pf = activePrefetcher {
                pf.stopAndWait()
                activePrefetcher = nil
            }
            if allowZeroSyncResident { zeroSyncRounds += 1 }
            if fusedSession != nil {
                let tokP = scratch.tokens.contents().assumingMemoryBound(to: Int32.self)
                for j in 0..<fusedSteps { drafts.append(Int(tokP[1 + j])) }
            }
            position += T
            tel.verifyRounds += 1
            rowsHist[min(T, 32)] += 1
            rowsGPU[min(T, 32)] += s.gpuSeconds
            var k = 0
            var committedBranchStart = 1
            var starveRetryLayers: Set<Int> = []
            let roundBasePos = position - T
            let newNext: Int
            var acceptedDrafts: [Int] = []
            if !pureGreedy && !escaping {
                // Sample the token after each row in turn, for as long as the samples follow a drafted branch. Rows off
                // that path would have followed another token. The checks below then treat samples like greedy tokens.
                func sampleRow(_ r: Int, after path: ArraySlice<Int>) throws -> Int {
                    let index = generated.count + path.count
                    if !useFullLogits, let c = sampleCandidateRow(r) {
                        return sample(c.logits, ids: c.ids, count: c.count, at: index, temperature: o.temperature, topP: o.topP)
                    }
                    var lp = verifyBuf.contents().assumingMemoryBound(to: Float.self) + r * config.vocabSize
                    if !useFullLogits {
                        let fs = try session()
                        try sampleLast(fs, row: r)
                        try finishSession(fs, draft: false)
                        lp = scratch.logits.contents().assumingMemoryBound(to: Float.self)
                    }
                    applyRecentPenalty(lp, extra: path, penalty: o.repetitionPenalty, window: o.repetitionWindow)
                    return sample(lp, count: config.vocabSize, at: index, temperature: o.temperature, topP: o.topP)
                }
                var token = try sampleRow(0, after: [])
                outIdxP[0] = Int32(token)
                var branch = treeSplit > 0 ? drafts[..<treeBranchA] : drafts[...]
                var firstRow = 1
                if treeSplit > 0 && token != drafts[0] {
                    branch = drafts[treeBranchA...]
                    firstRow = treeSplit
                }
                for (j, draft) in branch.enumerated() {
                    guard token == draft else { break }
                    token = try sampleRow(firstRow + j, after: branch.prefix(j + 1))
                    outIdxP[firstRow + j] = Int32(token)
                }
            }
            if !escaping {
                if treeSplit > 0 {
                    // 2-branch Eagle-2 tree verification (100% strict greedy):
                    // Branch A: drafts[0..<treeBranchA] at block rows 1..<treeSplit
                    // Branch B: drafts[treeBranchA..<treeBranchA+treeBranchB] at block rows treeSplit..<T
                    let y0 = Int(outIdxP[0])
                    if y0 == drafts[0] {
                        var rawK = 1
                        while rawK < treeBranchA && Int32(drafts[rawK]) == outIdxP[rawK] { rawK += 1 }
                        let rawAccepted = Array(drafts[0..<rawK])
                        let loopCut = firstLoopTriggerIndex(in: rawAccepted)
                        let starveCut = firstStarvedDraftCut(rawK: rawK, branchStart: 1, basePos: roundBasePos)
                        if let sc = starveCut, loopCut == nil || sc.cut < loopCut! {
                            k = sc.cut
                            acceptedDrafts = Array(rawAccepted.prefix(sc.cut))
                            newNext = rawAccepted[sc.cut]
                            starveRetryLayers = sc.layers
                            lastStarveRetryPos = sc.retryPos
                        } else if let cut = loopCut {
                            k = cut
                            acceptedDrafts = Array(rawAccepted.prefix(cut))
                            newNext = rawAccepted[cut]
                        } else {
                            k = rawK
                            acceptedDrafts = rawAccepted
                            newNext = Int(outIdxP[rawK])
                        }
                        rollbackTree(keepDrafts: k, branchStart: 1, of: T, treeSplit: treeSplit)
                    } else if treeBranchB > 0 && y0 == drafts[treeBranchA] {
                        // Branch B rescue!
                        var rawK = 1
                        while rawK < treeBranchB && Int32(drafts[treeBranchA + rawK]) == outIdxP[treeSplit + rawK - 1] { rawK += 1 }
                        let rawAccepted = Array(drafts[treeBranchA..<(treeBranchA + rawK)])
                        let loopCut = firstLoopTriggerIndex(in: rawAccepted)
                        let starveCut = firstStarvedDraftCut(rawK: rawK, branchStart: treeSplit, basePos: roundBasePos)
                        if let sc = starveCut, loopCut == nil || sc.cut < loopCut! {
                            k = sc.cut
                            acceptedDrafts = Array(rawAccepted.prefix(sc.cut))
                            newNext = rawAccepted[sc.cut]
                            starveRetryLayers = sc.layers
                            lastStarveRetryPos = sc.retryPos
                        } else if let cut = loopCut {
                            k = cut
                            acceptedDrafts = Array(rawAccepted.prefix(cut))
                            newNext = rawAccepted[cut]
                        } else {
                            k = rawK
                            acceptedDrafts = rawAccepted
                            newNext = Int(outIdxP[treeSplit + rawK - 1])
                        }
                        // Compact Branch B hidden rows into contiguous scratch.hidden[1..k] for next round's encodePendingFeed!
                        if k > 0 {
                            let hp = scratch.hidden.contents()
                            _ = memcpy(hp + D * 4, hp + treeSplit * D * 4, k * D * 4)
                        }
                        rollbackTree(keepDrafts: k, branchStart: treeSplit, of: T, treeSplit: treeSplit)
                        committedBranchStart = treeSplit
                    } else {
                        k = 0
                        newNext = y0
                        rollbackTree(keepDrafts: 0, branchStart: 1, of: T, treeSplit: treeSplit)
                    }
                } else {
                    let dLogP = scratch.draftLogits.contents().assumingMemoryBound(to: Float.self)
                    let allowMargin = pureGreedy && !usedPLD && o.acceptMargin > 0
                    var rawK = 0
                    while rawK < drafts.count && (Int32(drafts[rawK]) == outIdxP[rawK]
                        || (allowMargin && rawK < 2 && dLogP[rawK] >= outProbP[rawK] - o.acceptMargin)) {
                        rawK += 1
                    }
                    let rawAccepted = Array(drafts.prefix(rawK))
                    let loopCut = firstLoopTriggerIndex(in: rawAccepted)
                    let starveCut = firstStarvedDraftCut(rawK: rawK, branchStart: 1, basePos: roundBasePos)
                    if let sc = starveCut, loopCut == nil || sc.cut < loopCut! {
                        k = sc.cut
                        acceptedDrafts = Array(rawAccepted.prefix(sc.cut))
                        newNext = rawAccepted[sc.cut]
                        starveRetryLayers = sc.layers
                        lastStarveRetryPos = sc.retryPos
                    } else if let cut = loopCut {
                        k = cut
                        acceptedDrafts = Array(rawAccepted.prefix(cut))
                        newNext = rawAccepted[cut]
                    } else {
                        k = rawK
                        acceptedDrafts = rawAccepted
                        newNext = Int(outIdxP[rawK])
                    }
                    rollback(keep: k + 1, of: T)
                }
            } else if forceThinkClose, let closeID = tokenizer?.thinkEndId {
                newNext = closeID
                forceThinkClose = false
                loopEscapeRemaining = 0
                loopConsecutiveBreaks = 0
                loopBannedTokens.removeAll()
            } else {
                let lp = scratch.logits.contents().assumingMemoryBound(to: Float.self)
                applyRecentPenalty(lp, penalty: max(o.repetitionPenalty, 1.35), window: max(o.repetitionWindow, 256))
                for b in loopBannedTokens where b >= 0 && b < config.vocabSize { lp[b] = -Float.infinity }
                let escTemp: Float = loopConsecutiveBreaks >= 2 ? max(o.temperature, 0.7) : o.temperature
                let escTopP: Float = loopConsecutiveBreaks >= 2 ? min(o.topP, 0.9) : o.topP
                newNext = sample(lp, count: config.vocabSize, at: generated.count, temperature: escTemp, topP: escTopP)
                loopBannedTokens.removeAll()
                loopEscapeRemaining = max(0, loopEscapeRemaining - 1)
            }
            if adaptTree { treeDepth.record(mainDrafts: treeBranchA, accepted: k) }
            if usedPLD {
                tel.pldRounds += 1; tel.pldDrafted += drafts.count; tel.pldAccepted += k
                pld.update(drafted: drafts.count, accepted: k)
            } else if usedSelfSpec {
                tel.selfSpecRounds += 1; tel.selfSpecDrafted += drafts.count; tel.selfSpecAccepted += k
                pld.streak = 0
            } else if usedMTP {
                tel.mtpRounds += 1
                tel.mtpDrafted += (treeSplit > 0 ? treeBranchA : drafts.count)
                tel.mtpAccepted += k
                pld.streak = 0
                // high-entropy stall: rejected *and* low-confidence first draft, three rounds in a row
                if effectiveAdaptive && k == 0 && lastP1 < 0.5 {
                    consecStalls += 1
                    if consecStalls >= 3 { cooldownRem = cooldownLen; cooldownLen = min(cooldownLen * 2, 4); consecStalls = 0 }
                } else if k > 0 {
                    consecStalls = 0; cooldownLen = 1
                }
            }
            if allowZeroSyncResident {
                // Zero-extra-sync selective starvation check over this round's committed rows (<= 8 rows).
                // If a speculative row suffered severe phase-transition starvation, it was already rolled back above
                // and `starveRetryLayers` schedules immediate selective async soft-refresh on that exact token.
                // Otherwise, only wake NVMe if >= 4 layers (or a catastrophic < 15% layer) starved simultaneously,
                // keeping warm steady-state decode 1-CB fused with ~0 SSD reads!
                for li in refreshLayers { lastLayerRefresh[li] = tel.verifyRounds }
                var committedRows = [0]
                if k > 0 {
                    for j in 0..<k {
                        let r = committedBranchStart + j
                        if r < 8 { committedRows.append(r) }
                    }
                }
                let rp = scratch.routerStats.contents().assumingMemoryBound(to: UInt32.self)
                var sumMass: Double = 0, globalMinMass: Double = 1.0
                var layerCnt = 0, starvedCnt = 0
                var eligibleSevere: [(Int, Double)] = []
                var worst: [(Int, Double, UInt32, Int32, Double)] = []
                for l in layers {
                    let li = l.spec.index
                    guard li >= deepLayerStart && li < 64, (zeroSyncRanMask & (UInt64(1) << UInt64(li))) != 0 else { continue }
                    var minMass: Double = 1.0
                    var minCnt: UInt32 = UInt32(config.numExpertsPerTok)
                    var top1MissMaxS0: Double = 0.0
                    var wMe0: Int32 = -1
                    var wMs0: Double = 0.0
                    for r in committedRows {
                        let base = li * 192 + r * 24
                        let mass = Double(rp[base]) / 65535.0
                        let rcnt = rp[base + 1]
                        let me0 = Int32(bitPattern: rp[base + 3])
                        let ms0 = Double(rp[base + 4]) / 65535.0
                        let t2m = rp[base + 7]
                        if mass < minMass { minMass = mass; wMe0 = me0; wMs0 = ms0 }
                        if rcnt < minCnt { minCnt = rcnt }
                        if (t2m & 1) != 0 && ms0 > top1MissMaxS0 { top1MissMaxS0 = ms0 }
                    }
                    sumMass += minMass
                    if minMass < globalMinMass { globalMinMass = minMass }
                    layerCnt += 1
                    let severe = (minMass < 0.28) || (minCnt <= 1) || (top1MissMaxS0 >= 0.30 && minMass < 0.42)
                    if severe {
                        starvedCnt += 1
                        if tel.verifyRounds - (lastLayerRefresh[li] ?? -100) >= 6 {
                            eligibleSevere.append((li, minMass))
                        }
                    }
                    if debugRouterStats { worst.append((li, minMass, minCnt, wMe0, wMs0)) }
                }
                if !starveRetryLayers.isEmpty {
                    nextRefreshLayers = starveRetryLayers
                    starveRetryPending = true
                } else if eligibleSevere.count >= 4 {
                    eligibleSevere.sort { $0.1 < $1.1 }
                    nextRefreshLayers = Set(eligibleSevere.prefix(8).map(\.0))
                }
                if debugRouterStats {
                    worst.sort { $0.1 < $1.1 }
                    let wStr = worst.prefix(5).map { String(format: "L%d:%.2f(c=%u,m=%d/%.2f)", $0.0, $0.1, $0.2, $0.3, $0.4) }.joined(separator: " ")
                    let tokStr = tokenizer?.decode([next] + acceptedDrafts + [newNext]) ?? ""
                    fputs(String(format: "[RSTATS] r=%d T=%d k=%d ref=%d->%d%@ tok=%@ meanMin=%.2f min=%.2f starved=%d/%d | %@\n",
                                 tel.verifyRounds, T, k, refreshLayers.count, nextRefreshLayers.count,
                                 starveRetryLayers.isEmpty ? "" : "(RETRY)",
                                 tokStr.replacingOccurrences(of: "\n", with: "\\n"),
                                 layerCnt > 0 ? sumMass / Double(layerCnt) : 0, globalMinMass, starvedCnt, layerCnt, wStr), stderr)
                }
            }
            if let d = drafter { d.extend([next] + acceptedDrafts) }
            if useMTP {
                // queue the (hidden_j, next_j) pairs of the kept rows for the MTP layer (exact committed tokens!)
                var feed = [Int32](repeating: 0, count: k + 1)
                for j in 0..<k { feed[j] = Int32(acceptedDrafts[j]) }
                feed[k] = Int32(newNext)
                writeTokens(feed, to: scratch.mtpTokens)
                pendingFeedRows = k + 1
                pendingFeedStartPos = nil
                lastFeedRows = k + 1
            }
            var delivered = 0
            while running && delivered < k {
                running = emitToken(acceptedDrafts[delivered])
                delivered += 1
            }
            if running { running = emitToken(newNext) }
            if delivered < k {
                // The reply ended inside the accepted drafts. Take the rest back out of the state, or it would be kept and
                // saved as part of a conversation nobody has seen. Nothing ran since the rollback above, which only noted
                // what the next command buffer has to do, so it can be redone with fewer rows.
                position = roundBasePos + T
                if treeSplit > 0 && !useFullLogits {
                    rollbackTree(keepDrafts: delivered, branchStart: committedBranchStart, of: T, treeSplit: treeSplit)
                } else {
                    rollback(keep: delivered + 1, of: T)
                }
            }
            committed.append(next)
            committed += acceptedDrafts.prefix(delivered)
            if o.loopBreaker && !escaping {
                tokensSinceLastLoop += 1 + k
                // A returning loop is only seen again after up to `window` tokens, so forget the last one later than that.
                if tokensSinceLastLoop >= LoopDetector.window + 256 { loopConsecutiveBreaks = 0 }
            }
            next = newNext
            tel.generatedTokens = generated.count
            tel.decodeSeconds = Double(now() - t1) / 1e9
        }
        if var d = decoder { let tail = d.flush(); if !tail.isEmpty { for p in think.push(tail) { emitPiece(p) } } }
        for p in think.finish(turnEnded: finish == .eos) { emitPiece(p) }
        if finish == .eos && think.toolCallCount > 0 { finish = .toolCalls }
        tel.generatedTokens = generated.count
        tel.decodeSeconds = Double(now() - t1) / 1e9
        tel.gpuSeconds = gpuSecondsTotal
        tel.draftGPUSeconds = draftGPU
        tel.verifyGPUSeconds = verifyGPU
        tel.verifyRowsHistogram = rowsHist
        tel.verifyGPUSecondsByRows = rowsGPU
        if let pf = roundPrefetcher {
            let pd = pf.diagnostics
            tel.selfSpecPrefetchHits = pd.hits
            tel.selfSpecPrefetchMisses = pd.misses
            tel.selfSpecPrefetchedTotal = pd.prefetchedTotal
            tel.selfSpecPrefetchSkippedLate = pd.skippedLate
            tel.selfSpecPrefetchCompletedLate = pd.completedLate
            tel.selfSpecPrefetchUnpredicted = pd.unpredictedMisses
            tel.selfSpecPrefetchHighEnqueued = pd.highPriorityEnqueued
            tel.selfSpecPrefetchNormalEnqueued = pd.normalPriorityEnqueued
        }
        updateStreamingTelemetry()
        tel.gpuAllocatedBytes = context.device.currentAllocatedSize
        // The live state now holds exactly prompt + committed. The final emitted token is usually not part of it: it would
        // have been the next anchor. MTP stays aligned only if this request fed it.
        precondition(prompt.count + committed.count == position,
                     "live tokens \(prompt.count + committed.count) != position \(position)")
        if o.usePrefixCache && (emittedThink || (o.decodeRoutingDiffersFromPrompt && !committed.isEmpty)),
           let anchor = promptAnchorSnapshot {
            // Promote the pre-reply prompt anchor to `.session` (zero KV copy via shared pages) so chat switches
            // cannot evict the reusable anchor when clients strip `[THINK]` or when decode routing differs.
            var s = anchor
            s.kind = .session
            s.diskPeriod = requestDiskPeriod
            s.owner = o.sessionOwner
            keepInPool(s)
            saveToDisk(s, checksum: requestedChecksum)
        }
        if o.decodeRoutingDiffersFromPrompt && !committed.isEmpty {
            // Reusing these reply rows would make the next answer depend on whether the cache survived. Leave the live
            // state unrecorded: the next turn resumes from the prompt snapshot and prefills the reply in full.
            invalidateLive()
        } else {
            liveTokens = prompt + committed
            liveMediaSpans = mediaSpans
            liveMTPAligned = useMTP
            liveContainsThink = emittedThink
            liveIsDraft = o.draft != nil
            sessionPool.setLiveTokens(liveTokens.count)
        }
        emit(.finished(reason: finish, telemetry: tel))
        return (generated, tel)
    }

    /// Streaming generation from raw prompt tokens.
    public func generate(promptTokens: [Int], options: GenerationOptions = GenerationOptions()) -> AsyncThrowingStream<GenerationEvent, Error> {
        generate(prompt: MultimodalPrompt(tokens: promptTokens), options: options)
    }

    /// Streaming generation from an already-encoded multimodal prompt.
    public func generate(prompt: MultimodalPrompt, options: GenerationOptions = GenerationOptions()) -> AsyncThrowingStream<GenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let cancel = CancelFlag()
            continuation.onTermination = { _ in cancel.set() }
            let thread = Thread { [self] in
                do {
                    _ = try self.generateCore(prompt: prompt.tokens, scheduledImages: prompt.images, options: options,
                                              cancel: { cancel.isSet }) {
                        continuation.yield($0)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            thread.name = "chatporteur.generate"
            thread.qualityOfService = options.lowLatencyScheduling ? .userInteractive : .userInitiated
            thread.start()
        }
    }

    /// Streaming chat generation (Mistral 5 template with `reasoning_effort` and optional Pixtral images).
    public func generate(messages: [ChatMessage], options: GenerationOptions = GenerationOptions()) -> AsyncThrowingStream<GenerationEvent, Error> {
        guard let tk = tokenizer else {
            return AsyncThrowingStream { $0.finish(throwing: TokenizerError.load("engine has no tokenizer")) }
        }
        do {
            let prompt = try tk.encodeMultimodalChat(messages, config: config, reasoningEffort: options.reasoningEffort)
            return generate(prompt: prompt, options: options)
        } catch {
            return AsyncThrowingStream { $0.finish(throwing: error) }
        }
    }
}
