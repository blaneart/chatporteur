import Foundation

public struct GenerationOptions: Sendable {
    public var maxTokens: Int = 512
    /// 0 -> greedy; > 0 -> temperature sampling. Drafting (MTP and PLD) changes the speed of either, not the reply.
    public var temperature: Float = 0
    /// Keeps the likeliest tokens that together reach this share of what `minP` left (`1` = off).
    public var topP: Float = 1
    /// Drops tokens less likely than this fraction of the likeliest one (`0` = off). Applied after the temperature and
    /// before `topP`. Greedy decoding ignores it.
    public var minP: Float = 0
    /// Multiplicative repetition penalty over the last `repetitionWindow` tokens (`1.0` = off; typical `1.05..1.20`).
    public var repetitionPenalty: Float = 1.0
    /// Number of most recent tokens (prompt tail + generated) checked by `repetitionPenalty`.
    public var repetitionWindow: Int = 256
    /// Automatic loop breaker. A verbatim cycle at the tail (`LoopDetector`) gets a penalized escape step, or closes
    /// `[/THINK]` if it keeps coming back inside reasoning. Reasoning that goes round the same few drafts in changing
    /// order (`ReasoningLoopDetector`) is closed right away. Both change the output once they fire, so they only flag
    /// long runs: ordinary repetition (tables, zero matrices, identical records) must pass untouched.
    public var loopBreaker: Bool = true
    /// Close `[/THINK]` once the reply has this many tokens, which leaves the rest of `maxTokens` for the answer.
    public var reasoningLimit: Int? = nil
    /// Close `[/THINK]` as soon as this is requested.
    public var reasoningStop: ReasoningStop? = nil
    public var seed: UInt64 = 0
    public var reasoningEffort: ReasoningEffort = .high
    public var useMTP: Bool = true
    public var stopOnEOS: Bool = true
    /// Start of the reply when the prompt already ends with it (`[TOOL_CALLS]` for a required tool call). This only
    /// primes the output parser. The caller appends the matching tokens to the prompt.
    public var forcedOutputPrefix: String = ""
    /// Emit a `.telemetry` event every N generated tokens (0 = only at the end).
    public var telemetryInterval: Int = 16

    // MARK: Zero-loss optimizations (official weights untouched; greedy output identical; all live per request)

    /// MTP draft steps use a lazily built low-bit *screening* copy of `lm_head` + exact 8-bit rescoring of the
    /// shortlist. Only drafts change (and are verified by the untouched target head). Built in < 0.1 s from the
    /// loaded head on first use; released (and unpinned) when a request turns it off.
    public var fastDraftHead: Bool = true
    /// Mathematically certified 100% bit-exact greedy verify `lm_head` (4-bit mean-centered screen + exact 8-bit
    /// rescore on Nano; 0-extra-weight-RAM certified AMX + exact FP32 Q4 rescore on Flash; automatic overflow fallback).
    public var certifiedVerifyHead: Bool = true
    /// Multi-row / expert-grouped 2-bit MoE kernels (FP32, < 1e-6 relative vs the original kernels).
    public var fastMoEKernel: Bool = true
    /// Seam-aware prompt-lookup (n-gram) drafting with wide (up to 32-row) copy verification.
    public var usePLD: Bool = true
    /// Confidence-gated online early stop of the MTP draft chain (`cumP < minContinueProb`), anchor-only verify when
    /// the first draft is hopeless (`p1 < minFirstProb`), and a short cooldown after repeated high-entropy stalls.
    public var adaptiveMTP: Bool = true
    /// Opt in to a short confidence probe instead of the resident greedy tree. The target still checks every draft.
    public var confidenceMTP: Bool = false
    public var minContinueProb: Float = 0.1
    public var minFirstProb: Float = 0.08
    /// `.userInteractive` decode thread, unretained-reference command buffers, spin-wait completion.
    public var lowLatencyScheduling: Bool = true
    /// HotSession prefix cache: resume from the live GPU state (zero copy) or an exact-prefix CPU snapshot and
    /// prefill only the uncached suffix. Exact: identical tokens to a cold prefill. Live per request (no reload).
    public var usePrefixCache: Bool = true
    /// Optional token offsets inside the prompt at which to capture sparse interior `.checkpoint` snapshots
    /// (for example, the end of a shared system + tools prefix).
    public var checkpointPositions: [Int] = []
    /// The local API can also learn a checkpoint from two text prompts with divergent suffixes.
    var inferBranchCheckpoint = false
    /// Chat this request belongs to. What is saved for it can later be deleted with `MistralEngine.forgetSessions(owner:)`.
    /// Nil for API clients.
    public var sessionOwner: String?
    /// Set when the prompt ends with a message that isn't sent yet. Nothing that contains it is written to disk.
    public var draft: Draft?
    public struct Draft: Sendable, Equatable {
        /// Tokens before the draft.
        public var start: Int
        /// Keep a snapshot of the conversation before the draft, to continue from if the draft changes.
        public var keepsHistory: Bool
        public init(start: Int, keepsHistory: Bool) { self.start = start; self.keepsHistory = keepsHistory }
    }
    /// Shortcut-MoE async GPU+NVMe overlap: hoist router + start cold `pread`s before GDP/MQA attention & shared experts.
    /// 100% zero-loss (bit-exact with serial execution).
    public var asyncExpertOverlap: Bool = true
    /// An explicit draft depth also disables automatic widening of the main tree branch.
    public var mtpDepthOverride: Int? = nil
    /// 2-branch Eagle-2 MTP tree speculation (`[x0, a1..a_m, b1..b_k]`): verifies MTP's #2 candidate branch alongside
    /// the main chain in the same M=8 AMX tile (100% zero-loss strict greedy!).
    public var treeMTP: Bool = false
    /// Use a two-branch tree for greedy decoding on large resident models with fast kernels and low
    /// confidence thresholds. Adaptive MTP can grow the main branch from two to four drafts.
    public var autoResidentTreeMTP: Bool = true
    /// Branch-B depth when `treeMTP == true` (`1` = free `b1` rescue with zero extra MTP calls; `2` = `[b1, b2]`).
    public var treeMTPBranchB: Int = 1

    // MARK: Opt-in Flash acceleration toggles (official weights untouched; live per request)

    /// FP16 vector-dot / AMX mixed-precision Q4 dense & oQh2 MoE kernels (FP32 accumulation; < 5e-4 rel diff, ~25-30% faster GPU).
    public var fastHalfMath: Bool = false
    /// Dynamic top-p routing threshold (`< 1.0` drops low-weight tail experts before NVMe reads & GPU compute; 1.0 = exact off).
    public var routerTopP: Float = 1.0
    /// Minimum experts kept per token when `routerTopP < 1.0`.
    public var routerMinK: Int = 10
    /// Optional hard cap on active experts kept per token (`0` = unlimited / full `topK`; e.g. `5..6` with block routing eliminates tail overflow).
    public var routerMaxK: Int = 0
    /// During prompt processing and the optional opening round, fetch this many
    /// leading experts and retain available lower ranks. Zero uses the ordinary router.
    public var promptExpertFloor: Int = 0
    /// Soft cache-aware routing preference for LFRU-resident experts (`0.0` = exact off; `> 0` adds soft logit bonus
    /// on ranks `>= expertCacheExactTopJ`; `< 0` enables **Zero-Sync Resident-Only GPU-Direct** routing among warmed
    /// hot experts with ZERO CPU syncs and ZERO NVMe reads per decode step!).
    public var expertCacheBias: Float = 0.0
    /// Top-J experts per token selected strictly without cache bias when `expertCacheBias > 0`.
    public var expertCacheExactTopJ: Int = 3
    /// When `expertCacheBias < 0` (Zero-Sync Resident-Only), optionally run 1 exact/soft LFRU refresh pass every `N`
    /// decode verify rounds (`0` = refresh during prompt prefill only; e.g. `16` = periodic background adaptation).
    public var expertCacheRefreshEvery: Int = 0
    /// Opt-in runtime GPU shadow compression of `shared_experts.{w1,w2}` (`0` = official 4-bit, `2` = 2-bit, `3` = 3-bit).
    public var denseShadowSharedBits: Int = 0
    /// Opt-in runtime GPU shadow compression of `GDP.wqkv_gate` (`0` = official 4-bit, `2` = 2-bit, `3` = 3-bit).
    public var denseShadowGDPBits: Int = 0
    /// Verify-block expert coalescing bonus (`0` = exact independent per-token routing; `> 0` adds bonus to experts
    /// picked by sibling tokens' top-`expertBlockExactJ` in the same verify block, slashing unique experts 2.5-3x!).
    public var expertBlockBias: Float = 0.0
    /// Number of top experts per token selected independently before block-coalescing (`1..4`, default `2`).
    public var expertBlockExactJ: Int = 2
    /// Opt-in multi-row 2-bit shortlist + exact 4-bit rescore for verify `lm_head` (`4.6 ms -> ~1.2 ms` on M=4..8, auto-bypasses on high-ID prompts).
    public var fastVerifyHead: Bool = false
    /// Opt-in near-tie speculative acceptance margin in nats (`0.0` = strict exact greedy; e.g. `0.25..0.50` accepts draft if `logit(draft) >= max_logit - margin`).
    public var acceptMargin: Float = 0.0

    // MARK: Zero-loss Resident-Expert Self-Speculation (NVMe-streamed MoE)

    /// Resident-Expert Self-Speculation (100% bit-exact zero-loss acceleration for NVMe-streamed oQh2 MoE):
    /// Drafts tokens in RAM via zero-sync resident-only Turbo (0 MB SSD reads, optional early stop on low
    /// logit confidence or deep-layer router starvation), then verifies the full draft block in one batched
    /// 100% exact FP32 Flash pass (amortizing the 11.6 GiB trunk + coalescing NVMe expert reads).
    /// Enabled by default for exact NVMe-streamed `oqh2` models (no-op on resident models like Nano 95B).
    public var selfSpeculate: Bool = true
    /// Maximum Turbo draft tokens proposed before one batched exact verification pass (`T = 1 + drafts`).
    /// Default `4` (`T <= 5`) pairs with single-shot 3-tier Tree-MTP drafting (`selfSpeculateMinDrafts = 1`).
    public var selfSpeculateDepth: Int = 4
    /// Early-stop RAM Turbo drafting when top-1 softmax probability drops below this threshold (`0` = off).
    public var selfSpeculateMinProb: Float = 0.0
    /// Early-stop RAM Turbo drafting when deep-layer resident router mass drops below this threshold (`0` = off).
    public var selfSpeculateMinMass: Float = 0.0
    /// Use 3-tier MTP -> Resident Turbo drafting in RAM (vs single-token `T=1` Resident Turbo drafting).
    public var selfSpeculateUseMTP: Bool = true
    /// Draft-only Turbo `routerMaxK` (`0` = default 5; never affects exact verify).
    public var selfSpeculateDraftMaxK: Int = 5
    /// Draft-only Turbo `routerTopP` (`0.75` matches Flash Turbo sweet spot; never affects exact verify).
    public var selfSpeculateDraftTopP: Float = 0.75
    /// Stop 3-tier drafting immediately after an inner Turbo round once at least this many drafts are ready
    /// (`1` = single-shot 1-round Tree-MTP Turbo draft: acts as a zero-overhead adaptive horizon controller!).
    public var selfSpeculateMinDrafts: Int = 1
    /// Enable cross-phase & cross-layer Turbo-guided speculative NVMe prefetching into `SharedColdSlab` (100% bit-exact!).
    public var selfSpeculatePrefetch: Bool = true
    /// Maximum true top-K rank (`1..10`) to prefetch for drafted rows `>= 1` (row 0 always prefetches all K ranks).
    public var selfSpeculatePrefetchMaxRank: Int = 8
    /// Draft-only Turbo `expertBlockBias` when using MTP inside RAM drafting (`0` = off; never affects exact verify).
    public var selfSpeculateDraftBlockBias: Float = 0.0
    /// Draft-only Sub-K 4-bit `lm_head` during RAM drafting (target verify always uses full exact `lm_head`).
    public var selfSpeculateDraftFastHead: Bool = true
    /// Optional draft-only low-bit shadow for `shared_experts` (`0` = official 4-bit, `2` or `3`; target verify always uses official 4-bit).
    public var selfSpeculateDraftShadowSharedBits: Int = 0
    /// Optional draft-only low-bit shadow for `GDP.wqkv_gate` (`0` = official 4-bit, `2` or `3`; target verify always uses official 4-bit).
    public var selfSpeculateDraftShadowGDPBits: Int = 0

    /// Diagnostics: also run the full 8-bit head on every fast draft and count top-1 mismatches.
    public var diagnoseDraftHead: Bool = false

    public init(maxTokens: Int = 512, temperature: Float = 0, topP: Float = 1, seed: UInt64 = 0,
                reasoningEffort: ReasoningEffort = .high, useMTP: Bool = true, stopOnEOS: Bool = true,
                repetitionPenalty: Float = 1.0, repetitionWindow: Int = 256, loopBreaker: Bool = true, minP: Float = 0) {
        self.maxTokens = maxTokens; self.temperature = temperature; self.topP = topP; self.seed = seed
        self.minP = minP
        self.reasoningEffort = reasoningEffort; self.useMTP = useMTP; self.stopOnEOS = stopOnEOS
        self.repetitionPenalty = repetitionPenalty; self.repetitionWindow = repetitionWindow
        self.loopBreaker = loopBreaker
        self.selfSpeculate = useMTP
    }

    /// Approximate Flash preset behind the CLI's `--flash-turbo`. The app doesn't offer it: it is barely faster than
    /// standard Flash.
    ///
    /// The prompt uses all ten experts per token. Each reply token then uses its highest-ranked experts, up to 92% of
    /// the router weight and never fewer than six, and reads the missing ones from SSD. Cached experts only draft
    /// tokens. The verify pass decides every token, so what is in RAM changes the speed and not the routing.
    /// Verification stays in FP32: FP16 rounding depends on how many draft rows share an expert.
    public mutating func applyFlashTurbo() {
        fastHalfMath = false
        expertCacheBias = 0
        expertCacheRefreshEvery = 0
        expertBlockBias = 0
        acceptMargin = 0
        fastVerifyHead = false
        promptExpertFloor = 10
        routerTopP = 0.92
        routerMinK = 6
        routerMaxK = 0
        treeMTP = false
        selfSpeculate = useMTP && fastMoEKernel
    }

    /// Reply tokens may use fewer experts than prompt tokens. State written while generating then differs from a
    /// prefill of the same tokens, and a later turn must not resume from it.
    var decodeRoutingDiffersFromPrompt: Bool {
        promptExpertFloor > 0
            && (expertCacheBias != 0 || expertBlockBias > 0 || routerTopP < 0.9999 || routerMaxK > 0)
    }

    /// Set all zero-loss optimizations at once.
    public mutating func setOptimizations(_ on: Bool) {
        fastDraftHead = on; certifiedVerifyHead = on; fastMoEKernel = on; usePLD = on
        adaptiveMTP = on; lowLatencyScheduling = on; usePrefixCache = on
        autoResidentTreeMTP = on
        selfSpeculate = on && useMTP
    }

    /// Plain serial greedy decode: every optimization and MTP off (clean A/B reference).
    public static func baseline(maxTokens: Int = 512, reasoningEffort: ReasoningEffort = .high) -> GenerationOptions {
        var o = GenerationOptions(maxTokens: maxTokens, reasoningEffort: reasoningEffort, useMTP: false)
        o.setOptimizations(false)
        return o
    }
}

/// Calibrated on Nano's fast-head shortlist, which assigns more mass to the winner than a full softmax.
/// A wrong guess at either step invalidates all later steps, so use their joint score for the longer chains.
enum ConfidenceDraft {
    static func depth(first: Float, second: Float) -> Int {
        guard first >= 0.1, first.isFinite, second.isFinite else { return 0 }
        let joint = first * second
        if joint < 0.5 { return 1 }
        if joint < 0.7 { return 2 }
        if joint < 0.9 { return 3 }
        return 4
    }
}

/// During predictable runs, verify more drafts per read of the target weights. Four main drafts,
/// one alternate and the anchor fit in a single eight-row tile. No extra GPU synchronization.
struct ResidentTreeDepth {
    private var streak = 0

    mutating func record(mainDrafts: Int, accepted: Int) {
        // The alternate has just one token. A rescue, partial acceptance or non-tree round ends the streak.
        streak = mainDrafts >= 2 && accepted == mainDrafts ? streak + 1 : 0
    }

    func canExtend(remaining: Int, contextRoom: Int) -> Bool {
        streak >= 4 && remaining >= 4 && contextRoom >= 5
    }
}

public struct TelemetrySnapshot: Sendable, Equatable {
    public var promptTokens = 0
    /// Prompt tokens served from the HotSession prefix cache (not re-prefilled); 0 = cold prefill.
    public var cachedPrefixTokens = 0
    /// Where the cached prefix came from: "live" (in-place GPU state), "pool" (restored snapshot) or "" (cold).
    public var prefixCacheSource = ""
    /// Seconds spent restoring / capturing snapshots during this request (included in `prefillSeconds`).
    public var prefixCacheSeconds = 0.0
    public var generatedTokens = 0
    public var prefillSeconds = 0.0
    public var decodeSeconds = 0.0
    public var gpuSeconds = 0.0
    public var mtpRounds = 0
    public var mtpDrafted = 0
    public var mtpAccepted = 0
    /// MTP rounds whose draft chain stopped early on low cumulative confidence.
    public var mtpEarlyStops = 0
    /// Rounds that skipped MTP drafting during a stall cooldown.
    public var cooldownSkips = 0
    public var pldRounds = 0
    public var pldDrafted = 0
    public var pldAccepted = 0
    /// PLD rounds verified with > 8 rows.
    public var wideCopyRounds = 0
    /// Resident-Expert Self-Speculation counters (100% exact target verify of RAM-only Turbo drafts).
    public var selfSpecRounds = 0
    public var selfSpecDrafted = 0
    public var selfSpecAccepted = 0
    public var selfSpecEarlyStops = 0
    public var selfSpecDraftSeconds = 0.0
    public var selfSpecPrefetchHits = 0
    public var selfSpecPrefetchMisses = 0
    public var selfSpecPrefetchedTotal = 0
    public var selfSpecPrefetchSkippedLate = 0
    public var selfSpecPrefetchCompletedLate = 0
    public var selfSpecPrefetchUnpredicted = 0
    public var selfSpecPrefetchHighEnqueued = 0
    public var selfSpecPrefetchNormalEnqueued = 0
    /// Every target verify / decode step (serial steps included).
    public var verifyRounds = 0
    /// GPU seconds spent in MTP draft command buffers / target verify command buffers (decode only).
    public var draftGPUSeconds = 0.0
    public var verifyGPUSeconds = 0.0
    /// Histogram of verify block rows (index = rows, capped at 32) and GPU seconds per row count.
    public var verifyRowsHistogram: [Int] = []
    public var verifyGPUSecondsByRows: [Double] = []
    /// Adaptive MTP rounds whose first draft was too uncertain to verify (anchor-only step).
    public var mtpZeroDraftRounds = 0
    public var fastDraftHeadActive = false
    public var fastMoEActive = false
    public var draftHeadChecks = 0
    public var draftHeadMismatches = 0
    /// Number of times the automatic loop breaker intervened during decode.
    public var loopBreaks = 0
    public var expertCache: CacheMetrics? = nil
    public var streamedBytes = 0
    public var streamedGBps = 0.0
    public var gpuAllocatedBytes = 0
    public var activeGBPerToken = 0.0
    /// Number of images in the prompt and wall-clock seconds spent encoding uncached images on the vision tower.
    public var imageCount = 0
    public var visionEncodeSeconds = 0.0

    public init() {}

    /// Tokens actually prefilled (prompt minus cached prefix) per second.
    public var prefillTokensPerSecond: Double {
        prefillSeconds > 0 ? Double(promptTokens - cachedPrefixTokens) / prefillSeconds : 0
    }
    /// Decode work excludes the first generated token, whose logits were produced by prompt prefill.
    public var decodeTokenCount: Int { max(0, generatedTokens - 1) }
    public var decodeTokensPerSecond: Double { decodeSeconds > 0 ? Double(decodeTokenCount) / decodeSeconds : 0 }
    /// MTP draft acceptance.
    public var acceptanceRate: Double { mtpDrafted > 0 ? Double(mtpAccepted) / Double(mtpDrafted) : 0 }
    public var pldAcceptanceRate: Double { pldDrafted > 0 ? Double(pldAccepted) / Double(pldDrafted) : 0 }
    public var selfSpecAcceptanceRate: Double { selfSpecDrafted > 0 ? Double(selfSpecAccepted) / Double(selfSpecDrafted) : 0 }
    /// Acceptance over all speculative drafts (MTP + PLD + self-speculation).
    public var speculativeAcceptanceRate: Double {
        let d = mtpDrafted + pldDrafted + selfSpecDrafted
        return d > 0 ? Double(mtpAccepted + pldAccepted + selfSpecAccepted) / Double(d) : 0
    }
    public var tokensPerRound: Double {
        let r = verifyRounds > 0 ? verifyRounds : mtpRounds
        return r > 0 ? Double(decodeTokenCount) / Double(r) : 0
    }
}

public enum FinishReason: String, Sendable {
    case eos, maxTokens, cancelled, contextFull
    /// The turn ended (EOS) after one or more `[TOOL_CALLS]`: the client should run the tools and reply.
    case toolCalls
}

public enum GenerationEvent: Sendable {
    /// Prompt tokens in place so far, cached ones included. Sent before the first chunk and after each chunk but the last.
    case promptProgress(processed: Int, total: Int)
    case promptProcessed(tokens: Int, seconds: Double)
    /// Every sampled token with its UTF-8-safe text delta.
    case token(id: Int, text: String)
    /// Text inside `[THINK] ... [/THINK]`.
    case reasoning(String)
    /// Visible answer text.
    case content(String)
    /// A complete `[TOOL_CALLS]name[ARGS]{json}` call (emitted as soon as its JSON closes, or when the model ends its turn).
    case toolCall(ToolCall)
    /// A call the reply was cut off in, by the token limit, a full context or cancellation. For display only: the name
    /// may be partial or empty, and the arguments are unfinished text.
    case incompleteToolCall(name: String, arguments: String)
    case telemetry(TelemetrySnapshot)
    case finished(reason: FinishReason, telemetry: TelemetrySnapshot)
}

/// Thread-safe cancellation flag for streaming generation.
final class CancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func set() { lock.lock(); value = true; lock.unlock() }
    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

/// Exact verbatim repeating cycle detected at the tail of a generated token sequence.
public struct LoopDetection: Sendable, Equatable {
    /// Length in tokens of the repeating cycle.
    public let period: Int
    /// Number of consecutive complete copies of the cycle at the tail.
    public let repeats: Int
    /// Token ID the cycle would repeat next if left unbroken (`tokens[count - period]`).
    public let nextToken: Int
}

public enum LoopDetector {
    /// Legitimate answers repeat themselves too, so a runaway loop needs both many copies and a long repeated stretch.
    public static let minRepeats = 8
    public static let minRepeatedTokens = 256
    public static let maxPeriod = 128
    /// Longest tail `detect` ever needs: `minRepeats` copies of the longest cycle.
    public static let window = maxPeriod * minRepeats

    /// Minimum consecutive copies required to flag a verbatim cycle of `period` tokens.
    public static func threshold(forPeriod period: Int) -> Int {
        guard period > 0 else { return Int.max }
        return max(minRepeats, (minRepeatedTokens + period - 1) / period)
    }

    /// Scan the tail of `tokens` for a verbatim repeating cycle (`period` in `1...maxPeriod`).
    /// Fast O(1) rejection per period unless the newest token matches `period` steps back.
    public static func detect(_ tokens: [Int], maxPeriod: Int = LoopDetector.maxPeriod) -> LoopDetection? {
        let n = tokens.count
        guard n >= minRepeatedTokens else { return nil }
        let hi = min(maxPeriod, n / minRepeats)
        guard hi >= 1 else { return nil }
        let last = tokens[n - 1]
        for p in 1...hi {
            if tokens[n - 1 - p] != last { continue }
            let req = threshold(forPeriod: p)
            let need = p * req
            guard n >= need else { continue }
            var matched = 1
            let maxCheck = n - p
            while matched < maxCheck && tokens[n - 1 - matched] == tokens[n - 1 - matched - p] {
                matched += 1
            }
            let repeats = (matched + p) / p
            if repeats >= req {
                return LoopDetection(period: p, repeats: repeats, nextToken: tokens[n - p])
            }
        }
        return nil
    }
}

/// Finds reasoning that keeps writing the same few drafts with changing words between them ("No. I'll write: ...").
/// Such a loop is never an exact cycle, so `LoopDetector` misses it.
///
/// It is one when most of the last `window` tokens belong to phrases that occur there at least `minCopies` times.
/// Rows of a table or matrix don't count as phrases, because they are made of very few different tokens. Numbered
/// records do, but the numbers between them show that the text is getting somewhere.
public enum ReasoningLoopDetector {
    public static let window = 1024
    public static let phraseLength = 16
    public static let minCopies = 6
    /// Share of `window` that repeated phrases must cover. In the loop this was built for they cover 0.68 to 0.93, in
    /// the saved benchmark replies at most 0.18.
    public static let minCoverage = 0.6
    /// Different tokens a phrase needs.
    public static let minDistinct = 8
    /// The reply is checked each time its length is a multiple of this, so that the result doesn't depend on how many
    /// drafted tokens a round accepts.
    public static let stride = 64

    /// Whether the end of `reasoning` is such a loop. `isNumber` tells if a token contains a digit.
    public static func detect(_ reasoning: some RandomAccessCollection<Int>, isNumber: (Int) -> Bool) -> Bool {
        guard reasoning.count >= window else { return false }
        let tokens = Array(reasoning.suffix(window))
        let covered = repeated(tokens)
        guard Double(covered.count { $0 }) >= minCoverage * Double(window) else { return false }
        // The text between the repeated phrases
        var gaps = 0, numbered = 0, i = 0
        while i < window {
            guard !covered[i] else { i += 1; continue }
            var hasNumber = false
            while i < window && !covered[i] {
                hasNumber = hasNumber || isNumber(tokens[i])
                i += 1
            }
            gaps += 1
            if hasNumber { numbered += 1 }
        }
        return numbered * 2 <= gaps
    }

    /// Share of the last `window` tokens that repeated phrases cover.
    static func coverage(_ reasoning: some RandomAccessCollection<Int>) -> Double {
        let tokens = Array(reasoning.suffix(window))
        return tokens.isEmpty ? 0 : Double(repeated(tokens).count { $0 }) / Double(tokens.count)
    }

    /// Marks the tokens that belong to a phrase with `minCopies` copies in `tokens`.
    private static func repeated(_ tokens: [Int]) -> [Bool] {
        var covered = [Bool](repeating: false, count: tokens.count)
        guard tokens.count >= phraseLength else { return covered }
        var lastSeen: [Int: Int] = [:]
        let previous = tokens.indices.map { lastSeen.updateValue($0, forKey: tokens[$0]) ?? -1 }
        var starts: [ArraySlice<Int>: [Int]] = [:]
        for i in 0...(tokens.count - phraseLength) {
            let phrase = i..<(i + phraseLength)
            guard phrase.count(where: { previous[$0] < i }) >= minDistinct else { continue }
            starts[tokens[phrase], default: []].append(i)
        }
        for copies in starts.values where copies.count >= minCopies {
            for i in copies {
                for j in i..<(i + phraseLength) { covered[j] = true }
            }
        }
        return covered
    }
}

enum Sampler {
    /// Standard multiplicative repetition penalty (HuggingFace / llama.cpp convention) over unique token IDs in `recent`.
    static func applyRepetitionPenalty(_ logits: UnsafeMutablePointer<Float>, count: Int,
                                       recent: some Sequence<Int>, penalty: Float) {
        guard penalty > 1.0 else { return }
        var seen = Set<Int>()
        for id in recent where id >= 0 && id < count {
            if seen.insert(id).inserted {
                let v = logits[id]
                if v.isFinite { logits[id] = v > 0 ? v / penalty : v * penalty }
            }
        }
    }

    /// Argmax on CPU logits (returns lowest index on ties).
    static func argmax(_ logits: UnsafePointer<Float>, count: Int) -> Int {
        guard count > 0 else { return 0 }
        var bestIdx = 0
        var bestVal = logits[0]
        for i in 1..<count {
            let v = logits[i]
            if v > bestVal { bestVal = v; bestIdx = i }
        }
        return bestIdx
    }

    /// Tokens below this probability relative to the likeliest one are never sampled, whatever `minP` says.
    static let minRelativeProbability: Float = 1e-9

    /// How far below the top logit a token can be and still be sampled.
    static func logitMargin(temperature: Float, minP: Float) -> Float {
        -logf(min(max(minP, minRelativeProbability), 1)) * max(temperature, 1e-5)
    }

    /// Unnormalized probabilities of the tokens that can be sampled, likeliest first: temperature, then `minP`, then
    /// `topP` over what is left. `ids` names the token of each logit when only some of the vocabulary is given.
    static func distribution(_ logits: UnsafePointer<Float>, ids: UnsafePointer<Int32>? = nil, count: Int,
                             temperature: Float, topP: Float, minP: Float) -> (entries: [(id: Int, weight: Float)], total: Float) {
        var maxV = -Float.infinity
        for i in 0..<count where logits[i] > maxV { maxV = logits[i] }
        guard maxV.isFinite else { return ([(0, 1)], 1) }
        let invT = 1 / max(temperature, 1e-5)
        let cutoff = maxV - logitMargin(temperature: temperature, minP: minP)
        var kept: [(id: Int, weight: Float)] = []
        kept.reserveCapacity(min(count, 256))
        for i in 0..<count where logits[i] >= cutoff {
            kept.append((ids.map { Int($0[i]) } ?? i, expf((logits[i] - maxV) * invT)))
        }
        kept.sort { $0.weight != $1.weight ? $0.weight > $1.weight : $0.id < $1.id }
        var total = kept.reduce(Float(0)) { $0 + $1.weight }
        if topP < 1 {
            var acc: Float = 0
            if let last = kept.firstIndex(where: { acc += $0.weight; return acc >= topP * total }) {
                kept.removeSubrange((last + 1)...)
                total = acc
            }
        }
        return (kept, total)
    }

    /// The random number in (0, 1) that decides whether `token` is sampled as token `index` of a reply (pcg4d hash).
    /// `mf_draft_key` in MistralShaders.metal computes the same one.
    static func uniform(seed: UInt64, index: Int, token: Int) -> Double {
        var v = SIMD4<UInt32>(UInt32(truncatingIfNeeded: seed), UInt32(truncatingIfNeeded: seed >> 32),
                              UInt32(truncatingIfNeeded: index), UInt32(truncatingIfNeeded: token)) &* 1_664_525 &+ 1_013_904_223
        for round in 0..<2 {
            if round == 1 { v ^= v &>> 16 }
            v.x &+= v.y &* v.w; v.y &+= v.z &* v.x; v.z &+= v.x &* v.y; v.w &+= v.y &* v.z
        }
        return (Double(v.x) + 0.5) / 4_294_967_296
    }

    /// Token `index` of the reply that `seed` stands for, sampled with temperature, min-p and top-p from CPU logits
    /// (`temperature <= 0` returns the exact argmax).
    ///
    /// Adding Gumbel noise, -log(-log(u)), to each log probability and taking the largest sum is an exact sample. The draft
    /// layer does the same with the same noise. The sample itself depends only on the seed, the index and these logits.
    static func sample(_ logits: UnsafePointer<Float>, ids: UnsafePointer<Int32>? = nil, count: Int, temperature: Float,
                       topP: Float, minP: Float = 0, seed: UInt64, index: Int) -> Int {
        if temperature <= 0 {
            let best = argmax(logits, count: count)
            return ids.map { Int($0[best]) } ?? best
        }
        let kept = distribution(logits, ids: ids, count: count, temperature: temperature, topP: topP, minP: minP).entries
        var best = (id: 0, key: -Double.infinity)
        for (id, weight) in kept {
            let key = log(Double(weight)) - log(-log(uniform(seed: seed, index: index, token: id)))
            if key > best.key { best = (id, key) }
        }
        return best.id
    }
}
