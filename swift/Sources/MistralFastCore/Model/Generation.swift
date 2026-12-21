import Foundation

public struct GenerationOptions: Sendable {
    public var maxTokens: Int = 512
    /// 0 -> greedy (enables exact MTP / PLD speculative decoding).
    public var temperature: Float = 0
    public var topP: Float = 1
    public var seed: UInt64 = 0
    public var reasoningEffort: ReasoningEffort = .high
    public var useMTP: Bool = true
    public var stopOnEOS: Bool = true
    /// Emit a `.telemetry` event every N generated tokens (0 = only at the end).
    public var telemetryInterval: Int = 16

    // MARK: Zero-loss optimizations (official weights untouched; greedy output identical; all live per request)

    /// MTP draft steps use a lazily built low-bit *screening* copy of `lm_head` + exact 8-bit rescoring of the
    /// shortlist. Only drafts change (and are verified by the untouched target head). Built in < 0.1 s from the
    /// loaded head on first use; released (and unpinned) when a request turns it off.
    public var fastDraftHead: Bool = true
    /// Multi-row / expert-grouped 2-bit MoE kernels (FP32, < 1e-6 relative vs the original kernels).
    public var fastMoEKernel: Bool = true
    /// Seam-aware prompt-lookup (n-gram) drafting with wide (up to 32-row) copy verification.
    public var usePLD: Bool = true
    /// Confidence-gated online early stop of the MTP draft chain (`cumP < minContinueProb`), anchor-only verify when
    /// the first draft is hopeless (`p1 < minFirstProb`), and a short cooldown after repeated high-entropy stalls.
    public var adaptiveMTP: Bool = true
    public var minContinueProb: Float = 0.1
    public var minFirstProb: Float = 0.08
    /// `.userInteractive` decode thread, unretained-reference command buffers, spin-wait completion.
    public var lowLatencyScheduling: Bool = true
    /// HotSession prefix cache: resume from the live GPU state (zero copy) or an exact-prefix CPU snapshot and
    /// prefill only the uncached suffix. Exact: identical tokens to a cold prefill. Live per request (no reload).
    public var usePrefixCache: Bool = true
    /// Shortcut-MoE async GPU+NVMe overlap: hoist router + start cold `pread`s before GDP/MQA attention & shared experts.
    /// 100% zero-loss (bit-exact with serial execution).
    public var asyncExpertOverlap: Bool = true
    /// Optional override of MTP draft chain depth (e.g. 4..6; nil = use checkpoint config `mtp.depth`, 100% exact greedy).
    public var mtpDepthOverride: Int? = nil
    /// 2-branch Eagle-2 MTP tree speculation (`[x0, a1..a_m, b1..b_k]`): verifies MTP's #2 candidate branch alongside
    /// the main chain in the same M=8 AMX tile (100% zero-loss strict greedy!).
    public var treeMTP: Bool = false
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

    /// Diagnostics: also run the full 8-bit head on every fast draft and count top-1 mismatches.
    public var diagnoseDraftHead: Bool = false

    public init(maxTokens: Int = 512, temperature: Float = 0, topP: Float = 1, seed: UInt64 = 0,
                reasoningEffort: ReasoningEffort = .high, useMTP: Bool = true, stopOnEOS: Bool = true) {
        self.maxTokens = maxTokens; self.temperature = temperature; self.topP = topP; self.seed = seed
        self.reasoningEffort = reasoningEffort; self.useMTP = useMTP; self.stopOnEOS = stopOnEOS
    }

    /// Set all five zero-loss optimizations at once.
    public mutating func setOptimizations(_ on: Bool) {
        fastDraftHead = on; fastMoEKernel = on; usePLD = on; adaptiveMTP = on; lowLatencyScheduling = on
        usePrefixCache = on
    }

    /// Plain serial greedy decode: every optimization and MTP off (clean A/B reference).
    public static func baseline(maxTokens: Int = 512, reasoningEffort: ReasoningEffort = .high) -> GenerationOptions {
        var o = GenerationOptions(maxTokens: maxTokens, reasoningEffort: reasoningEffort, useMTP: false)
        o.setOptimizations(false)
        return o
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
    public var expertCache: CacheMetrics? = nil
    public var streamedBytes = 0
    public var streamedGBps = 0.0
    public var gpuAllocatedBytes = 0
    public var activeGBPerToken = 0.0

    public init() {}

    /// Tokens actually prefilled (prompt minus cached prefix) per second.
    public var prefillTokensPerSecond: Double {
        prefillSeconds > 0 ? Double(promptTokens - cachedPrefixTokens) / prefillSeconds : 0
    }
    public var decodeTokensPerSecond: Double { decodeSeconds > 0 ? Double(generatedTokens) / decodeSeconds : 0 }
    /// MTP draft acceptance.
    public var acceptanceRate: Double { mtpDrafted > 0 ? Double(mtpAccepted) / Double(mtpDrafted) : 0 }
    public var pldAcceptanceRate: Double { pldDrafted > 0 ? Double(pldAccepted) / Double(pldDrafted) : 0 }
    /// Acceptance over all speculative drafts (MTP + PLD).
    public var speculativeAcceptanceRate: Double {
        let d = mtpDrafted + pldDrafted
        return d > 0 ? Double(mtpAccepted + pldAccepted) / Double(d) : 0
    }
    public var tokensPerRound: Double {
        let r = verifyRounds > 0 ? verifyRounds : mtpRounds
        return r > 0 ? Double(generatedTokens) / Double(r) : 0
    }
}

public enum FinishReason: String, Sendable {
    case eos, maxTokens, cancelled, contextFull
    /// The turn ended (EOS) after one or more `[TOOL_CALLS]`: the client should run the tools and reply.
    case toolCalls
}

public enum GenerationEvent: Sendable {
    case promptProcessed(tokens: Int, seconds: Double)
    /// Every sampled token with its UTF-8-safe text delta.
    case token(id: Int, text: String)
    /// Text inside `[THINK] ... [/THINK]`.
    case reasoning(String)
    /// Visible answer text.
    case content(String)
    /// A complete `[TOOL_CALLS]name[ARGS]{json}` call (emitted as soon as its JSON closes, or at end of stream).
    case toolCall(ToolCall)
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

enum Sampler {
    /// Temperature + nucleus sampling on CPU logits.
    static func sample(_ logits: UnsafePointer<Float>, count: Int, temperature: Float, topP: Float,
                       rng: inout SplitMix64) -> Int {
        var maxV = -Float.infinity
        for i in 0..<count where logits[i] > maxV { maxV = logits[i] }
        let invT = 1 / max(temperature, 1e-5)
        var probs = [(Int, Float)]()
        probs.reserveCapacity(count)
        var sum: Float = 0
        for i in 0..<count {
            let p = expf((logits[i] - maxV) * invT)
            if p > 1e-9 { probs.append((i, p)); sum += p }
        }
        probs.sort { $0.1 > $1.1 }
        var cut = probs.count
        if topP < 1 {
            var acc: Float = 0
            for (j, e) in probs.enumerated() {
                acc += e.1 / sum
                if acc >= topP { cut = j + 1; break }
            }
        }
        let kept = probs.prefix(cut)
        let total = kept.reduce(0) { $0 + $1.1 }
        var r = rng.uniform() * total
        for (i, p) in kept {
            r -= p
            if r <= 0 { return i }
        }
        return kept.last?.0 ?? 0
    }
}
