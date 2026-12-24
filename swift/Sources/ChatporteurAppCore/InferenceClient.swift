import Foundation
import Synchronization
import ChatporteurCore

// MARK: - Settings enums

/// The levels Mistral 5 documents. No "off": the models always reason (the official template maps none/minimal -> low).
public enum ReasoningEffortLevel: String, Codable, CaseIterable, Sendable, Identifiable {
    case low, high, max
    public var id: String { rawValue }
    public var label: String {
        switch self { case .low: return "Low"; case .high: return "High"; case .max: return "Max" }
    }
    /// Parses a persisted value. Removed options map to the nearest documented level: "none" to `.low` and "medium",
    /// the old default, to `.high`, the documented one.
    public init?(stored s: String) {
        switch s {
        case "none": self = .low
        case "medium": self = .high
        default: self.init(rawValue: s)
        }
    }
    /// Value for the Mistral 5 chat template.
    public var templateValue: String { rawValue }
    var core: ReasoningEffort { ReasoningEffort(rawValue: rawValue) ?? .high }
}

// MARK: - Telemetry & OpenAI SSE wire types (used by Inspector HUD & protocol tests)

/// NVMe LFRU expert-streaming telemetry.
public struct StreamingStats: Codable, Sendable, Equatable {
    public var enabled: Bool
    public var layers: Int
    public var hotSlots: Int
    public var coldSlots: Int
    public var totalExperts: Int
    public var hits: Int
    public var misses: Int
    public var hitRate: Double
    public var promotions: Int
    public var evictions: Int
    public var coldLoads: Int
    public var nvmeBytesRead: Int
    public var nvmeMbRead: Double
    public var ioMs: Double
    public var resolveMs: Double

    public init(enabled: Bool = true, layers: Int = 0, hotSlots: Int = 0, coldSlots: Int = 0, totalExperts: Int = 0,
                hits: Int = 0, misses: Int = 0, hitRate: Double = 0, promotions: Int = 0, evictions: Int = 0,
                coldLoads: Int = 0, nvmeBytesRead: Int = 0, nvmeMbRead: Double = 0, ioMs: Double = 0, resolveMs: Double = 0) {
        self.enabled = enabled; self.layers = layers; self.hotSlots = hotSlots; self.coldSlots = coldSlots
        self.totalExperts = totalExperts; self.hits = hits; self.misses = misses; self.hitRate = hitRate
        self.promotions = promotions; self.evictions = evictions; self.coldLoads = coldLoads
        self.nvmeBytesRead = nvmeBytesRead; self.nvmeMbRead = nvmeMbRead; self.ioMs = ioMs; self.resolveMs = resolveMs
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        func i(_ k: CodingKeys) -> Int {
            if let v = try? c.decodeIfPresent(Int.self, forKey: k) { return v }
            if let v = try? c.decodeIfPresent(Double.self, forKey: k) { return Int(v) }
            return 0
        }
        func d(_ k: CodingKeys) -> Double {
            if let v = try? c.decodeIfPresent(Double.self, forKey: k) { return v }
            return 0
        }
        if let v = try? c.decodeIfPresent(Bool.self, forKey: .enabled) { enabled = v } else { enabled = true }
        layers = i(.layers); hotSlots = i(.hotSlots); coldSlots = i(.coldSlots); totalExperts = i(.totalExperts)
        hits = i(.hits); misses = i(.misses); hitRate = d(.hitRate); promotions = i(.promotions)
        evictions = i(.evictions); coldLoads = i(.coldLoads); nvmeBytesRead = i(.nvmeBytesRead)
        nvmeMbRead = d(.nvmeMbRead); ioMs = d(.ioMs); resolveMs = d(.resolveMs)
    }
}

/// `GET /health`.
public struct ServerHealth: Decodable, Sendable, Equatable {
    public var status: String
    public var model: String?
    public var preset: String?
    public var hasMtp: Bool?
    public var prefixCacheEntries: Int?
    public var activeBytes: [String: Double]?
    public var streaming: StreamingStats?

    public var isOK: Bool { status == "ok" }
    public var activeMBPerToken: Double? { activeBytes?["total_mb"] ?? activeBytes?["totalMb"] }
}

/// `timings` object in the final OpenAI SSE chunk.
public struct ServerTimings: Decodable, Sendable, Equatable {
    public var promptTokens: Int?
    public var cachedPrefixTokens: Int?
    public var generatedTokens: Int?
    public var prefillMs: Double?
    public var decodeMs: Double?
    public var ttftMs: Double?
    public var prefillTps: Double?
    public var decodeTps: Double?
    public var tokensPerRound: Double?
    public var acceptanceRate: Double?
    public var proposedDraftTokens: Int?
    public var acceptedDraftTokens: Int?
    public var verificationRounds: Int?
}

public struct ServerUsage: Decodable, Sendable, Equatable {
    public var promptTokens: Int?
    public var completionTokens: Int?
    public var totalTokens: Int?
    public var streaming: StreamingStats?
}

public struct ChatCompletionChunk: Decodable, Sendable, Equatable {
    public struct Delta: Decodable, Sendable, Equatable {
        public var role: String?
        public var content: String?
        public var reasoningContent: String?
    }
    public struct Choice: Decodable, Sendable, Equatable {
        public var index: Int?
        public var delta: Delta?
        public var finishReason: String?
    }
    public struct Telemetry: Decodable, Sendable, Equatable {
        public var streaming: StreamingStats?
    }
    public var id: String?
    public var model: String?
    public var choices: [Choice]
    public var telemetry: Telemetry?
    public var usage: ServerUsage?
    public var timings: ServerTimings?
    public var streaming: StreamingStats?

    public var delta: Delta? { choices.first?.delta }
    public var finishReason: String? { choices.first?.finishReason }
    /// Freshest streaming stats carried anywhere in the chunk.
    public var streamingStats: StreamingStats? { telemetry?.streaming ?? streaming ?? usage?.streaming }
}

public enum SSEEvent: Sendable, Equatable {
    case chunk(ChatCompletionChunk)
    case done
}

public enum SSEParser {
    static let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    /// Parse one SSE line (`data: {...}` / `data: [DONE]`); comments, blank lines and other fields → `nil`.
    public static func parse(line: String) throws -> SSEEvent? {
        let t = line.trimmingCharacters(in: .whitespacesAndNewlines)
        guard t.hasPrefix("data:") else { return nil }
        let payload = t.dropFirst(5).trimmingCharacters(in: .whitespaces)
        if payload == "[DONE]" { return .done }
        guard !payload.isEmpty else { return nil }
        return .chunk(try decoder.decode(ChatCompletionChunk.self, from: Data(payload.utf8)))
    }

    /// Parse a whole SSE body (tests / non-incremental use).
    public static func parse(body: String) throws -> [SSEEvent] {
        try body.components(separatedBy: "\n").compactMap { try parse(line: $0) }
    }

    public static func decodeHealth(_ data: Data) throws -> ServerHealth {
        try decoder.decode(ServerHealth.self, from: data)
    }
}

/// Turns OpenAI SSE chunks into `InferenceEvent`s: splits think tags, estimates live tok/s, maps final timings.
public struct StreamAccumulator: Sendable {
    let start: Date
    var splitter = ThinkTagSplitter()
    var firstTokenAt: Date?
    var reasoningStart: Date?
    var reasoningEnd: Date?
    var chars = 0
    var deltas = 0
    var lastMetricsEmit: Date?
    var final: TurnMetrics?
    var finished = false

    public init(start: Date) { self.start = start }

    var estimatedTokens: Int { max(deltas, Int((Double(chars) / 3.6).rounded())) }

    mutating func pieces(_ ps: [ThinkTagSplitter.Piece], now: Date) -> [InferenceEvent] {
        ps.map {
            switch $0 {
            case .reasoning(let s):
                if reasoningStart == nil { reasoningStart = now }
                return .reasoning(s)
            case .content(let s):
                if reasoningStart != nil && reasoningEnd == nil { reasoningEnd = now }
                return .content(s)
            }
        }
    }

    var reasoningSeconds: Double? {
        guard let s = reasoningStart else { return nil }
        return (reasoningEnd ?? Date()).timeIntervalSince(s)
    }

    public mutating func consume(_ ev: SSEEvent, now: Date) -> [InferenceEvent] {
        guard case .chunk(let ch) = ev else { return [] }
        var out: [InferenceEvent] = []
        if let d = ch.delta {
            if let r = d.reasoningContent, !r.isEmpty {
                if reasoningStart == nil { reasoningStart = now }
                out.append(.reasoning(r)); chars += r.count; deltas += 1
            }
            if let t = d.content, !t.isEmpty {
                if firstTokenAt == nil { firstTokenAt = now }
                chars += t.count; deltas += 1
                out += pieces(splitter.push(t), now: now)
            }
        }
        if let s = ch.streamingStats { out.append(.streaming(s)) }
        if let t = ch.timings {
            var m = TurnMetrics(decodeTokensPerSecond: t.decodeTps ?? 0, ttftMilliseconds: t.ttftMs ?? 0,
                                tokensPerRound: t.tokensPerRound ?? 0, acceptanceRate: t.acceptanceRate,
                                generatedTokens: t.generatedTokens ?? ch.usage?.completionTokens ?? estimatedTokens,
                                promptTokens: t.promptTokens ?? ch.usage?.promptTokens ?? 0, isEstimate: false)
            m.cachedPrefixTokens = t.cachedPrefixTokens.flatMap { $0 > 0 ? $0 : nil }
            m.reasoningSeconds = reasoningSeconds
            final = m
        } else if ch.finishReason == nil, let first = firstTokenAt,
                  lastMetricsEmit.map({ now.timeIntervalSince($0) > 0.25 }) ?? true {
            lastMetricsEmit = now
            let dt = now.timeIntervalSince(first)
            out.append(.metrics(TurnMetrics(decodeTokensPerSecond: dt > 0.05 ? Double(estimatedTokens) / dt : 0,
                                            ttftMilliseconds: first.timeIntervalSince(start) * 1000,
                                            generatedTokens: estimatedTokens, reasoningSeconds: reasoningSeconds,
                                            isEstimate: true)))
        }
        return out
    }

    public mutating func finish(now: Date) -> [InferenceEvent] {
        guard !finished else { return [] }
        finished = true
        var out = pieces(splitter.finish(), now: now)
        if var m = final {
            m.reasoningSeconds = reasoningSeconds
            out.append(.finished(m))
        } else {
            let dt = firstTokenAt.map { now.timeIntervalSince($0) } ?? 0
            out.append(.finished(TurnMetrics(decodeTokensPerSecond: dt > 0 ? Double(estimatedTokens) / dt : 0,
                                             ttftMilliseconds: (firstTokenAt ?? now).timeIntervalSince(start) * 1000,
                                             generatedTokens: estimatedTokens, reasoningSeconds: reasoningSeconds,
                                             isEstimate: true)))
        }
        return out
    }
}

// MARK: - Engine backend protocol

public struct BackendConfiguration: Sendable, Equatable {
    public var modelPath: String
    public var packedExpertsPath: String?
    public var ramBudgetGB: Double?
    public var maxContext: Int
    /// Instant synthetic weights instead of a checkpoint.
    public var demoMode: Bool
    /// Persist prefix KV/recurrent state snapshots to local disk cache (`~/Library/Caches/Chatporteur/Sessions`).
    public var diskSessionCacheEnabled: Bool
    /// Disk session cache cap in bytes (LRU eviction).
    public var diskSessionCacheMaxBytes: Int
    /// Folder of the disk session cache (nil: the default one).
    public var diskSessionCacheDirectory: String?

    public init(modelPath: String, packedExpertsPath: String? = nil, ramBudgetGB: Double? = nil,
                maxContext: Int = 32_768, demoMode: Bool = false,
                diskSessionCacheEnabled: Bool = false,
                diskSessionCacheMaxBytes: Int = 8 * 1_073_741_824,
                diskSessionCacheDirectory: String? = nil) {
        self.modelPath = modelPath; self.packedExpertsPath = packedExpertsPath
        self.ramBudgetGB = ramBudgetGB; self.maxContext = maxContext; self.demoMode = demoMode
        self.diskSessionCacheEnabled = diskSessionCacheEnabled
        self.diskSessionCacheMaxBytes = diskSessionCacheMaxBytes
        self.diskSessionCacheDirectory = diskSessionCacheDirectory
    }

    /// Look for a local checkpoint when launched from dist/, SwiftPM, or an installed app.
    /// Leave the field empty when missing so the inspector prompts for a model folder.
    private static func localModelPath(_ name: String) -> String {
        let fm = FileManager.default
        let checkout = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent()
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        for root in [checkout, cwd, fm.homeDirectoryForCurrentUser] {
            let folder = root.appendingPathComponent("models").appendingPathComponent(name)
            if fm.fileExists(atPath: folder.appendingPathComponent("config.json").path) {
                return folder.path
            }
        }
        return ""
    }

    public static let defaultModelPath = localModelPath("nemochonk-nano-oq2e")
    public static let defaultFlashModelPath = localModelPath("nemochonk-flash-oqh2")
}

public struct BackendInfo: Sendable, Equatable {
    public var modelName: String
    public var hasMTP: Bool
    public var supportsVision: Bool
    public var detail: String
    public var isDemo: Bool
    public var streaming: StreamingStats?

    public init(modelName: String, hasMTP: Bool, detail: String, isDemo: Bool = false,
                supportsVision: Bool = false, streaming: StreamingStats? = nil) {
        self.modelName = modelName; self.hasMTP = hasMTP; self.supportsVision = supportsVision
        self.detail = detail; self.isDemo = isDemo; self.streaming = streaming
    }
}

public struct PromptMessage: Sendable, Equatable {
    public var role: MessageRole
    public var content: String
    public var images: [ImageInput]
    public init(role: MessageRole, content: String, images: [ImageInput] = []) {
        self.role = role; self.content = content; self.images = images
    }
}

/// The six zero-loss Swift + Metal optimizations. None of them touches the official weights or changes greedy
/// output; all apply per request on the already-loaded engine (no reload / offload).
public struct ZeroLossOptimizations: Sendable, Equatable, Codable {
    /// Low-bit screening copy of `lm_head` for MTP drafts + exact 8-bit rescoring (built lazily, freed when off).
    public var fastDraftHead: Bool
    /// Multi-row / expert-grouped 2-bit MoE kernels (FP32 accumulation, numerically equivalent).
    public var fastMoEKernel: Bool
    /// Seam-aware prompt-lookup (n-gram) drafting with wide copy verification.
    public var usePLD: Bool
    /// Confidence-gated early stop of the MTP draft chain.
    public var adaptiveMTP: Bool
    /// `.userInteractive` decode thread + spin-wait command-buffer completion.
    public var lowLatencyScheduling: Bool
    /// HotSession prefix cache: reuse the live / snapshotted KV + recurrent state, prefill only the new suffix.
    public var usePrefixCache: Bool
    /// 2-branch Eagle-2 MTP tree speculation (`[x0, a1..a_m, b1]`): 100% exact greedy, rescues step-1 misses.
    public var treeMTP: Bool

    public init(fastDraftHead: Bool = true, fastMoEKernel: Bool = true, usePLD: Bool = true, adaptiveMTP: Bool = true,
                lowLatencyScheduling: Bool = true, usePrefixCache: Bool = true,
                treeMTP: Bool = false) {
        self.fastDraftHead = fastDraftHead; self.fastMoEKernel = fastMoEKernel; self.usePLD = usePLD
        self.adaptiveMTP = adaptiveMTP; self.lowLatencyScheduling = lowLatencyScheduling
        self.usePrefixCache = usePrefixCache; self.treeMTP = treeMTP
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        func b(_ k: CodingKeys, default def: Bool = true) -> Bool { (try? c.decodeIfPresent(Bool.self, forKey: k)) ?? def }
        self.init(fastDraftHead: b(.fastDraftHead), fastMoEKernel: b(.fastMoEKernel), usePLD: b(.usePLD),
                  adaptiveMTP: b(.adaptiveMTP), lowLatencyScheduling: b(.lowLatencyScheduling),
                  usePrefixCache: b(.usePrefixCache),
                  treeMTP: b(.treeMTP, default: false))
    }

    public static let allOn = ZeroLossOptimizations()
    public static let allOff = ZeroLossOptimizations(fastDraftHead: false, fastMoEKernel: false, usePLD: false,
                                                     adaptiveMTP: false, lowLatencyScheduling: false, usePrefixCache: false,
                                                     treeMTP: false)

    /// Copy these toggles onto engine generation options.
    public func apply(to o: inout GenerationOptions) {
        o.fastDraftHead = fastDraftHead; o.fastMoEKernel = fastMoEKernel; o.usePLD = usePLD
        o.adaptiveMTP = adaptiveMTP; o.lowLatencyScheduling = lowLatencyScheduling
        o.usePrefixCache = usePrefixCache; o.treeMTP = treeMTP
        o.certifiedVerifyHead = fastMoEKernel
        o.autoResidentTreeMTP = fastMoEKernel
        if !fastMoEKernel { o.selfSpeculate = false }
    }
}

public struct InferenceRequest: Sendable, Equatable {
    public var messages: [PromptMessage]
    public var reasoningEffort: ReasoningEffortLevel
    public var temperature: Double
    public var topP: Double
    public var repetitionPenalty: Double
    public var loopBreaker: Bool
    public var maxTokens: Int
    /// The model has to start its answer after this many tokens. Nil: it can reason until `maxTokens`.
    public var reasoningLimit: Int?
    public var speculative: Bool
    public var optimizations: ZeroLossOptimizations
    /// Chat this turn belongs to, so its saved sessions can be deleted together with it.
    public var conversationID: UUID?
    /// Start with the answer: the prompt ends with an empty reasoning block.
    public var skipsReasoning: Bool

    public init(messages: [PromptMessage], reasoningEffort: ReasoningEffortLevel = .high, temperature: Double = 0,
                topP: Double = 1.0, repetitionPenalty: Double = 1.0, loopBreaker: Bool = true,
                maxTokens: Int = 1024, reasoningLimit: Int? = nil, speculative: Bool = true, optimizations: ZeroLossOptimizations = .allOn,
                conversationID: UUID? = nil, skipsReasoning: Bool = false) {
        self.messages = messages; self.reasoningEffort = reasoningEffort; self.temperature = temperature
        self.topP = topP; self.repetitionPenalty = repetitionPenalty; self.loopBreaker = loopBreaker
        self.maxTokens = maxTokens; self.reasoningLimit = reasoningLimit
        self.speculative = speculative; self.optimizations = optimizations
        self.conversationID = conversationID; self.skipsReasoning = skipsReasoning
    }
}

public enum InferenceEvent: Sendable, Equatable {
    case reasoning(String)
    case content(String)
    /// Live (possibly estimated) metrics.
    case metrics(TurnMetrics)
    case streaming(StreamingStats)
    /// Prompt tokens in place so far, those from the prefix cache included. Reaches `total` when the reply begins.
    case promptProgress(processed: Int, total: Int)
    /// Final metrics reported by the backend, and why the reply ended.
    case finished(TurnMetrics, FinishReason = .eos)
}

public enum InferenceError: Error, LocalizedError, Equatable {
    case notLoaded
    case invalidPath(String)

    public var errorDescription: String? {
        switch self {
        case .notLoaded: return "No model is loaded."
        case .invalidPath(let p): return "Path not found: \(p)"
        }
    }
}

public protocol InferenceBackend: AnyObject, Sendable {
    func load(_ config: BackendConfiguration) async throws -> BackendInfo
    func unload() async
    func stream(_ request: InferenceRequest) async -> AsyncThrowingStream<InferenceEvent, Error>
    /// Process the history in `request` ahead of the user's next message, and the images attached to that message so far, so
    /// that the next request only has the rest to read. Returns when done or soon after the calling task is cancelled.
    func prepareNextTurn(_ request: InferenceRequest, images: [ImageInput]) async
    /// End the reasoning of the running reply, so that the answer starts.
    func answerNow()
    /// Call before a request that `stream` doesn't see (one from an API client): keeps what Retry in the prepared chat needs.
    func keepRetryState()
    /// Returns the live in-process engine when loaded (used to attach the shared Local API Server; nil for mocks).
    func loadedEngine() async -> (engine: MistralEngine, modelName: String)?
    /// Hot-swap a LoRA adapter without reloading the base model. Passing `nil` disables LoRA.
    func applyLoRA(path: String?, scale: Float) async throws -> LoadedLoRASummary?
}

public extension InferenceBackend {
    func loadedEngine() async -> (engine: MistralEngine, modelName: String)? { nil }
    func prepareNextTurn(_ request: InferenceRequest, images: [ImageInput]) async {}
    func answerNow() {}
    func keepRetryState() {}
    func applyLoRA(path: String?, scale: Float) async throws -> LoadedLoRASummary? { nil }
}

/// Keeps Retry fast in a chat whose next turn was prepared.
///
/// Retry starts from a snapshot of the state before the reply. The engine has it as its rewind point, which the next
/// request of another chat replaces, and as the chat's saved session, which the prepared, longer state replaces once
/// another request displaces it. Without preparation the session would stay. So before another chat or an API client gets
/// its turn, the snapshot is also stored as a checkpoint, which only newer checkpoints push out. It copies no data.
private final class RetryState: @unchecked Sendable {
    private let lock = NSLock()
    private var prepared: (pool: HotSessionPool, prompt: MultimodalPrompt, requireMTP: Bool, owner: UUID?)?

    func set(_ pool: HotSessionPool, prompt: MultimodalPrompt, requireMTP: Bool, owner: UUID?) {
        lock.withLock { prepared = (pool, prompt, requireMTP, owner) }
    }

    /// Call before a request of the chat `owner`, or of an API client (nil).
    func keep(for owner: UUID?) {
        guard let p = lock.withLock({ () -> (pool: HotSessionPool, prompt: MultimodalPrompt, requireMTP: Bool, owner: UUID?)? in
            defer { prepared = nil }
            return prepared
        }), owner == nil || p.owner != owner else { return }
        if var s = p.pool.bestMatch(for: p.prompt.tokens, mediaSpans: p.prompt.images.map(\.span), requireMTP: p.requireMTP),
           s.kind != .checkpoint {
            s.kind = .checkpoint
            p.pool.insert(s)
        }
    }
}

// MARK: - Pure Swift + Metal backend

public actor NativeMetalInferenceClient: InferenceBackend {
    private var engine: MistralEngine?
    private var loadedModelName = ""
    private var isDemo = false
    private nonisolated let retryState = RetryState()
    /// Ends the reasoning of the newest reply.
    private nonisolated let reasoningStop = Mutex(ReasoningStop())

    public init() {}

    /// Tests only: start with a loaded engine.
    init(engine: MistralEngine, modelName: String) {
        self.engine = engine
        loadedModelName = modelName
    }

    public func loadedEngine() async -> (engine: MistralEngine, modelName: String)? {
        engine.map { ($0, loadedModelName) }
    }

    public func load(_ c: BackendConfiguration) async throws -> BackendInfo {
        engine?.releaseResources()
        engine = nil
        loadedModelName = ""
        if c.demoMode {
            let e = try await Task.detached(priority: .userInitiated) { () throws -> MistralEngine in
                let ctx = try MetalContext.shared()
                let cfg = MistralModelConfig.synthetic(pattern: "M-M*EMEM*E", hidden: 512, vocab: 4096, experts: 64, topK: 4)
                let store = try SyntheticCheckpoint.build(config: cfg, context: ctx)
                var o = EngineOptions()
                o.maxContext = 2048
                return try MistralEngine(config: cfg, weights: store, options: o, context: ctx)
            }.value
            engine = e
            loadedModelName = "synthetic-demo"
            isDemo = true
            return BackendInfo(modelName: "Synthetic Demo", hasMTP: e.hasMTP,
                               detail: "In-process Swift+Metal · \(e.config.layerSpecs.count) synthetic layers", isDemo: true)
        }
        guard FileManager.default.fileExists(atPath: c.modelPath) else { throw InferenceError.invalidPath(c.modelPath) }
        var o = EngineOptions()
        o.maxContext = max(1024, c.maxContext)
        o.diskSessionCacheEnabled = c.diskSessionCacheEnabled
        o.diskSessionCacheMaxBytes = c.diskSessionCacheMaxBytes
        o.diskSessionCacheKeepsSharedLimit = true   // `AppState` sets the limit when the user moves the slider
        o.diskSessionCacheDirectory = c.diskSessionCacheDirectory
        if let p = c.packedExpertsPath, !p.isEmpty {
            o.packedExpertsDirectory = p
            o.ramBudgetGB = c.ramBudgetGB
            o.earlyLayerBoost = 1.5
        }
        let opts = o
        let path = c.modelPath
        // A detached task doesn't hear that its creator was cancelled.
        let cancelled = PackCancelFlag()
        let e = try await withTaskCancellationHandler {
            try await Task.detached(priority: .userInitiated) {
                try MistralEngine.load(modelDirectory: path, options: opts, isCancelled: { cancelled.isSet })
            }.value
        } onCancel: { cancelled.set() }
        let name = URL(fileURLWithPath: path).lastPathComponent
        engine = e
        loadedModelName = name
        isDemo = false
        let streamed = e.streamedLayerCount
        let ctxText = AppState.contextLabel(opts.maxContext)
        return BackendInfo(modelName: name, hasMTP: e.hasMTP,
                           detail: "In-process Swift+Metal · \(e.config.layerSpecs.count) layers · \(ctxText) ctx" +
                               (e.supportsVision ? " · vision" : "") +
                               (streamed > 0 ? " · \(streamed) NVMe-streamed (\(e.plannedHotSlots) hot/layer)" : "") +
                               " · " + Self.weightSummary(e.weightMemory),
                           supportsVision: e.supportsVision,
                           streaming: streamed > 0 ? Self.initialStreaming(e) : nil)
    }

    /// e.g. `35.4 GB weights (22.7 GB aligned copy + 12.7 GB mmap)`.
    static func weightSummary(_ w: MistralEngine.WeightMemory) -> String {
        func gb(_ b: Int) -> String { String(format: "%.1f GB", Double(b) / 1e9) }
        if w.mappedBytes == 0 { return "\(gb(w.totalBytes)) weights" }
        if w.copiedBytes == 0 { return "\(gb(w.totalBytes)) weights (zero-copy mmap)" }
        return "\(gb(w.totalBytes)) weights (\(gb(w.copiedBytes)) aligned copy + \(gb(w.mappedBytes)) mmap)"
    }

    public func unload() async {
        engine?.releaseResources()
        engine = nil
        loadedModelName = ""
        isDemo = false
    }

    public static func metrics(_ t: TelemetrySnapshot, final: Bool) -> TurnMetrics {
        var m = TurnMetrics(decodeTokensPerSecond: t.decodeTokensPerSecond, ttftMilliseconds: t.prefillSeconds * 1000,
                            tokensPerRound: t.tokensPerRound, acceptanceRate: t.mtpDrafted > 0 ? t.acceptanceRate : nil,
                            generatedTokens: t.generatedTokens, promptTokens: t.promptTokens, isEstimate: !final)
        m.cachedPrefixTokens = t.cachedPrefixTokens > 0 ? t.cachedPrefixTokens : nil
        m.prefixCacheSource = t.prefixCacheSource.isEmpty ? nil : t.prefixCacheSource
        if t.imageCount > 0 {
            m.imageCount = t.imageCount
            m.visionEncodeMilliseconds = t.visionEncodeSeconds * 1000
        }
        if t.pldRounds > 0 {
            m.pldRounds = t.pldRounds
            m.pldDrafted = t.pldDrafted
            m.pldAccepted = t.pldAccepted
        }
        return m
    }

    /// Generation options for a request: sampling + speculation + anti-repetition + zero-loss toggles.
    static func generationOptions(for r: InferenceRequest) -> GenerationOptions {
        let temp = max(0, Float(r.temperature))
        let seed: UInt64 = temp > 0 ? UInt64.random(in: 1...UInt64.max) : 0
        var o = GenerationOptions(maxTokens: max(1, r.maxTokens), temperature: temp,
                                  topP: Float(min(max(r.topP, 0.05), 1.0)), seed: seed,
                                  reasoningEffort: r.reasoningEffort.core, useMTP: r.speculative,
                                  repetitionPenalty: Float(max(1.0, r.repetitionPenalty)),
                                  loopBreaker: r.loopBreaker)
        o.reasoningLimit = r.reasoningLimit
        r.optimizations.apply(to: &o)
        // "Speculative MTP + PLD" off means plain serial decode: no prompt-lookup or self-spec drafts either.
        if !r.speculative { o.usePLD = false; o.selfSpeculate = false }
        o.telemetryInterval = 8
        o.sessionOwner = r.conversationID?.uuidString
        return o
    }

    /// LFRU stats for the HUD. `CacheMetrics` sums slots over layers; the HUD shows hot slots *per layer*.
    public static func streaming(_ t: TelemetrySnapshot, totalExperts: Int, layers: Int = 1, coldSlots: Int = 0) -> StreamingStats? {
        guard let c = t.expertCache else { return nil }
        let n = max(1, layers)
        return StreamingStats(enabled: true, layers: layers, hotSlots: c.slots / n, coldSlots: coldSlots,
                              totalExperts: totalExperts, hits: c.hits, misses: c.misses,
                              hitRate: c.hitRate, promotions: c.promotions, evictions: c.evictions, coldLoads: c.misses,
                              nvmeBytesRead: t.streamedBytes, nvmeMbRead: Double(t.streamedBytes) / 1e6,
                              ioMs: t.streamedGBps > 0 ? Double(t.streamedBytes) / (t.streamedGBps * 1e9) * 1000 : 0)
    }

    static func initialStreaming(_ e: MistralEngine) -> StreamingStats {
        StreamingStats(enabled: true, layers: e.streamedLayerCount, hotSlots: e.plannedHotSlots,
                       coldSlots: e.plannedColdSlots, totalExperts: e.config.nRoutedExperts)
    }

    /// Canned Markdown streamed word-by-word in demo mode, paced by real Metal decode steps.
    static let demoReasoning = """
    The user is running the synthetic demo engine. I should explain what is happening: real Metal kernels \
    are executing a tiny randomly initialised NemoChonk-style network, so the token ids are meaningless, but \
    the timing, MTP speculation and telemetry are genuine.
    """
    static let demoAnswer = """
    ## Synthetic demo mode

    This reply is paced by **real Swift + Metal decode steps** of a tiny randomly initialised model, so the \
    *timing* is genuine while the words are canned.

    - Every word below corresponds to one sampled token
    - MTP speculative rounds and acceptance are measured live
    - Load a real checkpoint in the Inspector for actual answers and the Local API Server

    ```swift
    let engine = try MistralEngine.load(modelDirectory: path)
    for try await event in engine.generate(messages: chat) {
        print(event)
    }
    ```

    Disable **Synthetic demo weights** in the Inspector to load the full 95B model.
    """

    public func stream(_ r: InferenceRequest) async -> AsyncThrowingStream<InferenceEvent, Error> {
        guard let engine else { return AsyncThrowingStream { $0.finish(throwing: InferenceError.notLoaded) } }
        retryState.keep(for: r.conversationID)
        var o = Self.generationOptions(for: r)
        let stop = ReasoningStop()
        reasoningStop.withLock { $0 = stop }
        o.reasoningStop = stop
        let demo = isDemo
        let upstream: AsyncThrowingStream<GenerationEvent, Error>
        var demoWords: [String] = []
        var demoReasoningCount = 0
        if demo {
            let reasoningWords = Self.splitWords(Self.demoReasoning)
            demoWords = reasoningWords + Self.splitWords(Self.demoAnswer)
            demoReasoningCount = reasoningWords.count
            o.maxTokens = min(o.maxTokens, demoWords.count)
            o.stopOnEOS = false
            let prompt = r.messages.flatMap { Array($0.content.utf8.prefix(256)) }.map { Int($0) % 4096 }
            upstream = engine.generate(promptTokens: prompt.isEmpty ? [1] : Array(prompt.suffix(512)), options: o)
        } else {
            if let tok = engine.tokenizer,
               var prompt = try? Self.encode(r.messages, tokenizer: tok, config: engine.config, options: &o) {
                if r.skipsReasoning, let open = tok.thinkStartId, let close = tok.thinkEndId { prompt.tokens += [open, close] }
                upstream = engine.generate(prompt: prompt, options: o)
            } else {
                upstream = engine.generate(messages: Self.chat(r.messages), options: o)
            }
        }
        let words = demoWords, nReason = demoReasoningCount
        let totalExperts = engine.config.nRoutedExperts
        let streamedLayers = engine.streamedLayerCount
        let coldSlots = engine.plannedColdSlots
        return AsyncThrowingStream { continuation in
            let task = Task {
                var reasoningStart: Date?
                var reasoningEnd: Date?
                var tokenIndex = 0
                func reasoningSeconds() -> Double? {
                    reasoningStart.map { (reasoningEnd ?? Date()).timeIntervalSince($0) }
                }
                do {
                    for try await ev in upstream {
                        switch ev {
                        case .token where demo:
                            guard tokenIndex < words.count else { break }
                            let w = words[tokenIndex]
                            if tokenIndex < nReason {
                                if reasoningStart == nil { reasoningStart = Date() }
                                continuation.yield(.reasoning(w))
                            } else {
                                if reasoningStart != nil && reasoningEnd == nil { reasoningEnd = Date() }
                                continuation.yield(.content(w))
                            }
                            tokenIndex += 1
                        case .reasoning(let s) where !demo:
                            if reasoningStart == nil { reasoningStart = Date() }
                            continuation.yield(.reasoning(s))
                        case .content(let s) where !demo:
                            if reasoningStart != nil && reasoningEnd == nil { reasoningEnd = Date() }
                            continuation.yield(.content(s))
                        case .toolCall(let tc) where !demo:
                            if reasoningStart != nil && reasoningEnd == nil { reasoningEnd = Date() }
                            continuation.yield(.content(Self.formatToolCall(tc)))
                        case .incompleteToolCall(let name, let arguments) where !demo:
                            if reasoningStart != nil && reasoningEnd == nil { reasoningEnd = Date() }
                            continuation.yield(.content(Self.formatIncompleteToolCall(name: name, arguments: arguments)))
                        case .telemetry(let t):
                            if let s = Self.streaming(t, totalExperts: totalExperts, layers: streamedLayers,
                                                      coldSlots: coldSlots) { continuation.yield(.streaming(s)) }
                            var m = Self.metrics(t, final: false)
                            m.reasoningSeconds = reasoningSeconds()
                            continuation.yield(.metrics(m))
                        case .promptProgress(let processed, let total):
                            continuation.yield(.promptProgress(processed: processed, total: total))
                        case .promptProcessed(let tokens, _):
                            continuation.yield(.promptProgress(processed: tokens, total: tokens))
                        case .finished(let reason, let t):
                            if let s = Self.streaming(t, totalExperts: totalExperts, layers: streamedLayers,
                                                      coldSlots: coldSlots) { continuation.yield(.streaming(s)) }
                            var m = Self.metrics(t, final: true)
                            m.reasoningSeconds = reasoningSeconds()
                            // The demo's reply is as long as its canned text, which is no limit worth reporting.
                            continuation.yield(.finished(m, demo && reason == .maxTokens ? .eos : reason))
                        default:
                            break
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private static func chat(_ messages: [PromptMessage]) -> [ChatporteurCore.ChatMessage] {
        messages.map { m in
            switch m.role {
            case .system: return .system(m.content)
            case .user: return .user(m.content, images: m.images)
            case .assistant: return .assistant(m.content)
            }
        }
    }

    /// Tokens of a request. Also asks for a checkpoint after the system prompt, which other chats can start from.
    static func encode(_ messages: [PromptMessage], tokenizer tok: TekkenTokenizer, config: MistralModelConfig,
                       options o: inout GenerationOptions) throws -> MultimodalPrompt {
        let chat = chat(messages)
        let prompt = try tok.encodeMultimodalChat(chat, config: config, reasoningEffort: o.reasoningEffort)
        if let sysLen = tok.systemPrefixTokenCount(chat, reasoningEffort: o.reasoningEffort),
           sysLen >= 64 && sysLen < prompt.tokens.count {
            o.checkpointPositions.append(sysLen)
        }
        return prompt
    }

    // MARK: Preparing the next turn

    /// What is known of the prompt that follows `messages`: everything up to the text of the next user message, whose
    /// `images` come before it.
    static func knownPrefix(ofTurnAfter messages: [PromptMessage], images: [ImageInput] = [], tokenizer: TekkenTokenizer,
                            config: MistralModelConfig, options o: inout GenerationOptions) throws -> MultimodalPrompt {
        let next = try encode(messages + [PromptMessage(role: .user, content: "", images: images)], tokenizer: tokenizer,
                              config: config, options: &o)
        return MultimodalPrompt(tokens: next.tokens.dropLast(), images: next.images)   // without [/INST]
    }

    /// Where the engine's live state is left. The engine reads a prompt in chunks that can end at any multiple of `chunk`, and
    /// treats the last tokens (from a multiple of 8) differently to keep a snapshot for Retry. Stopping at the last regular
    /// chunk end leaves exactly the state the next request would have had there, so its reply can't differ, and doesn't
    /// replace that snapshot.
    static func preparedLength(_ prompt: MultimodalPrompt, chunk: Int) -> Int {
        (prompt.tokens.count - 1) / 8 * 8 / chunk * chunk
    }

    public func prepareNextTurn(_ r: InferenceRequest, images: [ImageInput] = []) async {
        guard let engine, let tok = engine.tokenizer, !isDemo, r.optimizations.usePrefixCache else { return }
        let cancelled = PackCancelFlag()
        let retryState = retryState
        await withTaskCancellationHandler {
            await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
                DispatchQueue.global(qos: .userInitiated).async {
                    defer { done.resume() }
                    // The same options as the next request, because other ones could make the state useless to it. Only how
                    // the CPU waits for the GPU is changed: nobody is waiting for this, so it needn't spin.
                    var o = Self.generationOptions(for: r)
                    o.lowLatencyScheduling = false
                    o.maxTokens = 1
                    var ignored = o
                    let images = engine.supportsVision ? images : []
                    let hasHistory = r.messages.contains { $0.role == .user }
                    let asked = r.messages.last?.role == .assistant ? Array(r.messages.dropLast()) : r.messages
                    guard let prompt = try? Self.knownPrefix(ofTurnAfter: r.messages, images: images, tokenizer: tok,
                                                             config: engine.config, options: &o),
                          prompt.tokens.count < engine.contextLimit else { return }
                    let target = Self.preparedLength(prompt, chunk: MistralEngine.blockRows)
                    if hasHistory {
                        guard let retry = try? Self.encode(asked, tokenizer: tok, config: engine.config, options: &ignored),
                              // The snapshot for Retry already covers a very short answer.
                              target > Self.preparedLength(retry, chunk: 8), !cancelled.isSet else { return }
                        retryState.set(engine.sessionPool, prompt: retry, requireMTP: o.useMTP && engine.hasMTP, owner: r.conversationID)
                    }
                    if !images.isEmpty {
                        guard let history = try? Self.knownPrefix(ofTurnAfter: r.messages, tokenizer: tok, config: engine.config,
                                                                  options: &ignored) else { return }
                        o.draft = .init(start: history.tokens.count, keepsHistory: hasHistory)
                    }
                    var processed = 0
                    _ = try? engine.generateTokens(prompt: prompt, options: o,
                                                   isCancelled: { cancelled.isSet || processed >= target }) { event in
                        if case .promptProgress(let n, _) = event { processed = n }
                    }
                }
            }
        } onCancel: { cancelled.set() }
    }

    public nonisolated func answerNow() { reasoningStop.withLock { $0.request() } }

    public nonisolated func keepRetryState() { retryState.keep(for: nil) }

    public func applyLoRA(path: String?, scale: Float) async throws -> LoadedLoRASummary? {
        guard let engine else { return nil }
        guard let path, !path.isEmpty else {
            try engine.setLoRA(nil, scale: 0)
            return nil
        }
        let cfg = engine.config
        let ctx = engine.context
        let adapter = try await Task.detached(priority: .userInitiated) {
            try LoadedLoRAAdapter.load(directory: path, config: cfg, context: ctx, requireComplete: true)
        }.value
        try engine.setLoRA(adapter, scale: scale)
        return adapter.summary
    }

    /// Markdown rendering of a model tool call for the chat transcript (nothing is dropped: malformed arguments
    /// are shown as repaired / raw JSON).
    public static func formatToolCall(_ tc: ChatporteurCore.ToolCall) -> String {
        var args = tc.argumentsJSON
        if let d = try? JSONSerialization.data(withJSONObject: tc.argumentsObject,
                                               options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]) {
            args = String(decoding: d, as: UTF8.self)
        }
        return "\n\n**Tool call** `\(tc.name)`\n\n```json\n\(args)\n```\n"
    }

    /// Markdown for a call the reply was cut off in. It shows the text the model wrote, unrepaired.
    public static func formatIncompleteToolCall(name: String, arguments: String) -> String {
        "\n\n**Tool call cut off**" + (name.isEmpty ? "" : " `\(name)`")
            + "\n\nThe reply ended before the model finished this call."
            + (arguments.isEmpty ? "" : "\n\n```json\n\(arguments)\n```") + "\n"
    }

    /// Split into word tokens that keep their trailing whitespace/newlines so concatenation is lossless.
    static func splitWords(_ s: String) -> [String] {
        var out: [String] = []
        var cur = ""
        for ch in s {
            if ch.isWhitespace { cur.append(ch) } else {
                if let last = cur.last, last.isWhitespace { out.append(cur); cur = "" }
                cur.append(ch)
            }
        }
        if !cur.isEmpty { out.append(cur) }
        return out
    }
}
