import Foundation
import ChatporteurCore
import Observation

public enum LoadState: Equatable, Sendable {
    case idle
    case loading(String)
    case ready(BackendInfo)
    case failed(String)

    public var isReady: Bool { if case .ready = self { return true }; return false }
    public var isLoading: Bool { if case .loading = self { return true }; return false }
    public var info: BackendInfo? { if case .ready(let i) = self { return i }; return nil }
}

public enum APIServerStatus: Equatable, Sendable {
    case stopped
    case running(port: Int, requests: Int)
    case failed(String)

    public var isRunning: Bool { if case .running = self { return true }; return false }
    public var port: Int? { if case .running(let p, _) = self { return p }; return nil }
    public var requests: Int { if case .running(_, let n) = self { return n }; return 0 }
}

public struct PendingImageAttachment: Sendable, Equatable, Identifiable {
    public let id: UUID
    public let input: ImageInput
    public let width: Int
    public let height: Int
    public let displayName: String

    public init(id: UUID = UUID(), input: ImageInput, width: Int, height: Int, displayName: String) {
        self.id = id; self.input = input; self.width = width; self.height = height; self.displayName = displayName
    }
}

/// A message sent while the model was busy. It goes out on its own once the model is free.
public struct QueuedMessage: Sendable, Equatable, Identifiable {
    public let id: UUID
    /// Chat it was written in, and will be sent in.
    public let conversationID: UUID
    public let text: String
    public let attachments: [PendingImageAttachment]
    /// Reason differently about this message than the setting says.
    public let reasoning: ReasoningOverride?

    public init(id: UUID = UUID(), conversationID: UUID, text: String, attachments: [PendingImageAttachment] = [],
                reasoning: ReasoningOverride? = nil) {
        self.id = id; self.conversationID = conversationID; self.text = text; self.attachments = attachments
        self.reasoning = reasoning
    }
}

public enum ReasoningOverride: Sendable, Equatable {
    /// Answer right away.
    case skip
    case effort(ReasoningEffortLevel)
}

/// How much of the prompt of the running reply has been processed.
public struct PromptProgress: Sendable, Equatable {
    public let processed: Int
    public let total: Int
    /// Tokens that were in the prefix cache and took no time.
    public let cached: Int

    public init(processed: Int, total: Int, cached: Int) {
        self.processed = processed; self.total = total; self.cached = cached
    }

    /// Done part of the work, so a mostly cached prompt starts at 0 as well.
    public var fraction: Double {
        total > cached ? min(1, max(0, Double(processed - cached) / Double(total - cached))) : 1
    }
    /// Shorter prompts are over before a progress bar could be read.
    public var isWorthShowing: Bool { total - cached >= 128 && processed < total }
}

/// Live context window occupancy for the active conversation and unsent composer draft.
public struct ContextWindowUsage: Sendable, Equatable {
    /// Tokens occupied by the active conversation (live prompt + generated while streaming, or retained history when idle).
    public var conversationTokens: Int
    /// Tokens in the unsent composer draft (text + pending image attachments + prompt framing).
    public var draftTokens: Int
    /// Active KV-cache context window capacity (`2048` in demo mode, `loadedConfiguration?.maxContext` when loaded, else `maxContext`).
    public var limitTokens: Int
    /// Peak KV-cache tokens used during the most recent finished turn (`promptTokens + generatedTokens`, including `[THINK]` trace).
    public var lastTurnPeakTokens: Int?
    /// True when counts come from the loaded `TekkenTokenizer` or backend `TurnMetrics` rather than offline estimation.
    public var isExact: Bool

    public init(conversationTokens: Int = 0, draftTokens: Int = 0, limitTokens: Int = 32_768,
                lastTurnPeakTokens: Int? = nil, isExact: Bool = false) {
        self.conversationTokens = max(0, conversationTokens)
        self.draftTokens = max(0, draftTokens)
        self.limitTokens = max(1, limitTokens)
        self.lastTurnPeakTokens = lastTurnPeakTokens
        self.isExact = isExact
    }

    public var usedTokens: Int { conversationTokens + draftTokens }
    public var remainingTokens: Int { max(0, limitTokens - usedTokens) }
    public var fraction: Double { limitTokens > 0 ? Double(usedTokens) / Double(limitTokens) : 0 }
    public var clampedFraction: Double { min(max(fraction, 0), 1) }
    public var isOverflow: Bool { limitTokens > 0 && usedTokens >= limitTokens }
}

/// Memoizes per-message and draft token counts on `@MainActor` without triggering `@Observable` mutations.
@MainActor
private final class TokenCountCache {
    private weak var lastTokenizer: TekkenTokenizer?
    private var messageCache: [UUID: (utf8Count: Int, tokens: Int)] = [:]
    private var systemCache: (text: String, tokens: Int)?
    private var draftCache: (text: String, tokens: Int)?
    private var settingsCache: [ReasoningEffortLevel: Int] = [:]
    private var controlCounts: (bos: Int, eos: Int, sysWrap: Int, instWrap: Int, thinkWrap: Int) = (1, 1, 2, 2, 2)

    func sync(tokenizer: TekkenTokenizer?) {
        guard lastTokenizer !== tokenizer else { return }
        lastTokenizer = tokenizer
        messageCache.removeAll(keepingCapacity: true)
        systemCache = nil
        draftCache = nil
        settingsCache.removeAll(keepingCapacity: true)
        if let t = tokenizer {
            controlCounts = (
                bos: t.encode(t.bosToken).count,
                eos: t.encode(t.eosToken).count,
                sysWrap: t.encode("[SYSTEM_PROMPT]").count + t.encode("[/SYSTEM_PROMPT]").count,
                instWrap: t.encode("[INST]").count + t.encode("[/INST]").count,
                thinkWrap: t.encode("[THINK]").count + t.encode("[/THINK]").count
            )
        } else {
            controlCounts = (1, 1, 2, 2, 2)
        }
    }

    var controls: (bos: Int, eos: Int, sysWrap: Int, instWrap: Int, thinkWrap: Int) { controlCounts }

    func modelSettingsTokens(effort: ReasoningEffortLevel, tokenizer: TekkenTokenizer?) -> Int {
        if let hit = settingsCache[effort] { return hit }
        let tag = "[MODEL_SETTINGS]{\"reasoning_effort\": \"\(effort.templateValue)\"}[/MODEL_SETTINGS]"
        let n = tokenizer?.encode(tag).count ?? 10
        settingsCache[effort] = n
        return n
    }

    func messageTokens(id: UUID, text: String, tokenizer: TekkenTokenizer?) -> Int {
        guard !text.isEmpty else { return 0 }
        if let hit = messageCache[id], hit.utf8Count == text.utf8.count { return hit.tokens }
        let n = countText(text, tokenizer: tokenizer)
        if messageCache.count > 4096 { messageCache.removeAll(keepingCapacity: true) }
        messageCache[id] = (text.utf8.count, n)
        return n
    }

    func systemTokens(_ text: String, tokenizer: TekkenTokenizer?) -> Int {
        guard !text.isEmpty else { return 0 }
        if let hit = systemCache, hit.text == text { return hit.tokens }
        let n = countText(text, tokenizer: tokenizer)
        systemCache = (text, n)
        return n
    }

    func draftTokens(_ text: String, tokenizer: TekkenTokenizer?) -> Int {
        guard !text.isEmpty else { return 0 }
        if let hit = draftCache, hit.text == text { return hit.tokens }
        let n = countText(text, tokenizer: tokenizer)
        draftCache = (text, n)
        return n
    }

    func countText(_ text: String, tokenizer: TekkenTokenizer?) -> Int {
        guard !text.isEmpty else { return 0 }
        if let tokenizer { return tokenizer.encodeText(text).count }
        return max(1, Int((Double(text.utf8.count) / 3.8).rounded()))
    }
}

public struct StarterPrompt: Identifiable, Sendable, Equatable {
    public var id: String { title }
    public var category: String
    public var symbol: String
    public var title: String
    public var prompt: String
    /// These are often the first thing people try, and Nano can reason about them for over a minute, even at low effort,
    /// or until it reaches the token limit. So most of them skip it.
    public var reasoning = ReasoningOverride.skip
}

/// How many MoE layers `Pack Experts` writes (first N trunk MoE layers; more layers = more RAM saved, more disk).
public enum NVMePackScope: String, Codable, CaseIterable, Sendable, Identifiable {
    case quick4, half, all
    public var id: String { rawValue }

    public func layers(from all: [Int]) -> [Int] {
        switch self {
        case .quick4: return Array(all.prefix(4))
        case .half: return Array(all.prefix((all.count + 1) / 2))
        case .all: return all
        }
    }

    public func label(totalLayers n: Int) -> String {
        let total = n > 0 ? n : 28
        switch self {
        case .quick4: return "\(min(4, total)) layers"
        case .half: return "\((total + 1) / 2) layers"
        case .all: return "All \(total)"
        }
    }
}

public enum PackState: Equatable, Sendable {
    case idle
    case packing(completed: Int, total: Int, layer: Int, bytesWritten: Int64)
    case failed(String)
}

/// Packed-experts cache folder status (header + `manifest.json` + free-disk probe).
public struct PackedCacheStatus: Equatable, Sendable {
    public let directory: String
    public let packedLayerCount: Int
    public let totalMoELayerCount: Int
    public let packedBytes: Int64
    public let estimatedFullBytes: Int64
    public let freeDiskBytes: Int64
    public let suggestedHotSlots: Int
    /// Estimated unified-memory footprint with `suggestedHotSlots`: resident weights + expert slabs + headroom
    /// (0 = unknown). Above the RAM budget when too few layers are packed to reach it.
    public let estimatedFootprintBytes: Int64
    public let budgetFeasible: Bool

    public init(directory: String, packedLayerCount: Int, totalMoELayerCount: Int, packedBytes: Int64,
                estimatedFullBytes: Int64, freeDiskBytes: Int64, suggestedHotSlots: Int, estimatedFootprintBytes: Int64 = 0,
                budgetFeasible: Bool = true) {
        self.directory = directory; self.packedLayerCount = packedLayerCount; self.totalMoELayerCount = totalMoELayerCount
        self.packedBytes = packedBytes; self.estimatedFullBytes = estimatedFullBytes; self.freeDiskBytes = freeDiskBytes
        self.suggestedHotSlots = suggestedHotSlots
        self.estimatedFootprintBytes = estimatedFootprintBytes
        self.budgetFeasible = budgetFeasible
    }

    public var isPacked: Bool { packedLayerCount > 0 }
}

final class PackCancelFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false
    func set() { lock.lock(); value = true; lock.unlock() }
    var isSet: Bool { lock.lock(); defer { lock.unlock() }; return value }
}

/// Thread-safe snapshot of live Inspector settings read by `LocalHTTPServer` worker threads on each API request.
private final class LiveAPIOptionsBox: @unchecked Sendable {
    private let lock = NSLock()
    private var optimizations: ZeroLossOptimizations = .allOn
    private var speculative = true
    private var repetitionPenalty: Float = 1.0
    private var loopBreaker = true
    private var effort: ReasoningEffort = .high
    private var maxTokens = 4_096

    func update(optimizations: ZeroLossOptimizations, speculative: Bool, effort: ReasoningEffort, maxTokens: Int,
                repetitionPenalty: Double = 1.0, loopBreaker: Bool = true) {
        lock.lock()
        self.optimizations = optimizations
        self.speculative = speculative
        self.effort = effort
        self.maxTokens = maxTokens
        self.repetitionPenalty = Float(max(1.0, repetitionPenalty))
        self.loopBreaker = loopBreaker
        lock.unlock()
    }

    /// Defaults for what a request leaves out.
    func apply(to c: inout LocalServerConfig) {
        lock.lock(); defer { lock.unlock() }
        c.useMTP = speculative
        c.usePrefixCache = optimizations.usePrefixCache
        c.defaultEffort = effort
        c.defaultMaxTokens = max(maxTokens, 4096)
    }

    func apply(to o: inout GenerationOptions) {
        lock.lock()
        let opt = optimizations
        let spec = speculative
        let rep = repetitionPenalty
        let lb = loopBreaker
        lock.unlock()
        opt.apply(to: &o)
        if !spec {
            o.useMTP = false
            o.usePLD = false
            o.selfSpeculate = false
        }
        if o.repetitionPenalty <= 1.0 && rep > 1.0 { o.repetitionPenalty = rep }
        if !lb { o.loopBreaker = false }
    }
}

/// The background work for the next turn, which any other request interrupts. API requests arrive on server threads.
private final class NextTurnPreparation: @unchecked Sendable {
    private let lock = NSLock()
    private var task: Task<Void, Never>?
    private var chat: UUID?
    private var _apiRequests = 0
    /// API requests that have arrived so far.
    var apiRequests: Int { lock.withLock { _apiRequests } }

    /// Does nothing if API requests have arrived since `apiRequests` was read. An API client that is using the model would
    /// lose more than the chat gains.
    func start(in chat: UUID, since apiRequests: Int, _ work: @escaping @Sendable () async -> Void) {
        lock.withLock {
            guard apiRequests == _apiRequests else { return }
            task?.cancel()
            task = Task(operation: work)
            self.chat = chat
        }
    }
    func cancel() { lock.withLock { task?.cancel(); task = nil } }
    func cancel(in id: UUID) { lock.withLock { if chat == id { task?.cancel(); task = nil } } }
    func apiRequestArrived() { lock.withLock { _apiRequests += 1; task?.cancel(); task = nil } }
}

/// Top-level center workspace view in the main Chatporteur window.
public enum WorkspaceTab: String, Sendable, Equatable {
    case chat
    case wardrobe
}

/// Root observable state for the whole app (unified pure Swift 6 + Metal engine + shared embedded API server).
@Observable @MainActor
public final class AppState {
    // MARK: Conversations
    public private(set) var conversations: [ConversationRecord] = []
    public var selectedConversationID: UUID? {
        didSet { if selectedConversationID != oldValue { prepareAttachedImages() } }
    }
    public var searchText = ""

    public let downloads: ModelDownloads
    public let adapters: AdapterDownloads
    public let voxtral: VoxtralDownload
    public let flashVision: FlashVisionDownload
    public let dictation: Dictation
    public var activeTab: WorkspaceTab = .chat {
        didSet { if activeTab != .chat { composerDidDisappear() } }
    }

    public func openWardrobe() { activeTab = .wardrobe }
    public func showChat(for model: ChatModel? = nil) {
        if let model, model != selectedModel {
            guard canSwitchModels else { return }
            selectModel(model)
        }
        activeTab = .chat
    }

    // MARK: Runtime LoRA adapters (per-model, persisted)
    public private(set) var selectedAdapterID: String? = nil
    public var adapterScale: Double = 1.0 {
        didSet {
            let clamped = min(max(adapterScale, 0.0), 1.5)
            if adapterScale != clamped {
                adapterScale = clamped
                return
            }
            guard !restoring, oldValue != adapterScale else { return }
            persist()
            applySelectedAdapterScale()
        }
    }
    public private(set) var activeLoRASummary: LoadedLoRASummary?
    public private(set) var isApplyingAdapter = false
    /// The equipped adapter's files were replaced, and the loaded model still has the old weights.
    private var adapterWasUpdated = false

    // MARK: Layout
    public var isSidebarVisible = true
    public var isInspectorVisible = true

    // MARK: Runtime settings (persisted)
    public private(set) var selectedModel: ChatModel = .nano
    // Discrete load-time settings offload the loaded model immediately (it no longer matches them);
    // the RAM-budget slider only marks the model stale so dragging does not thrash load/unload.
    public var modelPath: String = BackendConfiguration.defaultModelPath {
        didSet {
            runtimeChanged(oldValue != modelPath, offload: true)
            packedInputsChanged(oldValue != modelPath)
            // Choosing the same folder again also helps when streaming is off.
            if !restoring, oldValue != modelPath || !useNVMeStreaming { streamIfFolderNeedsIt() }
        }
    }
    /// The app chose the downloaded model's folder itself and nothing has loaded it yet, so the setup guide stays.
    public private(set) var awaitsFirstLoad = false { didSet { persist() } }
    /// Packed-experts cache folder; empty = `defaultPackedDirectory(forModel:)` (Application Support).
    public var packedExpertsPath: String = "" {
        didSet { runtimeChanged(oldValue != packedExpertsPath, offload: true); packedInputsChanged(oldValue != packedExpertsPath) }
    }
    /// NVMe expert streaming (TurboFieldfare `.mfpack` + Colibri LFRU hot-expert cache).
    public var useNVMeStreaming = false {
        didSet { runtimeChanged(oldValue != useNVMeStreaming, offload: true); packedInputsChanged(oldValue != useNVMeStreaming) }
    }
    public var nvmePackScope: NVMePackScope = .quick4 {
        didSet { persist(); packedInputsChanged(oldValue != nvmePackScope) }
    }
    /// Up to what Nano and Flash were made for. Memory usually runs out first: see `contextMemoryWarning`.
    public static let contextWindowOptions: [Int] = [8_192, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576]
    /// Compact token count, e.g. `32k`, `1M`, `4000`.
    public nonisolated static func contextLabel(_ tokens: Int) -> String {
        if tokens >= 1_048_576, tokens % 1_048_576 == 0 { return "\(tokens / 1_048_576)M" }
        return tokens >= 1024 && tokens % 1024 == 0 ? "\(tokens / 1024)k" : "\(tokens)"
    }

    public var ramBudgetGB: Double = 16 {
        didSet { runtimeChanged(oldValue != ramBudgetGB, offload: false); packedInputsChanged(oldValue != ramBudgetGB) }
    }
    public var maxContext: Int = 32_768 {
        didSet {
            if !restoring, let custom = customMaxTokens, custom > maxContext { customMaxTokens = maxContext }
            runtimeChanged(oldValue != maxContext, offload: false)
            packedInputsChanged(oldValue != maxContext)
        }
    }
    // Test harness only. A stale preference must never silently select synthetic weights.
    var nativeDemoMode = false { didSet { runtimeChanged(oldValue != nativeDemoMode, offload: true) } }

    // MARK: Embedded Local API Server settings (persisted; toggling/re-binding never unloads the model)
    public var apiServerEnabled = false {
        didSet {
            persist()
            guard !restoring && oldValue != apiServerEnabled else { return }
            if apiServerEnabled { servesOnDemand = didAutoLoad }
            syncAPIServer()
        }
    }
    public var apiServerPort: Int = 8766 {
        didSet { persist(); if !restoring && oldValue != apiServerPort { syncAPIServer() } }
    }
    /// Load the last used model when the app opens. Otherwise the first message or API request loads it.
    public var loadsModelAtLaunch = false { didSet { persist() } }
    /// Listen without a loaded model, which the first request then loads. Off once the user unloads the model or cancels
    /// a load, because a client that retries would bring it right back.
    private var servesOnDemand = false
    /// Show the tabby in the menu bar while the API server is on.
    public var showsMenuBarIcon = true { didSet { persist() } }
    /// The window is closed and the app has left the Dock, so the menu bar icon is the only way back in.
    public var runsInMenuBar = false
    /// Turning the server off from the menu must not remove the last way into the app.
    public var isMenuBarIconVisible: Bool { showsMenuBarIcon && (apiServerEnabled || runsInMenuBar) }

    // MARK: Sampling settings (persisted)
    public var reasoningEffort: ReasoningEffortLevel = .high { didSet { persist(); syncLiveAPIOptions() } }
    public var temperature: Double = 0 { didSet { persist() } }
    public var topP: Double = 0.95 { didSet { persist() } }
    public var repetitionPenalty: Double = 1.0 { didSet { persist(); syncLiveAPIOptions() } }
    public var loopBreaker = true { didSet { persist(); syncLiveAPIOptions() } }
    /// Tokens per reply that the user chose. Nil: `ReplyLimit` picks a number for the effort.
    public var customMaxTokens: Int? { didSet { persist(); syncLiveAPIOptions() } }
    public var maxTokens: Int {
        get { replyLimit(for: reasoningEffort).total }
        set { customMaxTokens = newValue }
    }
    public var speculativeEnabled = true { didSet { persist(); syncLiveAPIOptions() } }
    public var systemPrompt: String = "" { didSet { persist() } }
    /// Collapse the reasoning drawer once the answer starts streaming (off: reasoning stays visible). UI only.
    public var autoCollapseReasoning = false { didSet { persist() } }

    // MARK: Zero-loss Swift + Metal optimizations (persisted; per request — never offload / reload the model)
    public var fastDraftHead = true { didSet { persist(); syncLiveAPIOptions() } }
    public var fastMoEKernel = true { didSet { persist(); syncLiveAPIOptions() } }
    public var usePLD = true { didSet { persist(); syncLiveAPIOptions() } }
    public var adaptiveMTP = true { didSet { persist(); syncLiveAPIOptions() } }
    public var lowLatencyScheduling = true { didSet { persist(); syncLiveAPIOptions() } }
    public var usePrefixCache = true { didSet { persist(); syncLiveAPIOptions() } }
    public var treeMTP = false { didSet { persist(); syncLiveAPIOptions() } }

    // MARK: Disk session cache privacy controls (persisted; live-applied without reloading weights)
    public static let diskSessionCacheGBRange: ClosedRange<Double> = 2...32
    public var diskSessionCacheEnabled: Bool = false {
        didSet {
            guard !restoring else { return }
            persist()
            if oldValue && !diskSessionCacheEnabled { diskCacheDeleteQueued = true }
            syncDiskSessionCache()
        }
    }
    /// Limit of the cache folder. `serve` can use the same folder and change it too, so this follows what the folder says.
    public var diskSessionCacheGB: Double = 8 {
        didSet {
            guard !adoptingDiskLimit else { persist(); return }
            let clamped = min(max(diskSessionCacheGB, Self.diskSessionCacheGBRange.lowerBound),
                              Self.diskSessionCacheGBRange.upperBound)
            if diskSessionCacheGB != clamped {
                diskSessionCacheGB = clamped
                return
            }
            guard !restoring else { return }
            persist()
            diskLimitEdits += 1
            syncDiskSessionCache()
        }
    }
    @ObservationIgnored private var adoptingDiskLimit = false
    /// Changes of the limit made in this app, and how many of them the cache folder has been told about.
    @ObservationIgnored private var diskLimitEdits = 0
    @ObservationIgnored private var diskLimitEditsInWork = 0
    @ObservationIgnored private var diskLimitEditsApplied = 0
    public private(set) var diskSessionCacheBytes: Int = 0
    public private(set) var diskSessionCacheEntries: Int = 0
    public var diskSessionCacheDirectory: URL
    public var diskSessionCacheMaxBytes: Int { Int(diskSessionCacheGB * 1_073_741_824) }

    public var optimizations: ZeroLossOptimizations {
        get {
            ZeroLossOptimizations(fastDraftHead: fastDraftHead, fastMoEKernel: fastMoEKernel, usePLD: usePLD,
                                  adaptiveMTP: adaptiveMTP, lowLatencyScheduling: lowLatencyScheduling,
                                  usePrefixCache: usePrefixCache, treeMTP: treeMTP)
        }
        set {
            fastDraftHead = newValue.fastDraftHead; fastMoEKernel = newValue.fastMoEKernel; usePLD = newValue.usePLD
            adaptiveMTP = newValue.adaptiveMTP; lowLatencyScheduling = newValue.lowLatencyScheduling
            usePrefixCache = newValue.usePrefixCache; treeMTP = newValue.treeMTP
        }
    }

    // MARK: Live status
    public private(set) var loadState: LoadState = .idle {
        didSet { if !loadState.isReady && !loadState.isLoading { apiServer?.engineUnavailable() } }
    }
    public private(set) var apiServerStatus: APIServerStatus = .stopped
    public private(set) var isGenerating = false
    public private(set) var streamingMessageID: UUID?
    /// Chat the running reply belongs to. Another chat can be open meanwhile.
    public private(set) var generatingConversationID: UUID?
    /// Messages waiting for the model, oldest first. The model writes one reply at a time, so all chats share one queue.
    ///
    /// The next one goes out when a reply ends or is stopped. After an error the queue is held, since the next message
    /// would probably fail too. Without a model it waits until one is loaded. Deleting a chat deletes its messages.
    public private(set) var queuedMessages: [QueuedMessage] = []
    /// The last reply failed, or the adapter the messages were meant for could not be loaded. The queue goes on with
    /// `sendQueuedNow()`, the next message or a newly loaded model.
    public private(set) var isQueueHeld = false
    /// Set while the model reads the prompt of the running reply.
    public private(set) var promptProgress: PromptProgress?
    public private(set) var liveMetrics: TurnMetrics?
    public private(set) var streamingMetrics: StreamingStats?
    public private(set) var processMemoryGiB: Double = 0
    /// Metal allocations of this process (copied + zero-copy mmap weights, KV, scratch).
    public private(set) var gpuAllocatedGiB: Double = 0
    public let systemMemoryGiB: Double
    public let gpuSafeBudgetGiB: Double
    public let chipName: String = MemorySampler.chipName
    public var errorBanner: String?
    public var composerText = ""
    public var pendingAttachments: [PendingImageAttachment] = []

    // MARK: NVMe packed-experts cache
    public private(set) var packState: PackState = .idle
    /// Latest header / manifest / free-disk probe (nil until the first probe finishes).
    public private(set) var packedCacheStatus: PackedCacheStatus?
    public var isPacking: Bool { if case .packing = packState { return true }; return false }
    /// Drives the NVMe HUD tiles: hidden entirely in resident mode.
    public var isStreamingActive: Bool { useNVMeStreaming || streamingMetrics?.enabled == true }

    public let starterPrompts: [StarterPrompt] = [
        .init(category: "Code", symbol: "chevron.left.forwardslash.chevron.right",
              title: "Swift actor",
              prompt: "Write a thread-safe LRU cache in Swift 6 as an actor, with a short usage example."),
        .init(category: "Reasoning", symbol: "function",
              title: "Dice puzzle",
              prompt: "Two dice are rolled. Given that at least one shows a 6, what is the probability both do? Reason step by step.",
              // Asked to reason, Nano does so in the answer if it can't do it before. Low effort takes a few seconds.
              reasoning: .effort(.low)),
        .init(category: "Systems", symbol: "cpu",
              title: "Explain MoE",
              prompt: "Explain how a mixture-of-experts model can stream experts from NVMe with an LFRU cache, and what limits decode speed."),
        .init(category: "Writing", symbol: "text.quote",
              title: "Launch note",
              prompt: "Draft a concise, upbeat release note for a native macOS app that runs Mistral locally."),
    ]

    // MARK: Internals
    public let store: ConversationStore
    private let defaults: UserDefaults
    private var backend: (any InferenceBackend)?
    private var attachedEngine: (engine: MistralEngine, modelName: String)? {
        didSet { speech.setChatEngine(attachedEngine?.engine) }
    }
    @ObservationIgnored private let speech = SpeechHost()
    private var apiServer: LocalHTTPServer?
    private var apiServerRequestedPort: Int?
    /// API requests being answered or waiting for their turn.
    public private(set) var activeAPIRequests = 0
    public private(set) var isReadingAPIPrompt = false
    public private(set) var isCancellingLoad = false
    /// Keeps App Nap from slowing the server down while no window is open.
    private var apiServerActivity: NSObjectProtocol?
    private let liveAPIOptions = LiveAPIOptionsBox()
    private var generationTask: Task<Void, Never>?
    private var answerRequested = false
    private let preparation = NextTurnPreparation()
    /// What the last finished reply had the app prepare, to start over after a dictation interrupted it.
    @ObservationIgnored private var lastPreparation: (chat: UUID, apiRequests: Int)?
    /// Keep the draft visible until transcription succeeds. Later edits belong to the next message.
    private var pendingDictationSend: (draft: QueuedMessage, tail: String)?
    /// How long the app stays quiet after a reply before it prepares the next turn. Requests that are already waiting for
    /// the model go first, and so does a quick Retry.
    @ObservationIgnored var preparationDelay: Duration = .milliseconds(300)
    private var loadTask: Task<Void, Never>?
    private var memoryTask: Task<Void, Never>?
    private var restoring = false
    private var pendingUnload: Task<Void, Never>?
    /// The last queued change to the disk session cache.
    @ObservationIgnored private(set) var diskCacheWork: Task<Void, Never>?
    @ObservationIgnored private var diskCacheSyncQueued = false
    @ObservationIgnored private var diskCacheDeleteQueued = false
    @ObservationIgnored private var didPruneDiskSessionCache = false
    private let makeBackend: @MainActor () -> any InferenceBackend
    private var statusGeneration = 0
    private var packCancel: PackCancelFlag?
    private var packTask: Task<Void, Never>?
    @ObservationIgnored private var didAutoLoad = false
    @ObservationIgnored private let tokenCache = TokenCountCache()

    /// Configuration the active model was loaded with (nil when nothing is loaded/loading).
    public private(set) var loadedConfiguration: BackendConfiguration?

    /// True when the loaded model no longer matches the current runtime settings (e.g. RAM budget moved).
    public var needsReload: Bool {
        guard let l = loadedConfiguration, loadState.isReady || loadState.isLoading else { return false }
        var current = backendConfiguration
        // Disk session cache changes apply live via `configureDiskSessionCache` without reloading weights.
        current.diskSessionCacheEnabled = l.diskSessionCacheEnabled
        current.diskSessionCacheMaxBytes = l.diskSessionCacheMaxBytes
        current.diskSessionCacheDirectory = l.diskSessionCacheDirectory
        return l != current
    }

    public static func defaultBackend() -> any InferenceBackend { NativeMetalInferenceClient() }

    public init(store: ConversationStore = ConversationStore(), defaults: UserDefaults = .standard,
                sampleMemory: Bool = true, downloads: ModelDownloads? = nil,
                adapters: AdapterDownloads? = nil, voxtral: VoxtralDownload? = nil,
                flashVision: FlashVisionDownload? = nil,
                dictation: Dictation? = nil,
                systemMemoryGiB: Double = MemorySampler.systemTotalGiB,
                gpuSafeBudgetGiB: Double = MemorySampler.gpuSafeBudgetGiB,
                diskSessionCacheDirectory: URL = DiskSessionStore.defaultDirectory,
                packedRoot: URL? = nil,
                backendFactory: @escaping @MainActor () -> any InferenceBackend = AppState.defaultBackend) {
        self.systemMemoryGiB = systemMemoryGiB
        self.gpuSafeBudgetGiB = gpuSafeBudgetGiB
        self.diskSessionCacheDirectory = diskSessionCacheDirectory
        self.packedRoot = packedRoot ?? AppStoragePaths.root
        self.downloads = downloads ?? ModelDownloads()
        self.adapters = adapters ?? AdapterDownloads()
        self.voxtral = voxtral ?? VoxtralDownload(root: self.downloads.root)
        self.flashVision = flashVision ?? FlashVisionDownload()
        let speech = speech
        self.dictation = dictation ?? Dictation(source: Microphone()) { try speech.transcriber(model: $0) }
        self.store = store
        self.defaults = defaults
        self.makeBackend = backendFactory
        restoreSettings()
        if self.downloads.managedCheckpoint(at: modelPath) == .nanoOriginal { self.downloads.offerOriginalNano(true) }
        self.flashVision.folder = { [weak self] in self?.flashFolder }
        self.downloads.onInstalled = { [weak self] _ in
            self?.adoptDownloadedModel()
            self?.flashVision.refresh()
        }
        self.dictation.onText = { [weak self] in self?.appendDictated($0) }
        self.dictation.onEnd = { [weak self] in self?.dictationEnded($0) }
        syncLiveAPIOptions()
        conversations = store.loadAll()
        selectedConversationID = conversations.first?.id
        if sampleMemory { startMemorySampling() }
        refreshPackedCacheStatus()
        refreshDiskSessionCacheUsage()
    }

    // MARK: LoRA adapters & tabby costumes

    public var adaptersForSelectedModel: [LoRAAdapterDescriptor] {
        adapters.adapters(for: selectedModel)
    }

    public var activeAdapter: LoRAAdapterDescriptor? {
        guard let id = selectedAdapterID else { return nil }
        return adaptersForSelectedModel.first { $0.id == id }
    }

    public var activeTabbyCostume: TabbyCostume {
        activeAdapter?.costume ?? .none
    }

    /// Equip an installed adapter, or return to the base model. Downloads never change the selection.
    public func selectAdapter(_ adapter: LoRAAdapterDescriptor?) {
        guard canSwitchModels, selectedAdapterID != adapter?.id else { return }
        if let adapter {
            guard adapter.model == selectedModel, let folder = adapters.installedURL(for: adapter) else { return }
            // Local files can change after import. Without a loaded backend, no other
            // compatibility check runs before this becomes the saved selection.
            if !loadState.isReady {
                do {
                    try LoadedLoRAAdapter.validate(directory: folder.path, config: selectedModel.adapterModelConfig)
                } catch {
                    errorBanner = "Could not equip \(adapter.name). \(error.localizedDescription)"
                    return
                }
            }
        }
        let previous = (id: selectedAdapterID, summary: activeLoRASummary)
        selectedAdapterID = adapter?.id
        activeLoRASummary = nil
        persist()
        applySelectedAdapter(orReturnTo: previous)
    }

    /// Install the newer version of an adapter. If it is equipped, the loaded model goes over to the new weights, once it has
    /// finished the reply it may be writing.
    public func updateAdapter(_ adapter: LoRAAdapterDescriptor) {
        adapters.download(adapter) { [weak self] in
            guard let self, self.selectedAdapterID == adapter.id else { return }
            self.adapterWasUpdated = true
            self.applyUpdatedAdapter()
        }
    }

    private func applyUpdatedAdapter() {
        guard adapterWasUpdated, loadState.isReady, !isGenerating, !isApplyingAdapter else { return }
        applySelectedAdapter(orReturnTo: (id: selectedAdapterID, summary: activeLoRASummary))
    }

    /// Give the loaded model the weights of the selected adapter, or its own if there is none. New messages wait until that
    /// is done, so that the adapter a reply is labelled with has written it.
    private func applySelectedAdapter(orReturnTo previous: (id: String?, summary: LoadedLoRASummary?)) {
        adapterWasUpdated = false
        guard loadState.isReady, let backend else { return }
        preparation.cancel()   // it uses the old adapter, and equipping would wait for it
        let adapter = activeAdapter
        let path = adapter.flatMap { adapters.installedURL(for: $0)?.path }
        let scale = path == nil ? 0 : Float(adapterScale)
        isApplyingAdapter = true
        Task { [weak self] in
            guard let self, self.backend === backend else { return }
            defer {
                if self.backend === backend {
                    self.isApplyingAdapter = false
                    self.applyUpdatedAdapter()
                    self.sendNextQueued()
                    self.prepareAttachedImages()
                }
            }
            do {
                let summary = try await backend.applyLoRA(path: path, scale: scale)
                guard self.backend === backend else { return }
                self.activeLoRASummary = summary
            } catch {
                guard self.backend === backend else { return }
                // Failed loads leave the previous adapter in the engine.
                self.selectedAdapterID = previous.id
                self.activeLoRASummary = previous.summary
                self.persist()
                let action = adapter.map { "equip \($0.name)" } ?? "unequip the adapter"
                self.errorBanner = "Could not \(action). \(error.localizedDescription)"
                self.isQueueHeld = !self.queuedMessages.isEmpty   // they were meant for the other adapter
            }
        }
    }

    public func deleteAdapter(_ adapter: LoRAAdapterDescriptor) {
        guard !isApplyingAdapter else { return }
        if selectedAdapterID == adapter.id {
            guard canSwitchModels else { return }
            selectAdapter(nil)
        }
        let key = modelKey(Key.adapterID, for: adapter.model)
        if defaults.string(forKey: key) == adapter.id {
            defaults.removeObject(forKey: key)
        }
        adapters.delete(adapter)
    }

    public func applySelectedAdapterScale() {
        guard loadState.isReady, let backend, activeAdapter != nil else { return }
        preparation.cancel()   // it uses the old strength
        let scale = Float(adapterScale)
        if let engine = attachedEngine?.engine {
            engine.setLoRAScale(scale)
            return
        }
        guard let path = activeAdapter.flatMap({ adapters.installedURL(for: $0)?.path }) else { return }
        Task { @MainActor [weak self] in
            guard let self, self.backend === backend else { return }
            self.activeLoRASummary = try? await backend.applyLoRA(path: path, scale: scale)
        }
    }

    // MARK: Derived

    public var selectedConversation: ConversationRecord? {
        guard let id = selectedConversationID else { return nil }
        return conversations.first { $0.id == id }
    }

    /// The open chat is the one being answered.
    public var isAnsweringSelectedChat: Bool { isGenerating && generatingConversationID == selectedConversationID }

    public func queuedMessages(in id: UUID?) -> [QueuedMessage] { queuedMessages.filter { $0.conversationID == id } }

    public var filteredConversations: [ConversationRecord] { conversations.filter { $0.matches(searchText) } }

    public var groupedConversations: [(group: ConversationGroup, items: [ConversationRecord])] {
        let now = Date()
        let byGroup = Dictionary(grouping: filteredConversations) { ConversationGroup.of($0.updatedAt, now: now) }
        return ConversationGroup.allCases.compactMap { g in byGroup[g].map { (g, $0) } }
    }

    public var modelDisplayName: String {
        if let i = loadState.info { return i.isDemo ? "Synthetic Demo" : Self.prettyModelName(i.modelName) }
        if nativeDemoMode { return "Synthetic Demo" }
        return Self.prettyModelName(URL(fileURLWithPath: modelPath).lastPathComponent)
    }

    public var isDemoLoaded: Bool { loadState.info?.isDemo == true }

    /// Active KV-cache context window capacity in tokens (`2048` in synthetic demo mode).
    public var activeContextLimit: Int {
        if isDemoLoaded { return 2048 }
        if loadState.isReady || loadState.isLoading, let loaded = loadedConfiguration {
            return min(loaded.maxContext, attachedEngine?.engine.contextLimit ?? .max)
        }
        return nativeDemoMode ? 2048 : maxContext
    }

    /// Live context window usage for the selected conversation and unsent composer draft.
    public var contextUsage: ContextWindowUsage {
        computeContextUsage(tokenizer: attachedEngine?.engine.tokenizer,
                            config: attachedEngine?.engine.config)
    }

    func computeContextUsage(tokenizer: TekkenTokenizer?, config: MistralModelConfig?) -> ContextWindowUsage {
        tokenCache.sync(tokenizer: tokenizer)
        let limit = activeContextLimit
        let ctl = tokenCache.controls
        let vision = supportsVision
        let patchSize = config?.vision?.patchSize ?? 14
        let mergeSize = config?.spatialMergeSize ?? 2
        let longestEdge = config?.visionPreprocess.longestEdge ?? config?.vision?.imageSize ?? 1540

        func imageTokens(width: Int, height: Int) -> Int {
            let g = PixtralImageProcessor.targetGrid(width: max(1, width), height: max(1, height),
                                                     patchSize: patchSize, spatialMergeSize: mergeSize,
                                                     longestEdge: longestEdge)
            return g.mergedH * (g.mergedW + 1)
        }

        func userTurnTokens(id: UUID?, content: String, attachments: [(width: Int, height: Int)], isDraft: Bool) -> Int {
            var n = ctl.instWrap
            if !vision && !attachments.isEmpty {
                let count = attachments.count
                let note = count == 1 ? "[Image omitted: this model can't see images]"
                                      : "[\(count) images omitted: this model can't see images]"
                let effective = content.isEmpty ? note : note + "\n\n" + content
                n += tokenCache.countText(effective, tokenizer: tokenizer)
            } else {
                if vision {
                    for a in attachments { n += imageTokens(width: a.width, height: a.height) }
                }
                if isDraft {
                    n += tokenCache.draftTokens(content, tokenizer: tokenizer)
                } else if let id {
                    n += tokenCache.messageTokens(id: id, text: content, tokenizer: tokenizer)
                } else {
                    n += tokenCache.countText(content, tokenizer: tokenizer)
                }
            }
            return n
        }

        let rec = selectedConversation
        let messages = rec?.messages ?? []
        let sys = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)

        let lastTurnPeak: Int? = messages.reversed().compactMap { msg -> Int? in
            guard msg.role == .assistant, msg.id != streamingMessageID, let m = msg.metrics else { return nil }
            let total = m.promptTokens + m.generatedTokens
            return total > 0 ? total : nil
        }.first

        func countRetainedHistory(includeStreamingAssistant: Bool) -> (tokens: Int, hasUser: Bool) {
            var total = 0
            var hasAnySegment = false
            var hasUser = false

            if !sys.isEmpty {
                hasAnySegment = true
                total += ctl.sysWrap + tokenCache.systemTokens(sys, tokenizer: tokenizer)
            }

            for msg in messages where msg.role != .system {
                switch msg.role {
                case .user:
                    hasAnySegment = true
                    if !hasUser {
                        total += tokenCache.modelSettingsTokens(effort: reasoningEffort, tokenizer: tokenizer)
                        hasUser = true
                    }
                    let imgs = msg.attachments.map { ($0.width, $0.height) }
                    total += userTurnTokens(id: msg.id, content: msg.content, attachments: imgs, isDraft: false)
                case .assistant:
                    if msg.id == streamingMessageID {
                        guard includeStreamingAssistant, (!msg.reasoning.isEmpty || !msg.content.isEmpty) else { continue }
                        hasAnySegment = true
                        if !msg.reasoning.isEmpty {
                            total += ctl.thinkWrap + tokenCache.countText(msg.reasoning, tokenizer: tokenizer)
                        }
                        total += tokenCache.countText(msg.content, tokenizer: tokenizer)
                    } else {
                        guard !msg.content.isEmpty else { continue }
                        hasAnySegment = true
                        total += tokenCache.messageTokens(id: msg.id, text: msg.content, tokenizer: tokenizer) + ctl.eos
                    }
                case .system:
                    break
                }
            }

            if hasAnySegment { total += ctl.bos }
            return (total, hasUser)
        }

        let conversationTokens: Int
        let hasUserInHistory: Bool
        let exactConversation: Bool

        if isAnsweringSelectedChat {
            let base = countRetainedHistory(includeStreamingAssistant: false)
            hasUserInHistory = base.hasUser
            if let m = liveMetrics, m.promptTokens + m.generatedTokens > 0 {
                if m.promptTokens > 0 {
                    conversationTokens = m.promptTokens + m.generatedTokens
                    exactConversation = true
                } else {
                    conversationTokens = base.tokens + m.generatedTokens
                    exactConversation = false
                }
            } else {
                conversationTokens = countRetainedHistory(includeStreamingAssistant: true).tokens
                exactConversation = tokenizer != nil
            }
        } else if tokenizer != nil {
            let counted = countRetainedHistory(includeStreamingAssistant: false)
            conversationTokens = counted.tokens
            hasUserInHistory = counted.hasUser
            exactConversation = true
        } else if let anchorIdx = messages.lastIndex(where: { $0.role == .assistant && ($0.metrics?.promptTokens ?? 0) > 0 }),
                  let m = messages[anchorIdx].metrics {
            let anchor = messages[anchorIdx]
            let replyShare: Int
            if anchor.content.isEmpty {
                replyShare = 0
            } else if anchor.reasoning.isEmpty {
                replyShare = m.generatedTokens
            } else {
                let cBytes = anchor.content.utf8.count
                let rBytes = anchor.reasoning.utf8.count
                replyShare = max(1, Int((Double(m.generatedTokens) * Double(cBytes) / Double(max(1, cBytes + rBytes))).rounded()))
            }
            var total = m.promptTokens + replyShare
            var hasUser = messages[...anchorIdx].contains { $0.role == .user }
            if anchorIdx + 1 < messages.count {
                for msg in messages[(anchorIdx + 1)...] where msg.role != .system {
                    switch msg.role {
                    case .user:
                        if !hasUser {
                            total += tokenCache.modelSettingsTokens(effort: reasoningEffort, tokenizer: nil)
                            hasUser = true
                        }
                        let imgs = msg.attachments.map { ($0.width, $0.height) }
                        total += userTurnTokens(id: msg.id, content: msg.content, attachments: imgs, isDraft: false)
                    case .assistant where !msg.content.isEmpty:
                        total += tokenCache.messageTokens(id: msg.id, text: msg.content, tokenizer: nil) + ctl.eos
                    default:
                        break
                    }
                }
            }
            conversationTokens = total
            hasUserInHistory = hasUser
            exactConversation = anchor.reasoning.isEmpty && anchorIdx == messages.count - 1
        } else {
            let counted = countRetainedHistory(includeStreamingAssistant: false)
            conversationTokens = counted.tokens
            hasUserInHistory = counted.hasUser
            exactConversation = conversationTokens == 0
        }

        let draftText = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasDraft = !draftText.isEmpty || !pendingAttachments.isEmpty
        var draftTokens = 0
        if hasDraft {
            if conversationTokens == 0 { draftTokens += ctl.bos }
            if !hasUserInHistory {
                draftTokens += tokenCache.modelSettingsTokens(effort: reasoningEffort, tokenizer: tokenizer)
            }
            let imgs = pendingAttachments.map { ($0.width, $0.height) }
            draftTokens += userTurnTokens(id: nil, content: draftText, attachments: imgs, isDraft: true)
        }
        let exactDraft = !hasDraft || tokenizer != nil

        return ContextWindowUsage(conversationTokens: conversationTokens,
                                  draftTokens: draftTokens,
                                  limitTokens: limit,
                                  lastTurnPeakTokens: lastTurnPeak,
                                  isExact: exactConversation && exactDraft)
    }

    public var apiBaseURL: String? {
        apiServerStatus.port.map { "http://127.0.0.1:\($0)" }
    }

    /// Claude Code doesn't know local models and assumes a 1M-token context, so the command names the model and the
    /// real window. Then it shortens long conversations before they stop fitting.
    public var claudeCodeCommand: String? {
        guard let url = apiBaseURL else { return nil }
        let name = attachedEngine?.modelName ?? modelFolderName
        return "CLAUDE_CODE_MAX_CONTEXT_TOKENS=\(attachedEngine?.engine.contextLimit ?? maxContext) ANTHROPIC_BASE_URL=\(url) ANTHROPIC_API_KEY=local "
            + "claude --model \(Self.shellQuoted(name))"
    }

    /// The model is named after its folder, which can contain spaces and quotes.
    nonisolated static func shellQuoted(_ s: String) -> String {
        let plain = !s.isEmpty && s.utf8.allSatisfy { c in
            (48...57).contains(c) || (65...90).contains(c) || (97...122).contains(c) || "-_./".utf8.contains(c)
        }
        return plain ? s : "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    public var engineSummary: String {
        let chip = chipName.replacingOccurrences(of: "Apple ", with: "")
        return "\(modelDisplayName) · \(chip)"
    }

    static func prettyModelName(_ s: String) -> String {
        let lower = s.lowercased()
        if lower.contains("nemochonk") && lower.contains("nano") { return "NemoChonk-Nano-95B" }
        if lower.contains("nemochonk") && lower.contains("flash") { return "NemoChonk-Flash-422B" }
        return s.isEmpty ? "No model" : s
    }

    /// True if the active (or selected) model checkpoint has Pixtral vision weights available.
    public var supportsVision: Bool {
        if let info = loadState.info { return info.supportsVision }
        if nativeDemoMode { return false }
        _ = flashVision.isInstalled   // views have to look at the folder again once its download has finished
        if !modelPath.isEmpty { return MistralModelConfig.directorySupportsVision(modelPath) }
        return selectedModel == .nano
    }

    /// What the main window says about the running downloads, or nil. Adapters show theirs in their own tab.
    public var runningDownload: (name: String, progress: DownloadProgress)? {
        let starting = DownloadProgress(message: "Starting…", received: 0, total: 0)
        var running: [(name: String, progress: DownloadProgress)] = []
        if let model = downloads.active { running.append((model.label, downloads.progress ?? starting)) }
        if flashVision.isActive { running.append(("Images", flashVision.progress ?? starting)) }
        if voxtral.isActive { running.append(("Dictation", voxtral.progress ?? starting)) }
        guard running.count > 1 else { return running.first }
        return ("\(running.count) downloads", DownloadProgress(message: running.map(\.name).joined(separator: ", "),
                                                              received: running.reduce(0) { $0 + $1.progress.received },
                                                              total: running.reduce(0) { $0 + $1.progress.total }))
    }

    public var hasPausedDownload: Bool { !downloads.resumable.isEmpty || flashVision.canResume || voxtral.canResume }

    /// Only a confirmed installation earns a check mark. A download can fail before creating a partial file.
    public var readyDownloadNames: Set<String> {
        var names = Set(downloads.installed.keys.map(\.label))
        if flashVision.isInstalled { names.insert("Images") }
        if voxtral.isInstalled { names.insert("Dictation") }
        return names
    }

    /// The Flash in use, or else the one this app downloaded.
    private var flashFolder: URL? {
        if selectedModel == .flash, !downloads.isManagedFolder(modelPath, for: .flash),
           Self.hasCheckpoint(at: modelPath) { return URL(fileURLWithPath: modelPath) }
        return downloads.installedURL(.flash)
    }

    /// Flash was loaded before its image support was installed.
    public var needsReloadForVision: Bool {
        selectedModel == .flash && loadState.info?.supportsVision == false && !nativeDemoMode
            && MistralModelConfig.directorySupportsVision(modelPath)
    }

    public var visionUnavailableMessage: String {
        if needsReloadForVision { return "Reload Flash to use images." }
        if selectedModel == .flash {
            return "Flash can't read images yet. Add image support in the download window, or switch to Nano."
        }
        return "The selected model can't read images. Switch to Nano, or add image support to Flash."
    }

    /// Nothing is loaded, but the settings are complete, so a message or an API request can load the model.
    private var canLoadForUse: Bool {
        !loadState.isReady && !nativeDemoMode && !needsModelFolder && nvmeLoadBlocker == nil && canSwitchModels
    }

    /// The model is loaded, loading, or loads for the next message.
    public var acceptsMessages: Bool {
        loadState.isReady || (loadState.isLoading && !isCancellingLoad) || canLoadForUse
    }

    public var canSend: Bool {
        pendingDictationSend == nil && acceptsMessages
            && (!composerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !pendingAttachments.isEmpty)
    }

    public func attachmentURL(for attachment: ImageAttachment) -> URL {
        store.attachmentURL(for: attachment)
    }

    // MARK: Pending image attachments

    public static let maxAttachmentsPerMessage = 8

    @discardableResult
    public func addPendingImage(data: Data, mimeType: String? = nil, displayName: String = "Image") -> Bool {
        guard supportsVision else {
            errorBanner = visionUnavailableMessage
            return false
        }
        guard pendingAttachments.count < Self.maxAttachmentsPerMessage else {
            errorBanner = "Up to \(Self.maxAttachmentsPerMessage) images can be attached per message."
            return false
        }
        guard data.count <= ImageFetcher.maxImageBytes else {
            errorBanner = "Image exceeds the 20 MB limit."
            return false
        }
        let mime = mimeType ?? ImageInput.mimeType(forImageData: data)
        let input = ImageInput(data: data, mimeType: mime)
        do {
            let (w, h) = try input.pixelSize()
            pendingAttachments.append(PendingImageAttachment(input: input, width: w, height: h, displayName: displayName))
            errorBanner = nil
            prepareDraft()
            return true
        } catch {
            errorBanner = "Unsupported image: \(error.localizedDescription)"
            return false
        }
    }

    @discardableResult
    public func addPendingImage(url: URL) -> Bool {
        guard supportsVision else {
            errorBanner = visionUnavailableMessage
            return false
        }
        do {
            // Check the size first: any file can be dropped here, and reading a large video would fill memory.
            let file = ((url as NSURL).filePathURL ?? url).standardizedFileURL.resolvingSymlinksInPath()
            let info = try file.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            guard info.isRegularFile == true, let size = info.fileSize else {
                errorBanner = "\(file.lastPathComponent) is not an image file."
                return false
            }
            guard size <= ImageFetcher.maxImageBytes else {
                errorBanner = "Image exceeds the 20 MB limit."
                return false
            }
            let data = try Data(contentsOf: file)
            let mime = ImageInput.mimeType(forPathExtension: file.pathExtension)
            return addPendingImage(data: data, mimeType: mime, displayName: file.lastPathComponent)
        } catch {
            errorBanner = "Could not read \(url.lastPathComponent): \(error.localizedDescription)"
            return false
        }
    }

    public func removePendingAttachment(_ id: UUID) {
        pendingAttachments.removeAll { $0.id == id }
        prepareDraft()
    }

    public func clearPendingAttachments() {
        guard !pendingAttachments.isEmpty else { return }
        pendingAttachments.removeAll()
        prepareDraft()
    }

    // MARK: Conversation actions

    @discardableResult
    public func newConversation() -> UUID {
        activeTab = .chat
        if let cur = selectedConversation, cur.messages.isEmpty, queuedMessages(in: cur.id).isEmpty,
           pendingDictationSend?.draft.conversationID != cur.id { return cur.id }
        let rec = (try? store.create()) ?? ConversationRecord()
        conversations.insert(rec, at: 0)
        selectedConversationID = rec.id
        return rec.id
    }

    public func select(_ id: UUID) {
        activeTab = .chat
        selectedConversationID = id
    }

    public func rename(_ id: UUID, to title: String) {
        guard let i = conversations.firstIndex(where: { $0.id == id }) else { return }
        let t = title.trimmingCharacters(in: .whitespacesAndNewlines)
        conversations[i].title = t.isEmpty ? ConversationRecord.defaultTitle : t
        conversations[i].isAutoTitled = false
        save(conversations[i])
    }

    public func delete(_ id: UUID) {
        // A chat whose file is still there would come back at the next launch.
        do { try store.delete(id: id) } catch {
            errorBanner = "Could not delete the chat: \(error.localizedDescription)"
            return
        }
        if pendingDictationSend?.draft.conversationID == id { dictation.cancel() }
        queuedMessages.removeAll { $0.conversationID == id }
        if id == generatingConversationID { stop() }
        preparation.cancel(in: id)
        conversations.removeAll { $0.id == id }
        if selectedConversationID == id { selectedConversationID = conversations.first?.id }
        deleteSavedSessions(of: id)
    }

    private func save(_ rec: ConversationRecord) {
        do { try store.save(rec) } catch { errorBanner = "Could not save conversation: \(error.localizedDescription)" }
    }

    private func index(of id: UUID?) -> Int? {
        guard let id else { return nil }
        return conversations.firstIndex { $0.id == id }
    }

    private func bumpToTop(_ i: Int) -> Int {
        guard i != 0 else { return 0 }
        let rec = conversations.remove(at: i)
        conversations.insert(rec, at: 0)
        return 0
    }

    // MARK: Generation

    public func sendComposer() {
        guard pendingDictationSend == nil else { return }
        let text = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        let attachments = pendingAttachments
        guard !text.isEmpty || !attachments.isEmpty else { return }
        guard acceptsMessages else { errorBanner = "Load a model first (Inspector → Runtime & Model)."; return }
        if !attachments.isEmpty && loadState.isReady && loadState.info?.supportsVision != true {
            errorBanner = "The loaded model does not support image inputs. Switch to Nano for vision."
            return
        }
        if dictation.isActive {
            let id = selectedConversation?.id ?? newConversation()
            let draft = QueuedMessage(conversationID: id, text: composerText, attachments: attachments)
            pendingDictationSend = (draft, "")
            dictation.stop()
            return
        }
        activeTab = .chat
        composerText = ""
        pendingAttachments = []
        if !send(text, attachments: attachments, in: selectedConversation?.id ?? newConversation()) {
            returnToComposer(text, attachments)
            prepareAttachedImages()
        }
    }

    /// Give a message that could not be sent back to the user, before anything written since.
    private func returnToComposer(_ text: String, _ attachments: [PendingImageAttachment]) {
        composerText = composerText.isEmpty ? text : text + "\n" + composerText
        pendingAttachments = attachments + pendingAttachments
    }

    // MARK: Dictation

    /// Voxtral is opt-in. Turning it off keeps its files.
    public var dictationEnabled = false {
        didSet {
            persist()
            if !dictationEnabled { dictation.cancel(); speech.unload() }
        }
    }

    public var showsMicrophone: Bool { activeTab == .chat && dictationEnabled && voxtral.isInstalled }

    /// A pending Send has already stopped the microphone and only needs the final words.
    public func composerDidDisappear() {
        if pendingDictationSend == nil { dictation.cancel() }
    }

    /// Starts recording into the message box, or stops.
    public func toggleDictation() {
        if dictation.isActive { return dictation.stop() }
        guard showsMicrophone, let model = voxtral.installedURL else { return }
        errorBanner = nil
        preparation.cancel()
        let speech = speech
        speech.started()
        dictation.start(model: model) { speech.takeTurn($0) }
    }

    /// What the message box says next to the microphone, or nil.
    public var dictationStatus: String? {
        switch dictation.phase {
        case .idle: return nil
        case .starting: return "Starting…"
        case .listening: return isGenerating && !modelsFitTogether ? "Recording. Text appears after the reply" : "Listening…"
        case .finishing: return isGenerating && !modelsFitTogether ? "Waiting for the reply to end" : "Finishing…"
        }
    }

    private var modelsFitTogether: Bool {
        SpeechHost.fitsTogether(allocated: Int(gpuAllocatedGiB * 1_073_741_824), limit: Int((gpuSafeBudgetGiB + 2) * 1_073_741_824))
    }

    public func removeVoxtralFiles() {
        dictationEnabled = false
        voxtral.removeFiles()
    }

    private func appendDictated(_ text: String) {
        if pendingDictationSend != nil {
            pendingDictationSend?.tail += text
            return
        }
        // Voxtral starts most words with a space. The first one only needs it after other text.
        let atStart = composerText.isEmpty || composerText.last!.isWhitespace
        composerText += atStart ? String(text.drop { $0.isWhitespace }) : text
    }

    private func dictationEnded(_ result: Dictation.End) {
        speech.ended()
        let pending = pendingDictationSend
        pendingDictationSend = nil
        if case .failed(let error) = result { errorBanner = error }
        if case .finished = result, let (draft, tail) = pending {
            let suffix = draft.text.last?.isWhitespace == true ? String(tail.drop { $0.isWhitespace }) : tail
            let text = (draft.text + suffix).trimmingCharacters(in: .whitespacesAndNewlines)
            if acceptsMessages, index(of: draft.conversationID) != nil {
                if composerText == draft.text { composerText = "" }
                pendingAttachments.removeAll { item in draft.attachments.contains { $0.id == item.id } }
                if !send(text, attachments: draft.attachments, in: draft.conversationID) { returnToComposer(text, draft.attachments) }
            } else if composerText == draft.text {
                composerText += suffix
            }
        }
        if !pendingAttachments.isEmpty {
            prepareDraft()
        } else if !isGenerating, let last = lastPreparation {
            prepareNextTurn(in: last.chat, since: last.apiRequests)
        }
    }

    /// Send an example prompt with its own reasoning. The setting stays as it is.
    public func useStarter(_ s: StarterPrompt) {
        activeTab = .chat
        if acceptsMessages { send(s.prompt, reasoning: s.reasoning) } else { composerText = s.prompt }
    }

    /// Send a message in the open chat, or queue it while the model is busy or not loaded yet.
    public func send(_ text: String, attachments: [PendingImageAttachment] = [], reasoning: ReasoningOverride? = nil) {
        guard acceptsMessages else { return }
        let id = selectedConversation?.id ?? newConversation()
        send(text, attachments: attachments, reasoning: reasoning, in: id)
    }

    /// False if the message was neither sent nor queued, with the reason in the error banner.
    @discardableResult
    private func send(_ text: String, attachments: [PendingImageAttachment], reasoning: ReasoningOverride? = nil, in id: UUID) -> Bool {
        let message = QueuedMessage(conversationID: id, text: text, attachments: attachments, reasoning: reasoning)
        guard loadState.isReady else {
            queuedMessages.append(message)
            if !loadState.isLoading { load() }   // sends the queue once the model is ready
            return true
        }
        // Messages of one chat stay in the order they were written, also after an error held the queue.
        if isGenerating || isApplyingAdapter || !queuedMessages(in: id).isEmpty {
            queuedMessages.append(message)
            sendQueuedNow(in: id)
            return true
        }
        isQueueHeld = false
        return deliver(message)
    }

    public func cancelQueued(_ id: UUID) { queuedMessages.removeAll { $0.id == id } }

    /// Go on with a held queue, starting with the messages of `chat` if it has any.
    public func sendQueuedNow(in chat: UUID? = nil) {
        isQueueHeld = false
        sendNextQueued(in: chat)
    }

    private func sendNextQueued(in chat: UUID? = nil) {
        guard !isGenerating, !isApplyingAdapter, !isQueueHeld, backend != nil, loadState.isReady,
              let next = queuedMessages.first(where: { $0.conversationID == chat }) ?? queuedMessages.first else { return }
        if deliver(next) { cancelQueued(next.id) } else { isQueueHeld = true }
    }

    /// Add a message to its chat and start the reply. False if it can't be sent, with the reason in the error banner.
    private func deliver(_ message: QueuedMessage) -> Bool {
        guard !isGenerating, let backend, loadState.isReady, var i = index(of: message.conversationID) else { return false }
        let attachments = message.attachments
        if !attachments.isEmpty && loadState.info?.supportsVision != true {
            errorBanner = "The loaded model does not support image inputs. Switch to Nano for vision."
            return false
        }
        var saved: [ImageAttachment] = []
        for a in attachments {
            do {
                saved.append(try store.saveAttachment(data: a.input.data,
                                                      mimeType: a.input.mimeType ?? ImageInput.mimeType(forImageData: a.input.data),
                                                      width: a.width, height: a.height, displayName: a.displayName))
            } catch {
                // No chat refers to the images already saved.
                for image in saved { try? FileManager.default.removeItem(at: store.attachmentURL(for: image)) }
                errorBanner = "Could not save attached image: \(error.localizedDescription)"
                return false
            }
        }
        conversations[i].append(ChatMessage(role: .user, content: message.text, attachments: saved))
        i = bumpToTop(i)
        startAssistantTurn(in: i, backend: backend, reasoning: message.reasoning)
        return true
    }

    public func regenerate() {
        guard !isGenerating, !isApplyingAdapter, let backend, loadState.isReady, var i = index(of: selectedConversationID) else { return }
        while let last = conversations[i].messages.last, last.role == .assistant { conversations[i].messages.removeLast() }
        guard conversations[i].messages.last?.role == .user else { return }
        i = bumpToTop(i)
        startAssistantTurn(in: i, backend: backend)
    }

    public var canRegenerate: Bool {
        !isGenerating && !isApplyingAdapter && loadState.isReady
            && (selectedConversation?.messages.contains { $0.role == .user } ?? false)
    }

    public func stop() {
        generationTask?.cancel()
    }

    /// The open chat's reply is still reasoning, so the user can ask for the answer.
    public var canAnswerNow: Bool {
        guard isAnsweringSelectedChat, !answerRequested, !nativeDemoMode,
              let reply = selectedConversation?.messages.last(where: { $0.id == streamingMessageID }) else { return false }
        return !reply.reasoning.isEmpty && reply.content.isEmpty
    }

    /// End the reasoning of the running reply and start the answer.
    public func answerNow() {
        guard canAnswerNow else { return }
        answerRequested = true
        backend?.answerNow()
    }

    func promptMessages(for rec: ConversationRecord) -> [PromptMessage] {
        var out: [PromptMessage] = []
        let sys = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !sys.isEmpty { out.append(PromptMessage(role: .system, content: sys)) }
        let vision = supportsVision
        out += rec.messages.filter { $0.role != .system && !($0.role == .assistant && $0.content.isEmpty) }
            .map { msg in
                // A chat started on Nano can continue on a text-only model, which rejects any prompt with images.
                if !vision && !msg.attachments.isEmpty {
                    let n = msg.attachments.count
                    let note = n == 1 ? "[Image omitted: this model can't see images]"
                                      : "[\(n) images omitted: this model can't see images]"
                    return PromptMessage(role: msg.role, content: msg.content.isEmpty ? note : note + "\n\n" + msg.content)
                }
                let imgs: [ImageInput] = msg.attachments.compactMap { a in
                    guard let data = store.loadAttachmentData(for: a) else { return nil }
                    return ImageInput(data: data, mimeType: a.mimeType)
                }
                return PromptMessage(role: msg.role, content: msg.content, images: imgs)
            }
        return out
    }

    public func replyLimit(for effort: ReasoningEffortLevel) -> ReplyLimit {
        customMaxTokens.map { ReplyLimit(total: $0) } ?? ReplyLimit(for: effort, context: maxContext)
    }

    /// The request that continues a chat with the current settings.
    private func request(for rec: ConversationRecord, reasoning: ReasoningOverride? = nil) -> InferenceRequest {
        var effort = reasoningEffort
        if case .effort(let e) = reasoning { effort = e }
        let limit = replyLimit(for: effort)
        return InferenceRequest(messages: promptMessages(for: rec), reasoningEffort: effort,
                                temperature: temperature, topP: topP, repetitionPenalty: repetitionPenalty,
                                loopBreaker: loopBreaker, maxTokens: limit.total, reasoningLimit: limit.reasoning,
                                speculative: speculativeEnabled,
                                optimizations: optimizations, conversationID: rec.id, skipsReasoning: reasoning == .skip)
    }

    /// Let the model read the finished answer in the background while the user does. The next prompt contains it without
    /// its reasoning, so none of the work done while writing it can be reused.
    private func prepareNextTurn(in id: UUID, since apiRequests: Int) {
        lastPreparation = (id, apiRequests)
        // The message box belongs to the open chat.
        if id != selectedConversationID, !pendingAttachments.isEmpty { return prepareDraft() }
        guard let i = index(of: id) else { return }
        prepare(conversations[i], since: apiRequests)
    }

    /// Let the model read the attached images while the user writes. They come first in the message, so its text can still
    /// change. Without images, this returns to the state before them.
    private func prepareDraft() {
        guard !isGenerating else { return }   // the end of the reply prepares it
        let chat = selectedConversation ?? ConversationRecord()
        guard !pendingAttachments.isEmpty || !chat.messages.isEmpty else { return preparation.cancel() }
        prepare(chat, since: preparation.apiRequests)
    }

    private func prepareAttachedImages() { if !pendingAttachments.isEmpty { prepareDraft() } }

    private func prepare(_ chat: ConversationRecord, since apiRequests: Int) {
        guard usePrefixCache, loadState.isReady, !isApplyingAdapter, !dictation.isActive, let backend else { return }
        var request = request(for: chat)
        if index(of: chat.id) == nil { request.conversationID = nil }   // it gets its ID when the message is sent
        let images = supportsVision ? pendingAttachments.map(\.input) : [], delay = preparationDelay
        preparation.start(in: chat.id, since: apiRequests) { [request] in
            try? await Task.sleep(for: delay)
            guard !Task.isCancelled else { return }
            await backend.prepareNextTurn(request, images: images)
        }
    }

    private func startAssistantTurn(in i: Int, backend: any InferenceBackend, reasoning: ReasoningOverride? = nil) {
        preparation.cancel()
        lastPreparation = nil
        let apiRequests = preparation.apiRequests
        let request = request(for: conversations[i], reasoning: reasoning)
        let adapter = activeAdapter
        let msg = ChatMessage(role: .assistant, content: "", model: selectedModel,
                              adapterID: adapter?.id, adapterName: adapter?.name,
                              adapterCostume: adapter?.costume)
        let convID = conversations[i].id
        conversations[i].append(msg)
        save(conversations[i])
        streamingMessageID = msg.id
        generatingConversationID = convID
        isGenerating = true
        answerRequested = false
        liveMetrics = nil
        promptProgress = nil
        errorBanner = nil
        let contextLimit = activeContextLimit

        generationTask = Task { @MainActor [weak self] in
            var pendingReasoning = ""
            var pendingContent = ""
            var pendingMetrics: TurnMetrics?
            var lastFlush = Date.distantPast
            var lastMetricsFlush = Date.distantPast
            var note: String?
            var failed = false
            var finalMetrics: TurnMetrics?

            @MainActor func flush(_ force: Bool = false) {
                guard let self else { return }
                let now = Date()
                if force || now.timeIntervalSince(lastFlush) >= 1.0 / 30.0 {
                    lastFlush = now
                    if !pendingReasoning.isEmpty || !pendingContent.isEmpty {
                        self.mutateMessage(convID, msg.id) { m in
                            m.reasoning += pendingReasoning
                            m.content += pendingContent
                        }
                        pendingReasoning = ""; pendingContent = ""
                    }
                }
                if let pm = pendingMetrics, force || now.timeIntervalSince(lastMetricsFlush) >= 1.0 / 30.0 {
                    lastMetricsFlush = now
                    self.liveMetrics = pm
                    pendingMetrics = nil
                }
            }

            do {
                let stream = await backend.stream(request)
                for try await ev in stream {
                    switch ev {
                    case .reasoning(let s): pendingReasoning += s
                    case .content(let s): pendingContent += s
                    case .metrics(let m): pendingMetrics = m
                    case .streaming(let s): self?.streamingMetrics = s
                    case .promptProgress(let done, let total):
                        guard let self else { break }
                        self.promptProgress = done >= total ? nil
                            : PromptProgress(processed: done, total: total, cached: self.promptProgress?.cached ?? done)
                    case .finished(let m, let reason):
                        finalMetrics = m; pendingMetrics = m
                        let fits = self?.attachedEngine?.engine.contextLimit ?? contextLimit
                        note = Self.limitNote(reason, maxTokens: request.maxTokens, contextLimit: contextLimit, fits: fits)
                    }
                    flush()
                }
                if Task.isCancelled { note = "Stopped" }
            } catch is CancellationError {
                note = "Stopped"
            } catch {
                if Task.isCancelled { note = "Stopped" } else {
                    note = "Error: \(error.localizedDescription)"
                    failed = true
                    self?.errorBanner = error.localizedDescription
                }
            }
            flush(true)
            guard let self else { return }
            self.finishTurn(convID, msg.id, metrics: finalMetrics ?? self.liveMetrics, note: note, failed: failed)
            // After a stop or an error the user is likely to retry.
            if !self.isGenerating, !failed, !Task.isCancelled, finalMetrics != nil {
                self.prepareNextTurn(in: convID, since: apiRequests)
            }
        }
    }

    /// What to tell the user when a reply was cut off by a limit and not by the model or by them.
    static func limitNote(_ reason: FinishReason, maxTokens: Int, contextLimit: Int, fits: Int = .max) -> String? {
        switch reason {
        case .maxTokens:
            return "Cut off at the limit of \(maxTokens.formatted()) tokens per reply. You can raise Max tokens in the inspector."
        case .contextFull where fits < contextLimit:
            return "Cut off because GPU memory has no room for a chat longer than about \(fits.formatted()) tokens. Start a new chat."
        case .contextFull:
            return "Cut off because the context window of \(contextLimit.formatted()) tokens is full. "
                + "Start a new chat, or choose a larger context and reload the model."
        case .eos, .toolCalls, .cancelled: return nil
        }
    }

    private func mutateMessage(_ convID: UUID, _ msgID: UUID, _ f: (inout ChatMessage) -> Void) {
        guard let ci = conversations.firstIndex(where: { $0.id == convID }),
              let mi = conversations[ci].messages.lastIndex(where: { $0.id == msgID }) else { return }
        f(&conversations[ci].messages[mi])
    }

    private func finishTurn(_ convID: UUID, _ msgID: UUID, metrics: TurnMetrics?, note: String?, failed: Bool) {
        mutateMessage(convID, msgID) { m in
            m.reasoning = m.reasoning.trimmingCharacters(in: .whitespacesAndNewlines)
            m.content = m.content.trimmingCharacters(in: .whitespacesAndNewlines)
            m.metrics = metrics
            m.note = note
        }
        if let ci = conversations.firstIndex(where: { $0.id == convID }) {
            conversations[ci].updatedAt = Date()
            save(conversations[ci])
        }
        if let metrics { liveMetrics = metrics }
        isGenerating = false
        streamingMessageID = nil
        promptProgress = nil
        generatingConversationID = nil
        generationTask = nil
        refreshDiskSessionCacheUsage()
        isQueueHeld = failed && !queuedMessages.isEmpty
        applyUpdatedAdapter()
        sendNextQueued()
    }

    // MARK: Model lifecycle

    public var canSwitchModels: Bool { !isGenerating && !loadState.isLoading && !isPacking && !isApplyingAdapter }

    public func selectModel(_ model: ChatModel) {
        guard model != selectedModel, canSwitchModels else { return }
        unload()
        liveMetrics = nil
        errorBanner = nil
        packState = .idle
        packedCacheStatus = nil
        restoring = true
        selectedModel = model
        restoreModelSettings()
        restoring = false
        adoptDownloadedModel()
        if !supportsVision { pendingAttachments = [] }
        persist()
        // The idle listener must announce the restored folder, not the one we just left.
        refreshIdleAPIServer()
        refreshPackedCacheStatus()
    }

    /// True when this Mac has enough unified memory to load Nano 95B resident (~36.9 GiB).
    public var nanoFitsResident: Bool { systemMemoryGiB >= 44 }

    /// Context window for a model whose setting was never saved. Resident Nano only pays for the context it uses, so it
    /// can start at 128k. Streamed models reserve the full context out of their RAM budget, so they stay at 32k.
    public func defaultContext(for model: ChatModel) -> Int {
        model == .nano && nanoFitsResident ? 131_072 : 32_768
    }

    /// Set when this Mac's memory runs out before the chosen context window is full.
    public var contextMemoryWarning: String? {
        guard !nativeDemoMode else { return nil }
        if useNVMeStreaming {
            guard maxContext > defaultContext(for: selectedModel), packedCacheStatus?.budgetFeasible == false else { return nil }
            return "Doesn't fit the \(Int(ramBudgetGB)) GB RAM budget. Raise the budget or choose a smaller window."
        }
        guard let engine = attachedEngine?.engine, engine.streamedLayerCount == 0 else { return nil }
        return Self.contextMemoryWarning(chosen: maxContext, fits: engine.contextRowsThatFit)
    }

    nonisolated static func contextMemoryWarning(chosen: Int, fits: Int) -> String? {
        guard fits < chosen else { return nil }
        return "GPU memory has room for about \(contextLabel(fits)) with this model. Longer chats stop there."
    }

    /// Hardware memory guidance shown before downloading or loading a model (`nil` when no caveat applies).
    public func memoryGuidance(for model: ChatModel) -> (message: String, isWarning: Bool)? {
        let totalGB = Int(systemMemoryGiB.rounded())
        if downloads.checkpoint(for: model) == .nanoOriginal {
            guard !nanoFitsResident else { return nil }
            return (
                message: systemMemoryGiB < 36
                    ? "This Mac has \(totalGB) GB of memory, too little for the original weights. Turn them off to get the 2-bit version."
                    : "On a \(totalGB) GB Mac only a few of the original experts fit in memory, so replies will be very slow.",
                isWarning: true
            )
        }
        switch model {
        case .nano:
            guard !nanoFitsResident else { return nil }
            return (
                message: "This Mac has \(totalGB) GB of memory. Nano needs 48 GB to run fully in memory, so here it reads part of itself from the SSD, which is slower. Chatporteur turns on Stream experts from SSD (LFRU) for you. After the download, click Pack Experts in the inspector.",
                isWarning: true
            )
        case .flash:
            if systemMemoryGiB < 24 {
                return (
                    message: "This Mac has \(totalGB) GB of unified memory. Flash needs ~12 GiB just for non-streamed weights plus cache and KV headroom, so it likely will not have enough memory to load reliably on a 16 GB Mac.",
                    isWarning: true
                )
            }
            if systemMemoryGiB < 44 {
                return (
                    message: "Flash streams 87.8 GiB of experts from SSD. On a \(totalGB) GB Mac it fits fewer hot experts in RAM, so generation will rely more on SSD reads.",
                    isWarning: false
                )
            }
            return nil
        }
    }

    public func loadDownloadedModel(_ model: ChatModel) {
        guard canSwitchModels, let url = downloads.installedURL(model) else { return }
        selectModel(model)
        // Settings the user changed since the folder was set are kept, unless this Mac can't load the model that way.
        if modelPath != url.path || (needsStreaming(url) && !useNVMeStreaming) { useDownloadedFolder(url) }
        downloads.isPresented = false
        isInspectorVisible = true
        // Without packed experts, Nano on a small Mac waits for Pack Experts in the inspector.
        if model == .flash || nanoFitsResident || nvmeStreamingReady { load() }
    }

    /// Whether the selected model, downloaded to `folder`, has to read experts from the SSD on this Mac.
    private func needsStreaming(_ folder: URL) -> Bool {
        selectedModel == .flash || !nanoFitsResident || downloads.managedCheckpoint(at: folder.path) == .nanoOriginal
    }

    /// Use the downloaded copy of the selected model when no folder is set, so that its memory settings can be changed
    /// before the first load. Loads nothing.
    func adoptDownloadedModel() {
        guard needsModelFolder, !nativeDemoMode, backend == nil, canSwitchModels,
              let url = downloads.installedURL(selectedModel) else { return }
        useDownloadedFolder(url)
        awaitsFirstLoad = true
    }

    /// Point the selected model at its downloaded folder, with the memory settings that suit this Mac.
    private func useDownloadedFolder(_ url: URL) {
        modelPath = url.path
        packedExpertsPath = ""
        useNVMeStreaming = needsStreaming(url)
        guard useNVMeStreaming else { return }
        if selectedModel == .nano { nvmePackScope = .all }
        ramBudgetGB = streamingBudgetGB(upTo: downloads.managedCheckpoint(at: url.path) == .nano ? 24 : 32)
    }

    private func streamingBudgetGB(upTo limit: Double) -> Double { max(10, min(limit, gpuSafeBudgetGiB)) }

    /// A folder like Flash's has its experts only in `packed_experts/`, so it can't load without streaming. Give it the
    /// settings a download gets. Other folders keep the user's settings.
    private func streamIfFolderNeedsIt() {
        guard !needsModelFolder, PackedExperts.isOnlyCopyOfExperts(inModel: modelPath) else { return }
        packedExpertsPath = ""
        useNVMeStreaming = true
        ramBudgetGB = streamingBudgetGB(upTo: 32)
    }

    public var needsModelFolder: Bool {
        modelPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// Streaming is requested *and* usable (a packed manifest exists); only then are packed experts passed on.
    public var nvmeStreamingReady: Bool {
        useNVMeStreaming && !nativeDemoMode && PackedExperts.hasPack(in: resolvedPackedExpertsPath)
    }

    /// Why Load is blocked by the streaming settings (nil = not blocked).
    public var nvmeLoadBlocker: String? {
        guard useNVMeStreaming, !nativeDemoMode else { return nil }
        if isPacking { return "Packing experts… Load becomes available when packing finishes." }
        if !PackedExperts.hasPack(in: resolvedPackedExpertsPath) {
            return "NVMe streaming is on, but no experts are packed yet. Click Pack Experts first (or turn streaming off)."
        }
        return nil
    }

    /// Estimated KV + DSA-indexer cache bytes once a conversation fills the configured `maxContext`.
    /// The engine starts with 8k tokens and grows on demand.
    public var estimatedKVCacheBytes: Int {
        if let e = attachedEngine?.engine {
            return e.config.kvCacheBytes(maxContext: maxContext, includeMTP: e.hasMTP, fp8: e.usesFP8Cache)
        }
        // Nano: 8 trunk * (528 + 132) FP8 + 1 MTP * (256+256+128) * 4 + 32 * 4 = 7,968 B/tok
        // Flash: 12 trunk * (528 + 132) FP8 + 32 * 4 = 8,048 B/tok
        return maxContext * (selectedModel == .nano ? 7_968 : 8_048)
    }

    public var backendConfiguration: BackendConfiguration {
        let streaming = nvmeStreamingReady
        return BackendConfiguration(modelPath: modelPath,
                                    packedExpertsPath: streaming ? resolvedPackedExpertsPath : nil,
                                    ramBudgetGB: streaming ? ramBudgetGB : nil,
                                    maxContext: maxContext,
                                    demoMode: nativeDemoMode,
                                    diskSessionCacheEnabled: diskSessionCacheEnabled,
                                    diskSessionCacheMaxBytes: diskSessionCacheMaxBytes,
                                    diskSessionCacheDirectory: diskSessionCacheDirectory.path)
    }

    public func load() {
        guard !loadState.isLoading, !isApplyingAdapter else { return }
        if needsModelFolder && !nativeDemoMode {
            loadState = .failed("Choose the \(selectedModel.label) model folder in the inspector.")
            isInspectorVisible = true
            return
        }
        if let why = nvmeLoadBlocker {
            loadState = .failed(why)
            return
        }
        awaitsFirstLoad = false
        let cfg = backendConfiguration
        if isGenerating { stop() }
        preparation.cancel()
        // Stop the shared API server & detach the old engine first so Reload never holds two ~35 GiB copies at once.
        // Without an engine, the server may hold the request this load is for.
        if attachedEngine != nil { stopAPIServer() }
        attachedEngine = nil
        let old = backend
        backend = nil
        let previousUnload = pendingUnload
        loadedConfiguration = cfg
        isCancellingLoad = false
        loadState = .loading("Loading Metal engine…")
        errorBanner = nil
        loadTask = Task { [weak self] in
            await previousUnload?.value
            await old?.unload()
            guard let self else { return }
            if Task.isCancelled { self.finishCancelledLoad(); return }
            let b = self.makeBackend()
            self.backend = b
            do {
                if self.speech.hasRecordings { self.loadState = .loading("Waiting for transcription to finish…") }
                try await self.speech.beginChatLoad()
                defer { self.speech.endChatLoad() }
                try Task.checkCancellation()
                self.loadState = .loading("Loading Metal engine…")
                let info = try await b.load(cfg)
                // Finish actor hops before publishing readiness and starting the shared API.
                let engine = await b.loadedEngine()
                guard await self.continuesLoad(of: b) else { return }
                self.attachedEngine = engine
                self.adapterWasUpdated = false
                var adapterFailed = false
                if let adapter = self.activeAdapter {
                    do {
                        // An imported folder can be moved, or its disk ejected.
                        guard let url = self.adapters.installedURL(for: adapter) else { throw CocoaError(.fileNoSuchFile) }
                        let summary = try await b.applyLoRA(path: url.path, scale: Float(self.adapterScale))
                        guard await self.continuesLoad(of: b) else { return }
                        self.activeLoRASummary = summary
                    } catch {
                        guard await self.continuesLoad(of: b) else { return }
                        adapterFailed = true
                        self.selectedAdapterID = nil
                        self.activeLoRASummary = nil
                        self.persist()
                        self.errorBanner = "Could not load LoRA adapter \(adapter.name): \(error.localizedDescription)"
                    }
                } else {
                    self.activeLoRASummary = nil
                }
                self.loadState = .ready(info)
                self.persist()   // the next launch loads this model, even if no setting was ever changed
                self.streamingMetrics = info.streaming
                // Sessions are saved in the background, often after the reply that made them has ended.
                engine?.engine.onDiskSessionCacheChange = { [weak self] in
                    Task { @MainActor [weak self] in self?.refreshDiskSessionCacheUsage() }
                }
                let limitMoved = self.diskSessionCacheMaxBytes != cfg.diskSessionCacheMaxBytes
                if limitMoved { self.diskLimitEdits += 1 }
                if limitMoved || self.diskSessionCacheEnabled != cfg.diskSessionCacheEnabled { self.syncDiskSessionCache() }
                self.refreshDiskSessionCacheUsage()
                if adapterFailed { self.apiServer?.engineUnavailable() }   // API requests that waited were meant for it too
                self.syncAPIServer()
                self.applyUpdatedAdapter()   // if it was updated while the model read the old files
                if adapterFailed {
                    self.isQueueHeld = !self.queuedMessages.isEmpty   // they were meant for the adapter
                } else {
                    self.sendQueuedNow()
                }
                self.prepareAttachedImages()
            } catch {
                guard self.backend === b else { await b.unload(); return }
                if error is CancellationError || Task.isCancelled {
                    self.loadState = .idle
                } else {
                    self.loadState = .failed(error.localizedDescription)
                    self.errorBanner = error.localizedDescription
                }
                self.loadedConfiguration = nil
                self.attachedEngine = nil
                self.loadTask = nil   // before the wait: another load can start during it, and has to stay cancellable
                await b.unload()
                if self.backend === b { self.backend = nil }
                return
            }
            self.loadTask = nil
        }
    }

    /// Saved download paths must pass the same checks as the download window. A hand-picked
    /// checkpoint can have a different layout, including weights without an index.
    private func hasCheckpoint(for model: ChatModel, at path: String) -> Bool {
        if let managed = downloads.managedCheckpoint(at: path), managed.model == model { return downloads.isInstalled(managed) }
        return Self.hasCheckpoint(at: path)
    }

    /// The folder has a configuration and all of its weight files. An interrupted deletion can leave some of them.
    nonisolated static func hasCheckpoint(at path: String) -> Bool {
        let fm = FileManager.default, dir = URL(fileURLWithPath: path)
        guard !path.isEmpty, fm.fileExists(atPath: dir.appendingPathComponent("config.json").path) else { return false }
        if let data = try? Data(contentsOf: dir.appendingPathComponent("model.safetensors.index.json")) {
            let index = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            guard let files = index?["weight_map"] as? [String: String], !files.isEmpty else { return false }
            return Set(files.values).allSatisfy { fm.fileExists(atPath: dir.appendingPathComponent($0).path) }
        }
        return ((try? fm.contentsOfDirectory(atPath: path)) ?? []).contains { $0.hasSuffix(".safetensors") }
    }

    /// Whether `load()` may go on with `b` after a wait. If it was cancelled or replaced meanwhile, `b` is unloaded.
    private func continuesLoad(of b: any InferenceBackend) async -> Bool {
        if backend === b {
            if !Task.isCancelled { return true }
            backend = nil
            finishCancelledLoad()
        }
        await b.unload()
        return false
    }

    private func finishCancelledLoad() {
        loadState = .idle
        loadedConfiguration = nil
        attachedEngine = nil
        loadTask = nil
    }

    /// The load stops within a moment, except in its last seconds, which can't be interrupted.
    public func cancelLoad() {
        guard loadState.isLoading, let loadTask else { return }
        isCancellingLoad = true
        servesOnDemand = false
        stopAPIServer()
        loadState = .loading("Cancelling…")
        loadTask.cancel()
    }

    /// Get the model used last ready to load on first use, or load it now with `loadsModelAtLaunch`. Once per launch. Does
    /// nothing when there is none: nothing was saved yet, or the checkpoint or its packed experts are gone. If the app died
    /// during the last automatic load, it isn't loaded now either, because that could crash every launch.
    ///
    /// If Flash was used last and its checkpoint is gone, Nano is used instead when it is installed. Flash keeps its
    /// settings and stays in the model picker.
    public func loadLastUsedModel() {
        guard !didAutoLoad else { return }
        didAutoLoad = true
        adoptDownloadedModel()
        guard !nativeDemoMode, loadState == .idle, defaults.string(forKey: Key.selection) != nil else { return }
        let died = defaults.bool(forKey: Key.autoLoading)
        defaults.removeObject(forKey: Key.autoLoading)
        if !hasCheckpoint(for: selectedModel, at: modelPath) {
            guard selectedModel == .flash else { return }
            // Nano's original keys have no prefix, see `modelKey`.
            let nano = defaults.string(forKey: Key.model) ?? BackendConfiguration.defaultModelPath
            guard hasCheckpoint(for: .nano, at: nano), nanoFitsResident || defaults.bool(forKey: Key.useNVMe) else { return }
            selectModel(.nano)
        }
        guard nvmeLoadBlocker == nil else { return }
        servesOnDemand = true
        syncAPIServer()
        guard loadsModelAtLaunch, !died else { return }
        defaults.set(true, forKey: Key.autoLoading)
        load()
        let task = loadTask
        Task { [defaults] in
            await task?.value
            defaults.removeObject(forKey: Key.autoLoading)
        }
    }

    /// Offload the active model (stops the shared API server first, then frees Metal buffers). Awaitable for tests.
    @discardableResult
    public func unload() -> Task<Void, Never> {
        stop()
        preparation.cancel()
        loadTask?.cancel()
        loadTask = nil
        if backend != nil {
            servesOnDemand = false
            stopAPIServer()
        }
        attachedEngine = nil
        let b = backend
        backend = nil
        loadState = .idle
        loadedConfiguration = nil
        activeLoRASummary = nil
        isApplyingAdapter = false
        streamingMetrics = nil
        let prev = pendingUnload
        let t = Task { await prev?.value; await b?.unload() }
        pendingUnload = t
        return t
    }

    // MARK: Embedded Local API Server (shares the loaded MistralEngine)

    /// Closing the last window quits the app, unless API clients may still need it. macOS also asks when the menu bar
    /// menu closes, and turning the server off there must not quit.
    public var quitsWithLastWindow: Bool { !apiServerEnabled && !runsInMenuBar }

    /// One line for the menu bar: what the server is doing.
    public var apiServerSummary: String {
        switch apiServerStatus {
        case .failed: return "Server couldn't start"
        case .running(let port, _):
            if loadState.isLoading { return "Loading \(selectedModel.label)…" }
            if case .failed = loadState { return "\(selectedModel.label) couldn't load" }
            if !loadState.isReady { return "Ready on port \(port), loads \(selectedModel.label) when used" }
            switch activeAPIRequests {
            case 0: return "Ready on port \(port)"
            case let n:
                let doing = isReadingAPIPrompt ? "Reading the prompt" : "Answering a request"
                return n == 1 ? doing : "\(doing), \(n - 1) waiting"   // the model takes one at a time
            }
        case .stopped:
            if !apiServerEnabled { return "Server is off" }
            return loadState.isLoading ? "Loading \(selectedModel.label)…" : "Waiting for a model"
        }
    }

    /// Base URL for OpenAI-compatible clients, which expect the `/v1`.
    public var openAIBaseURL: String? { apiBaseURL.map { $0 + "/v1" } }

    private func syncLiveAPIOptions() {
        liveAPIOptions.update(optimizations: optimizations, speculative: speculativeEnabled,
                              effort: reasoningEffort.core, maxTokens: customMaxTokens ?? 4_096,
                              repetitionPenalty: repetitionPenalty, loopBreaker: loopBreaker)
    }

    private func refreshIdleAPIServer() {
        if apiServerEnabled, servesOnDemand, loadState == .idle { syncAPIServer() }
    }

    private func syncAPIServer() {
        let loaded = loadState.isReady ? attachedEngine : nil
        guard apiServerEnabled, loaded.map({ $0.engine.tokenizer != nil }) ?? canServeOnDemand else {
            stopAPIServer()
            return
        }
        func connect(_ server: LocalHTTPServer) {
            if let (engine, name) = loaded { server.attach(engine, name: name) } else { server.announce(name: modelFolderName) }
        }
        let requestedPort = apiServerPort == 0 ? 0 : ((1024...65535).contains(apiServerPort) ? apiServerPort : 8766)
        if let existing = apiServer, existing.isRunning, apiServerRequestedPort == requestedPort {
            connect(existing)
            apiServerStatus = .running(port: existing.boundPort, requests: existing.requestCount)
            return
        }
        stopAPIServer()
        // `liveAPIOptions` supplies the request defaults, so settings changed later apply too.
        let cfg = LocalServerConfig(host: "127.0.0.1", port: requestedPort, autoPickPort: requestedPort != 0)
        do {
            let server = try LocalHTTPServer(config: cfg)
            let box = liveAPIOptions
            server.configTransform = { c in box.apply(to: &c) }
            let preparation = preparation, client = backend
            // Runs for each request that will use the model, before it waits for its turn.
            server.optionsTransform = { [weak client] o in
                preparation.apiRequestArrived()
                client?.keepRetryState()
                box.apply(to: &o)
            }
            let speech = speech, voxtral = voxtral.installer
            server.onTranscribe = { file, isCancelled in
                guard voxtral.installed else {
                    throw APIRequestError("Transcribing needs Voxtral. In Chatporteur, open Chat → Download Models…, turn on Dictation and click Download.")
                }
                preparation.apiRequestArrived()
                return try speech.transcribe(file: file, isCancelled: isCancelled) {
                    try speech.transcriber(model: voxtral.destination, delay: SpeechHost.fileDelay)
                }
            }
            server.onRequestCompleted = { [weak self] telemetry, count in
                Task { @MainActor [weak self] in
                    self?.handleAPIRequestCompleted(telemetry: telemetry, count: count)
                }
            }
            server.onActivityChanged = { [weak self, weak server] in
                Task { @MainActor [weak self, weak server] in
                    guard let self, let server, self.apiServer === server else { return }
                    let active = server.activeRequests
                    if self.activeAPIRequests != active { self.activeAPIRequests = active }
                    let reading = server.isReadingPrompt
                    if self.isReadingAPIPrompt != reading { self.isReadingAPIPrompt = reading }
                }
            }
            server.onEngineNeeded = { [weak self, weak server] in
                Task { @MainActor [weak self, weak server] in
                    guard let server else { return }
                    guard let self, self.apiServer === server else { server.engineUnavailable(); return }
                    // Not after a failed load, or a client that retries would repeat it forever.
                    if self.loadState == .idle, self.servesOnDemand, self.canLoadForUse { self.load() }
                    if !self.loadState.isReady && !self.loadState.isLoading { server.engineUnavailable() }
                }
            }
            connect(server)
            server.start()
            apiServerActivity = ProcessInfo.processInfo.beginActivity(options: .userInitiatedAllowingIdleSystemSleep,
                                                                      reason: "Serving the local API")
            apiServer = server
            apiServerRequestedPort = requestedPort
            apiServerStatus = .running(port: server.boundPort, requests: 0)
        } catch {
            apiServer = nil
            apiServerRequestedPort = nil
            apiServerStatus = .failed(error.localizedDescription)
        }
    }

    private var canServeOnDemand: Bool {
        servesOnDemand && !loadState.isReady && !nativeDemoMode && nvmeLoadBlocker == nil
            && hasCheckpoint(for: selectedModel, at: modelPath)
    }

    /// How API clients know the model.
    private var modelFolderName: String { URL(fileURLWithPath: modelPath).lastPathComponent }

    private func stopAPIServer() {
        apiServer?.stop()
        apiServer = nil
        apiServerRequestedPort = nil
        apiServerStatus = .stopped
        activeAPIRequests = 0
        isReadingAPIPrompt = false
        if let activity = apiServerActivity { ProcessInfo.processInfo.endActivity(activity) }
        apiServerActivity = nil
    }

    private func handleAPIRequestCompleted(telemetry: TelemetrySnapshot, count: Int) {
        if let port = apiServer?.boundPort {
            apiServerStatus = .running(port: port, requests: count)
        }
        guard !isGenerating else { return }
        liveMetrics = NativeMetalInferenceClient.metrics(telemetry, final: true)
        if let engine = attachedEngine?.engine, engine.streamedLayerCount > 0,
           let s = NativeMetalInferenceClient.streaming(
               telemetry, totalExperts: engine.config.nRoutedExperts, layers: engine.streamedLayerCount,
               coldSlots: engine.plannedColdSlots) {
            streamingMetrics = s
        }
        refreshDiskSessionCacheUsage()
    }

    // MARK: Disk session cache

    /// Run changes one after another and off the main actor, since they can wait for session files being written.
    /// `work` runs on the main actor when its turn comes and returns the part to run in the background.
    @discardableResult
    private func queueDiskCacheWork(_ work: @escaping @MainActor (AppState) -> @Sendable () -> Void) -> Task<Void, Never> {
        let previous = diskCacheWork
        let t = Task { [weak self] in
            await previous?.value
            guard let job = self.map({ work($0) }) else { return }
            await Task.detached(priority: .userInitiated, operation: job).value
            guard let self else { return }
            self.diskLimitEditsApplied = self.diskLimitEditsInWork
            self.refreshDiskSessionCacheUsage()
        }
        diskCacheWork = t
        return t
    }

    /// Apply the current settings. Slider moves made before a queued change starts are part of it. Switching the cache
    /// off deletes what it saved.
    private func syncDiskSessionCache() {
        guard !diskCacheSyncQueued else { return }
        diskCacheSyncQueued = true
        queueDiskCacheWork { s in
            s.diskCacheSyncQueued = false
            let engine = s.attachedEngine?.engine, enabled = s.diskSessionCacheEnabled
            let maxBytes = s.diskSessionCacheMaxBytes, directory = s.diskSessionCacheDirectory
            let deleteFiles = s.diskCacheDeleteQueued
            s.diskCacheDeleteQueued = false
            let limitMoved = s.diskLimitEdits != s.diskLimitEditsApplied
            s.diskLimitEditsInWork = s.diskLimitEdits
            return {
                engine?.configureDiskSessionCache(enabled: enabled, maxBytes: maxBytes, directory: directory.path,
                                                  keepsSharedLimit: !limitMoved)
                if limitMoved && (engine == nil || !enabled) { DiskSessionStore.setSharedLimit(maxBytes, in: directory) }
                if deleteFiles { Self.clear(directory, engine) }
            }
        }
    }

    private nonisolated static func clear(_ directory: URL, _ engine: MistralEngine?) {
        if let engine, engine.hotSessionStats.diskEnabled {
            engine.clearDiskSessionCache()
        } else {
            DiskSessionStore.clearDirectory(directory)
        }
    }

    /// Delete a chat's saved sessions from RAM and disk, including any that a running reply would still save.
    private func deleteSavedSessions(of id: UUID) {
        let owner = id.uuidString
        attachedEngine?.engine.forgetSessions(owner: owner)
        queueDiskCacheWork { s in
            let directory = s.diskSessionCacheDirectory
            return { DiskSessionStore.removeOwners(in: directory) { $0 == owner } }
        }
    }

    /// Once per launch: delete sessions of chats that no longer exist, in case the app quit before finishing.
    public func pruneDiskSessionCache() {
        guard !didPruneDiskSessionCache else { return }
        didPruneDiskSessionCache = true
        queueDiskCacheWork { s in
            let known = Set(s.conversations.map(\.id.uuidString)), directory = s.diskSessionCacheDirectory
            return { DiskSessionStore.removeOwners(in: directory) { !known.contains($0) } }
        }
    }

    public func refreshDiskSessionCacheUsage() {
        // While the cache is off the engine has no store, but earlier sessions can still be on disk.
        let limit: Int?
        if let stats = attachedEngine?.engine.hotSessionStats, stats.diskEnabled {
            diskSessionCacheEntries = stats.diskEntries
            diskSessionCacheBytes = stats.diskBytes
            limit = stats.diskMaxBytes
        } else {
            let usage = DiskSessionStore.currentUsage(directory: diskSessionCacheDirectory)
            diskSessionCacheEntries = usage.entries
            diskSessionCacheBytes = usage.bytes
            limit = DiskSessionStore.sharedLimit(in: diskSessionCacheDirectory)
        }
        // Another program may have changed the folder's limit. A change made here that is still on its way wins.
        if let limit, limit > 0, limit != diskSessionCacheMaxBytes, diskLimitEdits == diskLimitEditsApplied {
            adoptingDiskLimit = true
            diskSessionCacheGB = Double(limit) / 1_073_741_824
            adoptingDiskLimit = false
        }
    }

    @discardableResult
    public func clearDiskSessionCache() -> Task<Void, Never> {
        queueDiskCacheWork { s in
            let engine = s.attachedEngine?.engine, directory = s.diskSessionCacheDirectory
            return { Self.clear(directory, engine) }
        }
    }

    // MARK: NVMe packed-experts cache

    /// Folder that holds `packed/`: Application Support, or a temporary folder in tests.
    private let packedRoot: URL

    /// `~/Library/Application Support/Chatporteur/packed/<model-folder-name>`.
    private func defaultPackedDirectory(forModel modelPath: String) -> String {
        let name = URL(fileURLWithPath: modelPath).standardizedFileURL.lastPathComponent
        return packedRoot.appendingPathComponent("packed/\(name.isEmpty ? "model" : name)").path
    }

    public var resolvedPackedExpertsPath: String {
        let p = packedExpertsPath.trimmingCharacters(in: .whitespaces)
        if !p.isEmpty { return (p as NSString).expandingTildeInPath }
        let embedded = (modelPath as NSString).appendingPathComponent("packed_experts")
        if !modelPath.isEmpty && PackedExperts.hasPack(in: embedded) { return embedded }
        return defaultPackedDirectory(forModel: modelPath)
    }

    private func packedInputsChanged(_ changed: Bool) {
        guard changed, !restoring else { return }
        refreshPackedCacheStatus()
    }

    /// Re-probe the packed cache (safetensors headers + `manifest.json` + free disk) off the main actor.
    @discardableResult
    public func refreshPackedCacheStatus() -> Task<Void, Never> {
        statusGeneration += 1
        if needsModelFolder {
            packedCacheStatus = nil
            return Task {}
        }
        let gen = statusGeneration
        let model = modelPath, dir = resolvedPackedExpertsPath, budget = ramBudgetGB, scope = nvmePackScope
        let ctxLen = maxContext
        return Task { [weak self] in
            let s = await Task.detached(priority: .utility) {
                AppState.probePackedCache(modelPath: model, directory: dir, ramBudgetGB: budget, scope: scope,
                                          maxContext: ctxLen)
            }.value
            guard let self, gen == self.statusGeneration else { return }
            self.packedCacheStatus = s
        }
    }

    /// Fast, read-only probe (no weight bytes are read).
    public nonisolated static func probePackedCache(modelPath: String, directory: String, ramBudgetGB: Double,
                                                    scope: NVMePackScope, maxContext: Int = 32_768) -> PackedCacheStatus {
        let fm = FileManager.default
        let det = try? PackedExperts.detectMoELayers(in: modelPath)
        let moeLayers = det?.layers ?? []
        var packedLayers: [Int] = []
        var packedBytes: Int64 = 0
        let manifest = try? PackedManifest.load(directory: directory)
        if let m = manifest {
            for li in m.layerIndices {
                guard let l = m.layer(li) else { continue }
                let p = (directory as NSString).appendingPathComponent(l.file)
                guard let size = (try? fm.attributesOfItem(atPath: p))?[.size] as? Int, size > 0, size == l.fileBytes else { continue }
                packedLayers.append(li)
                packedBytes += Int64(size)
            }
        }
        // free space on the volume that holds (or will hold) the cache
        var probe = URL(fileURLWithPath: directory)
        while !fm.fileExists(atPath: probe.path) && probe.pathComponents.count > 1 { probe.deleteLastPathComponent() }
        let free = (try? probe.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? 0

        var hot = 0
        var footprint: Int64 = 0
        var feasible = true
        if let cfg = try? MistralModelConfig.load(path: modelPath) {
            let streamed = packedLayers.isEmpty ? scope.layers(from: moeLayers) : packedLayers
            let E = cfg.nRoutedExperts
            if let nonStreamed = try? PackedExperts.nonStreamedBytes(in: modelPath, streamedLayers: streamed) {
                let readsLongChunks = manifest.map { !$0.layers.isEmpty && $0.layers.values.allSatisfy { $0.mode == "oqh2" } } ?? false
                func headroomBytes(chunkBytes: Int) -> Int {
                    PackedExperts.headroomBytes(
                        forKVCacheBytes: cfg.kvCacheBytes(maxContext: maxContext, includeMTP: cfg.mtp != nil, maxRows: 32,
                                                          fp8: cfg.supportsFP8Cache),
                        chunkBytes: chunkBytes)
                }
                let readsMXFP4 = manifest.map { PackedExperts.allMXFP4($0) } ?? false
                let shortHeadroom = headroomBytes(chunkBytes: 0)
                let stagingBytes = manifest.map { readsMXFP4 ? PackedExperts.promptStagingBytes($0) : 0 } ?? 0
                var headroom = headroomBytes(chunkBytes: readsLongChunks || readsMXFP4 ? cfg.streamedChunkBytes + stagingBytes : 0)
                if let m = manifest, !m.layers.isEmpty {
                    let sharedCold = m.layers.values.allSatisfy { $0.mode == "oqh2" }
                    var cold = sharedCold ? PackedExperts.sharedColdSlots(config: cfg)
                        : PackedExperts.defaultColdSlots(config: cfg, manifest: m)
                    let perSlot = m.layers.values.reduce(0) { $0 + $1.recordBytes }
                    func planned() -> [Int: Int]? {
                        PackedExperts.feasiblePerLayerHotSlots(ramBudgetGB: ramBudgetGB, config: cfg, manifest: m,
                            nonStreamedBytes: nonStreamed, coldSlots: cold, sharedColdSlab: sharedCold,
                            earlyBoost: 1.5, headroomBytes: headroom)
                    }
                    var plan = planned()
                    if plan == nil && readsMXFP4 {   // the engine then reads long chunks one by one, or else short ones
                        headroom = headroomBytes(chunkBytes: cfg.longChunkBytes(rows: EngineOptions().streamedPrefillChunkRows))
                        plan = planned()
                    }
                    if plan == nil && readsMXFP4 {
                        headroom = shortHeadroom
                        plan = planned()
                    }
                    feasible = plan != nil
                    if var slots = plan, !slots.isEmpty {
                        PackedExperts.retainInlineExperts(config: cfg, manifest: m, hot: &slots, cold: &cold)
                        plan = slots
                        hot = slots.values.reduce(0, +) / slots.count
                    }
                    let coldBytes = sharedCold ? cold * (m.layers.values.map(\.recordBytes).max() ?? 0) : cold * perSlot
                    let hotBytes = m.layerIndices.reduce(0) {
                        $0 + (plan?[$1] ?? min(16, m.layer($1)?.numExperts ?? E)) * (m.layer($1)?.recordBytes ?? 0)
                    }
                    footprint = Int64(nonStreamed + coldBytes + headroom + hotBytes)
                } else {
                    let rec = Int((det?.estimatedBytesPerLayer ?? 0) / Int64(max(1, E)))
                    let cold = streamed.count * rec > (100 << 20) ? max(cfg.numExpertsPerTok * 2, 20) : cfg.numExpertsPerTok * 8
                    hot = PackedExperts.planHotSlots(ramBudgetGB: ramBudgetGB, numExperts: E, coldSlots: cold,
                                                     streamedLayers: streamed.count, recordBytes: rec,
                                                     nonStreamedBytes: nonStreamed, headroomBytes: headroom)
                    footprint = Int64(nonStreamed) + Int64(streamed.count) * Int64(min(hot, E) + cold) * Int64(rec)
                        + Int64(headroom)
                }
            }
        }
        let totalMoE = max(moeLayers.count, packedLayers.count)
        let estFull = max((det?.estimatedBytesPerLayer ?? 0) * Int64(moeLayers.count), packedBytes)
        return PackedCacheStatus(directory: directory, packedLayerCount: packedLayers.count,
                                 totalMoELayerCount: totalMoE, packedBytes: packedBytes,
                                 estimatedFullBytes: estFull,
                                 freeDiskBytes: Int64(free), suggestedHotSlots: hot, estimatedFootprintBytes: footprint,
                                 budgetFeasible: feasible)
    }

    /// Pack the selected scope's MoE layers into the resolved cache folder (off the main actor, live progress).
    @discardableResult
    public func startPackingExperts() -> Task<Void, Never>? {
        guard !isPacking else { return nil }
        let model = modelPath, dir = resolvedPackedExpertsPath, scope = nvmePackScope
        guard FileManager.default.fileExists(atPath: model) else {
            packState = .failed("The selected model folder is missing. Select a valid checkpoint before packing.")
            return nil
        }
        guard selectedModel != .flash, !PackedExperts.isOnlyCopyOfExperts(inModel: model) else {
            packState = .failed("\(selectedModel.label) stores its only copy of the experts in the prepared model folder.")
            return nil
        }
        let flag = PackCancelFlag()
        packCancel = flag
        packState = .packing(completed: 0, total: 0, layer: -1, bytesWritten: 0)
        refreshIdleAPIServer()
        errorBanner = nil
        let t = Task { [weak self] in
            let result: Result<PackedManifest, Error> = await Task.detached(priority: .utility) {
                do {
                    let det = try PackedExperts.detectMoELayers(in: model)
                    let layers = scope.layers(from: det.layers)
                    guard !layers.isEmpty else { throw SafetensorsError.missingTensor("MoE switch_mlp layers in \(model)") }
                    return .success(try PackedExpertsWriter.packCheckpoint(
                        modelDirectory: model, to: dir, layers: layers, isCancelled: { flag.isSet },
                        onProgress: { p in Task { @MainActor in self?.applyPackProgress(p, flag) } }))
                } catch {
                    return .failure(error)
                }
            }.value
            guard let self, self.packCancel === flag else { return }
            self.packCancel = nil
            self.packTask = nil
            switch result {
            case .success: self.packState = .idle
            case .failure(let e):
                if e is PackCancelled { self.packState = .idle } else {
                    self.packState = .failed(e.localizedDescription)
                }
            }
            self.refreshIdleAPIServer()
            await self.refreshPackedCacheStatus().value
        }
        packTask = t
        return t
    }

    private func applyPackProgress(_ p: PackProgress, _ flag: PackCancelFlag) {
        guard packCancel === flag, case .packing(let done, _, _, let bytes) = packState,
              p.completedLayers >= done, p.bytesWritten >= bytes else { return }
        packState = .packing(completed: p.completedLayers, total: p.totalLayers, layer: p.currentLayer,
                             bytesWritten: p.bytesWritten)
    }

    public func cancelPackingExperts() { packCancel?.set() }

    /// Only remove layers that can be rebuilt from this checkpoint. Flash stores its only copy here.
    @discardableResult
    public func deletePackedCache() -> Task<Void, Never> {
        guard !isPacking else { return refreshPackedCacheStatus() }
        let dir = resolvedPackedExpertsPath
        guard FileManager.default.fileExists(atPath: modelPath) else {
            errorBanner = "Cannot delete packed files because the selected model folder is missing."
            return refreshPackedCacheStatus()
        }
        let directory = URL(fileURLWithPath: dir).resolvingSymlinksInPath().standardizedFileURL
        guard selectedModel != .flash,
              let source = try? PackedExperts.detectMoELayers(in: modelPath), !source.layers.isEmpty,
              let manifest = try? PackedManifest.load(directory: directory.path),
              !manifest.source.isEmpty, !manifest.layers.isEmpty,
              URL(fileURLWithPath: manifest.source).resolvingSymlinksInPath().standardizedFileURL.path ==
                URL(fileURLWithPath: modelPath).resolvingSymlinksInPath().standardizedFileURL.path else {
            errorBanner = "Cannot verify that the original checkpoint still contains the packed experts."
            return refreshPackedCacheStatus()
        }
        let sourceLayers = Set(source.layers)
        var disposable = [URL]()
        for (key, layer) in manifest.layers {
            let file = directory.appendingPathComponent(layer.file)
            guard key == String(layer.layerIdx), sourceLayers.contains(layer.layerIdx),
                  layer.file == String(format: "layer_%02d.bin", layer.layerIdx),
                  let attrs = try? FileManager.default.attributesOfItem(atPath: file.path),
                  attrs[.type] as? FileAttributeType == .typeRegular,
                  let size = attrs[.size] as? NSNumber, size.intValue > 0, size.intValue == layer.fileBytes else {
                errorBanner = "The expert cache does not match the checkpoint. No files were removed."
                return refreshPackedCacheStatus()
            }
            disposable.append(file)
        }
        if let loaded = loadedConfiguration?.packedExpertsPath,
           URL(fileURLWithPath: loaded).resolvingSymlinksInPath().standardizedFileURL.path == directory.path { unload() }
        do {
            for file in disposable { try FileManager.default.removeItem(at: file) }
            try FileManager.default.removeItem(at: directory.appendingPathComponent(PackedExperts.manifestName))
            try? FileManager.default.removeItem(at: directory.appendingPathComponent(PackedExperts.verificationName))
        } catch {
            errorBanner = "Could not finish removing the expert cache. " + error.localizedDescription
        }
        if packState != .idle { packState = .idle }
        refreshIdleAPIServer()
        return refreshPackedCacheStatus()
    }

    private func runtimeChanged(_ changed: Bool, offload: Bool) {
        persist()
        guard changed, !restoring, offload else { return }
        if loadedConfiguration != nil || backend != nil { unload() }
        else { refreshIdleAPIServer() }
    }

    /// Synchronous teardown for app termination (releases the embedded HTTP listener socket immediately).
    public func shutdown() {
        downloads.pause()
        adapters.cancelDownload()
        voxtral.pause()
        flashVision.pause()
        dictation.cancel()
        generationTask?.cancel()
        preparation.cancel()
        loadTask?.cancel()
        defaults.removeObject(forKey: Key.autoLoading)   // quitting while the model loads is not a crash
        stopAPIServer()
        attachedEngine = nil
        backend = nil
    }

    // MARK: Memory

    private func startMemorySampling() {
        processMemoryGiB = MemorySampler.physFootprintGiB
        gpuAllocatedGiB = MemorySampler.metalAllocatedGiB
        memoryTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                guard let self else { return }
                let v = MemorySampler.physFootprintGiB
                if abs(v - self.processMemoryGiB) > 0.005 { self.processMemoryGiB = v }
                let g = MemorySampler.metalAllocatedGiB
                if abs(g - self.gpuAllocatedGiB) > 0.005 { self.gpuAllocatedGiB = g }
            }
        }
    }

    // MARK: Persistence of settings

    private enum Key {
        static let model = "modelPath", packed = "packedExpertsPath", awaitsFirstLoad = "setup.awaitsFirstLoad"
        static let useNVMe = "nvme.useStreaming", packScope = "nvme.packScope"
        static let ram = "ramBudgetGB", maxContext = "maxContext", selection = "selectedModel"
        static let apiEnabled = "api.enabled", apiPort = "api.port", menuBarIcon = "api.menuBarIcon"
        static let loadAtLaunch = "load.atLaunch"
        static let effort = "reasoningEffort", temp = "temperature", topP = "topP"
        static let repPenalty = "repetitionPenalty", loopBreaker = "loopBreaker"
        static let customMaxTokens = "maxTokens.custom", spec = "speculative"
        static let system = "systemPrompt"
        static let fastDraftHead = "opt.fastDraftHead", fastMoE = "opt.fastMoEKernel", pld = "opt.usePLD"
        static let adaptiveMTP = "opt.adaptiveMTP", lowLatency = "opt.lowLatencyScheduling"
        static let prefixCache = "opt.usePrefixCache", autoCollapse = "ui.autoCollapseReasoning"
        static let treeMTP = "opt.treeMTP"
        static let diskCacheEnabled = "diskSessionCache.enabled"
        static let diskCacheGB = "diskSessionCache.gb"
        static let dictation = "dictation.enabled"
        static let adapterID = "lora.adapterID"
        static let adapterScale = "lora.scale"
        /// Set while the model loads at launch.
        static let autoLoading = "autoLoad.running"
        /// Earlier versions always saved the limit, even when it was the default.
        static let oldMaxTokens = "maxTokens", oldDefaultMaxTokens = 4_096
        /// Flash Turbo left the app on 2026-12-22. The key is only used to clear what earlier versions saved.
        static let retiredFlashTurbo = "opt.flashTurbo"
    }

    // Keep Nano's original keys so upgrades retain existing paths and cache settings.
    private func modelKey(_ key: String, for model: ChatModel? = nil) -> String {
        (model ?? selectedModel) == .nano ? key : "flash." + key
    }

    private func restoreModelSettings() {
        let d = defaults
        let fallback = selectedModel == .nano ? BackendConfiguration.defaultModelPath : ""
        modelPath = d.string(forKey: modelKey(Key.model)) ?? fallback
        awaitsFirstLoad = d.bool(forKey: modelKey(Key.awaitsFirstLoad))
        packedExpertsPath = d.string(forKey: modelKey(Key.packed)) ?? ""
        useNVMeStreaming = d.bool(forKey: modelKey(Key.useNVMe))
        nvmePackScope = d.string(forKey: modelKey(Key.packScope)).flatMap(NVMePackScope.init) ?? .quick4
        let savedRam = d.object(forKey: modelKey(Key.ram)) as? Double ?? 16
        ramBudgetGB = min(savedRam, gpuSafeBudgetGiB)
        let savedCtx = d.object(forKey: modelKey(Key.maxContext)) as? Int ?? defaultContext(for: selectedModel)
        maxContext = max(1024, savedCtx)
        // An adapter's drive may be offline. Let load() check the files so that waiting
        // messages and API requests never silently go to the base model.
        selectedAdapterID = d.string(forKey: modelKey(Key.adapterID)).flatMap { id in
            adapters.adapter(id: id)?.model == selectedModel ? id : nil
        }
        let savedScale = d.object(forKey: modelKey(Key.adapterScale)) as? Double ?? 1.0
        adapterScale = min(max(savedScale, 0.0), 1.5)
    }

    private func restoreSettings() {
        restoring = true
        defer { restoring = false }
        let d = defaults
        selectedModel = d.string(forKey: Key.selection).flatMap(ChatModel.init) ?? .nano
        restoreModelSettings()
        if d.object(forKey: Key.apiEnabled) != nil { apiServerEnabled = d.bool(forKey: Key.apiEnabled) }
        if d.object(forKey: Key.apiPort) != nil { apiServerPort = d.integer(forKey: Key.apiPort) }
        loadsModelAtLaunch = d.bool(forKey: Key.loadAtLaunch)
        if d.object(forKey: Key.menuBarIcon) != nil { showsMenuBarIcon = d.bool(forKey: Key.menuBarIcon) }
        if let v = d.string(forKey: Key.effort).flatMap(ReasoningEffortLevel.init(stored:)) { reasoningEffort = v }
        if d.object(forKey: Key.temp) != nil { temperature = d.double(forKey: Key.temp) }
        if d.object(forKey: Key.topP) != nil { topP = min(max(d.double(forKey: Key.topP), 0.05), 1.0) }
        if d.object(forKey: Key.repPenalty) != nil { repetitionPenalty = min(max(d.double(forKey: Key.repPenalty), 1.0), 2.0) }
        if d.object(forKey: Key.loopBreaker) != nil { loopBreaker = d.bool(forKey: Key.loopBreaker) }
        if let v = (d.object(forKey: Key.customMaxTokens) ?? d.object(forKey: Key.oldMaxTokens)) as? Int,
           d.object(forKey: Key.customMaxTokens) != nil || v != Key.oldDefaultMaxTokens { customMaxTokens = max(16, v) }
        if d.object(forKey: Key.spec) != nil { speculativeEnabled = d.bool(forKey: Key.spec) }
        if let v = d.string(forKey: Key.system) { systemPrompt = v }
        if d.object(forKey: Key.fastDraftHead) != nil { fastDraftHead = d.bool(forKey: Key.fastDraftHead) }
        if d.object(forKey: Key.fastMoE) != nil { fastMoEKernel = d.bool(forKey: Key.fastMoE) }
        if d.object(forKey: Key.pld) != nil { usePLD = d.bool(forKey: Key.pld) }
        if d.object(forKey: Key.adaptiveMTP) != nil { adaptiveMTP = d.bool(forKey: Key.adaptiveMTP) }
        if d.object(forKey: Key.lowLatency) != nil { lowLatencyScheduling = d.bool(forKey: Key.lowLatency) }
        if d.object(forKey: Key.prefixCache) != nil { usePrefixCache = d.bool(forKey: Key.prefixCache) }
        if d.object(forKey: Key.treeMTP) != nil { treeMTP = d.bool(forKey: Key.treeMTP) }
        if d.object(forKey: Key.diskCacheEnabled) != nil { diskSessionCacheEnabled = d.bool(forKey: Key.diskCacheEnabled) }
        if d.object(forKey: Key.diskCacheGB) != nil { diskSessionCacheGB = d.double(forKey: Key.diskCacheGB) }
        dictationEnabled = d.bool(forKey: Key.dictation)
        d.removeObject(forKey: Key.retiredFlashTurbo)
        if d.object(forKey: Key.autoCollapse) != nil { autoCollapseReasoning = d.bool(forKey: Key.autoCollapse) }
    }

    private func persist() {
        guard !restoring else { return }
        let d = defaults
        d.set(selectedModel.rawValue, forKey: Key.selection)
        d.set(dictationEnabled, forKey: Key.dictation)
        d.set(modelPath, forKey: modelKey(Key.model))
        d.set(awaitsFirstLoad, forKey: modelKey(Key.awaitsFirstLoad))
        d.set(packedExpertsPath, forKey: modelKey(Key.packed))
        d.set(useNVMeStreaming, forKey: modelKey(Key.useNVMe))
        d.set(nvmePackScope.rawValue, forKey: modelKey(Key.packScope))
        d.set(ramBudgetGB, forKey: modelKey(Key.ram))
        d.set(maxContext, forKey: modelKey(Key.maxContext))
        if let id = selectedAdapterID {
            d.set(id, forKey: modelKey(Key.adapterID))
        } else {
            d.removeObject(forKey: modelKey(Key.adapterID))
        }
        d.set(adapterScale, forKey: modelKey(Key.adapterScale))
        d.set(apiServerEnabled, forKey: Key.apiEnabled)
        d.set(apiServerPort, forKey: Key.apiPort)
        d.set(showsMenuBarIcon, forKey: Key.menuBarIcon)
        d.set(loadsModelAtLaunch, forKey: Key.loadAtLaunch)
        d.set(reasoningEffort.rawValue, forKey: Key.effort)
        d.set(temperature, forKey: Key.temp)
        d.set(topP, forKey: Key.topP)
        d.set(repetitionPenalty, forKey: Key.repPenalty)
        d.set(loopBreaker, forKey: Key.loopBreaker)
        if let customMaxTokens { d.set(customMaxTokens, forKey: Key.customMaxTokens) }
        else { d.removeObject(forKey: Key.customMaxTokens) }
        d.removeObject(forKey: Key.oldMaxTokens)
        d.set(speculativeEnabled, forKey: Key.spec)
        d.set(systemPrompt, forKey: Key.system)
        d.set(fastDraftHead, forKey: Key.fastDraftHead)
        d.set(fastMoEKernel, forKey: Key.fastMoE)
        d.set(usePLD, forKey: Key.pld)
        d.set(adaptiveMTP, forKey: Key.adaptiveMTP)
        d.set(lowLatencyScheduling, forKey: Key.lowLatency)
        d.set(usePrefixCache, forKey: Key.prefixCache)
        d.set(treeMTP, forKey: Key.treeMTP)
        d.set(diskSessionCacheEnabled, forKey: Key.diskCacheEnabled)
        d.set(diskSessionCacheGB, forKey: Key.diskCacheGB)
        d.set(autoCollapseReasoning, forKey: Key.autoCollapse)
    }
}
