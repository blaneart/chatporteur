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

public struct StarterPrompt: Identifiable, Sendable, Equatable {
    public var id: String { title }
    public var category: String
    public var symbol: String
    public var title: String
    public var prompt: String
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

    public init(directory: String, packedLayerCount: Int, totalMoELayerCount: Int, packedBytes: Int64,
                estimatedFullBytes: Int64, freeDiskBytes: Int64, suggestedHotSlots: Int, estimatedFootprintBytes: Int64 = 0) {
        self.directory = directory; self.packedLayerCount = packedLayerCount; self.totalMoELayerCount = totalMoELayerCount
        self.packedBytes = packedBytes; self.estimatedFullBytes = estimatedFullBytes; self.freeDiskBytes = freeDiskBytes
        self.suggestedHotSlots = suggestedHotSlots
        self.estimatedFootprintBytes = estimatedFootprintBytes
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

    func update(optimizations: ZeroLossOptimizations, speculative: Bool) {
        lock.lock()
        self.optimizations = optimizations
        self.speculative = speculative
        lock.unlock()
    }

    func apply(to o: inout GenerationOptions) {
        lock.lock()
        let opt = optimizations
        let spec = speculative
        lock.unlock()
        opt.apply(to: &o)
        if !spec {
            o.useMTP = false
            o.usePLD = false
        }
    }
}

/// Root observable state for the whole app (unified pure Swift 6 + Metal engine + shared embedded API server).
@Observable @MainActor
public final class AppState {
    // MARK: Conversations
    public private(set) var conversations: [ConversationRecord] = []
    public var selectedConversationID: UUID?
    public var searchText = ""

    public let downloads: ModelDownloads

    // MARK: Layout
    public var isSidebarVisible = true
    public var isInspectorVisible = true

    // MARK: Runtime settings (persisted)
    public private(set) var selectedModel: ChatModel = .nano
    // Discrete load-time settings offload the loaded model immediately (it no longer matches them);
    // the RAM-budget slider only marks the model stale so dragging does not thrash load/unload.
    public var modelPath: String = BackendConfiguration.defaultModelPath {
        didSet { runtimeChanged(oldValue != modelPath, offload: true); packedInputsChanged(oldValue != modelPath) }
    }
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
    public var ramBudgetGB: Double = 16 {
        didSet { runtimeChanged(oldValue != ramBudgetGB, offload: false); packedInputsChanged(oldValue != ramBudgetGB) }
    }
    // Test harness only. A stale preference must never silently select synthetic weights.
    var nativeDemoMode = false { didSet { runtimeChanged(oldValue != nativeDemoMode, offload: true) } }

    // MARK: Embedded Local API Server settings (persisted; toggling/re-binding never unloads the model)
    public var apiServerEnabled = true {
        didSet { persist(); if !restoring && oldValue != apiServerEnabled { syncAPIServer() } }
    }
    public var apiServerPort: Int = 8766 {
        didSet { persist(); if !restoring && oldValue != apiServerPort { syncAPIServer() } }
    }

    // MARK: Sampling settings (persisted)
    public var reasoningEffort: ReasoningEffortLevel = .medium { didSet { persist() } }
    public var temperature: Double = 0 { didSet { persist() } }
    public var maxTokens: Int = 2048 { didSet { persist() } }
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
    public var flashTurbo = false { didSet { persist(); syncLiveAPIOptions() } }

    public var optimizations: ZeroLossOptimizations {
        get {
            ZeroLossOptimizations(fastDraftHead: fastDraftHead, fastMoEKernel: fastMoEKernel, usePLD: usePLD,
                                  adaptiveMTP: adaptiveMTP, lowLatencyScheduling: lowLatencyScheduling,
                                  usePrefixCache: usePrefixCache, treeMTP: treeMTP, flashTurbo: flashTurbo)
        }
        set {
            fastDraftHead = newValue.fastDraftHead; fastMoEKernel = newValue.fastMoEKernel; usePLD = newValue.usePLD
            adaptiveMTP = newValue.adaptiveMTP; lowLatencyScheduling = newValue.lowLatencyScheduling
            usePrefixCache = newValue.usePrefixCache; treeMTP = newValue.treeMTP; flashTurbo = newValue.flashTurbo
        }
    }

    // MARK: Live status
    public private(set) var loadState: LoadState = .idle
    public private(set) var apiServerStatus: APIServerStatus = .stopped
    public private(set) var isGenerating = false
    public private(set) var streamingMessageID: UUID?
    public private(set) var liveMetrics: TurnMetrics?
    public private(set) var streamingMetrics: StreamingStats?
    public private(set) var processMemoryGiB: Double = 0
    /// Metal allocations of this process (copied + zero-copy mmap weights, KV, scratch).
    public private(set) var gpuAllocatedGiB: Double = 0
    public let systemMemoryGiB: Double = MemorySampler.systemTotalGiB
    public let gpuSafeBudgetGiB: Double = MemorySampler.gpuSafeBudgetGiB
    public let chipName: String = MemorySampler.chipName
    public var errorBanner: String?
    public var composerText = ""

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
              prompt: "Two dice are rolled. Given that at least one shows a 6, what is the probability both do? Reason step by step."),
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
    private var attachedEngine: (engine: MistralEngine, modelName: String)?
    private var apiServer: LocalHTTPServer?
    private var apiServerRequestedPort: Int?
    private let liveAPIOptions = LiveAPIOptionsBox()
    private var generationTask: Task<Void, Never>?
    private var loadTask: Task<Void, Never>?
    private var memoryTask: Task<Void, Never>?
    private var restoring = false
    private var pendingUnload: Task<Void, Never>?
    private let makeBackend: @MainActor () -> any InferenceBackend
    private var statusGeneration = 0
    private var packCancel: PackCancelFlag?
    private var packTask: Task<Void, Never>?

    /// Configuration the active model was loaded with (nil when nothing is loaded/loading).
    public private(set) var loadedConfiguration: BackendConfiguration?

    /// True when the loaded model no longer matches the current runtime settings (e.g. RAM budget moved).
    public var needsReload: Bool {
        guard let l = loadedConfiguration, loadState.isReady || loadState.isLoading else { return false }
        return l != backendConfiguration
    }

    public static func defaultBackend() -> any InferenceBackend { NativeMetalInferenceClient() }

    public init(store: ConversationStore = ConversationStore(), defaults: UserDefaults = .standard,
                sampleMemory: Bool = true, downloads: ModelDownloads? = nil,
                backendFactory: @escaping @MainActor () -> any InferenceBackend = AppState.defaultBackend) {
        self.downloads = downloads ?? ModelDownloads()
        self.store = store
        self.defaults = defaults
        self.makeBackend = backendFactory
        restoreSettings()
        syncLiveAPIOptions()
        conversations = store.loadAll()
        selectedConversationID = conversations.first?.id
        if sampleMemory { startMemorySampling() }
        refreshPackedCacheStatus()
    }

    // MARK: Derived

    public var selectedConversation: ConversationRecord? {
        guard let id = selectedConversationID else { return nil }
        return conversations.first { $0.id == id }
    }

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

    public var apiBaseURL: String? {
        apiServerStatus.port.map { "http://127.0.0.1:\($0)" }
    }

    public var claudeCodeCommand: String? {
        apiBaseURL.map { "ANTHROPIC_BASE_URL=\($0) ANTHROPIC_API_KEY=local claude" }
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

    public var canSend: Bool {
        !isGenerating && loadState.isReady && !composerText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    // MARK: Conversation actions

    @discardableResult
    public func newConversation() -> UUID {
        if let cur = selectedConversation, cur.messages.isEmpty { return cur.id }
        let rec = (try? store.create()) ?? ConversationRecord()
        conversations.insert(rec, at: 0)
        selectedConversationID = rec.id
        return rec.id
    }

    public func select(_ id: UUID) {
        guard !isGenerating || id == selectedConversationID else { return }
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
        if id == selectedConversationID && isGenerating { stop() }
        try? store.delete(id: id)
        conversations.removeAll { $0.id == id }
        if selectedConversationID == id { selectedConversationID = conversations.first?.id }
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
        let text = composerText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        guard loadState.isReady else { errorBanner = "Load a model first (Inspector → Runtime & Model)."; return }
        composerText = ""
        send(text)
    }

    public func useStarter(_ s: StarterPrompt) {
        if loadState.isReady { send(s.prompt) } else { composerText = s.prompt }
    }

    public func send(_ text: String) {
        guard !isGenerating, let backend, loadState.isReady else { return }
        if selectedConversation == nil { newConversation() }
        guard var i = index(of: selectedConversationID) else { return }
        conversations[i].append(ChatMessage(role: .user, content: text))
        i = bumpToTop(i)
        startAssistantTurn(in: i, backend: backend)
    }

    public func regenerate() {
        guard !isGenerating, let backend, loadState.isReady, var i = index(of: selectedConversationID) else { return }
        while let last = conversations[i].messages.last, last.role == .assistant { conversations[i].messages.removeLast() }
        guard conversations[i].messages.last?.role == .user else { return }
        i = bumpToTop(i)
        startAssistantTurn(in: i, backend: backend)
    }

    public var canRegenerate: Bool {
        !isGenerating && loadState.isReady && (selectedConversation?.messages.contains { $0.role == .user } ?? false)
    }

    public func stop() {
        generationTask?.cancel()
    }

    func promptMessages(for rec: ConversationRecord) -> [PromptMessage] {
        var out: [PromptMessage] = []
        let sys = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !sys.isEmpty { out.append(PromptMessage(role: .system, content: sys)) }
        out += rec.messages.filter { $0.role != .system && !($0.role == .assistant && $0.content.isEmpty) }
            .map { PromptMessage(role: $0.role, content: $0.content) }
        return out
    }

    private func startAssistantTurn(in i: Int, backend: any InferenceBackend) {
        let request = InferenceRequest(messages: promptMessages(for: conversations[i]), reasoningEffort: reasoningEffort,
                                       temperature: temperature, maxTokens: maxTokens, speculative: speculativeEnabled,
                                       optimizations: optimizations)
        let msg = ChatMessage(role: .assistant, content: "", model: selectedModel)
        let convID = conversations[i].id
        conversations[i].append(msg)
        save(conversations[i])
        streamingMessageID = msg.id
        isGenerating = true
        liveMetrics = nil
        errorBanner = nil

        generationTask = Task { @MainActor [weak self] in
            var pendingReasoning = ""
            var pendingContent = ""
            var pendingMetrics: TurnMetrics?
            var lastFlush = Date.distantPast
            var note: String?
            var finalMetrics: TurnMetrics?

            @MainActor func flush(_ force: Bool = false) {
                guard let self else { return }
                let now = Date()
                guard force || now.timeIntervalSince(lastFlush) >= 1.0 / 30.0 else { return }
                lastFlush = now
                if !pendingReasoning.isEmpty || !pendingContent.isEmpty {
                    self.mutateMessage(convID, msg.id) { m in
                        m.reasoning += pendingReasoning
                        m.content += pendingContent
                    }
                    pendingReasoning = ""; pendingContent = ""
                }
                if let pm = pendingMetrics { self.liveMetrics = pm; pendingMetrics = nil }
            }

            do {
                let stream = await backend.stream(request)
                for try await ev in stream {
                    switch ev {
                    case .reasoning(let s): pendingReasoning += s
                    case .content(let s): pendingContent += s
                    case .metrics(let m): pendingMetrics = m
                    case .streaming(let s): self?.streamingMetrics = s
                    case .finished(let m): finalMetrics = m; pendingMetrics = m
                    }
                    flush()
                }
                if Task.isCancelled { note = "Stopped" }
            } catch is CancellationError {
                note = "Stopped"
            } catch {
                if Task.isCancelled { note = "Stopped" } else {
                    note = "Error: \(error.localizedDescription)"
                    self?.errorBanner = error.localizedDescription
                }
            }
            flush(true)
            self?.finishTurn(convID, msg.id, metrics: finalMetrics ?? self?.liveMetrics, note: note)
        }
    }

    private func mutateMessage(_ convID: UUID, _ msgID: UUID, _ f: (inout ChatMessage) -> Void) {
        guard let ci = conversations.firstIndex(where: { $0.id == convID }),
              let mi = conversations[ci].messages.lastIndex(where: { $0.id == msgID }) else { return }
        f(&conversations[ci].messages[mi])
    }

    private func finishTurn(_ convID: UUID, _ msgID: UUID, metrics: TurnMetrics?, note: String?) {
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
        generationTask = nil
    }

    // MARK: Model lifecycle

    public var canSwitchModels: Bool { !isGenerating && !loadState.isLoading && !isPacking }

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
        persist()
        refreshPackedCacheStatus()
    }

    public func loadDownloadedModel(_ model: ChatModel) {
        guard canSwitchModels, let url = downloads.installedURL(model) else { return }
        selectModel(model)
        modelPath = url.path
        packedExpertsPath = ""
        useNVMeStreaming = model == .flash
        if model == .flash { ramBudgetGB = min(32, gpuSafeBudgetGiB) }
        downloads.isPresented = false
        isInspectorVisible = true
        load()
    }

    public var needsModelFolder: Bool {
        modelPath.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    /// Streaming is requested *and* usable (a packed manifest exists); only then are packed experts passed on.
    public var nvmeStreamingReady: Bool {
        useNVMeStreaming && !nativeDemoMode && Self.hasManifest(resolvedPackedExpertsPath)
    }

    /// Why Load is blocked by the streaming settings (nil = not blocked).
    public var nvmeLoadBlocker: String? {
        guard useNVMeStreaming, !nativeDemoMode else { return nil }
        if isPacking { return "Packing experts… Load becomes available when packing finishes." }
        if !Self.hasManifest(resolvedPackedExpertsPath) {
            return "NVMe streaming is on, but no experts are packed yet. Click Pack Experts first (or turn streaming off)."
        }
        return nil
    }

    public var backendConfiguration: BackendConfiguration {
        let streaming = nvmeStreamingReady
        return BackendConfiguration(modelPath: modelPath,
                                    packedExpertsPath: streaming ? resolvedPackedExpertsPath : nil,
                                    ramBudgetGB: streaming ? ramBudgetGB : nil,
                                    demoMode: nativeDemoMode)
    }

    public func load() {
        guard !loadState.isLoading else { return }
        if needsModelFolder && !nativeDemoMode {
            loadState = .failed("Choose the \(selectedModel.label) model folder in the inspector.")
            isInspectorVisible = true
            return
        }
        if let why = nvmeLoadBlocker {
            loadState = .failed(why)
            return
        }
        let cfg = backendConfiguration
        if isGenerating { stop() }
        // Stop the shared API server & detach the old engine first so Reload never holds two ~35 GiB copies at once.
        stopAPIServer()
        attachedEngine = nil
        let old = backend
        backend = nil
        let previousUnload = pendingUnload
        loadedConfiguration = cfg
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
                let info = try await b.load(cfg)
                // Finish actor hops before publishing readiness and starting the shared API.
                let engine = await b.loadedEngine()
                guard self.backend === b else { await b.unload(); return }
                if Task.isCancelled {
                    self.backend = nil
                    self.finishCancelledLoad()
                    await b.unload()
                    return
                }
                self.loadState = .ready(info)
                self.streamingMetrics = info.streaming
                self.attachedEngine = engine
                self.syncAPIServer()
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
                await b.unload()
                if self.backend === b { self.backend = nil }
            }
            self.loadTask = nil
        }
    }

    private func finishCancelledLoad() {
        loadState = .idle
        loadedConfiguration = nil
        attachedEngine = nil
        loadTask = nil
    }

    public func cancelLoad() { loadTask?.cancel() }

    /// Offload the active model (stops the shared API server first, then frees Metal buffers). Awaitable for tests.
    @discardableResult
    public func unload() -> Task<Void, Never> {
        stop()
        loadTask?.cancel()
        loadTask = nil
        stopAPIServer()
        attachedEngine = nil
        let b = backend
        backend = nil
        loadState = .idle
        loadedConfiguration = nil
        streamingMetrics = nil
        let prev = pendingUnload
        let t = Task { await prev?.value; await b?.unload() }
        pendingUnload = t
        return t
    }

    // MARK: Embedded Local API Server (shares the loaded MistralEngine)

    private func syncLiveAPIOptions() {
        liveAPIOptions.update(optimizations: optimizations, speculative: speculativeEnabled)
    }

    private func syncAPIServer() {
        guard loadState.isReady, apiServerEnabled, let (engine, name) = attachedEngine, engine.tokenizer != nil else {
            stopAPIServer()
            return
        }
        let requestedPort = apiServerPort == 0 ? 0 : ((1024...65535).contains(apiServerPort) ? apiServerPort : 8766)
        if let existing = apiServer, existing.isRunning, apiServerRequestedPort == requestedPort {
            existing.attach(engine, name: name)
            apiServerStatus = .running(port: existing.boundPort, requests: existing.requestCount)
            return
        }
        stopAPIServer()
        let cfg = LocalServerConfig(host: "127.0.0.1", port: requestedPort, autoPickPort: requestedPort != 0,
                                    useMTP: speculativeEnabled, usePrefixCache: usePrefixCache,
                                    defaultEffort: reasoningEffort.core, defaultMaxTokens: max(maxTokens, 4096),
                                    forceGreedy: false, logToStderr: false)
        do {
            let server = try LocalHTTPServer(config: cfg)
            let box = liveAPIOptions
            server.optionsTransform = { o in box.apply(to: &o) }
            server.onRequestCompleted = { [weak self] telemetry, count in
                Task { @MainActor [weak self] in
                    self?.handleAPIRequestCompleted(telemetry: telemetry, count: count)
                }
            }
            server.attach(engine, name: name)
            server.start()
            apiServer = server
            apiServerRequestedPort = requestedPort
            apiServerStatus = .running(port: server.boundPort, requests: 0)
        } catch {
            apiServer = nil
            apiServerRequestedPort = nil
            apiServerStatus = .failed(error.localizedDescription)
        }
    }

    private func stopAPIServer() {
        apiServer?.stop()
        apiServer = nil
        apiServerRequestedPort = nil
        apiServerStatus = .stopped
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
    }

    // MARK: NVMe packed-experts cache

    /// `~/Library/Application Support/Chatporteur/packed/<model-folder-name>`.
    public nonisolated static func defaultPackedDirectory(forModel modelPath: String) -> String {
        let base = AppStoragePaths.root
        let name = URL(fileURLWithPath: modelPath).standardizedFileURL.lastPathComponent
        return base.appendingPathComponent("packed/\(name.isEmpty ? "model" : name)").path
    }

    public var resolvedPackedExpertsPath: String {
        let p = packedExpertsPath.trimmingCharacters(in: .whitespaces)
        if !p.isEmpty { return (p as NSString).expandingTildeInPath }
        let embedded = (modelPath as NSString).appendingPathComponent("packed_experts")
        if !modelPath.isEmpty && Self.hasManifest(embedded) { return embedded }
        return Self.defaultPackedDirectory(forModel: modelPath)
    }

    nonisolated static func hasManifest(_ dir: String) -> Bool {
        FileManager.default.fileExists(atPath: (dir as NSString).appendingPathComponent(PackedExperts.manifestName))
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
        return Task { [weak self] in
            let s = await Task.detached(priority: .utility) {
                AppState.probePackedCache(modelPath: model, directory: dir, ramBudgetGB: budget, scope: scope)
            }.value
            guard let self, gen == self.statusGeneration else { return }
            self.packedCacheStatus = s
        }
    }

    /// Fast, read-only probe (no weight bytes are read).
    public nonisolated static func probePackedCache(modelPath: String, directory: String, ramBudgetGB: Double,
                                                    scope: NVMePackScope) -> PackedCacheStatus {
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
                guard let size = (try? fm.attributesOfItem(atPath: p))?[.size] as? Int, size > 0 else { continue }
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
        if let cfg = try? MistralModelConfig.load(path: modelPath) {
            let streamed = packedLayers.isEmpty ? scope.layers(from: moeLayers) : packedLayers
            let E = cfg.nRoutedExperts
            if let nonStreamed = try? PackedExperts.nonStreamedBytes(in: modelPath, streamedLayers: streamed) {
                if let m = manifest, !m.layers.isEmpty {
                    let cold = PackedExperts.defaultColdSlots(config: cfg, manifest: m)
                    let perSlot = m.layers.values.reduce(0) { $0 + $1.recordBytes }
                    hot = PackedExperts.planHotSlots(ramBudgetGB: ramBudgetGB, config: cfg, manifest: m,
                                                     nonStreamedBytes: nonStreamed, coldSlots: cold)
                    footprint = Int64(nonStreamed) + Int64(min(hot, E) + cold) * Int64(perSlot)
                        + Int64(PackedExperts.defaultHeadroomBytes)
                } else {
                    let rec = Int((det?.estimatedBytesPerLayer ?? 0) / Int64(max(1, E)))
                    let cold = streamed.count * rec > (100 << 20) ? max(cfg.numExpertsPerTok * 2, 20) : cfg.numExpertsPerTok * 8
                    hot = PackedExperts.planHotSlots(ramBudgetGB: ramBudgetGB, numExperts: E, coldSlots: cold,
                                                     streamedLayers: streamed.count, recordBytes: rec,
                                                     nonStreamedBytes: nonStreamed)
                    footprint = Int64(nonStreamed) + Int64(streamed.count) * Int64(min(hot, E) + cold) * Int64(rec)
                        + Int64(PackedExperts.defaultHeadroomBytes)
                }
            }
        }
        let totalMoE = max(moeLayers.count, packedLayers.count)
        let estFull = max((det?.estimatedBytesPerLayer ?? 0) * Int64(moeLayers.count), packedBytes)
        return PackedCacheStatus(directory: directory, packedLayerCount: packedLayers.count,
                                 totalMoELayerCount: totalMoE, packedBytes: packedBytes,
                                 estimatedFullBytes: estFull,
                                 freeDiskBytes: Int64(free), suggestedHotSlots: hot, estimatedFootprintBytes: footprint)
    }

    /// Pack the selected scope's MoE layers into the resolved cache folder (off the main actor, live progress).
    @discardableResult
    public func startPackingExperts() -> Task<Void, Never>? {
        guard !isPacking else { return nil }
        let model = modelPath, dir = resolvedPackedExpertsPath, scope = nvmePackScope
        let flag = PackCancelFlag()
        packCancel = flag
        packState = .packing(completed: 0, total: 0, layer: -1, bytesWritten: 0)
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
                    self.packState = .failed("\(e)")
                }
            }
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

    /// Delete ONLY `manifest.json` + `layer_*.bin` (+ partial `.tmp`) inside the resolved cache folder; never touches
    /// anything else (model checkpoints, other files). Unloads a model that streams from this folder first.
    @discardableResult
    public func deletePackedCache() -> Task<Void, Never> {
        guard !isPacking else { return refreshPackedCacheStatus() }
        let dir = resolvedPackedExpertsPath
        let embedded = (modelPath as NSString).appendingPathComponent("packed_experts")
        if dir == embedded, ((try? PackedExperts.detectMoELayers(in: modelPath).layers.isEmpty) ?? false) {
            errorBanner = "This stream-packed checkpoint stores its experts only in packed_experts/ (not duplicated in safetensors)."
            return refreshPackedCacheStatus()
        }
        if loadedConfiguration?.packedExpertsPath == dir { unload() }
        Self.removePackedFiles(in: dir)
        if packState != .idle { packState = .idle }
        return refreshPackedCacheStatus()
    }

    nonisolated static func isPackedCacheFile(_ name: String) -> Bool {
        if name == PackedExperts.manifestName { return true }
        guard name.hasPrefix("layer_") else { return false }
        var core = name.dropFirst("layer_".count)
        if core.hasSuffix(".tmp") { core = core.dropLast(4) }
        guard core.hasSuffix(".bin") else { return false }
        let digits = core.dropLast(4)
        return !digits.isEmpty && digits.allSatisfy(\.isNumber)
    }

    nonisolated static func removePackedFiles(in dir: String) {
        let fm = FileManager.default
        guard let names = try? fm.contentsOfDirectory(atPath: dir) else { return }
        for n in names where isPackedCacheFile(n) {
            try? fm.removeItem(atPath: (dir as NSString).appendingPathComponent(n))
        }
        if (try? fm.contentsOfDirectory(atPath: dir))?.isEmpty == true { try? fm.removeItem(atPath: dir) }
    }

    private func runtimeChanged(_ changed: Bool, offload: Bool) {
        persist()
        guard changed, !restoring, offload, loadedConfiguration != nil || backend != nil else { return }
        unload()
    }

    /// Synchronous teardown for app termination (releases the embedded HTTP listener socket immediately).
    public func shutdown() {
        downloads.pause()
        generationTask?.cancel()
        loadTask?.cancel()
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
        static let model = "modelPath", packed = "packedExpertsPath"
        static let useNVMe = "nvme.useStreaming", packScope = "nvme.packScope"
        static let ram = "ramBudgetGB", selection = "selectedModel"
        static let apiEnabled = "api.enabled", apiPort = "api.port"
        static let effort = "reasoningEffort", temp = "temperature", maxTok = "maxTokens", spec = "speculative"
        static let system = "systemPrompt"
        static let fastDraftHead = "opt.fastDraftHead", fastMoE = "opt.fastMoEKernel", pld = "opt.usePLD"
        static let adaptiveMTP = "opt.adaptiveMTP", lowLatency = "opt.lowLatencyScheduling"
        static let prefixCache = "opt.usePrefixCache", autoCollapse = "ui.autoCollapseReasoning"
        static let treeMTP = "opt.treeMTP", flashTurbo = "opt.flashTurbo"
    }

    // Keep Nano's original keys so upgrades retain existing paths and cache settings.
    private func modelKey(_ key: String) -> String {
        selectedModel == .nano ? key : "flash." + key
    }

    private func restoreModelSettings() {
        let d = defaults
        let fallback = selectedModel == .nano ? BackendConfiguration.defaultModelPath : ""
        modelPath = d.string(forKey: modelKey(Key.model)) ?? fallback
        packedExpertsPath = d.string(forKey: modelKey(Key.packed)) ?? ""
        useNVMeStreaming = d.bool(forKey: modelKey(Key.useNVMe))
        nvmePackScope = d.string(forKey: modelKey(Key.packScope)).flatMap(NVMePackScope.init) ?? .quick4
        let savedRam = d.object(forKey: modelKey(Key.ram)) as? Double ?? 16
        ramBudgetGB = min(savedRam, gpuSafeBudgetGiB)
    }

    private func restoreSettings() {
        restoring = true
        defer { restoring = false }
        let d = defaults
        selectedModel = d.string(forKey: Key.selection).flatMap(ChatModel.init) ?? .nano
        restoreModelSettings()
        if d.object(forKey: Key.apiEnabled) != nil { apiServerEnabled = d.bool(forKey: Key.apiEnabled) }
        if d.object(forKey: Key.apiPort) != nil { apiServerPort = d.integer(forKey: Key.apiPort) }
        if let v = d.string(forKey: Key.effort).flatMap(ReasoningEffortLevel.init(stored:)) { reasoningEffort = v }
        if d.object(forKey: Key.temp) != nil { temperature = d.double(forKey: Key.temp) }
        if d.object(forKey: Key.maxTok) != nil { maxTokens = max(16, d.integer(forKey: Key.maxTok)) }
        if d.object(forKey: Key.spec) != nil { speculativeEnabled = d.bool(forKey: Key.spec) }
        if let v = d.string(forKey: Key.system) { systemPrompt = v }
        if d.object(forKey: Key.fastDraftHead) != nil { fastDraftHead = d.bool(forKey: Key.fastDraftHead) }
        if d.object(forKey: Key.fastMoE) != nil { fastMoEKernel = d.bool(forKey: Key.fastMoE) }
        if d.object(forKey: Key.pld) != nil { usePLD = d.bool(forKey: Key.pld) }
        if d.object(forKey: Key.adaptiveMTP) != nil { adaptiveMTP = d.bool(forKey: Key.adaptiveMTP) }
        if d.object(forKey: Key.lowLatency) != nil { lowLatencyScheduling = d.bool(forKey: Key.lowLatency) }
        if d.object(forKey: Key.prefixCache) != nil { usePrefixCache = d.bool(forKey: Key.prefixCache) }
        if d.object(forKey: Key.treeMTP) != nil { treeMTP = d.bool(forKey: Key.treeMTP) }
        if d.object(forKey: Key.flashTurbo) != nil { flashTurbo = d.bool(forKey: Key.flashTurbo) }
        if d.object(forKey: Key.autoCollapse) != nil { autoCollapseReasoning = d.bool(forKey: Key.autoCollapse) }
    }

    private func persist() {
        guard !restoring else { return }
        let d = defaults
        d.set(selectedModel.rawValue, forKey: Key.selection)
        d.set(modelPath, forKey: modelKey(Key.model))
        d.set(packedExpertsPath, forKey: modelKey(Key.packed))
        d.set(useNVMeStreaming, forKey: modelKey(Key.useNVMe))
        d.set(nvmePackScope.rawValue, forKey: modelKey(Key.packScope))
        d.set(ramBudgetGB, forKey: modelKey(Key.ram))
        d.set(apiServerEnabled, forKey: Key.apiEnabled)
        d.set(apiServerPort, forKey: Key.apiPort)
        d.set(reasoningEffort.rawValue, forKey: Key.effort)
        d.set(temperature, forKey: Key.temp)
        d.set(maxTokens, forKey: Key.maxTok)
        d.set(speculativeEnabled, forKey: Key.spec)
        d.set(systemPrompt, forKey: Key.system)
        d.set(fastDraftHead, forKey: Key.fastDraftHead)
        d.set(fastMoEKernel, forKey: Key.fastMoE)
        d.set(usePLD, forKey: Key.pld)
        d.set(adaptiveMTP, forKey: Key.adaptiveMTP)
        d.set(lowLatencyScheduling, forKey: Key.lowLatency)
        d.set(usePrefixCache, forKey: Key.prefixCache)
        d.set(treeMTP, forKey: Key.treeMTP)
        d.set(flashTurbo, forKey: Key.flashTurbo)
        d.set(autoCollapseReasoning, forKey: Key.autoCollapse)
    }
}
