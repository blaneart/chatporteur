import AppKit
import ChatporteurAppCore
import SwiftUI

struct InspectorView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        VStack(spacing: 0) {
            // Fixed header occupying the (transparent) titlebar band, the same height as the main chrome row:
            // the scrolling content below can never start under / be clipped by the window's top edge.
            InspectorHeader()
            HRule()
            ScrollView {
                VStack(alignment: .leading, spacing: 0) {
                    TelemetrySection()
                    RuntimeSection()
                    AdapterSection()
                    APIServerSection()
                    SamplingSection()
                    OptimizationsSection()
                }
                .padding(.horizontal, 16)
                .padding(.top, 2)
                .padding(.bottom, 24)
            }
            .scrollIndicators(.automatic)
            HRule()
            InspectorAppearanceFooter()
        }
        .background(Theme.rail)
    }
}

struct InspectorAppearanceFooter: View {
    @AppStorage(AppearanceMode.storageKey) private var appearanceModeRaw = AppearanceMode.system.rawValue

    var body: some View {
        HStack(spacing: 8) {
            Text("Appearance")
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(.secondary)
            Spacer()
            Picker("Appearance", selection: $appearanceModeRaw) {
                ForEach(AppearanceMode.allCases) { mode in
                    Image(systemName: mode.symbol)
                        .help(mode.label)
                        .accessibilityLabel(mode.label)
                        .tag(mode.rawValue)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .controlSize(.small)
            .frame(width: 116)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
    }
}

struct InspectorHeader: View {
    @Environment(AppState.self) private var state

    var body: some View {
        HStack(spacing: 8) {
            Text("Inspector").font(.system(size: 13, weight: .semibold))
            Spacer(minLength: 8)
            Text(state.chipName)
                .font(.system(size: 10.5, weight: .medium))
                .foregroundStyle(.secondary)
                .lineLimit(1)
            ChromeButton(symbol: "sidebar.right", help: "Hide Inspector (⌘I)") { state.isInspectorVisible = false }
        }
        .padding(.horizontal, 16)
        .frame(height: StatusChromeRow.height)
        .frame(maxWidth: .infinity)
    }
}

struct HRule: View {
    var body: some View { Rectangle().fill(Theme.separator).frame(height: 1) }
}

struct InspectorSection<Content: View>: View {
    let title: String
    let symbol: String
    let content: Content

    @State private var expanded = false

    init(title: String, symbol: String, open: Bool = false, @ViewBuilder content: () -> Content) {
        self.title = title
        self.symbol = symbol
        self.content = content()
        _expanded = State(initialValue: open)
    }

    var body: some View {
        VStack(spacing: 0) {
            Button {
                withAnimation(.easeInOut(duration: 0.15)) { expanded.toggle() }
            } label: {
                HStack {
                    Label(title, systemImage: symbol)
                    Spacer()
                    Image(systemName: "chevron.right")
                        .font(.system(size: 11, weight: .medium)).foregroundStyle(.secondary)
                        .rotationEffect(.degrees(expanded ? 90 : 0))
                }
                .font(.system(size: 12.5, weight: .semibold))
                .frame(height: 39).contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityValue(expanded ? "Expanded" : "Collapsed")
            if expanded {
                VStack(alignment: .leading, spacing: 11) { content }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.bottom, 14)
            }
            HRule()
        }
    }
}

/// Fieldfare-style HUD tile.
struct HUDMetricView: View {
    let title: String
    let value: String
    var unit: String = ""
    var tint: Color = .primary
    var footnote: String? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.system(size: 11, weight: .medium)).foregroundStyle(.secondary).lineLimit(1)
            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(value).font(.system(size: 16, weight: .semibold)).monospacedDigit()
                    .foregroundStyle(tint).contentTransition(.numericText())
                if !unit.isEmpty { Text(unit).font(.system(size: 10.5, weight: .medium)).foregroundStyle(.secondary) }
            }
            .lineLimit(1).minimumScaleFactor(0.7)
            if let footnote { Text(footnote).font(.system(size: 10)).foregroundStyle(.secondary).lineLimit(1) }
        }
        .frame(maxWidth: .infinity, alignment: .leading)

    }
}

struct TelemetrySection: View {
    @Environment(AppState.self) private var state

    var body: some View {
        let m = state.liveMetrics
        let s = state.streamingMetrics
        InspectorSection(title: "Live telemetry", symbol: "gauge.with.dots.needle.67percent", open: true) {
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 8), GridItem(.flexible(), spacing: 8)], spacing: 8) {
                HUDMetricView(title: "Decode", value: m.map { Format.num($0.decodeTokensPerSecond) } ?? "—", unit: "tok/s",
                              tint: m == nil ? .secondary : Theme.accentText, footnote: m?.isEstimate == true ? "live estimate" : nil)
                HUDMetricView(title: "TTFT", value: m.map { Format.num($0.ttftMilliseconds, 0) } ?? "—", unit: "ms")
                HUDMetricView(title: "Tokens / Round", value: m.flatMap { $0.tokensPerRound > 0 ? Format.num($0.tokensPerRound, 2) : nil } ?? "—")
                HUDMetricView(title: "MTP Accept", value: m?.acceptanceRate.map { Format.num($0 * 100, 0) } ?? "—", unit: "%")
                if let r = m?.pldRounds, r > 0 {
                    HUDMetricView(title: "PLD Accept", value: m?.pldAcceptanceRate.map { Format.num($0 * 100, 0) } ?? "—",
                                  unit: "%", footnote: "\(m?.pldAccepted ?? 0)/\(m?.pldDrafted ?? 0) tok · \(r) rnd")
                }
                HUDMetricView(title: "App RAM", value: Format.num(state.processMemoryGiB, 2), unit: "GiB",
                              footnote: "of \(Format.num(state.systemMemoryGiB, 0)) GiB system")
                if state.isStreamingActive {
                    HUDMetricView(title: "NVMe Cache Hit",
                                  value: s.flatMap { $0.hits + $0.misses > 0 ? Format.num($0.hitRate * 100, 1) : nil } ?? "—",
                                  unit: "%", tint: s == nil ? .secondary : .green,
                                  footnote: s.map { "\($0.layers) layers LFRU-streamed" } ?? "load to start streaming")
                }
                // phys_footprint omits file-backed zero-copy mmap weights; Metal's allocation count does not.
                HUDMetricView(title: "GPU Allocated", value: Format.num(state.gpuAllocatedGiB, 2), unit: "GiB",
                              footnote: "Metal buffers incl. mmap")
                let activeCtx = state.activeContextLimit
                HUDMetricView(title: "Context", value: m.map { "\($0.promptTokens + $0.generatedTokens)" } ?? "—",
                              unit: "tok", footnote: "of \(Format.contextTokens(activeCtx)) (prompt + gen)")
                HUDMetricView(title: "Prefix Cache", value: m.map { "\($0.cachedPrefixTokens ?? 0)" } ?? "—", unit: "tok",
                              tint: (m?.cachedPrefixTokens ?? 0) > 0 ? .green : .secondary,
                              footnote: prefixCacheFootnote(m))
                if let vms = m?.visionEncodeMilliseconds, vms > 0 {
                    let count = m?.imageCount ?? 1
                    HUDMetricView(title: "Vision Encode", value: Format.num(vms, 0), unit: "ms",
                                  tint: Theme.accentText,
                                  footnote: count == 1 ? "1 image (Pixtral)" : "\(count) images (Pixtral)")
                }
            }
            if state.isStreamingActive, let s, s.enabled {
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text("NVMe read").foregroundStyle(.secondary)
                        Spacer()
                        Text("\(Format.num(s.nvmeMbRead, 1)) MB · \(Format.num(s.ioMs, 0)) ms I/O").monospacedDigit()
                    }
                    HStack {
                        Text("Hits / misses").foregroundStyle(.secondary)
                        Spacer()
                        Text("\(s.hits) / \(s.misses) · \(s.promotions) promo").monospacedDigit()
                    }
                    let total = max(1, s.totalExperts)
                    HStack {
                        Text("Hot slots").foregroundStyle(.secondary)
                        Spacer()
                        Text("\(s.hotSlots)/\(total)").monospacedDigit()
                    }
                    ProgressView(value: Double(min(s.hotSlots, total)), total: Double(total)).tint(Theme.ember)
                }
                .font(.system(size: 11.5))
            }
            if let m {
                Text("\(m.generatedTokens) generated · \(m.promptTokens) prompt tokens")
                    .font(.system(size: 11)).foregroundStyle(.tertiary)
            }
        }
    }

    private func prefixCacheFootnote(_ m: TurnMetrics?) -> String {
        guard state.usePrefixCache else { return "off" }
        if let src = m?.prefixCacheSource, !src.isEmpty { return "from prompt · \(src)" }
        return "reused, not re-prefilled"
    }
}

struct RuntimeSection: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        InspectorSection(title: "Runtime & model", symbol: "cpu", open: true) {
            HStack {
                StatusDot(color: state.loadState.dotColor, pulsing: state.loadState.isLoading)
                Text(state.selectedModel.name).fontWeight(.semibold)
                if state.supportsVision {
                    Text("Vision")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(Theme.accentText)
                        .padding(.horizontal, 5).padding(.vertical, 1.5)
                        .background(Capsule().fill(Theme.ember.opacity(0.14)))
                }
                Spacer()
                Text("\(state.selectedModel.activeParameters) active").foregroundStyle(.secondary)
            }
            .font(.system(size: 12))
            Button {
                state.downloads.isPresented = true
            } label: {
                Label("Download Models…", systemImage: "arrow.down.circle")
            }
            if let active = state.downloads.active {
                ProgressView(value: state.downloads.progress?.fraction ?? 0) {
                    Text("Downloading \(active.label)").font(.caption)
                }
            }
            PathField(title: "Model folder", path: $state.modelPath, placeholder: "Choose \(state.selectedModel.label) weights")
                .disabled(!state.canSwitchModels)
            if !state.needsModelFolder {
                ContextWindowControl()
                NVMeStreamingControls()
            }
            DiskSessionCacheControls()
            if state.needsReload {
                Label("Config changed — Reload to apply", systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(.orange)
            }
            loadControls
            Toggle(isOn: $state.loadsModelAtLaunch) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Load when the app opens").font(.system(size: 12))
                    Text("Otherwise the first message or API request loads it")
                        .font(.system(size: 10)).foregroundStyle(.tertiary)
                }
            }
            .toggleStyle(.switch).controlSize(.small)
            statusText
        }
    }

    @ViewBuilder private var loadControls: some View {
        HStack(spacing: 8) {
            switch state.loadState {
            case .loading:
                ProgressView().controlSize(.small)
                Button("Cancel") { state.cancelLoad() }.disabled(state.isCancellingLoad)
            case .ready:
                Button("Reload") { state.load() }
                Button("Unload", role: .destructive) { state.unload() }
            case .idle, .failed:
                Button {
                    state.load()
                } label: {
                    Text("Load Model").frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(Theme.ember)
                .disabled(state.needsModelFolder || state.nvmeLoadBlocker != nil)
            }
        }
        .controlSize(.regular)
        .frame(maxWidth: .infinity)
        if let why = state.nvmeLoadBlocker, !state.loadState.isReady {
            Label(why, systemImage: "arrow.down.doc")
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder private var statusText: some View {
        switch state.loadState {
        case .ready(let i):
            VStack(alignment: .leading, spacing: 2) {
                Label(i.modelName, systemImage: "checkmark.circle.fill").foregroundStyle(.green)
                Text(i.detail + (i.hasMTP ? " · MTP" : "")).foregroundStyle(.secondary)
            }
            .font(.system(size: 11))
        case .failed(let e):
            Text(e).font(.system(size: 11)).foregroundStyle(.red).textSelection(.enabled).lineLimit(8)
        case .loading(let m):
            Text(m).font(.system(size: 11)).foregroundStyle(.secondary)
        case .idle:
            // `loadControls` says what is missing when streaming isn't set up.
            if state.needsModelFolder || state.nvmeLoadBlocker == nil {
                Text(state.needsModelFolder ? "Choose a local \(state.selectedModel.label) checkpoint to load it." : "Loads when you send a message")
                    .font(.system(size: 11)).foregroundStyle(.secondary)
            }
        }
    }
}

/// Hot-swappable LoRA adapter and tabby costume controls.
struct AdapterSection: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        let active = state.activeAdapter
        InspectorSection(title: "LoRA Adapter", symbol: "square.stack.3d.up", open: active != nil) {
            HStack(spacing: 8) {
                TabbyView(model: state.selectedModel, placement: .picker, costume: state.activeTabbyCostume.sprite)
                VStack(alignment: .leading, spacing: 1) {
                    Text(active?.name ?? "No adapter")
                        .font(.system(size: 12, weight: .semibold))
                        .lineLimit(1)
                    if let summary = state.activeLoRASummary, active != nil {
                        Text("r=\(summary.rank) · \(summary.matchedCount) proj · \(String(format: "%.1f MB", Double(summary.totalBytes) / 1e6))")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    } else if let active {
                        Text("\(active.sizeLabel) · loads with model")
                            .font(.system(size: 10)).foregroundStyle(.secondary)
                    } else {
                        Text("Original \(state.selectedModel.label) weights")
                            .font(.system(size: 10)).foregroundStyle(.tertiary)
                    }
                }
                Spacer()
            }

            if active != nil {
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Strength").font(.system(size: 12))
                        InfoButton(.strength)
                        Spacer()
                        Text("\(Format.num(state.adapterScale, 2))×")
                            .font(.system(size: 11.5)).monospacedDigit().foregroundStyle(.secondary)
                    }
                    Slider(value: $state.adapterScale, in: 0.0...1.5, step: 0.05)
                        .help("1× uses the adapter’s trained strength. 0× turns its effect off.")
                }
                .disabled(!state.canSwitchModels)
            }

            HStack(spacing: 8) {
                Button {
                    if state.activeTab == .wardrobe {
                        state.showChat()
                    } else {
                        state.openWardrobe()
                    }
                } label: {
                    Label(state.activeTab == .wardrobe ? "Back to Chat" : "Browse Adapters",
                          systemImage: state.activeTab == .wardrobe ? "bubble.left" : "square.stack.3d.up")
                        .frame(maxWidth: .infinity)
                }
                .controlSize(.small)
                if active != nil {
                    Button("Unequip") { state.selectAdapter(nil) }
                        .controlSize(.small)
                        .disabled(!state.canSwitchModels)
                }
            }

            if let id = state.adapters.activeDownloadID,
               let prog = state.adapters.progress,
               let item = state.adapters.adapter(id: id) {
                ProgressView(value: prog.total > 0 ? prog.fraction : nil) {
                    Text("Downloading \(item.name)…").font(.caption)
                }
            }
        }
    }
}

/// Embedded OpenAI + Anthropic (`/v1/messages` + `tool_use`) HTTP server sharing the loaded `MistralEngine`.
struct APIServerSection: View {
    @Environment(AppState.self) private var state
    @State private var copiedTarget: String?

    var body: some View {
        @Bindable var state = state
        InspectorSection(title: "Local API server", symbol: "network") {
            HStack(alignment: .top, spacing: 4) {
                Toggle(isOn: $state.apiServerEnabled) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Serve OpenAI & Anthropic API").font(.system(size: 12))
                        Text("Shares the loaded model · stays on when the window closes")
                            .font(.system(size: 10)).foregroundStyle(.tertiary)
                    }
                }
                .toggleStyle(.switch).controlSize(.small)
                InfoButton(.api)
            }

            if state.apiServerEnabled {
                LabeledContent("Port") {
                    TextField("Port", value: $state.apiServerPort, format: .number.grouping(.never))
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 11.5, design: .monospaced))
                        .frame(width: 78)
                }
                .font(.system(size: 12))
                Toggle(isOn: $state.showsMenuBarIcon) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Show in menu bar").font(.system(size: 12))
                        Text("Closing the window moves the app out of the Dock")
                            .font(.system(size: 10)).foregroundStyle(.tertiary)
                    }
                }
                .toggleStyle(.switch).controlSize(.small)
            }

            statusView
        }
    }

    @ViewBuilder private var statusView: some View {
        switch state.apiServerStatus {
        case .running(let port, let requests):
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Circle().fill(Color.green).frame(width: 7, height: 7)
                    Text("http://127.0.0.1:\(port)")
                        .font(.system(size: 11.5, weight: .semibold, design: .monospaced))
                        .textSelection(.enabled)
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    Text("\(requests) req")
                        .font(.system(size: 10.5, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
                if state.apiServerPort != 0 && port != state.apiServerPort {
                    Text("Port \(state.apiServerPort) was busy — auto-bound :\(port)")
                        .font(.system(size: 10)).foregroundStyle(.orange)
                }
                HStack(spacing: 6) {
                    if let cmd = state.claudeCodeCommand {
                        Button {
                            copy(cmd, tag: "claude")
                        } label: {
                            Label(copiedTarget == "claude" ? "Copied!" : "Copy Claude Code",
                                  systemImage: copiedTarget == "claude" ? "checkmark" : "terminal")
                                .frame(maxWidth: .infinity)
                        }
                        .controlSize(.small)
                        .buttonStyle(.bordered)
                    }
                    if let url = state.apiBaseURL {
                        Button {
                            copy(url, tag: "url")
                        } label: {
                            Label(copiedTarget == "url" ? "Copied" : "Copy URL",
                                  systemImage: copiedTarget == "url" ? "checkmark" : "doc.on.doc")
                        }
                        .controlSize(.small)
                        .buttonStyle(.bordered)
                    }
                }
            }
            .padding(9)
            .background(RoundedRectangle(cornerRadius: 8, style: .continuous).fill(Color.green.opacity(0.07)))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Color.green.opacity(0.22)))
        case .failed(let message):
            Text("Could not start API server: \(message)")
                .font(.system(size: 11)).foregroundStyle(.red).textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        case .stopped:
            if !state.apiServerEnabled {
                Text("Off — enable to connect Claude Code, OpenCode, or OpenAI clients without loading weights twice.")
                    .font(.system(size: 10.5)).foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                Text("Starts when you load the model again.")
                    .font(.system(size: 10.5)).foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func copy(_ value: String, tag: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(value, forType: .string)
        copiedTarget = tag
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(1.5))
            if copiedTarget == tag { copiedTarget = nil }
        }
    }
}

/// Load-time KV-cache context window selector (`8k`..`1M`).
struct ContextWindowControl: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        let options: [Int] = {
            var list = AppState.contextWindowOptions
            if !list.contains(state.maxContext) { list.append(state.maxContext); list.sort() }
            return list
        }()
        let standard = state.defaultContext(for: state.selectedModel)
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Context window").font(.system(size: 12))
                InfoButton(.contextWindow)
                Spacer()
                Picker("Context window", selection: $state.maxContext) {
                    ForEach(options, id: \.self) { n in
                        Text(Format.contextTokens(n) + (n == standard ? " (default)" : "")).tag(n)
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .fixedSize()
                .controlSize(.small)
                .disabled(state.loadState.isLoading)
            }
            Text("A full window uses up to ~\(Format.mem(state.estimatedKVCacheBytes)) of memory")
                .font(.system(size: 10)).monospacedDigit().foregroundStyle(.tertiary)
            if let warning = state.contextMemoryWarning {
                Text(warning)
                    .font(.system(size: 10)).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

/// NVMe Expert Streaming (LFRU): toggle, RAM budget, packed-cache status, packer and cache folder. Both backends.
struct NVMeStreamingControls: View {
    @Environment(AppState.self) private var state
    @State private var showFolder = false

    var body: some View {
        @Bindable var state = state
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 4) {
                Toggle(isOn: $state.useNVMeStreaming) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Stream experts from SSD (LFRU)").font(.system(size: 12))
                        Text("Packed MoE experts on NVMe + hot-expert GPU cache; cuts resident RAM")
                            .font(.system(size: 10)).foregroundStyle(.tertiary)
                    }
                }
                .toggleStyle(.switch).controlSize(.small)
                .disabled(state.loadState.isLoading)
                InfoButton(.streaming)
            }

            if state.useNVMeStreaming {
                budgetSlider
                cacheBadge
                if state.selectedModel == .nano { packControls }
                DisclosureGroup(isExpanded: $showFolder) {
                    PathField(title: "Cache folder (empty = Application Support)", path: $state.packedExpertsPath,
                              placeholder: state.resolvedPackedExpertsPath)
                        .padding(.top, 4)
                } label: {
                    Text("Cache folder · " + (state.packedExpertsPath.isEmpty ? "Application Support" : "custom"))
                        .font(.system(size: 11)).foregroundStyle(.secondary)
                }
                .font(.system(size: 11))
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(Color.primary.opacity(state.useNVMeStreaming ? 0.05 : 0.025)))
    }

    private var budgetSlider: some View {
        @Bindable var state = state
        let hot = state.packedCacheStatus?.suggestedHotSlots ?? 0
        let total = state.streamingMetrics?.totalExperts ?? 512
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text("RAM budget").font(.system(size: 12))
                Spacer()
                Text("\(Int(state.ramBudgetGB)) GB").font(.system(size: 11.5)).monospacedDigit().foregroundStyle(.secondary)
            }
            Slider(value: $state.ramBudgetGB, in: 10...max(16, state.gpuSafeBudgetGiB), step: 1)
            Text("Target \(Int(state.ramBudgetGB)) GB (GPU cap \(Int(state.gpuSafeBudgetGiB)) GB)" + (hot > 0 ? " · ~\(hot)/\(max(total, hot)) hot experts/layer" : ""))
                .font(.system(size: 10)).foregroundStyle(.tertiary).monospacedDigit()
            if let fp = state.packedCacheStatus?.estimatedFootprintBytes, fp > 0,
               Double(fp) > state.ramBudgetGB * 1_073_741_824 {
                Text(state.packedCacheStatus?.budgetFeasible == false
                     ? "Budget too small: minimum 16 hot slots per layer plus cold cache and runtime headroom needs about \(Format.gb(fp))"
                     : "Est. \(Format.gb(fp)) with this pack — pack more layers to reach the target")
                    .font(.system(size: 10)).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder private var cacheBadge: some View {
        if let st = state.packedCacheStatus, st.isPacked {
            HStack(spacing: 6) {
                Label("Packed: \(st.packedLayerCount)/\(max(st.totalMoELayerCount, st.packedLayerCount)) layers (\(Format.gb(st.packedBytes)))",
                      systemImage: "checkmark.circle.fill")
                    .foregroundStyle(.green).lineLimit(1).minimumScaleFactor(0.8)
                Spacer(minLength: 4)
                if state.selectedModel == .nano {
                    Button("Delete Cache", role: .destructive) { state.deletePackedCache() }
                        .controlSize(.mini).disabled(state.isPacking || state.loadState.isLoading)
                }
            }
            .font(.system(size: 11, weight: .medium))
        } else {
            let free = state.packedCacheStatus.map { " · \(Format.gb($0.freeDiskBytes)) free on disk" } ?? ""
            Label("No packed experts yet" + free, systemImage: "externaldrive.badge.exclamationmark")
                .font(.system(size: 11)).foregroundStyle(.orange)
        }
    }

    @ViewBuilder private var packControls: some View {
        @Bindable var state = state
        let total = state.packedCacheStatus?.totalMoELayerCount ?? 0
        switch state.packState {
        case .packing(let done, let n, let layer, let bytes):
            VStack(alignment: .leading, spacing: 4) {
                ProgressView(value: Double(done), total: Double(max(n, 1))).tint(Theme.ember)
                HStack {
                    Text(n == 0 ? "Preparing…" : "Packing layer \(min(done + 1, n))/\(n)" + (layer >= 0 ? " (L\(layer))" : "") + "… \(Format.gb(bytes))")
                        .font(.system(size: 11)).foregroundStyle(.secondary).monospacedDigit()
                    Spacer()
                    Button("Cancel") { state.cancelPackingExperts() }.controlSize(.small)
                }
            }
        default:
            // Two rows: side by side, the inspector is too narrow for the button's title.
            Picker("Scope", selection: $state.nvmePackScope) {
                ForEach(NVMePackScope.allCases) { Text($0.label(totalLayers: total)).tag($0) }
            }
            .labelsHidden().pickerStyle(.segmented).controlSize(.small)
            Button { state.startPackingExperts() } label: {
                Text((state.packedCacheStatus?.isPacked ?? false) ? "Repack" : "Pack Experts").frame(maxWidth: .infinity)
            }
            .controlSize(.small).buttonStyle(.borderedProminent).tint(Theme.ember)
            if let st = state.packedCacheStatus, st.estimatedFullBytes > 0, st.totalMoELayerCount > 0 {
                let n = state.nvmePackScope.layers(from: Array(0..<st.totalMoELayerCount)).count
                Text("Writes ~\(Format.gb(Int64(Double(st.estimatedFullBytes) * Double(n) / Double(st.totalMoELayerCount)))) to disk · RAM stays bounded")
                    .font(.system(size: 10)).foregroundStyle(.tertiary)
            }
            if case .failed(let e) = state.packState {
                Text("Packing failed: \(e)").font(.system(size: 10.5)).foregroundStyle(.red).lineLimit(4).textSelection(.enabled)
            }
        }
    }
}

/// Opt-in bounded NVMe disk cache for HotSession prefix snapshots + privacy controls.
struct DiskSessionCacheControls: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        let hasData = state.diskSessionCacheEntries > 0 || state.diskSessionCacheBytes > 0
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .top, spacing: 4) {
                Toggle(isOn: $state.diskSessionCacheEnabled) {
                    VStack(alignment: .leading, spacing: 1) {
                        Text("Disk session cache (NVMe)").font(.system(size: 12))
                        Text("Long chats continue faster after a restart")
                            .font(.system(size: 10)).foregroundStyle(.tertiary)
                    }
                }
                .toggleStyle(.switch).controlSize(.small)
                InfoButton(.diskCache)
            }

            if state.diskSessionCacheEnabled || hasData {
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Disk cache cap").font(.system(size: 12))
                        Spacer()
                        Text(state.diskSessionCacheGB.formatted(.number.precision(.fractionLength(0...1))) + " GB")
                            .font(.system(size: 11.5)).monospacedDigit().foregroundStyle(.secondary)
                    }
                    Slider(value: $state.diskSessionCacheGB, in: AppState.diskSessionCacheGBRange, step: 1)
                        .help("Also applies to chatporteur-swift serve, which uses the same folder.")
                }

                HStack(spacing: 6) {
                    Text("\(state.diskSessionCacheEntries) items · \(Format.mem(state.diskSessionCacheBytes))")
                        .font(.system(size: 11)).foregroundStyle(.secondary).monospacedDigit()
                        .lineLimit(1).minimumScaleFactor(0.8)
                    Spacer(minLength: 4)
                    Button("Clear Disk Cache", role: .destructive) {
                        state.clearDiskSessionCache()
                    }
                    .controlSize(.mini)
                    .disabled(!hasData)
                }
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 9, style: .continuous).fill(Color.primary.opacity(state.diskSessionCacheEnabled ? 0.05 : 0.025)))
    }
}

struct PathField: View {
    let title: String
    @Binding var path: String
    let placeholder: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.system(size: 11, weight: .medium)).foregroundStyle(.secondary)
            HStack(spacing: 6) {
                TextField(placeholder, text: $path)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11.5, design: .monospaced))
                    .truncationMode(.head)
                Button("Browse…") { browse() }.controlSize(.small)
            }
        }
    }

    private func browse() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.prompt = "Choose"
        if !path.isEmpty { panel.directoryURL = URL(fileURLWithPath: path) }
        if panel.runModal() == .OK, let url = panel.url { path = url.path }
    }
}

struct SamplingSection: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        InspectorSection(title: "Sampling & reasoning", symbol: "slider.horizontal.3") {
            LabeledContent("Reasoning") {
                Picker("Reasoning", selection: $state.reasoningEffort) {
                    ForEach(ReasoningEffortLevel.allCases) { Text($0.label).tag($0) }
                }
                .pickerStyle(.segmented).labelsHidden().frame(width: 190)
            }
            .font(.system(size: 12))

            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text("Temperature").font(.system(size: 12))
                    InfoButton(.temperature)
                    Spacer()
                    Text(state.temperature == 0 ? "greedy" : Format.num(state.temperature, 2))
                        .font(.system(size: 11.5)).monospacedDigit().foregroundStyle(.secondary)
                }
                Slider(value: $state.temperature, in: 0...1.5, step: 0.05)
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text("Top-p").font(.system(size: 12))
                    Spacer()
                    Text(state.temperature == 0 ? "greedy" : Format.num(state.topP, 2))
                        .font(.system(size: 11.5)).monospacedDigit().foregroundStyle(.secondary)
                }
                Slider(value: $state.topP, in: 0.1...1.0, step: 0.05)
                    .disabled(state.temperature == 0)
            }

            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text("Repetition penalty").font(.system(size: 12))
                    Spacer()
                    Text(state.repetitionPenalty <= 1.001 ? "off" : "\(Format.num(state.repetitionPenalty, 2))×")
                        .font(.system(size: 11.5)).monospacedDigit().foregroundStyle(.secondary)
                }
                Slider(value: $state.repetitionPenalty, in: 1.0...1.5, step: 0.02)
            }

            // The stepper reaches the whole context. The slider stops at 128k so it stays usable with larger windows.
            let maxTokUpper = max(64, state.maxContext), sliderUpper = min(maxTokUpper, 131_072)
            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text("Max tokens").font(.system(size: 12))
                    Spacer()
                    Stepper(value: $state.maxTokens, in: 16...max(maxTokUpper, state.maxTokens), step: 128) {
                        Text("\(state.maxTokens)").font(.system(size: 11.5)).monospacedDigit()
                    }
                    .controlSize(.small)
                }
                Slider(value: Binding(get: { min(max(Double(state.maxTokens), 64), Double(sliderUpper)) },
                                      set: { state.maxTokens = Int($0) }),
                       in: 64...Double(sliderUpper), step: 64)
                HStack(alignment: .firstTextBaseline) {
                    Text("Up to \(state.replyLimit(for: state.reasoningEffort).reasoning.formatted()) for reasoning")
                        .font(.system(size: 10)).monospacedDigit().foregroundStyle(.tertiary)
                    Spacer()
                    if state.customMaxTokens != nil {
                        Button("Automatic") { state.customMaxTokens = nil }
                            .buttonStyle(.link).font(.system(size: 10))
                            .help("Choose the limit by reasoning effort")
                    }
                }
            }

            Toggle(isOn: $state.loopBreaker) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Loop breaker").font(.system(size: 12))
                    Text("Detects verbatim cycles & escapes [THINK] spirals (zero cost when idle)")
                        .font(.system(size: 10)).foregroundStyle(.tertiary)
                }
            }
            .toggleStyle(.switch).controlSize(.small)

            Toggle(isOn: $state.speculativeEnabled) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Speculative MTP + PLD").font(.system(size: 12))
                    Text("Exact speculation for both greedy and sampled decode")
                        .font(.system(size: 10)).foregroundStyle(.tertiary)
                }
            }
            .toggleStyle(.switch).controlSize(.small)

            Toggle(isOn: $state.autoCollapseReasoning) {
                VStack(alignment: .leading, spacing: 1) {
                    Text("Auto-collapse reasoning").font(.system(size: 12))
                    Text("Fold the trace when the answer starts; click it to reopen")
                        .font(.system(size: 10)).foregroundStyle(.tertiary)
                }
            }
            .toggleStyle(.switch).controlSize(.small)

            VStack(alignment: .leading, spacing: 4) {
                Text("System prompt").font(.system(size: 11, weight: .medium)).foregroundStyle(.secondary)
                TextEditor(text: $state.systemPrompt)
                    .font(.system(size: 12))
                    .scrollContentBackground(.hidden)
                    .frame(height: 80)
                    .padding(4)
                    .background(RoundedRectangle(cornerRadius: 7).fill(Color(nsColor: .textBackgroundColor)))
                    .overlay(RoundedRectangle(cornerRadius: 7).strokeBorder(Theme.separator))
            }
        }
    }
}

/// Runtime settings apply to the next request. All of them are meant to leave greedy output unchanged.
struct OptimizationsSection: View {
    @Environment(AppState.self) private var state

    var body: some View {
        @Bindable var state = state
        InspectorSection(title: "Optimizations", symbol: "bolt.fill") {
            Text("Changes apply to the next request. The model stays loaded.")
                .font(.system(size: 10.5)).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            OptimizationToggle(title: "Fast draft head", subtitle: "Low-bit lm_head screening + exact 8-bit rescoring of MTP drafts",
                               isOn: $state.fastDraftHead)
            OptimizationToggle(title: "Fast MoE kernels", subtitle: "Multi-row, expert-grouped 2-bit MoE (FP32 accumulate)",
                               isOn: $state.fastMoEKernel)
            OptimizationToggle(title: "Prompt lookup (PLD)", subtitle: "Seam-aware n-gram drafts for copied text and code",
                               isOn: $state.usePLD)
            OptimizationToggle(title: "Adaptive MTP depth", subtitle: "Stop the draft chain early when confidence drops",
                               isOn: $state.adaptiveMTP)
            OptimizationToggle(title: "Low-latency scheduling", subtitle: "User-interactive decode thread, spin-wait GPU completion",
                               isOn: $state.lowLatencyScheduling)
            OptimizationToggle(title: "Prefix Cache (HotSession)",
                               subtitle: "Reuse the live KV + recurrent state across turns; prefill only new tokens",
                               isOn: $state.usePrefixCache)
            OptimizationToggle(title: "Eagle-2 Tree MTP",
                               subtitle: "Verify MTP #2 candidate alongside main chain (100% exact greedy)",
                               isOn: $state.treeMTP)
            if state.temperature > 0 || !state.speculativeEnabled {
                Divider().padding(.vertical, 2)
                Text("Speculative drafting (draft head, PLD, adaptive MTP) runs only with greedy speculative decoding.")
                    .font(.system(size: 10)).foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }
}

struct OptimizationToggle: View {
    let title: String
    let subtitle: String
    @Binding var isOn: Bool

    var body: some View {
        Toggle(isOn: $isOn) {
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.system(size: 12))
                Text(subtitle).font(.system(size: 10)).foregroundStyle(.tertiary)
            }
        }
        .toggleStyle(.switch).controlSize(.small)
    }
}
