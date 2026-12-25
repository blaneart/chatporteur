import ChatporteurAppCore
import SwiftUI

struct RootView: View {
    @Environment(AppState.self) private var state
    @State private var isDropTargeted = false

    var body: some View {
        @Bindable var downloads = state.downloads
        HStack(spacing: 0) {
            ConversationSidebarView()
                .frame(width: 245)
                .frame(width: state.isSidebarVisible ? 245 : 0, alignment: .trailing)
                .clipped()
            VRule().opacity(state.isSidebarVisible ? 1 : 0).frame(width: state.isSidebarVisible ? 1 : 0)

            ZStack {
                VStack(spacing: 0) {
                    StatusChromeRow()
                    HRule()
                    if state.activeTab == .wardrobe {
                        AdapterManagerView()
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                    } else {
                        TranscriptView()
                    }
                    if let err = state.errorBanner {
                        let offerVision = err == state.visionUnavailableMessage && state.selectedModel == .flash
                        let offerNano = !offerVision && state.activeTab == .chat && state.selectedModel != .nano
                            && state.canSwitchModels && err.localizedCaseInsensitiveContains("nano")
                        let title = offerVision ? (state.needsReloadForVision ? "Reload Model" : "Add Image Support")
                            : offerNano ? "Switch to Nano" : nil
                        ErrorBanner(message: err, actionTitle: title, action: title == nil ? nil : {
                            if state.needsReloadForVision && offerVision { state.load() }
                            else if offerVision { state.downloads.isPresented = true }
                            else { state.selectModel(.nano) }
                            state.errorBanner = nil
                        }) {
                            state.errorBanner = nil
                        }
                    }
                    if state.activeTab == .chat {
                        PromptComposerView()
                    }
                }
                if isDropTargeted && state.activeTab == .chat {
                    let ok = state.supportsVision
                    let tint = ok ? Theme.ember : Color.orange
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(tint.opacity(0.08))
                        .overlay(
                            RoundedRectangle(cornerRadius: 14, style: .continuous)
                                .strokeBorder(tint.opacity(0.65), style: StrokeStyle(lineWidth: 2, dash: [7, 5]))
                        )
                        .overlay {
                            VStack(spacing: 8) {
                                Image(systemName: ok ? "photo.badge.plus" : "exclamationmark.triangle")
                                    .font(.system(size: 32, weight: .medium))
                                    .foregroundStyle(tint)
                                Text(ok ? "Drop image to attach" : "Vision weights not installed — switch to Nano or add Flash vision")
                                    .font(.system(size: 14, weight: .semibold))
                            }
                            .padding(20)
                            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 12))
                        }
                        .padding(16)
                        .allowsHitTesting(false)
                }
            }
            .onDrop(of: ImageAttachmentActions.dropTypes, isTargeted: $isDropTargeted) { providers in
                guard state.activeTab == .chat else { return false }
                return ImageAttachmentActions.handleDrop(providers: providers, into: state)
            }
            .frame(minWidth: 460, maxWidth: .infinity)

            VRule().opacity(state.isInspectorVisible ? 1 : 0).frame(width: state.isInspectorVisible ? 1 : 0)
            InspectorView()
                .frame(width: 300)
                .frame(width: state.isInspectorVisible ? 300 : 0, alignment: .leading)
                .clipped()
        }
        .sheet(isPresented: $downloads.isPresented) {
            ModelDownloadsView().environment(state)
        }
        .background(Theme.paper.ignoresSafeArea())
        .foregroundStyle(Theme.ink)
        .ignoresSafeArea(.container, edges: .top)
        .animation(.smooth(duration: 0.28), value: state.isSidebarVisible)
        .animation(.smooth(duration: 0.28), value: state.isInspectorVisible)
        .animation(.easeOut(duration: 0.2), value: state.errorBanner)
    }
}

/// Top chrome: sidebar toggle, new chat, model and adapter tabs, inspector toggle.
struct StatusChromeRow: View {
    @Environment(AppState.self) private var state
    /// Height of the titlebar band (traffic lights + chrome controls); the inspector header matches it.
    static let height: CGFloat = 56
    @State private var width: CGFloat = 0

    var body: some View {
        HStack(spacing: 6) {
            if !state.isSidebarVisible {
                ChromeButton(symbol: "sidebar.left", help: "Show Sidebar (⌘\\)") { state.isSidebarVisible = true }
            } else {
                ChromeButton(symbol: "square.and.pencil", help: "New Chat (⌘N)") { state.newConversation() }
            }
            Spacer(minLength: 4)
            WorkspaceTabs()
            Spacer(minLength: 4)
            DownloadsButton(room: width < 520 ? .icon : width < 640 ? .short : .full)
            ChromeButton(symbol: "slider.horizontal.3", help: "Toggle Inspector (⌘I)", active: state.isInspectorVisible) {
                state.isInspectorVisible.toggle()
            }
        }
        .padding(.leading, state.isSidebarVisible ? 12 : 80)
        .padding(.trailing, 12)
        .frame(height: Self.height)
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
    }
}

/// Opens the download window. Names a running download and shows how far it is, has a dot while one is paused, and says what
/// is ready after the last one has finished, until the window has been opened.
private struct DownloadsButton: View {
    /// How much fits: a narrow window leaves out the name, and the narrowest one all text.
    enum Room { case icon, short, full }
    let room: Room
    @Environment(AppState.self) private var state
    @State private var hovering = false
    @State private var finished: String?

    var body: some View {
        let running = state.runningDownload
        let isPlain = running == nil && finished == nil
        Button { state.downloads.isPresented = true } label: {
            HStack(spacing: 6) {
                if let running {
                    ZStack {
                        Circle().stroke(Theme.separator, lineWidth: 2.5)
                        Circle().trim(from: 0, to: running.progress.fraction).rotation(.degrees(-90))
                            .stroke(Theme.ember, style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                    }
                    .frame(width: 14, height: 14)
                    if room == .full { Text(running.name) }
                    if room != .icon { Text(running.progress.fraction, format: .percent.precision(.fractionLength(0)).rounded(rule: .down)).monospacedDigit() }
                } else if let finished {
                    Image(systemName: "checkmark.circle.fill").font(.system(size: 14)).foregroundStyle(Theme.ember)
                    if room != .icon { Text(room == .short ? "Ready" : "\(finished) ready") }
                } else {
                    Image(systemName: "arrow.down.circle")
                        .font(.system(size: 14, weight: .medium)).foregroundStyle(.secondary)
                        .overlay(alignment: .topTrailing) {
                            if state.hasPausedDownload { Circle().fill(Theme.ember).frame(width: 6, height: 6).offset(x: 2, y: -2) }
                        }
                }
            }
            .font(.system(size: 11.5, weight: .medium)).foregroundStyle(Theme.ink)
            .fixedSize()
            .padding(.horizontal, isPlain || room == .icon ? 0 : 9)
            .frame(minWidth: 30).frame(height: 28)
            .background(RoundedRectangle(cornerRadius: 7, style: .continuous)
                .fill(isPlain ? Color.primary.opacity(hovering ? 0.07 : 0) : Theme.soft.opacity(hovering ? 1 : 0.7)))
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .onChange(of: running?.name) { old, new in
            if new == nil, !state.downloads.isPresented, let old, state.readyDownloadNames.contains(old) {
                finished = old
            } else {
                finished = nil
            }
        }
        .onChange(of: state.downloads.isPresented) { if $1 { finished = nil } }
        .tip(tip, edge: .bottom)
        .accessibilityLabel(tip)
    }

    private var tip: String {
        guard let (name, progress) = state.runningDownload else {
            if let finished { return "\(finished) ready. Click to open the download window" }
            return state.hasPausedDownload ? "A download is paused. Click to resume it" : "Download models"
        }
        guard progress.total > 0 else { return "\(name): \(progress.message)" }
        return "\(name): \(progress.message)" + String(format: " · %.1f of %.1f GiB", Double(progress.received) / 1_073_741_824, Double(progress.total) / 1_073_741_824)
    }
}

private struct WorkspaceTabs: View {
    @Environment(AppState.self) private var state

    var body: some View {
        ViewThatFits(in: .horizontal) {
            tabs(showParameters: true)
            tabs(showParameters: false)
            tabs(showParameters: false, showAdapters: false)
        }
        .padding(3)
        .background(RoundedRectangle(cornerRadius: 8).fill(Theme.soft))
    }

    private func tabs(showParameters: Bool, showAdapters: Bool = true) -> some View {
        HStack(spacing: 3) {
            modelTab(.nano, showParameters: showParameters)
            tab(selected: state.activeTab == .wardrobe, action: state.openWardrobe) {
                Group {
                    if state.adapters.activeDownloadID != nil || state.isApplyingAdapter {
                        ProgressView().controlSize(.mini)
                    } else {
                        Image(systemName: "square.stack.3d.up")
                            .foregroundStyle(state.activeAdapter == nil ? Color.secondary : Theme.accentText)
                    }
                }
                .frame(width: 16, height: 18)
                if showAdapters { Text("Adapters") }
            }
            .accessibilityLabel("Adapters")
            .help(state.activeAdapter.map { "\($0.name) is equipped" } ?? "Browse LoRA adapters")
            modelTab(.flash, showParameters: showParameters)
        }
        .fixedSize()
    }

    private func modelTab(_ model: ChatModel, showParameters: Bool) -> some View {
        let current = model == state.selectedModel
        let selected = current && state.activeTab == .chat
        return tab(selected: selected) {
            state.showChat(for: model)
            if state.needsModelFolder { state.isInspectorVisible = true }
        } label: {
            TabbyView(model: model, placement: .picker, costume: current ? state.activeTabbyCostume.sprite : .none)
            Text(model.label)
            if showParameters {
                Text(model.parameters).font(.system(size: 10.5, design: .monospaced))
                    .foregroundStyle(selected ? Theme.accentText : .secondary)
            }
        }
        .disabled(!current && !state.canSwitchModels)
        .help(current ? "Chat with \(model.name)" : "Switch to \(model.name) and unload the current model")
    }

    private func tab(selected: Bool, action: @escaping () -> Void, @ViewBuilder label: () -> some View) -> some View {
        Button(action: action) {
            HStack(spacing: 5, content: label)
                .font(.system(size: 13, weight: .medium))
                .padding(.horizontal, 9)
                .frame(height: 34)
                .background(RoundedRectangle(cornerRadius: 5).fill(selected ? Theme.surface : .clear)
                    .shadow(color: .black.opacity(selected ? 0.09 : 0), radius: 1, y: 1))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

struct ErrorBanner: View {
    let message: String
    var actionTitle: String? = nil
    var action: (() -> Void)? = nil
    let dismiss: () -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.red)
            Text(message).font(.callout).textSelection(.enabled).lineLimit(6)
            Spacer()
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
                    .tint(Theme.ember)
            }
            Button(action: dismiss) { Image(systemName: "xmark").font(.caption.weight(.bold)) }
                .buttonStyle(.plain).foregroundStyle(.secondary)
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(Color.red.opacity(0.09)))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(Color.red.opacity(0.25)))
        .frame(maxWidth: Theme.readingWidth)
        .padding(.horizontal, 24)
        .padding(.bottom, 6)
        .transition(.move(edge: .bottom).combined(with: .opacity))
    }
}
