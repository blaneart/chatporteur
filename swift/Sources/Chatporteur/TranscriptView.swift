import AppKit
import ChatporteurAppCore
import SwiftUI

struct TranscriptView: View {
    @Environment(AppState.self) private var state
    @State private var position = ScrollPosition(edge: .bottom)
    @State private var follow = true
    @State private var atBottom = true

    /// Changes whenever the streaming message grows (drives auto-follow).
    private var streamTick: Int {
        guard let id = state.streamingMessageID,
              let m = state.selectedConversation?.messages.last(where: { $0.id == id }) else { return 0 }
        return m.content.utf8.count &+ m.reasoning.utf8.count
    }

    var body: some View {
        let messages = state.selectedConversation?.messages ?? []
        let queued = state.queuedMessages(in: state.selectedConversationID)
        ZStack(alignment: .bottom) {
            if messages.isEmpty && queued.isEmpty {
                EmptyStateView()
            } else {
                ScrollView {
                    LazyVStack(spacing: 22) {
                        ForEach(messages) { msg in
                            MessageRow(message: msg,
                                       isStreaming: msg.id == state.streamingMessageID,
                                       isLast: msg.id == messages.last?.id)
                                .equatable()
                                .id(msg.id)
                        }
                        ForEach(queued) { QueuedMessageRow(message: $0, isFirst: $0.id == queued.first?.id) }
                    }
                    .frame(maxWidth: Theme.readingWidth)
                    .padding(.horizontal, 28)
                    .padding(.top, 8)
                    .padding(.bottom, 24)
                    .frame(maxWidth: .infinity)
                }
                .scrollPosition($position)
                .defaultScrollAnchor(.bottom)
                .onScrollGeometryChange(for: Bool.self) { g in
                    g.contentOffset.y + g.containerSize.height >= g.contentSize.height - 48
                } action: { _, bottom in
                    atBottom = bottom
                }
                // The error banner and a growing composer take their space from the transcript.
                // `scrollTo(edge:)` does nothing here, because the position already is that edge.
                .onScrollGeometryChange(for: CGSize.self) { g in
                    CGSize(width: g.contentSize.height, height: g.containerSize.height)
                } action: { old, new in
                    if follow, old.height != new.height { position.scrollTo(y: max(0, new.width - new.height)) }
                }
                .onScrollPhaseChange { old, new in
                    if new == .interacting { follow = false }
                    if new == .idle, old != .idle { follow = atBottom }
                }
                .onChange(of: streamTick) { _, _ in
                    if follow { position.scrollTo(edge: .bottom) }
                }
                .onChange(of: messages.count + queued.count) { _, _ in
                    follow = true
                    position.scrollTo(edge: .bottom)
                }
                .onChange(of: state.selectedConversationID) { _, _ in
                    follow = true
                    position.scrollTo(edge: .bottom)
                }
                // keep 60 fps while tokens stream: no implicit animations inside the transcript
                .transaction { if state.isGenerating { $0.animation = nil } }

                if !follow && !atBottom {
                    Button {
                        follow = true
                        withAnimation(.smooth) { position.scrollTo(edge: .bottom) }
                    } label: {
                        Image(systemName: "arrow.down")
                            .font(.system(size: 13, weight: .bold))
                            .frame(width: 32, height: 32)
                            .background(Circle().fill(.regularMaterial))
                            .overlay(Circle().strokeBorder(Theme.separator))
                            .shadow(color: .black.opacity(0.12), radius: 6, y: 2)
                    }
                    .buttonStyle(.plain)
                    .padding(.bottom, 10)
                    .help("Jump to latest")
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

// MARK: - Empty state

struct EmptyStateView: View {
    @Environment(AppState.self) private var state

    var body: some View {
        ScrollView {
            VStack(spacing: 10) {
                if state.setupStage == nil {
                    TabbyView(model: state.selectedModel, placement: .welcome, costume: state.activeTabbyCostume.sprite)
                    Text("Chatporteur")
                        .font(.system(size: 28, weight: .semibold)).tracking(-1)
                    Text("\(state.selectedModel.name) · \(state.selectedModel.parameters)")
                        .font(.system(size: 12, design: .monospaced)).foregroundStyle(.secondary)
                } else {
                    // Smaller, so that all three steps fit in the smallest window.
                    HStack(spacing: 10) {
                        TabbyView(model: .nano, placement: .avatar)
                        Text("Welcome to Chatporteur").font(.system(size: 22, weight: .semibold)).tracking(-0.6)
                    }
                }
                if let adapter = state.activeAdapter {
                    HStack(spacing: 5) {
                        Image(systemName: adapter.costume.symbol)
                            .font(.system(size: 10.5, weight: .semibold))
                        Text(adapter.name)
                            .font(.system(size: 11, weight: .medium))
                    }
                    .foregroundStyle(Theme.accentText)
                    .padding(.horizontal, 9).padding(.vertical, 3)
                    .background(Capsule().fill(Theme.selection))
                }
                if let stage = state.setupStage {
                    SetupGuide(stage: stage).padding(.top, 6)
                } else if !state.loadState.isReady {
                    Button { state.isInspectorVisible = true } label: {
                        statusLine.font(.system(size: 12)).foregroundStyle(Theme.accentText)
                    }
                    .buttonStyle(.plain)
                }
                if state.setupStage == nil {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) { starters }.fixedSize()
                        LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) { starters }
                            .frame(maxWidth: 350)
                    }
                    .padding(.top, 14)
                }
            }
            .padding(.vertical, 30)
            .padding(.horizontal, 24)
            .frame(maxWidth: .infinity)
        }
        .defaultScrollAnchor(.center, for: .alignment)
    }

    @ViewBuilder private var starters: some View {
        ForEach(state.starterPrompts) { prompt in
            Button { state.useStarter(prompt) } label: {
                HStack(spacing: 7) {
                    Image(systemName: prompt.symbol).foregroundStyle(Theme.accentText)
                    Text(prompt.title)
                }
                .font(.system(size: 12, weight: .medium))
                .padding(.horizontal, 10).frame(height: 32)
                .background(RoundedRectangle(cornerRadius: 6).strokeBorder(Theme.separator))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(prompt.prompt + "\n\nExamples reason little or not at all, so the answer starts soon.")
        }
    }

    @ViewBuilder private var statusLine: some View {
        switch state.loadState {
        case .ready: EmptyView()
        case .loading(let message): Text(message)
        case .failed: Text("Check the model settings in the inspector")
        case .idle where state.acceptsMessages: Text("\(state.selectedModel.label) loads when you send a message")
        case .idle: Text("Load the model in the inspector to start chatting")
        }
    }
}

// MARK: - Messages

struct MessageRow: View, Equatable {
    let message: ChatMessage
    let isStreaming: Bool
    let isLast: Bool

    var body: some View {
        if message.role == .user {
            UserBubble(text: message.content, attachments: message.attachments)
        } else {
            AssistantTurnView(message: message, isStreaming: isStreaming, isLast: isLast)
        }
    }
}

struct UserBubble: View {
    @Environment(AppState.self) private var state
    let text: String
    let attachments: [ImageAttachment]
    @State private var previewAttachment: ImageAttachment?

    var body: some View {
        HStack {
            Spacer(minLength: 80)
            VStack(alignment: .trailing, spacing: 8) {
                if !attachments.isEmpty {
                    HStack(spacing: 8) {
                        ForEach(attachments) { a in
                            let url = state.attachmentURL(for: a)
                            Button { previewAttachment = a } label: {
                                AttachmentThumbnail(url: url, width: a.width, height: a.height)
                            }
                            .buttonStyle(.plain)
                            .help("\(a.displayName ?? "Image") · \(a.width)×\(a.height)")
                        }
                    }
                }
                if !text.isEmpty {
                    Text(text)
                        .font(.system(size: 14))
                        .lineSpacing(2)
                        .textSelection(.enabled)
                        .padding(.horizontal, 15).padding(.vertical, 10)
                        .background(UnevenRoundedRectangle(topLeadingRadius: 12, bottomLeadingRadius: 12, bottomTrailingRadius: 2, topTrailingRadius: 12).fill(Theme.soft))
                }
            }
        }
        .sheet(item: $previewAttachment) { a in
            ImagePreviewSheet(url: state.attachmentURL(for: a), attachment: a)
        }
    }
}

/// A message that waits for the model, with the reason and a way to take it back.
struct QueuedMessageRow: View {
    @Environment(AppState.self) private var state
    let message: QueuedMessage
    let isFirst: Bool

    var body: some View {
        HStack(alignment: .top) {
            Spacer(minLength: 80)
            VStack(alignment: .trailing, spacing: 5) {
                HStack(alignment: .top, spacing: 8) {
                    if !message.attachments.isEmpty {
                        Label("\(message.attachments.count)", systemImage: "photo").font(.system(size: 12))
                    }
                    if !message.text.isEmpty {
                        Text(message.text).font(.system(size: 14)).lineSpacing(2).textSelection(.enabled)
                    }
                }
                .foregroundStyle(.secondary)
                .padding(.horizontal, 15).padding(.vertical, 10)
                .background(RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(Theme.separator, style: StrokeStyle(lineWidth: 1.2, dash: [5, 4])))
                HStack(spacing: 10) {
                    Label(reason, systemImage: state.isQueueHeld ? "pause.circle" : "clock")
                    if state.isQueueHeld && isFirst {
                        Button("Send now") { state.sendQueuedNow(in: message.conversationID) }
                            .disabled(!state.loadState.isReady)
                    }
                    Button("Cancel") { state.cancelQueued(message.id) }
                }
                .buttonStyle(.link)
                .font(.system(size: 11.5)).foregroundStyle(.secondary)
            }
        }
    }

    private var reason: String {
        if !state.loadState.isReady { return state.loadState.isLoading ? "Sends when the model is ready" : "Waits for a model" }
        if state.isQueueHeld { return "Not sent yet" }
        if !state.isAnsweringSelectedChat, let id = state.generatingConversationID,
           let other = state.conversations.first(where: { $0.id == id }) { return "Queued behind “\(other.title)”" }
        return "Queued"
    }
}

private struct AttachmentThumbnail: View {
    let url: URL
    let width: Int
    let height: Int

    var body: some View {
        Group {
            if let img = NSImage(contentsOf: url) {
                Image(nsImage: img)
                    .resizable()
                    .scaledToFill()
            } else {
                ZStack {
                    Theme.soft
                    Image(systemName: "photo").foregroundStyle(.secondary)
                }
            }
        }
        .frame(width: 128, height: 96)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(Theme.separator))
    }
}

private struct ImagePreviewSheet: View {
    @Environment(\.dismiss) private var dismiss
    let url: URL
    let attachment: ImageAttachment

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Text(attachment.displayName ?? "Image").font(.headline)
                Text("\(attachment.width)×\(attachment.height)")
                    .font(.system(size: 12, design: .monospaced)).foregroundStyle(.secondary)
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            if let img = NSImage(contentsOf: url) {
                Image(nsImage: img)
                    .resizable()
                    .scaledToFit()
                    .frame(maxWidth: 760, maxHeight: 560)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
            }
        }
        .padding(18)
        .frame(minWidth: 420, minHeight: 320)
    }
}

struct AssistantTurnView: View {
    @Environment(AppState.self) private var state
    let message: ChatMessage
    let isStreaming: Bool
    let isLast: Bool

    private var reasoningActive: Bool { isStreaming && message.content.isEmpty && !message.reasoning.isEmpty }

    var body: some View {
        let model = message.model ?? .nano
        let metrics = isStreaming ? state.liveMetrics : message.metrics
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                TabbyView(model: model, placement: .avatar, costume: (message.adapterCostume ?? .none).sprite)
                Text(model.name).font(.system(size: 14, weight: .semibold))
                if let name = message.adapterName, !name.isEmpty {
                    Text(name)
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundStyle(Theme.accentText)
                        .padding(.horizontal, 6).padding(.vertical, 1.5)
                        .background(Capsule().fill(Theme.selection))
                }
                Spacer()
                if let speed = metrics?.decodeTokensPerSecond, speed > 0 {
                    Text("\(Format.num(speed)) tok/s")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(Theme.accentText)
                }
            }
            if !message.reasoning.isEmpty {
                ReasoningDrawer(id: message.id, text: message.reasoning, isActive: reasoningActive,
                                seconds: metrics?.reasoningSeconds,
                                autoCollapse: state.autoCollapseReasoning)
            }
            if message.content.isEmpty && message.reasoning.isEmpty && isStreaming {
                let prevHasImages = state.selectedConversation?.messages.last(where: { $0.role == .user })?.attachments.isEmpty == false
                if let progress = state.promptProgress, progress.isWorthShowing {
                    PromptProgressView(progress: progress)
                } else {
                    ThinkingIndicator(label: prevHasImages ? "Encoding image…" : "Thinking…")
                }
            } else if !message.content.isEmpty {
                MarkdownContentView(text: message.content, isStreaming: isStreaming)
            }
            if let note = message.note {
                let isError = note.hasPrefix("Error")
                Label(note, systemImage: note == "Stopped" ? "stop.circle" : isError ? "exclamationmark.triangle" : "scissors")
                    .font(.caption).foregroundStyle(isError ? Color.red : Color.secondary)
                    .textSelection(.enabled)
            }
            if !isStreaming {
                footer
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var footer: some View {
        HStack(spacing: 12) {
            CopyButton(text: message.content, label: "Copy")
            if isLast && state.canRegenerate {
                Button { state.regenerate() } label: { Label("Retry", systemImage: "arrow.clockwise") }
                    .buttonStyle(.borderless).font(.system(size: 11.5)).foregroundStyle(.secondary)
                    .help("Regenerate (⌘R)")
            }
            if let metrics = message.metrics {
                Spacer()
                Text("\(metrics.generatedTokens) tok · \(Format.num(metrics.ttftMilliseconds, 0)) ms TTFT")
                    .font(.system(size: 10.5, design: .monospaced)).foregroundStyle(.secondary)
                    .help(metrics.summary)
            }
        }
    }
}

struct ThinkingIndicator: View {
    let label: String

    var body: some View {
        HStack(spacing: 8) {
            HStack(spacing: 4) {
                ForEach(0..<3, id: \.self) { i in
                    Rectangle().fill([Theme.gold, Theme.ember, Theme.accentText][i]).frame(width: 5, height: 5)
                        .phaseAnimator([0.25, 1.0]) { c, o in c.opacity(o) }
                        animation: { _ in .easeInOut(duration: 0.55).delay(Double(i) * 0.18) }
                }
            }
            Text(label).font(.system(size: 12.5, weight: .medium)).foregroundStyle(.secondary)
        }
    }
}

/// Shown instead of "Thinking…" while the model reads a long prompt.
struct PromptProgressView: View {
    let progress: PromptProgress

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("Reading the prompt").font(.system(size: 12.5, weight: .medium))
                Text("\(Int(progress.fraction * 100))%").font(.system(size: 11.5, design: .monospaced))
            }
            .foregroundStyle(.secondary)
            ProgressView(value: progress.fraction).progressViewStyle(.linear).tint(Theme.ember).frame(width: 220)
        }
        .help("\(Format.tokens(progress.processed)) of \(Format.tokens(progress.total)) tokens"
              + (progress.cached > 0 ? ", \(Format.tokens(progress.cached)) from the cache" : ""))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Reading the prompt")
        .accessibilityValue("\(Int(progress.fraction * 100)) percent")
    }
}

/// Reasoning trace: full text (never truncated) in a bounded, bottom-following scroll area while it streams.
/// Stays open after the answer starts unless `autoCollapse` is on; a header click always overrides.
struct ReasoningDrawer: View {
    /// What the user chose, and the last measured height, so that a trace comes back at the size it had.
    struct Layout: Equatable {
        /// nil = follow the auto policy.
        var userExpanded: Bool?
        var fullHeight = false
        var contentHeight: CGFloat = 0
    }
    /// By message, until the app quits. The transcript drops rows that scroll out of sight, and their `@State` with them.
    private static var layouts: [UUID: Layout] = [:]

    let id: UUID
    let text: String
    let isActive: Bool
    let seconds: Double?
    let autoCollapse: Bool
    @State private var layout: Layout

    init(id: UUID, text: String, isActive: Bool, seconds: Double?, autoCollapse: Bool) {
        self.id = id; self.text = text; self.isActive = isActive; self.seconds = seconds; self.autoCollapse = autoCollapse
        _layout = State(initialValue: Self.layouts[id] ?? Layout())
    }

    private var fullHeight: Bool { layout.fullHeight }
    private var contentHeight: CGFloat { layout.contentHeight }

    static let maxCollapsedHeight: CGFloat = 260

    private var showsBody: Bool { layout.userExpanded ?? (autoCollapse ? isActive : true) }

    /// Paragraph chunks: a lazy stack only lays out the visible part of very long traces while tokens stream.
    private var paragraphs: [String] { text.components(separatedBy: "\n\n") }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
            if showsBody {
                Group {
                    if fullHeight && !isActive {
                        traceText
                    } else {
                        ScrollViewReader { proxy in
                            ScrollView {
                                traceText
                                    .id("reasoning-end")
                                    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { layout.contentHeight = $0 }
                            }
                            .scrollIndicators(.automatic)
                            .scrollBounceBehavior(.basedOnSize)
                            .frame(height: min(max(contentHeight, 1), Self.maxCollapsedHeight))
                            .onAppear {
                                if isActive && contentHeight > Self.maxCollapsedHeight {
                                    proxy.scrollTo("reasoning-end", anchor: .bottom)
                                }
                            }
                            .onChange(of: text.utf8.count) { _, _ in
                                if isActive && contentHeight > Self.maxCollapsedHeight {
                                    proxy.scrollTo("reasoning-end", anchor: .bottom)
                                }
                            }
                            .onChange(of: contentHeight) { _, newHeight in
                                if isActive && newHeight > Self.maxCollapsedHeight {
                                    proxy.scrollTo("reasoning-end", anchor: .bottom)
                                }
                            }
                        }
                    }
                }
                .padding(.bottom, 12)
                .overlay(alignment: .leading) {
                    Rectangle().fill(Theme.ember.opacity(0.35)).frame(width: 2).padding(.leading, 13).padding(.bottom, 12)
                        .offset(x: -6)
                }
            }
        }
        .background(RoundedRectangle(cornerRadius: 8).fill(Theme.rail))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Theme.separator))
        .onChange(of: layout) { Self.layouts[id] = $1 }
    }

    private var header: some View {
        HStack(spacing: 8) {
            Button {
                withAnimation(.smooth(duration: 0.22)) { layout.userExpanded = !showsBody }
            } label: {
                HStack(spacing: 8) {
                    if isActive {
                        ThinkingIndicator(label: "Thinking…")
                    } else {
                        Image(systemName: "brain").font(.system(size: 11.5, weight: .semibold)).foregroundStyle(Theme.ember)
                        Text(seconds.map { "Thought for \(Format.num($0))s" } ?? "Reasoning")
                            .font(.system(size: 12.5, weight: .medium)).foregroundStyle(.secondary)
                    }
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9.5, weight: .bold)).foregroundStyle(.tertiary)
                        .rotationEffect(.degrees(showsBody ? 90 : 0))
                    Spacer()
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(showsBody ? "Hide reasoning" : "Show reasoning")
            if showsBody && !isActive {
                if contentHeight > Self.maxCollapsedHeight {
                    Button {
                        layout.fullHeight.toggle()
                    } label: {
                        Image(systemName: fullHeight ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                            .font(.system(size: 10.5, weight: .semibold)).foregroundStyle(.secondary)
                    }
                    .buttonStyle(.borderless)
                    .help(fullHeight ? "Limit height" : "Show full height")
                }
                CopyButton(text: text, label: "Copy")
            }
        }
        .padding(.horizontal, 12).padding(.vertical, 8)
    }

    private var traceText: some View {
        LazyVStack(alignment: .leading, spacing: 8) {
            ForEach(Array(paragraphs.enumerated()), id: \.offset) { _, p in
                Text(p)
                    .font(.system(size: 12.5))
                    .lineSpacing(2)
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(.horizontal, 14)
    }
}

// MARK: - Markdown

struct MarkdownContentView: View {
    let text: String
    let isStreaming: Bool

    var body: some View {
        let blocks = MarkdownParser.parse(text, streaming: isStreaming)
        VStack(alignment: .leading, spacing: 10) {
            ForEach(blocks) { b in
                BlockView(block: b).equatable()   // while text streams in, only the last block changes
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct BlockView: View, Equatable {
    let block: MarkdownBlock

    var body: some View {
        switch block.kind {
        case .paragraph(let s):
            Text(s.mathStyled(size: 14)).font(.system(size: 14)).lineSpacing(3.5).textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        case .heading(let level, let s):
            Text(s.mathStyled(size: level == 1 ? 21 : level == 2 ? 18 : 15.5))
                .font(.system(size: level == 1 ? 21 : level == 2 ? 18 : 15.5, weight: .bold))
                .padding(.top, level <= 2 ? 6 : 2)
                .textSelection(.enabled)
        case .list(let items):
            VStack(alignment: .leading, spacing: 5) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        ListMarkerView(marker: item.marker, level: item.level)
                        Text(item.text.mathStyled(size: 14)).font(.system(size: 14)).lineSpacing(3).textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .padding(.leading, CGFloat(min(item.level, 6)) * 22)
                }
            }
        case .table(let table):
            MarkdownTableView(table: table)
        case .quote(let s):
            HStack(spacing: 10) {
                Capsule().fill(Theme.ember.opacity(0.5)).frame(width: 3)
                Text(s.mathStyled(size: 14)).font(.system(size: 14)).italic().foregroundStyle(.secondary).textSelection(.enabled)
            }
        case .code(let lang, let code, let complete):
            CodeBlockCard(language: lang, code: code, isComplete: complete)
        case .math(let s):
            Text(s.mathStyled(size: 16)).font(.system(size: 16, design: .serif)).lineSpacing(4)
                .multilineTextAlignment(.center).textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .center)
                .padding(.vertical, 4)
        case .rule:
            Divider().padding(.vertical, 4)
        }
    }
}

private struct ListMarkerView: View {
    let marker: MarkdownListItem.Marker
    let level: Int

    var body: some View {
        switch marker {
        case .number(let n):
            Text("\(n).").font(.system(size: 13.5, weight: .semibold)).monospacedDigit()
                .foregroundStyle(Theme.ember).frame(minWidth: 18, alignment: .trailing)
        case .bullet:
            Group {
                if level % 2 == 0 { Circle().fill(Theme.ember.opacity(0.8)) }
                else { Circle().strokeBorder(Theme.ember.opacity(0.8), lineWidth: 1.2) }
            }
            .frame(width: 5.5, height: 5.5)
            .alignmentGuide(.firstTextBaseline) { $0.height + 1 }
            .frame(width: 18)
        }
    }
}

/// Columns are as wide as their text if everything fits, else the wide ones wrap. A table with too many columns for that
/// scrolls sideways.
struct MarkdownTableView: View {
    let table: MarkdownTable
    @State private var available: CGFloat = Theme.readingWidth

    private static let size: CGFloat = 13
    private static let padding: CGFloat = 10

    var body: some View {
        let widths = MarkdownTable.columnWidths(natural: naturalWidths, available: Double(available)).map { CGFloat($0) }
        let total = widths.reduce(0, +)
        // Also when everything fits: a scroll view takes the width it is given, so the table can't stretch the message.
        ScrollView(.horizontal) { grid(widths, total) }
        .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
        .frame(maxWidth: .infinity, alignment: .leading)
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { available = $0 }
    }

    private func grid(_ widths: [CGFloat], _ total: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            row(table.header, widths, weight: .semibold).background(Theme.soft)
            ForEach(Array(table.rows.enumerated()), id: \.offset) { _, cells in
                Rectangle().fill(Theme.separator).frame(width: total, height: 1)
                row(cells, widths, weight: .regular)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Theme.separator))
    }

    private func row(_ cells: [AttributedString], _ widths: [CGFloat], weight: Font.Weight) -> some View {
        HStack(alignment: .top, spacing: 0) {
            ForEach(Array(zip(cells, widths).enumerated()), id: \.offset) { i, cell in
                let alignment = table.alignments[i]
                Text(cell.0.mathStyled(size: Self.size))
                    .font(.system(size: Self.size, weight: weight)).lineSpacing(2)
                    .multilineTextAlignment(alignment == .center ? .center : alignment == .trailing ? .trailing : .leading)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(width: max(0, cell.1 - 2 * Self.padding),
                           alignment: alignment == .center ? .center : alignment == .trailing ? .trailing : .leading)
                    .padding(.horizontal, Self.padding).padding(.vertical, 7)
            }
        }
    }

    /// Width of each column with every cell on one line, padding included.
    private var naturalWidths: [Double] {
        func width(_ cell: AttributedString, _ weight: NSFont.Weight) -> CGFloat {
            let code = cell.runs.contains { $0.inlinePresentationIntent?.contains(.code) == true }
            let bold = cell.runs.contains { $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true }
            let weight = bold ? .bold : weight
            let font = code ? NSFont.monospacedSystemFont(ofSize: Self.size, weight: weight)
                            : NSFont.systemFont(ofSize: Self.size, weight: weight)
            return (String(cell.characters) as NSString).size(withAttributes: [.font: font]).width
        }
        return table.header.indices.map { c in
            let widest = table.rows.reduce(width(table.header[c], .semibold)) { max($0, width($1[c], .regular)) }
            return Double((widest * 1.03).rounded(.up) + 2 + 2 * Self.padding)
        }
    }
}

extension AttributedString {
    /// Applies `MathStyle` runs (from `MathRenderer`): serif font, script size and baseline shift.
    func mathStyled(size: CGFloat) -> AttributedString {
        let styled = runs[MathStyleAttribute.self].compactMap { style, range in style.map { ($0, range) } }
        guard !styled.isEmpty else { return self }
        var out = self
        for (style, range) in styled {
            var font = Font.system(size: size * style.scale, design: .serif)
            if style.italic { font = font.italic() }
            if style.bold { font = font.bold() }
            out[range].swiftUI.font = font
            if style.offset != 0 { out[range].swiftUI.baselineOffset = style.offset * size }
        }
        return out
    }
}

struct CodeBlockCard: View {
    let language: String?
    let code: String
    let isComplete: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(language?.lowercased() ?? "code")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                    .foregroundStyle(.secondary)
                if !isComplete {
                    ProgressView().controlSize(.mini).padding(.leading, 2)
                }
                Spacer()
                CopyButton(text: code, label: "Copy")
            }
            .padding(.horizontal, 12).frame(height: 30)
            .background(Color.primary.opacity(0.05))
            Divider().opacity(0.6)
            ScrollView(.horizontal, showsIndicators: false) {
                Text(code.isEmpty ? " " : code)
                    .font(.system(size: 12.5, design: .monospaced))
                    .lineSpacing(2.5)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: true, vertical: true)
                    .padding(12)
            }
        }
        .background(RoundedRectangle(cornerRadius: 11, style: .continuous).fill(Color(nsColor: .textBackgroundColor).opacity(0.75)))
        .clipShape(RoundedRectangle(cornerRadius: 11, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 11, style: .continuous).strokeBorder(Theme.separator))
    }
}

struct CopyButton: View {
    let text: String
    let label: String
    @State private var copied = false

    var body: some View {
        Button {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
            copied = true
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(1.6))
                copied = false
            }
        } label: {
            Label(copied ? "Copied" : label, systemImage: copied ? "checkmark" : "doc.on.doc")
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(copied ? Color.green : Color.secondary)
        }
        .buttonStyle(.borderless)
        .disabled(text.isEmpty)
        .help("Copy to clipboard")
    }
}
