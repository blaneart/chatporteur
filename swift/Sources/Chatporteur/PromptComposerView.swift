import AppKit
import ChatporteurAppCore
import SwiftUI
import UniformTypeIdentifiers

@MainActor
enum ImageAttachmentActions {
    static let allowedTypes: [UTType] = [.png, .jpeg, .webP, .heic, .tiff, .gif, .bmp]
    static let dropTypes: [UTType] = [.fileURL, .image, .png, .jpeg, .heic, .webP, .tiff, .gif]

    static func pickImages(into state: AppState) {
        guard state.supportsVision else {
            state.errorBanner = state.visionUnavailableMessage
            return
        }
        let panel = NSOpenPanel()
        panel.title = "Attach Images"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = allowedTypes
        if panel.runModal() == .OK {
            for url in panel.urls { state.addPendingImage(url: url) }
        }
    }

    /// If the pasteboard has an image (or image file URL), attach it and return true.
    /// When `explicit` is false (normal `⌘V`), plain text wins unless the clipboard only holds an image,
    /// an image file URL from Finder, or a browser image copy (image data + URL/filename string).
    @discardableResult
    static func pasteImageIfPresent(into state: AppState, explicit: Bool = false) -> Bool {
        let pb = NSPasteboard.general
        // 1. Copied image file(s) from Finder
        if let urls = pb.readObjects(forClasses: [NSURL.self],
                                     options: [.urlReadingFileURLsOnly: true]) as? [URL],
           !urls.isEmpty {
            let imageURLs = urls.filter { isImageFile($0) }
            if !imageURLs.isEmpty {
                for u in imageURLs { state.addPendingImage(url: u) }
                return true
            }
        }
        // 2. Direct image data on the clipboard (screenshots, Copy Image in Preview/Safari/Chrome/Figma)
        let imageData: (Data, String)? = extractPasteboardImage(pb)
        if let (data, mime) = imageData {
            if !explicit, let str = pb.string(forType: .string)?.trimmingCharacters(in: .whitespacesAndNewlines),
               !str.isEmpty {
                // Keep normal text paste if someone copied rich text/HTML that happens to carry a preview image,
                // unless the text is just an image URL or filename (as browsers/Finder often attach alongside images).
                let lower = str.lowercased()
                let looksLikeURLOrFilename = lower.hasPrefix("http://") || lower.hasPrefix("https://")
                    || lower.hasPrefix("file://")
                    || (!str.contains("\n") && isImageExtension((str as NSString).pathExtension))
                if !looksLikeURLOrFilename { return false }
            }
            state.addPendingImage(data: data, mimeType: mime, displayName: "Pasted image")
            return true
        }
        if explicit {
            state.errorBanner = "No image found on the clipboard."
        }
        return false
    }

    private static func extractPasteboardImage(_ pb: NSPasteboard) -> (Data, String)? {
        let candidates: [(NSPasteboard.PasteboardType, String)] = [
            (.png, "image/png"),
            (NSPasteboard.PasteboardType(UTType.jpeg.identifier), "image/jpeg"),
            (NSPasteboard.PasteboardType(UTType.webP.identifier), "image/webp"),
            (NSPasteboard.PasteboardType(UTType.heic.identifier), "image/heic"),
            (NSPasteboard.PasteboardType(UTType.gif.identifier), "image/gif"),
        ]
        for (type, mime) in candidates {
            if let data = pb.data(forType: type), !data.isEmpty { return (data, mime) }
        }
        if let tiff = pb.data(forType: .tiff), !tiff.isEmpty,
           let rep = NSBitmapImageRep(data: tiff),
           let png = rep.representation(using: .png, properties: [:]) {
            return (png, "image/png")
        }
        if let img = NSImage(pasteboard: pb),
           let tiff = img.tiffRepresentation,
           let rep = NSBitmapImageRep(data: tiff),
           let png = rep.representation(using: .png, properties: [:]) {
            return (png, "image/png")
        }
        return nil
    }

    static func handleDrop(providers: [NSItemProvider], into state: AppState) -> Bool {
        guard !providers.isEmpty else { return false }
        if !state.supportsVision {
            state.errorBanner = state.visionUnavailableMessage
            return true
        }
        var accepted = false
        for p in providers {
            if p.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
                accepted = true
                p.loadItem(forTypeIdentifier: UTType.fileURL.identifier, options: nil) { item, _ in
                    let url: URL?
                    if let d = item as? Data { url = URL(dataRepresentation: d, relativeTo: nil) }
                    else if let u = item as? URL { url = u }
                    else if let s = item as? String { url = URL(string: s) }
                    else { url = nil }
                    guard let raw = url, raw.isFileURL else { return }
                    let resolved = ((raw as NSURL).filePathURL ?? raw).standardizedFileURL
                    Task { @MainActor in state.addPendingImage(url: resolved) }
                }
            } else if let concreteType = preferredImageTypeIdentifier(for: p) {
                accepted = true
                let providerBox = UncheckedItemProvider(value: p)
                // Prefer loadFileRepresentation (works for Photos.app, Safari, and macOS screenshot thumbnails);
                // copy bytes synchronously before the callback returns because macOS deletes the temp file after.
                p.loadFileRepresentation(forTypeIdentifier: concreteType) { tempURL, _ in
                    if let tempURL, let data = try? Data(contentsOf: tempURL), !data.isEmpty {
                        let name = tempURL.lastPathComponent.isEmpty ? "Dropped image" : tempURL.lastPathComponent
                        let mime = UTType(filenameExtension: tempURL.pathExtension)?.preferredMIMEType
                        Task { @MainActor in attachRawDroppedImage(data: data, mimeType: mime, name: name, into: state) }
                        return
                    }
                    providerBox.value.loadDataRepresentation(forTypeIdentifier: concreteType) { data, _ in
                        guard let data, !data.isEmpty else { return }
                        let mime = UTType(concreteType)?.preferredMIMEType
                        Task { @MainActor in attachRawDroppedImage(data: data, mimeType: mime, name: "Dropped image", into: state) }
                    }
                }
            }
        }
        return accepted
    }

    private struct UncheckedItemProvider: @unchecked Sendable {
        let value: NSItemProvider
    }

    private static func preferredImageTypeIdentifier(for provider: NSItemProvider) -> String? {
        let ids = provider.registeredTypeIdentifiers
        let preferred: [UTType] = [.png, .jpeg, .webP, .heic, .gif]
        for t in preferred where ids.contains(t.identifier) { return t.identifier }
        return ids.first(where: { UTType($0)?.conforms(to: .image) == true })
    }

    private static func attachRawDroppedImage(data: Data, mimeType: String?, name: String, into state: AppState) {
        if mimeType == "image/tiff",
           let rep = NSBitmapImageRep(data: data),
           let png = rep.representation(using: .png, properties: [:]) {
            state.addPendingImage(data: png, mimeType: "image/png", displayName: name)
        } else {
            state.addPendingImage(data: data, mimeType: mimeType, displayName: name)
        }
    }

    private static func isImageFile(_ url: URL) -> Bool {
        isImageExtension(url.pathExtension)
    }

    private static func isImageExtension(_ ext: String) -> Bool {
        guard !ext.isEmpty, let t = UTType(filenameExtension: ext) else { return false }
        return t.conforms(to: .image)
    }
}

struct PromptComposerView: View {
    @Environment(AppState.self) private var state
    @FocusState private var focused: Bool
    @State private var pasteMonitor: Any?
    @State private var isDropTargeted = false

    var body: some View {
        @Bindable var state = state
        VStack(spacing: 6) {
            VStack(alignment: .leading, spacing: 8) {
                if !state.pendingAttachments.isEmpty {
                    PendingAttachmentsStrip(attachments: state.pendingAttachments) { id in
                        state.removePendingAttachment(id)
                    }
                }

                ZStack(alignment: .topLeading) {
                    // invisible sizing text makes the editor grow with content
                    Text(state.composerText.isEmpty ? " " : state.composerText + " ")
                        .font(.system(size: 14))
                        .lineSpacing(2)
                        .padding(.horizontal, 5).padding(.vertical, 2)
                        .opacity(0)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    if state.composerText.isEmpty {
                        Text(placeholder)
                            .font(.system(size: 14))
                            .foregroundStyle(.tertiary)
                            .padding(.horizontal, 5).padding(.vertical, 2)
                            .allowsHitTesting(false)
                    }
                    TextEditor(text: $state.composerText)
                        .font(.system(size: 14))
                        .lineSpacing(2)
                        .scrollContentBackground(.hidden)
                        .scrollIndicators(.never)
                        .focused($focused)
                        .onKeyPress(.return, phases: .down) { press in
                            if press.modifiers.contains(.shift) || press.modifiers.contains(.option) { return .ignored }
                            if state.canSend { state.sendComposer() }
                            return .handled
                        }
                }
                .frame(minHeight: 22, maxHeight: 200)
                .fixedSize(horizontal: false, vertical: true)

                HStack(spacing: 6) {
                    EffortPill(selection: $state.reasoningEffort)
                    attachButton
                    ContextWindowPill()
                    Spacer(minLength: 6)
                    if state.selectedConversation?.messages.isEmpty == false {
                        TabbyView(model: state.selectedModel, placement: .composer, thinking: state.isAnsweringSelectedChat, costume: state.activeTabbyCostume.sprite)
                    }
                    if state.showsMicrophone { DictationButton() }
                    if state.canAnswerNow { answerNowButton }
                    if state.isAnsweringSelectedChat { stopButton }
                    if !state.isAnsweringSelectedChat || state.canSend { sendButton }
                }
            }
            .padding(.horizontal, 12).padding(.top, 12).padding(.bottom, 7)
            .background(RoundedRectangle(cornerRadius: 13).fill(Theme.surface))
            .overlay(RoundedRectangle(cornerRadius: 13)
                .strokeBorder(isDropTargeted ? Theme.ember : (focused ? Theme.ember.opacity(0.65) : Theme.separator),
                              lineWidth: isDropTargeted ? 2 : 1))
            .frame(maxWidth: Theme.readingWidth + 20)
            .onTapGesture { focused = true }
            .onDrop(of: ImageAttachmentActions.dropTypes, isTargeted: $isDropTargeted) { providers in
                ImageAttachmentActions.handleDrop(providers: providers, into: state)
            }
        }
        .padding(.horizontal, 24)
        .padding(.bottom, 18)
        .padding(.top, 4)
        .onAppear {
            focused = true
            if pasteMonitor == nil {
                pasteMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [state] event in
                    let mods = event.modifierFlags.intersection([.command, .option, .control, .shift])
                    if mods == .command, event.charactersIgnoringModifiers?.lowercased() == "v",
                       Self.composerTakesPaste(in: event.window, text: state.composerText) {
                        if ImageAttachmentActions.pasteImageIfPresent(into: state) { return nil }
                    }
                    return event
                }
            }
        }
        .onDisappear {
            if let m = pasteMonitor { NSEvent.removeMonitor(m); pasteMonitor = nil }
        }
    }

    /// Whether ⌘V belongs to the message box, and not to a sheet or another text field. Text fields type into a shared
    /// field editor. The system prompt has a text view of its own, like the message box, so its text tells them apart.
    static func composerTakesPaste(in window: NSWindow?, text: String) -> Bool {
        guard let window, window.sheetParent == nil, window.attachedSheet == nil else { return false }
        guard let editor = window.firstResponder as? NSTextView else { return true }
        return !editor.isFieldEditor && editor.string == text
    }

    private var attachButton: some View {
        Button {
            ImageAttachmentActions.pickImages(into: state)
        } label: {
            Image(systemName: "photo.badge.plus")
                .font(.system(size: 13.5, weight: .medium))
                .foregroundStyle(state.supportsVision ? Theme.ink.opacity(0.85) : .secondary.opacity(0.55))
                .frame(width: 28, height: 28)
                .background(RoundedRectangle(cornerRadius: 7).fill(Theme.soft))
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(state.supportsVision
              ? "Attach image (⇧⌘A) · Paste (⌘V) or drop images"
              : "Vision weights not installed for this model — click for details")
    }

    private var placeholder: String {
        if state.dictation.isActive { return "Speak now…" }
        switch state.loadState {
        case .ready:
            if !state.pendingAttachments.isEmpty { return "Ask about the attached image…" }
            return state.supportsVision ? "Ask Mistral anything or drop an image…" : "Ask Mistral anything…"
        case .loading: return "\(state.selectedModel.label) is loading. You can already send…"
        case .idle where state.acceptsMessages: return "Ask Mistral anything. \(state.selectedModel.label) loads when you send…"
        default: return state.setupStage == nil ? "Load a model in the Inspector, then type a message…" : "Follow the steps above to start chatting"
        }
    }

    private var answerNowButton: some View {
        Button { state.answerNow() } label: {
            Text("Answer now")
                .font(.system(size: 13, weight: .semibold))
                .frame(width: 98, height: 36)
                .background(RoundedRectangle(cornerRadius: 8).strokeBorder(Theme.separator))
                .foregroundStyle(Theme.ink)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Stop thinking and write the answer")
    }

    private var stopButton: some View {
        Button { state.stop() } label: {
            HStack(spacing: 6) {
                Image(systemName: "stop.fill").font(.system(size: 10))
                Text("Stop")
            }
            .font(.system(size: 13, weight: .semibold))
            .frame(width: 72, height: 36)
            .background(RoundedRectangle(cornerRadius: 8).fill(Theme.ink))
            .foregroundStyle(Theme.paper)
        }
        .buttonStyle(.plain)
        .help(state.queuedMessages.isEmpty ? "Stop the reply (⌘.)" : "Stop the reply and send the next queued message (⌘.)")
    }

    private var sendButton: some View {
        Button { state.sendComposer() } label: {
            Text(state.isGenerating ? "Queue" : "Send")
                .font(.system(size: 13, weight: .semibold))
                .frame(width: 72, height: 36)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color(red: 1, green: 0.51, blue: 0.18)))
                .foregroundStyle(Color(red: 0.2, green: 0.1, blue: 0.06))
        }
        .buttonStyle(.plain)
        .disabled(!state.canSend)
        .help(state.isGenerating ? "Send when the current reply ends (↩) · New line (⇧↩)" : "Send (↩) · New line (⇧↩)")
    }
}

/// The microphone left of the send button. Pressing it again ends the recording. The text is never sent by itself.
private struct DictationButton: View {
    @Environment(AppState.self) private var state

    var body: some View {
        let phase = state.dictation.phase
        HStack(spacing: 4) {
            if let status = state.dictationStatus {
                Text(status).font(.system(size: 11)).foregroundStyle(.secondary).lineLimit(1).fixedSize()
            }
            Button { state.toggleDictation() } label: {
                Image(systemName: phase == .listening ? "mic.fill" : "mic")
                    .font(.system(size: 17, weight: .medium))
                    .foregroundStyle(phase == .listening ? Color.white : Theme.ink.opacity(phase == .idle ? 0.85 : 0.4))
                    .frame(width: 36, height: 36)
                    .background(RoundedRectangle(cornerRadius: 8).fill(phase == .listening ? Theme.ember : .clear))
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(phase == .finishing)
            .help(phase == .idle ? "Dictate (⌘D)" : "Stop dictating (⌘D)")
            .accessibilityLabel(phase == .idle ? "Dictate" : "Stop dictating")
        }
    }
}

struct EffortPill: View {
    @Binding var selection: ReasoningEffortLevel

    var body: some View {
        HStack(spacing: 2) {
            Image(systemName: "brain").font(.system(size: 10.5, weight: .semibold)).foregroundStyle(.secondary)
                .padding(.leading, 7).padding(.trailing, 2)
            ForEach(ReasoningEffortLevel.allCases) { e in
                Button { selection = e } label: {
                    Text(e.label)
                        .font(.system(size: 11, weight: selection == e ? .semibold : .medium))
                        .padding(.horizontal, 6).frame(height: 24)
                        .background(RoundedRectangle(cornerRadius: 4).fill(selection == e ? Theme.surface : .clear))
                        .foregroundStyle(selection == e ? Theme.ink : .secondary)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(2)
        .background(RoundedRectangle(cornerRadius: 6).fill(Theme.rail))
        .help("Reasoning effort")
    }
}

struct ContextWindowPill: View {
    @Environment(AppState.self) private var state
    @State private var showPopover = false
    @State private var hovering = false

    private static let outerWidth: CGFloat = 26
    private static let outerHeight: CGFloat = 11
    private static let inset: CGFloat = 2

    var body: some View {
        let usage = state.contextUsage
        let pct = Format.contextPercent(used: usage.usedTokens, limit: usage.limitTokens)
        let approx = (!usage.isExact && usage.usedTokens > 0) ? "~" : ""
        let fill = Theme.contextFill(for: usage.fraction)
        let innerMax = Self.outerWidth - Self.inset * 2
        let innerHeight = Self.outerHeight - Self.inset * 2
        let fillWidth: CGFloat = usage.usedTokens > 0
            ? max(innerHeight, (innerMax * usage.clampedFraction).rounded(.toNearestOrAwayFromZero))
            : 0

        Button {
            showPopover.toggle()
        } label: {
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(Theme.soft)
                    .overlay(
                        Capsule()
                            .strokeBorder(usage.isOverflow ? fill.opacity(0.65) : Color.primary.opacity(0.08),
                                          lineWidth: usage.isOverflow ? 1 : 0.5)
                    )
                if fillWidth > 0 {
                    Capsule()
                        .fill(fill)
                        .frame(width: min(innerMax, fillWidth), height: innerHeight)
                        .padding(.leading, Self.inset)
                }
            }
            .frame(width: Self.outerWidth, height: Self.outerHeight)
            .padding(.horizontal, 4)
            .frame(height: 28)
            .background(
                RoundedRectangle(cornerRadius: 7, style: .continuous)
                    .fill(Color.primary.opacity(showPopover ? 0.08 : (hovering ? 0.05 : 0)))
            )
            .contentShape(Rectangle())
            .animation(.smooth(duration: 0.2), value: fillWidth)
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .tip(showPopover ? "" : tooltip(usage: usage, approx: approx, pct: pct))
        .accessibilityLabel("Context window")
        .accessibilityValue("\(approx)\(Format.tokens(usage.usedTokens)) of \(Format.tokens(usage.limitTokens)) tokens, \(pct)")
        .card(isPresented: $showPopover, edge: .top) {
            ContextWindowPopover()
                .environment(state)
        }
    }

    private func tooltip(usage: ContextWindowUsage, approx: String, pct: String) -> String {
        let counts = "\(approx)\(Format.tokens(usage.usedTokens)) / \(Format.tokens(usage.limitTokens)) tokens (\(pct))"
        if usage.isOverflow {
            return "Context window exceeded: \(counts)"
        }
        return "Context window: \(counts)"
    }
}

private struct ContextWindowPopover: View {
    @Environment(AppState.self) private var state

    var body: some View {
        let usage = state.contextUsage
        let pct = Format.contextPercent(used: usage.usedTokens, limit: usage.limitTokens)
        let approx = (!usage.isExact && usage.usedTokens > 0) ? "~" : ""
        let fill = Theme.contextFill(for: usage.fraction)

        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text("Context Window")
                    .font(.system(size: 12.5, weight: .semibold))
                Spacer()
                Text(pct)
                    .font(.system(size: 12, weight: .semibold, design: .monospaced))
                    .monospacedDigit()
                    .foregroundStyle(usage.usedTokens > 0 ? fill : .secondary)
            }

            GeometryReader { geo in
                let inset: CGFloat = 2
                let innerMax = max(0, geo.size.width - inset * 2)
                let innerHeight = max(0, geo.size.height - inset * 2)
                let fillWidth: CGFloat = usage.usedTokens > 0
                    ? max(innerHeight, innerMax * usage.clampedFraction)
                    : 0
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Theme.soft)
                        .overlay(Capsule().strokeBorder(Color.primary.opacity(0.08), lineWidth: 0.5))
                    if fillWidth > 0 {
                        Capsule()
                            .fill(fill)
                            .frame(width: min(innerMax, fillWidth), height: innerHeight)
                            .padding(.leading, inset)
                    }
                }
            }
            .frame(height: 10)

            HStack(alignment: .firstTextBaseline) {
                Text("\(approx)\(Format.tokens(usage.usedTokens)) / \(Format.tokens(usage.limitTokens)) tok")
                    .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                    .monospacedDigit()
                Spacer()
                if usage.isOverflow {
                    Text("+\(Format.tokens(usage.usedTokens - usage.limitTokens)) over")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(fill)
                } else {
                    Text("\(Format.tokens(usage.remainingTokens)) left")
                        .font(.system(size: 11, design: .monospaced))
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
            }

            if usage.usedTokens > 0 || usage.lastTurnPeakTokens != nil {
                VStack(alignment: .leading, spacing: 4) {
                    breakdownRow(label: state.isGenerating ? "Active turn (live)" : "Conversation",
                                 tokens: usage.conversationTokens, approx: approx)
                    if usage.draftTokens > 0 {
                        let imgs = state.pendingAttachments.count
                        let label = imgs > 0 ? "Composer draft (\(imgs) img)" : "Composer draft"
                        breakdownRow(label: label, tokens: usage.draftTokens, approx: approx)
                    }
                    if !state.isGenerating, let peak = usage.lastTurnPeakTokens, peak > usage.conversationTokens {
                        breakdownRow(label: "Last turn peak (incl. think)", tokens: peak, approx: "")
                    }
                }
                .padding(.top, 2)
            }

            if usage.isOverflow {
                Label("Exceeds active \(Format.contextTokens(usage.limitTokens)) context window.",
                      systemImage: "exclamationmark.triangle.fill")
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(fill)
                    .fixedSize(horizontal: false, vertical: true)
            }

            HRule()

            if state.isDemoLoaded {
                Text("Synthetic demo uses a fixed 2k context window.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            } else {
                ContextWindowControl()
                    .disabled(state.isGenerating)
                if state.needsReload && state.loadState.isReady {
                    HStack(spacing: 6) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(.orange)
                        Text("Reload to apply \(Format.contextTokens(state.maxContext))")
                            .font(.system(size: 11, weight: .medium))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("Reload") {
                            state.load()
                        }
                        .controlSize(.small)
                        .buttonStyle(.borderedProminent)
                        .tint(Theme.ember)
                        .disabled(state.isGenerating)
                    }
                }
            }
        }
        .foregroundStyle(Theme.ink)
        .padding(14)
        .frame(width: 268)
    }

    private func breakdownRow(label: String, tokens: Int, approx: String) -> some View {
        HStack {
            Text(label)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
            Spacer()
            Text("\(approx)\(Format.tokens(tokens)) tok")
                .font(.system(size: 11, design: .monospaced))
                .monospacedDigit()
                .foregroundStyle(.secondary)
        }
    }
}

private struct PendingAttachmentsStrip: View {
    let attachments: [PendingImageAttachment]
    let onRemove: (UUID) -> Void

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(attachments) { item in
                    ZStack(alignment: .topTrailing) {
                        VStack(spacing: 3) {
                            Group {
                                if let img = NSImage(data: item.input.data) {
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
                            .frame(width: 60, height: 60)
                            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(Theme.separator))

                            Text("\(item.width)×\(item.height)")
                                .font(.system(size: 9.5, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                        Button { onRemove(item.id) } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 14))
                                .symbolRenderingMode(.palette)
                                .foregroundStyle(.white, Color.black.opacity(0.75))
                        }
                        .buttonStyle(.plain)
                        .offset(x: 5, y: -5)
                        .help("Remove \(item.displayName)")
                    }
                    .padding(.top, 5)
                    .padding(.trailing, 4)
                }
            }
        }
    }
}
