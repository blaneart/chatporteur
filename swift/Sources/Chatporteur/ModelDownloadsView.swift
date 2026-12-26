import AppKit
import ChatporteurAppCore
import SwiftUI

struct ModelDownloadsView: View {
    @Environment(AppState.self) private var state
    @Environment(\.dismiss) private var dismiss
    private var downloads: ModelDownloads { state.downloads }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                Text("Download Models").font(.title2.bold())
                Spacer()
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    VStack(alignment: .leading, spacing: 5) {
                        Text("**1.** Click **Download** next to a model. If you aren't sure, take Nano.")
                        Text("**2.** When it says **Ready**, click **Load Model**.")
                        Text("**3.** Type a message. Models run on this Mac, so chatting works offline.")
                    }
                    .fixedSize(horizontal: false, vertical: true)
                    Text("You can close this window while a model downloads. If you quit Chatporteur or lose the connection, come back here and click Resume.")
                        .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    ForEach(ChatModel.allCases, id: \.self) { model in
                        ModelDownloadCard(model: model)
                    }
                    Text("Optional").font(.headline)
                    FlashVisionDownloadCard()
                    VoxtralDownloadCard()
                    HStack {
                        Image(systemName: "folder")
                        Text(downloads.root.path.replacingOccurrences(of: NSHomeDirectory(), with: "~"))
                            .lineLimit(1).truncationMode(.middle).textSelection(.enabled)
                        Spacer()
                        Button("Show in Finder") {
                            do {
                                try FileManager.default.createDirectory(at: downloads.root, withIntermediateDirectories: true)
                                NSWorkspace.shared.open(downloads.root)
                            } catch { NSApp.presentError(error) }
                        }
                    }
                    .font(.caption).foregroundStyle(.secondary)
                    Text("Already have weights? Use Browse in the inspector to select a local folder.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                .padding(.horizontal, 24)
            }
            .padding(.horizontal, -24)
            // All of it if the screen has room, otherwise it scrolls.
            .frame(idealHeight: min(740, (NSScreen.main?.visibleFrame.height ?? 900) - 200))
        }
        .padding(24)
        .frame(width: 560)
        .background(Theme.paper)
        .tint(Theme.ember)
    }
}

private struct ModelDownloadCard: View {
    @Environment(AppState.self) private var state
    let model: ChatModel
    @State private var confirmDiscard = false
    /// Read when the window opens and when a download starts or stops.
    @State private var free: Int?
    private var downloads: ModelDownloads { state.downloads }
    private var checkpoint: Checkpoint { downloads.checkpoint(for: model) }
    private var needed: Int { checkpoint.requiredGiB(systemMemoryGiB: state.systemMemoryGiB) }

    private var summary: String {
        switch checkpoint {
        case .nanoOriginal: "Nano as Mistral published it: 4-bit experts, everything else in 16 bits. It reads experts from the SSD, so replies are about four times slower, and a long message can take minutes to read."
        case .nano: "The one to start with. Good for everyday questions, writing, code and images."
        case .flash: "Much larger and much slower. It reads parts of itself from the SSD while it answers."
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                TabbyView(model: model, placement: .avatar)
                Text("\(model.name) · \(model.parameters)").font(.headline)
                Spacer()
                Text(checkpoint == .nano ? "Recommended" : "Experimental")
                    .font(.caption.weight(.medium)).foregroundStyle(Theme.accentText)
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(Theme.selection, in: Capsule())
            }
            Text(summary).fixedSize(horizontal: false, vertical: true)
            if model == .nano {
                Toggle("Original weights", isOn: Binding { downloads.offersOriginalNano } set: { downloads.offerOriginalNano($0) })
                    .toggleStyle(.switch).controlSize(.small)
                    .disabled(downloads.active == .nano)
            }
            if downloads.installed[model] == nil {
                Text("\(checkpoint.downloadGiB) GiB to download, \(checkpoint.downloadTime)\nNeeds \(needed) GiB free\(free.map { ". This Mac has \($0) GiB" } ?? "").")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if let free, free < needed, downloads.active != model, !downloads.resumable.contains(model) {
                    Label("Free \(needed - free) more GiB before you download \(model.label).", systemImage: "externaldrive.badge.exclamationmark")
                        .font(.callout).foregroundStyle(.orange)
                }
            } else {
                Text("\(checkpoint.installedGiB) GiB on disk").font(.callout).foregroundStyle(.secondary)
            }
            if let guidance = state.memoryGuidance(for: model) {
                Label(guidance.message, systemImage: guidance.isWarning ? "exclamationmark.triangle" : "info.circle")
                    .font(.callout)
                    .foregroundStyle(guidance.isWarning ? Color.orange : Color.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let error = downloads.incomplete[model] ?? downloads.errors[model] {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.red).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if downloads.active == model, let status = downloads.progress {
                DownloadStatus(status: status)
            }
            HStack {
                Link("Hugging Face ↗", destination: checkpoint.repository)
                Link("License ↗", destination: checkpoint.repository.appending(path: "blob/main/LICENSE.md"))
                Spacer()
                actions
            }
            .font(.callout)
        }
        .padding(16)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.separator))
        .onAppear { free = downloads.freeGiB }
        .onChange(of: downloads.active) { free = downloads.freeGiB }
        .confirmationDialog("Discard the incomplete \(model.label) download?", isPresented: $confirmDiscard, titleVisibility: .visible) {
            Button("Discard Download", role: .destructive) { downloads.discardPartial(model) }
        }
    }

    @ViewBuilder private var actions: some View {
        if downloads.active == model {
            if downloads.progress == nil { ProgressView().controlSize(.small) }
            Button(downloads.pausing ? "Pausing…" : "Pause") { downloads.pause() }.disabled(downloads.pausing)
        } else if downloads.installed[model] != nil {
            Label("Ready", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
            Button("Load Model") { state.loadDownloadedModel(model) }
                .buttonStyle(.borderedProminent).disabled(!state.canSwitchModels)
        } else if downloads.incomplete[model] != nil {
            Button("Check Again") {
                downloads.refresh()
                state.flashVision.refresh()
                free = downloads.freeGiB
            }
        } else {
            let partial = downloads.resumable.contains(model)
            if partial {
                Button("Discard…") { confirmDiscard = true }
            }
            Button(partial ? "Resume" : (checkpoint == .nano ? "Download" : "Download & Prepare")) {
                downloads.start(model)
            }
            .buttonStyle(.borderedProminent)
            .disabled(downloads.active != nil)
        }
    }
}

private struct DownloadStatus: View {
    let status: DownloadProgress

    var body: some View {
        ProgressView(value: status.fraction)
        HStack {
            Text(status.message).lineLimit(1).truncationMode(.middle)
            Spacer()
            Text(String(format: "%.2f / %.2f GiB", Double(status.received) / 1073741824,
                        Double(status.total) / 1073741824)).monospacedDigit()
        }
        .font(.caption)
    }
}

/// Mistral's image encoder for Flash. Nano comes with its own.
private struct FlashVisionDownloadCard: View {
    @Environment(AppState.self) private var state
    @State private var confirmDiscard = false
    private var vision: FlashVisionDownload { state.flashVision }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Image(systemName: "photo").font(.system(size: 17)).frame(width: 24)
                Text("Images for Flash").font(.headline)
            }
            Text("Lets Flash read images. Nano already can.").fixedSize(horizontal: false, vertical: true)
            Text(details).font(.callout).foregroundStyle(.secondary)
            if let error = vision.error {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.red).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let status = vision.progress { DownloadStatus(status: status) }
            HStack {
                Link("Hugging Face ↗", destination: FlashVisionDownload.repository)
                Spacer()
                actions
            }
            .font(.callout)
        }
        .padding(16)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.separator))
        .onAppear { vision.refresh() }
        .confirmationDialog("Discard the incomplete download?", isPresented: $confirmDiscard, titleVisibility: .visible) {
            Button("Discard Download", role: .destructive) { vision.discardPartial() }
        }
    }

    private var details: String {
        if vision.isInstalled { return "\(FlashVisionDownload.downloadGiB) GiB installed" }
        let size = "\(FlashVisionDownload.downloadGiB) GiB download · Allow \(FlashVisionDownload.requiredGiB) GiB free"
        return vision.hasFlash ? size : "\(size) · Download or select Flash first"
    }

    @ViewBuilder private var actions: some View {
        if vision.isActive {
            if vision.progress == nil { ProgressView().controlSize(.small) }
            Button(vision.isPausing ? "Pausing…" : "Pause") { vision.pause() }.disabled(vision.isPausing)
        } else if vision.isInstalled {
            Label("Ready", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
            if state.needsReloadForVision {
                Button("Reload Flash") { state.load() }.buttonStyle(.borderedProminent)
            }
        } else {
            if vision.canResume { Button("Discard…") { confirmDiscard = true } }
            Button(vision.canResume ? "Resume" : "Download") { vision.start() }
                .buttonStyle(.borderedProminent).disabled(!vision.hasFlash)
        }
    }
}

/// Voxtral is off until the user turns it on. Turning it on offers the download and never starts it.
private struct VoxtralDownloadCard: View {
    @Environment(AppState.self) private var state
    @State private var confirmDiscard = false
    @State private var confirmRemove = false
    private var voxtral: VoxtralDownload { state.voxtral }

    var body: some View {
        @Bindable var state = state
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Image(systemName: "mic").font(.system(size: 17)).frame(width: 24)
                Text("Voxtral Mini · 4B").font(.headline)
                InfoButton(.dictation)
                Spacer()
                Toggle("Dictation", isOn: $state.dictationEnabled).toggleStyle(.switch).controlSize(.small)
            }
            Text("Adds a microphone to the message box and types what you say, on this Mac, in 13 languages.")
                .fixedSize(horizontal: false, vertical: true)
            if state.dictationEnabled || voxtral.isInstalled || voxtral.canResume {
                Text(voxtral.isInstalled ? "\(VoxtralDownload.installedGiB) GiB installed"
                     : "\(VoxtralDownload.downloadGB) GB download · \(VoxtralDownload.installedGiB) GiB installed · Allow \(VoxtralDownload.requiredGiB) GiB free")
                    .font(.callout).foregroundStyle(.secondary)
                if let error = voxtral.error {
                    Label(error, systemImage: "exclamationmark.triangle")
                        .font(.callout).foregroundStyle(.red).textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let status = voxtral.progress {
                    DownloadStatus(status: status)
                }
                HStack {
                    Link("Hugging Face ↗", destination: VoxtralDownload.repository)
                    Spacer()
                    actions
                }
                .font(.callout)
            }
        }
        .padding(16)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.separator))
        .confirmationDialog("Discard the incomplete Voxtral download?", isPresented: $confirmDiscard, titleVisibility: .visible) {
            Button("Discard Download", role: .destructive) { voxtral.discardPartial() }
        }
        .confirmationDialog("Remove Voxtral's files?", isPresented: $confirmRemove, titleVisibility: .visible) {
            Button("Remove \(VoxtralDownload.installedGiB) GiB", role: .destructive) { state.removeVoxtralFiles() }
        } message: {
            Text("To dictate again you would have to download \(VoxtralDownload.downloadGB) GB.")
        }
    }

    @ViewBuilder private var actions: some View {
        if voxtral.isActive {
            if voxtral.progress == nil { ProgressView().controlSize(.small) }
            Button(voxtral.isPausing ? "Pausing…" : "Pause") { voxtral.pause() }.disabled(voxtral.isPausing)
        } else if voxtral.isInstalled {
            Label("Ready", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
            Button("Remove Files…") { confirmRemove = true }
        } else {
            if voxtral.canResume { Button("Discard…") { confirmDiscard = true } }
            if state.dictationEnabled {
                Button(voxtral.canResume ? "Resume" : "Download") { voxtral.start() }.buttonStyle(.borderedProminent)
            }
        }
    }
}
