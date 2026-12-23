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
            Text("Choose a model to start. Downloads continue when you click Done. If you quit Chatporteur, reopen this window to resume.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            ForEach(ChatModel.allCases, id: \.self) { model in
                ModelDownloadCard(model: model)
            }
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
    private var downloads: ModelDownloads { state.downloads }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                TabbyView(model: model, placement: .avatar)
                Text("\(model.name) · \(model.parameters)").font(.headline)
                Spacer()
                Text(model == .nano ? "Recommended" : "Experimental")
                    .font(.caption.weight(.medium)).foregroundStyle(Theme.accentText)
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(Theme.selection, in: Capsule())
            }
            Text(model == .nano
                 ? (state.nanoFitsResident ? "Runs in unified memory." : "Runs via SSD expert streaming on this Mac. Full expert packing needs about 26.25 GiB in addition to the checkpoint.")
                 : "Automatically packs experts for streaming from SSD.")
            Text("\(model.installedGiB) GiB checkpoint · Allow \(model.requiredGiB(systemMemoryGiB: state.systemMemoryGiB)) GiB free")
                .font(.callout).foregroundStyle(.secondary)
            if let guidance = state.memoryGuidance(for: model) {
                Label(guidance.message, systemImage: guidance.isWarning ? "exclamationmark.triangle" : "info.circle")
                    .font(.callout)
                    .foregroundStyle(guidance.isWarning ? Color.orange : Color.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let error = downloads.errors[model] {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.red).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if downloads.active == model, let status = downloads.progress {
                ProgressView(value: status.fraction)
                HStack {
                    Text(status.message).lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Text(String(format: "%.2f / %.2f GiB", Double(status.received) / 1073741824,
                                Double(status.total) / 1073741824)).monospacedDigit()
                }
                .font(.caption)
            }
            HStack {
                Link("Hugging Face ↗", destination: model.repository)
                Link("License ↗", destination: model.repository.appending(path: "blob/main/LICENSE.md"))
                Spacer()
                actions
            }
            .font(.callout)
        }
        .padding(16)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.separator))
        .confirmationDialog("Discard the incomplete \(model.label) download?", isPresented: $confirmDiscard, titleVisibility: .visible) {
            Button("Discard Download", role: .destructive) { downloads.discardPartial(model) }
        }
    }

    @ViewBuilder private var actions: some View {
        if downloads.active == model {
            if downloads.progress == nil { ProgressView().controlSize(.small) }
            Button(downloads.pausing ? "Pausing…" : "Pause") { downloads.pause() }.disabled(downloads.pausing)
        } else if downloads.installedURL(model) != nil {
            Label("Ready", systemImage: "checkmark.circle.fill").foregroundStyle(.green)
            Button("Load Model") { state.loadDownloadedModel(model) }
                .buttonStyle(.borderedProminent).disabled(!state.canSwitchModels)
        } else {
            let partial = downloads.resumable.contains(model)
            if partial {
                Button("Discard…") { confirmDiscard = true }
            }
            Button(partial ? "Resume" : (model == .nano ? "Download" : "Download & Prepare")) {
                downloads.start(model)
            }
            .buttonStyle(.borderedProminent)
            .disabled(downloads.active != nil)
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
                    ProgressView(value: status.fraction)
                    HStack {
                        Text(status.message).lineLimit(1).truncationMode(.middle)
                        Spacer()
                        Text(String(format: "%.2f / %.2f GiB", Double(status.received) / 1073741824,
                                    Double(status.total) / 1073741824)).monospacedDigit()
                    }
                    .font(.caption)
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
