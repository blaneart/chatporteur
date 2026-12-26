import AppKit
import ChatporteurAppCore
import SwiftUI

/// The three steps to a first chat, on the welcome screen until a model is loaded.
struct SetupGuide: View {
    @Environment(AppState.self) private var state
    let stage: SetupStage

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            step(1, "Download a model", done: isDownloaded, current: !isDownloaded) { downloadStep }
            step(2, "Load it", done: false, current: isDownloaded) { loadStep }
            step(3, "Start chatting", done: false, current: false) {
                Text("Everything runs on this Mac. After the download you don't need the internet or an account.")
            }
            Divider()
            HStack(spacing: 4) {
                Text("Already have the model files?")
                Button("Choose their folder…") { chooseFolder() }.buttonStyle(.link)
            }
            .font(.system(size: 11.5)).foregroundStyle(.secondary)
        }
        .padding(18)
        .frame(width: 430, alignment: .leading)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.separator))
        .tint(Theme.ember)
    }

    private func chooseFolder() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.message = "Choose the folder with the \(state.selectedModel.label) model files."
        guard panel.runModal() == .OK, let url = panel.url else { return }
        state.modelPath = url.path
        state.isInspectorVisible = true
    }

    private var isDownloaded: Bool { if case .downloaded = stage { true } else { false } }

    @ViewBuilder private var downloadStep: some View {
        switch stage {
        case .chooseModel:
            Text("Start with **Nano**: \(ChatModel.nano.downloadGiB) GiB, \(ChatModel.nano.downloadTime). You only do this once.")
            if let guidance = state.memoryGuidance(for: .nano) {
                Text(guidance.message).foregroundStyle(.orange)
            }
            openDownloads("Download a Model…", prominent: true)
        case .downloading(let model):
            if let progress = state.downloads.progress {
                ProgressView(value: progress.fraction)
                Text("\(model.label): \(Int(progress.fraction * 100))% of \(state.downloads.checkpoint(for: model).downloadGiB) GiB. You can keep using your Mac.")
                    .monospacedDigit()
            } else {
                Text("Starting the \(model.label) download…")
            }
            openDownloads("Show Download…")
        case .paused(let model):
            Text("The \(model.label) download is paused. It continues where it stopped.")
            openDownloads("Resume Download…", prominent: true)
        case .failed(let model, let error):
            Text("The \(model.label) download stopped: \(error)").foregroundStyle(.red).textSelection(.enabled)
            openDownloads("Open Downloads…", prominent: true)
        case .downloaded(let model):
            Text("\(model.label) is on this Mac.")
        }
    }

    @ViewBuilder private var loadStep: some View {
        if case .downloaded(let model) = stage {
            if model == state.selectedModel, !state.needsModelFolder, state.useNVMeStreaming {
                if let why = state.nvmeLoadBlocker {
                    if state.isPacking {
                        Text(why)
                    } else {
                        Text("One more step: click **Pack Experts** in the inspector. You can load the model when that is done.")
                    }
                    if !state.isInspectorVisible {
                        Button("Show Inspector") { state.isInspectorVisible = true }.controlSize(.large)
                    }
                } else {
                    Text("This takes up to a minute. Memory settings are in the inspector.")
                    loadButton("Load \(model.label)", model)
                }
            } else if model == .nano && !state.nanoFitsResident {
                Text("This Mac needs one more step. Click **Set Up Nano**, then **Pack Experts** in the inspector, and load the model when that is done.")
                loadButton("Set Up Nano", model)
            } else {
                Text("This takes up to a minute. If memory is tight, close other large apps first, or turn on SSD streaming in the inspector.")
                loadButton("Load \(model.label)", model)
            }
        } else {
            Text("Puts the model in memory. The button appears here when the download is done.")
        }
    }

    private func loadButton(_ title: String, _ model: ChatModel) -> some View {
        Button(title) { state.loadDownloadedModel(model) }
            .buttonStyle(.borderedProminent).controlSize(.large).disabled(!state.canSwitchModels)
    }

    @ViewBuilder private func openDownloads(_ title: String, prominent: Bool = false) -> some View {
        let button = Button(title) { state.downloads.isPresented = true }
        if prominent { button.buttonStyle(.borderedProminent).controlSize(.large) } else { button }
    }

    private func step(_ number: Int, _ title: String, done: Bool, current: Bool,
                      @ViewBuilder content: () -> some View) -> some View {
        HStack(alignment: .top, spacing: 12) {
            Group {
                if done { Image(systemName: "checkmark").accessibilityLabel("Done") } else { Text("\(number)") }
            }
            .font(.system(size: 12, weight: .bold))
            .foregroundStyle(done || current ? Color.white : Theme.accentText)
            .frame(width: 24, height: 24)
            .background(Circle().fill(done ? Color.green : current ? Theme.ember : Theme.selection))
            VStack(alignment: .leading, spacing: 7) {
                Text(title).font(.system(size: 13.5, weight: .semibold))
                    .frame(minHeight: 24)
                VStack(alignment: .leading, spacing: 7) { content() }
                    .font(.system(size: 12.5))
                    .foregroundStyle(current ? Theme.ink : .secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
        }
    }
}
