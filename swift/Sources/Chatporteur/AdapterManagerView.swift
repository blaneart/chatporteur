import AppKit
import ChatporteurAppCore
import SwiftUI

/// Choose the artwork independently of the adapter's name.
private struct CostumeChipStrip: View {
    let model: ChatModel
    @Binding var selection: TabbyCostume

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(TabbyCostume.allCases) { costume in
                    let active = selection == costume
                    Button {
                        selection = costume
                    } label: {
                        VStack(spacing: 2) {
                            TabbyView(model: model, placement: .picker, costume: costume.sprite)
                            Text(costume.label)
                                .font(.system(size: 9.5, weight: active ? .bold : .medium))
                                .foregroundStyle(active ? Theme.accentText : .secondary)
                                .lineLimit(1)
                        }
                        .padding(.horizontal, 6)
                        .padding(.vertical, 5)
                        .background(RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .fill(active ? Theme.selection : Theme.rail))
                        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous)
                            .strokeBorder(active ? Theme.ember : Theme.separator, lineWidth: active ? 1.5 : 1))
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help(costume.label)
                }
            }
            .padding(.vertical, 2)
        }
    }
}

struct AdapterManagerView: View {
    @Environment(AppState.self) private var state
    @State private var filter: ChatModel?
    @State private var showCustomPanel = false
    @State private var customRepo = ""
    @State private var customName = ""
    @State private var customCostume: TabbyCostume = .hardhat
    @State private var customError: String?

    private var adapters: AdapterDownloads { state.adapters }

    private var filteredAdapters: [LoRAAdapterDescriptor] {
        filter.map { adapters.adapters(for: $0) } ?? adapters.allAdapters
    }

    private var targetModelForCustom: ChatModel { filter ?? state.selectedModel }

    private let columns = [
        GridItem(.adaptive(minimum: 194, maximum: 280), spacing: 16),
    ]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                header

                if showCustomPanel {
                    customPanel
                        .transition(.move(edge: .top).combined(with: .opacity))
                }

                LazyVGrid(columns: columns, spacing: 16) {
                    ForEach(filteredAdapters) { adapter in
                        AdapterCard(adapter: adapter)
                    }
                }

                footer
            }
            .frame(maxWidth: 880, alignment: .leading)
            .padding(.horizontal, 24)
            .padding(.vertical, 20)
            .frame(maxWidth: .infinity)
        }
        .scrollIndicators(.automatic)
        .onAppear {
            filter = state.selectedModel
            adapters.refresh()
        }
        .task { await adapters.compareWithPins() }
        .onExitCommand { state.showChat() }
        .animation(.easeInOut(duration: 0.18), value: showCustomPanel)
    }

    private var header: some View {
        HStack(spacing: 7) {
            Text("LoRA Adapters")
                .font(.system(size: 20, weight: .semibold))
                .tracking(-0.4)
                .fixedSize()
            InfoButton(.adapters)
            Spacer(minLength: 0)
            Picker("Model", selection: $filter) {
                ForEach(ChatModel.allCases, id: \.self) { model in
                    Text(model.label).tag(Optional(model))
                }
                Text("All").tag(ChatModel?.none)
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize()

            Button {
                customError = nil
                showCustomPanel.toggle()
            } label: {
                Label(showCustomPanel ? "Close" : "Add", systemImage: showCustomPanel ? "xmark" : "plus")
            }
            .help("Add a PEFT, NeMo or MLX adapter from Hugging Face or a local folder")
        }
    }

    private var customPanel: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Add an adapter for \(targetModelForCustom.label)")
                .font(.system(size: 13, weight: .semibold))

            Text("Anyone can publish an adapter. Before you add one, check on its Hugging Face page who made it, what it was trained for and its license.")
                .font(.system(size: 11.5)).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            HStack(spacing: 8) {
                TextField("Hugging Face owner/repo", text: $customRepo)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12, design: .monospaced))
                TextField("Name (optional)", text: $customName)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 12))
                    .frame(width: 160)
            }

            VStack(alignment: .leading, spacing: 4) {
                Text("Tabby appearance").font(.system(size: 11, weight: .medium)).foregroundStyle(.secondary)
                CostumeChipStrip(model: targetModelForCustom, selection: $customCostume)
            }

            HStack(spacing: 8) {
                if let err = customError {
                    Label(err, systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.red).lineLimit(2)
                }
                Spacer()
                Button("Import Local Folder…") {
                    importLocalFolder()
                }
                .controlSize(.small)
                Button("Download") {
                    downloadCustom()
                }
                .controlSize(.small)
                .buttonStyle(.borderedProminent)
                .tint(Theme.ember)
                .disabled(customRepo.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || adapters.activeDownloadID != nil)
            }
        }
        .padding(14)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(Theme.separator))
    }

    private var footer: some View {
        HStack {
            Image(systemName: "folder")
            Text(adapters.root.path.replacingOccurrences(of: NSHomeDirectory(), with: "~"))
                .lineLimit(1).truncationMode(.middle).textSelection(.enabled)
            Spacer()
            if adapters.canCheckForUpdates {
                updateStatus
                Button("Check for Updates") { Task { await adapters.checkForUpdates() } }
                    .buttonStyle(.link)
                    .disabled(adapters.updateCheck == .running)
                    .help("Ask Hugging Face for newer versions of the adapters you added")
            }
            Button("Show Adapters Folder") {
                do {
                    try FileManager.default.createDirectory(at: adapters.root, withIntermediateDirectories: true)
                    NSWorkspace.shared.open(adapters.root)
                } catch { NSApp.presentError(error) }
            }
            .buttonStyle(.link)
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .padding(.top, 4)
    }

    @ViewBuilder private var updateStatus: some View {
        switch adapters.updateCheck {
        case .none: EmptyView()
        case .running: ProgressView().controlSize(.mini)
        case .done:
            let count = adapters.updates.count
            Text(count == 0 ? "Up to date" : count == 1 ? "1 update" : "\(count) updates").fixedSize()
        case .failed(let message):
            Label(message, systemImage: "exclamationmark.triangle")
                .foregroundStyle(.red).lineLimit(1).help(message)
        }
    }

    private func downloadCustom() {
        customError = nil
        do {
            try adapters.addCustomHuggingFace(repoID: customRepo, model: targetModelForCustom,
                                               name: customName, costume: customCostume)
            customRepo = ""
            customName = ""
            showCustomPanel = false
        } catch {
            customError = error.localizedDescription
        }
    }

    private func importLocalFolder() {
        customError = nil
        let panel = NSOpenPanel()
        panel.title = "Import Local LoRA Folder"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Import"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try adapters.importLocalFolder(url, model: targetModelForCustom, name: customName, costume: customCostume)
            customRepo = ""
            customName = ""
            showCustomPanel = false
        } catch {
            customError = error.localizedDescription
        }
    }
}

private struct AdapterCard: View {
    @Environment(AppState.self) private var state
    let adapter: LoRAAdapterDescriptor
    @State private var hovering = false

    private var downloads: AdapterDownloads { state.adapters }
    private var installed: Bool { downloads.installedIDs.contains(adapter.id) }
    private var equipped: Bool { state.activeAdapter?.id == adapter.id }
    private var downloading: Bool { downloads.activeDownloadID == adapter.id }
    private var error: String? { downloads.errors[adapter.id] }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            portrait

            // Reserve the same space for two-line names and every transfer state.
            VStack(alignment: .leading, spacing: 4) {
                Text(adapter.name)
                    .font(.system(size: 14, weight: .semibold))
                    .lineLimit(2)
                    .help(adapter.name)
                details
                    .font(.system(size: 11.5))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .frame(height: 68, alignment: .topLeading)

            action
                .controlSize(.regular)
                .frame(height: 26)
        }
        .padding(12)
        .background(Theme.surface, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(equipped ? Theme.ember : Theme.separator, lineWidth: equipped ? 2 : 1)
        }
        .onHover { hovering = $0 }
    }

    private var portrait: some View {
        VStack(spacing: 0) {
            HStack(spacing: 4) {
                if equipped {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(Theme.accentText)
                    Text("Equipped")
                } else {
                    if adapter.isFeatured {
                        Image(systemName: "star.fill").foregroundStyle(Theme.accentText).help("Featured")
                    }
                    Text(adapter.model.label)
                    Text("·")
                    Text(adapter.sizeLabel)
                }
                Spacer(minLength: 0)
                cardMenu
            }
            .font(.system(size: 11, weight: .medium))
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .padding(.horizontal, 9)
            .frame(height: 28)

            TabbyView(model: adapter.model, placement: .gallery,
                      thinking: hovering || equipped, costume: adapter.costume.sprite)
                .background(alignment: .bottom) {
                    Ellipse().fill(Color.black.opacity(0.09)).frame(width: 94, height: 12)
                }
                .offset(y: -9)
        }
        .frame(maxWidth: .infinity)
        .frame(height: 160)
        .background(equipped ? Theme.selection : Theme.rail, in: RoundedRectangle(cornerRadius: 9))
    }

    @ViewBuilder private var details: some View {
        @Bindable var state = state
        if downloading, let progress = downloads.progress {
            VStack(alignment: .leading, spacing: 4) {
                if progress.total > 1 {
                    Text(String(format: "%.1f / %.1f MB", Double(progress.received) / 1e6, Double(progress.total) / 1e6))
                        .monospacedDigit()
                } else if progress.received > 0 && progress.total == 0 {
                    Text(String(format: "%.1f MB", Double(progress.received) / 1e6)).monospacedDigit()
                } else {
                    Text(progress.message)
                }
                if progress.total > 0 {
                    GeometryReader { proxy in
                        Capsule().fill(Theme.soft)
                            .overlay(alignment: .leading) {
                                Capsule().fill(Theme.ember).frame(width: proxy.size.width * min(1, progress.fraction))
                            }
                    }
                    .frame(height: 5)
                    .accessibilityElement()
                    .accessibilityLabel("Download progress")
                    .accessibilityValue(progress.fraction.formatted(.percent))
                } else {
                    ProgressView().progressViewStyle(.linear).controlSize(.small)
                }
            }
        } else if equipped {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text("Strength")
                    Slider(value: $state.adapterScale, in: 0...1.5, step: 0.05)
                        .accessibilityLabel("Adapter strength")
                        .help("1× uses the adapter’s trained strength. 0× turns its effect off.")
                        .controlSize(.small)
                        .disabled(!state.canSwitchModels)
                    Text("\(Format.num(state.adapterScale, 2))×").monospacedDigit()
                }
                if let error { errorLabel(error).lineLimit(1) }   // an update that failed
            }
        } else if let error {
            errorLabel(error)
        } else if adapter.localPath != nil && !installed {
            Text("Local folder unavailable")
        } else {
            Text(adapter.tagline).help(adapter.tagline)
        }
    }

    private func errorLabel(_ error: String) -> some View {
        Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.red).help(error)
    }

    /// Next to Equip or Unequip, which keeps the rest of the width.
    @ViewBuilder private var updateButton: some View {
        if downloads.updates.contains(adapter.id) {
            Button("Update") { state.updateAdapter(adapter) }
                .fixedSize()
                .disabled(downloads.activeDownloadID != nil || state.isApplyingAdapter)
                .help("Replace your copy with the newer version")
        }
    }

    @ViewBuilder private var action: some View {
        if downloading {
            Button { downloads.cancelDownload() } label: {
                Text("Cancel").frame(maxWidth: .infinity)
            }
        } else if equipped {
            HStack(spacing: 8) {
                updateButton
                Button { state.selectAdapter(nil) } label: {
                    Text(state.isApplyingAdapter ? "Equipping…" : "Unequip").frame(maxWidth: .infinity)
                }
                .disabled(!state.canSwitchModels)
            }
        } else if installed {
            let switchModel = adapter.model != state.selectedModel
            HStack(spacing: 8) {
                updateButton
                Button {
                    if switchModel { state.selectModel(adapter.model) }
                    state.selectAdapter(adapter)
                } label: {
                    Text(switchModel ? "Switch & Equip" : "Equip")
                        .lineLimit(1).minimumScaleFactor(0.8)
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .tint(Theme.ember)
                .disabled(!state.canSwitchModels)
            }
        } else if adapter.localPath != nil {
            Button { downloads.refresh() } label: {
                Text("Check Again").frame(maxWidth: .infinity)
            }
        } else {
            Button { downloads.download(adapter) } label: {
                Label(error == nil ? "Download" : "Retry Download", systemImage: "arrow.down.circle")
                    .frame(maxWidth: .infinity)
            }
            .disabled(downloads.activeDownloadID != nil)
        }
    }

    private var cardMenu: some View {
        Menu {
            if let url = adapter.repositoryURL {
                Link("Open on Hugging Face", destination: url)
            }
            if !adapter.isBuiltIn {
                Menu("Tabby Appearance") {
                    ForEach(TabbyCostume.allCases) { costume in
                        Button {
                            downloads.setCostume(costume, for: adapter.id)
                        } label: {
                            Label(costume.label, systemImage: costume == adapter.costume ? "checkmark" : costume.symbol)
                        }
                    }
                }
            }
            if installed || !adapter.isBuiltIn {
                Divider()
                Button(adapter.localPath != nil || !installed ? "Remove Adapter" : "Delete Download",
                       role: .destructive) {
                    state.deleteAdapter(adapter)
                }
                .disabled(downloading || state.isApplyingAdapter || (equipped && !state.canSwitchModels))
            }
        } label: {
            Image(systemName: "ellipsis.circle")
                .font(.system(size: 14))
                .foregroundStyle(.secondary)
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityLabel("Options for \(adapter.name)")
    }
}
