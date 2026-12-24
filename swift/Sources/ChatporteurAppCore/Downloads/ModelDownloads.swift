import Foundation
import Observation

@MainActor @Observable
public final class ModelDownloads {
    public var isPresented = false
    public private(set) var active: ChatModel?
    public private(set) var progress: DownloadProgress?
    public private(set) var errors: [ChatModel: String] = [:]
    public private(set) var pausing = false
    public let root: URL
    /// Called when a download has finished and its files are in place.
    @ObservationIgnored var onInstalled: ((ChatModel) -> Void)?
    private var task: Task<Void, Never>?

    init(root: URL = AppStoragePaths.root.appendingPathComponent("Models")) {
        self.root = root
        refresh()
    }

    private func installer(_ model: ChatModel) -> CheckpointInstaller {
        CheckpointInstaller(model: model, root: root)
    }

    public func installedURL(_ model: ChatModel) -> URL? {
        let item = installer(model)
        return item.installed ? item.destination : nil
    }

    public private(set) var resumable: Set<ChatModel> = []
    private func refresh() {
        resumable = Set(ChatModel.allCases.filter { installer($0).hasPartial })
    }

    public func start(_ model: ChatModel) {
        guard active == nil else { return }
        errors[model] = nil
        active = model
        progress = nil
        let item = installer(model)
        task = Task {
            defer {
                refresh()
                active = nil
                pausing = false
                task = nil
                progress = nil
            }
            do {
                try await item.install(files: model.files) { update in
                    Task { @MainActor in
                        guard self.active == model else { return }
                        self.progress = update
                    }
                }
                onInstalled?(model)
            } catch {
                if !Task.isCancelled {
                    errors[model] = (error as? LocalizedError)?.errorDescription
                        ?? (error as NSError).localizedDescription
                }
            }
        }
    }

    public func pause() {
        guard let task else { return }
        pausing = true
        task.cancel()
    }

    public func discardPartial(_ model: ChatModel) {
        let item = installer(model)
        guard active != model, item.hasPartial else { return }
        do {
            try FileManager.default.removeItem(at: item.stage)
            refresh()
            errors[model] = nil
        } catch { errors[model] = error.localizedDescription }
    }
}
