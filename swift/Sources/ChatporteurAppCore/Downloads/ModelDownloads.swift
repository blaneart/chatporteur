import Foundation
import Observation

@MainActor @Observable
public final class ModelDownloads {
    public var isPresented = false {
        didSet { if isPresented && !oldValue { refresh() } }
    }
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

    func isManagedFolder(_ path: String, for model: ChatModel) -> Bool {
        !path.isEmpty && URL(fileURLWithPath: path).standardizedFileURL.path == installer(model).destination.standardizedFileURL.path
    }

    /// Views use these snapshots so progress updates never reparse checkpoint indexes or manifests.
    public private(set) var installed: [ChatModel: URL] = [:]
    public private(set) var incomplete: [ChatModel: String] = [:]

    /// Recheck before adopting or loading a folder. Files may have changed since the sheet opened.
    @discardableResult
    public func installedURL(_ model: ChatModel) -> URL? {
        let item = installer(model)
        let exists = FileManager.default.fileExists(atPath: item.destination.path)
        let url = exists && item.installed ? item.destination : nil
        let issue = exists && url == nil ? item.incompleteMessage : nil
        if installed[model] != url { installed[model] = url }
        if incomplete[model] != issue {
            incomplete[model] = issue
            errors[model] = nil
        }
        return url
    }

    public private(set) var resumable: Set<ChatModel> = []
    public func refresh() {
        for model in ChatModel.allCases { installedURL(model) }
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
