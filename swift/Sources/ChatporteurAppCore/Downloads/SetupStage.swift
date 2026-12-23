import Foundation

/// Where a new user is on the way to a first chat. The welcome screen shows it while no model folder is set.
public enum SetupStage: Equatable, Sendable {
    case chooseModel
    case downloading(ChatModel)
    case paused(ChatModel)
    case failed(ChatModel, String)
    /// Installed, but nobody clicked Load Model yet.
    case downloaded(ChatModel)
}

extension AppState {
    /// Nil once a model folder is set: from then on the welcome screen shows the model's own status.
    public var setupStage: SetupStage? {
        guard needsModelFolder, !nativeDemoMode else { return nil }
        if let model = downloads.active { return .downloading(model) }
        if let model = ChatModel.allCases.first(where: { downloads.installedURL($0) != nil }) { return .downloaded(model) }
        for model in ChatModel.allCases {
            if let error = downloads.errors[model] { return .failed(model, error) }
        }
        if let model = ChatModel.allCases.first(where: downloads.resumable.contains) { return .paused(model) }
        return .chooseModel
    }
}

extension ChatModel {
    /// Everything the app fetches for this model.
    var downloadBytes: Int { files.reduce(0) { $0 + $1.size } }

    public var downloadGiB: Int { Int((Double(downloadBytes) / Double(1 << 30)).rounded()) }

    /// A rough idea of the wait, for a connection whose speed people can compare with their own.
    public var downloadTime: String {
        let hours = Double(downloadBytes) * 8 / 100e6 / 3600
        return hours < 1.25 ? "about 1 hour at 100 Mbit/s" : String(format: "about %.1f hours at 100 Mbit/s", hours)
    }
}

extension ModelDownloads {
    /// Free space on the disk that holds the models, or nil if macOS doesn't say.
    public var freeGiB: Int? {
        // The folder doesn't exist before the first download, so ask about the closest one that does.
        var folder = root
        while !FileManager.default.fileExists(atPath: folder.path), folder.path != "/" { folder.deleteLastPathComponent() }
        folder.removeAllCachedResourceValues()
        return try? folder.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity.map { $0 >> 30 }
    }
}
