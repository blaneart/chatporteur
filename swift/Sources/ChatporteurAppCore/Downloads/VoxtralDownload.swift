import ChatporteurCore
import Foundation

/// Downloads Mistral's Voxtral Mini 4B Realtime and shrinks it for this Mac.
///
/// Everything happens in a staging folder that belongs to one revision. The finished model is moved into place at the end.
struct VoxtralInstaller: Sendable {
    static let repository = URL(string: "https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602")!
    static let revision = "8160ae27f7475eb76809dc4ac296817a05fc60e8"
    static let files = [
        ("params.json", 1343, "2ace010ebf7f0b62c60747d91c6d140e3c7238632d3e9c63d60a2bd2065ea301"),
        ("tekken.json", 14_910_348, "8434af1d39eba99f0ef46cf1450bf1a63fa941a26933a1ef5dbbf4adf0d00e44"),
        ("consolidated.safetensors", 8_859_462_744, "263f178fe752c90a2ae58f037a95ed092db8b14768b0978b8c48f66979c8345d"),
    ].map { CheckpointFile(repository, revision: revision, $0.0, $0.1, $0.2) }
    /// The download and the model made from it exist side by side for a moment.
    static let requiredGiB = 13

    let root: URL
    /// Replaced by tests.
    var fetch: @Sendable (CheckpointFile, URL, @escaping @Sendable (Int) -> Void) async throws -> Void = {
        try await CheckpointTransfer.fetch($0, to: $1, progress: $2)
    }

    private var fm: FileManager { FileManager.default }
    var destination: URL { root.appendingPathComponent("voxtral-mini-4b-realtime") }
    var stage: URL { root.appendingPathComponent(".voxtral-mini-4b-realtime-\(Self.revision).partial") }
    private var source: URL { stage.appendingPathComponent("source") }
    private var payload: URL { stage.appendingPathComponent("payload") }

    var installed: Bool { fm.fileExists(atPath: destination.appendingPathComponent("model.safetensors").path) }
    var hasPartial: Bool { fm.fileExists(atPath: stage.path) }

    func install(files: [CheckpointFile] = VoxtralInstaller.files, availableBytes: Int? = nil,
                 progress: @escaping @Sendable (DownloadProgress) -> Void) async throws {
        if installed { return }
        guard !fm.fileExists(atPath: destination.path) else {
            throw InstallError("A folder already exists at \(destination.path). Move it, then try again.")
        }
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        guard let available = try availableBytes ?? root.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity else {
            throw InstallError("Could not check free disk space.")
        }
        var saved = 0
        for file in files {
            let url = source.appendingPathComponent(file.name)
            saved += max(url.byteCount, url.appendingPathExtension("part").byteCount)
        }
        let missing = (Self.requiredGiB << 30) - saved - available
        if missing > 0 {
            throw InstallError("Free at least \(Int((Double(missing) / Double(1 << 30)).rounded(.up))) more GiB on this disk to install Voxtral.")
        }

        let total = files.reduce(0) { $0 + $1.size }
        var received = 0
        for file in files {
            let url = source.appendingPathComponent(file.name)
            if url.byteCount != file.size {
                try await fetch(file, url) { [received] n in
                    progress(.init(message: n == file.size ? "Verifying \(file.name)" : "Downloading Voxtral",
                                   received: received + n, total: total))
                }
            }
            received += file.size
        }
        try Task.checkCancellation()
        progress(.init(message: "Preparing Voxtral for this Mac", received: total, total: total))
        if fm.fileExists(atPath: payload.path) { try fm.removeItem(at: payload) }
        try VoxtralConverter.convert(from: source.path, to: payload.path)
        try fm.moveItem(at: payload, to: destination)
        try? fm.removeItem(at: stage)
    }
}

/// The state of Voxtral's installation, for the download window.
@MainActor
public final class VoxtralDownload: OptionalDownload {
    public static let downloadGB = "8.9", installedGiB = "3.0"
    public static var requiredGiB: Int { VoxtralInstaller.requiredGiB }
    public static var repository: URL { VoxtralInstaller.repository }

    private let installer: VoxtralInstaller

    public convenience init(root: URL? = nil) {
        self.init(installer: VoxtralInstaller(root: root ?? AppStoragePaths.root.appendingPathComponent("Models")))
    }
    init(installer: VoxtralInstaller) {
        self.installer = installer
        super.init()
        refresh()
    }

    public var installedURL: URL? { isInstalled ? installer.destination : nil }

    public override func refresh() {
        isInstalled = installer.installed
        canResume = installer.hasPartial
    }

    public func start() { start(files: VoxtralInstaller.files) }
    func start(files: [CheckpointFile], availableBytes: Int? = nil) {
        let installer = installer
        run { try await installer.install(files: files, availableBytes: availableBytes, progress: $0) }
    }

    public func discardPartial() {
        guard !isActive, installer.hasPartial else { return }
        remove(installer.stage)
    }

    /// Deletes the installed model. Turning Voxtral off keeps it.
    public func removeFiles() {
        guard !isActive, installer.installed else { return }
        remove(installer.destination)
    }
}
