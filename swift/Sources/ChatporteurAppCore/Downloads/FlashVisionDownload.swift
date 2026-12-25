import ChatporteurCore
import Foundation
import Observation

/// Lets an installed Flash read images: downloads the image encoder out of Mistral's own checkpoint into Flash's folder.
///
/// Everything happens in a staging folder inside it. The configuration is written last, so half an installation is never used.
struct FlashVisionInstaller: Sendable {
    static let repository = URL(string: "https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview")!
    static let parts = [
        ("part-1", 4_571_635_084, 33_558_528, "b0a3389517bae3a8ebe9fde45cab6023ba2c6d5813e1a0646280df6abff53507"),
        ("part-2", 7_557_983_628, 3_360_722_944, "bfa0f59886964a85930b49538773eb109ae3d4a1b3fa4b4ed48776b6791a0aaf"),
    ].map {
        CheckpointFile(repository, revision: FlashVisionConverter.revision, FlashVisionConverter.shard, part: $0.0,
                       from: $0.1, size: $0.2, of: 18_300_255_634, $0.3)
    }
    /// The download and the file made from it exist side by side for a moment.
    static let requiredGiB = 7

    /// Flash's folder.
    let folder: URL
    /// Replaced by tests.
    var fetch: @Sendable (CheckpointFile, URL, @escaping @Sendable (Int) -> Void) async throws -> Void = {
        try await CheckpointTransfer.fetch($0, to: $1, progress: $2)
    }
    var convert: @Sendable ([URL], URL) throws -> Void = { try FlashVisionConverter.convert(parts: $0, to: $1) }

    private var fm: FileManager { FileManager.default }
    var stage: URL { folder.appendingPathComponent(".vision-\(FlashVisionConverter.revision).partial") }
    var installed: Bool { MistralModelConfig.directorySupportsVision(folder.path) }
    var hasPartial: Bool { fm.fileExists(atPath: stage.path) }

    func install(parts: [CheckpointFile] = FlashVisionInstaller.parts, availableBytes: Int? = nil,
                 progress: @escaping @Sendable (DownloadProgress) -> Void) async throws {
        if installed { return }
        guard let available = try availableBytes ?? folder.resourceValues(forKeys: [.volumeAvailableCapacityKey]).volumeAvailableCapacity else {
            throw InstallError("Could not check free disk space.")
        }
        let urls = parts.map { stage.appendingPathComponent($0.name) }
        let saved = urls.reduce(0) { $0 + max($1.byteCount, $1.appendingPathExtension("part").byteCount) }
        let missing = (Self.requiredGiB << 30) - saved - available
        if missing > 0 {
            throw InstallError("Free at least \(Int((Double(missing) / Double(1 << 30)).rounded(.up))) more GiB on this disk to add images to Flash.")
        }
        try fm.createDirectory(at: stage, withIntermediateDirectories: true)

        let total = parts.reduce(0) { $0 + $1.size }
        var received = 0
        for (part, url) in zip(parts, urls) {
            if url.byteCount != part.size {
                try await fetch(part, url) { [received] n in
                    progress(.init(message: n == part.size ? "Verifying the download" : "Downloading image support",
                                   received: received + n, total: total))
                }
            }
            received += part.size
        }
        try Task.checkCancellation()
        progress(.init(message: "Preparing image support", received: total, total: total))
        let weights = stage.appendingPathComponent(FlashVisionConverter.weightsName)
        try convert(urls, weights)
        let target = folder.appendingPathComponent(FlashVisionConverter.weightsName)
        if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }   // without a configuration, nothing uses it
        try fm.moveItem(at: weights, to: target)
        try FlashVisionConverter.config.write(to: folder.appendingPathComponent(FlashVisionConverter.configName), options: .atomic)
        try? fm.removeItem(at: stage)
    }
}

/// Image support for the Flash that is installed or was chosen by hand.
@MainActor @Observable
public final class FlashVisionDownload: OptionalDownload {
    public static let downloadGiB = "3.2"
    public static var requiredGiB: Int { FlashVisionInstaller.requiredGiB }
    public static var repository: URL { FlashVisionInstaller.repository }

    /// Flash's folder, or nil when there is none.
    @ObservationIgnored var folder: () -> URL? = { nil } { didSet { refresh() } }
    public private(set) var hasFlash = false
    @ObservationIgnored private var installer: FlashVisionInstaller?
    @ObservationIgnored private let makeInstaller: (URL) -> FlashVisionInstaller

    init(makeInstaller: @escaping (URL) -> FlashVisionInstaller = { FlashVisionInstaller(folder: $0) }) {
        self.makeInstaller = makeInstaller
        super.init()
    }

    public override func refresh() {
        guard !isActive else { return }   // it belongs to the folder it was started for
        installer = folder().map(makeInstaller)
        hasFlash = installer != nil
        isInstalled = installer?.installed ?? false
        canResume = !isInstalled && installer?.hasPartial ?? false
    }

    public func start() { start(parts: FlashVisionInstaller.parts) }
    func start(parts: [CheckpointFile], availableBytes: Int? = nil) {
        refresh()
        guard let installer, !isInstalled else { return }
        run { try await installer.install(parts: parts, availableBytes: availableBytes, progress: $0) }
    }

    public func discardPartial() {
        guard !isActive, let installer, installer.hasPartial else { return }
        remove(installer.stage)
    }
}
