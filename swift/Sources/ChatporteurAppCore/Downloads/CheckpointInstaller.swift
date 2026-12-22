import ChatporteurCore
import Foundation

extension ChatModel {
    // Nano's checkpoint is ~36.1 GiB and low-memory Macs need the full
    // 26.25 GiB expert pack beside it for SSD streaming.
    public var requiredGiB: Int {
        requiredGiB(systemMemoryGiB: MemorySampler.systemTotalGiB)
    }
    public func requiredGiB(systemMemoryGiB: Double) -> Int {
        switch self {
        case .nano: return systemMemoryGiB < 44 ? 67 : 40
        case .flash: return 110
        }
    }
    public var installedGiB: String { self == .nano ? "36.1" : "99.4" }
    var folder: String { self == .nano ? "nemochonk-nano-oq2e" : "nemochonk-flash-oqh2" }
}

public struct DownloadProgress: Sendable {
    public let message: String
    public let received: Int
    public let total: Int
    public var fraction: Double { Double(received) / Double(max(total, 1)) }
}

/// All work happens in a revision-specific staging folder. Only publish the
/// complete checkpoint, via a same-volume rename, after checking the index.
struct CheckpointInstaller: Sendable {
    let model: ChatModel
    let root: URL
    private var fm: FileManager { FileManager.default }
    var destination: URL { root.appendingPathComponent(model.folder) }
    var stage: URL { root.appendingPathComponent(".\(model.folder)-\(model.revision).partial") }
    private var payload: URL { stage.appendingPathComponent("payload") }
    private var packed: URL { payload.appendingPathComponent("packed_experts") }
    private let indexName = "model.safetensors.index.json"

    var hasPartial: Bool { fm.fileExists(atPath: stage.path) }
    var installed: Bool { fm.fileExists(atPath: destination.appendingPathComponent(indexName).path) }

    func checkSpace(available: Int) throws {
        let files = fm.enumerator(at: stage, includingPropertiesForKeys: [.fileSizeKey])
        var saved = 0
        while let url = files?.nextObject() as? URL { saved += url.byteCount }
        let needed = max(0, (model.requiredGiB << 30) - saved)
        if available < needed {
            let extra = Int(ceil(Double(needed - available) / Double(1 << 30)))
            throw InstallError("Free at least \(extra) more GiB on this disk to install \(model.label).")
        }
    }

    func install(files: [CheckpointFile], expectedLayers: Int = 36,
                 availableBytes: Int? = nil,
                 progress: @escaping @Sendable (DownloadProgress) -> Void) async throws {
        if installed { return }
        guard !fm.fileExists(atPath: destination.path) else {
            throw InstallError("A folder already exists at \(destination.path). Move it or select it with Browse.")
        }
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        let disk = try root.resourceValues(forKeys: [.volumeAvailableCapacityKey])
        guard let available = availableBytes ?? disk.volumeAvailableCapacity else { throw InstallError("Could not check free disk space.") }
        try checkSpace(available: available)
        try fm.createDirectory(at: payload, withIntermediateDirectories: true)
        let total = files.reduce(0) { $0 + $1.size }
        var received = 0
        var previous: URL?
        var shard = 0
        let count = files.filter { $0.name.hasSuffix(".safetensors") }.count
        for file in files {
            try Task.checkCancellation()
            let isShard = file.name.hasSuffix(".safetensors")
            if isShard { shard += 1 }
            let prepare = model == .flash && isShard
            let raw = prepare || (model == .flash && file.name == indexName)
            let url = (raw ? stage : payload).appendingPathComponent(file.name)
            let resident = payload.appendingPathComponent(String(format: "resident-%02d.safetensors", shard))
            let message = isShard ? "Downloading file \(shard) of \(count)" : "Downloading \(file.name)"
            // The resident file is committed last for each Flash shard. On resume
            // it marks that both the layer and its manifest were durably written.
            if !prepare || !fm.fileExists(atPath: resident.path) {
                if url.byteCount != file.size {
                    try await CheckpointTransfer.fetch(file, to: url) { [received] n in
                        progress(.init(message: n == file.size ? "Verifying \(file.name)" : message,
                                       received: received + n, total: total))
                    }
                }
                try Task.checkCancellation()
                if prepare {
                    progress(.init(message: "Preparing Flash · \(shard) of \(count)",
                                   received: received + file.size, total: total))
                    let temp = stage.appendingPathComponent("resident.tmp")
                    defer { try? fm.removeItem(at: temp) }
                    try FlashShardPacker.prepare(current: url, previous: previous, resident: temp, packed: packed)
                    try fm.moveItem(at: temp, to: resident)
                }
            }
            if prepare {
                if let previous, fm.fileExists(atPath: previous.path) { try fm.removeItem(at: previous) }
                previous = url
            }
            received += file.size
        }
        try Task.checkCancellation()
        progress(.init(message: "Checking model files", received: total, total: total))
        if model == .flash { try finishFlash(expectedLayers: expectedLayers) }
        try validate(payload)
        try fm.moveItem(at: payload, to: destination)
        try? fm.removeItem(at: stage)
    }

    private func weightMap(in directory: URL) throws -> [String: String] {
        struct Index: Decodable { let weight_map: [String: String] }
        let data = try Data(contentsOf: directory.appendingPathComponent(indexName))
        return try JSONDecoder().decode(Index.self, from: data).weight_map
    }

    private func finishFlash(expectedLayers: Int) throws {
        let manifest = try PackedManifest.load(directory: packed.path)
        guard manifest.layers.count == expectedLayers else { throw InstallError("Missing packed Flash layers.") }
        for layer in manifest.layers.values {
            guard packed.appendingPathComponent(layer.file).byteCount == layer.fileBytes else {
                throw InstallError("Incomplete packed file \(layer.file).")
            }
        }
        let source = try weightMap(in: stage)
        var map = [String: String]()
        var size = 0
        for url in try fm.contentsOfDirectory(at: payload, includingPropertiesForKeys: nil)
            where url.pathExtension == "safetensors" {
            let reader = try SafetensorsReader(path: url.path, skipVision: false, stripLanguagePrefix: false)
            for name in reader.tensorNames { map[name] = url.lastPathComponent }
            size += reader.totalBytes
        }
        let streamed = PackedExperts.streamedTensorNames(manifest)
        guard Set(map.keys).isDisjoint(with: streamed), Set(map.keys).union(streamed) == Set(source.keys) else {
            throw InstallError("Flash tensors do not match the source index.")
        }
        let index: [String: Any] = ["metadata": ["total_size": size], "weight_map": map]
        try JSONSerialization.data(withJSONObject: index, options: .sortedKeys)
            .write(to: payload.appendingPathComponent(indexName), options: .atomic)
    }

    func validate(_ url: URL) throws {
        let map = try weightMap(in: url)
        guard !map.isEmpty, url.appendingPathComponent("config.json").byteCount > 0,
              url.appendingPathComponent("tokenizer.json").byteCount > 0,
              Set(map.values).allSatisfy({ url.appendingPathComponent($0).byteCount > 0 }) else {
            throw InstallError("The checkpoint is incomplete. Check your model folder.")
        }
    }
}
