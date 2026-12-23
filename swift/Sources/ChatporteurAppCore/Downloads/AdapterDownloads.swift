import ChatporteurCore
import Foundation
import Observation

public enum AdapterError: LocalizedError, Equatable {
    case invalidRepoID(String)
    case missingWeightsFile
    case invalidWeights(String)
    case verificationFailed(String)
    case httpError(Int, String)
    case downloadFailed(String)

    public var errorDescription: String? {
        switch self {
        case .invalidRepoID(let id):
            return "Enter a valid Hugging Face repo ID like \"owner/adapter-name\" (got \"\(id)\")."
        case .missingWeightsFile:
            return "Could not find adapter_model.safetensors or adapter_weights.safetensors in this repository."
        case .invalidWeights(let detail):
            return "Downloaded weights are invalid: \(detail)"
        case .verificationFailed(let file):
            return "Verification failed for \(file). Try the download again."
        case .httpError(let code, let file):
            return "Hugging Face returned HTTP \(code) while fetching \(file)."
        case .downloadFailed(let msg):
            return msg
        }
    }
}

/// Manages curated + custom PEFT LoRA adapters stored under `~/Library/Application Support/Chatporteur/Adapters`.
@MainActor @Observable
public final class AdapterDownloads {
    public private(set) var activeDownloadID: String?
    public private(set) var progress: DownloadProgress?
    public private(set) var errors: [String: String] = [:]
    public private(set) var installedIDs: Set<String> = []
    public private(set) var customAdapters: [LoRAAdapterDescriptor] = []

    public let root: URL
    private let configuration: URLSessionConfiguration
    private var task: Task<Void, Never>?
    private let customManifestName = "custom_adapters.json"

    public static var defaultRoot: URL {
        AppStoragePaths.root.appendingPathComponent("Adapters", isDirectory: true)
    }

    public init(root: URL = AdapterDownloads.defaultRoot,
                configuration: URLSessionConfiguration = .ephemeral) {
        self.root = root
        self.configuration = configuration
        loadCustomAdapters()
        refresh()
    }

    public var allAdapters: [LoRAAdapterDescriptor] {
        LoRACatalog.builtIn + customAdapters
    }

    public func adapters(for model: ChatModel) -> [LoRAAdapterDescriptor] {
        allAdapters.filter { $0.model == model }
    }

    public func adapter(id: String) -> LoRAAdapterDescriptor? {
        allAdapters.first { $0.id == id }
    }

    public func installedURL(for adapter: LoRAAdapterDescriptor) -> URL? {
        if let local = adapter.localPath, !local.isEmpty {
            return LoadedLoRAAdapter.locateWeightsFile(in: local) != nil
                ? URL(fileURLWithPath: local, isDirectory: true)
                : nil
        }
        let dir = adapterDirectory(adapter.id)
        return LoadedLoRAAdapter.locateWeightsFile(in: dir.path) != nil ? dir : nil
    }

    public func isInstalled(_ adapter: LoRAAdapterDescriptor) -> Bool {
        installedURL(for: adapter) != nil
    }

    public func refresh() {
        installedIDs = Set(allAdapters.filter { installedURL(for: $0) != nil }.map(\.id))
    }

    private func adapterDirectory(_ id: String) -> URL {
        root.appendingPathComponent(id, isDirectory: true)
    }

    private func customManifestURL() -> URL {
        root.appendingPathComponent(customManifestName)
    }

    private func loadCustomAdapters() {
        guard let data = try? Data(contentsOf: customManifestURL()),
              let list = try? JSONDecoder().decode([LoRAAdapterDescriptor].self, from: data) else {
            customAdapters = []
            return
        }
        customAdapters = list
    }

    private func saveCustomAdapters() {
        do {
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            let data = try JSONEncoder().encode(customAdapters)
            try data.write(to: customManifestURL(), options: .atomic)
        } catch {
            // Non-fatal: keep in-memory state consistent.
        }
    }

    /// Validate `owner/repo` strictly to prevent path traversal or URL injection.
    public static func validateRepoID(_ raw: String) throws -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let parts = trimmed.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else { throw AdapterError.invalidRepoID(raw) }
        let allowed = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-")
        for part in parts {
            let s = String(part)
            guard !s.isEmpty, s != ".", s != "..", !s.contains(".."),
                  s.unicodeScalars.allSatisfy({ allowed.contains($0) }) else {
                throw AdapterError.invalidRepoID(raw)
            }
        }
        return trimmed
    }

    private static func safeID(from raw: String) -> String {
        let mapped = raw.lowercased().map { ch -> Character in
            (ch.isLetter || ch.isNumber || ch == "-" || ch == "_") ? ch : "-"
        }
        let s = String(mapped).trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        return s.isEmpty ? "adapter" : s
    }

    private func fileURL(for adapter: LoRAAdapterDescriptor, filename: String) -> URL? {
        var comps = URLComponents()
        comps.scheme = "https"
        comps.host = "huggingface.co"
        var path = "/\(adapter.repoID)/resolve/\(adapter.pin?.revision ?? "main")"
        if let sub = adapter.subpath?.trimmingCharacters(in: CharacterSet(charactersIn: "/")), !sub.isEmpty {
            path += "/\(sub)"
        }
        path += "/\(filename)"
        comps.path = path
        return comps.url
    }

    /// Download a LoRA adapter's `adapter_config.json` (optional) and weights `.safetensors` into `root/<id>`. A pinned
    /// adapter needs both files, and they must match its digests.
    public func download(_ adapter: LoRAAdapterDescriptor, onInstalled: (@MainActor () -> Void)? = nil) {
        guard activeDownloadID == nil, adapter.localPath == nil else { return }
        errors[adapter.id] = nil
        activeDownloadID = adapter.id
        progress = .init(message: "Connecting to Hugging Face…", received: 0, total: 0)

        let dest = adapterDirectory(adapter.id)
        let stage = root.appendingPathComponent(".partial-\(adapter.id)-\(UUID().uuidString)", isDirectory: true)
        let configURL = fileURL(for: adapter, filename: "adapter_config.json")
        let modelURL = fileURL(for: adapter, filename: "adapter_model.safetensors")
        let altWeightsURL = fileURL(for: adapter, filename: "adapter_weights.safetensors")
        let sessionConfig = configuration.copy() as? URLSessionConfiguration ?? .ephemeral

        task = Task { [weak self] in
            guard let self else { return }
            let fm = FileManager.default
            defer {
                try? fm.removeItem(at: stage)
                refresh()
                activeDownloadID = nil
                progress = nil
                task = nil
            }
            do {
                try fm.createDirectory(at: stage, withIntermediateDirectories: true)
                let session = URLSession(configuration: sessionConfig)
                defer { session.finishTasksAndInvalidate() }

                // 1. adapter_config.json, which a repository the user added may lack.
                if let configURL {
                    let config = stage.appendingPathComponent("adapter_config.json")
                    let found = try await fetchFile(url: configURL, to: config, session: session)
                    if let pin = adapter.pin {
                        guard found else { throw AdapterError.httpError(404, config.lastPathComponent) }
                        try await verify(config, sha256: pin.config)
                    }
                }
                try Task.checkCancellation()

                // 2. Primary weights: try adapter_model.safetensors, fall back to adapter_weights.safetensors on 404.
                let weightCandidates: [(url: URL, name: String)] = [
                    (modelURL, "adapter_model.safetensors"),
                    (altWeightsURL, "adapter_weights.safetensors"),
                ].compactMap { pair in pair.0.map { ($0, pair.1) } }

                var downloadedWeights: URL?
                for (url, name) in weightCandidates {
                    try Task.checkCancellation()
                    let target = stage.appendingPathComponent(name)
                    if try await fetchFile(url: url, to: target, session: session) {
                        downloadedWeights = target
                        break
                    }
                }
                guard let weightsFile = downloadedWeights else {
                    throw AdapterError.missingWeightsFile
                }

                // 3. Check the digest and the safetensors header before publishing.
                progress = .init(message: "Verifying weights…", received: 1, total: 1)
                if let pin = adapter.pin { try await verify(weightsFile, sha256: pin.weights) }
                do {
                    _ = try SafetensorsReader(path: weightsFile.path, skipVision: false, stripLanguagePrefix: false)
                } catch {
                    throw AdapterError.invalidWeights("\(error)")
                }

                try Task.checkCancellation()
                try fm.createDirectory(at: root, withIntermediateDirectories: true)
                if fm.fileExists(atPath: dest.path) {
                    try fm.removeItem(at: dest)
                }
                try fm.moveItem(at: stage, to: dest)
                refresh()
                onInstalled?()
            } catch {
                if !Task.isCancelled {
                    errors[adapter.id] = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
                }
            }
        }
    }

    private func verify(_ file: URL, sha256: String) async throws {
        // Weights are over 100 MB, so hash them off the main actor.
        let digest = try await Task.detached(priority: .userInitiated) { try CheckpointTransfer.digest(file) }.value
        guard digest == sha256 else { throw AdapterError.verificationFailed(file.lastPathComponent) }
    }

    public func cancelDownload() {
        task?.cancel()
    }

    @discardableResult
    public func addCustomHuggingFace(repoID rawRepoID: String, model: ChatModel, name: String? = nil,
                                     subpath: String? = nil, costume: TabbyCostume = .bandana,
                                     autoDownload: Bool = true,
                                     onInstalled: (@MainActor () -> Void)? = nil) throws -> LoRAAdapterDescriptor {
        let repoID = try Self.validateRepoID(rawRepoID)
        if let existing = allAdapters.first(where: { $0.repoID == repoID && $0.model == model && $0.subpath == subpath }) {
            if autoDownload && !isInstalled(existing) { download(existing, onInstalled: onInstalled) }
            return existing
        }
        let defaultName = repoID.split(separator: "/").last.map(String.init) ?? repoID
        let cleanName = name?.trimmingCharacters(in: .whitespacesAndNewlines)
        let displayName = (cleanName?.isEmpty == false) ? cleanName! : defaultName
        let baseID = "custom-\(Self.safeID(from: repoID))-\(model.rawValue)"
        var id = baseID
        var suffix = 2
        while allAdapters.contains(where: { $0.id == id }) {
            id = "\(baseID)-\(suffix)"
            suffix += 1
        }
        let desc = LoRAAdapterDescriptor(id: id, name: displayName, tagline: repoID,
                                         model: model, repoID: repoID, subpath: subpath,
                                         costume: costume, approxSizeMB: 0, isFeatured: false,
                                         isBuiltIn: false)
        customAdapters.append(desc)
        saveCustomAdapters()
        refresh()
        if autoDownload { download(desc, onInstalled: onInstalled) }
        return desc
    }

    @discardableResult
    public func importLocalFolder(_ url: URL, model: ChatModel, name: String? = nil,
                                  costume: TabbyCostume = .bandana) throws -> LoRAAdapterDescriptor {
        guard let weights = LoadedLoRAAdapter.locateWeightsFile(in: url.path) else {
            throw LoRAError.noWeightsFound(url.path)
        }
        // Validate safetensors header right away.
        _ = try SafetensorsReader(path: weights.path, skipVision: false, stripLanguagePrefix: false)
        let cleanName = name?.trimmingCharacters(in: .whitespacesAndNewlines)
        let displayName = (cleanName?.isEmpty == false) ? cleanName! : url.lastPathComponent
        let baseID = "local-\(Self.safeID(from: url.lastPathComponent))-\(model.rawValue)"
        var id = baseID
        var suffix = 2
        while allAdapters.contains(where: { $0.id == id }) {
            id = "\(baseID)-\(suffix)"
            suffix += 1
        }
        let desc = LoRAAdapterDescriptor(id: id, name: displayName, tagline: url.path,
                                         model: model, repoID: "", costume: costume,
                                         approxSizeMB: 0, isFeatured: false, isBuiltIn: false,
                                         localPath: url.standardizedFileURL.path)
        customAdapters.append(desc)
        saveCustomAdapters()
        refresh()
        return desc
    }

    public func delete(_ adapter: LoRAAdapterDescriptor) {
        if activeDownloadID == adapter.id { cancelDownload() }
        if adapter.localPath == nil {
            let dir = adapterDirectory(adapter.id)
            try? FileManager.default.removeItem(at: dir)
        }
        if !adapter.isBuiltIn {
            customAdapters.removeAll { $0.id == adapter.id }
            saveCustomAdapters()
        }
        errors[adapter.id] = nil
        refresh()
    }

    public func setCostume(_ costume: TabbyCostume, for adapterID: String) {
        guard let idx = customAdapters.firstIndex(where: { $0.id == adapterID }) else { return }
        customAdapters[idx].costume = costume
        saveCustomAdapters()
    }

    /// Let URLSession stream directly to disk. Iterating AsyncBytes here would hop
    /// back to the main actor for every byte of a multi-megabyte weights file.
    private func fetchFile(url: URL, to destination: URL, session: URLSession) async throws -> Bool {
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 180)
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        var retries = 0
        while true {
            try Task.checkCancellation()
            do {
                let monitor = url.pathExtension == "safetensors" ? monitorProgress(in: session) : nil
                defer { monitor?.cancel() }
                let (temp, response) = try await session.download(for: request)
                defer { try? FileManager.default.removeItem(at: temp) }
                try Task.checkCancellation()
                guard let http = response as? HTTPURLResponse else {
                    throw AdapterError.downloadFailed("Unexpected non-HTTP response for \(url.lastPathComponent).")
                }
                if http.statusCode == 404 { return false }
                guard http.statusCode == 200 else {
                    throw AdapterError.httpError(http.statusCode, url.lastPathComponent)
                }
                if http.expectedContentLength > 0, temp.byteCount != http.expectedContentLength {
                    throw URLError(.networkConnectionLost)
                }
                try FileManager.default.moveItem(at: temp, to: destination)
                return true
            } catch {
                try Task.checkCancellation()
                guard retries < 2, Self.isTransient(error) else { throw error }
                retries += 1
                progress = .init(message: "Retrying… (\(retries)/2)", received: 0, total: 0)
                try await Task.sleep(for: .seconds(retries))
            }
        }
    }

    /// Each adapter has a dedicated session with one file in flight. Async
    /// URLSession downloads don't deliver didWriteData to a download delegate.
    private func monitorProgress(in session: URLSession) -> Task<Void, Never> {
        Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(150))
                guard let transfer = await session.allTasks.first, !Task.isCancelled,
                      transfer.countOfBytesReceived > 0 else { continue }
                progress = .init(message: "Downloading weights…", received: Int(transfer.countOfBytesReceived),
                                 total: max(0, Int(transfer.countOfBytesExpectedToReceive)))
            }
        }
    }

    private static func isTransient(_ error: Error) -> Bool {
        if let error = error as? URLError {
            return [.timedOut, .networkConnectionLost, .cannotConnectToHost].contains(error.code)
        }
        if case AdapterError.httpError(let code, _) = error {
            return [408, 500, 502, 503, 504].contains(code)
        }
        return false
    }
}
