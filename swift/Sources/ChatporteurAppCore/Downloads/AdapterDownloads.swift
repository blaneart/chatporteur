import ChatporteurCore
import Foundation
import Observation

public enum AdapterError: LocalizedError, Equatable {
    case invalidRepoID(String)
    case missingWeightsFile
    case invalidWeights(String)
    case verificationFailed(String)
    case repositoryNotFound(String)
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
        case .repositoryNotFound(let id):
            return "Hugging Face has no public repository named \(id)."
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
    /// Installed adapters with a newer version to download. `compareWithPins` finds them in the catalog, and
    /// `checkForUpdates` among the adapters the user added.
    public private(set) var updates: Set<String> = []
    public private(set) var updateCheck = UpdateCheck.none

    public enum UpdateCheck: Equatable, Sendable { case none, running, done, failed(String) }

    public let root: URL
    private let catalog: [LoRAAdapterDescriptor]
    private let configuration: URLSessionConfiguration
    private var task: Task<Void, Never>?
    private let customManifestName = "custom_adapters.json"

    public static var defaultRoot: URL {
        AppStoragePaths.root.appendingPathComponent("Adapters", isDirectory: true)
    }

    public init(root: URL = AdapterDownloads.defaultRoot,
                catalog: [LoRAAdapterDescriptor] = LoRACatalog.builtIn,
                configuration: URLSessionConfiguration = .ephemeral) {
        self.root = root
        self.catalog = catalog
        self.configuration = configuration
        loadCustomAdapters()
        refresh()
    }

    public var allAdapters: [LoRAAdapterDescriptor] {
        catalog + customAdapters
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

    private func hubURL(_ path: String) -> URL? {
        var comps = URLComponents()
        comps.scheme = "https"
        comps.host = "huggingface.co"
        comps.path = path
        return comps.url
    }

    /// Path of an adapter's file in its repository.
    private func path(of filename: String, in adapter: LoRAAdapterDescriptor) -> String {
        let folder = adapter.subpath?.trimmingCharacters(in: CharacterSet(charactersIn: "/")) ?? ""
        return folder.isEmpty ? filename : "\(folder)/\(filename)"
    }

    private func fileURL(for adapter: LoRAAdapterDescriptor, revision: String, filename: String) -> URL? {
        hubURL("/\(adapter.repoID)/resolve/\(revision)/\(path(of: filename, in: adapter))")
    }

    // MARK: Updates

    /// Compare the installed catalog adapters with their pins, which move when the app is updated. Called when the adapters
    /// page opens, which also clears the result of an earlier `checkForUpdates`.
    public func compareWithPins() async {
        if updateCheck != .running { updateCheck = .none }
        for adapter in catalog where activeDownloadID != adapter.id {
            guard let pin = adapter.pin, let folder = installedURL(for: adapter) else { continue }
            let isCurrent = await Task.detached(priority: .utility) {
                guard let weights = LoadedLoRAAdapter.locateWeightsFile(in: folder.path) else { return false }
                return (try? CheckpointTransfer.digest(folder.appendingPathComponent("adapter_config.json"))) == pin.config
                    && (try? CheckpointTransfer.digest(weights)) == pin.weights
            }.value
            if !isCurrent && isInstalled(adapter) { updates.insert(adapter.id) } else { updates.remove(adapter.id) }
        }
    }

    /// Installed adapters that the user added from Hugging Face. Only Hugging Face knows whether they are current.
    private var checkable: [LoRAAdapterDescriptor] {
        customAdapters.filter { $0.localPath == nil && installedIDs.contains($0.id) }
    }

    public var canCheckForUpdates: Bool { !checkable.isEmpty }

    /// Ask Hugging Face for newer versions of the adapters the user added.
    public func checkForUpdates() async {
        guard updateCheck != .running else { return }
        updateCheck = .running
        let session = URLSession(configuration: configuration)
        defer { session.finishTasksAndInvalidate() }
        var failure: String?
        for adapter in checkable {
            do {
                let newest = try await newestVersion(of: adapter, session: session)
                // The user may have updated or removed it in the meantime.
                guard let current = checkable.first(where: { $0.id == adapter.id }) else { continue }
                if newest.files != current.installedFiles { updates.insert(adapter.id) } else { updates.remove(adapter.id) }
            } catch {
                failure = "Could not check \(adapter.name). \(error.localizedDescription)"
            }
        }
        updateCheck = failure.map(UpdateCheck.failed) ?? .done
    }

    /// The newest commit of an adapter's repository, and what identifies the adapter's files in it. Many commits only edit
    /// the description, so the commit alone doesn't show whether there is anything new to download.
    private func newestVersion(of adapter: LoRAAdapterDescriptor,
                               session: URLSession) async throws -> (commit: String, files: String) {
        struct Repository: Decodable {
            struct File: Decodable {
                let rfilename: String
                let blobId: String?
            }
            let sha: String
            let siblings: [File]
        }
        guard let url = hubURL("/api/models/\(adapter.repoID)")?.appending(queryItems: [URLQueryItem(name: "blobs", value: "true")])
        else { throw AdapterError.invalidRepoID(adapter.repoID) }
        let request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 30)
        let (data, response) = try await session.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        // Hugging Face also answers 401 for names that don't exist, so as not to reveal private repositories.
        if status == 401 || status == 404 { throw AdapterError.repositoryNotFound(adapter.repoID) }
        guard status == 200, let repository = try? JSONDecoder().decode(Repository.self, from: data),
              repository.sha.wholeMatch(of: /[0-9a-f]{40}/) != nil else { throw AdapterError.httpError(status, adapter.repoID) }
        let weights = Self.weightNames.map { path(of: $0, in: adapter) }
        guard repository.siblings.contains(where: { weights.contains($0.rfilename) }) else { throw AdapterError.missingWeightsFile }
        let names = weights + [path(of: "adapter_config.json", in: adapter)]
        let files = repository.siblings.filter { names.contains($0.rfilename) }
            .map { "\($0.rfilename) \($0.blobId ?? repository.sha)" }.sorted().joined(separator: "\n")
        return (repository.sha, files)
    }

    /// Names that adapter weights go by, in the order they are tried.
    private static let weightNames = ["adapter_model.safetensors", "adapter_weights.safetensors"]

    /// Download a LoRA adapter's `adapter_config.json` (optional) and weights `.safetensors` into `root/<id>`. A pinned
    /// adapter needs both files, and they must match its digests.
    public func download(_ adapter: LoRAAdapterDescriptor, onInstalled: (@MainActor () -> Void)? = nil) {
        guard activeDownloadID == nil, adapter.localPath == nil else { return }
        errors[adapter.id] = nil
        activeDownloadID = adapter.id
        progress = .init(message: "Connecting to Hugging Face…", received: 0, total: 0)

        let dest = adapterDirectory(adapter.id)
        let stage = root.appendingPathComponent(".partial-\(adapter.id)-\(UUID().uuidString)", isDirectory: true)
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

                // Both files come from one version: the pinned one, or else the newest one.
                var newest: (commit: String, files: String)?
                if adapter.pin == nil { newest = try await newestVersion(of: adapter, session: session) }
                let revision = adapter.pin?.revision ?? newest?.commit ?? "main"

                // 1. adapter_config.json, which a repository the user added may lack.
                if let configURL = fileURL(for: adapter, revision: revision, filename: "adapter_config.json") {
                    let config = stage.appendingPathComponent("adapter_config.json")
                    let found = try await fetchFile(url: configURL, to: config, session: session)
                    if let pin = adapter.pin {
                        guard found else { throw AdapterError.httpError(404, config.lastPathComponent) }
                        try await verify(config, sha256: pin.config)
                    }
                }
                try Task.checkCancellation()

                // 2. Primary weights: try adapter_model.safetensors, fall back to adapter_weights.safetensors on 404.
                let weightCandidates: [(url: URL, name: String)] = Self.weightNames
                    .compactMap { name in fileURL(for: adapter, revision: revision, filename: name).map { ($0, name) } }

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
                    _ = try fm.replaceItemAt(dest, withItemAt: stage)   // never without an installed copy
                } else {
                    try fm.moveItem(at: stage, to: dest)
                }
                if let i = customAdapters.firstIndex(where: { $0.id == adapter.id }) {
                    customAdapters[i].installedFiles = newest?.files
                    saveCustomAdapters()
                }
                updates.remove(adapter.id)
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
        updates.remove(adapter.id)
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
