import Foundation

// MARK: - Models

/// Per-turn performance metrics shown under each assistant message and in the live HUD.
public struct TurnMetrics: Codable, Sendable, Equatable {
    public var decodeTokensPerSecond: Double
    public var ttftMilliseconds: Double
    public var tokensPerRound: Double
    /// MTP / speculative acceptance in [0, 1] (`nil` when speculation is off or unknown).
    public var acceptanceRate: Double?
    public var generatedTokens: Int
    public var promptTokens: Int
    /// Wall-clock time spent inside the reasoning block.
    public var reasoningSeconds: Double?
    /// True while values are client-side estimates (live streaming), false once the backend reported final stats.
    public var isEstimate: Bool
    /// Prompt-lookup (PLD) speculation: verify rounds, drafted and accepted tokens (`nil` when PLD never fired).
    public var pldRounds: Int?
    public var pldDrafted: Int?
    public var pldAccepted: Int?
    /// Prompt tokens served from the prefix cache instead of being re-prefilled (0 = cold prefill).
    /// Optional so conversations saved before this field existed still decode.
    public var cachedPrefixTokens: Int?
    /// Where cached prefix tokens came from (`"live"`, `"pool"`, `"disk"`, or `nil` when cold / unknown).
    public var prefixCacheSource: String?
    /// Vision telemetry (nil for text-only turns).
    public var imageCount: Int?
    public var visionEncodeMilliseconds: Double?

    public var pldAcceptanceRate: Double? {
        guard let d = pldDrafted, d > 0, let a = pldAccepted else { return nil }
        return Double(a) / Double(d)
    }

    public init(decodeTokensPerSecond: Double = 0, ttftMilliseconds: Double = 0, tokensPerRound: Double = 0,
                acceptanceRate: Double? = nil, generatedTokens: Int = 0, promptTokens: Int = 0,
                reasoningSeconds: Double? = nil, isEstimate: Bool = false) {
        self.decodeTokensPerSecond = decodeTokensPerSecond
        self.ttftMilliseconds = ttftMilliseconds
        self.tokensPerRound = tokensPerRound
        self.acceptanceRate = acceptanceRate
        self.generatedTokens = generatedTokens
        self.promptTokens = promptTokens
        self.reasoningSeconds = reasoningSeconds
        self.isEstimate = isEstimate
    }

    /// Compact strip: `64.2 tok/s · 38 ms TTFT · 2.8 tok/rnd · 128 tok`.
    public var summary: String {
        var parts = [String(format: "%.1f tok/s", decodeTokensPerSecond),
                     String(format: "%.0f ms TTFT", ttftMilliseconds)]
        if let vms = visionEncodeMilliseconds, vms > 0 { parts.append(String(format: "%.0f ms vision", vms)) }
        if tokensPerRound > 0 { parts.append(String(format: "%.1f tok/rnd", tokensPerRound)) }
        if let r = pldRounds, r > 0 { parts.append("PLD \(pldAccepted ?? 0)/\(pldDrafted ?? 0) in \(r) rnd") }
        parts.append("\(generatedTokens) tok")
        if let c = cachedPrefixTokens, c > 0 { parts.append("cached \(c) tok") }
        return parts.joined(separator: " · ")
    }
}

public enum MessageRole: String, Codable, Sendable { case system, user, assistant }

public enum ChatModel: String, Codable, Sendable, CaseIterable {
    case nano, flash

    public var label: String { self == .nano ? "Nano" : "Flash" }
    public var name: String { "Mistral 5 \(label)" }
    public var parameters: String { self == .nano ? "95.2B" : "422.1B" }
    public var activeParameters: String { self == .nano ? "6.7B" : "24.1B" }
}

/// Persisted image attachment saved under `<conversations>/attachments/<filename>`.
public struct ImageAttachment: Codable, Sendable, Equatable, Identifiable {
    public var id: UUID
    public var filename: String
    public var mimeType: String
    public var width: Int
    public var height: Int
    public var displayName: String?

    public init(id: UUID = UUID(), filename: String, mimeType: String, width: Int, height: Int, displayName: String? = nil) {
        self.id = id; self.filename = filename; self.mimeType = mimeType
        self.width = width; self.height = height; self.displayName = displayName
    }
}

public struct ChatMessage: Codable, Sendable, Equatable, Identifiable {
    public var id: UUID
    public var role: MessageRole
    public var content: String
    public var reasoning: String
    public var timestamp: Date
    public var metrics: TurnMetrics?
    /// Set if generation failed or was stopped.
    public var note: String?
    /// Older chats predate the model picker and were generated with Nano.
    public var model: ChatModel?
    /// Attached user images (empty for text-only messages; optional on disk for backwards compatibility).
    public var attachments: [ImageAttachment]
    /// Optional LoRA adapter active when this assistant reply was generated.
    public var adapterID: String?
    public var adapterName: String?
    public var adapterCostume: TabbyCostume?

    public init(id: UUID = UUID(), role: MessageRole, content: String, reasoning: String = "",
                timestamp: Date = Date(), metrics: TurnMetrics? = nil, note: String? = nil,
                model: ChatModel? = nil, attachments: [ImageAttachment] = [],
                adapterID: String? = nil, adapterName: String? = nil, adapterCostume: TabbyCostume? = nil) {
        self.id = id; self.role = role; self.content = content; self.reasoning = reasoning
        self.timestamp = timestamp; self.metrics = metrics; self.note = note
        self.model = model; self.attachments = attachments
        self.adapterID = adapterID; self.adapterName = adapterName; self.adapterCostume = adapterCostume
    }

    enum CodingKeys: String, CodingKey {
        case id, role, content, reasoning, timestamp, metrics, note, model, attachments
        case adapterID, adapterName, adapterCostume
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        role = try c.decode(MessageRole.self, forKey: .role)
        content = try c.decode(String.self, forKey: .content)
        reasoning = try c.decode(String.self, forKey: .reasoning)
        timestamp = try c.decode(Date.self, forKey: .timestamp)
        metrics = try c.decodeIfPresent(TurnMetrics.self, forKey: .metrics)
        note = try c.decodeIfPresent(String.self, forKey: .note)
        model = try c.decodeIfPresent(ChatModel.self, forKey: .model)
        attachments = try c.decodeIfPresent([ImageAttachment].self, forKey: .attachments) ?? []
        adapterID = try c.decodeIfPresent(String.self, forKey: .adapterID)
        adapterName = try c.decodeIfPresent(String.self, forKey: .adapterName)
        adapterCostume = try c.decodeIfPresent(TabbyCostume.self, forKey: .adapterCostume)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(id, forKey: .id); try c.encode(role, forKey: .role)
        try c.encode(content, forKey: .content); try c.encode(reasoning, forKey: .reasoning)
        try c.encode(timestamp, forKey: .timestamp); try c.encodeIfPresent(metrics, forKey: .metrics)
        try c.encodeIfPresent(note, forKey: .note); try c.encodeIfPresent(model, forKey: .model)
        if !attachments.isEmpty { try c.encode(attachments, forKey: .attachments) }
        try c.encodeIfPresent(adapterID, forKey: .adapterID)
        try c.encodeIfPresent(adapterName, forKey: .adapterName)
        try c.encodeIfPresent(adapterCostume, forKey: .adapterCostume)
    }
}

public struct ConversationRecord: Codable, Sendable, Equatable, Identifiable {
    public static let defaultTitle = "New Chat"

    public var id: UUID
    public var title: String
    /// While true the title follows the first user message; a manual rename clears it.
    public var isAutoTitled: Bool
    public var createdAt: Date
    public var updatedAt: Date
    public var messages: [ChatMessage]

    public init(id: UUID = UUID(), title: String = ConversationRecord.defaultTitle, isAutoTitled: Bool = true,
                createdAt: Date = Date(), updatedAt: Date? = nil, messages: [ChatMessage] = []) {
        self.id = id; self.title = title; self.isAutoTitled = isAutoTitled
        self.createdAt = createdAt; self.updatedAt = updatedAt ?? createdAt; self.messages = messages
    }

    public var messageCount: Int { messages.filter { $0.role != .system }.count }

    public var subtitle: String {
        let n = messageCount
        return n == 1 ? "1 message" : "\(n) messages"
    }

    public mutating func append(_ message: ChatMessage) {
        messages.append(message)
        updatedAt = message.timestamp
        if isAutoTitled, message.role == .user, messages.filter({ $0.role == .user }).count == 1 {
            let trimmed = message.content.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                title = Self.autoTitle(from: trimmed)
            } else if let firstImg = message.attachments.first {
                title = Self.autoTitle(from: firstImg.displayName ?? "Image")
            }
        }
    }

    /// First meaningful line of the prompt, whitespace-collapsed, capped at `maxLength` characters.
    public static func autoTitle(from text: String, maxLength: Int = 48) -> String {
        let line = text.split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .first { !$0.isEmpty } ?? ""
        let collapsed = line.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            .trimmingCharacters(in: CharacterSet(charactersIn: "#>*`-_ "))
        guard !collapsed.isEmpty else { return defaultTitle }
        if collapsed.count <= maxLength { return collapsed }
        let cut = collapsed.prefix(maxLength)
        let wordCut = cut.lastIndex(of: " ").map { cut[..<$0] } ?? cut
        return String(wordCut.count >= maxLength / 2 ? wordCut : cut).trimmingCharacters(in: .whitespaces) + "…"
    }

    public func matches(_ query: String) -> Bool {
        let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return true }
        if title.localizedCaseInsensitiveContains(q) { return true }
        return messages.contains { $0.content.localizedCaseInsensitiveContains(q) }
    }
}

// MARK: - Date grouping

public enum ConversationGroup: String, CaseIterable, Sendable {
    case today = "Today", yesterday = "Yesterday", earlier = "Earlier"

    public static func of(_ date: Date, now: Date = Date(), calendar: Calendar = .current) -> ConversationGroup {
        if calendar.isDate(date, inSameDayAs: now) { return .today }
        if let y = calendar.date(byAdding: .day, value: -1, to: now), calendar.isDate(date, inSameDayAs: y) { return .yesterday }
        return .earlier
    }
}

// MARK: - Store

public enum ConversationStoreError: Error, LocalizedError {
    case notFound(UUID)
    public var errorDescription: String? {
        switch self { case .notFound(let id): return "Conversation \(id) not found" }
    }
}

/// One JSON file per conversation (`<uuid>.json`) under a directory.
public final class ConversationStore: Sendable {
    public let directory: URL

    public static var defaultDirectory: URL {
        AppStoragePaths.root.appendingPathComponent("conversations", isDirectory: true)
    }

    public init(directory: URL = ConversationStore.defaultDirectory) {
        self.directory = directory
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    private func url(for id: UUID) -> URL { directory.appendingPathComponent("\(id.uuidString).json") }

    private static func encoder() -> JSONEncoder {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        e.dateEncodingStrategy = .deferredToDate // exact round-trip (reference-date seconds)
        return e
    }

    private static func decoder() -> JSONDecoder {
        let d = JSONDecoder()
        d.dateDecodingStrategy = .deferredToDate
        return d
    }

    /// All conversations, most recently updated first. Corrupt files are skipped.
    public func loadAll() -> [ConversationRecord] {
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        let dec = Self.decoder()
        return files.filter { $0.pathExtension == "json" }
            .compactMap { try? dec.decode(ConversationRecord.self, from: Data(contentsOf: $0)) }
            .sorted { $0.updatedAt > $1.updatedAt }
    }

    public func load(id: UUID) throws -> ConversationRecord {
        guard FileManager.default.fileExists(atPath: url(for: id).path) else { throw ConversationStoreError.notFound(id) }
        return try Self.decoder().decode(ConversationRecord.self, from: Data(contentsOf: url(for: id)))
    }

    public func save(_ record: ConversationRecord) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Self.encoder().encode(record).write(to: url(for: record.id), options: .atomic)
    }

    @discardableResult
    public func create(title: String? = nil, now: Date = Date()) throws -> ConversationRecord {
        let rec = ConversationRecord(title: title ?? ConversationRecord.defaultTitle, isAutoTitled: title == nil, createdAt: now)
        try save(rec)
        return rec
    }

    @discardableResult
    public func rename(id: UUID, to title: String) throws -> ConversationRecord {
        var rec = try load(id: id)
        let t = title.trimmingCharacters(in: .whitespacesAndNewlines)
        rec.title = t.isEmpty ? ConversationRecord.defaultTitle : t
        rec.isAutoTitled = false
        try save(rec)
        return rec
    }

    public var attachmentsDirectory: URL {
        directory.appendingPathComponent("attachments", isDirectory: true)
    }

    public func attachmentURL(for attachment: ImageAttachment) -> URL {
        attachmentsDirectory.appendingPathComponent(attachment.filename)
    }

    public func loadAttachmentData(for attachment: ImageAttachment) -> Data? {
        try? Data(contentsOf: attachmentURL(for: attachment))
    }

    public func saveAttachment(data: Data, mimeType: String, width: Int, height: Int,
                               displayName: String? = nil) throws -> ImageAttachment {
        try FileManager.default.createDirectory(at: attachmentsDirectory, withIntermediateDirectories: true)
        let id = UUID()
        let ext: String
        switch mimeType.lowercased() {
        case "image/jpeg": ext = "jpg"
        case "image/webp": ext = "webp"
        case "image/gif": ext = "gif"
        case "image/heic", "image/heif": ext = "heic"
        case "image/tiff": ext = "tiff"
        default: ext = "png"
        }
        let filename = "\(id.uuidString).\(ext)"
        try data.write(to: attachmentsDirectory.appendingPathComponent(filename), options: .atomic)
        return ImageAttachment(id: id, filename: filename, mimeType: mimeType, width: width, height: height,
                               displayName: displayName)
    }

    /// The images go last: if the conversation can't be deleted, it keeps them.
    public func delete(id: UUID) throws {
        let images = (try? load(id: id))?.messages.flatMap(\.attachments) ?? []
        let u = url(for: id)
        if FileManager.default.fileExists(atPath: u.path) { try FileManager.default.removeItem(at: u) }
        for a in images { try? FileManager.default.removeItem(at: attachmentURL(for: a)) }
    }

    public func search(_ query: String) -> [ConversationRecord] {
        loadAll().filter { $0.matches(query) }
    }
}
