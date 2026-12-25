import Foundation

public enum TokenizerError: Error, LocalizedError, CustomStringConvertible {
    case load(String)
    public var description: String { switch self { case .load(let s): return "tokenizer: \(s)" } }
    public var errorDescription: String? { description }
}

/// Mistral 5 documents `low`, `high` (the default) and `max`.
public enum ReasoningEffort: String, Sendable, CaseIterable, Codable {
    case none, low, high, max
    /// Not a documented level. The template passes any label through, so the CLI keeps it to reproduce benchmark runs
    /// recorded with it. The app and the API use `.high` in its place.
    case medium

    /// Value written into `[MODEL_SETTINGS]` (the official template maps none/minimal -> low).
    public var templateValue: String { self == .none ? "low" : rawValue }
}

/// Ordered multimodal content piece inside a user or tool message.
public enum ChatContentPart: Sendable, Equatable {
    case text(String)
    case image(ImageInput)
}

/// An image scheduled into an expanded prompt token sequence (positions of every `[IMG]` token + span metadata).
public struct ScheduledImage: Sendable, Equatable {
    public let image: ImageInput
    public let span: MediaSpan
    public let mergedRows: Int
    public let mergedCols: Int
    /// Exact prompt indices of every `[IMG]` token belonging to this image (`count == mergedRows * mergedCols`).
    public let tokenPositions: [Int]

    public init(image: ImageInput, span: MediaSpan, mergedRows: Int, mergedCols: Int, tokenPositions: [Int]) {
        self.image = image; self.span = span; self.mergedRows = mergedRows; self.mergedCols = mergedCols
        self.tokenPositions = tokenPositions
    }
}

/// Tokenized chat prompt with optional scheduled multimodal image spans.
public struct MultimodalPrompt: Sendable, Equatable {
    public var tokens: [Int]
    public var images: [ScheduledImage]
    public var mediaSpans: [MediaSpan] { images.map(\.span) }

    public init(tokens: [Int], images: [ScheduledImage] = []) {
        self.tokens = tokens; self.images = images
    }
}

public struct ChatMessage: Sendable, Codable, Equatable {
    public enum Role: String, Sendable, Codable { case system, user, assistant, tool }
    public var role: Role
    public var content: String
    public var reasoningContent: String?
    /// Assistant tool calls, rendered after the content as `[TOOL_CALLS]name[ARGS]{json}`.
    public var toolCalls: [ToolCall]
    /// `tool` messages: the id of the call this result answers (not rendered; Mistral 5 matches results by order).
    public var toolCallID: String?
    /// Attached images (used when `parts == nil`; placed before `content`, matching Mistral's multimodal template).
    public var images: [ImageInput]
    /// Optional explicit ordered text/image chunks (preserves interleaved `[text, image, text]` from APIs).
    public var parts: [ChatContentPart]?
    /// Optional Mistral `[AVAILABLE_TOOLS]` JSON emitted immediately before this `.tool` or `.user` message when
    /// deferred tools are loaded mid-conversation.
    public var loadedToolsJSON: String?

    public var hasImages: Bool {
        if !images.isEmpty { return true }
        return parts?.contains(where: { if case .image = $0 { return true }; return false }) ?? false
    }

    public var orderedParts: [ChatContentPart] {
        if let parts { return parts }
        var out: [ChatContentPart] = images.map { .image($0) }
        if !content.isEmpty { out.append(.text(content)) }
        return out
    }

    public init(role: Role, content: String, reasoningContent: String? = nil, toolCalls: [ToolCall] = [],
                toolCallID: String? = nil, images: [ImageInput] = [], parts: [ChatContentPart]? = nil,
                loadedToolsJSON: String? = nil) {
        self.role = role; self.content = content; self.reasoningContent = reasoningContent
        self.toolCalls = toolCalls; self.toolCallID = toolCallID; self.images = images; self.parts = parts
        self.loadedToolsJSON = loadedToolsJSON
    }
    public static func system(_ s: String) -> ChatMessage { .init(role: .system, content: s) }
    public static func user(_ s: String, images: [ImageInput] = [], loadedToolsJSON: String? = nil) -> ChatMessage {
        .init(role: .user, content: s, images: images, loadedToolsJSON: loadedToolsJSON)
    }
    public static func user(parts: [ChatContentPart], loadedToolsJSON: String? = nil) -> ChatMessage {
        let joined = parts.compactMap { if case .text(let s) = $0 { return s }; return nil }.joined()
        return .init(role: .user, content: joined, parts: parts, loadedToolsJSON: loadedToolsJSON)
    }
    public static func assistant(_ s: String, reasoning: String? = nil, toolCalls: [ToolCall] = []) -> ChatMessage {
        .init(role: .assistant, content: s, reasoningContent: reasoning, toolCalls: toolCalls)
    }
    public static func tool(_ s: String, callID: String? = nil, images: [ImageInput] = [],
                            parts: [ChatContentPart]? = nil, loadedToolsJSON: String? = nil) -> ChatMessage {
        .init(role: .tool, content: s, toolCallID: callID, images: images, parts: parts, loadedToolsJSON: loadedToolsJSON)
    }

    enum CodingKeys: String, CodingKey { case role, content, reasoningContent, toolCalls, toolCallID, loadedToolsJSON }
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        role = try c.decode(Role.self, forKey: .role)
        content = try c.decodeIfPresent(String.self, forKey: .content) ?? ""
        reasoningContent = try c.decodeIfPresent(String.self, forKey: .reasoningContent)
        toolCalls = try c.decodeIfPresent([ToolCall].self, forKey: .toolCalls) ?? []
        toolCallID = try c.decodeIfPresent(String.self, forKey: .toolCallID)
        loadedToolsJSON = try c.decodeIfPresent(String.self, forKey: .loadedToolsJSON)
        images = []
        parts = nil
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(role, forKey: .role)
        try c.encode(content, forKey: .content)
        try c.encodeIfPresent(reasoningContent, forKey: .reasoningContent)
        try c.encode(toolCalls, forKey: .toolCalls)
        try c.encodeIfPresent(toolCallID, forKey: .toolCallID)
        try c.encodeIfPresent(loadedToolsJSON, forKey: .loadedToolsJSON)
    }
}

/// Native byte-level BPE (Tekken / HF `tokenizer.json`) tokenizer + Mistral 5 chat template.
public final class TekkenTokenizer: @unchecked Sendable {
    public let vocabSize: Int
    public let bosTokenId: Int
    public let eosTokenId: Int
    public let bosToken: String
    public let eosToken: String
    public let thinkStartId: Int?
    public let thinkEndId: Int?
    /// Mistral 5 tool special tokens (`[TOOL_CALLS]` = 9, `[ARGS]` = 32, `[CALL_ID]` = 33 in nemochonk-nano-oq2e).
    public let toolCallsId: Int?
    public let argsId: Int?
    public let callIdId: Int?
    public let availableToolsId: Int?
    public let availableToolsEndId: Int?
    public let toolResultsId: Int?
    public let toolResultsEndId: Int?
    /// Mistral 5 / Pixtral multimodal special tokens (`[IMG]` = 10, `[IMG_BREAK]` = 12, `[IMG_END]` = 13).
    public let imageTokenId: Int?
    public let imageBreakTokenId: Int?
    public let imageEndTokenId: Int?
    /// Special ids whose literal text must reach the output parser (they are skipped by `StreamDecoder`).
    public let parserSpecialIds: [Int: String]

    private let vocab: [String: Int32]
    private let idBytes: [[UInt8]]
    private let specialIds: Set<Int>
    private let mergeRanks: [UInt64: (rank: Int32, id: Int32)]
    private let byteToId: [Int32]
    private let ignoreMerges: Bool
    private let regex: NSRegularExpression
    /// Added tokens grouped by first UTF-8 byte, longest first.
    private let addedByFirstByte: [UInt8: [(bytes: [UInt8], id: Int)]]
    private var pieceCache: [String: [Int32]] = [:]
    private let cacheLock = NSLock()

    static let defaultPattern =
        #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#

    /// GPT-2 byte <-> unicode table.
    static let byteEncoder: [Character] = {
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b); cs.append(256 + n); n += 1
        }
        var table = [Character](repeating: " ", count: 256)
        for (b, c) in zip(bs, cs) { table[b] = Character(Unicode.Scalar(UInt32(c))!) }
        return table
    }()

    public convenience init(modelDirectory: String) throws {
        let p = (modelDirectory as NSString).appendingPathComponent("tokenizer.json")
        try self.init(tokenizerJSON: p)
    }

    public init(tokenizerJSON path: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              let v = model["vocab"] as? [String: Int] else {
            throw TokenizerError.load("\(path): missing model.vocab")
        }
        guard (model["type"] as? String ?? "BPE") == "BPE" else { throw TokenizerError.load("only BPE supported") }
        ignoreMerges = model["ignore_merges"] as? Bool ?? false

        var vocab: [String: Int32] = [:]
        vocab.reserveCapacity(v.count + 1024)
        var maxId = 0
        for (k, id) in v { vocab[k] = Int32(id); maxId = max(maxId, id) }

        // Added tokens
        var specials = Set<Int>()
        var added: [(String, Int)] = []
        for a in (root["added_tokens"] as? [[String: Any]]) ?? [] {
            guard let c = a["content"] as? String, let id = a["id"] as? Int else { continue }
            added.append((c, id))
            if a["special"] as? Bool ?? false { specials.insert(id) }
            maxId = max(maxId, id)
        }
        vocabSize = maxId + 1

        // id -> bytes
        var decoder = [Character: UInt8]()
        for (b, ch) in Self.byteEncoder.enumerated() { decoder[ch] = UInt8(b) }
        var idBytes = [[UInt8]](repeating: [], count: vocabSize)
        for (tok, id) in vocab {
            var out: [UInt8] = []
            out.reserveCapacity(tok.count)
            for ch in tok {
                if let b = decoder[ch] { out.append(b) } else { out.append(contentsOf: Array(String(ch).utf8)) }
            }
            idBytes[Int(id)] = out
        }
        var byFirst: [UInt8: [(bytes: [UInt8], id: Int)]] = [:]
        for (c, id) in added {
            let b = Array(c.utf8)
            idBytes[id] = b
            vocab[c] = Int32(id)
            if let f = b.first { byFirst[f, default: []].append((b, id)) }
        }
        for k in byFirst.keys { byFirst[k]!.sort { $0.bytes.count > $1.bytes.count } }
        addedByFirstByte = byFirst
        self.idBytes = idBytes
        specialIds = specials

        // byte -> base symbol id
        var b2id = [Int32](repeating: -1, count: 256)
        for b in 0..<256 { b2id[b] = vocab[String(Self.byteEncoder[b])] ?? -1 }
        byteToId = b2id

        // merges
        var ranks: [UInt64: (rank: Int32, id: Int32)] = [:]
        let rawMerges = model["merges"] as? [Any] ?? []
        ranks.reserveCapacity(rawMerges.count)
        for (r, m) in rawMerges.enumerated() {
            let a: String, b: String
            if let pair = m as? [String], pair.count == 2 { a = pair[0]; b = pair[1] }
            else if let s = m as? String, let sp = s.firstIndex(of: " ") {
                a = String(s[..<sp]); b = String(s[s.index(after: sp)...])
            } else { continue }
            guard let ia = vocab[a], let ib = vocab[b], let im = vocab[a + b] else { continue }
            let key = (UInt64(UInt32(bitPattern: ia)) << 32) | UInt64(UInt32(bitPattern: ib))
            if ranks[key] == nil { ranks[key] = (Int32(r), im) }
        }
        mergeRanks = ranks
        self.vocab = vocab

        // pre-tokenizer regex
        var pattern = Self.defaultPattern
        if let pre = root["pre_tokenizer"] as? [String: Any] {
            let list = (pre["pretokenizers"] as? [[String: Any]]) ?? [pre]
            for p in list where (p["type"] as? String) == "Split" {
                if let pat = p["pattern"] as? [String: Any], let rx = pat["Regex"] as? String { pattern = rx }
            }
        }
        do { regex = try NSRegularExpression(pattern: pattern) } catch {
            throw TokenizerError.load("bad pre-tokenizer regex: \(error)")
        }

        bosToken = "<s>"; eosToken = "</s>"
        bosTokenId = Int(vocab["<s>"] ?? 1)
        eosTokenId = Int(vocab["</s>"] ?? 2)
        thinkStartId = vocab["[THINK]"].map(Int.init)
        thinkEndId = vocab["[/THINK]"].map(Int.init)
        toolCallsId = vocab["[TOOL_CALLS]"].map(Int.init)
        argsId = vocab["[ARGS]"].map(Int.init)
        callIdId = vocab["[CALL_ID]"].map(Int.init)
        availableToolsId = vocab["[AVAILABLE_TOOLS]"].map(Int.init)
        availableToolsEndId = vocab["[/AVAILABLE_TOOLS]"].map(Int.init)
        toolResultsId = vocab["[TOOL_RESULTS]"].map(Int.init)
        toolResultsEndId = vocab["[/TOOL_RESULTS]"].map(Int.init)
        imageTokenId = vocab["[IMG]"].map(Int.init)
        imageBreakTokenId = vocab["[IMG_BREAK]"].map(Int.init)
        imageEndTokenId = vocab["[IMG_END]"].map(Int.init)
        var ps: [Int: String] = [:]
        for t in ["[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"] { if let id = vocab[t] { ps[Int(id)] = t } }
        parserSpecialIds = ps
    }

    public func isSpecial(_ id: Int) -> Bool { specialIds.contains(id) }
    public func tokenId(_ s: String) -> Int? { vocab[s].map(Int.init) }

    // MARK: Encoding

    /// Encode text that may contain control tokens (`[INST]`, `</s>`, ...). Only for text this app wrote itself.
    /// Use `encodeText` for anything a user, file, web page or tool supplied.
    public func encode(_ text: String, addBOS: Bool = false) -> [Int] {
        var out: [Int] = addBOS ? [bosTokenId] : []
        let bytes = Array(text.utf8)
        var segStart = 0
        var i = 0
        while i < bytes.count {
            if let cands = addedByFirstByte[bytes[i]] {
                var matched: (len: Int, id: Int)?
                for c in cands where i + c.bytes.count <= bytes.count {
                    if bytes[i..<(i + c.bytes.count)].elementsEqual(c.bytes) { matched = (c.bytes.count, c.id); break }
                }
                if let m = matched {
                    if segStart < i { encodeOrdinary(bytes[segStart..<i], into: &out) }
                    out.append(m.id)
                    i += m.len
                    segStart = i
                    continue
                }
            }
            i += 1
        }
        if segStart < bytes.count { encodeOrdinary(bytes[segStart..<bytes.count], into: &out) }
        return out
    }

    /// Encode untrusted text: a literal `</s>` or `[INST]` becomes ordinary characters, never a control token.
    public func encodeText(_ text: String) -> [Int] {
        var out: [Int] = []
        let bytes = Array(text.utf8)
        if !bytes.isEmpty { encodeOrdinary(bytes[...], into: &out) }
        return out
    }

    public func encode(_ segments: [PromptSegment]) -> [Int] {
        segments.flatMap { segment -> [Int] in
            switch segment {
            case .control(let s): return encode(s)
            case .text(let s): return encodeText(s)
            case .image: return []   // needs the model's image settings: see `encodeMultimodal`
            }
        }
    }

    private func encodeOrdinary(_ slice: ArraySlice<UInt8>, into out: inout [Int]) {
        guard let s = String(bytes: slice, encoding: .utf8) else {
            for b in slice where byteToId[Int(b)] >= 0 { out.append(Int(byteToId[Int(b)])) }
            return
        }
        let ns = s as NSString
        var last = 0
        let matches = regex.matches(in: s, range: NSRange(location: 0, length: ns.length))
        for m in matches {
            if m.range.location > last { encodePiece(ns.substring(with: NSRange(location: last, length: m.range.location - last)), into: &out) }
            if m.range.length > 0 { encodePiece(ns.substring(with: m.range), into: &out) }
            last = m.range.location + m.range.length
        }
        if last < ns.length { encodePiece(ns.substring(from: last), into: &out) }
    }

    private func encodePiece(_ piece: String, into out: inout [Int]) {
        cacheLock.lock()
        if let c = pieceCache[piece] { cacheLock.unlock(); out.append(contentsOf: c.lazy.map(Int.init)); return }
        cacheLock.unlock()
        let ids = bpe(piece)
        cacheLock.lock()
        if pieceCache.count > 200_000 { pieceCache.removeAll(keepingCapacity: true) }
        pieceCache[piece] = ids
        cacheLock.unlock()
        out.append(contentsOf: ids.lazy.map(Int.init))
    }

    private func bpe(_ piece: String) -> [Int32] {
        let utf8 = Array(piece.utf8)
        if ignoreMerges {
            var mapped = ""
            mapped.reserveCapacity(utf8.count)
            for b in utf8 { mapped.append(Self.byteEncoder[Int(b)]) }
            if let id = vocab[mapped] { return [id] }
        }
        var syms = utf8.map { byteToId[Int($0)] }.filter { $0 >= 0 }
        while syms.count > 1 {
            var bestRank = Int32.max
            var bestIdx = -1
            var bestId: Int32 = 0
            for j in 0..<(syms.count - 1) {
                let key = (UInt64(UInt32(bitPattern: syms[j])) << 32) | UInt64(UInt32(bitPattern: syms[j + 1]))
                if let r = mergeRanks[key], r.rank < bestRank { bestRank = r.rank; bestIdx = j; bestId = r.id }
            }
            if bestIdx < 0 { break }
            // merge every non-overlapping occurrence of the best pair (HF semantics)
            let a = syms[bestIdx], b = syms[bestIdx + 1]
            var merged: [Int32] = []
            merged.reserveCapacity(syms.count)
            var j = 0
            while j < syms.count {
                if j + 1 < syms.count && syms[j] == a && syms[j + 1] == b { merged.append(bestId); j += 2 }
                else { merged.append(syms[j]); j += 1 }
            }
            syms = merged
        }
        return syms
    }

    // MARK: Decoding

    public func tokenBytes(_ id: Int) -> [UInt8] { id >= 0 && id < idBytes.count ? idBytes[id] : [] }

    public func decode(_ ids: [Int], skipSpecial: Bool = false) -> String {
        var bytes: [UInt8] = []
        for id in ids where !(skipSpecial && specialIds.contains(id)) { bytes.append(contentsOf: tokenBytes(id)) }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Incremental UTF-8-safe detokenizer.
    public struct StreamDecoder {
        let tokenizer: TekkenTokenizer
        let skipSpecial: Bool
        var pending: [UInt8] = []

        public init(tokenizer: TekkenTokenizer, skipSpecial: Bool = true) {
            self.tokenizer = tokenizer; self.skipSpecial = skipSpecial
        }

        public mutating func push(_ id: Int) -> String {
            if skipSpecial && tokenizer.isSpecial(id) { return "" }
            pending.append(contentsOf: tokenizer.tokenBytes(id))
            // emit the longest valid UTF-8 prefix
            var end = pending.count
            while end > 0 {
                if let s = String(bytes: pending[0..<end], encoding: .utf8) {
                    pending.removeFirst(end)
                    return s
                }
                if pending.count - end >= 3 { break }
                end -= 1
            }
            if pending.count > 8 { let s = String(decoding: pending, as: UTF8.self); pending.removeAll(); return s }
            return ""
        }

        public mutating func flush() -> String {
            let s = String(decoding: pending, as: UTF8.self)
            pending.removeAll()
            return s
        }
    }

    // MARK: Chat template (Mistral 5)

    /// Readable form of the prompt. Don't tokenize this string: message text and control tokens look the same in it.
    public func renderChat(_ messages: [ChatMessage], reasoningEffort: ReasoningEffort = .high,
                           toolsJSON: String? = nil, continueFinalMessage: Bool = false) -> String {
        chatSegments(messages, reasoningEffort: reasoningEffort, toolsJSON: toolsJSON,
                     continueFinalMessage: continueFinalMessage).map(\.string).joined()
    }

    /// The chat template with control tokens kept apart from message, tool and reasoning text.
    public func chatSegments(_ messages: [ChatMessage], reasoningEffort: ReasoningEffort = .high,
                             toolsJSON: String? = nil, continueFinalMessage: Bool = false) -> [PromptSegment] {
        var s: [PromptSegment] = [.control(bosToken)]
        var firstUser = true
        for (i, m) in messages.enumerated() {
            switch m.role {
            case .system:
                s += [.control("[SYSTEM_PROMPT]"), .text(m.content), .control("[/SYSTEM_PROMPT]")]
            case .user:
                if firstUser {
                    if let t = toolsJSON, !t.isEmpty {
                        s += [.control("[AVAILABLE_TOOLS]"), .text(t), .control("[/AVAILABLE_TOOLS]")]
                    }
                    s.append(.control("[MODEL_SETTINGS]{\"reasoning_effort\": \"" + reasoningEffort.templateValue + "\"}[/MODEL_SETTINGS]"))
                    firstUser = false
                }
                if let extra = m.loadedToolsJSON, !extra.isEmpty {
                    s += [.control("[AVAILABLE_TOOLS]"), .text(extra), .control("[/AVAILABLE_TOOLS]")]
                }
                s += [.control("[INST]")] + bodySegments(m) + [.control("[/INST]")]
            case .assistant:
                if let r = m.reasoningContent, !r.isEmpty {
                    s += [.control("[THINK]"), .text(r), .control("[/THINK]")]
                }
                s.append(.text(m.content))
                for c in m.toolCalls {
                    s += [.control("[TOOL_CALLS]"), .text(c.name), .control("[ARGS]"), .text(c.argumentsJSON)]
                }
                if !(i == messages.count - 1 && continueFinalMessage) { s.append(.control(eosToken)) }
            case .tool:
                if let extra = m.loadedToolsJSON, !extra.isEmpty {
                    s += [.control("[AVAILABLE_TOOLS]"), .text(extra), .control("[/AVAILABLE_TOOLS]")]
                }
                s += [.control("[TOOL_RESULTS]")] + bodySegments(m) + [.control("[/TOOL_RESULTS]")]
            }
        }
        return s
    }

    private func bodySegments(_ m: ChatMessage) -> [PromptSegment] {
        guard m.hasImages else { return [.text(m.content)] }
        var out: [PromptSegment] = []
        for part in m.orderedParts {
            switch part {
            case .image(let image): out.append(.image(image))
            case .text(let t):
                if case .text(let previous)? = out.last { out[out.count - 1] = .text(previous + t) } else { out.append(.text(t)) }
            }
        }
        return out
    }

    /// `tools | tojson` exactly as the Jinja template renders it (Python `json.dumps`, key order preserved).
    public static func toolsJSON(_ tools: [JSONValue]) -> String? {
        tools.isEmpty ? nil : JSONValue.array(tools).serialized(style: .python)
    }

    public func encodeChat(_ messages: [ChatMessage], reasoningEffort: ReasoningEffort = .high,
                           toolsJSON: String? = nil) -> [Int] {
        encode(chatSegments(messages, reasoningEffort: reasoningEffort, toolsJSON: toolsJSON))
    }

    /// Token count of the shared prefix strictly before the first `.user` message's `[INST]`
    /// (`[BOS] + leading .system + [AVAILABLE_TOOLS]... + [MODEL_SETTINGS]...`).
    /// Returns `nil` when there is neither a leading `.system` message nor a non-empty `toolsJSON`.
    public func systemPrefixTokenCount(_ messages: [ChatMessage], reasoningEffort: ReasoningEffort = .high,
                                       toolsJSON: String? = nil) -> Int? {
        let hasTools = toolsJSON.map { !$0.isEmpty } ?? false
        let hasLeadingSystem = messages.first?.role == .system
        guard hasLeadingSystem || hasTools else { return nil }
        var s: [PromptSegment] = [.control(bosToken)]
        var sawFirstUser = false
        for m in messages {
            switch m.role {
            case .system:
                s += [.control("[SYSTEM_PROMPT]"), .text(m.content), .control("[/SYSTEM_PROMPT]")]
            case .user:
                if hasTools, let t = toolsJSON {
                    s += [.control("[AVAILABLE_TOOLS]"), .text(t), .control("[/AVAILABLE_TOOLS]")]
                }
                s.append(.control("[MODEL_SETTINGS]{\"reasoning_effort\": \"" + reasoningEffort.templateValue + "\"}[/MODEL_SETTINGS]"))
                sawFirstUser = true
            default:
                return nil
            }
            if sawFirstUser { break }
        }
        guard sawFirstUser else { return nil }
        return encode(s).count
    }

    /// Encode a Mistral 5 chat including Pixtral image placeholder expansion (`[IMG]` / `[IMG_BREAK]` / `[IMG_END]`).
    /// For text-only chats this produces the exact same token IDs as `encodeChat` with zero extra work.
    public func encodeMultimodalChat(_ messages: [ChatMessage], config: MistralModelConfig,
                                     reasoningEffort: ReasoningEffort = .high,
                                     toolsJSON: String? = nil,
                                     continueFinalMessage: Bool = false) throws -> MultimodalPrompt {
        try encodeMultimodal(chatSegments(messages, reasoningEffort: reasoningEffort, toolsJSON: toolsJSON,
                                          continueFinalMessage: continueFinalMessage), config: config)
    }

    /// Tokens for a prompt whose images are expanded into `[IMG]` rows, with the positions of each image.
    public func encodeMultimodal(_ segments: [PromptSegment], config: MistralModelConfig) throws -> MultimodalPrompt {
        let imgID = imageTokenId ?? config.imageTokenId
        let brkID = imageBreakTokenId ?? config.imageBreakTokenId
        let endID = imageEndTokenId ?? config.imageEndTokenId
        var tokens: [Int] = []
        var scheduled: [ScheduledImage] = []
        for segment in segments {
            guard case .image(let img) = segment else { tokens += encode([segment]); continue }
            guard config.vision != nil else { throw VisionImageError.visionUnsupported }
            let (rows, cols) = try PixtralImageProcessor.mergedGrid(for: img, config: config)
            let spanStart = tokens.count
            var positions: [Int] = []
            positions.reserveCapacity(rows * cols)
            for r in 0..<rows {
                for _ in 0..<cols {
                    positions.append(tokens.count)
                    tokens.append(imgID)
                }
                tokens.append(r == rows - 1 ? endID : brkID)
            }
            let span = MediaSpan(position: spanStart, count: tokens.count - spanStart, digest: img.digest64)
            scheduled.append(ScheduledImage(image: img, span: span, mergedRows: rows, mergedCols: cols,
                                            tokenPositions: positions))
        }
        return MultimodalPrompt(tokens: tokens, images: scheduled)
    }
}

// MARK: - Streaming [THINK] parser

/// Splits a streamed completion into reasoning (`[THINK]...[/THINK]`) and content, tolerating tags
/// split across chunks.
public struct ThinkStreamParser: Sendable {
    public enum Piece: Sendable, Equatable { case reasoning(String), content(String) }

    static let open = "[THINK]"
    static let close = "[/THINK]"
    public private(set) var inThink: Bool
    private var buffer = ""

    public init(startInThink: Bool = false) { inThink = startInThink }

    public mutating func push(_ text: String) -> [Piece] {
        buffer += text
        var out: [Piece] = []
        while true {
            let tag = inThink ? Self.close : Self.open
            if let r = buffer.range(of: tag) {
                let before = String(buffer[..<r.lowerBound])
                if !before.isEmpty { out.append(inThink ? .reasoning(before) : .content(before)) }
                buffer = String(buffer[r.upperBound...])
                inThink.toggle()
                continue
            }
            // keep a possible partial tag suffix
            var keep = 0
            for k in stride(from: min(tag.count - 1, buffer.count), to: 0, by: -1) where tag.hasPrefix(String(buffer.suffix(k))) {
                keep = k; break
            }
            let emit = String(buffer.dropLast(keep))
            if !emit.isEmpty { out.append(inThink ? .reasoning(emit) : .content(emit)) }
            buffer = String(buffer.suffix(keep))
            return out
        }
    }

    public mutating func finish() -> [Piece] {
        defer { buffer = "" }
        guard !buffer.isEmpty else { return [] }
        return [inThink ? .reasoning(buffer) : .content(buffer)]
    }
}
