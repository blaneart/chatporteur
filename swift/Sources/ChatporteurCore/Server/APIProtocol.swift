import Foundation

// Wire formats for `chatporteur-swift serve`: OpenAI Chat Completions and Anthropic Messages (Claude Code /
// OpenCode compatible). OpenAI Responses (Codex) is in `ResponsesAPI.swift`. Pure Foundation JSON, no networking, so
// every helper is unit-testable.

public struct APIRequestError: Error, LocalizedError, CustomStringConvertible, Equatable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var description: String { message }
    public var errorDescription: String? { description }
}

/// Refuses attachments that the models can't read. Without an error, the model would answer as if there were none.
func rejectUnreadable(_ type: String?) throws {
    switch type {
    case "input_audio", "audio", "audio_url":
        throw APIRequestError("The models can't listen to audio. Send it to /v1/audio/transcriptions and put the text in your message.")
    case "file", "input_file", "video", "video_url", "input_video":
        throw APIRequestError("content: \"\(type!)\" isn't supported. Send text or images")
    default: break
    }
}

/// Which tool the reply must call, if any.
public enum ToolChoice: Sendable, Equatable {
    case auto
    /// Any one of the offered tools.
    case required
    case named(String)

    /// The start of the reply that makes the model call a tool. It skips reasoning, as the hosted APIs do. The empty
    /// reasoning block matters: without it, the model writes its reasoning where the tool name belongs. A reply that
    /// continues the client's own text is already past that point.
    func forcedReply(continuing: Bool) -> [PromptSegment] {
        let start = (continuing ? "" : MistralOutputParser.thinkOpen + MistralOutputParser.thinkClose) + MistralOutputParser.toolCalls
        switch self {
        case .auto: return []
        case .required: return [.control(start)]
        case .named(let name): return [.control(start), .text(name), .control(MistralOutputParser.args)]
        }
    }

    /// Check the request's choice against the tools it offers.
    func validated(tools: [JSONValue]) throws -> ToolChoice {
        let names = tools.compactMap { $0["function"]?["name"]?.stringValue }
        switch self {
        case .auto: break
        case .required where names.isEmpty:
            throw APIRequestError("tool_choice: a tool call is required but the request has no usable tools")
        case .named(let name) where !names.contains(name):
            throw APIRequestError("tool_choice: \"\(name)\" is not one of the usable tools in this request")
        case .required, .named: break
        }
        return self
    }
}

/// A chat request normalized from either wire format.
public struct ParsedChatRequest: Sendable, Equatable {
    public var model: String?
    public var messages: [ChatMessage]
    public var maxTokens: Int
    public var temperature: Float
    public var topP: Float
    public var minP: Float = 0
    public var repetitionPenalty: Float = 1.0
    public var loopBreaker: Bool = true
    public var reasoningEffort: ReasoningEffort
    public var stream: Bool
    /// OpenAI's `stream_options.include_usage`: send the usage in a chunk of its own, after the one that ends the reply.
    public var streamsUsage: Bool = false
    /// OpenAI-only `speculative` extension (the app's MLX-server field): false = plain serial decode.
    public var speculative: Bool = true
    /// `[AVAILABLE_TOOLS]` payload: `tools | tojson` of OpenAI/Mistral `{"type": "function", "function": {...}}` tools.
    public var toolsJSON: String? = nil
    public var toolChoice: ToolChoice = .auto
    /// The visible answer ends before the first of these.
    public var stopSequences: [String] = []

    /// True if any message carries one or more image inputs.
    public var hasImages: Bool { messages.contains(where: \.hasImages) }

    /// Decoding settings every endpoint accepts beyond its own API.
    mutating func readExtensions(_ j: [String: Any]) {
        if let mp = JSONText.float(j["min_p"]) { minP = min(max(mp, 0), 1) }
        if let rp = JSONText.float(j["repetition_penalty"]) { repetitionPenalty = max(1.0, rp) }
        if let lb = j["loop_breaker"] as? Bool { loopBreaker = lb }
    }

    private var forcedReply: [PromptSegment] { toolChoice.forcedReply(continuing: messages.last?.role == .assistant) }

    /// Mistral 5 template; a trailing assistant message is continued (Anthropic "prefill"), not closed.
    private func segments(_ tok: TekkenTokenizer) -> [PromptSegment] {
        tok.chatSegments(messages, reasoningEffort: reasoningEffort, toolsJSON: toolsJSON,
                         continueFinalMessage: messages.last?.role == .assistant) + forcedReply
    }

    /// Readable prompt text, for logs and tests.
    public func renderedPrompt(_ tok: TekkenTokenizer) -> String { segments(tok).map(\.string).joined() }

    /// Mistral 5 template tokens (text-only).
    public func promptTokens(_ tok: TekkenTokenizer) -> [Int] { tok.encode(segments(tok)) }

    /// Mistral 5 multimodal prompt (expands Pixtral image spans when images are present).
    public func multimodalPrompt(_ tok: TekkenTokenizer, config: MistralModelConfig) throws -> MultimodalPrompt {
        try tok.encodeMultimodal(segments(tok), config: config)
    }

    /// The longest context the models support, so no reply needs a higher limit. The engine reserves memory for the limit
    /// it is given, and one like 10^18 would crash it.
    static let largestTokenLimit = 1_048_576

    /// Engine options for this request (both greedy and sampling keep MTP / PLD speculation).
    public func generationOptions(useMTP: Bool, usePrefixCache: Bool) -> GenerationOptions {
        let temp = max(0, temperature)
        let seed: UInt64 = temp > 0 ? UInt64.random(in: 1...UInt64.max) : 0
        let limit = min(max(1, maxTokens), Self.largestTokenLimit)
        var o = GenerationOptions(maxTokens: limit, temperature: temp, topP: topP, seed: seed,
                                  reasoningEffort: reasoningEffort, useMTP: useMTP && speculative,
                                  repetitionPenalty: max(1.0, repetitionPenalty), loopBreaker: loopBreaker, minP: minP)
        o.usePrefixCache = usePrefixCache
        if !speculative { o.usePLD = false }
        o.telemetryInterval = 0
        o.forcedOutputPrefix = forcedReply.map(\.string).joined()
        return o
    }
}

public enum JSONText {
    /// Compact JSON text of a Foundation object (`[String: Any]`, arrays, strings, numbers, `NSNull`).
    public static func encode(_ obj: Any) -> String {
        guard let d = try? JSONSerialization.data(withJSONObject: obj, options: [.withoutEscapingSlashes, .sortedKeys])
        else { return "{}" }
        return String(decoding: d, as: UTF8.self)
    }

    public static func object(_ data: Data) throws -> [String: Any] {
        guard !data.isEmpty else { throw APIRequestError("empty request body") }
        guard let o = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw APIRequestError("request body is not a JSON object")
        }
        return o
    }

    /// Fractions are cut off. A number too large for `Int` is nil.
    static func int(_ v: Any?) -> Int? {
        if let i = v as? Int { return i }
        if let d = v as? Double { return Int(exactly: d.rounded(.towardZero)) }
        if let s = v as? String { return Int(s) }
        return nil
    }

    /// `stop` / `stop_sequences`: a string or a list of strings. Empty strings are ignored.
    static func stops(_ v: Any?, field: String) throws -> [String] {
        switch v {
        case nil, is NSNull: return []
        case let s as String: return s.isEmpty ? [] : [s]
        case let a as [String]: return a.filter { !$0.isEmpty }
        default: throw APIRequestError("\(field): expected a string or an array of strings")
        }
    }

    static func float(_ v: Any?) -> Float? {
        if let d = v as? Double { return Float(d) }
        if let i = v as? Int { return Float(i) }
        if let n = v as? NSNumber { return n.floatValue }
        return nil
    }
}

/// OpenAI-style effort names mapped to the levels Mistral 5 documents: `low`, `high` and `max`.
func reasoningEffort(named s: String?) -> ReasoningEffort? {
    switch s?.lowercased() {
    case "none", "minimal", "off": return ReasoningEffort.none
    case "low": return .low
    case "medium", "high": return .high
    case "xhigh", "max": return .max
    default: return nil
    }
}

// MARK: - Anthropic Messages API

public enum AnthropicAPI {
    /// `thinking: {"type": "enabled", "budget_tokens": N}` -> Mistral 5 `reasoning_effort`
    /// (< 4096 low, otherwise high); `{"type": "disabled"}` -> none; absent -> `fallback`. A budget never selects `max`,
    /// which has to be asked for by name.
    public static func effort(thinking: Any?, fallback: ReasoningEffort) -> ReasoningEffort {
        guard let t = thinking as? [String: Any] else { return fallback }
        switch t["type"] as? String {
        case "disabled": return .none
        case "enabled", "adaptive":
            guard let b = JSONText.int(t["budget_tokens"]) else { return .high }
            return b < 4096 ? .low : .high
        default: return fallback
        }
    }

    /// The effort level a request asks for. A name in `reasoning_effort` (an extension of this server) or `output_config`
    /// is more specific than a thinking budget, but `output_config` doesn't turn disabled thinking back on.
    static func effort(request j: [String: Any], fallback: ReasoningEffort) -> ReasoningEffort {
        if let e = reasoningEffort(named: j["reasoning_effort"] as? String) { return e }
        let thinking = effort(thinking: j["thinking"], fallback: fallback)
        if (j["thinking"] as? [String: Any])?["type"] as? String == "disabled" { return thinking }
        return reasoningEffort(named: (j["output_config"] as? [String: Any])?["effort"] as? String) ?? thinking
    }

    /// `max_tokens`, or `fallback` if the request has none. As in Anthropic's API, there is no value for "no limit".
    static func maxTokens(_ v: Any?, fallback: Int) throws -> Int {
        if v == nil || v is NSNull { return fallback }
        guard let n = JSONText.int(v), n >= 1 else { throw APIRequestError("max_tokens: expected an integer of at least 1") }
        return n
    }

    /// Text of a `string | [{"type": "text", "text": ...}]` field (system prompt or plain text fallback).
    static func text(_ v: Any?) -> String {
        if let s = v as? String { return s }
        guard let blocks = v as? [[String: Any]] else { return "" }
        return blocks.compactMap { b -> String? in
            switch b["type"] as? String {
            case "text": return b["text"] as? String
            case "image", "document": return "[\(b["type"] as! String) omitted]"
            default: return nil
            }
        }.joined(separator: "\n\n")
    }

    /// Text of the `system` field. Claude Code puts a block for Anthropic's accounting first, and it differs in every
    /// conversation. In the prompt it would keep conversations from sharing the cached system prompt and tools behind it.
    static func systemText(_ v: Any?) -> String {
        guard let blocks = v as? [[String: Any]] else { return text(v) }
        return text(blocks.filter { ($0["text"] as? String)?.hasPrefix("x-anthropic-billing-header:") != true })
    }

    /// A turn, its place in the request, and any folded system text or deferred tools belonging to it.
    private typealias Turn = (index: Int, message: [String: Any], notes: [String], loadedTools: [JSONValue])

    /// Moves the text and `tool_addition` blocks of `role: "system"` messages to where the chat template has room for them.
    /// Before the first turn, text joins the system prompt and added tools join the initial tool list. Later, they attach to
    /// the user turn the message follows, or else the one it precedes.
    static func foldSystemMessages(_ messages: [[String: Any]], tools: RequestTools)
        -> (system: [String], leadingTools: [JSONValue], turns: [(index: Int, message: [String: Any], loadedTools: [JSONValue])]) {
        var system: [String] = [], leadingTools: [JSONValue] = [], turns: [Turn] = []
        var waitingNotes: [String] = [], waitingTools: [JSONValue] = []   // system content following a reply
        for (i, m) in messages.enumerated() {
            switch m["role"] as? String {
            case "system":
                let t = text(m["content"])
                let lt = tools.loadedEntries(by: m["content"])
                if t.isEmpty && lt.isEmpty { continue }   // e.g. effort-only system message
                if turns.isEmpty {
                    if !t.isEmpty { system.append(t) }
                    leadingTools.append(contentsOf: lt)
                } else if turns.last?.message["role"] as? String == "user" {
                    if !t.isEmpty { turns[turns.count - 1].notes.append(t) }
                    turns[turns.count - 1].loadedTools.append(contentsOf: lt)
                } else {
                    if !t.isEmpty { waitingNotes.append(t) }
                    waitingTools.append(contentsOf: lt)
                }
            case "user":
                turns.append((i, m, waitingNotes, waitingTools))
                waitingNotes = []; waitingTools = []
            default:
                if !waitingNotes.isEmpty || !waitingTools.isEmpty {
                    turns.append((i, ["role": "user", "content": [[String: Any]]()], waitingNotes, waitingTools))
                }
                waitingNotes = []; waitingTools = []
                turns.append((i, m, [], []))
            }
        }
        if !waitingNotes.isEmpty || !waitingTools.isEmpty {
            turns.append((messages.count, ["role": "user", "content": [[String: Any]]()], waitingNotes, waitingTools))
        }
        return (system, leadingTools, turns.map { ($0.index, addNotes($0.notes, to: $0.message), $0.loadedTools) })
    }

    /// Puts system text behind the tool results of a user turn and ahead of the user's own words, in the tags Claude Code
    /// uses itself when a server rejects the system role.
    private static func addNotes(_ notes: [String], to message: [String: Any]) -> [String: Any] {
        let content = message["content"]
        guard !notes.isEmpty, var blocks = (content as? String).map({ [["type": "text", "text": $0]] }) ?? content as? [[String: Any]]
        else { return message }
        let start = blocks.lastIndex { $0["type"] as? String == "tool_result" }.map { $0 + 1 } ?? 0
        blocks.insert(contentsOf: notes.map { ["type": "text", "text": "<system-reminder>\n\($0)\n</system-reminder>"] }, at: start)
        return message.merging(["content": blocks]) { $1 }
    }

    /// Parse an Anthropic `{"type": "image", "source": {"type": "base64"|"url", ...}}` content block.
    static func parseImageBlock(_ b: [String: Any]) throws -> ImageInput {
        guard let src = b["source"] as? [String: Any], let kind = src["type"] as? String else {
            throw APIRequestError("image block: missing source object")
        }
        do {
            switch kind {
            case "base64":
                guard let data = src["data"] as? String else { throw APIRequestError("image source: missing base64 data") }
                return try ImageFetcher.decodeBase64(data, mediaType: src["media_type"] as? String)
            case "url":
                guard let url = src["url"] as? String else { throw APIRequestError("image source: missing url") }
                return try ImageFetcher.load(urlString: url)
            default:
                throw APIRequestError("image source: unsupported type \"\(kind)\"")
            }
        } catch let e as APIRequestError {
            throw e
        } catch {
            throw APIRequestError("\(error)")
        }
    }

    /// Parse text and image blocks inside a `tool_result` content field.
    static func parseToolResultContent(_ v: Any?, isError: Bool) throws -> (text: String, parts: [ChatContentPart]?) {
        if let s = v as? String {
            return (isError ? "Error: " + s : s, nil)
        }
        guard let blocks = v as? [[String: Any]] else {
            return (isError ? "Error: " : "", nil)
        }
        var parts: [ChatContentPart] = []
        var textSegments: [String] = []
        var hasImg = false
        if isError {
            parts.append(.text("Error: "))
        }
        for b in blocks {
            switch b["type"] as? String {
            case "text":
                if let t = b["text"] as? String {
                    if !textSegments.isEmpty && !hasImg { parts.append(.text("\n\n")) }
                    else if !parts.isEmpty && !(isError && parts.count == 1) { parts.append(.text("\n\n")) }
                    parts.append(.text(t))
                    textSegments.append(t)
                }
            case "image":
                let img = try parseImageBlock(b)
                parts.append(.image(img))
                hasImg = true
            case "document":
                let t = "[document omitted]"
                if !parts.isEmpty && !(isError && parts.count == 1) { parts.append(.text("\n\n")) }
                parts.append(.text(t))
                textSegments.append(t)
            default: break
            }
        }
        let joined = (isError ? "Error: " : "") + textSegments.joined(separator: "\n\n")
        return (joined, hasImg ? parts : nil)
    }

    /// Anthropic `tools: [{name, description, input_schema}]` -> Mistral/OpenAI function tools (key order preserved).
    /// Server tools (`web_search_*`, `bash_*`, … without `input_schema`) are not executable here and are dropped.
    public static func mistralTools(_ tools: JSONValue?) -> [JSONValue] {
        guard let list = tools?.arrayValue else { return [] }
        var out: [JSONValue] = []
        for t in list {
            guard let name = t["name"]?.stringValue else { continue }
            let type = t["type"]?.stringValue
            if t["input_schema"] == nil, type != nil, type != "custom" { continue }
            var fn: [(String, JSONValue)] = [("name", .string(name))]
            if let d = t["description"]?.stringValue, !d.isEmpty { fn.append(("description", .string(d))) }
            fn.append(("parameters", t["input_schema"] ?? .object([("type", .string("object")), ("properties", .object([]))])))
            out.append(.object([("type", .string("function")), ("function", .object(fn))]))
        }
        return out
    }

    /// The tools of a request. Clients such as Claude Code load most of theirs on demand (`defer_loading`). Those stay out of
    /// the initial `[AVAILABLE_TOOLS]` list and are introduced in native `[AVAILABLE_TOOLS]` blocks right where `tool_reference`
    /// or `tool_addition` loads them — keeping the earlier prompt prefix unchanged and cached.
    struct RequestTools {
        /// Every usable tool in Mistral's format.
        let all: [JSONValue]
        /// Tools placed in the initial `[AVAILABLE_TOOLS]` block at the start of the prompt.
        let listed: [JSONValue]
        /// Names already present in `listed`.
        let listedNames: Set<String>
        /// Disabled when `tool_choice` is `"none"`.
        let enabled: Bool

        init(_ tools: JSONValue?, enabled: Bool) {
            self.enabled = enabled
            all = enabled ? mistralTools(tools) : []
            let entries = enabled ? (tools?.arrayValue ?? []) : []
            // Anthropic's own hosted tool search can't run here, so nothing would ever load the tools behind it.
            let hosted = entries.contains { $0["type"]?.stringValue?.hasPrefix("tool_search_tool_") == true }
            let deferred = Set(entries.filter { $0["defer_loading"] == .bool(true) }.compactMap { $0["name"]?.stringValue })
            listed = hosted ? all : all.filter { !deferred.contains($0["function"]?["name"]?.stringValue ?? "") }
            listedNames = Set(listed.compactMap { $0["function"]?["name"]?.stringValue })
        }

        /// Tool definitions loaded by `tool_reference` (in a tool result) or `tool_addition` (in a system message).
        func loadedEntries(by content: Any?) -> [JSONValue] {
            guard enabled else { return [] }
            let blocks = (content as? [[String: Any]] ?? []).compactMap { b -> [String: Any]? in
                b["type"] as? String == "tool_addition" ? b["tool"] as? [String: Any] : b
            }
            return blocks.flatMap { b -> [JSONValue] in
                switch b["type"] as? String {
                case "tool_reference":
                    let name = b["tool_name"] as? String ?? b["name"] as? String
                    return all.filter { $0["function"]?["name"]?.stringValue == name }
                case "tool_definition":
                    return mistralTools(b["definition"].map { .array([.from(foundation: $0)]) })
                default:
                    return []
                }
            }
        }
    }

    /// `toolu_` id for a model tool call.
    public static func toolUseID(_ c: ToolCall) -> String {
        if c.id.hasPrefix("toolu_") { return c.id }
        return "toolu_" + (c.id.hasPrefix("call_") ? String(c.id.dropFirst(5)) : c.id)
    }

    /// Normalize a `/v1/messages` (or `/v1/messages/count_tokens`) body.
    public static func parseRequest(_ body: Data, defaultEffort: ReasoningEffort = .high,
                                     defaultMaxTokens: Int = 4096) throws -> ParsedChatRequest {
        let j = try JSONText.object(body)
        let oj = JSONValue.parse(body)
        var out: [ChatMessage] = []
        guard let msgs = j["messages"] as? [[String: Any]], !msgs.isEmpty else {
            throw APIRequestError("messages: expected a non-empty array")
        }
        let choice = try toolChoice(j["tool_choice"])
        let tools = RequestTools(oj?["tools"], enabled: choice != nil)
        let (leading, leadingTools, turns) = foldSystemMessages(msgs, tools: tools)
        guard !turns.isEmpty else { throw APIRequestError("messages: expected a user message") }
        let system = ([systemText(j["system"])] + leading).filter { !$0.isEmpty }.joined(separator: "\n\n")
        if !system.isEmpty { out.append(.system(system)) }
        var loadedToolNames = Set(leadingTools.compactMap { $0["function"]?["name"]?.stringValue })
        for (i, m, turnLoadedTools) in turns {
            let role = m["role"] as? String
            let content = m["content"]
            switch role {
            case "user":
                loadedToolNames.formUnion(turnLoadedTools.compactMap { $0["function"]?["name"]?.stringValue })
                var pendingLoadedTools = turnLoadedTools
                if let s = content as? String {
                    out.append(.user(s, loadedToolsJSON: TekkenTokenizer.toolsJSON(pendingLoadedTools)))
                    continue
                }
                guard let blocks = content as? [[String: Any]] else { throw APIRequestError("messages[\(i)].content: expected string or blocks") }
                var pendingParts: [ChatContentPart] = []
                var pendingTextCount = 0
                var pendingHasImage = false
                var lastToolResultIndex: Int? = nil
                var lastToolLoaded: [JSONValue] = []
                func flushPendingUser(attachLoadedTools: Bool) {
                    guard !pendingParts.isEmpty else { return }
                    let extraJSON = attachLoadedTools ? TekkenTokenizer.toolsJSON(pendingLoadedTools) : nil
                    if attachLoadedTools { pendingLoadedTools = [] }
                    if pendingHasImage {
                        out.append(.user(parts: pendingParts, loadedToolsJSON: extraJSON))
                    } else {
                        let s = pendingParts.compactMap { if case .text(let t) = $0 { return t }; return nil }.joined()
                        out.append(.user(s, loadedToolsJSON: extraJSON))
                    }
                    pendingParts.removeAll(keepingCapacity: true)
                    pendingTextCount = 0
                    pendingHasImage = false
                }
                for b in blocks {
                    switch b["type"] as? String {
                    case "tool_result":
                        flushPendingUser(attachLoadedTools: false)
                        let isErr = b["is_error"] as? Bool == true
                        let (r, rParts) = try parseToolResultContent(b["content"], isError: isErr)
                        let loaded = isErr ? [] : tools.loadedEntries(by: b["content"])
                        loadedToolNames.formUnion(loaded.compactMap { $0["function"]?["name"]?.stringValue })
                        lastToolResultIndex = out.count
                        lastToolLoaded = loaded
                        out.append(.tool(r, callID: b["tool_use_id"] as? String, parts: rParts,
                                         loadedToolsJSON: TekkenTokenizer.toolsJSON(loaded)))
                    case "text":
                        if let t = b["text"] as? String {
                            if pendingTextCount > 0 && !pendingHasImage { pendingParts.append(.text("\n\n")) }
                            else if case .text = pendingParts.last { pendingParts.append(.text("\n\n")) }
                            pendingParts.append(.text(t))
                            pendingTextCount += 1
                        }
                    case "image":
                        let img = try parseImageBlock(b)
                        pendingParts.append(.image(img))
                        pendingHasImage = true
                    case "document":
                        if case .text = pendingParts.last { pendingParts.append(.text("\n\n")) }
                        pendingParts.append(.text("[document omitted]"))
                        pendingTextCount += 1
                    default: try rejectUnreadable(b["type"] as? String)
                    }
                }
                flushPendingUser(attachLoadedTools: true)
                if !pendingLoadedTools.isEmpty {
                    if let idx = lastToolResultIndex {
                        out[idx].loadedToolsJSON = TekkenTokenizer.toolsJSON(lastToolLoaded + pendingLoadedTools)
                    } else {
                        out.append(.user("", loadedToolsJSON: TekkenTokenizer.toolsJSON(pendingLoadedTools)))
                    }
                }
            case "assistant":
                if let s = content as? String { out.append(.assistant(s)); continue }
                guard let blocks = content as? [[String: Any]] else { throw APIRequestError("messages[\(i)].content: expected string or blocks") }
                var textParts = "", reasoning = ""
                var calls: [ToolCall] = []
                for (k, b) in blocks.enumerated() {
                    switch b["type"] as? String {
                    case "text": textParts += b["text"] as? String ?? ""
                    case "thinking": reasoning += b["thinking"] as? String ?? ""
                    case "tool_use":
                        // `input | tojson` (Python json.dumps, original key order) like the Jinja template
                        let ordered = oj?["messages"]?[i]?["content"]?[k]?["input"]
                        let args = ordered?.serialized(style: .python)
                            ?? b["input"].map { JSONValue.from(foundation: $0).serialized(style: .python) } ?? "{}"
                        calls.append(ToolCall(id: b["id"] as? String ?? ToolCall.newID(prefix: "toolu_"),
                                              name: b["name"] as? String ?? "tool", argumentsJSON: args))
                    default: break   // redacted_thinking, server tool blocks
                    }
                }
                out.append(.assistant(textParts, reasoning: reasoning.isEmpty ? nil : reasoning, toolCalls: calls))
            default:
                throw APIRequestError("messages[\(i)].role: expected \"user\", \"assistant\" or \"system\"")
            }
        }
        var r = ParsedChatRequest(model: j["model"] as? String, messages: out,
                                  maxTokens: try maxTokens(j["max_tokens"], fallback: defaultMaxTokens),
                                  temperature: JSONText.float(j["temperature"]) ?? 0, topP: JSONText.float(j["top_p"]) ?? 1,
                                  reasoningEffort: effort(request: j, fallback: defaultEffort), stream: j["stream"] as? Bool ?? false)
        r.readExtensions(j)
        r.stopSequences = try JSONText.stops(j["stop_sequences"], field: "stop_sequences")
        if let choice {
            r.toolChoice = try choice.validated(tools: tools.all)
            var listed = tools.listed
            var listedNames = tools.listedNames
            for t in leadingTools {
                let name = t["function"]?["name"]?.stringValue ?? ""
                if !listedNames.contains(name) { listed.append(t); listedNames.insert(name) }
            }
            // If the caller forces a deferred tool before any `tool_reference`/`tool_addition` loaded it, expose its schema.
            if case .named(let forced) = choice, !listedNames.contains(forced), !loadedToolNames.contains(forced) {
                listed.append(contentsOf: tools.all.filter { $0["function"]?["name"]?.stringValue == forced })
            }
            r.toolsJSON = TekkenTokenizer.toolsJSON(listed)
        }
        return r
    }

    /// `{"type": "auto" | "any" | "tool" | "none", "name": …}`. Nil means the model gets no tools.
    static func toolChoice(_ v: Any?) throws -> ToolChoice? {
        if v == nil || v is NSNull { return .auto }
        let choice = v as? [String: Any]
        switch choice?["type"] as? String {
        case "auto": return .auto
        case "any": return .required
        case "none": return nil
        case "tool":
            guard let name = choice?["name"] as? String else { throw APIRequestError("tool_choice.name: expected a tool name") }
            return .named(name)
        default: throw APIRequestError("tool_choice.type: expected \"auto\", \"any\", \"tool\" or \"none\"")
        }
    }

    public static func stopReason(_ f: FinishReason) -> String {
        switch f {
        case .eos, .cancelled: return "end_turn"
        case .maxTokens, .contextFull: return "max_tokens"
        case .toolCalls: return "tool_use"
        }
    }

    /// `{"type": "tool_use", "id": "toolu_…", "name": …, "input": {…}}`
    public static func toolUseBlock(_ c: ToolCall) -> [String: Any] {
        ["type": "tool_use", "id": toolUseID(c), "name": c.name, "input": c.argumentsObject]
    }

    static let signature = "chatporteur-local"

    public static func usage(input: Int, output: Int, cached: Int) -> [String: Any] {
        ["input_tokens": max(0, input - cached), "output_tokens": output, "cache_read_input_tokens": cached,
         "cache_creation_input_tokens": 0]
    }

    /// Non-streaming `message` object.
    public static func message(id: String, model: String, reasoning: String, text: String, toolCalls: [ToolCall] = [],
                               stopReason: String, stopSequence: String? = nil, inputTokens: Int, outputTokens: Int,
                               cachedTokens: Int = 0) -> [String: Any] {
        var content: [[String: Any]] = []
        if !reasoning.isEmpty { content.append(["type": "thinking", "thinking": reasoning, "signature": signature]) }
        let visible = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if toolCalls.isEmpty || !visible.isEmpty { content.append(["type": "text", "text": toolCalls.isEmpty ? text : visible]) }
        content.append(contentsOf: toolCalls.map(toolUseBlock))
        return ["id": id, "type": "message", "role": "assistant", "model": model, "content": content,
                "stop_reason": stopSequence == nil ? stopReason : "stop_sequence", "stop_sequence": stopSequence ?? NSNull(),
                "usage": usage(input: inputTokens, output: outputTokens, cached: cachedTokens)]
    }

    public static func error(_ type: String, _ message: String) -> [String: Any] {
        ["type": "error", "error": ["type": type, "message": message]]
    }

    /// Keeps the connection open while the model reads a long prompt.
    static let ping = sse("ping", ["type": "ping"])

    /// `event: <name>\ndata: <json>\n\n`
    public static func sse(_ event: String, _ data: [String: Any]) -> String {
        "event: \(event)\ndata: \(JSONText.encode(data))\n\n"
    }

    /// Incremental Anthropic SSE: `message_start`, then `thinking` / `text` content blocks
    /// (`content_block_start` -> `*_delta`... -> `content_block_stop`), then `message_delta` + `message_stop`.
    public struct StreamEncoder: Sendable {
        public let id: String
        public let model: String
        public let inputTokens: Int
        private var index = -1
        private var open: String?
        private var finished = false
        /// Whitespace-only text held back until real text arrives (dropped before a tool_use block).
        private var pendingWhitespace = ""
        public private(set) var toolUseCount = 0

        public init(id: String, model: String, inputTokens: Int) {
            self.id = id; self.model = model; self.inputTokens = inputTokens
        }

        public func start() -> String {
            sse("message_start", ["type": "message_start", "message": [
                "id": id, "type": "message", "role": "assistant", "model": model, "content": [] as [Any],
                "stop_reason": NSNull(), "stop_sequence": NSNull(),
                "usage": usage(input: inputTokens, output: 0, cached: 0)] as [String: Any]])
        }

        private mutating func ensure(_ kind: String) -> String {
            if open == kind { return "" }
            var s = close()
            index += 1
            open = kind
            let block: [String: Any] = kind == "thinking" ? ["type": "thinking", "thinking": "", "signature": ""]
                                                          : ["type": "text", "text": ""]
            s += sse("content_block_start", ["type": "content_block_start", "index": index, "content_block": block])
            return s
        }

        private mutating func close() -> String {
            guard let k = open else { return "" }
            open = nil
            var s = ""
            if k == "thinking" {
                s += sse("content_block_delta", ["type": "content_block_delta", "index": index,
                                                 "delta": ["type": "signature_delta", "signature": signature]])
            }
            return s + sse("content_block_stop", ["type": "content_block_stop", "index": index])
        }

        public mutating func reasoning(_ t: String) -> String {
            guard !t.isEmpty, !finished else { return "" }
            return ensure("thinking") + sse("content_block_delta", ["type": "content_block_delta", "index": index,
                                                                    "delta": ["type": "thinking_delta", "thinking": t]])
        }

        public mutating func text(_ t: String) -> String {
            guard !t.isEmpty, !finished else { return "" }
            if open != "text" && t.allSatisfy(\.isWhitespace) { pendingWhitespace += t; return "" }
            let body = pendingWhitespace + t
            pendingWhitespace = ""
            return ensure("text") + sse("content_block_delta", ["type": "content_block_delta", "index": index,
                                                                "delta": ["type": "text_delta", "text": body]])
        }

        /// A complete tool call: `content_block_start` (`tool_use`, `input: {}`) -> `input_json_delta` -> stop.
        public mutating func toolUse(_ c: ToolCall) -> String {
            guard !finished else { return "" }
            pendingWhitespace = ""
            var s = close()
            index += 1
            toolUseCount += 1
            s += sse("content_block_start", ["type": "content_block_start", "index": index,
                                             "content_block": ["type": "tool_use", "id": toolUseID(c), "name": c.name,
                                                               "input": [String: Any]()] as [String: Any]])
            s += sse("content_block_delta", ["type": "content_block_delta", "index": index,
                                             "delta": ["type": "input_json_delta", "partial_json": c.argumentsObjectJSON]])
            return s + sse("content_block_stop", ["type": "content_block_stop", "index": index])
        }

        public mutating func finish(stopReason: String, stopSequence: String? = nil, outputTokens: Int,
                                    cachedTokens: Int = 0) -> String {
            guard !finished else { return "" }
            var s = ""
            if index < 0 { s += ensure("text") }   // always at least one (possibly empty) text block
            s += close()
            finished = true
            s += sse("message_delta", ["type": "message_delta",
                                       "delta": ["stop_reason": stopSequence == nil ? stopReason : "stop_sequence",
                                                 "stop_sequence": stopSequence ?? NSNull()] as [String: Any],
                                       "usage": usage(input: inputTokens, output: outputTokens, cached: cachedTokens)])
            return s + sse("message_stop", ["type": "message_stop"])
        }
    }
}

// MARK: - OpenAI Chat Completions

public enum OpenAIAPI {
    /// Parse OpenAI `content` (`string` or `[{"type": "text"|"image_url"|"input_image"|"image", ...}]`).
    static func parseContent(_ v: Any?) throws -> (text: String, parts: [ChatContentPart]?) {
        if let s = v as? String { return (s, nil) }
        guard let blocks = v as? [[String: Any]] else { return ("", nil) }
        var parts: [ChatContentPart] = []
        var textOnly: [String] = []
        var hasImage = false
        for b in blocks {
            switch b["type"] as? String {
            case "text", "input_text":
                if let t = b["text"] as? String {
                    if case .text = parts.last { parts.append(.text("\n\n")) }
                    parts.append(.text(t))
                    textOnly.append(t)
                }
            case "image_url":
                let urlStr: String?
                if let obj = b["image_url"] as? [String: Any] { urlStr = obj["url"] as? String }
                else { urlStr = b["image_url"] as? String }
                guard let urlStr else { throw APIRequestError("image_url block: missing url") }
                do {
                    parts.append(.image(try ImageFetcher.load(urlString: urlStr)))
                    hasImage = true
                } catch {
                    throw APIRequestError("\(error)")
                }
            case "input_image":
                let urlStr = (b["image_url"] as? String) ?? (b["url"] as? String)
                guard let urlStr else { throw APIRequestError("input_image block: missing image_url") }
                do {
                    parts.append(.image(try ImageFetcher.load(urlString: urlStr)))
                    hasImage = true
                } catch {
                    throw APIRequestError("\(error)")
                }
            case "image":
                if b["source"] != nil {
                    parts.append(.image(try AnthropicAPI.parseImageBlock(b)))
                    hasImage = true
                } else if let urlStr = (b["url"] as? String) ?? ((b["image_url"] as? [String: Any])?["url"] as? String) {
                    do {
                        parts.append(.image(try ImageFetcher.load(urlString: urlStr)))
                        hasImage = true
                    } catch {
                        throw APIRequestError("\(error)")
                    }
                } else {
                    throw APIRequestError("image block: missing url or source")
                }
            case "document":
                if case .text = parts.last { parts.append(.text("\n\n")) }
                parts.append(.text("[document omitted]"))
                textOnly.append("[document omitted]")
            default:
                try rejectUnreadable(b["type"] as? String)
            }
        }
        return (textOnly.joined(separator: "\n\n"), hasImage ? parts : nil)
    }

    public static func parseRequest(_ body: Data, defaultEffort: ReasoningEffort = .high,
                                     defaultMaxTokens: Int = 4096) throws -> ParsedChatRequest {
        let j = try JSONText.object(body)
        let oj = JSONValue.parse(body)
        guard let msgs = j["messages"] as? [[String: Any]], !msgs.isEmpty else {
            throw APIRequestError("messages: expected a non-empty array")
        }
        var out: [ChatMessage] = []
        for (i, m) in msgs.enumerated() {
            switch m["role"] as? String {
            case "system", "developer":
                out.append(.system(AnthropicAPI.text(m["content"])))
            case "user":
                let (content, parts) = try parseContent(m["content"])
                if let parts { out.append(.user(parts: parts)) } else { out.append(.user(content)) }
            case "assistant":
                let content = AnthropicAPI.text(m["content"])
                var calls: [ToolCall] = []
                for (k, c) in ((m["tool_calls"] as? [[String: Any]]) ?? []).enumerated() {
                    let fn = c["function"] as? [String: Any] ?? c
                    // string arguments verbatim; object arguments `| tojson` in their original key order
                    let ordered = oj?["messages"]?[i]?["tool_calls"]?[k]
                    let orderedArgs = (ordered?["function"] ?? ordered)?["arguments"]
                    let args = fn["arguments"] as? String
                        ?? orderedArgs?.serialized(style: .python)
                        ?? fn["arguments"].map { JSONValue.from(foundation: $0).serialized(style: .python) } ?? "{}"
                    calls.append(ToolCall(id: c["id"] as? String ?? ToolCall.newID(), name: fn["name"] as? String ?? "tool",
                                          argumentsJSON: args))
                }
                let r = (m["reasoning_content"] as? String) ?? (m["reasoning"] as? String)
                out.append(.assistant(content, reasoning: r?.isEmpty == false ? r : nil, toolCalls: calls))
            case "tool":
                let (content, parts) = try parseContent(m["content"])
                out.append(.tool(content, callID: m["tool_call_id"] as? String, parts: parts))
            default: throw APIRequestError("messages[\(i)].role: unsupported")
            }
        }
        let effort = reasoningEffort(named: j["reasoning_effort"] as? String) ?? defaultEffort
        // Some clients send -1 for "no limit". Like any limit below 1, it counts as not set.
        let limit = [j["max_completion_tokens"], j["max_tokens"]].lazy.compactMap(JSONText.int).first { $0 >= 1 }
        var r = ParsedChatRequest(model: j["model"] as? String, messages: out, maxTokens: limit ?? defaultMaxTokens,
                                  temperature: JSONText.float(j["temperature"]) ?? 0, topP: JSONText.float(j["top_p"]) ?? 1,
                                  reasoningEffort: effort, stream: j["stream"] as? Bool ?? false)
        r.readExtensions(j)
        r.streamsUsage = (j["stream_options"] as? [String: Any])?["include_usage"] as? Bool ?? false
        if let s = j["speculative"] as? Bool { r.speculative = s }
        r.stopSequences = try JSONText.stops(j["stop"], field: "stop")
        if let choice = try toolChoice(j["tool_choice"]) {
            let tools = functionTools(oj?["tools"])
            r.toolChoice = try choice.validated(tools: tools)
            r.toolsJSON = TekkenTokenizer.toolsJSON(tools)
        }
        return r
    }

    /// `"auto" | "required" | "none"` or `{"type": "function", "function": {"name": …}}`. Nil means the model gets no
    /// tools.
    static func toolChoice(_ v: Any?) throws -> ToolChoice? {
        if v == nil || v is NSNull { return .auto }
        switch v as? String {
        case "auto": return .auto
        case "required": return .required
        case "none": return nil
        default: break
        }
        guard let choice = v as? [String: Any], choice["type"] as? String == "function",
              let name = (choice["function"] as? [String: Any])?["name"] as? String else {
            throw APIRequestError("tool_choice: expected \"auto\", \"required\", \"none\" or a function to call")
        }
        return .named(name)
    }

    /// OpenAI `tools` are already Mistral's format; keep `function` tools verbatim (key order preserved).
    public static func functionTools(_ tools: JSONValue?) -> [JSONValue] {
        (tools?.arrayValue ?? []).filter { t in
            let type = t["type"]?.stringValue ?? "function"
            return type == "function" && t["function"]?["name"]?.stringValue != nil
        }
    }

    public static func finishReason(_ f: FinishReason) -> String {
        switch f {
        case .eos, .cancelled: return "stop"
        case .maxTokens, .contextFull: return "length"
        case .toolCalls: return "tool_calls"
        }
    }

    /// `{"id", "type": "function", "function": {"name", "arguments"}}` (+ `index` for stream deltas).
    public static func toolCallObject(_ c: ToolCall, index: Int? = nil) -> [String: Any] {
        var o: [String: Any] = ["id": c.id, "type": "function",
                                "function": ["name": c.name, "arguments": c.argumentsObjectJSON]]
        if let i = index { o["index"] = i }
        return o
    }

    /// `timings` object (same keys as the Python server's `SpeculativeStats.to_dict()`).
    public static func timings(_ t: TelemetrySnapshot) -> [String: Any] {
        var out: [String: Any] = [
            "prompt_tokens": t.promptTokens, "cached_prefix_tokens": t.cachedPrefixTokens, "generated_tokens": t.generatedTokens,
            "prefill_ms": t.prefillSeconds * 1000, "decode_ms": t.decodeSeconds * 1000, "ttft_ms": t.prefillSeconds * 1000,
            "prefill_tps": t.prefillTokensPerSecond, "decode_tps": t.decodeTokensPerSecond, "tokens_per_round": t.tokensPerRound,
            "acceptance_rate": t.speculativeAcceptanceRate, "proposed_draft_tokens": t.mtpDrafted + t.pldDrafted,
            "accepted_draft_tokens": t.mtpAccepted + t.pldAccepted, "verification_rounds": t.verifyRounds,
        ]
        if t.imageCount > 0 {
            out["image_count"] = t.imageCount
            out["vision_encode_ms"] = t.visionEncodeSeconds * 1000
        }
        return out
    }

    public static func usage(_ t: TelemetrySnapshot) -> [String: Any] {
        ["prompt_tokens": t.promptTokens, "completion_tokens": t.generatedTokens, "total_tokens": t.promptTokens + t.generatedTokens,
         "prompt_tokens_details": ["cached_tokens": t.cachedPrefixTokens]]
    }

    public static func chunk(id: String, model: String, created: Int, role: Bool = false, content: String? = nil,
                             reasoning: String? = nil, toolCall: (index: Int, call: ToolCall)? = nil,
                             finishReason: String? = nil) -> [String: Any] {
        var delta: [String: Any] = [:]
        if role { delta["role"] = "assistant" }
        if let c = content { delta["content"] = c }
        if let r = reasoning { delta["reasoning_content"] = r }
        if let t = toolCall { delta["tool_calls"] = [toolCallObject(t.call, index: t.index)] }
        return ["id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [["index": 0, "delta": delta, "finish_reason": finishReason ?? NSNull()] as [String: Any]]]
    }

    /// The last chunk of a stream with `include_usage`. It has no choices.
    public static func usageChunk(id: String, model: String, created: Int, telemetry t: TelemetrySnapshot) -> [String: Any] {
        ["id": id, "object": "chat.completion.chunk", "created": created, "model": model, "choices": [Any](), "usage": usage(t)]
    }

    public static func completion(id: String, model: String, created: Int, content: String, reasoning: String,
                                  toolCalls: [ToolCall] = [], finishReason: String,
                                  telemetry t: TelemetrySnapshot) -> [String: Any] {
        var msg: [String: Any] = ["role": "assistant", "content": content]
        if !reasoning.isEmpty { msg["reasoning_content"] = reasoning }
        if !toolCalls.isEmpty {
            let visible = content.trimmingCharacters(in: .whitespacesAndNewlines)
            msg["content"] = visible.isEmpty ? NSNull() : visible as Any
            msg["tool_calls"] = toolCalls.map { toolCallObject($0) }
        }
        return ["id": id, "object": "chat.completion", "created": created, "model": model,
                "choices": [["index": 0, "message": msg, "finish_reason": finishReason] as [String: Any]],
                "usage": usage(t), "timings": timings(t)]
    }

    public static func sse(_ obj: [String: Any]) -> String { "data: \(JSONText.encode(obj))\n\n" }
    public static let done = "data: [DONE]\n\n"
    /// An SSE comment. Clients skip it, but it keeps the connection open while the model reads a long prompt.
    static let ping = ": ping\n\n"

    public static func error(_ message: String, type: String = "invalid_request_error", code: String? = nil) -> [String: Any] {
        var e = ["message": message, "type": type]
        if let code { e["code"] = code }
        return ["error": e]
    }
}
