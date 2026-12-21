import Foundation

// Wire formats for `mistral-fast-swift serve`: OpenAI Chat Completions and Anthropic Messages (Claude Code /
// OpenCode compatible). Pure Foundation JSON, no networking, so every helper is unit-testable.

public struct APIRequestError: Error, CustomStringConvertible, Equatable {
    public let message: String
    public init(_ message: String) { self.message = message }
    public var description: String { message }
}

/// A chat request normalized from either wire format.
public struct ParsedChatRequest: Sendable, Equatable {
    public var model: String?
    public var messages: [ChatMessage]
    public var maxTokens: Int
    public var temperature: Float
    public var topP: Float
    public var reasoningEffort: ReasoningEffort
    public var stream: Bool
    /// OpenAI-only `speculative` extension (the app's MLX-server field): false = plain serial decode.
    public var speculative: Bool = true
    /// `[AVAILABLE_TOOLS]` payload: `tools | tojson` of OpenAI/Mistral `{"type": "function", "function": {...}}` tools.
    public var toolsJSON: String? = nil

    /// Mistral 5 template text; a trailing assistant message is continued (Anthropic "prefill"), not closed.
    public func renderedPrompt(_ tok: TekkenTokenizer) -> String {
        tok.renderChat(messages, reasoningEffort: reasoningEffort, toolsJSON: toolsJSON,
                       continueFinalMessage: messages.last?.role == .assistant)
    }

    /// Mistral 5 template tokens.
    public func promptTokens(_ tok: TekkenTokenizer) -> [Int] { tok.encode(renderedPrompt(tok)) }

    /// Engine options for this request (greedy requests keep MTP / PLD speculation; sampling disables it).
    public func generationOptions(useMTP: Bool, usePrefixCache: Bool) -> GenerationOptions {
        var o = GenerationOptions(maxTokens: max(1, maxTokens), temperature: max(0, temperature), topP: topP,
                                  reasoningEffort: reasoningEffort, useMTP: useMTP && speculative)
        o.usePrefixCache = usePrefixCache
        if !speculative { o.usePLD = false }
        o.telemetryInterval = 0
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

    static func int(_ v: Any?) -> Int? {
        if let i = v as? Int { return i }
        if let d = v as? Double { return Int(d) }
        if let s = v as? String { return Int(s) }
        return nil
    }

    static func float(_ v: Any?) -> Float? {
        if let d = v as? Double { return Float(d) }
        if let i = v as? Int { return Float(i) }
        if let n = v as? NSNumber { return n.floatValue }
        return nil
    }
}

func reasoningEffort(named s: String?) -> ReasoningEffort? {
    switch s?.lowercased() {
    case "none", "minimal", "off": return ReasoningEffort.none
    case "low": return .low
    case "medium": return .medium
    case "high", "max", "xhigh": return .high
    default: return nil
    }
}

// MARK: - Anthropic Messages API

public enum AnthropicAPI {
    /// `thinking: {"type": "enabled", "budget_tokens": N}` -> Mistral 5 `reasoning_effort`
    /// (< 4096 low, < 16384 medium, otherwise high); `{"type": "disabled"}` -> none; absent -> `fallback`.
    public static func effort(thinking: Any?, fallback: ReasoningEffort) -> ReasoningEffort {
        guard let t = thinking as? [String: Any] else { return fallback }
        switch t["type"] as? String {
        case "disabled": return .none
        case "enabled", "adaptive":
            guard let b = JSONText.int(t["budget_tokens"]) else { return .high }
            return b < 4096 ? .low : (b < 16384 ? .medium : .high)
        default: return fallback
        }
    }

    /// Text of a `string | [{"type": "text", "text": ...}]` field.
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

    /// `toolu_` id for a model tool call.
    public static func toolUseID(_ c: ToolCall) -> String {
        if c.id.hasPrefix("toolu_") { return c.id }
        return "toolu_" + (c.id.hasPrefix("call_") ? String(c.id.dropFirst(5)) : c.id)
    }

    /// Normalize a `/v1/messages` (or `/v1/messages/count_tokens`) body.
    public static func parseRequest(_ body: Data, defaultEffort: ReasoningEffort = .medium,
                                     defaultMaxTokens: Int = 4096) throws -> ParsedChatRequest {
        let j = try JSONText.object(body)
        let oj = JSONValue.parse(body)
        var out: [ChatMessage] = []
        let system = text(j["system"])
        if !system.isEmpty { out.append(.system(system)) }
        guard let msgs = j["messages"] as? [[String: Any]], !msgs.isEmpty else {
            throw APIRequestError("messages: expected a non-empty array")
        }
        for (i, m) in msgs.enumerated() {
            let role = m["role"] as? String
            let content = m["content"]
            switch role {
            case "user":
                if let s = content as? String { out.append(.user(s)); continue }
                guard let blocks = content as? [[String: Any]] else { throw APIRequestError("messages[\(i)].content: expected string or blocks") }
                var pending: [String] = []
                for b in blocks {
                    switch b["type"] as? String {
                    case "tool_result":
                        var r = text(b["content"])
                        if b["is_error"] as? Bool == true { r = "Error: " + r }
                        out.append(.tool(r, callID: b["tool_use_id"] as? String))
                    case "text": if let t = b["text"] as? String { pending.append(t) }
                    case "image", "document": pending.append("[\(b["type"] as! String) omitted]")
                    default: break
                    }
                }
                if !pending.isEmpty { out.append(.user(pending.joined(separator: "\n\n"))) }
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
                throw APIRequestError("messages[\(i)].role: expected \"user\" or \"assistant\"")
            }
        }
        var effort = effort(thinking: j["thinking"], fallback: defaultEffort)
        if let e = reasoningEffort(named: j["reasoning_effort"] as? String) { effort = e }
        var r = ParsedChatRequest(model: j["model"] as? String, messages: out,
                                  maxTokens: JSONText.int(j["max_tokens"]) ?? defaultMaxTokens,
                                  temperature: JSONText.float(j["temperature"]) ?? 0, topP: JSONText.float(j["top_p"]) ?? 1,
                                  reasoningEffort: effort, stream: j["stream"] as? Bool ?? false)
        let choiceNone = (j["tool_choice"] as? [String: Any])?["type"] as? String == "none"
        if !choiceNone { r.toolsJSON = TekkenTokenizer.toolsJSON(mistralTools(oj?["tools"])) }
        return r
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

    static let signature = "mistral-fast-local"

    public static func usage(input: Int, output: Int, cached: Int) -> [String: Any] {
        ["input_tokens": max(0, input - cached), "output_tokens": output, "cache_read_input_tokens": cached,
         "cache_creation_input_tokens": 0]
    }

    /// Non-streaming `message` object.
    public static func message(id: String, model: String, reasoning: String, text: String, toolCalls: [ToolCall] = [],
                               stopReason: String, inputTokens: Int, outputTokens: Int, cachedTokens: Int = 0) -> [String: Any] {
        var content: [[String: Any]] = []
        if !reasoning.isEmpty { content.append(["type": "thinking", "thinking": reasoning, "signature": signature]) }
        let visible = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if toolCalls.isEmpty || !visible.isEmpty { content.append(["type": "text", "text": toolCalls.isEmpty ? text : visible]) }
        content.append(contentsOf: toolCalls.map(toolUseBlock))
        return ["id": id, "type": "message", "role": "assistant", "model": model, "content": content,
                "stop_reason": stopReason, "stop_sequence": NSNull(),
                "usage": usage(input: inputTokens, output: outputTokens, cached: cachedTokens)]
    }

    public static func error(_ type: String, _ message: String) -> [String: Any] {
        ["type": "error", "error": ["type": type, "message": message]]
    }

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

        public mutating func finish(stopReason: String, outputTokens: Int, cachedTokens: Int = 0) -> String {
            guard !finished else { return "" }
            var s = ""
            if index < 0 { s += ensure("text") }   // always at least one (possibly empty) text block
            s += close()
            finished = true
            s += sse("message_delta", ["type": "message_delta",
                                       "delta": ["stop_reason": stopReason, "stop_sequence": NSNull()] as [String: Any],
                                       "usage": usage(input: inputTokens, output: outputTokens, cached: cachedTokens)])
            return s + sse("message_stop", ["type": "message_stop"])
        }
    }
}

// MARK: - OpenAI Chat Completions

public enum OpenAIAPI {
    public static func parseRequest(_ body: Data, defaultEffort: ReasoningEffort = .medium,
                                     defaultMaxTokens: Int = 4096) throws -> ParsedChatRequest {
        let j = try JSONText.object(body)
        let oj = JSONValue.parse(body)
        guard let msgs = j["messages"] as? [[String: Any]], !msgs.isEmpty else {
            throw APIRequestError("messages: expected a non-empty array")
        }
        var out: [ChatMessage] = []
        for (i, m) in msgs.enumerated() {
            let content = AnthropicAPI.text(m["content"])
            switch m["role"] as? String {
            case "system", "developer": out.append(.system(content))
            case "user": out.append(.user(content))
            case "assistant":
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
            case "tool": out.append(.tool(content, callID: m["tool_call_id"] as? String))
            default: throw APIRequestError("messages[\(i)].role: unsupported")
            }
        }
        let effort = reasoningEffort(named: j["reasoning_effort"] as? String) ?? defaultEffort
        var r = ParsedChatRequest(model: j["model"] as? String, messages: out,
                                  maxTokens: JSONText.int(j["max_completion_tokens"]) ?? JSONText.int(j["max_tokens"]) ?? defaultMaxTokens,
                                  temperature: JSONText.float(j["temperature"]) ?? 0, topP: JSONText.float(j["top_p"]) ?? 1,
                                  reasoningEffort: effort, stream: j["stream"] as? Bool ?? false)
        if let s = j["speculative"] as? Bool { r.speculative = s }
        if (j["tool_choice"] as? String) != "none" { r.toolsJSON = TekkenTokenizer.toolsJSON(functionTools(oj?["tools"])) }
        return r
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
        ["prompt_tokens": t.promptTokens, "cached_prefix_tokens": t.cachedPrefixTokens, "generated_tokens": t.generatedTokens,
         "prefill_ms": t.prefillSeconds * 1000, "decode_ms": t.decodeSeconds * 1000, "ttft_ms": t.prefillSeconds * 1000,
         "prefill_tps": t.prefillTokensPerSecond, "decode_tps": t.decodeTokensPerSecond, "tokens_per_round": t.tokensPerRound,
         "acceptance_rate": t.speculativeAcceptanceRate, "proposed_draft_tokens": t.mtpDrafted + t.pldDrafted,
         "accepted_draft_tokens": t.mtpAccepted + t.pldAccepted, "verification_rounds": t.verifyRounds]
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

    public static func error(_ message: String, type: String = "invalid_request_error") -> [String: Any] {
        ["error": ["message": message, "type": type]]
    }
}
