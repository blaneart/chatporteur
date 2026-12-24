import Foundation

// Wire format for `POST /v1/responses`, the OpenAI Responses API that Codex CLI speaks. The server keeps no responses, so
// every request carries the whole conversation. Pure Foundation JSON, no networking, like `APIProtocol.swift`.

// MARK: - Tools

/// How the client knows a tool. The model sees every tool as a plain function with a name of its own.
struct ResponsesTool: Equatable {
    var name: String
    var namespace: String?
    /// A `custom` tool takes free-form text. The model writes it as the string argument `input`.
    var isCustom = false

    /// The name the model sees. `functions` is the namespace OpenAI gives tools that have none.
    static func modelName(_ name: String, namespace: String?) -> String {
        guard let namespace, !namespace.isEmpty, namespace != "functions" else { return name }
        return namespace + (namespace.hasSuffix("__") || name.hasPrefix("__") ? "" : "__") + name
    }

    /// The arguments of a call to a custom tool, as the model writes them.
    static func customArguments(_ input: String) -> String {
        JSONValue.object([("input", .string(input))]).serialized(style: .python)
    }

    static func customInput(_ call: ToolCall) -> String {
        call.argumentsObject["input"] as? String ?? call.argumentsJSON
    }
}

struct ResponsesRequest {
    var chat: ParsedChatRequest
    /// By the name the model sees.
    var tools: [String: ResponsesTool]
    /// Response fields that repeat the request's settings.
    var echo: [String: Any]
}

// MARK: - Requests

enum ResponsesAPI {
    /// Tools the hosted API runs itself. They can't run here, so the model isn't offered them.
    private static func isHosted(_ type: String) -> Bool { type != "function" && type != "custom" && type != "namespace" }

    /// Records of tools the hosted API ran in an earlier turn. The answer that used them is in the conversation as text.
    private static let hostedCalls: Set<String> = ["web_search_call", "file_search_call", "code_interpreter_call",
                                                   "image_generation_call"]

    static func parseRequest(_ body: Data, defaultEffort: ReasoningEffort = .high) throws -> ResponsesRequest {
        let j = try JSONText.object(body)
        let ordered = JSONValue.parse(body)
        func isSet(_ key: String) -> Bool { j[key] != nil && !(j[key] is NSNull) }
        for key in ["previous_response_id", "conversation"] where isSet(key) {
            throw APIRequestError("\(key): this server doesn't store responses. Send the whole conversation in \"input\"")
        }
        if isSet("prompt") { throw APIRequestError("prompt: this server has no stored prompts") }
        if j["background"] as? Bool == true { throw APIRequestError("background: not supported") }
        let format = ((j["text"] as? [String: Any])?["format"] as? [String: Any])?["type"] as? String
        if let format, format != "text" {
            throw APIRequestError("text.format: \"\(format)\" isn't supported, because this server can't hold a reply to a schema")
        }

        let effort = reasoningEffort(named: (j["reasoning"] as? [String: Any])?["effort"] as? String) ?? defaultEffort
        // Without a limit, a reply may use the rest of the context window, as in OpenAI's API. Codex never sends one, and it
        // gives up on a turn whose reply was cut off. As in Chat Completions, a limit below 1 counts as not set.
        let limit = JSONText.int(j["max_output_tokens"]).flatMap { $0 >= 1 ? $0 : nil }
        var chat = ParsedChatRequest(model: j["model"] as? String, messages: try messages(j, ordered),
                                     maxTokens: limit ?? ParsedChatRequest.largestTokenLimit,
                                     temperature: JSONText.float(j["temperature"]) ?? 0, topP: JSONText.float(j["top_p"]) ?? 1,
                                     reasoningEffort: effort, stream: j["stream"] as? Bool ?? false)
        chat.readExtensions(j)

        var tools: [String: ResponsesTool] = [:]
        if let choice = try toolChoice(j["tool_choice"]) {
            var definitions: [JSONValue] = []
            for (name, tool, definition) in try parseTools(ordered?["tools"]) where choice.allowed?.contains(name) != false {
                guard tools.updateValue(tool, forKey: name) == nil else {
                    throw APIRequestError("tools: more than one tool is called \"\(name)\"")
                }
                definitions.append(definition)
            }
            chat.toolChoice = try choice.choice.validated(tools: definitions)
            chat.toolsJSON = TekkenTokenizer.toolsJSON(definitions)
        }

        var echo: [String: Any] = [
            "instructions": NSNull(), "metadata": [String: Any](), "tools": [Any](), "tool_choice": "auto",
            "parallel_tool_calls": true, "max_output_tokens": limit ?? NSNull(), "previous_response_id": NSNull(),
            "reasoning": ["effort": effort.templateValue, "summary": NSNull()] as [String: Any], "store": false,
            "temperature": Double(chat.temperature), "top_p": Double(chat.topP), "truncation": "disabled",
            "text": ["format": ["type": "text"]],
        ]
        for key in ["instructions", "metadata", "tools", "tool_choice"] where isSet(key) { echo[key] = j[key] }
        return ResponsesRequest(chat: chat, tools: tools, echo: echo)
    }

    /// The conversation in `instructions` and `input`. The items of one reply (its reasoning, text and calls) become one
    /// assistant message again, so that the prompt repeats what the model wrote and stays cached.
    private static func messages(_ j: [String: Any], _ ordered: JSONValue?) throws -> [ChatMessage] {
        var system: [String] = [], out: [ChatMessage] = []
        if let s = j["instructions"] as? String, !s.isEmpty { system.append(s) }
        let items: [[String: Any]]
        switch j["input"] {
        case let s as String: items = [["role": "user", "content": s]]
        case let a as [[String: Any]]: items = a
        default: throw APIRequestError("input: expected a string or an array of items")
        }

        /// Adds to the assistant message being put together, or starts one if `fits` says the item belongs to a new reply.
        func assistant(where fits: (ChatMessage) -> Bool, _ add: (inout ChatMessage) -> Void) {
            if out.last.map({ $0.role == .assistant && fits($0) }) != true { out.append(.assistant("")) }
            add(&out[out.count - 1])
        }
        func call(_ item: [String: Any], _ field: String, arguments: String) throws {
            guard let name = item["name"] as? String else { throw APIRequestError("\(field).name: expected a string") }
            let call = ToolCall(id: item["call_id"] as? String ?? ToolCall.newID(),
                                name: ResponsesTool.modelName(name, namespace: item["namespace"] as? String), argumentsJSON: arguments)
            assistant(where: { _ in true }) { $0.toolCalls.append(call) }
        }

        for (i, item) in items.enumerated() {
            let field = "input[\(i)]"
            switch item["type"] as? String ?? (item["role"] == nil ? "" : "message") {
            case "message":
                let content = item["content"]
                switch item["role"] as? String {
                case "system", "developer":
                    let text = try clientContent(content, field).text
                    if text.isEmpty { continue }
                    // Later on, the template has no place for it, so it goes to the model the way Claude Code sends such text.
                    if out.isEmpty { system.append(text) } else { out.append(.user("<system-reminder>\n\(text)\n</system-reminder>")) }
                case "user":
                    let (text, parts) = try clientContent(content, field)
                    out.append(parts.map { .user(parts: $0) } ?? .user(text))
                case "assistant":
                    let text = try assistantText(content, field)
                    if !text.isEmpty { assistant(where: { $0.content.isEmpty && $0.toolCalls.isEmpty }) { $0.content = text } }
                default: throw APIRequestError("\(field).role: expected \"user\", \"assistant\", \"system\" or \"developer\"")
                }
            case "reasoning":
                // Encrypted reasoning and summaries come from other servers' models. Only the text itself can be used.
                let text = (item["content"] as? [[String: Any]] ?? []).compactMap { $0["text"] as? String }.joined()
                if !text.isEmpty {
                    assistant(where: { $0.content.isEmpty && $0.toolCalls.isEmpty }) { $0.reasoningContent = ($0.reasoningContent ?? "") + text }
                }
            case "function_call":
                let arguments = item["arguments"] as? String ?? ordered?["input"]?[i]?["arguments"]?.serialized(style: .python)
                try call(item, field, arguments: arguments ?? "{}")
            case "custom_tool_call":
                try call(item, field, arguments: ResponsesTool.customArguments(item["input"] as? String ?? ""))
            case "function_call_output", "custom_tool_call_output":
                let (text, parts) = try clientContent(item["output"], field)
                out.append(.tool(text, callID: item["call_id"] as? String, parts: parts))
            case let type where hostedCalls.contains(type): continue
            case "item_reference":
                throw APIRequestError("\(field): this server doesn't store items, so send the item itself instead of a reference")
            case let type: throw APIRequestError("\(field).type: \"\(type)\" isn't supported")
            }
        }
        // The template puts the tools and the reasoning effort in front of the first user message.
        guard out.contains(where: { $0.role == .user }) else { throw APIRequestError("input: expected a user message") }
        return (system.isEmpty ? [] : [.system(system.joined(separator: "\n\n"))]) + out
    }

    /// Content the client sends: text, or a list of text and image blocks.
    private static func clientContent(_ v: Any?, _ field: String) throws -> (text: String, parts: [ChatContentPart]?) {
        try check(v, field, allowed: ["input_text", "text", "input_image"])
        return try OpenAIAPI.parseContent(v)
    }

    private static func assistantText(_ v: Any?, _ field: String) throws -> String {
        try check(v, field, allowed: ["output_text", "input_text", "text", "refusal"])
        if let s = v as? String { return s }
        return (v as? [[String: Any]] ?? []).compactMap { ($0["text"] ?? $0["refusal"]) as? String }.joined()
    }

    private static func check(_ v: Any?, _ field: String, allowed: Set<String>) throws {
        if v is String { return }
        guard let blocks = v as? [[String: Any]] else { throw APIRequestError("\(field): expected text or an array of content blocks") }
        for b in blocks {
            let type = b["type"] as? String ?? ""
            if !allowed.contains(type) { throw APIRequestError("\(field): \"\(type)\" content isn't supported") }
        }
    }

    /// Every tool the client can run, as a function in Mistral's format (key order preserved). Hosted tools are left out.
    private static func parseTools(_ tools: JSONValue?) throws -> [(name: String, tool: ResponsesTool, definition: JSONValue)] {
        var out: [(name: String, tool: ResponsesTool, definition: JSONValue)] = []
        func add(_ t: JSONValue, namespace: String?) throws {
            let type = t["type"]?.stringValue ?? "function"
            if type == "namespace", namespace == nil {
                for inner in t["tools"]?.arrayValue ?? [] { try add(inner, namespace: t["name"]?.stringValue) }
                return
            }
            if isHosted(type) { return }
            guard let name = t["name"]?.stringValue else { throw APIRequestError("tools: a \(type) tool has no name") }
            var description = t["description"]?.stringValue ?? ""
            var parameters = t["parameters"] ?? .object([])
            if parameters["type"] == nil { parameters = .object([("type", .string("object")), ("properties", .object([]))]) }
            if type == "custom" {
                if let grammar = t["format"]?["definition"]?.stringValue {
                    description += "\n\n`input` must follow this \(t["format"]?["syntax"]?.stringValue ?? "") grammar:\n\(grammar)"
                }
                let input = JSONValue.object([("type", .string("string")), ("description", .string("The tool's whole input, as plain text."))])
                parameters = .object([("type", .string("object")), ("properties", .object([("input", input)])),
                                      ("required", .array([.string("input")]))])
            }
            let modelName = ResponsesTool.modelName(name, namespace: namespace)
            var function: [(String, JSONValue)] = [("name", .string(modelName))]
            if !description.isEmpty { function.append(("description", .string(description))) }
            function.append(("parameters", parameters))
            out.append((modelName, ResponsesTool(name: name, namespace: namespace, isCustom: type == "custom"),
                        .object([("type", .string("function")), ("function", .object(function))])))
        }
        for t in tools?.arrayValue ?? [] { try add(t, namespace: nil) }
        return out
    }

    /// `"auto" | "required" | "none"`, a tool to call, or `allowed_tools`, which narrows the list to the names in `allowed`.
    /// Nil means the model gets no tools.
    private static func toolChoice(_ v: Any?) throws -> (choice: ToolChoice, allowed: Set<String>?)? {
        guard let choice = v as? [String: Any] else { return try OpenAIAPI.toolChoice(v).map { ($0, nil) } }
        func name(_ tool: [String: Any]) -> String? {
            (tool["name"] as? String).map { ResponsesTool.modelName($0, namespace: tool["namespace"] as? String) }
        }
        switch choice["type"] as? String {
        case "function", "custom":
            guard let name = name(choice) else { throw APIRequestError("tool_choice.name: expected a tool name") }
            return (.named(name), nil)
        case "allowed_tools":
            let allowed = Set((choice["tools"] as? [[String: Any]] ?? []).compactMap(name))
            return try OpenAIAPI.toolChoice(choice["mode"]).map { ($0, allowed) }
        case let type:
            throw APIRequestError("tool_choice: tools of type \"\(type ?? "")\" can't run on this server")
        }
    }
}

// MARK: - Replies

extension ResponsesAPI {
    /// Keeps the connection open while the model reads a long prompt. OpenAI sends this event too. A comment, as in Chat
    /// Completions, wouldn't do: Codex gives up after five minutes without an event, and it doesn't count comments.
    static let ping = AnthropicAPI.sse("keepalive", ["type": "keepalive"])

    static func usage(_ t: TelemetrySnapshot, reasoningTokens: Int) -> [String: Any] {
        ["input_tokens": t.promptTokens, "input_tokens_details": ["cached_tokens": t.cachedPrefixTokens, "cache_write_tokens": 0],
         "output_tokens": t.generatedTokens, "output_tokens_details": ["reasoning_tokens": reasoningTokens],
         "total_tokens": t.promptTokens + t.generatedTokens]
    }

    /// Builds the `response` object, and the events that stream it. A reply that isn't streamed ignores the events.
    ///
    /// `response.created`, `response.in_progress`, then for each output item `response.output_item.added`, its deltas and
    /// `response.output_item.done`, and at the end `response.completed`, `response.incomplete` or `response.failed`.
    struct Encoder {
        private(set) var response: [String: Any]
        private let tools: [String: ResponsesTool]
        private var output: [[String: Any]] = []
        /// The reasoning or message item being written.
        private var open: (isReasoning: Bool, id: String, text: String)?
        /// Whitespace-only text held back until real text arrives (dropped before a tool call).
        private var pendingWhitespace = ""
        private var sequence = 0

        init(id: String, model: String, created: Int, request: ResponsesRequest) {
            tools = request.tools
            response = request.echo.merging([
                "id": id, "object": "response", "created_at": created, "model": model, "status": "in_progress",
                "output": [Any](), "error": NSNull(), "incomplete_details": NSNull(), "usage": NSNull(),
            ]) { $1 }
        }

        private mutating func event(_ type: String, _ fields: [String: Any]) -> String {
            defer { sequence += 1 }
            return AnthropicAPI.sse(type, fields.merging(["type": type, "sequence_number": sequence]) { $1 })
        }

        /// An event about the text of the open item.
        private mutating func textEvent(_ suffix: String, _ fields: [String: Any]) -> String {
            guard let open else { return "" }
            var fields = fields.merging(["item_id": open.id, "output_index": output.count, "content_index": 0]) { $1 }
            if !open.isReasoning { fields["logprobs"] = [Any]() }
            return event((open.isReasoning ? "response.reasoning_text." : "response.output_text.") + suffix, fields)
        }

        private func part(_ text: String, isReasoning: Bool) -> [String: Any] {
            isReasoning ? ["type": "reasoning_text", "text": text]
                        : ["type": "output_text", "text": text, "annotations": [Any](), "logprobs": [Any]()]
        }

        private func textItem(_ id: String, isReasoning: Bool, status: String, content: [[String: Any]]) -> [String: Any] {
            let item: [String: Any] = ["id": id, "status": status, "content": content]
            return item.merging(isReasoning ? ["type": "reasoning", "summary": [Any]()] : ["type": "message", "role": "assistant"]) { $1 }
        }

        mutating func start() -> String {
            event("response.created", ["response": response]) + event("response.in_progress", ["response": response])
        }

        mutating func reasoning(_ text: String) -> String { text.isEmpty ? "" : append(text, isReasoning: true) }

        mutating func text(_ text: String) -> String {
            if text.isEmpty { return "" }
            if open?.isReasoning != false && text.allSatisfy(\.isWhitespace) { pendingWhitespace += text; return "" }
            defer { pendingWhitespace = "" }
            return append(pendingWhitespace + text, isReasoning: false)
        }

        private mutating func append(_ text: String, isReasoning: Bool) -> String {
            var s = ""
            if open?.isReasoning != isReasoning {
                s += close()
                let id = LocalHTTPServer.newID(isReasoning ? "rs_" : "msg_")
                open = (isReasoning, id, "")
                s += event("response.output_item.added", ["output_index": output.count, "item":
                    textItem(id, isReasoning: isReasoning, status: "in_progress", content: [])])
                s += event("response.content_part.added", ["item_id": id, "output_index": output.count, "content_index": 0,
                                                           "part": part("", isReasoning: isReasoning)])
            }
            open?.text += text
            return s + textEvent("delta", ["delta": text])
        }

        /// Finish the open item, if there is one.
        private mutating func close(status: String = "completed") -> String {
            guard let (isReasoning, id, text) = open else { return "" }
            let part = part(text, isReasoning: isReasoning)
            var s = textEvent("done", ["text": text])
            s += event("response.content_part.done", ["item_id": id, "output_index": output.count, "content_index": 0, "part": part])
            open = nil
            return s + done(textItem(id, isReasoning: isReasoning, status: status, content: [part]))
        }

        private mutating func done(_ item: [String: Any]) -> String {
            defer { output.append(item) }
            return event("response.output_item.done", ["output_index": output.count, "item": item])
        }

        /// A complete call, under the name and in the form the client gave the tool.
        mutating func toolCall(_ c: ToolCall) -> String {
            pendingWhitespace = ""
            var s = close()
            let tool = tools[c.name] ?? ResponsesTool(name: c.name)
            let field = tool.isCustom ? "input" : "arguments"
            let value = tool.isCustom ? ResponsesTool.customInput(c) : c.argumentsObjectJSON
            let id = LocalHTTPServer.newID(tool.isCustom ? "ctc_" : "fc_")
            var item: [String: Any] = ["type": tool.isCustom ? "custom_tool_call" : "function_call", "id": id, "call_id": c.id,
                                       "name": tool.name, "status": "in_progress", field: ""]
            if let namespace = tool.namespace { item["namespace"] = namespace }
            s += event("response.output_item.added", ["output_index": output.count, "item": item])
            let prefix = tool.isCustom ? "response.custom_tool_call_input." : "response.function_call_arguments."
            s += event(prefix + "delta", ["item_id": id, "output_index": output.count, "delta": value])
            s += event(prefix + "done", ["item_id": id, "output_index": output.count, field: value])
            item[field] = value
            item["status"] = "completed"
            return s + done(item)
        }

        /// Ends the reply. One cut off by the token limit or a full context window is `incomplete`.
        mutating func finish(_ reason: FinishReason, telemetry t: TelemetrySnapshot, reasoningTokens: Int) -> String {
            let cutOff = reason == .maxTokens || reason == .contextFull
            let status = cutOff ? "incomplete" : "completed"
            let s = close(status: status)
            response["status"] = status
            if cutOff { response["incomplete_details"] = ["reason": "max_output_tokens"] }
            response["output"] = output
            response["usage"] = usage(t, reasoningTokens: reasoningTokens)
            return s + event("response." + status, ["response": response])
        }

        mutating func fail(_ message: String) -> String {
            let s = close(status: "incomplete")
            response["status"] = "failed"
            response["error"] = ["code": "server_error", "message": message]
            response["output"] = output
            return s + event("response.failed", ["response": response])
        }
    }
}
