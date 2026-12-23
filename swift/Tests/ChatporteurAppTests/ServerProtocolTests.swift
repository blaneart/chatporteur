import Foundation
import XCTest
import ChatporteurAppCore
import ChatporteurCore

private typealias CoreMessage = ChatporteurCore.ChatMessage

/// Wire-format helpers behind `chatporteur-swift serve` (Anthropic Messages + OpenAI Chat Completions).
final class ServerProtocolTests: XCTestCase {
    func body(_ s: String) -> Data { Data(s.utf8) }

    /// Split an SSE stream into (event, decoded data) pairs.
    func events(_ sse: String) throws -> [(String, [String: Any])] {
        try sse.components(separatedBy: "\n\n").filter { !$0.isEmpty }.map { block in
            let lines = block.components(separatedBy: "\n")
            XCTAssertEqual(lines.count, 2, block)
            XCTAssertTrue(lines[0].hasPrefix("event: ") && lines[1].hasPrefix("data: "), block)
            let data = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lines[1].dropFirst(6).utf8)) as? [String: Any])
            let name = String(lines[0].dropFirst(7))
            XCTAssertEqual(data["type"] as? String, name, "event name == data.type")
            return (name, data)
        }
    }

    func testAnthropicRequestParsingSystemBlocksThinkingAndTools() throws {
        let r = try AnthropicAPI.parseRequest(body("""
        {"model":"claude-sonnet","max_tokens":321,"temperature":0.5,"top_p":0.9,"stream":true,
         "system":[{"type":"text","text":"You are Claude Code."},{"type":"text","text":"Be terse.","cache_control":{"type":"ephemeral"}}],
         "thinking":{"type":"enabled","budget_tokens":10000},
         "messages":[
           {"role":"user","content":"List files"},
           {"role":"assistant","content":[{"type":"thinking","thinking":"use ls","signature":"x"},{"type":"text","text":"Running ls."},
                                          {"type":"tool_use","id":"t1","name":"Bash","input":{"command":"ls"}}]},
           {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a.txt"}]},
                                     {"type":"text","text":"Now read it"}]}
         ]}
        """))
        XCTAssertEqual(r.model, "claude-sonnet")
        XCTAssertEqual(r.maxTokens, 321)
        XCTAssertEqual(r.temperature, 0.5)
        XCTAssertEqual(r.topP, 0.9, accuracy: 1e-6)
        XCTAssertTrue(r.stream)
        XCTAssertEqual(r.reasoningEffort, .high, "10k thinking budget -> high")
        XCTAssertEqual(r.messages, [
            .system("You are Claude Code.\n\nBe terse."),
            .user("List files"),
            .assistant("Running ls.", reasoning: "use ls",
                       toolCalls: [ToolCall(id: "t1", name: "Bash", argumentsJSON: "{\"command\": \"ls\"}")]),
            .tool("a.txt", callID: "t1"),
            .user("Now read it"),
        ])
        // thinking budget mapping
        XCTAssertEqual(AnthropicAPI.effort(thinking: ["type": "enabled", "budget_tokens": 1024], fallback: .high), .low)
        XCTAssertEqual(AnthropicAPI.effort(thinking: ["type": "enabled", "budget_tokens": 32000], fallback: .low), .high)
        XCTAssertEqual(AnthropicAPI.effort(thinking: ["type": "disabled"], fallback: .high), ReasoningEffort.none)
        XCTAssertEqual(AnthropicAPI.effort(thinking: nil, fallback: .medium), .medium)
        // defaults: greedy, non-streaming, server default max tokens
        let d = try AnthropicAPI.parseRequest(body(#"{"messages":[{"role":"user","content":"hi"}]}"#), defaultEffort: .high,
                                              defaultMaxTokens: 77)
        XCTAssertEqual(d.temperature, 0)
        XCTAssertFalse(d.stream)
        XCTAssertEqual(d.maxTokens, 77)
        XCTAssertEqual(d.reasoningEffort, .high)
        XCTAssertEqual(d.messages, [.user("hi")])
        // errors
        XCTAssertThrowsError(try AnthropicAPI.parseRequest(body(#"{"messages":[]}"#)))
        XCTAssertThrowsError(try AnthropicAPI.parseRequest(body(#"{"messages":[{"role":"robot","content":"x"}]}"#)))
        XCTAssertThrowsError(try AnthropicAPI.parseRequest(body("not json")))
    }

    func testAnthropicPromptRenderingContinuesAssistantPrefill() throws {
        let r = try AnthropicAPI.parseRequest(body(#"{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A: "}]}"#))
        guard let tok = try? TekkenTokenizer(modelDirectory: testNanoModelDirectory) else {
            throw XCTSkip("needs the real tokenizer.json")
        }
        let ids = r.promptTokens(tok)
        XCTAssertNotEqual(ids.last, tok.eosTokenId, "final assistant message is continued, not closed")
        XCTAssertTrue(tok.decode(ids).hasSuffix("[INST]Q[/INST]A: "))
    }

    func testAnthropicStreamEventSequence() throws {
        var enc = AnthropicAPI.StreamEncoder(id: "msg_1", model: "m", inputTokens: 50)
        var sse = enc.start()
        sse += enc.reasoning("thinking ")
        sse += enc.reasoning("hard")
        sse += enc.text("Hello")
        sse += enc.text(" world")
        sse += enc.text("")
        sse += enc.finish(stopReason: "end_turn", outputTokens: 7, cachedTokens: 40)
        XCTAssertEqual(enc.finish(stopReason: "end_turn", outputTokens: 7), "", "finish is idempotent")
        let ev = try events(sse)
        XCTAssertEqual(ev.map(\.0), ["message_start",
                                    "content_block_start", "content_block_delta", "content_block_delta", "content_block_delta",
                                    "content_block_stop",
                                    "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
                                    "message_delta", "message_stop"])
        let start = try XCTUnwrap(ev[0].1["message"] as? [String: Any])
        XCTAssertEqual(start["id"] as? String, "msg_1")
        XCTAssertEqual(start["role"] as? String, "assistant")
        XCTAssertEqual((start["usage"] as? [String: Any])?["input_tokens"] as? Int, 50)
        XCTAssertEqual((ev[1].1["content_block"] as? [String: Any])?["type"] as? String, "thinking")
        XCTAssertEqual(ev[1].1["index"] as? Int, 0)
        XCTAssertEqual((ev[2].1["delta"] as? [String: Any])?["type"] as? String, "thinking_delta")
        XCTAssertEqual((ev[3].1["delta"] as? [String: Any])?["thinking"] as? String, "hard")
        XCTAssertEqual((ev[4].1["delta"] as? [String: Any])?["type"] as? String, "signature_delta")
        XCTAssertEqual((ev[6].1["content_block"] as? [String: Any])?["type"] as? String, "text")
        XCTAssertEqual(ev[6].1["index"] as? Int, 1)
        XCTAssertEqual((ev[7].1["delta"] as? [String: Any])?["type"] as? String, "text_delta")
        XCTAssertEqual((ev[8].1["delta"] as? [String: Any])?["text"] as? String, " world")
        XCTAssertEqual(ev[9].1["index"] as? Int, 1)
        let md = ev[10].1
        XCTAssertEqual((md["delta"] as? [String: Any])?["stop_reason"] as? String, "end_turn")
        let usage = try XCTUnwrap(md["usage"] as? [String: Any])
        XCTAssertEqual(usage["output_tokens"] as? Int, 7)
        XCTAssertEqual(usage["cache_read_input_tokens"] as? Int, 40)
        XCTAssertEqual(usage["input_tokens"] as? Int, 10)
        // an empty answer still yields one (empty) text block
        var e2 = AnthropicAPI.StreamEncoder(id: "msg_2", model: "m", inputTokens: 1)
        let ev2 = try events(e2.start() + e2.finish(stopReason: "max_tokens", outputTokens: 0))
        XCTAssertEqual(ev2.map(\.0), ["message_start", "content_block_start", "content_block_stop", "message_delta", "message_stop"])
    }

    func testAnthropicNonStreamingMessageAndStopReasons() throws {
        let m = AnthropicAPI.message(id: "msg_x", model: "m", reasoning: "r", text: "t", stopReason: "max_tokens",
                                     inputTokens: 30, outputTokens: 5, cachedTokens: 20)
        let j = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(JSONText.encode(m).utf8)) as? [String: Any])
        XCTAssertEqual(j["type"] as? String, "message")
        let content = try XCTUnwrap(j["content"] as? [[String: Any]])
        XCTAssertEqual(content.map { $0["type"] as? String }, ["thinking", "text"])
        XCTAssertEqual(content[0]["thinking"] as? String, "r")
        XCTAssertNotNil(content[0]["signature"] as? String)
        XCTAssertEqual(content[1]["text"] as? String, "t")
        XCTAssertEqual(j["stop_reason"] as? String, "max_tokens")
        XCTAssertTrue(j["stop_sequence"] is NSNull)
        XCTAssertEqual((j["usage"] as? [String: Any])?["output_tokens"] as? Int, 5)
        XCTAssertEqual(AnthropicAPI.stopReason(.eos), "end_turn")
        XCTAssertEqual(AnthropicAPI.stopReason(.maxTokens), "max_tokens")
        XCTAssertEqual(AnthropicAPI.stopReason(.contextFull), "max_tokens")
        let noThink = AnthropicAPI.message(id: "a", model: "m", reasoning: "", text: "x", stopReason: "end_turn",
                                           inputTokens: 1, outputTokens: 1)
        XCTAssertEqual((noThink["content"] as? [[String: Any]])?.count, 1)
        let err = JSONText.encode(AnthropicAPI.error("invalid_request_error", "bad"))
        XCTAssertEqual(err, #"{"error":{"message":"bad","type":"invalid_request_error"},"type":"error"}"#)
    }

    func testOpenAIParsingChunksAndTimings() throws {
        let r = try OpenAIAPI.parseRequest(body("""
        {"model":"x","stream":true,"max_completion_tokens":99,"reasoning_effort":"low","speculative":false,
         "messages":[{"role":"developer","content":"sys"},{"role":"user","content":[{"type":"text","text":"hi"}]},
                     {"role":"assistant","content":"yo","reasoning_content":"why",
                      "tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{\\"a\\":1}"}}]},
                     {"role":"tool","content":"42"},{"role":"user","content":"ok"}]}
        """))
        XCTAssertEqual(r.messages, [.system("sys"), .user("hi"),
                                    .assistant("yo", reasoning: "why",
                                               toolCalls: [ToolCall(id: "c", name: "f", argumentsJSON: "{\"a\":1}")]),
                                    CoreMessage(role: .tool, content: "42"), .user("ok")])
        XCTAssertEqual(r.maxTokens, 99)
        XCTAssertEqual(r.reasoningEffort, .low)
        XCTAssertTrue(r.stream)
        XCTAssertFalse(r.speculative)
        let o = r.generationOptions(useMTP: true, usePrefixCache: true)
        XCTAssertFalse(o.useMTP || o.usePLD, "speculative:false = serial decode")
        XCTAssertTrue(o.usePrefixCache)
        XCTAssertEqual(OpenAIAPI.finishReason(.eos), "stop")
        XCTAssertEqual(OpenAIAPI.finishReason(.maxTokens), "length")

        let c = OpenAIAPI.sse(OpenAIAPI.chunk(id: "i", model: "m", created: 1, reasoning: "r"))
        XCTAssertTrue(c.hasPrefix("data: {") && c.hasSuffix("}\n\n"))
        XCTAssertEqual(OpenAIAPI.done, "data: [DONE]\n\n")
        var t = TelemetrySnapshot()
        t.promptTokens = 140; t.cachedPrefixTokens = 120; t.generatedTokens = 10; t.prefillSeconds = 0.05; t.decodeSeconds = 0.5
        var last = OpenAIAPI.chunk(id: "i", model: "m", created: 1, finishReason: "stop")
        last["usage"] = OpenAIAPI.usage(t)
        last["timings"] = OpenAIAPI.timings(t)
        // the app's own SSE client decodes the Swift server's stream (reasoning delta + final timings)
        let parsedReasoning = try XCTUnwrap(SSEParser.parse(line: String(c.dropLast(2))))
        guard case .chunk(let ch) = parsedReasoning else { return XCTFail() }
        XCTAssertEqual(ch.delta?.reasoningContent, "r")
        guard case .chunk(let fin)? = try SSEParser.parse(line: String(OpenAIAPI.sse(last).dropLast(2))) else { return XCTFail() }
        XCTAssertEqual(fin.finishReason, "stop")
        XCTAssertEqual(fin.timings?.cachedPrefixTokens, 120)
        XCTAssertEqual(fin.timings?.promptTokens, 140)
        XCTAssertEqual(try XCTUnwrap(fin.timings?.ttftMs), 50, accuracy: 1e-9)
        // Ten output tokens, of which nine were computed after prefill.
        XCTAssertEqual(try XCTUnwrap(fin.timings?.decodeTps), 18, accuracy: 1e-9)
        XCTAssertEqual(fin.usage?.completionTokens, 10)
        let full = OpenAIAPI.completion(id: "i", model: "m", created: 1, content: "c", reasoning: "", finishReason: "length", telemetry: t)
        let msg = try XCTUnwrap(((full["choices"] as? [[String: Any]])?.first?["message"]) as? [String: Any])
        XCTAssertEqual(msg["content"] as? String, "c")
        XCTAssertNil(msg["reasoning_content"])
    }

    /// Mistral 5 documents low, high and max, with high as the default.
    func testReasoningEffortNamesMapToDocumentedLevels() throws {
        let expected: [(String, ReasoningEffort)] = [
            ("none", .none), ("minimal", .none), ("low", .low), ("medium", .high), ("high", .high), ("xhigh", .max), ("max", .max),
        ]
        for (name, level) in expected {
            let json = #"{"reasoning_effort":"\#(name)","messages":[{"role":"user","content":"hi"}]}"#
            XCTAssertEqual(try OpenAIAPI.parseRequest(body(json)).reasoningEffort, level, name)
            XCTAssertEqual(try AnthropicAPI.parseRequest(body(json)).reasoningEffort, level, name)
        }
        let plain = body(#"{"messages":[{"role":"user","content":"hi"}]}"#)
        XCTAssertEqual(try OpenAIAPI.parseRequest(plain).reasoningEffort, .high)
        XCTAssertEqual(try AnthropicAPI.parseRequest(plain).reasoningEffort, .high)
        XCTAssertEqual(LocalServerConfig().defaultEffort, .high)
        XCTAssertEqual(ReasoningEffortLevel.allCases.map(\.templateValue), ["low", "high", "max"])
    }

    /// A request with one user message and the given extra fields.
    private func request(_ fields: String) -> Data { body(#"{"messages":[{"role":"user","content":"hi"}],"# + fields + "}") }

    /// `1e300` used to trap when converted to `Int`, and `1e18` when the engine reserved memory for the reply. Either one
    /// took the app and its loaded model down.
    func testTokenLimitsOutsideTheUsableRange() throws {
        func openAI(_ fields: String) throws -> ParsedChatRequest { try OpenAIAPI.parseRequest(request(fields), defaultMaxTokens: 77) }
        func anthropic(_ fields: String) throws -> ParsedChatRequest { try AnthropicAPI.parseRequest(request(fields), defaultMaxTokens: 77) }
        for (value, limit) in [("12", 12), ("12.0", 12), ("12.7", 12), ("1", 1), ("128000", 128_000), ("null", 77)] {
            XCTAssertEqual(try openAI(#""max_tokens":\#(value)"#).maxTokens, limit, value)
            XCTAssertEqual(try anthropic(#""max_tokens":\#(value)"#).maxTokens, limit, value)
        }
        // OpenAI clients send -1 for "no limit". Anthropic's API has no such value.
        for value in ["-1", "0", "0.5", "1e300", "-1e300", "1e19", "18446744073709551615"] {
            XCTAssertEqual(try openAI(#""max_tokens":\#(value)"#).maxTokens, 77, value)
            XCTAssertThrowsError(try anthropic(#""max_tokens":\#(value)"#), value) {
                XCTAssertEqual(($0 as? APIRequestError)?.message, "max_tokens: expected an integer of at least 1", value)
            }
        }
        XCTAssertEqual(try openAI(#""max_completion_tokens":-1,"max_tokens":30"#).maxTokens, 30)
        XCTAssertEqual(try openAI(#""max_completion_tokens":20,"max_tokens":30"#).maxTokens, 20)
        // Far more than any context holds. The engine reserves memory for the limit it is given.
        for value in ["1e15", "1000000000000000000", "9223372036854775807"] {
            for r in [try openAI(#""max_tokens":\#(value)"#), try anthropic(#""max_tokens":\#(value)"#)] {
                XCTAssertEqual(r.generationOptions(useMTP: false, usePrefixCache: false).maxTokens, 1_048_576, value)
            }
        }
        let budget = #""thinking":{"type":"enabled","budget_tokens":1e300}"#
        XCTAssertEqual(try anthropic(budget).reasoningEffort, .high)
    }

    func testAnthropicEffortComesFromOutputConfig() throws {
        func effort(_ fields: String) throws -> ReasoningEffort { try AnthropicAPI.parseRequest(request(fields)).reasoningEffort }
        let expected: [(String, ReasoningEffort)] = [("low", .low), ("medium", .high), ("high", .high), ("xhigh", .max), ("max", .max)]
        for (name, level) in expected {
            let config = #""output_config":{"effort":"\#(name)"}"#
            XCTAssertEqual(try effort(config), level, name)
            XCTAssertEqual(try effort(config + #","thinking":{"type":"adaptive","display":"omitted"}"#), level, "\(name), as Claude Code sends it")
            XCTAssertEqual(try effort(config + #","reasoning_effort":"low""#), .low, "\(name): reasoning_effort wins")
        }
        let max = #""output_config":{"effort":"max"}"#
        XCTAssertEqual(try effort(max + #","thinking":{"type":"enabled","budget_tokens":1024}"#), .max, "a named level beats a budget")
        XCTAssertEqual(try effort(max + #","thinking":{"type":"disabled"}"#), ReasoningEffort.none, "effort doesn't turn thinking back on")
        // Without a level it knows, the thinking budget still decides.
        for config in ["null", "{}", #"{"effort":null}"#, #"{"effort":"turbo"}"#, #"{"format":{"type":"json_schema"}}"#] {
            XCTAssertEqual(try effort(#""output_config":\#(config),"thinking":{"type":"enabled","budget_tokens":1024}"#), .low, config)
        }
    }

    /// Claude Code's first system block differs in every conversation. At the very start of the prompt, it kept
    /// conversations from sharing the system prompt and tools behind it.
    func testClaudeCodeBillingHeaderStaysOutOfThePrompt() throws {
        let directory = NSTemporaryDirectory() + "billing-header-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: directory) }
        let tok = try makeSyntheticTokenizer(in: directory)
        func parse(_ firstBlock: String) throws -> ParsedChatRequest {
            try AnthropicAPI.parseRequest(body("""
            {"system":[\(firstBlock){"type":"text","text":"You are Claude Code."},{"type":"text","text":"Be terse.","cache_control":{"type":"ephemeral"}}],
             "tools":[{"name":"Bash","description":"Run a command.","input_schema":{"type":"object"}}],
             "messages":[{"role":"user","content":"List files"}]}
            """))
        }
        func header(_ version: String) -> String {
            #"{"type":"text","text":"x-anthropic-billing-header: cc_version=\#(version); cc_entrypoint=sdk-cli;"},"#
        }
        let first = try parse(header("2.1.354.dd8")), second = try parse(header("2.1.354.ca1"))
        XCTAssertEqual(first.promptTokens(tok), second.promptTokens(tok))
        XCTAssertEqual(first.promptTokens(tok), try parse("").promptTokens(tok))
        XCTAssertEqual(first.messages, [.system("You are Claude Code.\n\nBe terse."), .user("List files")])
        // Text that only mentions the header stays.
        let mention = #"{"type":"text","text":"Never print x-anthropic-billing-header: lines."},"#
        XCTAssertEqual(try parse(mention).messages.first, .system("Never print x-anthropic-billing-header: lines.\n\nYou are Claude Code.\n\nBe terse."))
    }

    /// The chat template has a system prompt only at the start. Later system text goes into the user turn beside it, ahead
    /// of the user's own words, as Claude Code does itself when a server rejects the role.
    func testSystemMessagesJoinTheUserTurnBesideThem() throws {
        func messages(_ list: String) throws -> [CoreMessage] {
            try AnthropicAPI.parseRequest(body(#"{"system":"S","messages":["# + list + "]}")).messages
        }
        func note(_ s: String) -> String { "<system-reminder>\n\(s)\n</system-reminder>" }

        // The placements Claude Code uses: after a prompt, after tool results, and without text to change only the effort.
        XCTAssertEqual(try messages("""
        {"role":"user","content":[{"type":"text","text":"Fix it."}]},
        {"role":"system","content":[{"type":"text","text":"# Environment","cache_control":{"type":"ephemeral"}}],"output_config":{"effort":"low"}},
        {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"Bash","input":{"command":"ls","background":false}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"a.txt"},{"type":"text","text":"Hurry."}]},
        {"role":"system","content":"One file changed."},
        {"role":"system","content":"Two jobs run."},
        {"role":"assistant","content":[{"type":"tool_use","id":"t2","name":"Bash","input":{"command":"cat a.txt","background":false}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"t2","content":"x"}]},
        {"role":"system","content":"Three jobs run."},
        {"role":"assistant","content":"Done."},
        {"role":"user","content":"Thanks"},
        {"role":"system","content":[],"output_config":{"effort":"max"}}
        """), [
            .system("S"),
            .user(note("# Environment") + "\n\nFix it."),
            .assistant("", toolCalls: [ToolCall(id: "t1", name: "Bash", argumentsJSON: #"{"command": "ls", "background": false}"#)]),
            .tool("a.txt", callID: "t1"),
            .user([note("One file changed."), note("Two jobs run."), "Hurry."].joined(separator: "\n\n")),
            .assistant("", toolCalls: [ToolCall(id: "t2", name: "Bash", argumentsJSON: #"{"command": "cat a.txt", "background": false}"#)]),
            .tool("x", callID: "t2"),
            .user(note("Three jobs run.")),
            .assistant("Done."),
            .user("Thanks"),
        ])
        // Claude Code sends the same text as a block first and as a string later. The prompt must not change.
        XCTAssertEqual(try messages(#"{"role":"user","content":"hi"},{"role":"system","content":[{"type":"text","text":"E"}]}"#),
                       try messages(#"{"role":"user","content":[{"type":"text","text":"hi"}]},{"role":"system","content":"E"}"#))

        // Placements Anthropic's API rejects are accepted too.
        let user = #"{"role":"user","content":"hi"}"#, reply = #"{"role":"assistant","content":"yo"}"#
        let system = #"{"role":"system","content":"Be brief."}"#
        XCTAssertEqual(try messages("\(system),\(user)"), [.system("S\n\nBe brief."), .user("hi")], "before the first turn")
        XCTAssertEqual(try messages("\(user),\(reply),\(system),\(user)"),
                       [.system("S"), .user("hi"), .assistant("yo"), .user(note("Be brief.") + "\n\nhi")], "before a user turn")
        XCTAssertEqual(try messages("\(user),\(reply),\(system),\(reply)"),
                       [.system("S"), .user("hi"), .assistant("yo"), .user(note("Be brief.")), .assistant("yo")], "between replies")
        XCTAssertEqual(try messages("\(user),\(reply),\(system)"),
                       [.system("S"), .user("hi"), .assistant("yo"), .user(note("Be brief."))], "after the last reply")

        // Errors name the message by its place in the request.
        XCTAssertThrowsError(try messages(#"\#(user),\#(system),{"role":"robot","content":"x"}"#)) {
            XCTAssertEqual(($0 as? APIRequestError)?.message, #"messages[2].role: expected "user", "assistant" or "system""#)
        }
        XCTAssertThrowsError(try messages(#"\#(system),{"role":"user","content":3},\#(system)"#)) {
            XCTAssertEqual(($0 as? APIRequestError)?.message, "messages[1].content: expected string or blocks")
        }
        XCTAssertThrowsError(try messages(system), "there is nothing to reply to")
    }

    /// Claude Code loads most of its tools on demand (`defer_loading`). Definitions are emitted in native `[AVAILABLE_TOOLS]`
    /// control blocks right before the tool result or user turn that loads them, so the prompt before that point stays
    /// identical and cached while Mistral 5's tool-call grounding still sees every loaded tool.
    func testToolsLoadedOnDemandLeaveThePromptBeforeThemUnchanged() throws {
        let directory = NSTemporaryDirectory() + "deferred-tools-\(UUID().uuidString)"
        defer { try? FileManager.default.removeItem(atPath: directory) }
        let tok = try makeSyntheticTokenizer(in: directory)
        func tool(_ name: String, deferred: Bool = false) -> String {
            #"{"name":"\#(name)","description":"Does \#(name).","input_schema":{"type":"object","properties":{"b":{},"a":{}}}\#(deferred ? #","defer_loading":true"# : "")}"#
        }
        func parse(_ tools: [String], _ messages: [String], _ extra: String = "") throws -> ParsedChatRequest {
            try AnthropicAPI.parseRequest(body(#"{"tools":[\#(tools.joined(separator: ","))],"messages":[\#(messages.joined(separator: ","))]\#(extra)}"#))
        }
        func definition(_ name: String) -> String {
            #"{"name": "\#(name)", "description": "Does \#(name).", "parameters": {"type": "object", "properties": {"b": {}, "a": {}}}}"#
        }
        func wrapped(_ names: String...) -> String {
            "[" + names.map { #"{"type": "function", "function": \#(definition($0))}"# }.joined(separator: ", ") + "]"
        }
        func search(_ id: String) -> String {
            #"{"role":"assistant","content":[{"type":"tool_use","id":"\#(id)","name":"ToolSearch","input":{"query":"x"}}]}"#
        }
        func result(_ id: String, _ content: String, isError: Bool = false) -> String {
            let err = isError ? #","is_error":true"# : ""
            return #"{"role":"user","content":[{"type":"tool_result","tool_use_id":"\#(id)"\#(err),"content":[\#(content)]},{"type":"text","text":"Tool loaded."}]}"#
        }
        func reference(_ name: String) -> String { #"{"type":"tool_reference","tool_name":"\#(name)"}"# }
        let ask = #"{"role":"user","content":"What runs on a schedule?"}"#

        // One conversation, as Claude Code sends it: loaded tools join `tools` in alphabetical order, and a deferred
        // placeholder that is never loaded changes its place.
        let start = try parse([tool("Bash"), tool("Placeholder", deferred: true), tool("ToolSearch")], [ask])
        let first = [ask, search("t1"), result("t1", reference("CronList") + "," + reference("TaskStop"))]
        let loaded = try parse([tool("Bash"), tool("CronList", deferred: true), tool("TaskStop", deferred: true),
                                tool("Placeholder", deferred: true), tool("ToolSearch")], first)
        let more = try parse([tool("Agent", deferred: true), tool("Bash"), tool("CronList", deferred: true), tool("TaskStop", deferred: true),
                              tool("ToolSearch"), tool("Placeholder", deferred: true)],
                             first + [search("t2"), result("t2", #"{"type":"text","text":"Found one."},"# + reference("Agent"))])
        XCTAssertEqual(Array(loaded.promptTokens(tok).prefix(start.promptTokens(tok).count)), start.promptTokens(tok))
        XCTAssertEqual(Array(more.promptTokens(tok).prefix(loaded.promptTokens(tok).count)), loaded.promptTokens(tok))

        let listed = wrapped("Bash", "ToolSearch")
        XCTAssertEqual([start, loaded, more].map(\.toolsJSON), [listed, listed, listed])
        XCTAssertEqual(loaded.messages.suffix(2), [
            .tool("", callID: "t1", loadedToolsJSON: wrapped("CronList", "TaskStop")),
            .user("Tool loaded."),
        ])
        XCTAssertEqual(more.messages.dropLast().last, .tool("Found one.", callID: "t2", loadedToolsJSON: wrapped("Agent")))

        // Native `[AVAILABLE_TOOLS]` control tokens precede `[TOOL_RESULTS]`, so bare tool results still end on `[/TOOL_RESULTS]`.
        let segs = tok.chatSegments(loaded.messages, reasoningEffort: loaded.reasoningEffort, toolsJSON: loaded.toolsJSON)
        let availControlIdx = segs.lastIndex(of: .control("[AVAILABLE_TOOLS]"))
        let toolResControlIdx = segs.lastIndex(of: .control("[TOOL_RESULTS]"))
        XCTAssertNotNil(availControlIdx)
        XCTAssertNotNil(toolResControlIdx)
        XCTAssertLessThan(availControlIdx!, toolResControlIdx!)
        XCTAssertEqual(segs[availControlIdx! + 1], .text(wrapped("CronList", "TaskStop")))
        XCTAssertEqual(segs[availControlIdx! + 2], .control("[/AVAILABLE_TOOLS]"))

        // Error tool results do not register referenced tools.
        let failed = try parse([tool("Bash"), tool("CronList", deferred: true)],
                               [ask, search("t1"), result("t1", reference("CronList"), isError: true)])
        XCTAssertEqual(failed.messages.dropLast().last, .tool("Error: ", callID: "t1", loadedToolsJSON: nil))

        // A tool from a server that connected late comes in a system message, by name or with its definition.
        let addition = #"{"role":"system","content":[{"type":"text","text":"A server connected."},"#
            + #"{"type":"tool_addition","tool":{"type":"tool_reference","name":"Late"}},"#
            + #"{"type":"tool_addition","tool":{"type":"tool_definition","definition":{"name":"Inline","input_schema":{"type":"object"}}}}]}"#
        let late = try parse([tool("Bash"), tool("Late", deferred: true), tool("ToolSearch")], [ask, addition])
        XCTAssertEqual(late.toolsJSON, listed)
        let inlineWrapped = #"[{"type": "function", "function": \#(definition("Late"))}, {"type": "function", "function": {"name": "Inline", "parameters": {"type": "object"}}}]"#
        XCTAssertEqual(late.messages, [
            .user("<system-reminder>\nA server connected.\n</system-reminder>\n\nWhat runs on a schedule?",
                  loadedToolsJSON: inlineWrapped),
        ])

        // Forcing an already-loaded deferred tool leaves the initial tool list unchanged (preserving prefix cache).
        let forcedLoaded = try parse([tool("Bash"), tool("CronList", deferred: true)], first, #","tool_choice":{"type":"tool","name":"CronList"}"#)
        XCTAssertEqual(forcedLoaded.toolChoice, .named("CronList"))
        XCTAssertEqual(forcedLoaded.toolsJSON, wrapped("Bash"))

        // Forcing a deferred tool BEFORE it was ever loaded includes its schema up front so the model can call it.
        let forcedEarly = try parse([tool("Bash"), tool("CronList", deferred: true)], [ask], #","tool_choice":{"type":"tool","name":"CronList"}"#)
        XCTAssertEqual(forcedEarly.toolChoice, .named("CronList"))
        XCTAssertEqual(forcedEarly.toolsJSON, wrapped("Bash", "CronList"))

        // `tool_choice: none` suppresses both initial and deferred tools.
        let noTools = try parse([tool("Bash"), tool("CronList", deferred: true)], first, #","tool_choice":{"type":"none"}"#)
        XCTAssertNil(noTools.toolsJSON)
        XCTAssertNil(noTools.messages.dropLast().last?.loadedToolsJSON)

        // A tool the request doesn't define adds nothing.
        XCTAssertEqual(try parse([tool("Bash")], [ask, search("t1"), result("t1", reference("Gone"))]).messages.dropLast().last,
                       .tool("", callID: "t1", loadedToolsJSON: nil))

        // Anthropic's own hosted tool search can't run here, so nothing would ever load these tools. The model gets them up front.
        let hosted = try parse([#"{"type":"tool_search_tool_bm25_20251119","name":"tool_search_tool_bm25"}"#, tool("CronList", deferred: true)], [ask])
        XCTAssertEqual(hosted.toolsJSON, wrapped("CronList"))
    }

    func testRepetitionPenaltyAndLoopBreakerParsing() throws {
        let oa = try OpenAIAPI.parseRequest(body("""
        {"model":"x","temperature":0.4,"top_p":0.9,"repetition_penalty":1.12,"loop_breaker":false,
         "messages":[{"role":"user","content":"hi"}]}
        """))
        XCTAssertEqual(oa.repetitionPenalty, 1.12, accuracy: 1e-5)
        XCTAssertFalse(oa.loopBreaker)
        let oaOpts = oa.generationOptions(useMTP: true, usePrefixCache: true)
        XCTAssertEqual(oaOpts.repetitionPenalty, 1.12, accuracy: 1e-5)
        XCTAssertFalse(oaOpts.loopBreaker)
        XCTAssertTrue(oaOpts.useMTP)
        XCTAssertNotEqual(oaOpts.seed, 0, "temperature > 0 gets a non-zero random seed")

        let ant = try AnthropicAPI.parseRequest(body("""
        {"model":"m","max_tokens":64,"repetition_penalty":1.08,
         "messages":[{"role":"user","content":"hi"}]}
        """))
        XCTAssertEqual(ant.repetitionPenalty, 1.08, accuracy: 1e-5)
        XCTAssertTrue(ant.loopBreaker, "loop_breaker defaults on")
    }
}
