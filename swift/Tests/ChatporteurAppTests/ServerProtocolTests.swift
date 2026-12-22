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
