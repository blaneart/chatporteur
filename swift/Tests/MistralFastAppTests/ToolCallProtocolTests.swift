import Foundation
import XCTest
@testable import MistralFastAppCore
import MistralFastCore

/// Tool calling over `mistral-fast-swift serve`: Anthropic `tool_use` / `input_json_delta` / `stop_reason: tool_use`
/// and OpenAI `tool_calls` / `finish_reason: tool_calls`.
final class ToolCallProtocolTests: XCTestCase {
    func body(_ s: String) -> Data { Data(s.utf8) }
    static let tokDir = testNanoModelDirectory

    func events(_ sse: String) throws -> [(String, [String: Any])] {
        try sse.components(separatedBy: "\n\n").filter { !$0.isEmpty }.map { block in
            let lines = block.components(separatedBy: "\n")
            let data = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lines[1].dropFirst(6).utf8)) as? [String: Any])
            let name = String(lines[0].dropFirst(7))
            XCTAssertEqual(data["type"] as? String, name)
            return (name, data)
        }
    }

    static let anthropicTurn2 = """
    {"model":"claude","max_tokens":256,"stream":false,
     "tools":[{"name":"get_weather","description":"Get the current weather for a city.",
               "input_schema":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}},
              {"type":"web_search_20250305","name":"web_search","max_uses":5}],
     "messages":[
       {"role":"user","content":"What is the weather in Paris right now?"},
       {"role":"assistant","content":[{"type":"thinking","thinking":"Need weather.","signature":"s"},
                                      {"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}]},
       {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1",
                                  "content":[{"type":"text","text":"{\\"temp_c\\": 14, \\"condition\\": \\"cloudy\\"}"}]}]},
       {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_2","is_error":true,"content":"timeout"}]}
     ]}
    """

    func testAnthropicToolsToolUseAndToolResultRendering() throws {
        let r = try AnthropicAPI.parseRequest(body(Self.anthropicTurn2))
        XCTAssertEqual(r.toolsJSON, #"[{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}}]"#,
                       "Anthropic input_schema -> Mistral function tool, key order kept, server tools dropped")
        XCTAssertEqual(r.messages, [
            .user("What is the weather in Paris right now?"),
            .assistant("", reasoning: "Need weather.",
                       toolCalls: [ToolCall(id: "toolu_1", name: "get_weather", argumentsJSON: #"{"city": "Paris"}"#)]),
            .tool(#"{"temp_c": 14, "condition": "cloudy"}"#, callID: "toolu_1"),
            .tool("Error: timeout", callID: "toolu_2"),
        ])
        // tool_choice none -> no tools
        let none = try AnthropicAPI.parseRequest(body(#"{"tool_choice":{"type":"none"},"tools":[{"name":"f","input_schema":{}}],"messages":[{"role":"user","content":"x"}]}"#))
        XCTAssertNil(none.toolsJSON)
        guard let tok = try? TekkenTokenizer(modelDirectory: Self.tokDir) else { throw XCTSkip("needs the real tokenizer.json") }
        let s = r.renderedPrompt(tok)
        XCTAssertEqual(s, "<s>[AVAILABLE_TOOLS]" + r.toolsJSON! + "[/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"medium\"}[/MODEL_SETTINGS]"
                       + "[INST]What is the weather in Paris right now?[/INST][THINK]Need weather.[/THINK]"
                       + "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}</s>"
                       + "[TOOL_RESULTS]{\"temp_c\": 14, \"condition\": \"cloudy\"}[/TOOL_RESULTS][TOOL_RESULTS]Error: timeout[/TOOL_RESULTS]")
        let ids = r.promptTokens(tok)
        XCTAssertTrue(ids.contains(5) && ids.contains(6) && ids.contains(9) && ids.contains(32) && ids.contains(7) && ids.contains(8))
    }

    func testAnthropicNonStreamingToolUse() throws {
        let calls = [ToolCall(id: "call_abc", name: "get_weather", argumentsJSON: #"{"city": "Paris"}"#),
                     ToolCall(id: "call_def", name: "get_time", argumentsJSON: #"{"tz": {"name": "CET"}}"#)]
        let m = AnthropicAPI.message(id: "msg_1", model: "m", reasoning: "Need it.", text: "\n\n", toolCalls: calls,
                                     stopReason: AnthropicAPI.stopReason(.toolCalls), inputTokens: 10, outputTokens: 5)
        let j = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(JSONText.encode(m).utf8)) as? [String: Any])
        XCTAssertEqual(j["stop_reason"] as? String, "tool_use")
        let content = try XCTUnwrap(j["content"] as? [[String: Any]])
        XCTAssertEqual(content.map { $0["type"] as? String }, ["thinking", "tool_use", "tool_use"], "whitespace-only text dropped")
        XCTAssertEqual(content[1]["id"] as? String, "toolu_abc")
        XCTAssertEqual(content[1]["name"] as? String, "get_weather")
        XCTAssertEqual(content[1]["input"] as? [String: String], ["city": "Paris"])
        XCTAssertEqual((content[2]["input"] as? [String: Any])?["tz"] as? [String: String], ["name": "CET"])
        // visible text before the call is kept
        let withText = AnthropicAPI.message(id: "m", model: "m", reasoning: "", text: "Let me check.", toolCalls: [calls[0]],
                                            stopReason: "tool_use", inputTokens: 1, outputTokens: 1)
        XCTAssertEqual((withText["content"] as? [[String: Any]])?.map { $0["type"] as? String }, ["text", "tool_use"])
    }

    func testAnthropicStreamingToolUseEvents() throws {
        var enc = AnthropicAPI.StreamEncoder(id: "msg_1", model: "m", inputTokens: 20)
        var sse = enc.start()
        sse += enc.reasoning("Need weather.")
        sse += enc.text("\n\n")
        sse += enc.toolUse(ToolCall(id: "call_1", name: "get_weather", argumentsJSON: #"{"city": "Paris"}"#))
        sse += enc.toolUse(ToolCall(id: "call_2", name: "get_weather", argumentsJSON: #"{"city": "Lyon"#))
        sse += enc.finish(stopReason: AnthropicAPI.stopReason(.toolCalls), outputTokens: 9, cachedTokens: 12)
        let ev = try events(sse)
        XCTAssertEqual(ev.map(\.0), ["message_start",
                                    "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop",
                                    "content_block_start", "content_block_delta", "content_block_stop",
                                    "content_block_start", "content_block_delta", "content_block_stop",
                                    "message_delta", "message_stop"])
        let start = try XCTUnwrap(ev[5].1["content_block"] as? [String: Any])
        XCTAssertEqual(start["type"] as? String, "tool_use")
        XCTAssertEqual(start["id"] as? String, "toolu_1")
        XCTAssertEqual(start["name"] as? String, "get_weather")
        XCTAssertEqual((start["input"] as? [String: Any])?.isEmpty, true)
        XCTAssertEqual(ev[5].1["index"] as? Int, 1)
        let delta = try XCTUnwrap(ev[6].1["delta"] as? [String: Any])
        XCTAssertEqual(delta["type"] as? String, "input_json_delta")
        let partial = try XCTUnwrap(delta["partial_json"] as? String)
        XCTAssertEqual(try JSONSerialization.jsonObject(with: Data(partial.utf8)) as? [String: String], ["city": "Paris"])
        // malformed (truncated) model args still stream as a valid JSON object
        let partial2 = try XCTUnwrap((ev[9].1["delta"] as? [String: Any])?["partial_json"] as? String)
        XCTAssertNotNil(try JSONSerialization.jsonObject(with: Data(partial2.utf8)) as? [String: Any])
        XCTAssertEqual(ev[10].1["index"] as? Int, 2)
        XCTAssertEqual((ev[11].1["delta"] as? [String: Any])?["stop_reason"] as? String, "tool_use")
        XCTAssertEqual(enc.toolUseCount, 2)
    }

    func testOpenAIToolsParsingAndToolCallsResponses() throws {
        let r = try OpenAIAPI.parseRequest(body("""
        {"messages":[{"role":"user","content":"Paris?"},
                     {"role":"assistant","content":null,"tool_calls":[{"id":"call_9","type":"function",
                       "function":{"name":"get_weather","arguments":"{\\"city\\":\\"Paris\\"}"}}]},
                     {"role":"tool","tool_call_id":"call_9","content":"14C"}],
         "tools":[{"type":"function","function":{"name":"get_weather","description":"d","parameters":{"type":"object","properties":{}}}}]}
        """))
        XCTAssertEqual(r.toolsJSON, #"[{"type": "function", "function": {"name": "get_weather", "description": "d", "parameters": {"type": "object", "properties": {}}}}]"#)
        XCTAssertEqual(r.messages, [.user("Paris?"),
                                    .assistant("", toolCalls: [ToolCall(id: "call_9", name: "get_weather", argumentsJSON: #"{"city":"Paris"}"#)]),
                                    .tool("14C", callID: "call_9")])
        XCTAssertEqual(OpenAIAPI.finishReason(.toolCalls), "tool_calls")

        let tc = ToolCall(id: "call_1", name: "get_weather", argumentsJSON: #"{"city": "Paris"}"#)
        var t = TelemetrySnapshot(); t.promptTokens = 3
        let full = OpenAIAPI.completion(id: "i", model: "m", created: 1, content: "\n", reasoning: "r", toolCalls: [tc],
                                        finishReason: OpenAIAPI.finishReason(.toolCalls), telemetry: t)
        let j = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(JSONText.encode(full).utf8)) as? [String: Any])
        let choice = try XCTUnwrap((j["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
        let msg = try XCTUnwrap(choice["message"] as? [String: Any])
        XCTAssertTrue(msg["content"] is NSNull)
        let calls = try XCTUnwrap(msg["tool_calls"] as? [[String: Any]])
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls[0]["id"] as? String, "call_1")
        XCTAssertEqual(calls[0]["type"] as? String, "function")
        let fn = try XCTUnwrap(calls[0]["function"] as? [String: Any])
        XCTAssertEqual(fn["name"] as? String, "get_weather")
        XCTAssertEqual(fn["arguments"] as? String, #"{"city": "Paris"}"#)

        let chunk = OpenAIAPI.chunk(id: "i", model: "m", created: 1, toolCall: (0, tc))
        let cj = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(OpenAIAPI.sse(chunk).dropFirst(6).dropLast(2).utf8)) as? [String: Any])
        let delta = try XCTUnwrap(((cj["choices"] as? [[String: Any]])?.first?["delta"]) as? [String: Any])
        let dcalls = try XCTUnwrap(delta["tool_calls"] as? [[String: Any]])
        XCTAssertEqual(dcalls[0]["index"] as? Int, 0)
        XCTAssertEqual((dcalls[0]["function"] as? [String: Any])?["arguments"] as? String, #"{"city": "Paris"}"#)
        let fin = OpenAIAPI.chunk(id: "i", model: "m", created: 1, finishReason: OpenAIAPI.finishReason(.toolCalls))
        XCTAssertEqual(((fin["choices"] as? [[String: Any]])?.first?["finish_reason"]) as? String, "tool_calls")
    }

    func testNativeClientFormatsToolCallsForTranscript() {
        let s = NativeMetalInferenceClient.formatToolCall(ToolCall(id: "c", name: "get_weather", argumentsJSON: #"{"city": "Paris"}"#))
        XCTAssertTrue(s.contains("**Tool call** `get_weather`"))
        XCTAssertTrue(s.contains("```json\n{\n  \"city\" : \"Paris\"\n}\n```"))
        let raw = NativeMetalInferenceClient.formatToolCall(ToolCall(id: "c", name: "f", argumentsJSON: "{\"_raw_arguments\":\"x=1\"}"))
        XCTAssertTrue(raw.contains("x=1"), "nothing is lost")
    }

    @MainActor
    func testFreshInstallDefaultsAndSavedPrefsWin() throws {
        let suite = "ToolCallProtocolTests.defaults.\(UUID().uuidString)"
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(suite)
        let d = try XCTUnwrap(UserDefaults(suiteName: suite))
        let fresh = AppState(store: ConversationStore(directory: dir), defaults: d, sampleMemory: false) { MockBackend() }
        XCTAssertFalse(fresh.nativeDemoMode)
        XCTAssertTrue(fresh.apiServerEnabled)
        XCTAssertEqual(fresh.apiServerPort, 8766)
        // Ignore the retired demo preference while keeping the API settings.
        let suite2 = suite + ".saved"
        let d2 = try XCTUnwrap(UserDefaults(suiteName: suite2))
        d2.set(true, forKey: "nativeDemoMode")
        d2.set(false, forKey: "api.enabled")
        d2.set(8790, forKey: "api.port")
        let saved = AppState(store: ConversationStore(directory: dir), defaults: d2, sampleMemory: false) { MockBackend() }
        XCTAssertFalse(saved.nativeDemoMode)
        XCTAssertFalse(saved.apiServerEnabled)
        XCTAssertEqual(saved.apiServerPort, 8790)
        d.removePersistentDomain(forName: suite)
        d2.removePersistentDomain(forName: suite2)
    }
}
