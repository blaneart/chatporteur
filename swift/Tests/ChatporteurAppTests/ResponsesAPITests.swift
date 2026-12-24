import Darwin
import Foundation
import XCTest
@testable import ChatporteurAppCore
@testable import ChatporteurCore

/// `POST /v1/responses`: what Codex CLI sends, and the events it needs back.
final class ResponsesAPITests: XCTestCase {
    private func parse(_ s: String) throws -> ResponsesRequest { try ResponsesAPI.parseRequest(Data(s.utf8)) }

    private func assertRejected(_ s: String, _ part: String, line: UInt = #line) {
        XCTAssertThrowsError(try parse(s), line: line) { XCTAssertTrue("\($0)".contains(part), "\($0)", line: line) }
    }

    private func events(_ sse: String) throws -> [(type: String, data: [String: Any])] {
        try sse.components(separatedBy: "\n\n").filter { !$0.isEmpty }.map { block in
            let lines = block.components(separatedBy: "\n")
            let data = try JSONText.object(Data(lines[1].dropFirst(6).utf8))
            XCTAssertEqual("event: \(data["type"] as? String ?? "?")", lines[0])
            return (data["type"] as? String ?? "?", data)
        }
    }

    // MARK: Parsing

    func testStringInputAndSettings() throws {
        let r = try parse(#"{"model":"m","instructions":"Be brief.","input":"Hi","max_output_tokens":50,"stream":true,"temperature":0.5,"top_p":0.9,"min_p":0.01,"reasoning":{"effort":"xhigh"},"store":true}"#)
        XCTAssertEqual(r.chat.messages, [.system("Be brief."), .user("Hi")])
        XCTAssertEqual(r.chat.maxTokens, 50)
        XCTAssertEqual(r.chat.reasoningEffort, .max)
        XCTAssertTrue(r.chat.stream)
        XCTAssertEqual([r.chat.temperature, r.chat.topP, r.chat.minP], [0.5, 0.9, 0.01])
        XCTAssertEqual(r.echo["store"] as? Bool, false, "nothing is stored, whatever the request says")

        for none in [#"{"input":"Hi"}"#, #"{"input":"Hi","max_output_tokens":null,"reasoning":{"summary":"auto"},"previous_response_id":null}"#,
                     #"{"input":"Hi","max_output_tokens":-1,"reasoning":null}"#] {
            let d = try ResponsesAPI.parseRequest(Data(none.utf8), defaultEffort: .low)
            XCTAssertEqual(d.chat.maxTokens, ParsedChatRequest.largestTokenLimit, "only the context window limits the reply")
            XCTAssertEqual(d.chat.reasoningEffort, .low)
        }
    }

    /// The second request of a Codex turn, shortened.
    func testCodexConversationBecomesOneReplyPerAssistantTurn() throws {
        let r = try parse(#"""
        {"input":[
          {"type":"message","id":"msg_1","role":"developer","content":[{"type":"input_text","text":"You are a coding agent."}]},
          {"type":"message","role":"developer","content":[{"type":"input_text","text":"Skills"}]},
          {"type":"message","role":"user","content":[{"type":"input_text","text":"<environment_context/>"}]},
          {"role":"user","content":"Run it"},
          {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"Two commands."}],"encrypted_content":null},
          {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Running."}]},
          {"type":"function_call","call_id":"call_1","name":"exec_command","arguments":"{\"cmd\": \"ls\"}"},
          {"type":"function_call","call_id":"call_2","name":"close_agent","namespace":"multi_agent_v1","arguments":"{}"},
          {"type":"function_call_output","call_id":"call_1","output":"a.txt"},
          {"type":"function_call_output","call_id":"call_2","output":[{"type":"input_text","text":"closed"}]},
          {"type":"reasoning","summary":[{"type":"summary_text","text":"another model's"}],"encrypted_content":"gAAA"},
          {"type":"custom_tool_call","call_id":"call_3","name":"apply_patch","input":"*** \"x\"\n"},
          {"type":"custom_tool_call_output","call_id":"call_3","output":"ok"},
          {"type":"web_search_call","status":"completed"},
          {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Done."}]},
          {"type":"message","role":"developer","content":[{"type":"input_text","text":"Sandbox changed."}]},
          {"type":"message","role":"user","content":[{"type":"input_text","text":"Thanks"}]}
        ]}
        """#)
        XCTAssertEqual(r.chat.messages, [
            .system("You are a coding agent.\n\nSkills"), .user("<environment_context/>"), .user("Run it"),
            .assistant("Running.", reasoning: "Two commands.", toolCalls: [
                ToolCall(id: "call_1", name: "exec_command", argumentsJSON: #"{"cmd": "ls"}"#),
                ToolCall(id: "call_2", name: "multi_agent_v1__close_agent", argumentsJSON: "{}")]),
            .tool("a.txt", callID: "call_1"), .tool("closed", callID: "call_2"),
            .assistant("", toolCalls: [ToolCall(id: "call_3", name: "apply_patch", argumentsJSON: #"{"input": "*** \"x\"\n"}"#)]),
            .tool("ok", callID: "call_3"), .assistant("Done."),
            .user("<system-reminder>\nSandbox changed.\n</system-reminder>"), .user("Thanks"),
        ])
    }

    private let tools = #"""
    "tools":[{"type":"function","name":"run","description":"d","strict":false,"parameters":{"type":"object","properties":{"z":{"type":"string"},"a":{"type":"string"}}}},
             {"type":"namespace","name":"agents","description":"n","tools":[{"type":"function","name":"close","parameters":{"type":"object","properties":{}}}]},
             {"type":"custom","name":"apply_patch","description":"Edit files.","format":{"type":"grammar","syntax":"lark","definition":"start: x"}},
             {"type":"web_search","external_web_access":false}]
    """#

    func testToolsBecomeFunctions() throws {
        let r = try parse(#"{"input":"x",\#(tools)}"#)
        XCTAssertEqual(r.chat.toolsJSON, #"[{"type": "function", "function": {"name": "run", "description": "d", "parameters": {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "string"}}}}}, "#
            + #"{"type": "function", "function": {"name": "agents__close", "parameters": {"type": "object", "properties": {}}}}, "#
            + #"{"type": "function", "function": {"name": "apply_patch", "description": "Edit files.\n\n`input` must follow this lark grammar:\nstart: x", "#
            + #""parameters": {"type": "object", "properties": {"input": {"type": "string", "description": "The tool's whole input, as plain text."}}, "required": ["input"]}}}]"#,
            "key order kept, hosted tools left out")
        XCTAssertEqual(r.tools, ["run": ResponsesTool(name: "run"), "agents__close": ResponsesTool(name: "close", namespace: "agents"),
                                 "apply_patch": ResponsesTool(name: "apply_patch", isCustom: true)])
        XCTAssertEqual(ResponsesTool.modelName("run", namespace: "functions"), "run")
        XCTAssertEqual(ResponsesTool.modelName("add", namespace: "mcp__calc__"), "mcp__calc__add")
        assertRejected(#"{"input":"x","tools":[{"type":"function","name":"f"},{"type":"custom","name":"f"}]}"#, "more than one tool")
    }

    func testToolChoice() throws {
        func choice(_ c: String) throws -> ResponsesRequest { try parse(#"{"input":"x",\#(tools),"tool_choice":\#(c)}"#) }
        XCTAssertEqual(try choice(#""auto""#).chat.toolChoice, .auto)
        XCTAssertEqual(try choice(#""required""#).chat.toolChoice, .required)
        XCTAssertNil(try choice(#""none""#).chat.toolsJSON)
        XCTAssertEqual(try choice(#"{"type":"function","name":"run"}"#).chat.toolChoice, .named("run"))
        XCTAssertEqual(try choice(#"{"type":"custom","name":"apply_patch"}"#).chat.toolChoice, .named("apply_patch"))
        let some = try choice(#"{"type":"allowed_tools","mode":"required","tools":[{"type":"function","name":"run"}]}"#)
        XCTAssertEqual(some.chat.toolChoice, .required)
        XCTAssertEqual(Set(some.tools.keys), ["run"])
        XCTAssertThrowsError(try choice(#"{"type":"web_search"}"#))
        XCTAssertThrowsError(try choice(#"{"type":"function","name":"missing"}"#))
    }

    func testUnsupportedRequestsAreRejected() {
        assertRejected(#"{"input":"x","previous_response_id":"resp_1"}"#, "previous_response_id: this server doesn't store")
        assertRejected(#"{"input":"x","conversation":"conv_1"}"#, "conversation: ")
        assertRejected(#"{"input":"x","background":true}"#, "background")
        assertRejected(#"{"input":"x","text":{"format":{"type":"json_schema","name":"n","schema":{}}}}"#, "text.format")
        assertRejected(#"{"input":[{"type":"item_reference","id":"msg_1"}]}"#, "input[0]: this server doesn't store items")
        assertRejected(#"{"input":[{"role":"user","content":"x"},{"type":"compaction","encrypted_content":"g"}]}"#, #"input[1].type: "compaction""#)
        assertRejected(#"{"input":[{"role":"user","content":[{"type":"input_file","file_id":"f"}]}]}"#, "input_file")
        assertRejected(#"{"input":[{"role":"user","content":[{"type":"input_image","file_id":"f"}]}]}"#, "image_url")
        assertRejected(#"{"input":[]}"#, "expected a user message")
        assertRejected(#"{"messages":[]}"#, "input: expected")
    }

    // MARK: Streaming

    func testStreamEventSequence() throws {
        var enc = ResponsesAPI.Encoder(id: "resp_1", model: "m", created: 5, request: try parse(#"{"input":"x",\#(tools)}"#))
        var t = TelemetrySnapshot()
        t.promptTokens = 100; t.cachedPrefixTokens = 60; t.generatedTokens = 20
        var sse = enc.start() + enc.reasoning("Let ") + enc.reasoning("me.") + enc.text("\n\n") + enc.text("On ") + enc.text("it.")
        sse += enc.toolCall(ToolCall(id: "call_1", name: "agents__close", argumentsJSON: #"{"a": 1}"#)) + enc.text("\n")
        sse += enc.toolCall(ToolCall(id: "call_2", name: "apply_patch", argumentsJSON: #"{"input": "*** Begin\n"}"#))
        sse += enc.finish(.eos, telemetry: t, reasoningTokens: 7)
        let ev = try events(sse)
        XCTAssertEqual(ev.map(\.type), [
            "response.created", "response.in_progress",
            "response.output_item.added", "response.content_part.added", "response.reasoning_text.delta", "response.reasoning_text.delta",
            "response.reasoning_text.done", "response.content_part.done", "response.output_item.done",
            "response.output_item.added", "response.content_part.added", "response.output_text.delta", "response.output_text.delta",
            "response.output_text.done", "response.content_part.done", "response.output_item.done",
            "response.output_item.added", "response.function_call_arguments.delta", "response.function_call_arguments.done", "response.output_item.done",
            "response.output_item.added", "response.custom_tool_call_input.delta", "response.custom_tool_call_input.done", "response.output_item.done",
            "response.completed"])
        XCTAssertEqual(ev.compactMap { $0.data["sequence_number"] as? Int }, Array(0..<ev.count))
        XCTAssertEqual(ev[2..<24].compactMap { $0.data["output_index"] as? Int },
                       Array(repeating: 0, count: 7) + Array(repeating: 1, count: 7) + Array(repeating: 2, count: 4) + Array(repeating: 3, count: 4))
        XCTAssertEqual(ev[11].data["delta"] as? String, "\n\nOn ", "whitespace waits for the text it belongs to")
        XCTAssertEqual(ev[13].data["text"] as? String, "\n\nOn it.")

        let items = ev.filter { $0.type == "response.output_item.done" }.compactMap { $0.data["item"] as? [String: Any] }
        XCTAssertEqual(items.map { $0["type"] as? String }, ["reasoning", "message", "function_call", "custom_tool_call"])
        XCTAssertEqual((items[0]["content"] as? [[String: Any]])?.first?["text"] as? String, "Let me.")
        XCTAssertEqual(items[2]["name"] as? String, "close")
        XCTAssertEqual(items[2]["namespace"] as? String, "agents")
        XCTAssertEqual(items[2]["arguments"] as? String, #"{"a": 1}"#)
        XCTAssertEqual(items[2]["call_id"] as? String, "call_1")
        XCTAssertEqual(items[3]["input"] as? String, "*** Begin\n")
        XCTAssertNil(items[3]["namespace"])
        XCTAssertEqual(ev[4].data["item_id"] as? String, items[0]["id"] as? String)

        let final = try XCTUnwrap(ev.last?.data["response"] as? [String: Any])
        XCTAssertEqual(final["status"] as? String, "completed")
        XCTAssertEqual(final["id"] as? String, "resp_1")
        XCTAssertEqual((final["output"] as? [[String: Any]])?.map { $0["id"] as? String }, items.map { $0["id"] as? String })
        XCTAssertEqual(JSONText.encode(final["usage"]!), #"{"input_tokens":100,"input_tokens_details":{"cache_write_tokens":0,"cached_tokens":60},"output_tokens":20,"output_tokens_details":{"reasoning_tokens":7},"total_tokens":120}"#)

        // Sent back, the items become the reply they came from.
        let input = [["role": "user", "content": "x"]] + (final["output"] as! [[String: Any]])
        let again = try ResponsesAPI.parseRequest(JSONSerialization.data(withJSONObject: ["input": input]))
        XCTAssertEqual(again.chat.messages.last, .assistant("\n\nOn it.", reasoning: "Let me.", toolCalls: [
            ToolCall(id: "call_1", name: "agents__close", argumentsJSON: #"{"a": 1}"#),
            ToolCall(id: "call_2", name: "apply_patch", argumentsJSON: #"{"input": "*** Begin\n"}"#)]))
    }

    func testRepliesThatDoNotComplete() throws {
        for reason in [FinishReason.maxTokens, .contextFull] {
            var enc = ResponsesAPI.Encoder(id: "resp_1", model: "m", created: 5, request: try parse(#"{"input":"x"}"#))
            let last = try XCTUnwrap(events(enc.text("Half") + enc.finish(reason, telemetry: TelemetrySnapshot(), reasoningTokens: 0)).last)
            XCTAssertEqual(last.type, "response.incomplete")
            let response = last.data["response"] as? [String: Any]
            XCTAssertEqual((response?["incomplete_details"] as? [String: Any])?["reason"] as? String, "max_output_tokens")
            XCTAssertEqual((response?["output"] as? [[String: Any]])?.first?["status"] as? String, "incomplete")
        }
        var enc = ResponsesAPI.Encoder(id: "resp_1", model: "m", created: 5, request: try parse(#"{"input":"x"}"#))
        let ev = try events(enc.text("Half") + enc.fail("broke"))
        XCTAssertEqual(ev.suffix(2).map(\.type), ["response.output_item.done", "response.failed"])
        XCTAssertEqual(((ev.last?.data["response"] as? [String: Any])?["error"] as? [String: Any])?["message"] as? String, "broke")
    }
}

/// The endpoint on a real server with a tiny engine.
final class ResponsesEndpointTests: XCTestCase {
    private var directory = ""
    private var engine: MistralEngine!
    private var server: LocalHTTPServer!

    override func setUpWithError() throws {
        directory = NSTemporaryDirectory() + "responses-\(UUID().uuidString)"
        engine = try makeTinyEngine(tokenizer: makeSyntheticTokenizer(in: directory))
        server = try LocalHTTPServer(config: LocalServerConfig(port: 0, pingInterval: 0.05))
        server.attach(engine, name: "tiny")
        server.start()
    }

    override func tearDown() {
        server.stop()
        engine.releaseResources()
        try? FileManager.default.removeItem(atPath: directory)
    }

    private let tools: [[String: Any]] = [["type": "function", "name": "f", "parameters": ["type": "object"]]]

    private func request(_ body: [String: Any], method: String = "POST") throws -> URLRequest {
        var r = URLRequest(url: URL(string: "http://127.0.0.1:\(server.boundPort)/v1/responses")!)
        r.httpMethod = method
        if method == "POST" { r.httpBody = try JSONSerialization.data(withJSONObject: ["input": "hi"].merging(body) { $1 }) }
        return r
    }

    private func post(_ body: [String: Any]) async throws -> (status: Int, text: String, json: [String: Any]) {
        let (data, response) = try await URLSession.shared.data(for: request(body))
        let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        return ((response as! HTTPURLResponse).statusCode, String(decoding: data, as: UTF8.self), json ?? [:])
    }

    @discardableResult
    private func script(_ text: String, ended: Bool = true) -> Int {
        let tok = engine.tokenizer!
        engine.testReply = tok.encode(text) + (ended ? [tok.eosTokenId] : [])
        return engine.testReply.count
    }

    /// The response object, from a plain reply or the last event of a stream.
    private func response(_ body: [String: Any], stream: Bool) async throws -> [String: Any] {
        let r = try await post(body.merging(["stream": stream]) { $1 })
        XCTAssertEqual(r.status, 200, r.text)
        guard stream else { return r.json }
        let last = try XCTUnwrap(r.text.components(separatedBy: "\n\n").last { $0.hasPrefix("event: response.") })
        let data = try JSONText.object(Data(last.components(separatedBy: "\ndata: ")[1].utf8))
        return try XCTUnwrap(data["response"] as? [String: Any])
    }

    func testReplyWithReasoningAndACall() async throws {
        script(#"[THINK]Hm[/THINK]Ok[TOOL_CALLS]f[ARGS]{"a": 1}"#)
        for stream in [false, true] {
            let r = try await response(["tools": tools], stream: stream)
            XCTAssertEqual(r["status"] as? String, "completed")
            XCTAssertEqual(r["object"] as? String, "response")
            XCTAssertEqual(r["model"] as? String, "tiny")
            let output = try XCTUnwrap(r["output"] as? [[String: Any]])
            XCTAssertEqual(output.map { $0["type"] as? String }, ["reasoning", "message", "function_call"], "stream \(stream)")
            XCTAssertEqual((output.first?["content"] as? [[String: Any]])?.first?["text"] as? String, "Hm")
            XCTAssertEqual(output.last?["arguments"] as? String, #"{"a": 1}"#)
            let usage = try XCTUnwrap(r["usage"] as? [String: Any])
            XCTAssertEqual((usage["output_tokens_details"] as? [String: Any])?["reasoning_tokens"] as? Int, 3, "[THINK], H and m")
            XCTAssertEqual(usage["total_tokens"] as? Int, (usage["input_tokens"] as! Int) + (usage["output_tokens"] as! Int))
        }
        XCTAssertEqual(server.requestCount, 2)
    }

    func testNamedToolChoiceReturnsThatCall() async throws {
        script(#"{"a": 1}"#)
        let r = try await response(["tools": tools, "tool_choice": ["type": "function", "name": "f"]], stream: false)
        let call = try XCTUnwrap((r["output"] as? [[String: Any]])?.last)
        XCTAssertEqual(call["name"] as? String, "f")
        XCTAssertEqual(call["arguments"] as? String, #"{"a": 1}"#)
    }

    func testReplyCutOffInsideACallIsIncomplete() async throws {
        let n = script(#"Ok[TOOL_CALLS]f[ARGS]{"p":"/t"#, ended: false)
        for stream in [false, true] {
            let r = try await response(["tools": tools, "max_output_tokens": n], stream: stream)
            XCTAssertEqual(r["status"] as? String, "incomplete")
            XCTAssertEqual((r["output"] as? [[String: Any]])?.map { $0["type"] as? String }, ["message"], "the unfinished call isn't sent")
        }
    }

    func testReplyWithoutALimitRunsToTheEndOfTheContext() async throws {
        script(String(repeating: "a", count: 500), ended: false)   // the engine's context is 256 tokens
        let r = try await response([:], stream: false)
        XCTAssertEqual(r["status"] as? String, "incomplete")
        let usage = try XCTUnwrap(r["usage"] as? [String: Any])
        XCTAssertGreaterThan(usage["total_tokens"] as! Int, 240)
    }

    func testErrors() async throws {
        for stream in [false, true] {
            let long = try await post(["input": String(repeating: "a b ", count: 100), "stream": stream])
            XCTAssertEqual(long.status, 400)
            let error = long.json["error"] as? [String: Any]
            XCTAssertEqual(error?["code"] as? String, "context_length_exceeded", "Codex looks for this code")
            XCTAssertTrue((error?["message"] as? String ?? "").hasPrefix("prompt is too long: "))
        }
        let stored = try await post(["previous_response_id": "resp_1"])
        XCTAssertEqual(stored.status, 400)
        let (_, get) = try await URLSession.shared.data(for: request([:], method: "GET"))
        XCTAssertEqual((get as! HTTPURLResponse).statusCode, 405)
        server.detach()
        let unloaded = try await post([:])
        XCTAssertEqual(unloaded.status, 503)
    }

    /// Waits behind another request, as it would behind a long prompt.
    func testStreamSendsEventsWhileItWaits() async throws {
        script("Ok")
        let busy = expectation(description: "engine is busy"), release = DispatchSemaphore(value: 0)
        let e = engine!
        Thread.detachNewThread {
            var waited = false
            _ = try? e.generateTokens(prompt: Array(70..<80), options: GenerationOptions(maxTokens: 1)) { _ in
                if !waited { waited = true; busy.fulfill(); release.wait() }
            }
        }
        await fulfillment(of: [busy], timeout: 10)
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.5) { release.signal() }
        let r = try await post(["stream": true])
        XCTAssertGreaterThan(r.text.components(separatedBy: "event: keepalive\ndata: {\"type\":\"keepalive\"}\n\n").count, 2, r.text)
        XCTAssertTrue(r.text.contains("event: response.completed"))
    }

    func testDisconnectStopsTheReply() throws {
        let finished = expectation(description: "request ends")
        nonisolated(unsafe) var generated = 0
        server.onRequestCompleted = { telemetry, _ in generated = telemetry.generatedTokens; finished.fulfill() }
        let started = DispatchSemaphore(value: 0)
        engine.testDraftProvider = { _, _ in started.signal(); usleep(20_000); return [] }   // slow each step down
        let task = URLSession.shared.dataTask(with: try request([:]))
        task.resume()
        started.wait()
        task.cancel()
        wait(for: [finished], timeout: 10)
        XCTAssertLessThan(generated, 20)
    }
}
