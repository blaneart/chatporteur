import Darwin
import Foundation
import XCTest
@testable import ChatporteurAppCore
@testable import ChatporteurCore

/// Stop sequences, tool choice, over-long prompts, pings and disconnects, against a real server and tiny engine.
final class APIRequestHandlingTests: XCTestCase {
    private var directory = ""
    private var engine: MistralEngine!
    private var server: LocalHTTPServer!

    override func setUpWithError() throws {
        directory = NSTemporaryDirectory() + "api-requests-\(UUID().uuidString)"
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

    private let chatPath = "/v1/chat/completions", messagesPath = "/v1/messages"

    private func body(_ content: String = "hi", _ extra: [String: Any] = [:]) -> [String: Any] {
        ["messages": [["role": "user", "content": content]], "max_tokens": 40, "temperature": 0]
            .merging(extra) { $1 }
    }

    private func post(_ path: String, _ body: [String: Any]) async throws -> (status: Int, text: String, json: [String: Any]) {
        var r = URLRequest(url: URL(string: "http://127.0.0.1:\(server.boundPort)\(path)")!)
        r.httpMethod = "POST"
        r.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await URLSession.shared.data(for: r)
        let json = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        return ((response as! HTTPURLResponse).statusCode, String(decoding: data, as: UTF8.self), json ?? [:])
    }

    /// Send a request on a bare socket and leave it open.
    private func open(_ path: String, _ body: [String: Any]) throws -> Int32 {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(server.boundPort)).bigEndian
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr)
        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        XCTAssertEqual(rc, 0)
        let data = try JSONSerialization.data(withJSONObject: body)
        let request = Data("POST \(path) HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: \(data.count)\r\n\r\n".utf8) + data
        XCTAssertEqual(request.withUnsafeBytes { Darwin.write(fd, $0.baseAddress!, request.count) }, request.count)
        return fd
    }

    /// Hold the engine with another request, so the next one waits as it would behind a long prompt.
    private func whileEngineIsBusy(_ work: () throws -> Void) rethrows {
        let busy = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0), done = DispatchSemaphore(value: 0)
        let e = engine!
        Thread.detachNewThread {
            var waited = false
            _ = try? e.generateTokens(prompt: Array(70..<80), options: GenerationOptions(maxTokens: 1)) { _ in
                if !waited { waited = true; busy.signal(); release.wait() }
            }
            done.signal()
        }
        busy.wait()
        defer { release.signal(); done.wait() }
        try work()
    }

    // MARK: Stop sequences

    func testStopFilterHoldsBackPartialMatches() {
        func run(_ stops: [String], _ pieces: [String]) -> (text: [String], matched: String?) {
            var f = StopSequenceFilter(stops)
            var out: [String] = []
            let events = pieces.map(GenerationEvent.content) + [.finished(reason: .eos, telemetry: TelemetrySnapshot())]
            for e in events { for case .content(let s) in f.filter(e) { out.append(s) } }
            return (out, f.matched)
        }
        XCTAssertEqual(run(["END"], ["one E", "N", "D two"]).text, ["one "])
        XCTAssertEqual(run(["END"], ["one E", "N", "D two"]).matched, "END")
        XCTAssertEqual(run(["END"], ["one E", "Nd"]).text, ["one ", "ENd"], "a false start is released")
        XCTAssertEqual(run(["END"], ["one EN"]).text, ["one ", "EN"], "and so is one cut off by the end")
        XCTAssertEqual(run(["ab!", "b"], ["xab"]).text, ["xa"], "a full match beats a longer partial one")
        XCTAssertEqual(run(["\n"], ["a\r\nb"]).text, ["a\r"])
        XCTAssertEqual(run(["🚀"], ["é🚀z"]).text, ["é"])
        XCTAssertEqual(run([], ["a", "b"]).text, ["a", "b"])
    }

    func testStopSequencesEndTheReply() async throws {
        let full = try await post(chatPath, body())
        let message = (full.json["choices"] as? [[String: Any]])?.first?["message"] as? [String: Any]
        let text = try XCTUnwrap(message?["content"] as? String)
        // Any printable character from the middle of the tiny model's (meaningless) answer.
        let stop = String(try XCTUnwrap(text.dropFirst(4).first { $0.isASCII && !$0.isWhitespace }, "answer: \(text)"))
        let expected = String(text[..<text.range(of: stop)!.lowerBound])

        let openAI = try await post(chatPath, body("hi", ["stop": stop]))
        let choice = try XCTUnwrap((openAI.json["choices"] as? [[String: Any]])?.first)
        XCTAssertEqual((choice["message"] as? [String: Any])?["content"] as? String, expected)
        XCTAssertEqual(choice["finish_reason"] as? String, "stop")
        let used = (openAI.json["usage"] as? [String: Any])?["completion_tokens"] as? Int
        XCTAssertLessThan(try XCTUnwrap(used), 40, "generation stops too")

        let anthropic = try await post(messagesPath, body("hi", ["stop_sequences": ["never seen", stop]]))
        XCTAssertEqual((anthropic.json["content"] as? [[String: Any]])?.first?["text"] as? String, expected)
        XCTAssertEqual(anthropic.json["stop_reason"] as? String, "stop_sequence")
        XCTAssertEqual(anthropic.json["stop_sequence"] as? String, stop)

        let stream = try await post(messagesPath, body("hi", ["stop_sequences": [stop], "stream": true]))
        XCTAssertTrue(stream.text.contains(#""stop_reason":"stop_sequence""#), stream.text)

        let bad = try await post(chatPath, body("hi", ["stop": 3]))
        XCTAssertEqual(bad.status, 400)
    }

    /// The token limit and the stop sequence are reached together. The stop is why the text ends where it does.
    func testStopOnTheLastAllowedTokenIsReportedAsAStop() async throws {
        func choice(_ r: [String: Any]) -> (text: String, reason: String?) {
            let c = (r["choices"] as? [[String: Any]])?.first
            return ((c?["message"] as? [String: Any])?["content"] as? String ?? "", c?["finish_reason"] as? String)
        }
        var tested = false
        for limit in 3...20 {
            let whole = choice(try await post(chatPath, body("hi", ["max_tokens": limit])).json)
            guard whole.reason == "length", let last = whole.text.last, last.isASCII, !last.isWhitespace,
                  whole.text.firstIndex(of: last) == whole.text.index(before: whole.text.endIndex) else { continue }
            tested = true
            let extra: [String: Any] = ["max_tokens": limit, "stop": String(last)]
            let stopped = choice(try await post(chatPath, body("hi", extra)).json)
            XCTAssertEqual(stopped.text, String(whole.text.dropLast()))
            XCTAssertEqual(stopped.reason, "stop", "limit \(limit)")
            let stream = try await post(chatPath, body("hi", extra.merging(["stream": true]) { $1 }))
            XCTAssertTrue(stream.text.contains(#""finish_reason":"stop""#), stream.text)
            XCTAssertFalse(stream.text.contains(#""finish_reason":"length""#), stream.text)
        }
        XCTAssertTrue(tested, "no reply ended in a new printable character")
    }

    // MARK: Defaults and health

    func testRequestDefaultsFollowTheHostsSettings() async throws {
        final class Settings: @unchecked Sendable {
            let lock = NSLock()
            var config = LocalServerConfig()
        }
        let settings = Settings()
        func set(_ effort: ReasoningEffort, mtp: Bool, maxTokens: Int) {
            settings.lock.withLock {
                settings.config.defaultEffort = effort; settings.config.useMTP = mtp; settings.config.defaultMaxTokens = maxTokens
            }
        }
        server.configTransform = { c in
            settings.lock.withLock {
                c.defaultEffort = settings.config.defaultEffort
                c.useMTP = settings.config.useMTP
                c.defaultMaxTokens = settings.config.defaultMaxTokens
            }
        }
        func ask(_ extra: [String: Any] = [:]) async throws -> (prompt: Int, drafted: Int, tokens: Int) {
            var b = body("hello", extra)
            b["max_tokens"] = nil
            let r = try await post(chatPath, b).json
            let t = try XCTUnwrap(r["timings"] as? [String: Any], "\(r)")
            return (t["prompt_tokens"] as! Int, t["proposed_draft_tokens"] as! Int, t["generated_tokens"] as! Int)
        }
        set(.low, mtp: false, maxTokens: 12)
        let low = try await ask()
        XCTAssertLessThanOrEqual(low.tokens, 12)
        set(.high, mtp: true, maxTokens: 24)
        let high = try await ask()
        XCTAssertEqual(high.prompt, low.prompt + 1, "\"high\" is one letter longer than \"low\"")
        XCTAssertGreaterThan(high.drafted, low.drafted)
        XCTAssertGreaterThan(high.tokens, 12)
        let explicit = try await ask(["reasoning_effort": "low", "speculative": false])
        XCTAssertEqual(explicit.prompt, low.prompt)
        XCTAssertEqual(explicit.drafted, 0)
    }

    func testHealthReportsTheStagingSlotsInUse() throws {
        let cfg = MistralModelConfig.synthetic(pattern: "M-M*EME*E", hidden: 256, vocab: 512, experts: 64, topK: 4)
        let model = directory + "/model"
        try FileManager.default.createDirectory(atPath: model, withIntermediateDirectories: true)
        try SyntheticCheckpoint.build(config: cfg, context: try MetalContext.shared(), seed: 3)
            .writeSafetensors(path: model + "/model.safetensors")
        try PackedExpertsWriter.packCheckpoint(modelDirectory: model, to: model + "/packed")
        var o = EngineOptions()
        o.maxContext = 512
        o.maxBatchRows = 4
        o.hotSlots = 6
        o.packedExpertsDirectory = model + "/packed"
        let streamed = try MistralEngine.load(reader: SafetensorsReader(path: model), config: cfg, options: o,
                                              context: try MetalContext.shared())
        defer { streamed.releaseResources() }
        server.attach(streamed, name: "streamed")
        let slots = (server.health()["streaming"] as? [String: Any])?["cold_slots"] as? Int
        XCTAssertEqual(slots, streamed.plannedColdSlots)
        XCTAssertEqual(slots, 16)
        server.attach(engine, name: "tiny")
    }

    // MARK: Tool choice

    private let openAITools: [[String: Any]] = [["type": "function", "function": ["name": "f", "parameters": [:]]]]
    private let anthropicTools: [[String: Any]] = [["name": "f", "input_schema": [:]], ["type": "web_search_20250305", "name": "web_search"]]

    func testToolChoiceShapesThePrompt() throws {
        func prompt(_ choice: Any, anthropic: Bool) throws -> String {
            let b = body("hi", ["tool_choice": choice, "tools": anthropic ? anthropicTools : openAITools])
            let data = try JSONSerialization.data(withJSONObject: b)
            let r = try anthropic ? AnthropicAPI.parseRequest(data) : OpenAIAPI.parseRequest(data)
            let tok = engine.tokenizer!
            XCTAssertEqual(tok.decode(try r.multimodalPrompt(tok, config: engine.config).tokens), r.renderedPrompt(tok))
            XCTAssertEqual(r.generationOptions(useMTP: true, usePrefixCache: true).forcedOutputPrefix.isEmpty,
                           r.renderedPrompt(tok).hasSuffix("[/INST]"))
            return r.renderedPrompt(tok)
        }
        XCTAssertTrue(try prompt("auto", anthropic: false).hasSuffix("[INST]hi[/INST]"))
        XCTAssertTrue(try prompt("required", anthropic: false).hasSuffix("[/INST][THINK][/THINK][TOOL_CALLS]"))
        XCTAssertTrue(try prompt(["type": "function", "function": ["name": "f"]], anthropic: false)
            .hasSuffix("[/INST][THINK][/THINK][TOOL_CALLS]f[ARGS]"))
        XCTAssertFalse(try prompt("none", anthropic: false).contains("[AVAILABLE_TOOLS]"))
        XCTAssertTrue(try prompt(["type": "auto"], anthropic: true).hasSuffix("[INST]hi[/INST]"))
        XCTAssertTrue(try prompt(["type": "any"], anthropic: true).hasSuffix("[/INST][THINK][/THINK][TOOL_CALLS]"))
        XCTAssertTrue(try prompt(["type": "tool", "name": "f"], anthropic: true).hasSuffix("[TOOL_CALLS]f[ARGS]"))
        XCTAssertFalse(try prompt(["type": "none"], anthropic: true).contains("[AVAILABLE_TOOLS]"))
        // A reply that continues the client's own text doesn't get a second reasoning block.
        let continued = body("hi", ["messages": [["role": "user", "content": "hi"], ["role": "assistant", "content": "Sure."]],
                                    "tools": openAITools, "tool_choice": "required"])
        let r = try OpenAIAPI.parseRequest(JSONSerialization.data(withJSONObject: continued))
        XCTAssertTrue(r.renderedPrompt(engine.tokenizer!).hasSuffix("[/INST]Sure.[TOOL_CALLS]"))
        // Unknown tools, tools this server can't run, and malformed values are errors instead of being ignored.
        XCTAssertThrowsError(try prompt(["type": "tool", "name": "web_search"], anthropic: true))
        XCTAssertThrowsError(try prompt(["type": "function", "function": ["name": "g"]], anthropic: false))
        XCTAssertThrowsError(try prompt("sometimes", anthropic: false))
    }

    func testNamedToolChoiceReturnsThatCall() async throws {
        let choice: [String: Any] = ["type": "tool", "name": "f"]
        let r = try await post(messagesPath, body("hi", ["tools": anthropicTools, "tool_choice": choice]))
        let block = try XCTUnwrap((r.json["content"] as? [[String: Any]])?.first { $0["type"] as? String == "tool_use" }, r.text)
        XCTAssertEqual(block["name"] as? String, "f")
    }

    // MARK: Long prompts, pings, disconnects

    func testOverlongPromptIsA400EvenWhenStreaming() async throws {
        let long = String(repeating: "a b ", count: 100)   // the engine's context is 256 tokens
        for stream in [false, true] {
            let openAI = try await post(chatPath, body(long, ["stream": stream]))
            XCTAssertEqual(openAI.status, 400)
            XCTAssertEqual((openAI.json["error"] as? [String: Any])?["code"] as? String, "context_length_exceeded")
            let anthropic = try await post(messagesPath, body(long, ["stream": stream]))
            XCTAssertEqual(anthropic.status, 400)
            let error = anthropic.json["error"] as? [String: Any]
            XCTAssertEqual(error?["type"] as? String, "invalid_request_error")
            XCTAssertTrue((error?["message"] as? String ?? "").hasPrefix("prompt is too long: "))
        }
    }

    func testStreamsPingWhileTheyWait() throws {
        for (path, ping) in [(chatPath, ": ping\n\n"), (messagesPath, "event: ping\ndata: {\"type\":\"ping\"}\n\n")] {
            var fd: Int32 = -1
            var text = ""
            func read(until done: (String) -> Bool) {
                var buffer = [UInt8](repeating: 0, count: 65536)
                while !done(text) {
                    let n = Darwin.read(fd, &buffer, buffer.count)
                    if n <= 0 { return }
                    text += String(decoding: buffer[..<n], as: UTF8.self)
                }
            }
            try whileEngineIsBusy {
                fd = try open(path, body("hi", ["stream": true]))
                read { $0.components(separatedBy: ping).count > 2 }
            }
            read { _ in false }
            close(fd)
            XCTAssertGreaterThan(text.components(separatedBy: ping).count, 2, path)
            XCTAssertTrue(text.contains(path == chatPath ? "data: [DONE]" : "event: message_stop"), "then finishes normally")
        }
    }

    func testClientThatLeavesTheQueueIsSkipped() async throws {
        for path in [chatPath, messagesPath] {
            for stream in [false, true] {
                try whileEngineIsBusy {
                    close(try open(path, body("hi", ["stream": stream])))
                    usleep(50_000)
                }
            }
        }
        let next = try await post(chatPath, body())
        XCTAssertEqual(next.status, 200)
        XCTAssertEqual(server.requestCount, 1, "only the request whose client stayed was run")
    }

    func testDisconnectStopsAReplyThatIsNotStreamed() throws {
        let finished = expectation(description: "request ends")
        nonisolated(unsafe) var generated = 0
        server.onRequestCompleted = { telemetry, _ in generated = telemetry.generatedTokens; finished.fulfill() }
        let started = DispatchSemaphore(value: 0)
        engine.testDraftProvider = { _, _ in started.signal(); usleep(20_000); return [] }   // slow each step down
        let fd = try open(chatPath, body("hi", ["max_tokens": 200]))
        started.wait()
        close(fd)
        wait(for: [finished], timeout: 10)
        XCTAssertLessThan(generated, 20)
    }
}
