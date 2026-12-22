import Foundation
import XCTest
@testable import ChatporteurCore

/// Mistral 5 tool calling: real tokenizer ids, exact `chat_template.jinja` rendering, streaming output parser.
final class ToolCallingTests: XCTestCase {
    static var tok: TekkenTokenizer? { ConfigTokenizerTests.tok }

    static let weatherTool = JSONValue.parse("""
    {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}}
    """)!

    func testRealTokenizerToolSpecialTokenIds() throws {
        guard let t = Self.tok else { throw XCTSkip("tokenizer.json not present") }
        XCTAssertEqual(t.availableToolsId, 5)
        XCTAssertEqual(t.availableToolsEndId, 6)
        XCTAssertEqual(t.toolResultsId, 7)
        XCTAssertEqual(t.toolResultsEndId, 8)
        XCTAssertEqual(t.toolCallsId, 9)
        XCTAssertEqual(t.tokenId("[TOOL_CONTENT]"), 19)
        XCTAssertEqual(t.argsId, 32)
        XCTAssertEqual(t.callIdId, 33)
        XCTAssertEqual(t.thinkStartId, 34)
        XCTAssertEqual(t.thinkEndId, 35)
        for id in [5, 6, 7, 8, 9, 32, 33] { XCTAssertTrue(t.isSpecial(id), "\(id) special") }
        // [THINK] / [/THINK] are not `special` in this tokenizer.json (decoded as text); the parser uses the tag for both
        XCTAssertEqual(t.parserSpecialIds, [9: "[TOOL_CALLS]", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]"])
        XCTAssertEqual(t.encode("[TOOL_CALLS]get_weather[ARGS]{").first, 9)
        XCTAssertTrue(t.encode("[TOOL_CALLS]get_weather[ARGS]{").contains(32))
    }

    /// Golden string + token ids: jinja2 render of the checkpoint's `chat_template.jinja` (tojson = json.dumps,
    /// ensure_ascii=False) tokenized with HF `tokenizers` on the same tokenizer.json.
    func testRenderChatMatchesJinjaTemplateForToolsCallsAndResults() throws {
        guard let t = Self.tok else { throw XCTSkip("tokenizer.json not present") }
        let msgs: [ChatMessage] = [
            .system("S"),
            .user("What is the weather in Paris right now?"),
            .assistant("", reasoning: "Need weather.", toolCalls: [
                ToolCall(id: "x", name: "get_weather", argumentsJSON: JSONValue.object([("city", .string("Paris"))]).serialized()),
                ToolCall(id: "y", name: "get_weather", argumentsJSON: "{\"city\": \"Lyon\"}"),
            ]),
            .tool("{\"temp_c\": 14, \"condition\": \"cloudy\"}", callID: "x"),
            .tool("{\"temp_c\": 18}", callID: "y"),
            .user("Thanks"),
        ]
        let tools = TekkenTokenizer.toolsJSON([Self.weatherTool])
        let golden = "<s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get the current weather for a city.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\": \"medium\"}[/MODEL_SETTINGS][INST]What is the weather in Paris right now?[/INST][THINK]Need weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Lyon\"}</s>[TOOL_RESULTS]{\"temp_c\": 14, \"condition\": \"cloudy\"}[/TOOL_RESULTS][TOOL_RESULTS]{\"temp_c\": 18}[/TOOL_RESULTS][INST]Thanks[/INST]"
        let rendered = t.renderChat(msgs, reasoningEffort: .medium, toolsJSON: tools)
        XCTAssertEqual(rendered, golden)
        let goldenIds = [1, 17, 1083, 18, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557, 6333, 2061, 1557, 1418, 1751, 1095, 45333, 1588, 1418, 8490, 1557, 1418, 4180, 1327, 4606, 29317, 1476, 1263, 11205, 11069, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692, 1588, 1418, 58455, 1557, 6333, 27348, 1557, 6333, 4999, 1557, 1418, 3711, 1588, 1418, 8490, 1557, 1418, 27830, 2715, 23665, 2424, 1418, 21036, 1557, 10003, 27348, 6230, 3500, 11686, 6, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 33593, 23665, 37, 3, 14603, 1460, 1327, 29317, 1320, 13125, 4803, 5693, 1063, 4, 34, 60332, 29317, 1046, 35, 9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418, 65852, 23665, 9, 1751, 1095, 45333, 32, 3745, 27348, 1557, 1418, 1076, 10201, 23665, 2, 7, 3745, 10338, 3004, 1557, 1032, 1963, 1044, 1418, 32695, 1557, 1418, 46356, 1121, 23665, 8, 7, 3745, 10338, 3004, 1557, 1032, 2023, 1125, 8, 3, 30839, 4]
        XCTAssertEqual(t.encode(rendered), goldenIds)
        XCTAssertEqual(t.encodeChat(msgs, reasoningEffort: .medium, toolsJSON: tools), goldenIds)
        // tools only before the FIRST user turn; none without tools
        XCTAssertEqual(rendered.components(separatedBy: "[AVAILABLE_TOOLS]").count, 2)
        XCTAssertFalse(t.renderChat(msgs, toolsJSON: nil).contains("[AVAILABLE_TOOLS]"))
    }

    func testOrderedJSONRoundTripMatchesPythonDumps() {
        let src = #"{"z":1,"a":[true,false,null,-1.5e3,"\u00e9\n\"q\"\\/"],"m":{"é":"🚀"}}"#
        let v = JSONValue.parse(src)!
        XCTAssertEqual(v.serialized(style: .python), #"{"z": 1, "a": [true, false, null, -1.5e3, "é\n\"q\"\\/"], "m": {"é": "🚀"}}"#)
        XCTAssertEqual(v.serialized(style: .compact), #"{"z":1,"a":[true,false,null,-1.5e3,"é\n\"q\"\\/"],"m":{"é":"🚀"}}"#)
        XCTAssertNil(JSONValue.parse("{\"a\":1"))
        XCTAssertNil(JSONValue.parse("{\"a\":1} x"))
        XCTAssertEqual(JSONValue.parse(#""\ud83d\ude80""#), .string("🚀"))
    }

    func testNormalizeArgumentsRepairsMalformedJSON() {
        XCTAssertEqual(ToolCall.normalizeArguments(#"{"city": "Paris"}"#), #"{"city": "Paris"}"#)
        XCTAssertEqual(ToolCall.normalizeArguments(#"{"city": "Par"#), #"{"city": "Par"}"#)
        XCTAssertEqual(ToolCall.normalizeArguments(#"{"a": {"b": [1, 2"#), #"{"a": {"b": [1, 2]}}"#)
        XCTAssertEqual(ToolCall.normalizeArguments(#"{"a": 1}</s>junk"#), #"{"a": 1}"#)
        XCTAssertEqual(ToolCall.normalizeArguments(""), "{}")
        let raw = ToolCall.normalizeArguments("city=Paris")
        XCTAssertEqual(ToolCall(name: "f", argumentsJSON: raw).argumentsObject["_raw_arguments"] as? String, "city=Paris")
        XCTAssertEqual(ToolCall(name: "f", argumentsJSON: "[1]").argumentsObject["value"] as? [Int], [1])
        XCTAssertEqual(ToolCall(name: "f", argumentsJSON: "[1]").argumentsObjectJSON, #"{"value":[1]}"#)
    }

    // MARK: parser

    func collect(_ chunks: [String], startInThink: Bool = false) -> (reasoning: String, content: String, calls: [ToolCall]) {
        var p = MistralOutputParser(startInThink: startInThink, makeID: { "call_fixed" })
        var pieces: [MistralOutputParser.Piece] = []
        for c in chunks { pieces += p.push(c) }
        pieces += p.finish()
        var r = "", c = "", calls: [ToolCall] = []
        for x in pieces {
            switch x {
            case .reasoning(let s): r += s
            case .content(let s): c += s
            case .toolCall(let t): calls.append(t)
            }
        }
        return (r, c, calls)
    }

    /// Every split point of the same stream gives identical results.
    func assertAllSplits(_ s: String, reasoning: String, content: String, calls: [ToolCall], file: StaticString = #filePath,
                         line: UInt = #line) {
        let whole = collect([s])
        XCTAssertEqual(whole.reasoning, reasoning, file: file, line: line)
        XCTAssertEqual(whole.content, content, file: file, line: line)
        XCTAssertEqual(whole.calls, calls, file: file, line: line)
        let chars = Array(s)
        for i in 1..<chars.count {
            let r = collect([String(chars[..<i]), String(chars[i...])])
            XCTAssertEqual(r.reasoning, reasoning, "split \(i)", file: file, line: line)
            XCTAssertEqual(r.content, content, "split \(i)", file: file, line: line)
            XCTAssertEqual(r.calls, calls, "split \(i)", file: file, line: line)
        }
        let perChar = collect(chars.map { String($0) })
        XCTAssertEqual(perChar.calls, calls, "per-char", file: file, line: line)
        XCTAssertEqual(perChar.content, content, "per-char", file: file, line: line)
    }

    func call(_ name: String, _ args: String) -> ToolCall { ToolCall(id: "call_fixed", name: name, argumentsJSON: args) }

    func testParserThinkContentAndSingleToolCall() {
        assertAllSplits("[THINK]Need the weather.[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}",
                        reasoning: "Need the weather.", content: "Checking.", calls: [call("get_weather", "{\"city\": \"Paris\"}")])
    }

    func testParserMultipleCallsNestedBracesAndBracketsInStrings() {
        let a1 = #"{"q": {"filter": {"tags": ["a", "b"]}, "s": "x}]{[TOOL_CALLS] \"y\" [ARGS]"}}"#
        let a2 = #"{"path": "/tmp/{x}.txt"}"#
        assertAllSplits("[THINK]plan[/THINK][TOOL_CALLS]search[ARGS]" + a1 + "[TOOL_CALLS]read_file[ARGS]" + a2,
                        reasoning: "plan", content: "", calls: [call("search", a1), call("read_file", a2)])
    }

    func testParserCallIdTruncatedAndMalformedFallback() {
        // [CALL_ID] variant keeps the model's id
        let r = collect(["[TOOL_CALLS]f[CALL_ID]abc123XYZ[ARGS]{\"a\": 1}"])
        XCTAssertEqual(r.calls, [ToolCall(id: "abc123XYZ", name: "f", argumentsJSON: "{\"a\": 1}")])
        // truncated by max_tokens -> repaired JSON
        XCTAssertEqual(collect(["[TOOL_CALLS]f[ARGS]{\"a\": [1, {\"b\": \"x"]).calls, [call("f", "{\"a\": [1, {\"b\": \"x\"}]}")])
        // non-JSON args, then a second call
        let m = collect(["[TOOL_CALLS]f[ARGS]oops[TOOL_CALLS]g[ARGS]{}"])
        XCTAssertEqual(m.calls.map(\.name), ["f", "g"])
        XCTAssertEqual(m.calls[0].argumentsObject["_raw_arguments"] as? String, "oops")
        XCTAssertEqual(m.calls[1].argumentsJSON, "{}")
        // name only (cut off before [ARGS])
        XCTAssertEqual(collect(["[TOOL_CALLS]get_wea"]).calls, [call("get_wea", "{}")])
        // legacy JSON-array payload
        XCTAssertEqual(collect(["[TOOL_CALLS][{\"name\": \"f\", \"arguments\": {\"a\": 1}}]"]).calls, [call("f", "{\"a\": 1}")])
        // text after a call stays content; plain text untouched; partial tag flushed at the end
        let t = collect(["[TOOL_CALLS]f[ARGS]{} done", " [TOOL"])
        XCTAssertEqual(t.calls.count, 1)
        XCTAssertEqual(t.content, " done [TOOL")
        XCTAssertEqual(collect(["a [b] {c}"]).content, "a [b] {c}")
    }

    /// Token-level path used by `MistralEngine.emitToken`: special ids are skipped by `StreamDecoder`, yet the parser
    /// still sees `[THINK]` / `[TOOL_CALLS]` / `[ARGS]`.
    func testTokenLevelSpecialIdsReachParser() throws {
        guard let t = Self.tok else { throw XCTSkip("tokenizer.json not present") }
        let output = "[THINK]The user wants Paris weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}"
        let ids = t.encode(output) + [t.eosTokenId]
        XCTAssertTrue(ids.contains(9) && ids.contains(32) && ids.contains(34))
        var d = TekkenTokenizer.StreamDecoder(tokenizer: t)
        var p = MistralOutputParser(makeID: { "call_fixed" })
        var pieces: [MistralOutputParser.Piece] = []
        var visible = ""
        for id in ids {
            let text = d.push(id)
            visible += text
            pieces += p.push(token: id, text: text, tokenizer: t)
        }
        pieces += p.finish()
        XCTAssertFalse(visible.contains("[TOOL_CALLS]"), "decoder skips specials")
        var merged: [MistralOutputParser.Piece] = []
        for x in pieces {
            if case .reasoning(let s) = x, case .reasoning(let prev)? = merged.last { merged[merged.count - 1] = .reasoning(prev + s) }
            else { merged.append(x) }
        }
        XCTAssertEqual(merged, [.reasoning("The user wants Paris weather."), .toolCall(call("get_weather", "{\"city\": \"Paris\"}"))])
        XCTAssertEqual(p.toolCallCount, 1)
    }
}
