import Foundation

// Mistral 5 tool calling: the exact wire format of `chat_template.jinja`
//
//   [AVAILABLE_TOOLS]<tools | tojson>[/AVAILABLE_TOOLS]          (before the first user turn's [MODEL_SETTINGS])
//   assistant: [THINK]…[/THINK]text[TOOL_CALLS]name[ARGS]{json}[TOOL_CALLS]name2[ARGS]{json}</s>
//   tool:      [TOOL_RESULTS]result[/TOOL_RESULTS]
//
// `tojson` is Python `json.dumps(v, ensure_ascii=False)`: key order preserved, ", " / ": " separators.
// Token ids (nemochonk-nano-oq2e tokenizer.json): [AVAILABLE_TOOLS]=5 [/AVAILABLE_TOOLS]=6 [TOOL_RESULTS]=7
// [/TOOL_RESULTS]=8 [TOOL_CALLS]=9 [TOOL_CONTENT]=19 [ARGS]=32 [CALL_ID]=33 [THINK]=34 [/THINK]=35.

/// One function call emitted by the model (`[TOOL_CALLS]name[ARGS]{json}`).
public struct ToolCall: Codable, Sendable, Equatable {
    public var id: String
    public var name: String
    /// Arguments as JSON text (always a valid JSON object for parsed model output; malformed output is repaired or
    /// wrapped as `{"_raw_arguments": "..."}`). A call the reply was cut off in never becomes a `ToolCall`.
    public var argumentsJSON: String

    public init(id: String = ToolCall.newID(), name: String, argumentsJSON: String) {
        self.id = id; self.name = name; self.argumentsJSON = argumentsJSON
    }

    /// `call_` + 24 lowercase hex characters.
    public static func newID(prefix: String = "call_") -> String {
        prefix + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24)
    }

    /// Arguments as a Foundation JSON object (`[String: Any]`); non-object JSON is wrapped as `{"value": ...}`.
    public var argumentsObject: [String: Any] {
        let t = argumentsJSON.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.isEmpty { return [:] }
        guard let v = try? JSONSerialization.jsonObject(with: Data(t.utf8), options: [.fragmentsAllowed]) else {
            return ["_raw_arguments": argumentsJSON]
        }
        return (v as? [String: Any]) ?? ["value": v]
    }

    /// Arguments JSON text guaranteed to decode to `argumentsObject` (the raw text when it already is an object).
    public var argumentsObjectJSON: String {
        let t = argumentsJSON.trimmingCharacters(in: .whitespacesAndNewlines)
        if let v = try? JSONSerialization.jsonObject(with: Data(t.utf8)), v is [String: Any] { return t }
        return JSONValue.from(foundation: argumentsObject).serialized(style: .compact)
    }

    /// Repair slightly malformed model JSON (unterminated strings, missing closers, trailing junk).
    /// Returns valid JSON text, or `{"_raw_arguments": raw}` when nothing sensible can be recovered.
    public static func normalizeArguments(_ raw: String) -> String {
        let t = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.isEmpty { return "{}" }
        if let valid = decodable(t) { return valid }
        // close what is open
        var stack: [Character] = []
        var inString = false, escape = false
        var lastComplete: String.Index? = nil
        for i in t.indices {
            let c = t[i]
            if inString {
                if escape { escape = false } else if c == "\\" { escape = true } else if c == "\"" { inString = false }
                continue
            }
            switch c {
            case "\"": inString = true
            case "{": stack.append("}")
            case "[": stack.append("]")
            case "}", "]":
                if stack.last == c { stack.removeLast(); if stack.isEmpty { lastComplete = i } }
            default: break
            }
        }
        if let end = lastComplete {
            if let valid = decodable(String(t[...end])) { return valid }   // trailing junk after a complete value
        }
        var fixed = t
        if inString { if escape { fixed.removeLast() }; fixed += "\"" }
        var trimmed = fixed
        while let l = trimmed.last, l == "," || l == ":" || l.isWhitespace { trimmed.removeLast() }
        if let valid = decodable(trimmed + String(stack.reversed())) { return valid }
        return JSONValue.object([("_raw_arguments", .string(raw))]).serialized(style: .compact)
    }

    /// `text` if it is JSON. One that `JSONSerialization` rejects over half an escaped emoji (`\ud83d` alone) is written
    /// out again with U+FFFD in its place, so clients still get the arguments.
    private static func decodable(_ text: String) -> String? {
        guard let value = JSONValue.parse(text) else { return nil }
        let accepted = (try? JSONSerialization.jsonObject(with: Data(text.utf8), options: [.fragmentsAllowed])) != nil
        return accepted ? text : value.serialized(style: .python)
    }
}

// MARK: - Order-preserving JSON (exact Jinja `tojson` rendering)

/// Minimal order-preserving JSON value. Numbers keep their source text so round trips are byte-exact.
public indirect enum JSONValue: Sendable, Equatable {
    case null
    case bool(Bool)
    case number(String)
    case string(String)
    case array([JSONValue])
    case object([(String, JSONValue)])

    public static func == (a: JSONValue, b: JSONValue) -> Bool {
        switch (a, b) {
        case (.null, .null): return true
        case let (.bool(x), .bool(y)): return x == y
        case let (.number(x), .number(y)): return x == y
        case let (.string(x), .string(y)): return x == y
        case let (.array(x), .array(y)): return x == y
        case let (.object(x), .object(y)): return x.count == y.count && zip(x, y).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 }
        default: return false
        }
    }

    public subscript(key: String) -> JSONValue? {
        if case .object(let kv) = self { return kv.first { $0.0 == key }?.1 }
        return nil
    }
    public subscript(index: Int) -> JSONValue? {
        if case .array(let a) = self, index >= 0, index < a.count { return a[index] }
        return nil
    }
    public var stringValue: String? { if case .string(let s) = self { return s }; return nil }
    public var arrayValue: [JSONValue]? { if case .array(let a) = self { return a }; return nil }
    public var isObject: Bool { if case .object = self { return true }; return false }

    public enum Style: Sendable {
        /// Python `json.dumps(v, ensure_ascii=False)`: `", "` and `": "` separators (Jinja `tojson` in HF templates).
        case python
        /// `,` / `:` separators.
        case compact
    }

    public func serialized(style: Style = .python) -> String {
        var out = ""
        write(&out, style)
        return out
    }

    private func write(_ out: inout String, _ style: Style) {
        let comma = style == .python ? ", " : ",", colon = style == .python ? ": " : ":"
        switch self {
        case .null: out += "null"
        case .bool(let b): out += b ? "true" : "false"
        case .number(let n): out += n
        case .string(let s): Self.writeString(s, &out)
        case .array(let a):
            out += "["
            for (i, v) in a.enumerated() { if i > 0 { out += comma }; v.write(&out, style) }
            out += "]"
        case .object(let kv):
            out += "{"
            for (i, (k, v)) in kv.enumerated() {
                if i > 0 { out += comma }
                Self.writeString(k, &out); out += colon; v.write(&out, style)
            }
            out += "}"
        }
    }

    static func writeString(_ s: String, _ out: inout String) {
        out += "\""
        for u in s.unicodeScalars {
            switch u {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                if u.value < 0x20 { out += String(format: "\\u%04x", u.value) } else { out.unicodeScalars.append(u) }
            }
        }
        out += "\""
    }

    /// Foundation (`JSONSerialization`) object -> JSONValue (dictionary keys sorted, as Foundation has no order).
    public static func from(foundation v: Any) -> JSONValue {
        switch v {
        case is NSNull: return .null
        case let s as String: return .string(s)
        case let n as NSNumber:
            if CFGetTypeID(n) == CFBooleanGetTypeID() { return .bool(n.boolValue) }
            let d = n.doubleValue
            if d == d.rounded(), abs(d) < 1e15, !String(describing: n).contains(".") { return .number(String(Int64(d))) }
            return .number(String(describing: n))
        case let a as [Any]: return .array(a.map { from(foundation: $0) })
        case let o as [String: Any]: return .object(o.keys.sorted().map { ($0, from(foundation: o[$0]!)) })
        default: return .null
        }
    }

    /// Foundation object (for `JSONSerialization` / `JSONText.encode`).
    public var foundation: Any {
        switch self {
        case .null: return NSNull()
        case .bool(let b): return b
        case .number(let n):
            if let i = Int(n) { return i }
            return Double(n) ?? 0
        case .string(let s): return s
        case .array(let a): return a.map(\.foundation)
        case .object(let kv):
            var d: [String: Any] = [:]
            for (k, v) in kv { d[k] = v.foundation }
            return d
        }
    }

    // MARK: Parsing

    public static func parse(_ text: String) -> JSONValue? { parse(Data(text.utf8)) }

    public static func parse(_ data: Data) -> JSONValue? {
        let bytes = [UInt8](data)
        var p = Parser(b: bytes)
        p.skipWS()
        guard let v = p.value() else { return nil }
        p.skipWS()
        return p.i == bytes.count ? v : nil
    }

    private struct Parser {
        let b: [UInt8]
        var i = 0
        var depth = 0

        mutating func skipWS() { while i < b.count, b[i] == 0x20 || b[i] == 0x0A || b[i] == 0x0D || b[i] == 0x09 { i += 1 } }

        mutating func lit(_ s: String) -> Bool {
            let u = Array(s.utf8)
            guard i + u.count <= b.count, Array(b[i..<(i + u.count)]) == u else { return false }
            i += u.count
            return true
        }

        mutating func value() -> JSONValue? {
            guard i < b.count, depth < 512 else { return nil }
            switch b[i] {
            case UInt8(ascii: "{"):
                i += 1; depth += 1; defer { depth -= 1 }
                var kv: [(String, JSONValue)] = []
                skipWS()
                if i < b.count, b[i] == UInt8(ascii: "}") { i += 1; return .object(kv) }
                while true {
                    skipWS()
                    guard let k = string() else { return nil }
                    skipWS()
                    guard i < b.count, b[i] == UInt8(ascii: ":") else { return nil }
                    i += 1; skipWS()
                    guard let v = value() else { return nil }
                    kv.append((k, v))
                    skipWS()
                    guard i < b.count else { return nil }
                    if b[i] == UInt8(ascii: ",") { i += 1; continue }
                    if b[i] == UInt8(ascii: "}") { i += 1; return .object(kv) }
                    return nil
                }
            case UInt8(ascii: "["):
                i += 1; depth += 1; defer { depth -= 1 }
                var a: [JSONValue] = []
                skipWS()
                if i < b.count, b[i] == UInt8(ascii: "]") { i += 1; return .array(a) }
                while true {
                    skipWS()
                    guard let v = value() else { return nil }
                    a.append(v)
                    skipWS()
                    guard i < b.count else { return nil }
                    if b[i] == UInt8(ascii: ",") { i += 1; continue }
                    if b[i] == UInt8(ascii: "]") { i += 1; return .array(a) }
                    return nil
                }
            case UInt8(ascii: "\""): return string().map(JSONValue.string)
            case UInt8(ascii: "t"): return lit("true") ? .bool(true) : nil
            case UInt8(ascii: "f"): return lit("false") ? .bool(false) : nil
            case UInt8(ascii: "n"): return lit("null") ? .null : nil
            default: return number()
            }
        }

        mutating func number() -> JSONValue? {
            let s = i
            if i < b.count, b[i] == UInt8(ascii: "-") { i += 1 }
            var digits = 0
            while i < b.count, b[i] >= 0x30, b[i] <= 0x39 { i += 1; digits += 1 }
            guard digits > 0 else { return nil }
            if i < b.count, b[i] == UInt8(ascii: ".") {
                i += 1
                var f = 0
                while i < b.count, b[i] >= 0x30, b[i] <= 0x39 { i += 1; f += 1 }
                guard f > 0 else { return nil }
            }
            if i < b.count, b[i] == UInt8(ascii: "e") || b[i] == UInt8(ascii: "E") {
                i += 1
                if i < b.count, b[i] == UInt8(ascii: "+") || b[i] == UInt8(ascii: "-") { i += 1 }
                var e = 0
                while i < b.count, b[i] >= 0x30, b[i] <= 0x39 { i += 1; e += 1 }
                guard e > 0 else { return nil }
            }
            return .number(String(decoding: b[s..<i], as: UTF8.self))
        }

        mutating func hex4() -> UInt32? {
            // `UInt32(_:radix:)` also takes a sign, which sorts before the digits.
            guard i + 4 <= b.count, b[i] >= UInt8(ascii: "0"),
                  let v = UInt32(String(decoding: b[i..<(i + 4)], as: UTF8.self), radix: 16) else { return nil }
            i += 4
            return v
        }

        mutating func string() -> String? {
            guard i < b.count, b[i] == UInt8(ascii: "\"") else { return nil }
            i += 1
            var out: [UInt8] = []
            while i < b.count {
                let c = b[i]
                if c == UInt8(ascii: "\"") { i += 1; return String(decoding: out, as: UTF8.self) }
                if c == UInt8(ascii: "\\") {
                    i += 1
                    guard i < b.count else { return nil }
                    let e = b[i]; i += 1
                    switch e {
                    case UInt8(ascii: "\""): out.append(0x22)
                    case UInt8(ascii: "\\"): out.append(0x5C)
                    case UInt8(ascii: "/"): out.append(0x2F)
                    case UInt8(ascii: "b"): out.append(0x08)
                    case UInt8(ascii: "f"): out.append(0x0C)
                    case UInt8(ascii: "n"): out.append(0x0A)
                    case UInt8(ascii: "r"): out.append(0x0D)
                    case UInt8(ascii: "t"): out.append(0x09)
                    case UInt8(ascii: "u"):
                        guard var cp = hex4() else { return nil }
                        if cp >= 0xD800, cp < 0xDC00, i + 6 <= b.count, b[i] == 0x5C, b[i + 1] == UInt8(ascii: "u") {
                            let next = i
                            i += 2
                            guard let lo = hex4() else { return nil }
                            if lo >= 0xDC00, lo < 0xE000 {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                            } else {
                                i = next   // not the other half of a pair: read it on its own
                            }
                        }
                        // Half a pair is not a scalar and becomes U+FFFD.
                        out.append(contentsOf: Array(String(Unicode.Scalar(cp).map(Character.init) ?? "\u{FFFD}").utf8))
                    default: return nil
                    }
                    continue
                }
                if c < 0x20 { return nil }
                out.append(c); i += 1
            }
            return nil
        }
    }
}

// MARK: - Streaming Mistral 5 output parser

/// Streaming-safe splitter of raw Mistral 5 output into reasoning (`[THINK]…[/THINK]`), visible content and tool
/// calls (`[TOOL_CALLS]name[ARGS]{json}`, optionally `name[CALL_ID]id[ARGS]`). Tags may arrive as special-token
/// text or literal text and may be split across chunks; nested braces and brackets/quotes inside JSON strings are
/// handled; multiple calls per turn are supported. Malformed arguments are repaired, but only when the model ended its
/// turn: a call the reply was cut off in comes out as `incompleteToolCall`, which must not be executed.
public struct MistralOutputParser: Sendable {
    public enum Piece: Sendable, Equatable {
        case reasoning(String)
        case content(String)
        case toolCall(ToolCall)
        /// The raw text of a call the reply was cut off in. The name may be partial or empty.
        case incompleteToolCall(name: String, arguments: String)
    }

    static let thinkOpen = "[THINK]", thinkClose = "[/THINK]"
    static let toolCalls = "[TOOL_CALLS]", args = "[ARGS]", callID = "[CALL_ID]"

    public enum State: Sendable, Equatable { case content, think, name, callID, args }

    public private(set) var state: State
    public private(set) var toolCallCount = 0
    private var buffer = ""
    private var name = ""
    private var callIDText = ""
    // JSON argument scanner
    private var argText = ""
    private var depth = 0
    private var inString = false
    private var escape = false
    private var started = false
    private let makeID: @Sendable () -> String

    public var inThink: Bool { state == .think }

    public init(startInThink: Bool = false, makeID: @escaping @Sendable () -> String = { ToolCall.newID() }) {
        state = startInThink ? .think : .content
        self.makeID = makeID
    }

    public mutating func push(_ text: String) -> [Piece] {
        buffer += text
        var out: [Piece] = []
        while !buffer.isEmpty {
            switch state {
            case .content:
                if !scanContent(&out, tags: [Self.thinkOpen, Self.toolCalls], emit: { .content($0) }) { return out }
            case .think:
                if !scanContent(&out, tags: [Self.thinkClose], emit: { .reasoning($0) }) { return out }
            case .name, .callID:
                // collect until [ARGS] (or [CALL_ID] after the name)
                let target = state == .name ? [Self.args, Self.callID] : [Self.args]
                if let (r, tag) = firstTag(target) {
                    let before = String(buffer[..<r.lowerBound])
                    if state == .name { name += before } else { callIDText += before }
                    buffer = String(buffer[r.upperBound...])
                    if tag == Self.callID { state = .callID } else { state = .args; resetArgs() }
                    continue
                }
                let keep = partialSuffix(target)
                let take = String(buffer.dropLast(keep))
                if state == .name { name += take } else { callIDText += take }
                buffer = String(buffer.suffix(keep))
                if state == .name, let text = giveBackOverlongName() { out.append(text) }
                return out
            case .args:
                if !scanArgs(&out) { return out }
            }
        }
        return out
    }

    /// Feed one sampled token. Only the real tool / think tokens (skipped by `StreamDecoder`) act as tags. Ordinary
    /// tokens that spell out `[TOOL_CALLS]`, e.g. when quoting a file, stay text and never start a call.
    public mutating func push(token id: Int, text: String, tokenizer: TekkenTokenizer) -> [Piece] {
        if let tag = tokenizer.parserSpecialIds[id] { return push(tag) }
        return text.isEmpty ? [] : pushText(text)
    }

    private mutating func pushText(_ text: String) -> [Piece] {
        switch state {
        case .content: return [.content(text)]
        case .think: return [.reasoning(text)]
        case .name:
            name += text
            return giveBackOverlongName().map { [$0] } ?? []
        case .callID: callIDText += text; return []
        case .args:
            let first = text.first { !$0.isWhitespace }
            guard started || first == "{" || first == "[" else { argText += text; return [] }
            buffer += text
            var out: [Piece] = []
            _ = scanArgs(&out)
            // Whatever follows the closing brace is content again.
            if state == .content, !buffer.isEmpty { out.append(.content(buffer)); buffer = "" }
            return out
        }
    }

    /// `turnEnded`: the model ended its turn, so an open call is all it meant to write and is repaired. Otherwise the
    /// reply was cut off (token limit, full context, cancellation) and an open call is reported as incomplete.
    public mutating func finish(turnEnded: Bool) -> [Piece] {
        var out: [Piece] = []
        switch state {
        case .content: if !buffer.isEmpty { out.append(.content(buffer)) }
        case .think: if !buffer.isEmpty { out.append(.reasoning(buffer)) }
        case .name, .callID:
            let n = (name + (state == .name ? buffer : "")).trimmingCharacters(in: .whitespacesAndNewlines)
            if !turnEnded {
                finishCutOffName(n, &out)
            } else if let calls = Self.parseJSONStyleCalls(n, makeID: makeID) {
                out.append(contentsOf: calls.map(Piece.toolCall)); toolCallCount += calls.count
            } else if !n.isEmpty {
                // `[TOOL_CALLS]name` with no arguments: still a call
                out.append(.toolCall(ToolCall(id: makeID(), name: n, argumentsJSON: "{}"))); toolCallCount += 1
            }
        case .args:
            argText += buffer
            if turnEnded {
                emitCall(&out)
            } else {
                // Arguments that closed were already emitted by `scanArgs`, so these are unfinished.
                out.append(.incompleteToolCall(name: name.trimmingCharacters(in: .whitespacesAndNewlines),
                                               arguments: argText.trimmingCharacters(in: .whitespacesAndNewlines)))
            }
        }
        buffer = ""
        state = .content
        return out
    }

    // MARK: internals

    /// The reply was cut off before [ARGS]. A plain name may be partial, so it is never a call. In a JSON-style payload,
    /// the calls that closed before the cut are complete.
    private mutating func finishCutOffName(_ n: String, _ out: inout [Piece]) {
        guard n.hasPrefix("[") || n.hasPrefix("{") else {
            out.append(.incompleteToolCall(name: n, arguments: ""))
            return
        }
        var rest = n
        if let closed = Self.closedJSON(n), let calls = Self.parseJSONStyleCalls(closed.json, makeID: makeID) {
            out.append(contentsOf: calls.map(Piece.toolCall)); toolCallCount += calls.count
            rest = closed.rest
        }
        if !rest.isEmpty { out.append(.incompleteToolCall(name: "", arguments: rest)) }
    }

    /// Splits a cut-off JSON value into the part that closed and the unfinished rest. The closed part is the whole
    /// value, or an array of the items before the cut.
    private static func closedJSON(_ s: String) -> (json: String, rest: String)? {
        var depth = 0, inString = false, escape = false
        var itemEnd: String.Index?
        for i in s.indices {
            let c = s[i]
            if inString {
                if escape { escape = false } else if c == "\\" { escape = true } else if c == "\"" { inString = false }
                continue
            }
            switch c {
            case "\"": inString = true
            case "{", "[": depth += 1
            case "}", "]":
                depth -= 1
                if depth == 0 { return (String(s[...i]), "") }
                if depth == 1, s.hasPrefix("[") { itemEnd = i }
            default: break
            }
        }
        guard let itemEnd else { return nil }
        return (s[...itemEnd] + "]", String(s[s.index(after: itemEnd)...].drop { $0 == "," || $0.isWhitespace }))
    }

    /// A JSON-array style call (`[TOOL_CALLS][{"name": …, "arguments": …}]`) never sees [ARGS]; it is resolved in
    /// `finish()`. Any other name that grows absurdly long was prose: give it back as content.
    private mutating func giveBackOverlongName() -> Piece? {
        guard name.count > 512, !name.hasPrefix("["), !name.hasPrefix("{") else { return nil }
        defer { name = ""; state = .content }
        return .content(Self.toolCalls + name)
    }

    private func firstTag(_ tags: [String]) -> (Range<String.Index>, String)? {
        var best: (Range<String.Index>, String)?
        for t in tags { if let r = buffer.range(of: t), best == nil || r.lowerBound < best!.0.lowerBound { best = (r, t) } }
        return best
    }

    private func partialSuffix(_ tags: [String]) -> Int {
        var keep = 0
        for tag in tags {
            for k in stride(from: min(tag.count - 1, buffer.count), to: 0, by: -1) where k > keep {
                if tag.hasPrefix(String(buffer.suffix(k))) { keep = k; break }
            }
        }
        return keep
    }

    /// Returns false when more input is needed.
    private mutating func scanContent(_ out: inout [Piece], tags: [String], emit: (String) -> Piece) -> Bool {
        if let (r, tag) = firstTag(tags) {
            let before = String(buffer[..<r.lowerBound])
            if !before.isEmpty { out.append(emit(before)) }
            buffer = String(buffer[r.upperBound...])
            switch tag {
            case Self.thinkOpen: state = .think
            case Self.thinkClose: state = .content
            default: state = .name; name = ""; callIDText = ""
            }
            return true
        }
        let keep = partialSuffix(tags)
        let text = String(buffer.dropLast(keep))
        if !text.isEmpty { out.append(emit(text)) }
        buffer = String(buffer.suffix(keep))
        return false
    }

    private mutating func resetArgs() { argText = ""; depth = 0; inString = false; escape = false; started = false }

    /// Returns false when more input is needed.
    private mutating func scanArgs(_ out: inout [Piece]) -> Bool {
        // Non-JSON arguments (malformed): collect until the next [TOOL_CALLS] / end of stream.
        if !started {
            let trimmed = buffer.drop { $0.isWhitespace }
            guard let first = trimmed.first else { argText += buffer; buffer = ""; return false }
            if first == "{" || first == "[" {
                started = true
                argText += String(buffer[..<trimmed.startIndex])
                buffer = String(trimmed)
            } else {
                if let r = buffer.range(of: Self.toolCalls) {
                    argText += String(buffer[..<r.lowerBound])
                    buffer = String(buffer[r.upperBound...])
                    emitCall(&out)
                    state = .name; name = ""; callIDText = ""
                    return true
                }
                let keep = partialSuffix([Self.toolCalls])
                argText += String(buffer.dropLast(keep))
                buffer = String(buffer.suffix(keep))
                return false
            }
        }
        var idx = buffer.startIndex
        while idx < buffer.endIndex {
            let c = buffer[idx]
            argText.append(c)
            idx = buffer.index(after: idx)
            if inString {
                if escape { escape = false } else if c == "\\" { escape = true } else if c == "\"" { inString = false }
                continue
            }
            switch c {
            case "\"": inString = true
            case "{", "[": depth += 1
            case "}", "]":
                depth -= 1
                if depth <= 0 {
                    buffer = String(buffer[idx...])
                    emitCall(&out)
                    state = .content
                    return true
                }
            default: break
            }
        }
        buffer = ""
        return false
    }

    private mutating func emitCall(_ out: inout [Piece]) {
        let n = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let cid = callIDText.trimmingCharacters(in: .whitespacesAndNewlines)
        let a = ToolCall.normalizeArguments(argText)
        out.append(.toolCall(ToolCall(id: cid.isEmpty ? makeID() : cid, name: n.isEmpty ? "tool" : n, argumentsJSON: a)))
        toolCallCount += 1
        name = ""; callIDText = ""; resetArgs()
    }

    /// Legacy `[TOOL_CALLS][{"name": "...", "arguments": {...}}, ...]` payloads.
    static func parseJSONStyleCalls(_ s: String, makeID: () -> String) -> [ToolCall]? {
        guard let first = s.first, first == "[" || first == "{",
              let v = JSONValue.parse(ToolCall.normalizeArguments(s)) else { return nil }
        let items = v.arrayValue ?? [v]
        var calls: [ToolCall] = []
        for it in items {
            let fn = it["function"] ?? it
            guard let n = fn["name"]?.stringValue else { return nil }
            let args: String
            if let a = fn["arguments"] ?? fn["parameters"] {
                args = a.stringValue.map(ToolCall.normalizeArguments) ?? a.serialized(style: .python)
            } else { args = "{}" }
            calls.append(ToolCall(id: it["id"]?.stringValue ?? makeID(), name: n, argumentsJSON: args))
        }
        return calls.isEmpty ? nil : calls
    }
}
