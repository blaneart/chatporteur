import Foundation

// MARK: - Reasoning (think-tag) extraction

/// Streaming splitter for `[THINK]...[/THINK]` and `<think>...</think>` blocks.
///
/// Tags may be split across arbitrary chunk boundaries; partial tag prefixes are held back until
/// disambiguated so the UI never flashes `[THI`. End-of-sequence markers (`</s>`) are dropped.
public struct ThinkTagSplitter: Sendable {
    public enum Piece: Sendable, Equatable { case reasoning(String), content(String) }

    static let openTags = ["[THINK]", "<think>"]
    static let closeTags = ["[/THINK]", "</think>"]
    static let dropTags = ["</s>"]

    public private(set) var inThink: Bool
    private var buffer = ""

    public init(startInThink: Bool = false) { inThink = startInThink }

    public mutating func push(_ text: String) -> [Piece] {
        buffer += text
        var out: [Piece] = []
        func emit(_ s: Substring) {
            guard !s.isEmpty else { return }
            let str = String(s)
            if inThink {
                if case .reasoning(let prev)? = out.last { out[out.count - 1] = .reasoning(prev + str) } else { out.append(.reasoning(str)) }
            } else {
                if case .content(let prev)? = out.last { out[out.count - 1] = .content(prev + str) } else { out.append(.content(str)) }
            }
        }
        while true {
            let toggles = inThink ? Self.closeTags : Self.openTags
            let candidates = toggles.map { ($0, true) } + Self.dropTags.map { ($0, false) }
            var best: (Range<String.Index>, Bool)?
            for (tag, toggle) in candidates {
                if let r = buffer.range(of: tag), best == nil || r.lowerBound < best!.0.lowerBound { best = (r, toggle) }
            }
            if let (r, toggle) = best {
                emit(buffer[..<r.lowerBound])
                buffer = String(buffer[r.upperBound...])
                if toggle { inThink.toggle() }
                continue
            }
            // hold back the longest suffix that could start a relevant tag
            var keep = 0
            let tags = candidates.map(\.0)
            let maxK = min(buffer.count, (tags.map(\.count).max() ?? 1) - 1)
            if maxK > 0 {
                for k in stride(from: maxK, to: 0, by: -1) {
                    let suf = String(buffer.suffix(k))
                    if tags.contains(where: { $0.hasPrefix(suf) }) { keep = k; break }
                }
            }
            emit(buffer.dropLast(keep))
            buffer = String(buffer.suffix(keep))
            return out
        }
    }

    /// Flush whatever is buffered (a dangling partial tag is emitted verbatim).
    public mutating func finish() -> [Piece] {
        defer { buffer = "" }
        guard !buffer.isEmpty else { return [] }
        return [inThink ? .reasoning(buffer) : .content(buffer)]
    }
}

public struct ReasoningSplit: Sendable, Equatable {
    public var reasoning: String
    public var content: String
    /// True when an opening tag has been seen without its closing tag (reasoning still streaming).
    public var isReasoningOpen: Bool
}

public enum ReasoningExtractor {
    /// Split a (possibly partial) raw completion into reasoning and visible content.
    public static func split(_ raw: String) -> ReasoningSplit {
        var s = ThinkTagSplitter()
        var reasoning = "", content = ""
        for p in s.push(raw) {
            switch p { case .reasoning(let r): reasoning += r; case .content(let c): content += c }
        }
        return ReasoningSplit(reasoning: reasoning.trimmingCharacters(in: .whitespacesAndNewlines),
                              content: content.trimmingCharacters(in: .whitespacesAndNewlines),
                              isReasoningOpen: s.inThink)
    }
}

// MARK: - Markdown blocks

public struct MarkdownBlock: Identifiable, Equatable, Sendable {
    public enum Kind: Equatable, Sendable {
        case paragraph(AttributedString)
        case heading(level: Int, text: AttributedString)
        case bulletList([AttributedString])
        case numberedList(start: Int, items: [AttributedString])
        case quote(AttributedString)
        /// `isComplete == false` while the closing fence has not streamed in yet.
        case code(language: String?, code: String, isComplete: Bool)
        /// Display math (`\[...\]`, `$$...$$`, `\begin{env}...\end{env}`), rendered via `MathRenderer`.
        case math(AttributedString)
        case rule
    }

    public var id: Int
    public var kind: Kind
}

/// Line-oriented, streaming-tolerant Markdown block parser (CommonMark subset tuned for chat output).
public enum MarkdownParser {
    public static func parse(_ text: String) -> [MarkdownBlock] {
        var blocks: [MarkdownBlock.Kind] = []
        var paragraph: [String] = []
        var listItems: [String] = []
        var listOrdered = false
        var listStart = 1
        var quote: [String] = []

        func flushParagraph() {
            if !paragraph.isEmpty { blocks.append(.paragraph(inline(paragraph.joined(separator: "\n")))); paragraph = [] }
        }
        func flushList() {
            guard !listItems.isEmpty else { return }
            let items = listItems.map(inline)
            blocks.append(listOrdered ? .numberedList(start: listStart, items: items) : .bulletList(items))
            listItems = []
        }
        func flushQuote() {
            if !quote.isEmpty { blocks.append(.quote(inline(quote.joined(separator: "\n")))); quote = [] }
        }
        func flushAll() { flushParagraph(); flushList(); flushQuote() }

        let lines = text.components(separatedBy: "\n")
        var i = 0
        while i < lines.count {
            let line = lines[i]
            let trimmed = line.trimmingCharacters(in: .whitespaces)

            // fenced code
            if let fence = fenceMarker(trimmed) {
                flushAll()
                let lang = String(trimmed.dropFirst(fence.count)).trimmingCharacters(in: .whitespaces)
                var code: [String] = []
                var closed = false
                i += 1
                while i < lines.count {
                    let t = lines[i].trimmingCharacters(in: .whitespaces)
                    if t.hasPrefix(fence) && t.allSatisfy({ $0 == fence.first }) { closed = true; break }
                    code.append(lines[i])
                    i += 1
                }
                blocks.append(.code(language: lang.isEmpty ? nil : lang.split(separator: " ").first.map(String.init),
                                    code: code.joined(separator: "\n"), isComplete: closed))
                i += 1
                continue
            }

            if trimmed.isEmpty { flushAll(); i += 1; continue }

            // display math
            if let (math, next) = displayMath(lines, at: i) {
                flushAll()
                blocks.append(.math(MathRenderer.render(math.body)))
                if !math.rest.isEmpty { paragraph.append(math.rest) }
                i = next; continue
            }

            // heading
            if let (level, body) = heading(trimmed) {
                flushAll()
                blocks.append(.heading(level: level, text: inline(body)))
                i += 1; continue
            }
            // horizontal rule
            if trimmed.count >= 3, let c = trimmed.first, "-*_".contains(c),
               trimmed.allSatisfy({ $0 == c || $0 == " " }), trimmed.filter({ $0 == c }).count >= 3 {
                flushAll(); blocks.append(.rule); i += 1; continue
            }
            // quote
            if trimmed.hasPrefix(">") {
                flushParagraph(); flushList()
                quote.append(String(trimmed.dropFirst()).trimmingCharacters(in: .whitespaces))
                i += 1; continue
            }
            // list items
            if let item = bulletItem(trimmed) {
                flushParagraph(); flushQuote()
                if !listItems.isEmpty && listOrdered { flushList() }
                listOrdered = false
                listItems.append(item)
                i += 1; continue
            }
            if let (n, item) = numberedItem(trimmed) {
                flushParagraph(); flushQuote()
                if !listItems.isEmpty && !listOrdered { flushList() }
                if listItems.isEmpty { listStart = n }
                listOrdered = true
                listItems.append(item)
                i += 1; continue
            }
            // continuation of a list item (indented) or paragraph text
            if !listItems.isEmpty && (line.hasPrefix("  ") || line.hasPrefix("\t")) {
                listItems[listItems.count - 1] += " " + trimmed
                i += 1; continue
            }
            flushList(); flushQuote()
            paragraph.append(trimmed)
            i += 1
        }
        flushAll()
        return blocks.enumerated().map { MarkdownBlock(id: $0.offset, kind: $0.element) }
    }

    /// Inline Markdown (bold / italic / `code` / links / `\(math\)` / `$math$`) → `AttributedString`.
    /// Math is swapped for placeholders first so Markdown can't eat its `\`, `_` or `*`.
    public static func inline(_ s: String) -> AttributedString {
        let (md, spans) = MathRenderer.extractInlineMath(s)
        let opts = AttributedString.MarkdownParsingOptions(allowsExtendedAttributes: false,
                                                           interpretedSyntax: .inlineOnlyPreservingWhitespace,
                                                           failurePolicy: .returnPartiallyParsedIfPossible)
        let a = (try? AttributedString(markdown: md, options: opts)) ?? AttributedString(md)
        return MathRenderer.substitute(a, spans)
    }

    /// Display math starting at `lines[i]`: body, trailing text after the closer, and the next line index.
    /// Unclosed blocks (mid-stream) run to the end of the text.
    static func displayMath(_ lines: [String], at i: Int) -> ((body: String, rest: String), Int)? {
        let t = lines[i].trimmingCharacters(in: .whitespaces)
        let open: String, close: String
        if let f = MathRenderer.displayFence(t) {
            (open, close) = f
        } else if t == "[", let end = lines[(i + 1)...].firstIndex(where: { $0.trimmingCharacters(in: .whitespaces) == "]" }),
                  end > i + 1, lines[(i + 1)..<end].joined().contains("\\") {
            // Bare `[` / `]` lines around TeX: a `\[ \]` pair whose backslashes were lost upstream.
            return ((lines[(i + 1)..<end].joined(separator: "\n"), ""), end + 1)
        } else { return nil }

        var body = String(t.dropFirst(open.count))
        if let r = body.range(of: close) {
            let rest = body[r.upperBound...].trimmingCharacters(in: .whitespaces)
            // `\[x\] more text` on one line reads better as an inline formula inside the paragraph.
            if !rest.isEmpty { return nil }
            return ((String(body[..<r.lowerBound]), ""), i + 1)
        }
        var j = i + 1
        while j < lines.count {
            let line = lines[j]
            if let r = line.range(of: close) {
                body += "\n" + line[..<r.lowerBound]
                return ((body, line[r.upperBound...].trimmingCharacters(in: .whitespaces)), j + 1)
            }
            body += "\n" + line
            j += 1
        }
        return ((body, ""), j)
    }

    static func fenceMarker(_ t: String) -> String? {
        if t.hasPrefix("```") { return "```" }
        if t.hasPrefix("~~~") { return "~~~" }
        return nil
    }

    static func heading(_ t: String) -> (Int, String)? {
        let hashes = t.prefix { $0 == "#" }.count
        guard (1...6).contains(hashes) else { return nil }
        let rest = t.dropFirst(hashes)
        guard rest.isEmpty || rest.first == " " else { return nil }
        return (hashes, rest.trimmingCharacters(in: .whitespaces))
    }

    static func bulletItem(_ t: String) -> String? {
        guard let c = t.first, "-*+•".contains(c) else { return nil }
        let rest = t.dropFirst()
        guard rest.first == " " else { return nil }
        return rest.trimmingCharacters(in: .whitespaces)
    }

    static func numberedItem(_ t: String) -> (Int, String)? {
        let digits = t.prefix { $0.isNumber }
        guard !digits.isEmpty, digits.count <= 4, let n = Int(digits) else { return nil }
        let rest = t.dropFirst(digits.count)
        guard let d = rest.first, d == "." || d == ")", rest.dropFirst().first == " " else { return nil }
        return (n, rest.dropFirst(2).trimmingCharacters(in: .whitespaces))
    }
}
