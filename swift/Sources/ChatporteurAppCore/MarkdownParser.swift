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

public struct MarkdownListItem: Equatable, Sendable {
    public enum Marker: Equatable, Sendable { case bullet, number(Int) }
    /// Nesting depth, 0 for the outermost items.
    public var level: Int
    public var marker: Marker
    public var text: AttributedString
}

public struct MarkdownTable: Equatable, Sendable {
    public enum Alignment: Equatable, Sendable { case leading, center, trailing }
    public var alignments: [Alignment]
    public var header: [AttributedString]
    /// Every row has as many cells as the header.
    public var rows: [[AttributedString]]

    /// Widths for columns whose text would fill `natural` on one line. If they don't all fit, narrow columns keep their
    /// width and the wide ones share the rest. The sum exceeds `available` when even `minimum` per column is too much.
    public static func columnWidths(natural: [Double], available: Double, minimum: Double = 96) -> [Double] {
        var widths = natural, left = available
        let narrowFirst = natural.indices.sorted { natural[$0] < natural[$1] }
        for (n, column) in narrowFirst.enumerated() {
            let share = left / Double(natural.count - n)
            widths[column] = min(natural[column], max(share.rounded(.down), minimum))
            left -= widths[column]
        }
        return widths
    }
}

public struct MarkdownBlock: Identifiable, Equatable, Sendable {
    public enum Kind: Equatable, Sendable {
        case paragraph(AttributedString)
        case heading(level: Int, text: AttributedString)
        /// Nested items follow their parent. A code block or table inside an item splits the list into two blocks.
        case list([MarkdownListItem])
        case table(MarkdownTable)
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
    /// The list being read: which indentation belongs to which nesting level, and the items not yet emitted.
    private struct OpenList {
        struct Level { var indent: Int, ordered: Bool, next: Int }
        var levels: [Level] = []
        var items: [(level: Int, marker: MarkdownListItem.Marker, text: String)] = []

        /// False if the item can't belong to this list, because it changes the kind of the outermost items.
        mutating func add(_ text: String, indent: Int, number: Int?) -> Bool {
            let ordered = number != nil
            while levels.count > 1, indent < levels[levels.count - 1].indent { levels.removeLast() }
            if let last = levels.last, indent < last.indent + 2 {
                if last.ordered != ordered {
                    if levels.count == 1 { return false }
                    levels[levels.count - 1] = Level(indent: indent, ordered: ordered, next: number ?? 0)
                }
                levels[levels.count - 1].indent = min(last.indent, indent)
            } else {
                levels.append(Level(indent: indent, ordered: ordered, next: number ?? 0))
            }
            let level = levels.count - 1
            items.append((level, ordered ? .number(levels[level].next) : .bullet, text))
            levels[level].next += 1
            return true
        }
    }

    /// `streaming`: more text may follow. Then a table shows as soon as its header begins, and a list marker without text
    /// waits, so half-written lines don't flash as plain text first.
    public static func parse(_ text: String, streaming: Bool = false) -> [MarkdownBlock] {
        var blocks: [MarkdownBlock.Kind] = []
        var paragraph: [String] = []
        var list = OpenList()
        var afterBlankLine = false
        var quote: [String] = []

        func flushParagraph() {
            if !paragraph.isEmpty { blocks.append(.paragraph(inline(paragraph.joined(separator: "\n")))); paragraph = [] }
        }
        func flushItems() {
            guard !list.items.isEmpty else { return }
            blocks.append(.list(list.items.map { MarkdownListItem(level: $0.level, marker: $0.marker, text: inline($0.text)) }))
            list.items = []
        }
        func flushQuote() {
            if !quote.isEmpty { blocks.append(.quote(inline(quote.joined(separator: "\n")))); quote = [] }
        }
        /// Emit everything read so far. A block that isn't indented like the text of a list item also ends the list.
        func startBlock(indent: Int) {
            flushParagraph(); flushItems(); flushQuote()
            if indent < 2 { list.levels = [] }
        }
        func addItem(_ text: String, indent: Int, number: Int?) {
            flushParagraph(); flushQuote()
            if !list.add(text, indent: indent, number: number) {
                flushItems()
                list.levels = []
                _ = list.add(text, indent: indent, number: number)
            }
        }

        let lines = text.components(separatedBy: "\n")
        var i = 0
        while i < lines.count {
            let line = lines[i]
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            let indent = indentation(line)
            defer { afterBlankLine = trimmed.isEmpty }

            // fenced code
            if let fence = fenceMarker(trimmed) {
                startBlock(indent: indent)
                let lang = String(trimmed.dropFirst(fence.count)).trimmingCharacters(in: .whitespaces)
                let margin = line.prefix { $0 == " " || $0 == "\t" }.count
                var code: [String] = []
                var closed = false
                i += 1
                while i < lines.count {
                    let t = lines[i].trimmingCharacters(in: .whitespaces)
                    if t.hasPrefix(fence) && t.allSatisfy({ $0 == fence.first }) { closed = true; break }
                    // A fence inside a list item is indented, and its code with it.
                    let own = lines[i].prefix(margin).prefix { $0 == " " || $0 == "\t" }.count
                    code.append(String(lines[i].dropFirst(own)))
                    i += 1
                }
                blocks.append(.code(language: lang.isEmpty ? nil : lang.split(separator: " ").first.map(String.init),
                                    code: code.joined(separator: "\n"), isComplete: closed))
                i += 1
                continue
            }

            // A blank line ends a paragraph or quote. Whether it ends a list depends on what comes next.
            if trimmed.isEmpty { flushParagraph(); flushQuote(); i += 1; continue }

            // display math
            if let (math, next) = displayMath(lines, at: i) {
                startBlock(indent: indent)
                blocks.append(.math(MathRenderer.render(math.body)))
                if !math.rest.isEmpty { paragraph.append(math.rest) }
                i = next; continue
            }

            if let (table, next) = table(lines, at: i, streaming: streaming) {
                startBlock(indent: indent)
                blocks.append(.table(table))
                i = next; continue
            }

            // heading
            if let (level, body) = heading(trimmed) {
                startBlock(indent: 0)
                blocks.append(.heading(level: level, text: inline(body)))
                i += 1; continue
            }
            // horizontal rule
            if trimmed.count >= 3, let c = trimmed.first, "-*_".contains(c),
               trimmed.allSatisfy({ $0 == c || $0 == " " }), trimmed.filter({ $0 == c }).count >= 3 {
                startBlock(indent: 0); blocks.append(.rule); i += 1; continue
            }
            // quote
            if trimmed.hasPrefix(">") {
                flushParagraph(); flushItems()
                if indent < 2 { list.levels = [] }
                quote.append(String(trimmed.dropFirst()).trimmingCharacters(in: .whitespaces))
                i += 1; continue
            }
            // list items
            if let item = bulletItem(trimmed) { addItem(item, indent: indent, number: nil); i += 1; continue }
            if let (n, item) = numberedItem(trimmed) { addItem(item, indent: indent, number: n); i += 1; continue }
            if streaming && i == lines.count - 1 && isBareListMarker(trimmed) { break }
            // text that belongs to a list item (indented) or a paragraph
            if !list.levels.isEmpty && indent >= 2 {
                if list.items.isEmpty {
                    paragraph.append(trimmed)   // follows a code block or table inside the item
                } else {
                    list.items[list.items.count - 1].text += (afterBlankLine ? "\n" : " ") + trimmed
                }
                i += 1; continue
            }
            flushItems(); flushQuote()
            list.levels = []
            paragraph.append(trimmed)
            i += 1
        }
        startBlock(indent: 0)
        return blocks.enumerated().map { MarkdownBlock(id: $0.offset, kind: $0.element) }
    }

    /// Columns of leading white space, with tab stops every four.
    static func indentation(_ line: String) -> Int {
        var n = 0
        for c in line { if c == " " { n += 1 } else if c == "\t" { n += 4 - n % 4 } else { break } }
        return n
    }

    /// A list marker whose text has not streamed in yet.
    static func isBareListMarker(_ t: String) -> Bool {
        if t == "-" || t == "*" || t == "+" || t == "•" { return true }
        guard let last = t.last, last == "." || last == ")" else { return false }
        let digits = t.dropLast()
        return (1...4).contains(digits.count) && digits.allSatisfy { $0.isASCII && $0.isNumber }
    }

    // MARK: Tables

    /// Table starting at `lines[i]` and the index of the line after it.
    static func table(_ lines: [String], at i: Int, streaming: Bool) -> (MarkdownTable, Int)? {
        let head = lines[i].trimmingCharacters(in: .whitespaces)
        guard head.contains("|") else { return nil }
        let header = tableCells(head)
        let second = i + 1 < lines.count ? lines[i + 1].trimmingCharacters(in: .whitespaces) : ""
        var alignments: [MarkdownTable.Alignment]
        if let a = tableAlignments(second), a.count == header.count, a.count > 1 || head.hasPrefix("|") {
            alignments = a
        } else if streaming, head.hasPrefix("|"), i + 2 >= lines.count, second.allSatisfy({ "|:- ".contains($0) }) {
            // The header or the line below it is still being written.
            alignments = Array(repeating: .leading, count: header.count)
        } else {
            return nil
        }
        var rows: [[String]] = []
        var j = min(i + 2, lines.count)
        while j < lines.count {
            let line = lines[j].trimmingCharacters(in: .whitespaces)
            guard line.contains("|"), fenceMarker(line) == nil else { break }
            var cells = tableCells(line)
            if cells.count > header.count {
                // An unescaped `|` in the text. Keep the words, even if they end up in the wrong cell.
                let extra = cells[(header.count - 1)...].joined(separator: " | ")
                cells = Array(cells.prefix(header.count - 1)) + [extra]
            }
            cells += Array(repeating: "", count: header.count - cells.count)
            j += 1
            if streaming && j == lines.count && cells.allSatisfy(\.isEmpty) { break }   // only its first `|` is there
            rows.append(cells)
        }
        func render(_ cell: String) -> AttributedString {
            inline(cell.replacingOccurrences(of: "<br ?/?>", with: "\n", options: [.regularExpression, .caseInsensitive]))
        }
        return (MarkdownTable(alignments: alignments, header: header.map(render), rows: rows.map { $0.map(render) }), j)
    }

    /// Alignments of a delimiter row such as `| --- | :-: |`, nil for any other line.
    static func tableAlignments(_ line: String) -> [MarkdownTable.Alignment]? {
        guard line.contains("-"), line.allSatisfy({ "|:- ".contains($0) }) else { return nil }
        var out: [MarkdownTable.Alignment] = []
        for cell in tableCells(line) {
            let left = cell.hasPrefix(":"), right = cell.hasSuffix(":")
            let dashes = cell.dropFirst(left ? 1 : 0).dropLast(right ? 1 : 0)
            guard !dashes.isEmpty, dashes.allSatisfy({ $0 == "-" }) else { return nil }
            out.append(left && right ? .center : right ? .trailing : .leading)
        }
        return out
    }

    /// Split a table row at its `|`. Those written as `\|`, or inside `code` or `\(math\)`, are text.
    static func tableCells(_ line: String) -> [String] {
        var rest = line.trimmingCharacters(in: .whitespaces)[...]
        if rest.first == "|" { rest = rest.dropFirst() }
        var cells: [String] = [], cell = ""
        while let c = rest.first {
            if c == "`" {
                let ticks = rest.prefix { $0 == "`" }
                let body = rest[ticks.endIndex...]
                if let end = body.range(of: String(ticks)) {
                    cell += rest[..<end.upperBound].replacingOccurrences(of: "\\|", with: "|")
                    rest = rest[end.upperBound...]
                } else {
                    cell += ticks
                    rest = body
                }
            } else if rest.hasPrefix("\\("), let end = rest.range(of: "\\)") {
                cell += rest[..<end.upperBound]
                rest = rest[end.upperBound...]
            } else if c == "\\" {
                if rest.dropFirst().first != "|" { cell.append(c) }
                rest = rest.dropFirst()
                if let escaped = rest.first { cell.append(escaped); rest = rest.dropFirst() }
            } else if c == "|" {
                cells.append(cell)
                cell = ""
                rest = rest.dropFirst()
            } else {
                cell.append(c)
                rest = rest.dropFirst()
            }
        }
        if !cell.trimmingCharacters(in: .whitespaces).isEmpty || cells.isEmpty { cells.append(cell) }
        return cells.map { $0.trimmingCharacters(in: .whitespaces) }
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
