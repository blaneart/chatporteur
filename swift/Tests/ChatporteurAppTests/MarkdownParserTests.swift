import Foundation
import XCTest
@testable import ChatporteurAppCore

final class MarkdownParserTests: XCTestCase {
    func kinds(_ s: String) -> [MarkdownBlock.Kind] { MarkdownParser.parse(s).map(\.kind) }

    func plain(_ a: AttributedString) -> String { String(a.characters) }

    func testFencedCodeBlock() {
        let md = """
        Here is code:

        ```swift
        let x = 1
        print(x)
        ```

        Done.
        """
        let k = kinds(md)
        XCTAssertEqual(k.count, 3)
        guard case .code(let lang, let code, let complete) = k[1] else { return XCTFail("expected code, got \(k[1])") }
        XCTAssertEqual(lang, "swift")
        XCTAssertEqual(code, "let x = 1\nprint(x)")
        XCTAssertTrue(complete)
        guard case .paragraph(let p) = k[2] else { return XCTFail() }
        XCTAssertEqual(plain(p), "Done.")
    }

    func testUnclosedStreamingCodeBlock() {
        let k = kinds("Intro\n```python\ndef f():\n    return 1")
        XCTAssertEqual(k.count, 2)
        guard case .code(let lang, let code, let complete) = k[1] else { return XCTFail("expected code") }
        XCTAssertEqual(lang, "python")
        XCTAssertEqual(code, "def f():\n    return 1")
        XCTAssertFalse(complete)
        // A fence with no language yet (just streamed the backticks)
        guard case .code(nil, "", false) = kinds("```").first else { return XCTFail("bare fence") }
    }

    func testHeadingsListsAndInlineCode() {
        let md = """
        # Title
        ## Sub heading
        - first **bold**
        - second with `code`
        1. one
        2. two
        > quoted *text*
        ---
        Plain *italic* and `inline()` here.
        """
        let k = kinds(md)
        XCTAssertEqual(k.count, 7)
        guard case .heading(1, let h1) = k[0], case .heading(2, let h2) = k[1] else { return XCTFail("headings") }
        XCTAssertEqual(plain(h1), "Title")
        XCTAssertEqual(plain(h2), "Sub heading")
        guard case .list(let items) = k[2] else { return XCTFail("bullets") }
        XCTAssertEqual(outline(k[2]), ["• first bold", "• second with code"])
        XCTAssertTrue(items[0].text.runs.contains { $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true })
        XCTAssertEqual(outline(k[3]), ["1. one", "2. two"])
        guard case .quote(let q) = k[4] else { return XCTFail("quote") }
        XCTAssertEqual(plain(q), "quoted text")
        XCTAssertEqual(k[5], .rule)
        guard case .paragraph(let p) = k[6] else { return XCTFail("paragraph") }
        XCTAssertEqual(plain(p), "Plain italic and inline() here.")
        XCTAssertTrue(p.runs.contains { $0.inlinePresentationIntent?.contains(.code) == true })
        XCTAssertTrue(p.runs.contains { $0.inlinePresentationIntent?.contains(.emphasized) == true })
    }

    func testNumberedListKeepsStartAndNotHeadingWithoutSpace() {
        let k = kinds("3. third\n4. fourth\n\n#hashtag")
        XCTAssertEqual(outline(k[0]), ["3. third", "4. fourth"])
        guard case .paragraph(let p) = k[1] else { return XCTFail() }
        XCTAssertEqual(plain(p), "#hashtag")
    }

    // MARK: Nested lists

    /// One line per item, indented by level.
    func outline(_ k: MarkdownBlock.Kind) -> [String] {
        guard case .list(let items) = k else { return ["not a list: \(k)"] }
        return items.map { item in
            let marker: String
            switch item.marker { case .bullet: marker = "•"; case .number(let n): marker = "\(n)." }
            return String(repeating: "  ", count: item.level) + marker + " " + plain(item.text)
        }
    }

    func testNestedLists() {
        let md = """
        1. Fruit
           - apple
             more about apples
           - pear
              1. green
              2. yellow
        2. Vegetables
        \t* carrot
        3. Nuts
        """
        let k = kinds(md)
        XCTAssertEqual(k.count, 1)
        XCTAssertEqual(outline(k[0]), ["1. Fruit", "  • apple more about apples", "  • pear", "    1. green", "    2. yellow",
                                       "2. Vegetables", "  • carrot", "3. Nuts"])
        // Models often indent by two under a number, and number every item 1.
        XCTAssertEqual(outline(kinds("1. a\n  - x\n1. b\n  - y")[0]), ["1. a", "  • x", "2. b", "  • y"])
        // One space is not a level, and the outermost level may be indented itself.
        XCTAssertEqual(outline(kinds("  - a\n   - b\n- c\n    - d")[0]), ["• a", "• b", "• c", "  • d"])
    }

    func testListsWithBlankLinesStayTogether() {
        let k = kinds("1. **One**\n\n   Details of one.\n\n   - x\n\n2. Two\n\nAfter the list.\n\n1. New")
        XCTAssertEqual(k.count, 3)
        XCTAssertEqual(outline(k[0]), ["1. One\nDetails of one.", "  • x", "2. Two"])
        XCTAssertEqual(outline(k[2]), ["1. New"], "text in between starts a new list")
        // A different marker on the outermost level is another list.
        XCTAssertEqual(kinds("1. a\n\n- b\n- c\n\n2. d").map(outline), [["1. a"], ["• b", "• c"], ["2. d"]])
    }

    func testCodeInsideAListItem() {
        let k = kinds("1. Run\n   ```sh\n   if x\n     y\n   ```\n   then wait\n   - or not\n2. Done")
        XCTAssertEqual(k.count, 4)
        XCTAssertEqual(outline(k[0]), ["1. Run"])
        XCTAssertEqual(k[1], .code(language: "sh", code: "if x\n  y", isComplete: true), "without the item's indentation")
        guard case .paragraph(let p) = k[2] else { return XCTFail("text of the same item") }
        XCTAssertEqual(plain(p), "then wait")
        XCTAssertEqual(outline(k[3]), ["  • or not", "2. Done"], "still the same list")
    }

    // MARK: Tables

    /// Cells joined with `|`, the header first.
    func grid(_ k: MarkdownBlock.Kind) -> [String] {
        guard case .table(let t) = k else { return ["not a table: \(k)"] }
        return ([t.header] + t.rows).map { $0.map(plain).joined(separator: "|") }
    }

    func testTable() {
        let md = """
        Results:
        | Model | Speed | Notes |
        |:------|------:|:-----:|
        | **Nano** | 60 | a `x|y` b |
        | Flash | 7 |
        | Other | 1 | c \\| d<br>e | extra |

        After.
        """
        let k = kinds(md)
        XCTAssertEqual(k.count, 3)
        guard case .table(let t) = k[1] else { return XCTFail("expected a table, got \(k[1])") }
        XCTAssertEqual(t.alignments, [.leading, .trailing, .center])
        XCTAssertEqual(grid(k[1]), ["Model|Speed|Notes", "Nano|60|a x|y b", "Flash|7|", "Other|1|c | d\ne | extra"])
        XCTAssertTrue(t.rows[0][0].runs.contains { $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true })
        // Outer pipes are optional. A table ends where a line has none.
        let bare = kinds("a | b\n--- | ---\n1 | 2\nText")
        XCTAssertEqual(grid(bare[0]), ["a|b", "1|2"])
        XCTAssertEqual(bare.count, 2)
        // Inside a list item, and right after one.
        XCTAssertEqual(kinds("- x\n\n  | a |\n  |---|\n  | 1 |\n- y").count, 3)
    }

    func testPipesThatAreNoTable() {
        for text in ["|x| = 3", "a | b", "a | b\nc | d", "| a | b |\n| 1 | 2 |", "a | b\n---", "| a | b |\n|---|"] {
            for k in kinds(text) { if case .table = k { XCTFail("\(text) is not a table") } }
        }
        XCTAssertEqual(MarkdownParser.tableCells(#"| \(|x|\) | `a|b` | c\|d | e` |"#), [#"\(|x|\)"#, "`a|b`", "c|d", "e`"])
    }

    /// Every state a table and a nested list go through while they stream in.
    func testTablesAndListsWhileStreaming() {
        let md = "Intro\n\n| Name | Value |\n| :--- | ---: |\n| one | 1 |\n| two | 2 |\n\n- a\n  - b\n    1. c\n- d\n\nEnd"
        var rowsSeen = 0, itemsSeen = 0
        for n in 1...md.count {
            let text = String(md.prefix(n))
            let blocks = MarkdownParser.parse(text, streaming: true).map(\.kind)
            var rows = 0, items = 0
            for b in blocks {
                switch b {
                case .paragraph(let p):
                    XCTAssertFalse(plain(p).contains("|") || plain(p).contains("-") || plain(p).contains("."), "raw markup after: \(text)")
                case .table(let t):
                    rows = t.rows.count
                    XCTAssertTrue(t.rows.allSatisfy { $0.count == t.header.count && $0.contains { !$0.characters.isEmpty } })
                    XCTAssertEqual(t.alignments.count, t.header.count)
                case .list(let l): items += l.count
                default: XCTFail("unexpected \(b) after: \(text)")
                }
            }
            XCTAssertGreaterThanOrEqual(rows, rowsSeen, "rows never disappear: \(text)")
            XCTAssertGreaterThanOrEqual(items, itemsSeen, "items never disappear: \(text)")
            (rowsSeen, itemsSeen) = (rows, items)
        }
        let final = kinds(md)
        XCTAssertEqual(MarkdownParser.parse(md, streaming: true).map(\.kind), final, "the finished text looks the same")
        XCTAssertEqual(grid(final[1]), ["Name|Value", "one|1", "two|2"])
        XCTAssertEqual(outline(final[2]), ["• a", "  • b", "    1. c", "• d"])
    }

    func testTableColumnWidths() {
        XCTAssertEqual(MarkdownTable.columnWidths(natural: [50, 80], available: 500), [50, 80], "no wider than the text")
        XCTAssertEqual(MarkdownTable.columnWidths(natural: [60, 900, 900], available: 500), [60, 220, 220])
        XCTAssertEqual(MarkdownTable.columnWidths(natural: [900, 60, 200], available: 500), [240, 60, 200])
        let many = MarkdownTable.columnWidths(natural: Array(repeating: 300, count: 10), available: 500)
        XCTAssertEqual(many, Array(repeating: 96, count: 10), "scrolls instead of breaking words apart")
        XCTAssertEqual(MarkdownTable.columnWidths(natural: [], available: 500), [])
    }

    // MARK: Reasoning

    func testCompleteThinkBlocks() {
        let s = ReasoningExtractor.split("[THINK]Let me add 2+2.[/THINK]The answer is **4**.</s>")
        XCTAssertEqual(s.reasoning, "Let me add 2+2.")
        XCTAssertEqual(s.content, "The answer is **4**.")
        XCTAssertFalse(s.isReasoningOpen)

        let h = ReasoningExtractor.split("<think>\nhmm\n</think>\n\nHello")
        XCTAssertEqual(h.reasoning, "hmm")
        XCTAssertEqual(h.content, "Hello")
    }

    func testOpenThinkBlockMidStream() {
        let s = ReasoningExtractor.split("[THINK]still working on it")
        XCTAssertEqual(s.reasoning, "still working on it")
        XCTAssertEqual(s.content, "")
        XCTAssertTrue(s.isReasoningOpen)
        // A partial closing tag at the end is held back, never shown
        let p = ReasoningExtractor.split("[THINK]almost done[/TH")
        XCTAssertEqual(p.reasoning, "almost done")
        XCTAssertEqual(p.content, "")
    }

    func testStreamingSplitterHandlesTagsSplitAcrossChunks() {
        let raw = "[THINK]Plan: be brief.[/THINK]Final answer.</s>"
        // feed one character at a time — worst case for tag splitting
        for chunkSize in [1, 2, 3, 5, 7] {
            var sp = ThinkTagSplitter()
            var reasoning = "", content = ""
            var i = raw.startIndex
            while i < raw.endIndex {
                let j = raw.index(i, offsetBy: chunkSize, limitedBy: raw.endIndex) ?? raw.endIndex
                for p in sp.push(String(raw[i..<j])) {
                    switch p {
                    case .reasoning(let r): reasoning += r
                    case .content(let c): content += c
                    }
                    XCTAssertFalse(reasoning.contains("["), "partial tag leaked into reasoning (chunk \(chunkSize))")
                    XCTAssertFalse(content.contains("<") || content.contains("["), "partial tag leaked into content")
                }
                i = j
            }
            for p in sp.finish() { if case .content(let c) = p { content += c } }
            XCTAssertEqual(reasoning, "Plan: be brief.", "chunk \(chunkSize)")
            XCTAssertEqual(content, "Final answer.", "chunk \(chunkSize)")
        }
    }

    func testSplitterPassesThroughBracketsThatAreNotTags() {
        var sp = ThinkTagSplitter()
        let out = sp.push("array[0] < 3") + sp.finish()
        XCTAssertEqual(out.map { if case .content(let c) = $0 { return c } else { return "?" } }.joined(), "array[0] < 3")
    }
}
