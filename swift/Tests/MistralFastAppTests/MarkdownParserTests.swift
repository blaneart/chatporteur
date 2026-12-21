import Foundation
import XCTest
@testable import MistralFastAppCore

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
        guard case .bulletList(let items) = k[2] else { return XCTFail("bullets") }
        XCTAssertEqual(items.map(plain), ["first bold", "second with code"])
        XCTAssertTrue(items[0].runs.contains { $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true })
        guard case .numberedList(1, let nums) = k[3] else { return XCTFail("numbered") }
        XCTAssertEqual(nums.map(plain), ["one", "two"])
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
        guard case .numberedList(3, _) = k[0] else { return XCTFail() }
        guard case .paragraph(let p) = k[1] else { return XCTFail() }
        XCTAssertEqual(plain(p), "#hashtag")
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
