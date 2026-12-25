import Foundation
import XCTest
@testable import ChatporteurAppCore

final class MathRendererTests: XCTestCase {
    func plain(_ a: AttributedString) -> String { String(a.characters) }
    func kinds(_ s: String) -> [MarkdownBlock.Kind] { MarkdownParser.parse(s).map(\.kind) }

    func testRendersSymbolsTextAndFractions() {
        let r = MathRenderer.render(#"T_{token} \approx T_{shared} + \text{miss?}\cdot(\text{bytes}/B_{eff}+latt)"#)
        XCTAssertEqual(plain(r), "Ttoken ≈ Tshared + miss?·(bytes/Beff+latt)")
        XCTAssertEqual(plain(MathRenderer.render(#"\frac{a+b}{2} \le \sqrt{x^2} \alpha"#)), "(a+b)/2 ≤ √x2 α")
        XCTAssertEqual(plain(MathRenderer.render(#"\mathbb{R}^n \to \left( x \right)"#)), "ℝn → (x)")
    }

    func testScriptStyleAndItalics() {
        let r = MathRenderer.render("x_i^2")
        let styles = r.runs[MathStyleAttribute.self].compactMap { s, range in s.map { (String(r[range].characters), $0) } }
        XCTAssertEqual(styles.map(\.0), ["x", "i", "2"])
        XCTAssertTrue(styles[0].1.italic && styles[0].1.depth == 0)
        XCTAssertEqual(styles[1].1.depth, 1); XCTAssertLessThan(styles[1].1.offset, 0)
        XCTAssertEqual(styles[2].1.depth, 1); XCTAssertGreaterThan(styles[2].1.offset, 0)
        XCTAssertFalse(styles[2].1.italic)
    }

    func testDisplayMathBlocks() {
        let md = "The path is:\n\n\\[\nT \\approx a + b\n\\]\n\nThus done."
        let k = kinds(md)
        XCTAssertEqual(k.count, 3)
        guard case .math(let m) = k[1] else { return XCTFail("expected math, got \(k[1])") }
        XCTAssertEqual(plain(m), "T ≈ a + b")
        guard case .math(let m2) = kinds("$$E = mc^2$$").first else { return XCTFail("$$ block") }
        XCTAssertEqual(plain(m2), "E = mc2")
        // Backslashes lost upstream: bare bracket lines around TeX.
        guard case .math = kinds("[\n\\alpha + 1\n]").first else { return XCTFail("bare brackets") }
        // Plain bracketed text is not math.
        guard case .paragraph = kinds("[\nnot math\n]").first else { return XCTFail("bare text") }
        // Mid-stream (unclosed) display math still renders.
        guard case .math(let m3) = kinds("\\[\n\\beta +").first else { return XCTFail("open block") }
        XCTAssertEqual(plain(m3), "β +")
    }

    func testInlineMathKeepsMarkdownAndPrices() {
        XCTAssertEqual(plain(MarkdownParser.inline(#"**Speed** is \(B_{eff} \times 2\) here"#)), "Speed is Beff × 2 here")
        XCTAssertEqual(plain(MarkdownParser.inline("area $\\pi r^2$ ok")), "area π r2 ok")
        XCTAssertEqual(plain(MarkdownParser.inline("costs $5 and $10 now")), "costs $5 and $10 now")
        XCTAssertEqual(plain(MarkdownParser.inline("use `$x$` literally")), "use $x$ literally")
        XCTAssertEqual(plain(MarkdownParser.inline("snake_case_name and a_b")), "snake_case_name and a_b")
    }

    /// A reply stuck in a loop can open groups without end. Every way to nest once overflowed the main thread's stack.
    func testEndlessNestingDoesNotOverflowTheStack() {
        for opening in ["{", #"\frac{"#, #"\hat"#, "^{", #"\sqrt["#, #"\not"#] {
            let source = String(repeating: opening, count: 20_000) + " x"
            XCTAssertEqual(plain(MathRenderer.render(source)), source, opening)
        }
        let deep = String(repeating: "{", count: 30) + "x" + String(repeating: "}", count: 30) + #"\alpha"#
        XCTAssertEqual(plain(MathRenderer.render(deep)), "xα")
    }
}
