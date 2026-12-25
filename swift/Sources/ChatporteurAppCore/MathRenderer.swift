import Foundation

// MARK: - LaTeX math -> AttributedString (dependency-free, UI-free)
//
// Models emit LaTeX (`\[ ... \]`, `\( ... \)`, `$...$`, `$$...$$`). The app doesn't ship a TeX engine, so
// math is converted to Unicode (Greek, operators, arrows, √, fractions as a/b) and every math run is
// tagged with `MathStyleAttribute` (script depth, baseline offset, italic/bold). The SwiftUI layer
// turns that into a serif font, smaller size and baseline shift for sub/superscripts.

/// Visual style for one run of rendered math. `offset` is in ems of the base font size.
public struct MathStyle: Hashable, Sendable {
    public var depth: Int = 0          // 0 = normal, 1 = script, 2+ = script-script
    public var offset: Double = 0      // cumulative baseline shift (+ up, - down)
    public var italic: Bool = false
    public var bold: Bool = false
    public var scale: Double { pow(0.72, Double(min(depth, 2))) }
}

public enum MathStyleAttribute: AttributedStringKey {
    public typealias Value = MathStyle
    public static let name = "Chatporteur.mathStyle"
}

public enum MathRenderer {
    /// Render a LaTeX math expression (without delimiters).
    public static func render(_ latex: String) -> AttributedString {
        var p = TeXParser(Array(latex))
        let out = p.sequence(MathStyle(), untilBrace: false)
        return p.isTooDeep ? AttributedString(latex) : out
    }

    /// Splits `s` into Markdown with math spans replaced by private-use placeholders, plus the
    /// rendered spans. Inline code spans are left untouched.
    static func extractInlineMath(_ s: String) -> (String, [AttributedString]) {
        let c = Array(s)
        var out = "", spans: [AttributedString] = []
        var i = 0
        func find(_ needle: String, from: Int) -> Int? {
            let n = Array(needle)
            var j = from
            while j + n.count <= c.count {
                if c[j] == "\\" && n.first != "\\" { j += 2; continue }   // skip escapes like \$
                if Array(c[j..<j + n.count]) == n { return j }
                j += 1
            }
            return nil
        }
        func emit(_ body: ArraySlice<Character>) {
            out += "\u{E000}\(spans.count)\u{E001}"
            spans.append(render(String(body)))
        }
        while i < c.count {
            let ch = c[i]
            if ch == "`" {                                           // inline code: copy verbatim
                var n = 0
                while i + n < c.count && c[i + n] == "`" { n += 1 }
                let fence = String(repeating: "`", count: n)
                if let end = find(fence, from: i + n) {
                    out += String(c[i..<end + n]); i = end + n
                } else { out += fence; i += n }
                continue
            }
            if ch == "\\", i + 1 < c.count {
                let nx = c[i + 1]
                if nx == "(" || nx == "[", let end = find(nx == "(" ? "\\)" : "\\]", from: i + 2) {
                    emit(c[(i + 2)..<end]); i = end + 2; continue
                }
                out.append(ch); out.append(nx); i += 2; continue      // keep other escapes for Markdown
            }
            if ch == "$" {
                if i + 1 < c.count && c[i + 1] == "$" {
                    if let end = find("$$", from: i + 2), end > i + 2 { emit(c[(i + 2)..<end]); i = end + 2; continue }
                    out += "$$"; i += 2; continue
                }
                // `$x$`: non-empty, no space just inside the delimiters, not followed by a digit (prices).
                if i + 1 < c.count, !c[i + 1].isWhitespace, let end = find("$", from: i + 1), end > i + 1,
                   !c[end - 1].isWhitespace, !(end + 1 < c.count && c[end + 1].isNumber),
                   !c[(i + 1)..<end].contains("\n") {
                    emit(c[(i + 1)..<end]); i = end + 1; continue
                }
            }
            out.append(ch); i += 1
        }
        return (out, spans)
    }

    /// Replace placeholders produced by `extractInlineMath` with the rendered spans.
    static func substitute(_ a: AttributedString, _ spans: [AttributedString]) -> AttributedString {
        guard !spans.isEmpty else { return a }
        var a = a
        var searchFrom = a.startIndex
        while let open = a[searchFrom...].range(of: "\u{E000}"),
              let close = a[open.upperBound...].range(of: "\u{E001}") {
            let idx = Int(String(a[open.upperBound..<close.lowerBound].characters)) ?? -1
            guard spans.indices.contains(idx) else { searchFrom = close.upperBound; continue }
            let start = a.characters.distance(from: a.startIndex, to: open.lowerBound)
            a.replaceSubrange(open.lowerBound..<close.upperBound, with: spans[idx])
            searchFrom = a.characters.index(a.startIndex, offsetBy: start + spans[idx].characters.count)
        }
        return a
    }

    /// Display-math fence at the start of a (trimmed) line: returns (opener, closer).
    static func displayFence(_ t: String) -> (String, String)? {
        if t.hasPrefix("\\[") { return ("\\[", "\\]") }
        if t.hasPrefix("$$") { return ("$$", "$$") }
        if t.hasPrefix("\\begin{"), let r = t.range(of: "}") {
            let env = String(t[t.index(t.startIndex, offsetBy: 7)..<r.lowerBound])
            return (String(t[..<r.upperBound]), "\\end{\(env)}")
        }
        return nil
    }

    // MARK: Symbol tables

    static let symbols: [String: String] = [
        // Greek
        "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ϵ", "varepsilon": "ε", "zeta": "ζ",
        "eta": "η", "theta": "θ", "vartheta": "ϑ", "iota": "ι", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
        "xi": "ξ", "pi": "π", "varpi": "ϖ", "rho": "ρ", "varrho": "ϱ", "sigma": "σ", "varsigma": "ς", "tau": "τ",
        "upsilon": "υ", "phi": "ϕ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
        "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ", "Pi": "Π", "Sigma": "Σ",
        "Upsilon": "Υ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
        // relations
        "approx": "≈", "sim": "∼", "simeq": "≃", "cong": "≅", "equiv": "≡", "neq": "≠", "ne": "≠",
        "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ll": "≪", "gg": "≫", "propto": "∝",
        "in": "∈", "notin": "∉", "ni": "∋", "subset": "⊂", "subseteq": "⊆", "supset": "⊃", "supseteq": "⊇",
        "perp": "⊥", "parallel": "∥", "mid": "|",
        // operators
        "times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓", "ast": "∗", "star": "⋆", "circ": "∘",
        "bullet": "•", "oplus": "⊕", "otimes": "⊗", "cup": "∪", "cap": "∩", "setminus": "∖", "wedge": "∧",
        "land": "∧", "vee": "∨", "lor": "∨", "neg": "¬", "lnot": "¬", "dagger": "†",
        "sum": "∑", "prod": "∏", "coprod": "∐", "int": "∫", "iint": "∬", "oint": "∮",
        "bigcup": "⋃", "bigcap": "⋂", "bigoplus": "⨁",
        // arrows
        "to": "→", "rightarrow": "→", "leftarrow": "←", "gets": "←", "leftrightarrow": "↔", "Rightarrow": "⇒",
        "Leftarrow": "⇐", "Leftrightarrow": "⇔", "iff": "⇔", "implies": "⟹", "impliedby": "⟸", "mapsto": "↦",
        "longrightarrow": "⟶", "longleftarrow": "⟵", "uparrow": "↑", "downarrow": "↓",
        // misc
        "infty": "∞", "partial": "∂", "nabla": "∇", "forall": "∀", "exists": "∃", "nexists": "∄",
        "emptyset": "∅", "varnothing": "∅", "hbar": "ℏ", "ell": "ℓ", "Re": "ℜ", "Im": "ℑ", "aleph": "ℵ",
        "prime": "′", "angle": "∠", "degree": "°", "therefore": "∴", "because": "∵", "top": "⊤", "bot": "⊥",
        "ldots": "…", "dots": "…", "cdots": "⋯", "vdots": "⋮", "ddots": "⋱", "triangle": "△", "square": "□",
        "checkmark": "✓", "langle": "⟨", "rangle": "⟩", "lceil": "⌈", "rceil": "⌉", "lfloor": "⌊",
        "rfloor": "⌋", "lvert": "|", "rvert": "|", "vert": "|", "lVert": "‖", "rVert": "‖", "Vert": "‖",
        "lbrace": "{", "rbrace": "}", "backslash": "\\", "colon": ":", "quad": "\u{2003}", "qquad": "\u{2003}\u{2003}",
    ]
    static let functions: Set<String> = [
        "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
        "log", "ln", "lg", "exp", "lim", "liminf", "limsup", "max", "min", "sup", "inf", "arg", "argmax",
        "argmin", "det", "dim", "deg", "gcd", "ker", "Pr", "mod", "bmod",
    ]
    static let ignored: Set<String> = [
        "left", "right", "middle", "big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr", "biggl",
        "biggr", "displaystyle", "textstyle", "scriptstyle", "limits", "nolimits", "nonumber", "notag",
    ]
    static let textCommands: Set<String> = [
        "text", "textrm", "textnormal", "textup", "mbox", "mathrm", "operatorname", "textsf", "mathsf",
        "texttt", "mathtt", "textit", "mathit", "emph", "textbf", "mathbf", "boldsymbol", "bm",
    ]
    static let accents: [String: Character] = [
        "hat": "\u{0302}", "widehat": "\u{0302}", "bar": "\u{0304}", "overline": "\u{0305}", "vec": "\u{20D7}",
        "dot": "\u{0307}", "ddot": "\u{0308}", "tilde": "\u{0303}", "widetilde": "\u{0303}", "check": "\u{030C}",
        "acute": "\u{0301}", "grave": "\u{0300}", "breve": "\u{0306}", "underline": "\u{0332}",
    ]
    static let blackboard: [Character: String] = [
        "R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ", "P": "ℙ", "E": "𝔼", "H": "ℍ", "1": "𝟙",
    ]
}

// MARK: - Tiny recursive-descent TeX parser

struct TeXParser {
    /// A formula with deeper groups is shown as its source. A reply that repeats `\frac{` forever would otherwise overflow
    /// the stack.
    static let maxNesting = 64

    let c: [Character]
    var i = 0
    private var nesting = 0
    private(set) var isTooDeep = false
    init(_ c: [Character]) { self.c = c }

    private mutating func giveUp() -> AttributedString {
        isTooDeep = true
        i = c.count
        return AttributedString()
    }

    func atom(_ s: String, _ st: MathStyle, italic: Bool = false) -> AttributedString {
        var a = AttributedString(s)
        var st = st
        st.italic = st.italic || italic
        a[MathStyleAttribute.self] = st
        return a
    }

    /// Parse until end of input (or the matching `}` when `untilBrace`).
    mutating func sequence(_ st: MathStyle, untilBrace: Bool) -> AttributedString {
        guard nesting < Self.maxNesting else { return giveUp() }
        nesting += 1
        defer { nesting -= 1 }
        var out = AttributedString()
        var pendingSpace = false
        while i < c.count {
            let ch = c[i]
            if ch == "}" { i += 1; if untilBrace { return out }; continue }
            if ch.isWhitespace || ch == "~" {
                // TeX ignores math spaces; at most one is kept so "a + b" stays readable. `~` is a hard space.
                i += 1
                if ch == "~" { out += atom(" ", st) } else if !out.characters.isEmpty { pendingSpace = true }
                continue
            }
            if pendingSpace {
                pendingSpace = false
                let prev = out.characters.last.map { "([{⟨⌊⌈".contains($0) } ?? true
                let next = ")]},;".contains(ch) || (ch == "\\" && c[(i + 1)...].starts(with: Array("right")))
                if !prev && !next { out += atom(" ", st) }
            }
            if ch == "^" || ch == "_" {
                i += 1
                var s = st
                s.depth += 1
                s.offset += (ch == "^" ? 0.38 : -0.22) * st.scale
                out += argument(s)
                continue
            }
            out += token(st)
        }
        return out
    }

    /// One `{group}`, command, or single character.
    mutating func argument(_ st: MathStyle) -> AttributedString {
        while i < c.count, c[i].isWhitespace { i += 1 }
        guard i < c.count else { return AttributedString() }
        if c[i] == "{" { i += 1; return sequence(st, untilBrace: true) }
        return token(st)
    }

    mutating func token(_ st: MathStyle) -> AttributedString {
        let ch = c[i]
        if ch == "{" { i += 1; return sequence(st, untilBrace: true) }
        if ch == "\\" { return command(st) }
        i += 1
        switch ch {
        case "-": return atom("−", st)
        case "'": return atom("′", st)
        case "&": return AttributedString()                         // alignment tab
        case "*": return atom("∗", st)
        default: return atom(String(ch), st, italic: ch.isASCII && ch.isLetter)
        }
    }

    /// Raw `{...}` contents (for \text and friends), unescaping the usual specials.
    mutating func rawGroup() -> String {
        while i < c.count, c[i].isWhitespace { i += 1 }
        guard i < c.count else { return "" }
        guard c[i] == "{" else { i += 1; return String(c[i - 1]) }
        i += 1
        var depth = 1, s = ""
        while i < c.count {
            let ch = c[i]
            if ch == "\\", i + 1 < c.count { s.append(c[i + 1] == " " ? " " : c[i + 1]); i += 2; continue }
            if ch == "{" { depth += 1 } else if ch == "}" { depth -= 1; if depth == 0 { i += 1; break } }
            if ch != "{" && ch != "}" { s.append(ch == "~" ? " " : ch) }
            i += 1
        }
        return s
    }

    mutating func command(_ st: MathStyle) -> AttributedString {
        guard nesting < Self.maxNesting else { return giveUp() }
        nesting += 1
        defer { nesting -= 1 }
        i += 1                                                       // past the backslash
        guard i < c.count else { return atom("\\", st) }
        let ch = c[i]
        if !ch.isLetter {
            i += 1
            switch ch {
            case ",", ":", ">": return atom("\u{2009}", st)
            case ";": return atom("\u{2005}", st)
            case "!": return AttributedString()
            case " ": return atom(" ", st)
            case "\\": return atom("\n", st)
            case "|": return atom("‖", st)
            default: return atom(String(ch), st)                    // \{ \} \% \$ \& \_ \#
            }
        }
        var name = ""
        while i < c.count, c[i].isLetter { name.append(c[i]); i += 1 }
        if name == "mathbb" || name == "mathbbm" {
            return atom(rawGroup().map { MathRenderer.blackboard[$0] ?? String($0) }.joined(), st)
        }
        if let s = MathRenderer.symbols[name] { return atom(s, st) }
        if MathRenderer.functions.contains(name) { return atom(name, st) }
        if MathRenderer.ignored.contains(name) {
            while i < c.count, c[i].isWhitespace { i += 1 }
            if i < c.count, c[i] == "." { i += 1 }                  // \left. / \right.
            return AttributedString()
        }
        if MathRenderer.textCommands.contains(name) {
            var s = st
            s.italic = ["textit", "mathit", "emph"].contains(name)
            s.bold = ["textbf", "mathbf", "boldsymbol", "bm"].contains(name)
            if name == "boldsymbol" || name == "bm" { return argument(s) }
            return atom(rawGroup(), s)
        }
        if let mark = MathRenderer.accents[name] {
            let arg = argument(st)
            var out = AttributedString()
            for run in arg.runs {
                let text = String(arg[run.range].characters).map { $0.isWhitespace ? String($0) : String($0) + String(mark) }.joined()
                var piece = AttributedString(text)
                piece[MathStyleAttribute.self] = run[MathStyleAttribute.self]
                out += piece
            }
            return out
        }
        switch name {
        case "frac", "dfrac", "tfrac", "cfrac":
            let num = argument(st), den = argument(st)
            return wrap(num, st) + atom("/", st) + wrap(den, st)
        case "binom":
            let n = argument(st), k = argument(st)
            return atom("(", st) + n + atom(" choose ", st) + k + atom(")", st)
        case "sqrt":
            var index: AttributedString?
            if i < c.count, c[i] == "[" {
                i += 1
                var s = st
                s.depth += 1; s.offset += 0.38 * st.scale
                var idx = AttributedString()
                while i < c.count, c[i] != "]" { idx += token(s) }
                i += 1
                index = idx
            }
            let arg = argument(st)
            return (index ?? AttributedString()) + atom("√", st) + wrap(arg, st)
        case "begin", "end":
            _ = rawGroup(); return AttributedString()
        case "not":
            return argument(st) + atom("\u{0338}", st)
        case "mathcal", "mathscr", "mathfrak", "mathbin", "mathrel", "mathop", "mathord", "overbrace",
             "underbrace", "boxed", "pmod":
            return argument(st)
        default:
            return atom(name, st)                                     // unknown: show the bare name
        }
    }

    /// Parenthesise compound fraction / root operands: `(a+b)/2`, but `bytes/B`.
    func wrap(_ a: AttributedString, _ st: MathStyle) -> AttributedString {
        let s = String(a.characters)
        if s.count <= 1 || s.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "." }) { return a }
        if s.first == "(" && s.last == ")" { return a }
        return atom("(", st) + a + atom(")", st)
    }
}
