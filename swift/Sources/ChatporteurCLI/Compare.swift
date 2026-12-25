import Accelerate
import ChatporteurCore
import CryptoKit
import Foundation

// How far a checkpoint or an engine build drifts from a reference.
//
// Two Nanos don't fit in memory together, so `record` saves the reference's predictions for a fixed set of token
// sequences and `compare` runs another checkpoint or build over the same tokens. Both stop after `--minutes`, keep
// every finished document, and continue when they are run again.

// MARK: - Text set

/// One line of `benchmarks/compare_texts.jsonl`.
private struct TextItem: Decodable {
    let id, category: String
    /// Plain text, read from the start of a conversation.
    let text: String?
    /// A conversation in the model's chat format. Only tokens the model would write are scored.
    let messages: [ChatMessage]?
    let tools: String?
    let effort: String?
    /// A reply saved with its control tokens, appended to the rendered `messages`.
    let completion: String?
    /// Positions to score, as [start, end) pairs; a start below 0 or an end of 0 or less counts from the end. Default: all.
    let windows: [[Int]]?
}

struct ScoredSequence {
    let id, category: String
    let tokens: [Int]
    /// Position `p` is the prediction of `tokens[p + 1]` after reading `tokens[0...p]`.
    let positions: [Int]
}

/// Positions whose next token the model would write itself: everything after `[/INST]` or `[/TOOL_RESULTS]`, up to and
/// including `</s>`.
/// `interrupt` holds the tokens that start someone else's text; a second tool result can follow the first directly.
func replyPositions(_ tokens: [Int], open: Set<Int>, close: Int, interrupt: Set<Int>) -> [Int] {
    var out: [Int] = []
    var inReply = false
    for p in 0..<max(0, tokens.count - 1) {
        if open.contains(tokens[p]) { inReply = true } else if tokens[p] == close || interrupt.contains(tokens[p]) { inReply = false }
        if inReply && !interrupt.contains(tokens[p + 1]) { out.append(p) }
    }
    return out
}

private func loadTexts(_ data: Data, tokenizer: TekkenTokenizer) throws -> [ScoredSequence] {
    func id(_ s: String) -> Int {
        guard let t = tokenizer.tokenId(s) else { fail("the tokenizer has no \(s)") }
        return t
    }
    let open: Set = [id("[/INST]"), id("[/TOOL_RESULTS]")]
    let interrupt: Set = [id("[INST]"), id("[TOOL_RESULTS]"), id("[AVAILABLE_TOOLS]")]
    return try data.split(separator: 10).map { line in
        let item = try JSONDecoder().decode(TextItem.self, from: Data(line))
        let tokens: [Int], candidates: [Int]
        if let text = item.text {
            tokens = [tokenizer.bosTokenId] + tokenizer.encodeText(text)
            candidates = Array(0..<max(0, tokens.count - 1))
        } else if let messages = item.messages {
            guard let effort = ReasoningEffort(rawValue: item.effort ?? "high") else { fail("unknown effort in \(item.id)") }
            tokens = tokenizer.encodeChat(messages, reasoningEffort: effort, toolsJSON: item.tools)
                + (item.completion.map { tokenizer.encode($0) } ?? [])
            candidates = replyPositions(tokens, open: open, close: tokenizer.eosTokenId, interrupt: interrupt)
        } else {
            fail("\(item.id) has neither text nor messages")
        }
        let n = tokens.count
        let windows = item.windows?.map { w in (w[0] < 0 ? n + w[0] : w[0])..<(w[1] <= 0 ? n + w[1] : w[1]) }
        let positions = windows.map { w in candidates.filter { p in w.contains { $0.contains(p) } } } ?? candidates
        guard !positions.isEmpty else { fail("\(item.id) has no positions to score (\(tokens.count) tokens)") }
        return ScoredSequence(id: item.id, category: item.category, tokens: tokens, positions: positions)
    }
}

// MARK: - KL

/// One reference prediction: the `k` most likely tokens, and the probability left for all the others together.
struct ReferenceRow {
    var ids: [Int32]
    var logProbs: [Float]
    var restMass: Float
    var targetLogProb: Float
    var entropy: Float
}

/// Log-probabilities of one position. Rounded to Float once, the same way for both sides, so equal logits give a KL of
/// exactly zero.
struct LogSoftmax {
    let logProbs: [Float]
    private let probs: [Double]

    init(_ logits: [Float]) {
        var x = [Double](repeating: 0, count: logits.count)
        vDSP_vspdp(logits, 1, &x, 1, vDSP_Length(x.count))
        var top = 0.0
        vDSP_maxvD(x, 1, &top, vDSP_Length(x.count))
        var shift = -top
        vDSP_vsaddD(x, 1, &shift, &x, 1, vDSP_Length(x.count))
        var p = [Double](repeating: 0, count: x.count), n = Int32(x.count), sum = 0.0
        vvexp(&p, x, &n)
        vDSP_sveD(p, 1, &sum, vDSP_Length(p.count))
        var logZ = -log(sum), scale = 1 / sum
        vDSP_vsaddD(x, 1, &logZ, &x, 1, vDSP_Length(x.count))
        vDSP_vsmulD(p, 1, &scale, &p, 1, vDSP_Length(p.count))
        var f = [Float](repeating: 0, count: x.count)
        vDSP_vdpsp(x, 1, &f, 1, vDSP_Length(x.count))
        logProbs = f
        probs = p
    }

    var argmax: Int {
        var v: Float = 0, i: vDSP_Length = 0
        vDSP_maxvi(logProbs, 1, &v, &i, vDSP_Length(logProbs.count))
        return Int(i)
    }

    var entropy: Double {
        var s = 0.0
        for i in probs.indices where probs[i] > 0 { s -= probs[i] * Double(logProbs[i]) }
        return s
    }

    /// Probability outside `ids`, summed directly: `1 - top` would lose a small remainder to rounding.
    func rest(excluding ids: [Int32]) -> Float {
        var p = probs, s = 0.0
        for i in ids { p[Int(i)] = 0 }
        vDSP_sveD(p, 1, &s, vDSP_Length(p.count))
        return Float(s)
    }

    /// The `k` most likely tokens, most likely first; ties go to the lower id.
    func top(_ k: Int) -> [Int32] {
        let k = min(k, logProbs.count)
        // Min-heap of the best k so far, ordered by (probability, lower id wins).
        var heap: [Int32] = []
        heap.reserveCapacity(k)
        return logProbs.withUnsafeBufferPointer { v in
            func worse(_ a: Int32, _ b: Int32) -> Bool {
                let x = v[Int(a)], y = v[Int(b)]
                return x < y || (x == y && a > b)
            }
            func siftDown(_ start: Int) {
                var i = start
                while true {
                    var m = i
                    for c in [2 * i + 1, 2 * i + 2] where c < heap.count && worse(heap[c], heap[m]) { m = c }
                    if m == i { return }
                    heap.swapAt(i, m)
                    i = m
                }
            }
            for i in 0..<Int32(k) { heap.append(i) }
            for i in stride(from: k / 2, through: 0, by: -1) { siftDown(i) }
            for i in Int32(k)..<Int32(v.count) where worse(heap[0], i) {
                heap[0] = i
                siftDown(0)
            }
            return heap.sorted { worse($1, $0) }
        }
    }

    func row(top k: Int, target: Int) -> ReferenceRow {
        let ids = top(k)
        return ReferenceRow(ids: ids, logProbs: ids.map { logProbs[Int($0)] }, restMass: rest(excluding: ids),
                            targetLogProb: logProbs[target], entropy: Float(entropy))
    }
}

/// KL(reference || candidate) with every token outside the reference's top k treated as one outcome. Merging outcomes
/// can only lower a KL, so this never exceeds the exact value.
func mergedKL(_ ref: ReferenceRow, _ cand: LogSoftmax) -> Double {
    var kl = 0.0
    for (i, id) in ref.ids.enumerated() {
        let lp = Double(ref.logProbs[i])
        kl += exp(lp) * (lp - Double(cand.logProbs[Int(id)]))
    }
    if ref.restMass > 0 {
        let q = max(Double(cand.rest(excluding: ref.ids)), .leastNormalMagnitude)
        kl += Double(ref.restMass) * (log(Double(ref.restMass)) - log(q))
    }
    return kl
}

func exactKL(_ ref: [Float], _ cand: [Float]) -> Double {
    var kl = 0.0
    for i in ref.indices {
        let lp = Double(ref[i])
        let p = exp(lp)
        if p > 0 { kl += p * (lp - Double(cand[i])) }
    }
    return kl
}

// MARK: - Statistics

/// One scored position of the comparison. NLL is in nats.
struct ComparedRow: Codable {
    let position: Int
    let kl, refNLL, candNLL, entropy: Double
    let agree: Bool
    /// Exact KL, where the reference kept the whole distribution.
    var exact: Double?
}

struct ComparedDocument: Codable {
    let id, category: String
    let length: Int
    var rows: [ComparedRow]
}

struct Summary: Codable {
    var kl = 0.0, p50 = 0.0, p90 = 0.0, p99 = 0.0
    var refPPL = 0.0, candPPL = 0.0, pplRatio = 0.0, top1 = 0.0
    static var fields: [WritableKeyPath<Summary, Double>] {
        [\.kl, \.p50, \.p90, \.p99, \.refPPL, \.candPPL, \.pplRatio, \.top1]
    }
}

struct Estimate: Codable {
    let documents, tokens: Int
    let value: Summary
    /// 95% interval over documents; nil when there are fewer than two.
    let low, high: Summary?
}

/// Each token counts once; intervals resample whole documents, because tokens of one document are not independent.
/// Documents are drawn within their category. Drawing `n - 1` of `n` and weighting by `n / (n - 1)` keeps the variance
/// unbiased with few documents (Rao and Wu, 1988).
func estimate(_ docs: [ComparedDocument], replicates: Int = 2_000, seed: UInt64 = 1) -> Estimate {
    let docs = docs.filter { !$0.rows.isEmpty }
    let tokens = docs.reduce(0) { $0 + $1.rows.count }
    let sums = docs.map { d in
        (n: Double(d.rows.count), kl: d.rows.reduce(0) { $0 + $1.kl }, ref: d.rows.reduce(0) { $0 + $1.refNLL },
         cand: d.rows.reduce(0) { $0 + $1.candNLL }, agree: Double(d.rows.filter(\.agree).count))
    }
    let sorted = docs.enumerated().flatMap { i, d in d.rows.map { (kl: $0.kl, doc: i) } }.sorted { $0.kl < $1.kl }

    func summary(_ w: [Double]) -> Summary {
        var n = 0.0, kl = 0.0, ref = 0.0, cand = 0.0, agree = 0.0
        for (i, s) in sums.enumerated() {
            n += w[i] * s.n; kl += w[i] * s.kl; ref += w[i] * s.ref; cand += w[i] * s.cand; agree += w[i] * s.agree
        }
        var out = Summary()
        out.kl = kl / n
        out.refPPL = exp(ref / n); out.candPPL = exp(cand / n); out.pplRatio = exp((cand - ref) / n)
        out.top1 = agree / n
        // Smallest KL with at least this share of the tokens at or below it.
        let goals: [(Double, WritableKeyPath<Summary, Double>)] = [(0.5, \.p50), (0.9, \.p90), (0.99, \.p99)]
        var seen = 0.0, g = 0
        for r in sorted where w[r.doc] > 0 {
            seen += w[r.doc]
            while g < goals.count && seen >= goals[g].0 * n * (1 - 1e-12) { out[keyPath: goals[g].1] = r.kl; g += 1 }
            if g == goals.count { break }
        }
        return out
    }

    let value = docs.isEmpty ? Summary() : summary([Double](repeating: 1, count: docs.count))
    let strata = Dictionary(grouping: docs.indices, by: { docs[$0].category }).sorted { $0.key < $1.key }.map(\.value)
    guard strata.contains(where: { $0.count > 1 }) else {
        return Estimate(documents: docs.count, tokens: tokens, value: value, low: nil, high: nil)
    }
    var rng = SplitMix64(seed: seed)
    let draws = (0..<replicates).map { _ in
        var w = [Double](repeating: 0, count: docs.count)
        for s in strata {
            // A category with one document can't show how documents vary; it stays as it is.
            if s.count == 1 { w[s[0]] = 1; continue }
            for _ in 1..<s.count { w[s[Int(rng.next() % UInt64(s.count))]] += Double(s.count) / Double(s.count - 1) }
        }
        return summary(w)
    }
    var low = Summary(), high = Summary()
    for f in Summary.fields {
        let v = draws.map { $0[keyPath: f] }.sorted()
        low[keyPath: f] = v[Int(0.025 * Double(v.count))]
        high[keyPath: f] = v[min(v.count - 1, Int(0.975 * Double(v.count)))]
    }
    return Estimate(documents: docs.count, tokens: tokens, value: value, low: low, high: high)
}

private let positionBins: [(name: String, range: Range<Int>)] = [
    ("0-255", 0..<256), ("256-1023", 256..<1024), ("1024-2047", 1024..<2048), ("2048-4095", 2048..<4096),
    ("4096+", 4096..<Int.max),
]

private struct Report: Codable {
    var runs: [String: String]
    var groups: [String: Estimate] = [:]
    var exactSample: [String: Double] = [:]
}

private func report(_ docs: [ComparedDocument], reference: Manifest, candidate: Manifest, to directory: URL) throws {
    var out = Report(runs: ["reference": reference.summary, "candidate": candidate.summary, "texts": reference.textsHash])
    func f(_ v: Double) -> String { v == 0 ? "0" : String(format: abs(v) < 0.001 ? "%.1e" : "%.4f", v) }
    func range(_ e: Estimate, _ k: KeyPath<Summary, Double>, _ show: (Double) -> String) -> String {
        guard let l = e.low, let h = e.high else { return show(e.value[keyPath: k]) }
        return "\(show(e.value[keyPath: k])) [\(show(l[keyPath: k])), \(show(h[keyPath: k]))]"
    }
    func table(_ title: String, _ rows: [(String, [ComparedDocument])]) {
        print("\n" + pad(title, 24) + pad("docs", 6) + pad("tokens", 8) + pad("mean KL (nats)", 29) + pad("top-1 %", 23)
              + pad("ppl ref", 9) + pad("ppl cand", 10) + "ppl ratio")
        for (name, d) in rows where d.contains(where: { !$0.rows.isEmpty }) {
            let e = estimate(d)
            out.groups[title + "/" + name] = e
            print(pad(name, 24) + pad("\(e.documents)", 6) + pad("\(e.tokens)", 8) + pad(range(e, \.kl, f), 29)
                  + pad(range(e, \.top1) { String(format: "%.1f", 100 * $0) }, 23)
                  + pad(String(format: "%.3f", e.value.refPPL), 9) + pad(String(format: "%.3f", e.value.candPPL), 10)
                  + range(e, \.pplRatio) { String(format: "%.4f", $0) })
        }
    }
    func within(_ d: [ComparedDocument], _ r: Range<Int>) -> [ComparedDocument] {
        d.map { var c = $0; c.rows.removeAll { !r.contains($0.position) }; return c }
    }
    print("reference: \(reference.summary)\ncandidate: \(candidate.summary)")
    let categories = Set(docs.map(\.category)).sorted()
    table("overall", [("all", docs)])
    let all = out.groups["overall/all"]!
    print("KL percentiles over tokens: p50 \(range(all, \.p50, f)), p90 \(range(all, \.p90, f)), p99 \(range(all, \.p99, f))")
    print("perplexity: reference \(range(all, \.refPPL) { String(format: "%.3f", $0) }), "
          + "candidate \(range(all, \.candPPL) { String(format: "%.3f", $0) })")
    table("category", categories.map { c in (c, docs.filter { $0.category == c }) })
    print("KL percentiles by category (p50 / p90 / p99): " + categories.map { c in
        let v = out.groups["category/" + c]!.value
        return "\(c) \(f(v.p50)) / \(f(v.p90)) / \(f(v.p99))"
    }.joined(separator: ", "))
    table("position", positionBins.map { b in (b.name, within(docs, b.range)) })
    // Position and category are mixed up in the table above. These documents are scored both early and late.
    let both = docs.filter { d in [1_024..<2_048, 4_096..<Int.max].allSatisfy { r in d.rows.contains { r.contains($0.position) } } }
    table("position, same docs", positionBins.map { b in (b.name, within(both, b.range)) })
    print("\nIntervals are 95%, from 2,000 resamples of whole documents within each category. With about ten documents "
          + "they are\nsomewhat too narrow.")

    let exact = docs.flatMap(\.rows).filter { $0.exact != nil }
    if !exact.isEmpty {
        let n = Double(exact.count)
        let full = exact.reduce(0) { $0 + $1.exact! } / n, merged = exact.reduce(0) { $0 + $1.kl } / n
        let worst = exact.map { $0.exact! - $0.kl }.max()!
        out.exactSample = ["positions": n, "exact": full, "merged": merged, "largestGap": worst]
        print("""
        Approximation: KL is computed over the reference's \(reference.topK) most likely tokens plus one entry for all the others,
        which can only make it smaller. On \(exact.count) positions with the full distribution: \(f(merged)) against \(f(full)) exact \
        (\(String(format: "%.2f%%", full > 0 ? 100 * (merged - full) / full : 0))), largest gap at one position \(f(worst)).
        """)
    }
    let enc = JSONEncoder()
    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    try enc.encode(out).write(to: directory.appendingPathComponent("report.json"), options: .atomic)
}

// MARK: - Files

/// What produced a folder of results. A run only continues a folder made with the same settings.
private struct Manifest: Codable, Equatable {
    var version = 1
    let checkpoint, checkpointHash, build, settings, textsHash: String
    let topK, documents: Int
    var referenceHash: String?
    var summary: String { "\(checkpoint) (\(checkpointHash.prefix(8))), build \(build.prefix(8)), \(settings)" }
}

private func hex<D: Sequence>(_ d: D) -> String where D.Element == UInt8 { d.map { String(format: "%02x", $0) }.joined() }

/// Names and sizes of the weight files plus the small metadata files. Doesn't read the weights.
private func checkpointHash(_ directory: String) throws -> String {
    var h = SHA256()
    let fm = FileManager.default
    for sub in ["", "packed_experts"] {
        let dir = (directory as NSString).appendingPathComponent(sub)
        for name in ((try? fm.contentsOfDirectory(atPath: dir)) ?? []).sorted() {
            let path = (dir as NSString).appendingPathComponent(name)
            guard let size = try fm.attributesOfItem(atPath: path)[.size] as? Int else { continue }
            if name.hasSuffix(".json") && size < 64 << 20 {
                h.update(data: Data(name.utf8) + (try Data(contentsOf: URL(fileURLWithPath: path))))
            } else if name.hasSuffix(".safetensors") || name.hasSuffix(".bin") {
                h.update(data: Data("\(name) \(size)".utf8))
            }
        }
    }
    return hex(h.finalize())
}

private func open(_ manifest: Manifest, in directory: URL) throws {
    let url = directory.appendingPathComponent("manifest.json")
    if let data = try? Data(contentsOf: url) {
        let old = try JSONDecoder().decode(Manifest.self, from: data)
        guard old == manifest else {
            fail("\(directory.path) was made with other settings or another build. Use a new --out folder.\n"
                 + "  there: \(old.summary)\n  now:   \(manifest.summary)")
        }
        return
    }
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    let enc = JSONEncoder()
    enc.outputFormatting = [.prettyPrinted, .sortedKeys]
    try enc.encode(manifest).write(to: url, options: .atomic)
}

/// `<id>.ref`: header length, JSON header, then fixed-size records in position order, then the full log-probabilities
/// of `exact` positions.
private struct ReferenceFile {
    struct Header: Codable {
        let id, category: String
        let tokens, positions, exact: [Int]
        let topK, vocab: Int
    }
    let header: Header
    var rows: [ReferenceRow]
    var full: [[Float]]

    func data() throws -> Data {
        let head = try JSONEncoder().encode(header)
        var out = Data()
        withUnsafeBytes(of: UInt64(head.count).littleEndian) { out.append(contentsOf: $0) }
        out.append(head)
        for r in rows {
            r.ids.withUnsafeBytes { out.append(contentsOf: $0) }
            r.logProbs.withUnsafeBytes { out.append(contentsOf: $0) }
            [r.restMass, r.targetLogProb, r.entropy].withUnsafeBytes { out.append(contentsOf: $0) }
        }
        for f in full { f.withUnsafeBytes { out.append(contentsOf: $0) } }
        return out
    }

    static func header(_ url: URL) throws -> Header {
        let f = try FileHandle(forReadingFrom: url)
        defer { try? f.close() }
        guard let n = try f.read(upToCount: 8), n.count == 8 else { fail("\(url.lastPathComponent) is cut short") }
        let count = n.enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
        return try JSONDecoder().decode(Header.self, from: try f.read(upToCount: count) ?? Data())
    }

    init(header: Header, rows: [ReferenceRow], full: [[Float]]) { self.header = header; self.rows = rows; self.full = full }

    init(_ data: Data) throws {
        var at = data.startIndex
        func take(_ n: Int) -> Data {
            guard at + n <= data.endIndex else { fail("a reference file is cut short") }
            defer { at += n }
            return data[at..<(at + n)]
        }
        func array<T>(_ n: Int, _ zero: T) -> [T] {
            var a = [T](repeating: zero, count: n)
            _ = a.withUnsafeMutableBytes { take($0.count).copyBytes(to: $0) }
            return a
        }
        let n = array(1, UInt64(0))[0]
        let h = try JSONDecoder().decode(Header.self, from: take(Int(n)))
        header = h
        rows = h.positions.map { _ in
            let ids = array(h.topK, Int32(0)), lp = array(h.topK, Float(0)), tail = array(3, Float(0))
            return ReferenceRow(ids: ids, logProbs: lp, restMass: tail[0], targetLogProb: tail[1], entropy: tail[2])
        }
        full = h.exact.map { _ in array(h.vocab, Float(0)) }
    }
}

// MARK: - Running the engine

/// The options in `o` that change predictions, as far as they differ from the defaults. Results made with different ones
/// must not end up in one folder.
func approximations(_ o: GenerationOptions, ramBudgetGB: Double?) -> [String] {
    let normal = GenerationOptions()
    var out: [String] = []
    if o.fastHalfMath { out.append("--half-math") }
    if !o.fastMoEKernel { out.append("--no-fast-moe") }
    func add<T: Equatable>(_ flag: String, _ option: KeyPath<GenerationOptions, T>) {
        if o[keyPath: option] != normal[keyPath: option] { out.append("\(flag) \(o[keyPath: option])") }
    }
    add("--router-top-p", \.routerTopP)
    add("--router-min-k", \.routerMinK)
    add("--router-max-k", \.routerMaxK)
    add("--prompt-expert-floor", \.promptExpertFloor)
    add("--cache-bias", \.expertCacheBias)
    add("--cache-exact-j", \.expertCacheExactTopJ)
    add("--block-bias", \.expertBlockBias)
    add("--block-exact-j", \.expertBlockExactJ)
    add("--shadow-shared", \.denseShadowSharedBits)
    add("--shadow-gdp", \.denseShadowGDPBits)
    // These prefer experts that are in memory, and the budget decides how many are.
    if let ramBudgetGB, o.expertCacheBias != 0 || o.promptExpertFloor > 0 { out.append("--ram-budget \(ramBudgetGB)") }
    return out
}

private struct Scorer {
    /// Full logits held in memory at once (1 MiB per position).
    static let block = 512

    let engine: MistralEngine
    let options: GenerationOptions
    let settings: String

    init(_ directory: String, _ args: [String]) throws {
        var eo = EngineOptions()
        eo.maxContext = 16_384
        if args.contains("--fp32-cache") { eo.fp8Cache = false }
        eo.loadMTP = false
        eo.sessionSlots = 0
        let promptRows = flagValue(args, "--prompt-rows").flatMap(Int.init) ?? eo.prefillChunkRows
        eo.prefillChunkRows = promptRows; eo.streamedPrefillChunkRows = promptRows
        eo.maxBatchRows = max(eo.maxBatchRows, promptRows)
        let packed = (directory as NSString).appendingPathComponent("packed_experts")
        if PackedExperts.hasPack(in: packed) {
            eo.packedExpertsDirectory = packed
            eo.ramBudgetGB = flagValue(args, "--ram-budget").flatMap(Double.init) ?? 32
            eo.earlyLayerBoost = 1.5
        }
        engine = try MistralEngine.load(modelDirectory: directory, options: eo)
        var o = modeOptions("opt", args, maxTokens: 1, effort: .low)
        o.usePrefixCache = false
        // `evalLogits` reads the scored positions in blocks of one row more than the draft depth, capped by the prompt
        // chunk. Read them like a prompt unless asked otherwise.
        let evalRows = flagValue(args, "--eval-rows").flatMap(Int.init) ?? promptRows
        o.mtpDepthOverride = max(1, evalRows) - 1
        options = o
        let extra = approximations(o, ramBudgetGB: eo.packedExpertsDirectory == nil ? nil : eo.ramBudgetGB)
            + [engine.usesFP8Cache ? "FP8 cache" : "FP32 cache"]
        settings = ([engine.streamedLayerCount > 0 ? "experts streamed" : "in memory",
                     "asked for \(promptRows) prompt rows and \(evalRows) scored rows"] + extra).joined(separator: ", ")
    }

    /// Index ranges of `positions` that are scored together, each spanning at most `block` tokens.
    static func blocks(_ positions: [Int]) -> [ClosedRange<Int>] {
        var out: [ClosedRange<Int>] = []
        var i = 0
        while i < positions.count {
            var j = i
            while j + 1 < positions.count && positions[j + 1] - positions[i] < block { j += 1 }
            out.append(i...j)
            i = j + 1
        }
        return out
    }

    /// Tokens the engine reads to score `positions`. `evalLogits` always starts from an empty context, so each block
    /// reads everything before it again.
    static func cost(_ positions: [Int]) -> Int { blocks(positions).reduce(0) { $0 + positions[$1.upperBound] + 1 } }

    /// Calls `body(index into positions, logits)` for each scored position.
    func run(_ tokens: [Int], _ positions: [Int], _ body: @Sendable (Int, [Float]) -> Void) throws {
        for b in Self.blocks(positions) {
            let first = positions[b.lowerBound], start = b.lowerBound
            let logits = try engine.evalLogits(tokens: Array(tokens[0...positions[b.upperBound]]), evalStart: first, options: options)
            DispatchQueue.concurrentPerform(iterations: b.count) { k in
                body(start + k, logits[positions[start + k] - first])
            }
        }
    }
}

/// Results written by several threads, each to its own index.
private final class Slots<T>: @unchecked Sendable {
    private var values: [T?]
    private let lock = NSLock()
    init(_ n: Int) { values = Array(repeating: nil, count: n) }
    subscript(i: Int) -> T? {
        get { lock.withLock { values[i] } }
        set { lock.withLock { values[i] = newValue } }
    }
    var all: [T] { lock.withLock { values.compactMap { $0 } } }
}

/// Runs `work` for the documents that have no file yet. Stops before one that would run past the time limit, judging by
/// the speed so far; at least one is always done. Returns how many are left.
private func resume(_ todo: [(id: String, cost: Int)], total: Int, minutes: Double, _ work: (String) throws -> Void) rethrows -> Int {
    let start = Date()
    var read = 0
    for (i, item) in todo.enumerated() {
        let elapsed = Date().timeIntervalSince(start)
        if read > 0 && elapsed * Double(read + item.cost) / Double(read) > minutes * 60 {
            let rest = todo[i...].reduce(0) { $0 + $1.cost }
            print(String(format: "stopped after %.1f minutes with %d documents left (about %.0f minutes); run the same command again",
                         elapsed / 60, todo.count - i, elapsed * Double(rest) / Double(read) / 60))
            return todo.count - i
        }
        let t = Date()
        try work(item.id)
        read += item.cost
        let s = Date().timeIntervalSince(t)
        print(String(format: "%3d/%d  %@  %d tokens read in %.1f s (%.0f/s)", total - todo.count + i + 1, total,
                     pad(item.id, 22), item.cost, s, Double(item.cost) / s))
    }
    return 0
}

private func manifest(_ dir: String, scorer: Scorer, textsHash: String, topK: Int, documents: Int,
                      reference: String? = nil) throws -> Manifest {
    let exe = Bundle.main.executablePath ?? CommandLine.arguments[0]
    return Manifest(checkpoint: URL(fileURLWithPath: dir).lastPathComponent, checkpointHash: try checkpointHash(dir),
                    build: hex(SHA256.hash(data: try Data(contentsOf: URL(fileURLWithPath: exe)))),
                    settings: scorer.settings, textsHash: textsHash, topK: topK, documents: documents, referenceHash: reference)
}

private func record(_ dir: String, _ args: [String]) throws {
    guard let out = flagValue(args, "--out") else { fail("record needs --out DIR") }
    let texts = try Data(contentsOf: URL(fileURLWithPath: flagValue(args, "--texts") ?? "benchmarks/compare_texts.jsonl"))
    let k = flagValue(args, "--top-k").flatMap(Int.init) ?? 1_024
    let minutes = flagValue(args, "--minutes").flatMap(Double.init) ?? 12
    let outURL = URL(fileURLWithPath: out, isDirectory: true)
    let scorer = try Scorer(dir, args)
    guard let tokenizer = scorer.engine.tokenizer else { fail("the checkpoint has no tokenizer.json") }
    let vocab = scorer.engine.config.vocabSize
    guard k > 0 && k < vocab else { fail("--top-k must be between 1 and \(vocab - 1)") }
    let docs = try loadTexts(texts, tokenizer: tokenizer)
    let byID = Dictionary(uniqueKeysWithValues: docs.map { ($0.id, $0) })
    let m = try manifest(dir, scorer: scorer, textsHash: hex(SHA256.hash(data: texts)), topK: k, documents: docs.count)
    try open(m, in: outURL)
    print("recording \(m.summary)")
    func file(_ id: String) -> URL { outURL.appendingPathComponent(id + ".ref") }
    let todo = docs.filter { !FileManager.default.fileExists(atPath: file($0.id).path) }.map { (id: $0.id, cost: Scorer.cost($0.positions)) }
    _ = try resume(todo, total: docs.count, minutes: minutes) { id in
        let d = byID[id]!
        // Four evenly spaced positions keep the whole distribution, to measure what the top k leaves out.
        let exact = Set((0..<4).map { d.positions[(2 * $0 + 1) * d.positions.count / 8] })
        let rows = Slots<ReferenceRow>(d.positions.count), full = Slots<[Float]>(d.positions.count)
        try scorer.run(d.tokens, d.positions) { i, logits in
            let s = LogSoftmax(logits)
            rows[i] = s.row(top: k, target: d.tokens[d.positions[i] + 1])
            if exact.contains(d.positions[i]) { full[i] = s.logProbs }
        }
        let header = ReferenceFile.Header(id: d.id, category: d.category, tokens: d.tokens, positions: d.positions,
                                          exact: exact.sorted(), topK: k, vocab: vocab)
        try ReferenceFile(header: header, rows: rows.all, full: full.all).data().write(to: file(id), options: .atomic)
    }
}

private func compare(_ dir: String, _ args: [String]) throws {
    guard let ref = flagValue(args, "--ref"), let out = flagValue(args, "--out") else { fail("compare needs --ref DIR and --out DIR") }
    let refURL = URL(fileURLWithPath: ref, isDirectory: true), outURL = URL(fileURLWithPath: out, isDirectory: true)
    let minutes = flagValue(args, "--minutes").flatMap(Double.init) ?? 12
    let refManifest = try Data(contentsOf: refURL.appendingPathComponent("manifest.json"))
    let reference = try JSONDecoder().decode(Manifest.self, from: refManifest)
    let ids = try FileManager.default.contentsOfDirectory(atPath: ref).filter { $0.hasSuffix(".ref") }
        .map { String($0.dropLast(4)) }.sorted()
    guard ids.count == reference.documents else {
        fail("the reference has \(ids.count) of \(reference.documents) documents; run the same record command again to finish it")
    }
    let scorer = try Scorer(dir, args)
    let m = try manifest(dir, scorer: scorer, textsHash: reference.textsHash, topK: reference.topK,
                         documents: ids.count, reference: hex(SHA256.hash(data: refManifest)))
    try open(m, in: outURL)
    print("comparing \(m.summary)")
    func file(_ id: String) -> URL { outURL.appendingPathComponent(id + ".json") }
    let todo = try ids.filter { !FileManager.default.fileExists(atPath: file($0).path) }.map { id in
        (id: id, cost: Scorer.cost(try ReferenceFile.header(refURL.appendingPathComponent(id + ".ref")).positions))
    }
    let left = try resume(todo, total: ids.count, minutes: minutes) { id in
        let r = try ReferenceFile(try Data(contentsOf: refURL.appendingPathComponent(id + ".ref")))
        let h = r.header
        guard h.vocab == scorer.engine.config.vocabSize else { fail("the reference has another vocabulary size") }
        let rows = Slots<ComparedRow>(h.positions.count)
        try scorer.run(h.tokens, h.positions) { i, logits in
            let s = LogSoftmax(logits), p = h.positions[i], row = r.rows[i]
            rows[i] = ComparedRow(position: p, kl: mergedKL(row, s), refNLL: -Double(row.targetLogProb),
                                  candNLL: -Double(s.logProbs[h.tokens[p + 1]]), entropy: Double(row.entropy),
                                  agree: s.argmax == Int(row.ids[0]),
                                  exact: h.exact.firstIndex(of: p).map { exactKL(r.full[$0], s.logProbs) })
        }
        let doc = ComparedDocument(id: id, category: h.category, length: h.tokens.count, rows: rows.all)
        try JSONEncoder().encode(doc).write(to: file(id), options: .atomic)
    }
    if left == 0 { try report(ids, in: outURL, reference: reference) }
}

/// Prints the tables again from saved results, without loading a model.
private func report(_ ids: [String]?, in out: URL, reference: Manifest) throws {
    let candidate = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: out.appendingPathComponent("manifest.json")))
    let names = try ids ?? FileManager.default.contentsOfDirectory(atPath: out.path)
        .filter { $0.hasSuffix(".json") && $0 != "manifest.json" && $0 != "report.json" }.map { String($0.dropLast(5)) }.sorted()
    let docs = try names.map {
        try JSONDecoder().decode(ComparedDocument.self, from: Data(contentsOf: out.appendingPathComponent($0 + ".json")))
    }
    guard !docs.isEmpty else { fail("no results in \(out.path)") }
    try report(docs, reference: reference, candidate: candidate, to: out)
}

// MARK: - Self-check

/// Checks the arithmetic against values worked out by hand. Needs no model and no GPU.
private func selfCheck() throws {
    var failures = 0
    func check(_ what: String, _ got: Double, _ want: Double, within tol: Double = 1e-6) {
        let ok = abs(got - want) <= tol
        if !ok { failures += 1 }
        print("\(ok ? "ok  " : "FAIL") \(what): \(got) (expected \(want))")
    }
    let ln2 = log(2.0)
    func logits(_ p: [Double], shift: Double = 0) -> [Float] { p.map { Float(log($0) + shift) } }
    let p = LogSoftmax(logits([0.5, 0.25, 0.125, 0.125], shift: 3))
    let uniform = LogSoftmax(logits([0.25, 0.25, 0.25, 0.25])), q = LogSoftmax(logits([0.25, 0.25, 0.4, 0.1], shift: -7))
    check("log-softmax removes a shift", Double(p.logProbs[0]), -ln2)
    check("entropy of (1/2, 1/4, 1/8, 1/8)", p.entropy, 1.75 * ln2)
    check("exact KL to uniform = 1/4 ln 2", exactKL(p.logProbs, uniform.logProbs), 0.25 * ln2)
    // 1/2 ln 2 + 0 + 1/8 ln(0.125/0.4) + 1/8 ln(0.125/0.1) = 0.346574 - 0.145394 + 0.027893
    check("exact KL, uneven tail", exactKL(p.logProbs, q.logProbs), 0.229073)
    // Tail merged: 1/4 against 1/2, so 1/2 ln 2 + 1/4 ln(1/2) = 1/4 ln 2
    let row = p.row(top: 2, target: 2)
    check("KL from top 2 plus the rest = 1/4 ln 2", mergedKL(row, q), 0.25 * ln2)
    check("KL to itself is exactly zero", mergedKL(row, p), 0, within: 0)
    check("rest of the top 2", Double(row.restMass), 0.25)
    check("target log-probability = ln 1/8", Double(row.targetLogProb), -3 * ln2)
    check("top 3, ties to the lower id", row.ids == [0, 1] && p.top(3) == [0, 1, 2] ? 1 : 0, 1)
    var rng = SplitMix64(seed: 5)
    let big = LogSoftmax((0..<5_000).map { _ in rng.symmetric(8) })
    let order = big.logProbs.indices.sorted { big.logProbs[$0] > big.logProbs[$1] }.prefix(300).map { Int32($0) }
    check("top 300 of 5,000 matches a full sort", big.top(300) == order ? 1 : 0, 1)

    func doc(_ id: String, in category: String = "a", _ rows: [(Double, Double, Double, Bool)]) -> ComparedDocument {
        ComparedDocument(id: id, category: category, length: rows.count, rows: rows.enumerated().map {
            ComparedRow(position: $0, kl: $1.0, refNLL: $1.1, candNLL: $1.2, entropy: 0, agree: $1.3)
        })
    }
    // NLL ln 2 and ln 8 average to 2 ln 2: perplexity 4. The candidate's ln 4 and ln 16 give 8.
    let e = estimate([doc("x", [(1, ln2, 2 * ln2, true), (3, 3 * ln2, 4 * ln2, false)])])
    check("mean KL", e.value.kl, 2)
    check("reference perplexity", e.value.refPPL, 4)
    check("candidate perplexity", e.value.candPPL, 8)
    check("perplexity ratio", e.value.pplRatio, 2)
    check("top-1 agreement", e.value.top1, 0.5)
    check("one document has no interval", e.low == nil ? 1 : 0, 1)
    let ten = estimate([doc("x", (1...10).map { (Double($0), 0, 0, true) })])
    check("median of 1...10", ten.value.p50, 5)
    check("90th percentile of 1...10", ten.value.p90, 9)
    check("99th percentile of 1...10", ten.value.p99, 10)
    // Two documents of 1,000 identical tokens: every resample is one document or the other, so the interval is [0, 1].
    // Resampling tokens would give about [0.48, 0.52].
    let same = { (v: Double) in [(Double, Double, Double, Bool)](repeating: (v, 0, 0, true), count: 1_000) }
    let two = estimate([doc("x", same(0)), doc("y", same(1))])
    check("two documents, mean", two.value.kl, 0.5)
    check("two documents, low end", two.low!.kl, 0)
    check("two documents, high end", two.high!.kl, 1)
    // Means 1...40: standard error sqrt(s^2 / n) = sqrt(136.667 / 40) = 1.8484, so 1.96 of them is 3.623.
    let forty = estimate((1...40).map { doc("\($0)", [(Double($0), 0, 0, true)]) }, replicates: 20_000)
    check("forty documents, half width", (forty.high!.kl - forty.low!.kl) / 2, 3.623, within: 0.1)
    // Each category has no spread of its own, and categories are not resampled.
    let strata = estimate([doc("a1", [(0, 0, 0, true)]), doc("a2", [(0, 0, 0, true)]),
                           doc("b1", in: "b", [(1, 0, 0, true)]), doc("b2", in: "b", [(1, 0, 0, true)])])
    check("differences between categories don't widen the interval", strata.high!.kl - strata.low!.kl, 0)

    check("default options are not listed", Double(approximations(GenerationOptions(), ramBudgetGB: 32).count), 0)
    var routed = GenerationOptions()
    routed.routerTopP = 0.5
    check("routing is listed", approximations(routed, ramBudgetGB: 32) == ["--router-top-p 0.5"] ? 1 : 0, 1)
    routed.expertCacheBias = 0.25
    check("and so is the budget once it matters", approximations(routed, ramBudgetGB: 32)
        == ["--router-top-p 0.5", "--cache-bias 0.25", "--ram-budget 32.0"] ? 1 : 0, 1)

    // <s> [INST] u [/INST] a a </s> [INST] u [/INST] call </s>, two tool results r r in a row, a </s>
    let chat = [1, 3, 50, 4, 60, 61, 2, 3, 51, 4, 62, 2, 7, 70, 70, 8, 7, 71, 71, 8, 63, 2]
    check("only the model's own tokens are scored",
          replyPositions(chat, open: [4, 8], close: 2, interrupt: [3, 7]) == [3, 4, 5, 9, 10, 19, 20] ? 1 : 0, 1)

    let header = ReferenceFile.Header(id: "x", category: "a", tokens: [1, 2, 3], positions: [1], exact: [1], topK: 2, vocab: 4)
    let file = try ReferenceFile(ReferenceFile(header: header, rows: [row], full: [p.logProbs]).data())
    check("reference file round trip", file.rows[0].ids == row.ids && file.rows[0].logProbs == row.logProbs
          && file.rows[0].restMass == row.restMass && file.full[0] == p.logProbs && file.header.tokens == [1, 2, 3] ? 1 : 0, 1)
    if failures > 0 { fail("\(failures) checks failed") }
    print("all checks passed")
}

// MARK: - Command

let compareUsage = """
  record <model_dir> --out DIR   Save a checkpoint's predictions on benchmarks/compare_texts.jsonl as a reference.
  compare <model_dir> --ref DIR --out DIR   Measure KL, perplexity and top-1 agreement against that reference.
           [--texts FILE] [--top-k 1024] [--minutes 12] [--prompt-rows N] [--eval-rows N] [--ram-budget GB]
           [--fp32-cache]
      Both stop after --minutes and continue when run again. --prompt-rows and --eval-rows ask for a prompt chunk size
      (the engine may use less). --eval-rows 4 reads the scored tokens in the small blocks used while writing a reply.
  compare --report DIR --ref DIR   Print the tables again. compare --self-check tests the arithmetic. Neither loads a model.
"""

func compareCommand(_ command: String, _ args: [String]) throws {
    setvbuf(stdout, nil, _IOLBF, 0)
    if args.first == "--self-check" { return try selfCheck() }
    if let out = flagValue(args, "--report") {
        guard let ref = flagValue(args, "--ref") else { fail("--report needs --ref DIR") }
        let data = try Data(contentsOf: URL(fileURLWithPath: ref).appendingPathComponent("manifest.json"))
        let results = URL(fileURLWithPath: out, isDirectory: true)
        let made = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: results.appendingPathComponent("manifest.json")))
        guard made.referenceHash == hex(SHA256.hash(data: data)) else { fail("the results in \(out) were not compared with \(ref)") }
        return try report(nil, in: results, reference: JSONDecoder().decode(Manifest.self, from: data))
    }
    guard let dir = args.first, !dir.hasPrefix("--") else { print("usage:\n" + compareUsage); exit(2) }
    if command == "record" { try record(dir, args) } else { try compare(dir, args) }
}
