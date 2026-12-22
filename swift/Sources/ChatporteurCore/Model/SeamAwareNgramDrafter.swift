import Foundation

/// Seam-aware prompt-lookup (n-gram) drafter — Swift port of `chatporteur.speculative.SeamAwareNgramDrafter`.
///
/// Every `n`-gram (`minN ... maxN`) of the committed history is indexed by a 64-bit hash -> latest end position
/// (O(1) lookup; the stored tokens are re-checked on lookup, so hash collisions can never produce a bogus match).
/// A proposal continues the most recent earlier occurrence of the longest suffix `history[-(n-1):] + [anchor]`.
/// Besides the matched `n` it reports the full backward verbatim match length `M` and the seam runway
/// `T - M - 2` (`T` = distance from the copy source to the tail): how far the copy can run before the source
/// span hits the start of the copy itself. Long runways justify wide (16 / 32-row) verify blocks.
///
/// Drafts are only proposals: every token is verified by the exact target model, so output is unchanged.
public final class SeamAwareNgramDrafter: @unchecked Sendable {
    public struct Proposal: Equatable, Sendable {
        public var tokens: [Int]
        /// max(matched suffix n, full backward verbatim match length M)
        public var matchLength: Int
        public var seamRunway: Int
    }

    public let minN: Int
    public let maxN: Int
    public private(set) var history: [Int32] = []
    private struct Key: Hashable { let n: Int32; let hash: UInt64 }
    private var index: [Key: Int32] = [:]

    public init(history: [Int] = [], minN: Int = 4, maxN: Int = 10) {
        precondition(minN >= 1 && maxN >= minN)
        self.minN = minN
        self.maxN = maxN
        index.reserveCapacity(max(64, history.count * (maxN - minN + 1)))
        extend(history)
    }

    public var count: Int { history.count }

    @inline(__always) private static func mix(_ h: UInt64, _ t: Int32) -> UInt64 {
        var z = (h ^ UInt64(UInt32(bitPattern: t))) &* 0x9E37_79B9_7F4A_7C15
        z ^= z >> 29
        return z
    }

    /// Hash of `toks[start ..< start+n]` (+ optional trailing token).
    private func hash(_ start: Int, _ n: Int, tail: Int32? = nil) -> UInt64 {
        var h: UInt64 = 0xCBF2_9CE4_8422_2325
        let body = tail == nil ? n : n - 1
        for i in 0..<body { h = Self.mix(h, history[start + i]) }
        if let t = tail { h = Self.mix(h, t) }
        return h
    }

    /// Append committed tokens and index every n-gram that now ends strictly before the new tail.
    public func extend(_ tokens: [Int]) {
        guard !tokens.isEmpty else { return }
        let old = history.count
        history.reserveCapacity(old + tokens.count)
        for t in tokens { history.append(Int32(truncatingIfNeeded: t)) }
        // Python indexes end positions [max(min_n, old_len), new_len): the newest token is indexed only once
        // something follows it, so a proposal source always has at least one continuation token.
        let first = max(minN, old)
        if first < history.count { for end in first..<history.count { indexAt(end) } }
    }

    private func indexAt(_ end: Int) {
        for n in minN...maxN {
            let start = end - n
            guard start >= 0 else { break }
            index[Key(n: Int32(n), hash: hash(start, n))] = Int32(end)
        }
    }

    private func backwardMatchLength(candStart: Int) -> Int {
        var m = 1
        var h = history.count - 1
        var s = candStart - 2
        while h >= 0 && s >= 0 && history[h] == history[s] { m += 1; h -= 1; s -= 1 }
        return m
    }

    /// Up to `count` continuation tokens for `anchor` (the newest, not yet committed token).
    public func propose(anchor: Int, count: Int) -> Proposal? {
        guard count > 0 else { return nil }
        let nHist = history.count
        let a = Int32(truncatingIfNeeded: anchor)
        var n = maxN
        while n >= minN {
            defer { n -= 1 }
            guard nHist >= n else { continue }
            let prefix = n - 1
            let key = Key(n: Int32(n), hash: hash(nHist - prefix, n, tail: a))
            guard let endI = index[key] else { continue }
            let candStart = Int(endI)
            guard candStart < nHist else { continue }
            // verify the stored n-gram really equals the needle (collision-proof)
            let src = candStart - n
            var ok = history[candStart - 1] == a
            var i = 0
            while ok && i < prefix { ok = history[src + i] == history[nHist - prefix + i]; i += 1 }
            guard ok else { continue }
            let end = min(nHist, candStart + count)
            guard end > candStart else { continue }
            let toks = history[candStart..<end].map { Int($0) }
            let m = backwardMatchLength(candStart: candStart)
            let dist = nHist - (candStart - 1)
            return Proposal(tokens: toks, matchLength: max(n, m), seamRunway: max(0, dist - m - 2))
        }
        return nil
    }
}

/// Cost-aware PLD block sizing. Verify cost grows linearly with 4-row weight passes (T = 4 / 8 / 16 / 32 measured at
/// ~38 / 73 / 142 / 284 ms on the 95B), so wide blocks only pay off on near-verbatim copies: escalate 3 -> 7 -> 15 -> 31
/// drafts on consecutive *fully accepted* PLD rounds, and on an unbroken copy span (`copySpansBroken == 0`) with a
/// long match and seam runway open directly at 7 (`n >= 16, run >= 9`), 15 (`n >= 16, run >= 64`), or 31
/// (`n >= 32, run >= 64`). With MTP available a weak (short) match is left to MTP.
struct PLDController {
    var streak = 0
    var copySpansBroken = 0

    /// Draft cap (0 = do not use this proposal) given the remaining budget `limit`.
    func cap(for p: SeamAwareNgramDrafter.Proposal, limit: Int, mtpAvailable: Bool) -> Int {
        let n = p.matchLength, run = p.seamRunway
        var c: Int
        if (streak >= 3 && n >= 8 && run >= 33) || (copySpansBroken == 0 && n >= 32 && run >= 64) { c = 31 }
        else if (streak >= 2 && n >= 8 && run >= 17) || (copySpansBroken == 0 && n >= 16 && run >= 64) { c = 15 }
        else if streak >= 1 || (copySpansBroken == 0 && n >= 16 && run >= 9) { c = 7 }
        else if n >= (mtpAvailable ? 6 : 4) { c = 3 }
        else { c = mtpAvailable ? 0 : 3 }
        return min(c, limit)
    }

    mutating func update(drafted: Int, accepted: Int) {
        if drafted >= 3 && accepted == drafted {
            streak = min(streak + 1, 4)
        } else {
            if streak > 0 || drafted >= 7 { copySpansBroken += 1 }
            streak = 0
        }
    }
}
