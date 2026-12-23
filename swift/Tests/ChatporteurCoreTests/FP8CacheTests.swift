import Accelerate
import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

/// The kernels in `FP8CacheShaders.metal` against a CPU reference written from the format's definition, and
/// bit for bit against the FP32 kernels reading the same dequantized values.
///
/// `FP8_BENCH=1` also times them against the FP32 kernels.
final class FP8CacheTests: XCTestCase {
    let ctx = TS.ctx

    // MARK: CPU reference

    private enum Ref {
        /// Value of an E4M3 code: 4-bit exponent (bias 7), 3-bit mantissa, no infinities, 0x7F = NaN.
        static func decode(_ code: UInt8) -> Double {
            let e = Int(code >> 3) & 15, m = Double(code & 7)
            let v = e == 0 ? m / 8 * pow(2, -6) : (1 + m / 8) * pow(2, Double(e - 7))
            return code & 0x80 != 0 ? -v : v
        }
        static let magnitudes = (0..<0x7F).map { decode(UInt8($0)) }

        /// Nearest code by exhaustive search; a tie goes to the even code.
        static func encode(_ x: Double) -> UInt8 {
            let a = min(abs(x), 448)
            var best = 0
            for c in 1..<magnitudes.count {
                let d = abs(magnitudes[c] - a), b = abs(magnitudes[best] - a)
                if d < b || (d == b && c % 2 == 0) { best = c }
            }
            return UInt8(best) | (x.sign == .minus ? 0x80 : 0)
        }

        /// Mistral's formula, in IEEE FP32: amax / 448 rounded up to a power of two through its bits.
        static func scale(_ group: [Float]) -> Float {
            if group.contains(where: { !$0.isFinite }) { return .nan }
            let amax = group.map(abs).max()!
            if amax < .leastNormalMagnitude { return 0 }
            return Float(bitPattern: ((amax / 448).bitPattern + 0x7FFFFF) & 0x7F80_0000)
        }

        static func encode(group: [Float]) -> (codes: [UInt8], scale: Float) {
            let s = scale(group)
            return (group.map { x in
                s > 0 && abs(x) >= .leastNormalMagnitude ? encode(Double(x) / Double(s)) : (x.sign == .minus ? 0x80 : 0)
            }, s)
        }

        static func roundTrip(_ x: [Float]) -> [Float] {
            stride(from: 0, to: x.count, by: 128).flatMap { i -> [Float] in
                let g = encode(group: Array(x[i..<(i + 128)]))
                return g.codes.map { Float(decode($0) * Double(g.scale)) }
            }
        }
    }

    private func bytes(_ b: BufferRef, _ n: Int) -> [UInt8] {
        Array(UnsafeBufferPointer(start: b.pointer(as: UInt8.self), count: n))
    }

    private func assertSameBits(_ a: [Float], _ b: [Float], _ msg: String, file: StaticString = #filePath, line: UInt = #line) {
        guard a.map(\.bitPattern) != b.map(\.bitPattern) else { return }
        let i = zip(a, b).enumerated().first { $0.element.0.bitPattern != $0.element.1.bitPattern }?.offset ?? -1
        let n = zip(a, b).filter { $0.bitPattern != $1.bitPattern }.count
        XCTFail("\(msg): \(n) of \(a.count) differ, first at \(i): \(a[max(0, i)]) vs \(b[max(0, i)])", file: file, line: line)
    }

    /// Groups that pin the scale with a 448 * s entry and then walk the rounding edges at that scale.
    private func edgeGroups() -> [[Float]] {
        var edges: [Double] = [0, -0.0, 448, -448, 447.99997, 440, 0x1p-10, 0x1p-11, 0x1p-24, 0x1p-25]
        for c in 0..<(Ref.magnitudes.count - 1) {
            let mid = (Ref.magnitudes[c] + Ref.magnitudes[c + 1]) / 2
            edges += [Ref.magnitudes[c], mid, Double(Float(mid).nextUp), Double(Float(mid).nextDown)]
        }
        edges += edges.map { -$0 }
        var groups: [[Float]] = []
        for exponent in [-60, -9, 0, 1, 40, 118] {
            let s = pow(2, Double(exponent))
            for i in stride(from: 0, to: edges.count, by: 127) {
                var g = [Float(448 * s)] + edges[i..<min(i + 127, edges.count)].map { Float($0 * s) }
                g += [Float](repeating: 0, count: 128 - g.count)
                groups.append(g)
            }
        }
        // The largest value just below, at and above the point where the scale doubles.
        for k in [-100, -8, 0, 3, 100] {
            let edge = Float(448 * pow(2, Double(k)))
            for top in [edge.nextDown, edge, edge.nextUp, -edge.nextUp, edge * 1.1, edge / 1.75] {
                var g = TS.randn(128, amp: abs(top) * 0.99, seed: UInt64(k + 200))
                g[77] = top
                groups.append(g)
            }
        }
        // Spread over many magnitudes, then the special groups.
        for seed in 0..<40 {
            var r = SplitMix64(seed: UInt64(3000 + seed))
            groups.append((0..<128).map { _ in r.symmetric(1) * powf(2, r.symmetric(18)) })
        }
        groups.append([Float](repeating: 0, count: 128))
        groups.append([Float](repeating: -0.0, count: 128))
        groups.append((0..<128).map { Float(bitPattern: UInt32($0) * 65_000) })               // FP32 subnormals only
        for bad in [Float.nan, .infinity, -.infinity] {
            var g = TS.randn(128, seed: 5)
            g[100] = bad
            groups.append(g)
        }
        while groups.count % 4 != 0 { groups.append(TS.randn(128, seed: UInt64(groups.count))) }
        return groups
    }

    // MARK: format

    func testLibraryHasTheFP8Kernels() throws {
        let names = ctx.functionNames.filter { $0.hasPrefix("fp8_") }
        XCTAssertEqual(names.count, 11)
        for n in names { XCTAssertNoThrow(try ctx.pipeline(n), n) }
    }

    func testEveryCodeDecodesExactly() throws {
        for scale in [Float(1), 0x1p-100, 0x1p-9, 0x1p30, 0x1p119] {
            // Two K/V rows hold codes 0...255 four times over; four indexer rows hold them twice.
            var kv: [UInt8] = [], ix: [UInt8] = []
            let s = withUnsafeBytes(of: scale) { Array($0) }
            for _ in 0..<2 { kv += (0..<512).map { UInt8($0 & 255) } + s + s + s + s }
            for r in 0..<4 { ix += (0..<128).map { UInt8(($0 + r * 128) & 255) } + s }
            let a = TS.zeros(1024), b = TS.zeros(512)
            try ctx.run { e in
                try e.fp8DecodeRows(cache: TS.bufU8(kv), out: a, rows: 2, rowBytes: FP8Cache.kvRowBytes)
                try e.fp8DecodeRows(cache: TS.bufU8(ix), out: b, rows: 4, rowBytes: FP8Cache.indexerRowBytes)
            }
            for (i, v) in (TS.read(a, 1024) + TS.read(b, 512)).enumerated() {
                let code = UInt8(i & 255)
                // The NaN codes are never written (see the encode test); the decoder reads them as the next step, 480.
                XCTAssertEqual(v, Float(Ref.decode(code) * Double(scale)), "code \(code) scale \(scale)")
                XCTAssertEqual(v.sign, code & 0x80 != 0 ? .minus : .plus)
            }
        }
    }

    func testEncodeMatchesReferenceAtEveryRoundingEdge() throws {
        let groups = edgeGroups(), n = groups.count
        let flat = groups.flatMap { $0 }
        let ref = groups.map(Ref.encode(group:))
        let guardRow = [UInt8](repeating: 0xA5, count: FP8Cache.kvRowBytes)

        // K/V rows: groups 4n, 4n+1 are K and 4n+2, 4n+3 are V, in one packed row as the QKV projection writes them.
        let rows = n / 4
        let kv = TS.bufU8([UInt8](repeating: 0xA5, count: (rows + 2) * FP8Cache.kvRowBytes))
        let ix = TS.bufU8([UInt8](repeating: 0xA5, count: (n + 2) * FP8Cache.indexerRowBytes))
        let src = TS.buf(flat), rounded = TS.buf(flat)
        let kvOut = TS.zeros(n * 128), ixOut = TS.zeros(n * 128)
        try ctx.run { e in
            try e.fp8KVWrite(k: src, v: src.advanced(byBytes: 256 * 4), cache: kv.advanced(byBytes: FP8Cache.kvRowBytes),
                             rows: rows, srcStride: 512)
            try e.fp8IndexerKeyWrite(x: src, norm: nil, cache: ix.advanced(byBytes: FP8Cache.indexerRowBytes),
                                     rows: n, srcStride: 128)
            try e.fp8RoundInPlace(x: rounded, count: n * 128)
            try e.fp8DecodeRows(cache: kv.advanced(byBytes: FP8Cache.kvRowBytes), out: kvOut, rows: rows, rowBytes: FP8Cache.kvRowBytes)
            try e.fp8DecodeRows(cache: ix.advanced(byBytes: FP8Cache.indexerRowBytes), out: ixOut, rows: n, rowBytes: FP8Cache.indexerRowBytes)
        }
        let kvBytes = bytes(kv, (rows + 2) * FP8Cache.kvRowBytes), ixBytes = bytes(ix, (n + 2) * FP8Cache.indexerRowBytes)
        func scaleAt(_ b: [UInt8], _ at: Int) -> Float {
            Float(bitPattern: UInt32(b[at]) | UInt32(b[at + 1]) << 8 | UInt32(b[at + 2]) << 16 | UInt32(b[at + 3]) << 24)
        }
        for g in 0..<n {
            let kvRow = (g / 4 + 1) * FP8Cache.kvRowBytes, ixRow = (g + 1) * FP8Cache.indexerRowBytes
            let a = Array(kvBytes[(kvRow + g % 4 * 128)..<(kvRow + g % 4 * 128 + 128)])
            let b = Array(ixBytes[ixRow..<(ixRow + 128)])
            for (name, codes, scale) in [("kv", a, scaleAt(kvBytes, kvRow + 512 + g % 4 * 4)), ("indexer", b, scaleAt(ixBytes, ixRow + 128))] {
                XCTAssertFalse(codes.contains { $0 & 0x7F == 0x7F }, "NaN code written")
                if ref[g].scale.isNaN {
                    XCTAssertTrue(scale.isNaN, "\(name) group \(g)")
                    continue
                }
                XCTAssertEqual(scale, ref[g].scale, "\(name) group \(g)")
                if codes != ref[g].codes {
                    let i = (0..<128).first { codes[$0] != ref[g].codes[$0] }!
                    XCTFail("\(name) group \(g)[\(i)] = \(groups[g][i]): \(codes[i]) vs \(ref[g].codes[i]), scale \(scale)")
                }
            }
        }
        XCTAssertEqual(Array(kvBytes.prefix(528)), guardRow)
        XCTAssertEqual(Array(kvBytes.suffix(528)), guardRow)
        XCTAssertEqual(Array(ixBytes.prefix(132)), Array(guardRow.prefix(132)))
        XCTAssertEqual(Array(ixBytes.suffix(132)), Array(guardRow.prefix(132)))

        // Reading back, and rounding in place, give the reference's dequantized values; a bad group reads as NaN.
        let want = Ref.roundTrip(flat)
        for (name, got) in [("kv", TS.read(kvOut, n * 128)), ("indexer", TS.read(ixOut, n * 128)), ("in place", TS.read(rounded, n * 128))] {
            for i in 0..<want.count where !(got[i] == want[i] || (got[i].isNaN && want[i].isNaN)) {
                // A product below FP32's normal range may flush to zero on the GPU.
                if abs(want[i]) < .leastNormalMagnitude, got[i] == 0 { continue }
                XCTFail("\(name) value \(i) (\(flat[i])): \(got[i]) vs \(want[i])")
            }
        }
    }

    /// Values of normal size keep at least 4 significant bits.
    func testRoundTripErrorIsWithinHalfAStep() throws {
        let x = TS.randn(64 * 128, amp: 3, seed: 77), y = TS.buf(x)
        try ctx.run { e in try e.fp8RoundInPlace(x: y, count: x.count) }
        for (a, b) in zip(x, TS.read(y, x.count)) { XCTAssertLessThanOrEqual(abs(a - b), max(abs(a) / 16, 0x1p-17)) }
    }

    func testIndexerKeyWriteNormalisesLikeLayerNorm() throws {
        let rows = 37, stride = 132   // the fused key + weights projection
        let x = TS.buf(TS.randn(rows * stride, amp: 2, seed: 11))
        let w = TS.buf(TS.randn(128, amp: 0.5, seed: 12).map { $0 + 1 }), b = TS.buf(TS.randn(128, amp: 0.2, seed: 13))
        let normed = TS.zeros(rows * 128)
        let fused = TS.zeros(rows * 33), split = TS.zeros(rows * 33)
        try ctx.run { e in
            try e.fp8IndexerKeyWrite(x: x, norm: (w, b, 1e-6), cache: fused, rows: rows, srcStride: stride)
            try e.layerNorm(x: x, weight: w, bias: b, out: normed, rows: rows, dim: 128, eps: 1e-6, inStride: stride, outStride: 128)
            try e.fp8IndexerKeyWrite(x: normed, norm: nil, cache: split, rows: rows, srcStride: 128)
        }
        XCTAssertEqual(bytes(fused, rows * 132), bytes(split, rows * 132))
        XCTAssertNotEqual(bytes(fused, rows * 132), [UInt8](repeating: 0, count: rows * 132))
    }

    /// Codes that look like FP32 subnormals or NaNs must survive the copy of accepted draft rows.
    func testCopyRowsKeepsEveryBit() throws {
        for rowBytes in [FP8Cache.kvRowBytes, FP8Cache.indexerRowBytes] {
            var r = SplitMix64(seed: 21)
            var all = (0..<(9 * rowBytes)).map { _ in UInt8(truncatingIfNeeded: r.next()) }
            for i in 0..<rowBytes { all[5 * rowBytes + i] = i % 4 == 0 ? 1 : 0; all[6 * rowBytes + i] = i % 4 == 3 ? 0x7F : 0x81 }
            let cache = TS.bufU8(all)
            try ctx.run { e in
                try e.fp8CopyRows(src: cache.advanced(byBytes: 5 * rowBytes), dst: cache.advanced(byBytes: 2 * rowBytes), rows: 3, rowBytes: rowBytes)
            }
            for i in 0..<(3 * rowBytes) { all[2 * rowBytes + i] = all[5 * rowBytes + i] }
            XCTAssertEqual(bytes(cache, all.count), all)
        }
    }

    /// `decoded`, after checking its first rows against the reference (every edge is covered by the encode test).
    private func checkedSample(_ decoded: [Float], of source: [Float]) -> [Float] {
        let n = min(source.count, 24 * 128)
        assertSameBits(Array(decoded.prefix(n)), Ref.roundTrip(Array(source.prefix(n))), "decoded rows")
        return decoded
    }

    // MARK: indexer

    private func indexerCache(_ keys: [Float]) throws -> (fp8: BufferRef, fp32: BufferRef, values: [Float]) {
        let rows = keys.count / 128
        let cache = TS.zeros(rows * 33), out = TS.zeros(keys.count)
        try ctx.run { e in
            try e.fp8IndexerKeyWrite(x: TS.buf(keys), norm: nil, cache: cache, rows: rows, srcStride: 128)
            try e.fp8DecodeRows(cache: cache, out: out, rows: rows, rowBytes: FP8Cache.indexerRowBytes)
        }
        return (cache, out, checkedSample(TS.read(out, keys.count), of: keys))
    }

    func testIndexerScoresMatchReference() throws {
        let K = 1101
        for H in [1, 4, 6] {
            let c = try indexerCache(TS.randn(K * 128, amp: 1.5, seed: UInt64(100 + H)))
            for T in [1, 2, 3, 4, 5, 7, 8, 9, 32, 45] {
                for kvLen in T == 1 || T == 32 ? [37, 1101] : [1101] where kvLen >= T {
                    for split in T == 1 ? [0] : [0, (T + 1) / 2] {
                        let q = TS.randn(T * H * 128, seed: UInt64(T * 10 + H)), w = TS.randn(T * H, seed: UInt64(T * 10 + H + 1))
                        let p = IndexerParams(nHeads: UInt32(H), headDim: 128, kvLen: UInt32(kvLen), qLen: UInt32(T), kvStride: 128,
                                              qStride: UInt32(H * 128), wStride: UInt32(H), wScale: 1 / Float(128 * H).squareRoot(),
                                              treeSplit: UInt32(split))
                        let qb = TS.buf(q), wb = TS.buf(w)
                        let scalar = TS.zeros(T * kvLen), fast = TS.zeros(T * kvLen), f32 = TS.zeros(T * kvLen), f32Fast = TS.zeros(T * kvLen)
                        try ctx.run { e in
                            try e.fp8IndexerScores(q: qb, keys: c.fp8, weights: wb, out: scalar, params: p)
                            try e.indexerScores(q: qb, keys: c.fp32, weights: wb, out: f32, params: p)
                            if T < 8 {
                                try e.fp8IndexerScoresSmallT(q: qb, keys: c.fp8, weights: wb, out: fast, params: p)
                                try e.indexerScoresSmallT(q: qb, keys: c.fp32, weights: wb, out: f32Fast, params: p)
                            } else {
                                try e.fp8IndexerScoresTiled(q: qb, keys: c.fp8, weights: wb, out: fast, params: p)
                                try e.indexerScoresTiled(q: qb, keys: c.fp32, weights: wb, out: f32Fast, params: p)
                            }
                        }
                        let msg = "H=\(H) T=\(T) kvLen=\(kvLen) split=\(split)", n = T * kvLen
                        assertSameBits(TS.read(scalar, n), TS.read(f32, n), "scalar vs FP32 \(msg)")
                        assertSameBits(TS.read(fast, n), TS.read(f32Fast, n), "fast vs FP32 \(msg)")
                        // The engine mixes row counts, so both FP8 kernels must rank keys identically.
                        assertSameBits(TS.read(fast, n), TS.read(scalar, n), "fast vs scalar \(msg)")
                        assertIndexer(TS.read(fast, n), q: q, k: c.values, w: w, p: p, msg)
                    }
                }
            }
        }
    }

    private func assertIndexer(_ got: [Float], q: [Float], k: [Float], w: [Float], p: IndexerParams, _ msg: String) {
        let T = Int(p.qLen), K = Int(p.kvLen), H = Int(p.nHeads), split = Int(p.treeSplit), b0 = K - T
        for t in 0..<T {
            // Every key near the masks, and a sample of the rest.
            for j in 0..<K where j % 29 == 0 || j >= b0 - 2 {
                let g = got[t * K + j]
                if j > b0 + t || (split > 0 && t >= split && j > b0 && j < b0 + split) {
                    XCTAssertEqual(g, -.infinity, msg)
                    continue
                }
                var s = 0.0
                for h in 0..<H {
                    var d = 0.0
                    for i in 0..<128 { d += Double(q[(t * H + h) * 128 + i]) * Double(k[j * 128 + i]) }
                    s += max(d, 0) * Double(w[t * H + h]) * Double(p.wScale)
                }
                XCTAssertEqual(Double(g), s, accuracy: 2e-5 + abs(s) * 1e-5, "\(msg) t=\(t) j=\(j)")
            }
        }
    }

    /// Rounding the queries in place gives the score Mistral computes from query codes with the scale folded into the weight.
    func testRoundedQueriesMatchFoldedScales() throws {
        let H = 4, T = 9, K = 300
        let c = try indexerCache(TS.randn(K * 128, seed: 41))
        let q = TS.randn(T * H * 128, amp: 5, seed: 42), w = TS.randn(T * H, seed: 43)
        let p = IndexerParams(nHeads: 4, headDim: 128, kvLen: UInt32(K), qLen: UInt32(T), kvStride: 128, qStride: 512, wStride: 4,
                              wScale: 1 / Float(512).squareRoot())
        let qb = TS.buf(q), out = TS.zeros(T * K)
        try ctx.run { e in
            try e.fp8RoundInPlace(x: qb, count: q.count)
            try e.fp8IndexerScoresTiled(q: qb, keys: c.fp8, weights: TS.buf(w), out: out, params: p)
        }
        var codes: [Float] = [], folded: [Float] = []
        for i in 0..<(T * H) {
            let g = Ref.encode(group: Array(q[(i * 128)..<(i * 128 + 128)]))
            codes += g.codes.map { Float(Ref.decode($0)) }
            folded.append(w[i] * g.scale)
        }
        assertIndexer(TS.read(out, T * K), q: codes, k: c.values, w: folded, p: p, "folded")
    }

    // MARK: attention

    private struct Attention {
        let q: [Double], k: [Double], v: [Double], sel: [Int32]?
        let p: SDPAParams

        /// Softmax over the allowed keys, in FP64.
        func reference(row t: Int, head h: Int) -> [Double] {
            let b0 = Int(p.kvLen) - Int(p.qLen), split = Int(p.treeSplit), n = Int(p.nSel)
            let keys = (sel.map { s in (0..<n).map { Int(s[t * n + $0]) } } ?? Array(0...(b0 + t))).filter { j in
                j >= 0 && j <= b0 + t && !(split > 0 && t >= split && j > b0 && j < b0 + split)
            }
            var out = [Double](repeating: 0, count: 256)
            q.withUnsafeBufferPointer { q in k.withUnsafeBufferPointer { k in v.withUnsafeBufferPointer { v in
                let qr = q.baseAddress! + t * Int(p.qStride) + h * 256
                let s = keys.map { j in
                    var d = 0.0
                    vDSP_dotprD(qr, 1, k.baseAddress! + j * 256, 1, &d, 256)
                    return d * Double(p.scale)
                }
                guard let m = s.max() else { return }
                let e = s.map { exp($0 - m) }, total = e.reduce(0, +)
                out.withUnsafeMutableBufferPointer { o in
                    for (x, j) in zip(e, keys) {
                        var f = x / total
                        vDSP_vsmaD(v.baseAddress! + j * 256, 1, &f, o.baseAddress!, 1, o.baseAddress!, 1, 256)
                    }
                }
            } } }
            return out
        }
    }

    // Cases are (rows, cache length, selected keys, tree split).
    func testDenseAttentionMatchesReference() throws {
        try checkAttention([(1, 1, 0, 0), (1, 37, 0, 0), (1, 700, 0, 0), (3, 130, 0, 0), (3, 40, 0, 2), (4, 200, 0, 0), (32, 256, 0, 0), (45, 300, 0, 0)])
    }

    func testSparseAttentionMatchesReference() throws {
        try checkAttention([(1, 900, 512, 0), (2, 900, 200, 0), (3, 900, 256, 0), (4, 900, 73, 0), (5, 900, 64, 3), (7, 900, 256, 0), (32, 900, 130, 0)])
    }

    private func checkAttention(_ cases: [(Int, Int, Int, Int)]) throws {
        let H = 16
        for (index, (T, K, nSel, split)) in cases.enumerated() {
            let seed = UInt64(1000 + index * 10 + nSel)
            // One QKV row per token, K and V behind the 16 queries, as the engine lays it out.
            let QS = H * 256 + 512
            let qkv = TS.randn(K * QS, amp: 0.9, seed: seed), src = TS.buf(qkv)
            let cache = TS.bufU8([UInt8](repeating: 0, count: K * FP8Cache.kvRowBytes))
            var k: [Float] = [], v: [Float] = []
            for r in 0..<K {
                k += qkv[(r * QS + H * 256)..<(r * QS + H * 256 + 256)]
                v += qkv[(r * QS + H * 256 + 256)..<((r + 1) * QS)]
            }
            let rows = TS.zeros(K * 512)
            try ctx.run { e in
                try e.fp8KVWrite(k: src.advanced(byBytes: H * 1024), v: src.advanced(byBytes: H * 1024 + 1024), cache: cache, rows: K, srcStride: QS)
                try e.fp8DecodeRows(cache: cache, out: rows, rows: K, rowBytes: FP8Cache.kvRowBytes)
            }
            let decoded = TS.read(rows, K * 512)
            k = checkedSample((0..<K).flatMap { decoded[($0 * 512)..<($0 * 512 + 256)] }, of: k)
            v = checkedSample((0..<K).flatMap { decoded[($0 * 512 + 256)..<($0 * 512 + 512)] }, of: v)
            var sel: [Int32]?
            if nSel > 0 {
                var r = SplitMix64(seed: seed + 1)
                sel = (0..<T).flatMap { t -> [Int32] in
                    let last = K - T + t
                    return (0..<nSel).map { j in
                        j % 17 == 1 ? -1 : j % 19 == 2 ? Int32(last + 1) : j > nSel - 4 ? Int32(last - j % 3) : Int32(r.next() % UInt64(last + 1))
                    }
                }
            }
            let p = SDPAParams(nHeads: UInt32(H), headDim: 256, kvLen: UInt32(K), qLen: UInt32(T), nSel: UInt32(nSel), scale: 1.0 / 16,
                               qStride: UInt32(QS), outStride: UInt32(H * 256), kvStride: 256, treeSplit: UInt32(split))
            let a = Attention(q: qkv.prefix(T * QS).map(Double.init), k: k.map(Double.init), v: v.map(Double.init), sel: sel, p: p)
            let selRef = sel.map(TS.bufI32), kb = TS.buf(k), vb = TS.buf(v), n = T * H * 256
            let out = (0..<6).map { _ in TS.zeros(n) }
            let splits = min(16, max(1, (max(nSel, nSel > 0 ? 0 : K) + 63) / 64))
            let part = (TS.zeros(n * splits), TS.zeros(T * H * splits), TS.zeros(T * H * splits))
            try ctx.run { e in
                try e.fp8MQASDPA(q: src, cache: cache, selected: selRef, out: out[0], params: p)
                try e.fp8MQASDPASimdgroup(q: src, cache: cache, selected: selRef, out: out[1], params: p)
                try e.fp8MQASDPASimdgroupSplitK(q: src, cache: cache, selected: selRef, partO: part.0, partM: part.1, partL: part.2,
                                                out: out[2], params: p, nSplits: splits)
                try e.mqaSDPA(q: src, keys: kb, values: vb, selected: selRef, out: out[3], params: p)
                try e.mqaSDPASimdgroup(q: src, keys: kb, values: vb, selected: selRef, out: out[4], params: p)
                try e.mqaSDPASimdgroupSplitK(q: src, keys: kb, values: vb, selected: selRef, partO: part.0, partM: part.1, partL: part.2,
                                             out: out[5], params: p, nSplits: splits)
            }
            let msg = "rows=\(T) kvLen=\(K) nSel=\(nSel) split=\(split)"
            for (i, name) in ["scalar", "simdgroup", "splitK"].enumerated() {
                let got = TS.read(out[i], n)
                assertSameBits(got, TS.read(out[i + 3], n), "\(name) vs FP32 \(msg)")
                for t in Set([0, T / 2, T - 1]) {
                    for h in [0, 7, 15] {
                        let want = a.reference(row: t, head: h)
                        for d in 0..<256 {
                            XCTAssertEqual(Double(got[(t * H + h) * 256 + d]), want[d], accuracy: 2e-5, "\(name) \(msg) t=\(t) h=\(h) d=\(d)")
                        }
                    }
                }
            }
        }
    }

    // MARK: timing

    func testTimingAgainstFP32() throws {
        try XCTSkipUnless(ProcessInfo.processInfo.environment["FP8_BENCH"] == "1", "set FP8_BENCH=1")
        let H = 16, QS = H * 256 + 512, topK = 2048
        let flush = try ctx.makeBuffer(length: 128 << 20)
        /// Median GPU milliseconds with cold caches: the engine reads gigabytes of weights between two attention layers.
        func time(_ body: (KernelEncoder) throws -> Void) throws -> Double {
            var ms: [Double] = []
            for _ in 0..<21 {
                try ctx.run { e in try e.zeroF32(out: BufferRef(flush), count: flush.length / 4) }
                ms.append(try ctx.run(body) * 1000)
            }
            return ms.sorted()[10]
        }
        func report(_ name: String, _ f32: Double, _ f8: Double) {
            print(String(format: "[BENCH] %@ | FP32 %.3f ms | FP8 %.3f ms | %.2fx", name, f32, f8, f32 / f8))
        }
        for K in [16_384, 100_000] {
            // 4096 distinct rows, repeated.
            func filled(_ dim: Int, _ seed: UInt64) throws -> BufferRef {
                let unit = TS.randn(4096 * dim, seed: seed), b = try ctx.makeBuffer(length: K * dim * 4)
                unit.withUnsafeBytes { u in
                    for r in stride(from: 0, to: K, by: 4096) { memcpy(b.contents() + r * dim * 4, u.baseAddress!, min(4096, K - r) * dim * 4) }
                }
                return BufferRef(b)
            }
            let k = try filled(256, 1), v = try filled(256, 2), ik = try filled(128, 3)
            let kv8 = BufferRef(try ctx.makeBuffer(length: K * FP8Cache.kvRowBytes))
            let ik8 = BufferRef(try ctx.makeBuffer(length: K * FP8Cache.indexerRowBytes))
            try ctx.run { e in
                try e.fp8KVWrite(k: k, v: v, cache: kv8, rows: K, srcStride: 256)
                try e.fp8IndexerKeyWrite(x: ik, norm: nil, cache: ik8, rows: K, srcStride: 128)
            }
            for T in [1, 3, 7, 32, 96] {
                let q = TS.buf(TS.randn(T * QS, seed: 4)), iq = TS.buf(TS.randn(T * 512, seed: 5)), w = TS.buf(TS.randn(T * 4, seed: 6))
                let scores = TS.zeros(T * K), out = TS.zeros(T * H * 256)
                let ip = IndexerParams(nHeads: 4, headDim: 128, kvLen: UInt32(K), qLen: UInt32(T), kvStride: 128, qStride: 512, wStride: 4,
                                       wScale: 1 / Float(512).squareRoot())
                let small = T < 8
                report("indexer rows=\(T) cache=\(K)",
                       try time { e in small ? try e.indexerScoresSmallT(q: iq, keys: ik, weights: w, out: scores, params: ip)
                                             : try e.indexerScoresTiled(q: iq, keys: ik, weights: w, out: scores, params: ip) },
                       try time { e in small ? try e.fp8IndexerScoresSmallT(q: iq, keys: ik8, weights: w, out: scores, params: ip)
                                             : try e.fp8IndexerScoresTiled(q: iq, keys: ik8, weights: w, out: scores, params: ip) })
                // Ascending distinct keys over the whole cache; neighbouring rows share most of them, as in a real prompt.
                var r = SplitMix64(seed: 7)
                let base = (0..<topK).map { Int32($0 * (K - T) / topK) }
                let sel = TS.bufI32((0..<T).flatMap { _ in base.map { r.next() % 4 == 0 ? min($0 + 1, Int32(K - T)) : $0 } })
                let p = SDPAParams(nHeads: 16, headDim: 256, kvLen: UInt32(K), qLen: UInt32(T), nSel: UInt32(topK), scale: 1.0 / 16,
                                   qStride: UInt32(QS), outStride: 4096, kvStride: 256)
                if T >= 4 {
                    report("attention rows=\(T) cache=\(K)",
                           try time { e in try e.mqaSDPASimdgroup(q: q, keys: k, values: v, selected: sel, out: out, params: p) },
                           try time { e in try e.fp8MQASDPASimdgroup(q: q, cache: kv8, selected: sel, out: out, params: p) })
                } else {
                    let splits = min(16, (40 + T - 1) / T), n = T * H * splits
                    let o = TS.zeros(n * 256), m = TS.zeros(n), l = TS.zeros(n)
                    report("attention rows=\(T) cache=\(K)",
                           try time { e in try e.mqaSDPASimdgroupSplitK(q: q, keys: k, values: v, selected: sel, partO: o, partM: m, partL: l,
                                                                        out: out, params: p, nSplits: splits) },
                           try time { e in try e.fp8MQASDPASimdgroupSplitK(q: q, cache: kv8, selected: sel, partO: o, partM: m, partL: l,
                                                                           out: out, params: p, nSplits: splits) })
                }
                guard K == 16_384 else { continue }
                let norm = (weight: TS.buf(TS.randn(128, seed: 8)), bias: TS.buf(TS.randn(128, seed: 9)), eps: Float(1e-6))
                report("write rows=\(T)",
                       try time { e in
                           try e.copyRows(src: q.advanced(byBytes: H * 1024), dst: k, rows: T, cols: 256, srcStride: QS, dstStride: 256)
                           try e.copyRows(src: q.advanced(byBytes: H * 1024 + 1024), dst: v, rows: T, cols: 256, srcStride: QS, dstStride: 256)
                           try e.layerNorm(x: iq, weight: norm.weight, bias: norm.bias, out: ik, rows: T, dim: 128, eps: 1e-6, inStride: 512, outStride: 128)
                       },
                       try time { e in
                           try e.fp8KVWrite(k: q.advanced(byBytes: H * 1024), v: q.advanced(byBytes: H * 1024 + 1024), cache: kv8, rows: T, srcStride: QS)
                           try e.fp8IndexerKeyWrite(x: iq, norm: norm, cache: ik8, rows: T, srcStride: 512)
                           try e.fp8RoundInPlace(x: iq, count: T * 512)
                       })
            }
        }
    }
}
