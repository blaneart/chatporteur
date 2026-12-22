import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

/// Shared helpers for GPU-vs-CPU verification.
enum TS {
    static let ctx: MetalContext = try! MetalContext.shared()

    static func buf(_ a: [Float]) -> BufferRef { BufferRef(try! ctx.makeBuffer(array: a)) }
    static func bufU32(_ a: [UInt32]) -> BufferRef { BufferRef(try! ctx.makeBuffer(array: a)) }
    static func bufI32(_ a: [Int32]) -> BufferRef { BufferRef(try! ctx.makeBuffer(array: a)) }
    static func bufU16(_ a: [UInt16]) -> BufferRef { BufferRef(try! ctx.makeBuffer(array: a)) }
    static func bufU8(_ a: [UInt8]) -> BufferRef { BufferRef(try! ctx.makeBuffer(array: a)) }
    static func zeros(_ n: Int) -> BufferRef {
        let b = try! ctx.makeBuffer(length: n * 4)
        memset(b.contents(), 0, b.length)
        return BufferRef(b)
    }
    static func read(_ b: BufferRef, _ n: Int) -> [Float] {
        Array(UnsafeBufferPointer(start: b.pointer(as: Float.self), count: n))
    }
    static func readI32(_ b: BufferRef, _ n: Int) -> [Int32] {
        Array(UnsafeBufferPointer(start: b.pointer(as: Int32.self), count: n))
    }

    static func randn(_ n: Int, amp: Float = 1, seed: UInt64) -> [Float] {
        var r = SplitMix64(seed: seed)
        return (0..<n).map { _ in r.symmetric(amp) }
    }

    static func sigmoid(_ x: Float) -> Float { 1 / (1 + expf(-x)) }
    static func silu(_ x: Float) -> Float { x * sigmoid(x) }
    static func relu2c(_ x: Float, _ c: Float) -> Float { let z = max(0, c * tanhf(x / c)); return z * z }

    static func assertClose(_ a: [Float], _ b: [Float], rtol: Float = 2e-3, atol: Float = 2e-4,
                            _ msg: String = "", file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(a.count, b.count, "length mismatch \(msg)", file: file, line: line)
        var worst: Float = 0
        var worstIdx = 0
        for i in 0..<min(a.count, b.count) {
            let err = abs(a[i] - b[i]) - (atol + rtol * abs(b[i]))
            if err > worst { worst = err; worstIdx = i }
        }
        XCTAssertLessThanOrEqual(worst, 0, "\(msg): idx \(worstIdx) gpu=\(a[worstIdx]) cpu=\(b[worstIdx])", file: file, line: line)
    }

    /// Random MLX affine-quantized matrix [rows, cols] (+ optional leading experts dim).
    struct AffineMat {
        let words: [UInt32]
        let scales: [UInt16]
        let biases: [UInt16]
        let rows, cols, bits, experts: Int

        init(rows: Int, cols: Int, bits: Int, experts: Int = 1, amp: Float = 0.05, seed: UInt64) {
            self.rows = rows; self.cols = cols; self.bits = bits; self.experts = experts
            var r = SplitMix64(seed: seed)
            var w: [UInt32] = [], s: [UInt16] = [], b: [UInt16] = []
            let maxq = UInt32((1 << bits) - 1)
            for _ in 0..<(rows * experts) {
                let q = (0..<cols).map { _ in UInt32(r.next() % UInt64(maxq + 1)) }
                w += QuantPack.pack(q, bits: bits)
                for _ in 0..<(cols / 64) {
                    s.append(BF16.fromFloat(amp * (0.5 + r.uniform()) / Float(maxq)))
                    b.append(BF16.fromFloat(r.symmetric(amp)))
                }
            }
            words = w; scales = s; biases = b
        }

        var rowWords: Int { cols * bits / 32 }

        func dequant(expert e: Int = 0) -> [Float] {
            var out = [Float](repeating: 0, count: rows * cols)
            words.withUnsafeBufferPointer { wp in
                for r in 0..<rows {
                    let gr = e * rows + r
                    let base = wp.baseAddress! + gr * rowWords
                    for c in 0..<cols {
                        let q = QuantPack.unpack(base, index: c, bits: bits)
                        let g = gr * (cols / 64) + c / 64
                        out[r * cols + c] = BF16.toFloat(scales[g]) * Float(q) + BF16.toFloat(biases[g])
                    }
                }
            }
            return out
        }

        var gpu: (BufferRef, BufferRef, BufferRef) { (TS.bufU32(words), TS.bufU16(scales), TS.bufU16(biases)) }
    }

    static func matvec(_ w: [Float], rows: Int, cols: Int, _ x: [Float]) -> [Float] {
        (0..<rows).map { r in
            var acc: Double = 0
            for c in 0..<cols { acc += Double(w[r * cols + c]) * Double(x[c]) }
            return Float(acc)
        }
    }

    static func rms(_ x: [Float], _ w: [Float], eps: Float) -> [Float] {
        let ss = x.reduce(0) { $0 + Double($1) * Double($1) } / Double(x.count)
        let inv = Float(1 / (ss + Double(eps)).squareRoot())
        return zip(x, w).map { $0 * inv * $1 }
    }
}

extension GenerationOptions {
    /// The Turbo preset replaced on 2026-12-22: warm decode picks only among cached experts, so its answers depend on
    /// earlier prompts. The CLI still reaches it with `--zero-sync`.
    mutating func applyResidentTurbo() {
        fastHalfMath = true
        expertCacheBias = -1
        promptExpertFloor = 10
        routerTopP = 0.75
        routerMinK = 4
        routerMaxK = 5
        mtpDepthOverride = 2
        adaptiveMTP = false
        treeMTP = true
        treeMTPBranchB = 1
        selfSpeculate = false
    }
}
