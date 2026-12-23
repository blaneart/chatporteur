import Accelerate
import Foundation

/// Log-mel frames of 16 kHz audio, computed as samples arrive: 25 ms Hann windows every 10 ms, 128 Slaney mel bands
/// and a fixed maximum of 1.5, so a frame never depends on later audio.
struct VoxtralMel {
    static let window = 400, hop = 160, bins = window / 2 + 1

    private struct Tables: Sendable {
        let cos, sin: [Float]        // [window, bins], already multiplied by the Hann window
        let filters: [Float]         // [bins, melBins]
        let melBins: Int
    }
    private static let shared = makeTables(melBins: 128)

    private let tables: Tables
    /// Samples not yet covered by every frame that needs them.
    private var pending: [Float]

    /// `leadingSilence`: samples of silence before the audio. The first frame is centred on the first sample.
    init(leadingSilence: Int, melBins: Int = 128) {
        tables = melBins == 128 ? Self.shared : Self.makeTables(melBins: melBins)
        pending = [Float](repeating: 0, count: Self.window / 2 + leadingSilence)
    }

    /// Every frame completed by `samples`, row-major `[frames, melBins]`.
    mutating func push(_ samples: [Float]) -> [Float] {
        pending += samples
        let n = pending.count >= Self.window ? (pending.count - Self.window) / Self.hop + 1 : 0
        guard n > 0 else { return [] }
        let w = Self.window, b = Self.bins, m = tables.melBins
        var frames = [Float](repeating: 0, count: n * w)
        for f in 0..<n {
            frames.replaceSubrange(f * w..<(f + 1) * w, with: pending[f * Self.hop..<f * Self.hop + w])
        }
        pending.removeFirst(n * Self.hop)

        var re = [Float](repeating: 0, count: n * b), im = re, out = [Float](repeating: 0, count: n * m)
        func multiply(_ a: [Float], _ b: [Float], _ out: inout [Float], inner: Int, columns: Int) {
            vDSP_mmul(a, 1, b, 1, &out, 1, vDSP_Length(n), vDSP_Length(columns), vDSP_Length(inner))
        }
        multiply(frames, tables.cos, &re, inner: w, columns: b)
        multiply(frames, tables.sin, &im, inner: w, columns: b)
        for i in 0..<re.count { re[i] = re[i] * re[i] + im[i] * im[i] }
        multiply(re, tables.filters, &out, inner: b, columns: m)
        for i in 0..<out.count { out[i] = (max(log10f(max(out[i], 1e-10)), 1.5 - 8) + 4) / 4 }
        return out
    }

    private static func makeTables(melBins: Int) -> Tables {
        var c = [Float](repeating: 0, count: bins * window), s = c
        for n in 0..<window {
            let hann = 0.5 * (1 - Foundation.cos(2 * .pi * Double(n) / Double(window)))
            for k in 0..<bins {
                let a = 2 * .pi * Double(k * n % window) / Double(window)
                c[n * bins + k] = Float(hann * Foundation.cos(a))
                s[n * bins + k] = Float(hann * Foundation.sin(a))
            }
        }
        // Slaney scale: linear below 1 kHz, logarithmic above. Each triangle has unit area.
        let step = log(6.4) / 27.0
        let top = 15 + log(8.0) / step   // 8 kHz
        let edges = (0..<melBins + 2).map { i -> Double in
            let mel = top * Double(i) / Double(melBins + 1)
            return mel < 15 ? 200 * mel / 3 : 1000 * exp(step * (mel - 15))
        }
        var f = [Float](repeating: 0, count: melBins * bins)
        for m in 0..<melBins {
            let (lo, mid, hi) = (edges[m], edges[m + 1], edges[m + 2])
            for k in 0..<bins {
                let hz = Double(k) * 8000 / Double(bins - 1)
                let v = min((hz - lo) / (mid - lo), (hi - hz) / (hi - mid))
                f[k * melBins + m] = Float(max(0, v) * 2 / (hi - lo))
            }
        }
        return Tables(cos: c, sin: s, filters: f, melBins: melBins)
    }
}
