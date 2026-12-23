import Foundation

/// Converts Mistral's full-size Voxtral checkpoint to 4-bit weights. Tensor names stay the same, so one loader reads both.
///
/// Matrices of the transformer layers and the token embedding, which is also the output head, become 4-bit or 8-bit in
/// groups of 64, in the layout the engine's kernels read. Convolutions, the audio projection, norms and biases stay BF16.
public enum VoxtralConverter {
    static let group = 64

    /// Bits per weight (4 or 8) of the three parts that are quantized.
    ///
    /// The defaults give 3.0 GiB. On 24 clips in French and English they made 68, 61 and 48 word errors at delays of 480,
    /// 960 and 2400 ms, against 86, 77 and 57 with 4 bits everywhere (2.4 GiB). Either change alone didn't help at 480 ms.
    public struct Bits: Sendable {
        public var encoder, decoder, embedding: Int
        public init(encoder: Int = 8, decoder: Int = 4, embedding: Int = 8) {
            self.encoder = encoder; self.decoder = decoder; self.embedding = embedding
        }
        /// nil for tensors that stay BF16.
        func of(_ name: String, _ shape: [Int]) -> Int? {
            guard shape.count == 2, shape[1] % group == 0, name.hasSuffix(".weight") else { return nil }
            if name.hasSuffix("tok_embeddings.weight") { return embedding }
            guard name.contains(".attention.") || name.contains(".feed_forward.") else { return nil }
            return name.contains("whisper_encoder") ? encoder : decoder
        }
    }

    /// - Parameter progress: fraction done, called after every tensor.
    public static func convert(from source: String, to destination: String, bits: Bits = Bits(),
                               progress: ((Double) -> Void)? = nil) throws {
        guard [bits.encoder, bits.decoder, bits.embedding].allSatisfy({ $0 == 4 || $0 == 8 }) else {
            throw VoxtralError.checkpoint("weights can be 4-bit or 8-bit")
        }
        _ = try VoxtralConfig.load(directory: source)
        let fm = FileManager.default
        let reader = try SafetensorsReader(path: (source as NSString).appendingPathComponent("consolidated.safetensors"),
                                           skipVision: false, stripLanguagePrefix: false)
        let names = reader.tensorNames
        guard !names.isEmpty, try names.allSatisfy({ try reader.info($0).dtype == .bf16 }) else {
            throw VoxtralError.checkpoint("\(source) is not Mistral's full-size checkpoint")
        }

        struct Part { let name: String; let dtype: TensorDType; let shape: [Int]; let bytes: Int }
        var plan: [(source: String, bits: Int?, parts: [Part])] = []
        for name in names {
            let t = try reader.info(name)
            if let b = bits.of(name, t.shape) {
                let (rows, cols) = (t.shape[0], t.shape[1]), base = String(name.dropLast(".weight".count))
                plan.append((name, b, [
                    Part(name: name, dtype: .u32, shape: [rows, cols * b / 32], bytes: rows * cols * b / 8),
                    Part(name: base + ".scales", dtype: .bf16, shape: [rows, cols / group], bytes: rows * cols / group * 2),
                    Part(name: base + ".biases", dtype: .bf16, shape: [rows, cols / group], bytes: rows * cols / group * 2),
                ]))
            } else {
                plan.append((name, nil, [Part(name: name, dtype: .bf16, shape: t.shape, bytes: t.byteCount)]))
            }
        }
        var header: [String: Any] = ["__metadata__": ["format": "chatporteur-voxtral",
                                                    "bits": "\(bits.encoder)/\(bits.decoder)/\(bits.embedding)"]]
        var offset = 0
        for part in plan.flatMap(\.parts) {
            header[part.name] = ["dtype": part.dtype.rawValue, "shape": part.shape, "data_offsets": [offset, offset + part.bytes]]
            offset += part.bytes
        }
        var head = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        while (8 + head.count) % 64 != 0 { head.append(0x20) }   // kernels read misaligned tensors wrongly

        // Write under a temporary name, so an interrupted conversion never looks like a model.
        try fm.createDirectory(atPath: destination, withIntermediateDirectories: true)
        let final = URL(fileURLWithPath: destination).appendingPathComponent("model.safetensors")
        let partial = final.appendingPathExtension("partial")
        guard fm.createFile(atPath: partial.path, contents: nil) else {
            throw VoxtralError.checkpoint("cannot write to \(destination)")
        }
        let handle = try FileHandle(forWritingTo: partial)
        defer { try? handle.close() }
        var length = UInt64(head.count).littleEndian
        try handle.write(contentsOf: Data(bytes: &length, count: 8) + head)
        var done = 0
        let total = reader.totalBytes
        for (name, b, parts) in plan {
            try Task.checkCancellation()
            let t = try reader.info(name)
            let raw = try reader.rawPointer(name)
            if let b {
                let q = quantize(raw, rows: t.shape[0], cols: t.shape[1], bits: b)
                for data in [q.words, q.scales, q.biases] { try handle.write(contentsOf: data) }
            } else {
                try handle.write(contentsOf: Data(bytes: raw, count: t.byteCount))
            }
            reader.releasePages([t])
            done += t.byteCount
            progress?(Double(done) / Double(total))
        }
        try handle.synchronize()
        for file in ["params.json", "tekken.json"] {
            let to = (destination as NSString).appendingPathComponent(file)
            if fm.fileExists(atPath: to) { try fm.removeItem(atPath: to) }
            try fm.copyItem(atPath: (source as NSString).appendingPathComponent(file), toPath: to)
        }
        if fm.fileExists(atPath: final.path) { try fm.removeItem(at: final) }
        try fm.moveItem(at: partial, to: final)
    }

    /// `w ≈ scale * q + bias` per group of 64, with 4-bit `q` packed low nibble first and 8-bit `q` as bytes.
    static func quantize(_ raw: UnsafeRawPointer, rows: Int, cols: Int, bits: Int = 4) -> (words: Data, scales: Data, biases: Data) {
        let groups = cols / group
        let top = Float(1 << bits - 1)
        var words = Data(count: rows * cols * bits / 8), scales = Data(count: rows * groups * 2), biases = scales
        words.withUnsafeMutableBytes { w in
            scales.withUnsafeMutableBytes { s in
                biases.withUnsafeMutableBytes { b in
                    nonisolated(unsafe) let (w, s, b, raw) = (w, s, b, raw)
                    DispatchQueue.concurrentPerform(iterations: rows) { r in
                        withUnsafeTemporaryAllocation(of: Float.self, capacity: group) { x in
                            withUnsafeTemporaryAllocation(of: Float.self, capacity: group) { q in
                                for g in 0..<groups {
                                    let at = r * cols + g * group
                                    for i in 0..<group {
                                        x[i] = BF16.toFloat(raw.loadUnaligned(fromByteOffset: (at + i) * 2, as: UInt16.self))
                                    }
                                    let (scale, bias) = fit(x, q, top)
                                    if bits == 8 {
                                        for i in 0..<group { w[at + i] = UInt8(q[i]) }
                                    } else {
                                        for i in stride(from: 0, to: group, by: 2) {
                                            w[(at + i) / 2] = UInt8(q[i]) | UInt8(q[i + 1]) << 4
                                        }
                                    }
                                    s.storeBytes(of: scale, toByteOffset: (r * groups + g) * 2, as: UInt16.self)
                                    b.storeBytes(of: bias, toByteOffset: (r * groups + g) * 2, as: UInt16.self)
                                }
                            }
                        }
                    }
                }
            }
        }
        return (words, scales, biases)
    }

    /// Picks the BF16 scale and bias for one group and leaves the codes in `q`. It starts from the full range, then
    /// alternates between codes and a least-squares fit, and keeps the smallest error.
    private static func fit(_ x: UnsafeMutableBufferPointer<Float>, _ q: UnsafeMutableBufferPointer<Float>,
                            _ top: Float) -> (UInt16, UInt16) {
        var lo = x[0], hi = x[0]
        for v in x { lo = min(lo, v); hi = max(hi, v) }
        var scale = (hi - lo) / top, bias = lo
        var best = (error: Float.infinity, scale: UInt16(0), bias: BF16.fromFloat(lo))
        for _ in 0..<4 {
            let s16 = BF16.fromFloat(scale), b16 = BF16.fromFloat(bias)
            let s = BF16.toFloat(s16), b = BF16.toFloat(b16)
            guard s > 0, s.isFinite else { break }
            encode(x, q, s, b, top)
            var error: Float = 0, sq: Float = 0, sqq: Float = 0, sx: Float = 0, sqx: Float = 0
            for i in 0..<group {
                let e = x[i] - (s * q[i] + b)
                error += e * e; sq += q[i]; sqq += q[i] * q[i]; sx += x[i]; sqx += q[i] * x[i]
            }
            if error < best.error { best = (error, s16, b16) }
            let n = Float(group), det = n * sqq - sq * sq
            guard det > 0 else { break }
            scale = (n * sqx - sq * sx) / det
            bias = (sx - scale * sq) / n
        }
        encode(x, q, BF16.toFloat(best.scale), BF16.toFloat(best.bias), top)
        return (best.scale, best.bias)
    }

    private static func encode(_ x: UnsafeMutableBufferPointer<Float>, _ q: UnsafeMutableBufferPointer<Float>,
                               _ scale: Float, _ bias: Float, _ top: Float) {
        guard scale > 0 else { for i in 0..<group { q[i] = 0 }; return }   // all values equal
        let inverse = 1 / scale
        for i in 0..<group { q[i] = min(top, max(0, ((x[i] - bias) * inverse).rounded())) }
    }
}
