import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

final class VoxtralTests: XCTestCase {
    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent("voxtral-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: directory) }

    // MARK: Audio

    func testMelFramesDoNotDependOnHowAudioArrives() {
        let audio = TS.randn(16_000, amp: 0.3, seed: 1)
        var whole = VoxtralMel(leadingSilence: 1280)
        let expected = whole.push(audio)
        XCTAssertEqual(expected.count / 128, (200 + 1280 + 16_000 - 400) / 160 + 1)
        var parts = VoxtralMel(leadingSilence: 1280), got: [Float] = [], at = 0
        for size in [1, 159, 160, 161, 4000, 399, 7000, 4120] {
            got += parts.push(Array(audio[at..<at + size]))
            at += size
        }
        XCTAssertEqual(at, audio.count)
        TS.assertClose(got, expected, rtol: 1e-5, atol: 1e-5)
    }

    func testMelPutsAToneInItsBand() {
        let tone = (0..<8000).map { Float(0.5 * sin(2 * .pi * 1000 * Double($0) / 16_000)) }
        var mel = VoxtralMel(leadingSilence: 0)
        let frames = mel.push(tone), frame = Array(frames[20 * 128..<21 * 128])
        // 1 kHz is mel 15 of 45.2456, so it falls on band 15 / 45.2456 * 129 - 1.
        XCTAssertEqual(Double(frame.indices.max { frame[$0] < frame[$1] }!), 41.8, accuracy: 1)
        var silent = VoxtralMel(leadingSilence: 0)
        for v in silent.push([Float](repeating: 0, count: 4000)) { XCTAssertEqual(v, (1.5 - 8 + 4) / 4, accuracy: 1e-6) }
    }

    func testReadsAndResamplesAudioFiles() throws {
        // One second of a stereo 48 kHz tone as 16-bit WAV.
        var pcm = Data()
        for i in 0..<48_000 {
            let v = Int16(8000 * sin(2 * .pi * 440 * Double(i) / 48_000))
            for _ in 0..<2 { withUnsafeBytes(of: v.littleEndian) { pcm.append(contentsOf: $0) } }
        }
        func le<T: FixedWidthInteger>(_ v: T) -> Data { withUnsafeBytes(of: v.littleEndian) { Data($0) } }
        var wav = Data("RIFF".utf8)
        wav += le(UInt32(36 + pcm.count))
        wav += Data("WAVEfmt ".utf8)
        wav += le(UInt32(16))
        for v: UInt16 in [1, 2] { wav += le(v) }                    // PCM, stereo
        for v: UInt32 in [48_000, 192_000] { wav += le(v) }
        for v: UInt16 in [4, 16] { wav += le(v) }
        wav += Data("data".utf8)
        wav += le(UInt32(pcm.count))
        wav += pcm
        let url = directory.appendingPathComponent("tone.wav")
        try wav.write(to: url)
        let samples = try AudioFileReader.samples(path: url.path)
        XCTAssertEqual(Double(samples.count), 16_000, accuracy: 64)
        let middle = samples[4000..<12_000]
        XCTAssertEqual(Double(middle.max()!), 8000.0 / 32768, accuracy: 0.01)
        let crossings = zip(middle, middle.dropFirst()).filter { $0 < 0 && $1 >= 0 }.count
        XCTAssertEqual(Double(crossings), 220, accuracy: 2)

        let text = directory.appendingPathComponent("note.wav")
        try Data("not audio".utf8).write(to: text)
        XCTAssertThrowsError(try AudioFileReader.samples(path: text.path))
        XCTAssertThrowsError(try AudioFileReader.samples(path: directory.appendingPathComponent("missing.wav").path))
    }

    // MARK: Text

    func testHoldsBackUnfinishedCharacters() {
        var a = UTF8Assembler()
        XCTAssertEqual(a.push([0x63, 0x61, 0x66, 0xC3]), "caf")
        XCTAssertEqual(a.push([0xA9]), "é")
        XCTAssertEqual(a.push([0xF0, 0x9F]), "")
        XCTAssertEqual(a.push([0x90, 0x88]), "🐈")
        XCTAssertEqual(a.push([0xE2, 0x82]), "")
        XCTAssertEqual(a.finish(), "\u{FFFD}")
        XCTAssertEqual(a.finish(), "")
        XCTAssertEqual(a.push([0x80, 0x41]), "\u{FFFD}A", "a stray byte doesn't block what follows")
    }

    // MARK: Kernels

    func testAttentionMatchesTheCPUWhenTheCacheWrapsAround() throws {
        let ctx = try MetalContext(sharing: TS.ctx, extraSource: VoxtralShaderSource.source)
        // (heads, kvHeads, headDim) as in the encoder and the decoder.
        for (heads, kvHeads, dim) in [(4, 4, 64), (4, 1, 128)] {
            let window = 37, rows = 5, capacity = window + rows, total = 3 * capacity + 2
            let q = TS.randn(total * heads * dim, seed: 2), k = TS.randn(total * kvHeads * dim, seed: 3)
            let v = TS.randn(total * kvHeads * dim, seed: 4)
            let half = { (n: Int) in BufferRef(try ctx.makeBuffer(length: n * 2)) }
            let keys = try half(kvHeads * capacity * dim), values = try half(kvHeads * capacity * dim)
            var base = 0
            while base < total {
                let n = min(rows, total - base)
                func part(_ a: [Float], _ h: Int) -> BufferRef { TS.buf(Array(a[base * h * dim..<(base + n) * h * dim])) }
                let out = TS.zeros(n * heads * dim)
                let p = VoxtralEngine.AttentionParams(
                    heads: UInt32(heads), kvHeads: UInt32(kvHeads), headDim: UInt32(dim), capacity: UInt32(capacity),
                    base: UInt32(base), window: UInt32(window), scale: 0.05)
                try ctx.run { ke in
                    try ke.use("vox_cache_store")
                    ke.setParams(p, 2)
                    for (s, t) in [(part(k, kvHeads), keys), (part(v, kvHeads), values)] {
                        ke.set(s, 0); ke.set(t, 1)
                        ke.grid(dim, kvHeads, n, tg: dim)
                    }
                    try ke.use("vox_attention")
                    ke.set(part(q, heads), 0); ke.set(keys, 1); ke.set(values, 2); ke.set(out, 3); ke.setParams(p, 4)
                    ke.groups(heads, n, threads: 512)
                }
                var expected: [Float] = []
                for r in base..<base + n {
                    for h in 0..<heads {
                        let kh = h / (heads / kvHeads), seen = max(0, r - window + 1)...r
                        var scores: [Float] = []
                        for i in seen {
                            var dot: Float = 0
                            for d in 0..<dim { dot += q[(r * heads + h) * dim + d] * k[(i * kvHeads + kh) * dim + d] }
                            scores.append(dot * 0.05)
                        }
                        let top = scores.max()!
                        let weights: [Float] = scores.map { exp($0 - top) }
                        let sum: Float = weights.reduce(0, +)
                        for d in 0..<dim {
                            var value: Float = 0
                            for (i, w) in zip(seen, weights) { value += w * v[(i * kvHeads + kh) * dim + d] }
                            expected.append(value / sum)
                        }
                    }
                }
                TS.assertClose(TS.read(out, n * heads * dim), expected, rtol: 5e-3, atol: 2e-3, "heads \(heads) base \(base)")
                base += n
            }
        }
    }

    // MARK: Conversion

    func testQuantizedGroupsStayCloseToTheWeights() {
        let rows = 6, cols = 128
        var w = TS.randn(rows * cols, amp: 0.2, seed: 5)
        for i in 0..<64 { w[i] = 0.25 }                     // a group of equal values
        for i in 64..<128 { w[i] = i == 70 ? 3 : 0 }        // an outlier
        let raw = w.map(BF16.fromFloat)
        for bits in [4, 8] {
            let q = raw.withUnsafeBytes { VoxtralConverter.quantize($0.baseAddress!, rows: rows, cols: cols, bits: bits) }
            XCTAssertEqual(q.words.count, rows * cols * bits / 8)
            XCTAssertEqual(q.scales.count, rows * cols / 64 * 2)
            func value(_ i: Int) -> Float {
                func half(_ d: Data) -> Float { d.withUnsafeBytes { BF16.toFloat($0.load(fromByteOffset: i / 64 * 2, as: UInt16.self)) } }
                let code = bits == 8 ? q.words[i] : q.words[i / 2] >> (i % 2 * 4) & 15
                return half(q.scales) * Float(code) + half(q.biases)
            }
            for i in 0..<64 { XCTAssertEqual(value(i), 0.25) }
            XCTAssertEqual(value(70), 3, accuracy: 0.02)
            for g in 2..<rows * cols / 64 {
                let r = g * 64..<(g + 1) * 64, range = w[r].max()! - w[r].min()!
                // Rounding the scale to BF16 costs up to 1/512 of the range on top of half a step.
                let step = range / Float(1 << bits - 1)
                for i in r { XCTAssertEqual(value(i), w[i], accuracy: step * 0.75 + range / 256, "\(bits) bits") }
            }
        }
    }

    /// A tiny random model in the layout of Mistral's checkpoint.
    private func writeModel() throws -> URL {
        let dir = directory.appendingPathComponent("full")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let params: [String: Any] = [
            "dim": 128, "n_layers": 2, "head_dim": 128, "hidden_dim": 192, "n_heads": 4, "n_kv_heads": 2, "vocab_size": 256,
            "sliding_window": 60, "ada_rms_norm_t_cond_dim": 32, "norm_eps": 1e-5, "rope_theta": 1e6,
            "multimodal": ["whisper_model_args": [
                "encoder_args": ["dim": 64, "n_layers": 2, "head_dim": 64, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 2,
                                 "sliding_window": 50, "norm_eps": 1e-5, "rope_theta": 1e6,
                                 "audio_encoding_args": ["sampling_rate": 16000, "num_mel_bins": 128, "hop_length": 160, "window_size": 400]],
                "downsample_args": ["downsample_factor": 4]]],
        ]
        try JSONSerialization.data(withJSONObject: params).write(to: dir.appendingPathComponent("params.json"))
        let vocab = (0..<216).map { ["token_bytes": Data([UInt8(33 + $0 % 90)]).base64EncodedString()] }
        try JSONSerialization.data(withJSONObject: ["config": ["default_num_special_tokens": 40, "default_vocab_size": 256], "vocab": vocab])
            .write(to: dir.appendingPathComponent("tekken.json"))

        var entries: [SafetensorsWriter.Entry] = [], seed: UInt64 = 10
        func add(_ name: String, _ shape: [Int], around center: Float = 0, amp: Float) {
            seed += 1
            let v = TS.randn(shape.reduce(1, *), amp: amp, seed: seed).map { BF16.fromFloat($0 + center) }
            entries.append(.init(name: name, dtype: .bf16, shape: shape, data: v.withUnsafeBytes { Data($0) }))
        }
        func layer(_ p: String, dim: Int, inner: Int, kv: Int, hidden: Int) {
            add(p + "attention_norm.weight", [dim], around: 1, amp: 0.1); add(p + "ffn_norm.weight", [dim], around: 1, amp: 0.1)
            add(p + "attention.wq.weight", [inner, dim], amp: 0.2); add(p + "attention.wk.weight", [kv, dim], amp: 0.2)
            add(p + "attention.wv.weight", [kv, dim], amp: 0.2); add(p + "attention.wo.weight", [dim, inner], amp: 0.2)
            add(p + "feed_forward.w1.weight", [hidden, dim], amp: 0.2); add(p + "feed_forward.w2.weight", [dim, hidden], amp: 0.2)
            add(p + "feed_forward.w3.weight", [hidden, dim], amp: 0.2)
        }
        let mm = "mm_streams_embeddings.embedding_module.", audio = mm + "whisper_encoder."
        add(audio + "conv_layers.0.conv.weight", [64, 128, 3], amp: 0.1); add(audio + "conv_layers.0.conv.bias", [64], amp: 0.1)
        add(audio + "conv_layers.1.conv.weight", [64, 64, 3], amp: 0.1); add(audio + "conv_layers.1.conv.bias", [64], amp: 0.1)
        add(audio + "transformer.norm.weight", [64], around: 1, amp: 0.1)
        for i in 0..<2 {
            let p = audio + "transformer.layers.\(i)."
            layer(p, dim: 64, inner: 128, kv: 128, hidden: 128)
            for (n, d) in [("attention.wq", 128), ("attention.wv", 128), ("attention.wo", 64), ("feed_forward.w2", 64)] {
                add(p + n + ".bias", [d], amp: 0.1)
            }
            layer("layers.\(i).", dim: 128, inner: 512, kv: 256, hidden: 192)
            add("layers.\(i).ada_rms_norm_t_cond.0.weight", [32, 128], amp: 0.1)
            add("layers.\(i).ada_rms_norm_t_cond.2.weight", [128, 32], amp: 0.1)
        }
        add("norm.weight", [128], around: 1, amp: 0.1)
        add(mm + "audio_language_projection.0.weight", [128, 256], amp: 0.2)
        add(mm + "audio_language_projection.2.weight", [128, 128], amp: 0.2)
        add(mm + "tok_embeddings.weight", [256, 128], amp: 0.3)
        try SafetensorsWriter.write(entries, to: dir.appendingPathComponent("consolidated.safetensors").path)
        return dir
    }

    private func transcribe(_ engine: VoxtralEngine, _ audio: [Float], chunk: Int) throws -> (text: String, tokens: Int) {
        let stream = try VoxtralStream(engine: engine)
        var text = ""
        for at in stride(from: 0, to: audio.count, by: chunk) { text += try stream.feed(Array(audio[at..<min(at + chunk, audio.count)])) }
        text += try stream.finish()
        XCTAssertEqual(try stream.finish(), "", "finishing twice adds nothing")
        return (text, stream.stats.tokens)
    }

    func testTheSameAudioGivesTheSameTextInAnyChunks() throws {
        let engine = try VoxtralEngine(directory: writeModel().path, base: TS.ctx)
        let audio = TS.randn(90_000, amp: 0.2, seed: 6)   // 5.6 s: longer than both windows
        let whole = try transcribe(engine, audio, chunk: audio.count)
        XCTAssertGreaterThan(whole.text.count, 10)
        for chunk in [1600, 7001] {
            let parts = try transcribe(engine, audio, chunk: chunk)
            XCTAssertEqual(parts.text, whole.text, "chunks of \(chunk)")
        }
    }

    func testTwoRecordingsCanShareAnEngine() throws {
        let engine = try VoxtralEngine(directory: writeModel().path, base: TS.ctx)
        let a = TS.randn(40_000, amp: 0.2, seed: 7), b = TS.randn(40_000, amp: 0.05, seed: 8)
        let alone = try (transcribe(engine, a, chunk: 8000).text, transcribe(engine, b, chunk: 8000).text)
        let first = try VoxtralStream(engine: engine), second = try VoxtralStream(engine: engine)
        var x = "", y = ""
        for at in stride(from: 0, to: 40_000, by: 8000) {
            x += try first.feed(Array(a[at..<at + 8000])); y += try second.feed(Array(b[at..<at + 8000]))
        }
        x += try first.finish(); y += try second.finish()
        XCTAssertEqual(x, alone.0)
        XCTAssertEqual(y, alone.1)
    }

    func testConvertsACheckpointThatLoads() throws {
        let full = try writeModel(), small = directory.appendingPathComponent("small")
        var last = 0.0
        try VoxtralConverter.convert(from: full.path, to: small.path) { last = $0 }
        XCTAssertEqual(last, 1, accuracy: 1e-9)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: small.path).sorted(),
                       ["model.safetensors", "params.json", "tekken.json"])
        let reader = try SafetensorsReader(path: small.appendingPathComponent("model.safetensors").path)
        for name in reader.tensorNames { XCTAssertFalse(reader.needsAlignedCopy(name), name) }
        let store = SafetensorsWeightStore(reader: reader, context: TS.ctx), mm = "mm_streams_embeddings.embedding_module."
        for (name, bits) in [(mm + "tok_embeddings", 8), (mm + "whisper_encoder.transformer.layers.0.attention.wq", 8),
                             ("layers.1.feed_forward.w2", 4), (mm + "audio_language_projection.0", 16)] {
            XCTAssertEqual(try Linear.load(store, name, context: TS.ctx).bits, bits, name)
        }
        let engine = try VoxtralEngine(directory: small.path, base: TS.ctx)
        XCTAssertGreaterThan(try transcribe(engine, TS.randn(30_000, amp: 0.2, seed: 9), chunk: 30_000).tokens, 10)

        XCTAssertThrowsError(try VoxtralConverter.convert(from: full.path, to: small.path, bits: .init(decoder: 5)))
        XCTAssertThrowsError(try VoxtralConverter.convert(from: small.path, to: directory.appendingPathComponent("again").path),
                             "a converted checkpoint can't be converted again")
    }

    func testRejectsIncompleteCheckpoints() throws {
        XCTAssertThrowsError(try VoxtralEngine(directory: directory.path, base: TS.ctx))
        let dir = try writeModel()
        try FileManager.default.removeItem(at: dir.appendingPathComponent("consolidated.safetensors"))
        XCTAssertThrowsError(try VoxtralEngine(directory: dir.path, base: TS.ctx))
    }
}
