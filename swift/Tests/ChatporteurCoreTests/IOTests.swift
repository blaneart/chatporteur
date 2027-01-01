import Darwin
import Foundation
import XCTest
@testable import ChatporteurCore

final class IOTests: XCTestCase {
    var tmp: String!

    override func setUp() {
        tmp = NSTemporaryDirectory() + "mfswift-\(UUID().uuidString)"
        try? FileManager.default.createDirectory(atPath: tmp, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(atPath: tmp) }

    // MARK: safetensors

    func testSafetensorsSingleFileAndShardedIndex() throws {
        let a: [Float] = (0..<1000).map { Float($0) * 0.5 }
        let b: [UInt16] = (0..<300).map { BF16.fromFloat(Float($0) - 7.25) }
        let c: [UInt32] = (0..<77).map { UInt32($0) &* 2_654_435_761 }
        let d: [UInt8] = (0..<33).map { UInt8($0) }
        let e: [Int32] = [-5, 7, 1 << 30]
        func data<T>(_ x: [T]) -> Data { x.withUnsafeBytes { Data($0) } }
        let s1 = tmp + "/model-00001-of-00002.safetensors", s2 = tmp + "/model-00002-of-00002.safetensors"
        try SafetensorsWriter.write([
            .init(name: "language_model.model.a", dtype: .f32, shape: [10, 100], data: data(a)),
            .init(name: "language_model.model.b", dtype: .bf16, shape: [300], data: data(b)),
            .init(name: "vision_tower.patch_conv.weight", dtype: .f32, shape: [4], data: data([Float](repeating: 1, count: 4))),
        ], to: s1, dataStartModulo: 0) // F32 bindings need 16-byte alignment (float4 loads) to stay zero-copy
        try SafetensorsWriter.write([
            .init(name: "language_model.lm_head.weight", dtype: .u32, shape: [7, 11], data: data(c)),
            .init(name: "language_model.x.ids", dtype: .i32, shape: [3], data: data(e)),
            .init(name: "language_model.x.scales", dtype: .u8, shape: [33], data: data(d)),
        ], to: s2)
        let wm: [String: String] = ["language_model.model.a": "model-00001-of-00002.safetensors",
                                    "language_model.model.b": "model-00001-of-00002.safetensors",
                                    "vision_tower.patch_conv.weight": "model-00001-of-00002.safetensors",
                                    "language_model.lm_head.weight": "model-00002-of-00002.safetensors",
                                    "language_model.x.scales": "model-00002-of-00002.safetensors",
                                    "language_model.x.ids": "model-00002-of-00002.safetensors"]
        try JSONSerialization.data(withJSONObject: ["metadata": ["total_size": 1], "weight_map": wm])
            .write(to: URL(fileURLWithPath: tmp + "/model.safetensors.index.json"))

        let r = try SafetensorsReader(path: tmp)
        XCTAssertEqual(r.tensors.count, 5)
        XCTAssertEqual(r.skippedTensorCount, 1)
        XCTAssertEqual(r.metadata["format"], "mlx")
        XCTAssertEqual(try r.floats("model.a"), a)
        XCTAssertEqual(try r.floats("model.b"), b.map(BF16.toFloat))
        XCTAssertEqual(try r.info("lm_head.weight").shape, [7, 11])
        XCTAssertEqual(Array(UnsafeBufferPointer(start: try r.rawPointer("lm_head.weight").assumingMemoryBound(to: UInt32.self), count: 77)), c)
        XCTAssertEqual(Array(UnsafeBufferPointer(start: try r.rawPointer("x.scales").assumingMemoryBound(to: UInt8.self), count: 33)), d)
        XCTAssertEqual(Array(UnsafeBufferPointer(start: try r.rawPointer("x.ids").assumingMemoryBound(to: Int32.self), count: 3)), e)

        // zero-copy MTLBuffer view: the GPU sees the mmap'd bytes through a page-aligned no-copy buffer
        let ref = try r.bufferRef("model.a", context: TS.ctx)
        XCTAssertEqual(r.copiedBytes, 0)
        XCTAssertEqual(Int(bitPattern: ref.buffer.contents()) % MetalContext.pageSize, 0)
        XCTAssertEqual(ref.buffer.length % MetalContext.pageSize, 0)
        let out = TS.zeros(1000)
        try TS.ctx.run { e in try e.add(a: ref, b: ref, out: out, count: 1000) }
        XCTAssertEqual(TS.read(out, 1000), a.map { $0 * 2 })

        // single-file path
        let single = try SafetensorsReader(path: s2)
        XCTAssertEqual(single.tensors.count, 3)
    }

    // MARK: misaligned (MLX-style) shards

    /// Apple GPUs silently mask the low address bits of misaligned loads (no fault, wrong bytes). This is why a
    /// zero-copy binding of a tensor at an odd file offset produced NaN embeddings on the real checkpoint.
    func testGPUMasksMisalignedBindingOffsets() throws {
        let words: [UInt32] = (0..<64).map { UInt32($0) &* 0x0101_0101 &+ 0x0302_0100 }
        let src = TS.bufU32(words)
        let p = src.buffer.contents().assumingMemoryBound(to: UInt8.self)
        // reinterpret the bytes starting at offset 1 as the "tensor"
        let expected = (0..<16).map { i in (0..<4).reduce(UInt32(0)) { $0 | UInt32(p[1 + i * 4 + $1]) << (8 * UInt32($1)) } }
        let out = TS.zeros(16)
        try TS.ctx.run { e in
            try e.copyRows(src: BufferRef(src.buffer, offset: 1), dst: out, rows: 1, cols: 16, srcStride: 16, dstStride: 16)
        }
        let got = Array(UnsafeBufferPointer(start: out.pointer(as: UInt32.self), count: 16))
        XCTAssertNotEqual(got, expected, "misaligned bindings are expected to read masked (wrong) addresses on Apple GPUs")
        XCTAssertEqual(got, Array(words.prefix(16)), "the GPU reads from the aligned-down address")
    }

    /// Tensors at misaligned file offsets (MLX writes unpadded headers) must be bound through aligned copies, with
    /// bit-identical kernel results; aligned shards must stay zero-copy.
    func testMisalignedShardTensorsAreBoundThroughAlignedCopies() throws {
        let O = 24, IN = 256
        let q8 = TS.AffineMat(rows: O, cols: IN, bits: 8, amp: 0.1, seed: 5)
        let dense = TS.randn(O * IN, amp: 0.2, seed: 6).map(BF16.fromFloat)
        let norm: [Float] = [0.25, -1.5, 3]
        func data<T>(_ x: [T]) -> Data { x.withUnsafeBytes { Data($0) } }
        let entries: [SafetensorsWriter.Entry] = [
            .init(name: "language_model.a.norm", dtype: .f32, shape: [3], data: data(norm)),  // 12 bytes: shifts the rest
            .init(name: "language_model.p.weight", dtype: .u32, shape: [O, IN / 4], data: data(q8.words)),
            .init(name: "language_model.p.scales", dtype: .bf16, shape: [O, IN / 64], data: data(q8.scales)),
            .init(name: "language_model.p.biases", dtype: .bf16, shape: [O, IN / 64], data: data(q8.biases)),
            .init(name: "language_model.q.weight", dtype: .bf16, shape: [O, IN], data: data(dense)),
        ]
        let x = TS.randn(2 * IN, seed: 7)
        var ref: [Float] = []
        for r in 0..<2 { ref += TS.matvec(q8.dequant(), rows: O, cols: IN, Array(x[(r * IN)..<((r + 1) * IN)])) }
        var refDense: [Float] = []
        for r in 0..<2 { refDense += TS.matvec(dense.map(BF16.toFloat), rows: O, cols: IN, Array(x[(r * IN)..<((r + 1) * IN)])) }

        for modulo in [1, 2, 3, 5, 13] {
            let path = tmp + "/mis\(modulo).safetensors"
            try SafetensorsWriter.write(entries, to: path, dataStartModulo: modulo)
            let r = try SafetensorsReader(path: path)
            let shard = try XCTUnwrap(r.shards.values.first)
            XCTAssertEqual(shard.dataStart % 16, modulo)
            XCTAssertNotEqual(try r.info("p.weight").fileOffset % 4, 0, "test setup: weight must be misaligned")
            XCTAssertFalse(r.isZeroCopyShard(shard.path.components(separatedBy: "/").last!))
            let store = SafetensorsWeightStore(reader: r, context: TS.ctx)
            let lin = try Linear.load(store, "p", context: TS.ctx)
            let den = try Linear.load(store, "q", context: TS.ctx)
            for b in [lin.weight, den.weight] {
                XCTAssertEqual(b.offset % 16, 0)
                XCTAssertNil(shard.existingBuffer, "a copied shard must never be wrapped / pinned as well")
            }
            if case .affine(_, let sc, let bi) = lin.kind {
                XCTAssertEqual(sc.offset % 2, 0); XCTAssertEqual(bi.offset % 2, 0)
            }
            XCTAssertGreaterThan(r.copiedBytes, q8.words.count * 4)
            XCTAssertEqual(try store.floats("a.norm"), norm)
            let o = TS.zeros(2 * O), od = TS.zeros(2 * O)
            try TS.ctx.run { e in
                try lin.encode(e, x: TS.buf(x), out: o, rows: 2)
                try den.encode(e, x: TS.buf(x), out: od, rows: 2)
            }
            TS.assertClose(TS.read(o, 2 * O), ref, "q8 projection from misaligned shard (data start % 16 = \(modulo))")
            TS.assertClose(TS.read(od, 2 * O), refDense, "bf16 projection from misaligned shard (data start % 16 = \(modulo))")
            // prefetch is idempotent and the bound buffers are reported for residency pinning
            XCTAssertEqual(try r.prefetchAlignedCopies(context: TS.ctx), 0)
            XCTAssertEqual(store.allBuffers.count, r.copiedTensorCount)
        }

        // Spec-padded header + no odd-sized tensors: everything aligned -> pure zero-copy.
        let path = tmp + "/aligned.safetensors"
        try SafetensorsWriter.write(Array(entries.dropFirst()), to: path)
        let r = try SafetensorsReader(path: path)
        let store = SafetensorsWeightStore(reader: r, context: TS.ctx)
        let lin = try Linear.load(store, "p", context: TS.ctx)
        XCTAssertEqual(r.copiedBytes, 0)
        XCTAssertNotNil(r.shards.values.first?.existingBuffer)
        XCTAssertTrue(lin.weight.buffer === r.shards.values.first?.existingBuffer)
        let o = TS.zeros(2 * O)
        try TS.ctx.run { e in try lin.encode(e, x: TS.buf(x), out: o, rows: 2) }
        TS.assertClose(TS.read(o, 2 * O), ref, "q8 projection zero-copy")
    }

    /// Prefetch copies exactly what `bufferRef` would copy, in parallel, skipping CPU-decoded F32 / 1-D BF16 tensors.
    func testPrefetchAlignedCopiesMatchesLazyBinding() throws {
        func data<T>(_ x: [T]) -> Data { x.withUnsafeBytes { Data($0) } }
        let big: [UInt32] = (0..<(1 << 16)).map { UInt32($0) &* 2_654_435_761 }
        let entries: [SafetensorsWriter.Entry] = [
            .init(name: "language_model.n.weight", dtype: .bf16, shape: [64], data: data([UInt16](repeating: 0x3F80, count: 64))),
            .init(name: "language_model.v", dtype: .f32, shape: [3], data: data([Float](repeating: 1, count: 3))),
            .init(name: "language_model.w1.weight", dtype: .u32, shape: [256, 256], data: data(big)),
            .init(name: "language_model.w2.weight", dtype: .u32, shape: [256, 256], data: data(big.reversed())),
            .init(name: "language_model.skip.weight", dtype: .u32, shape: [4], data: data([UInt32](repeating: 9, count: 4))),
        ]
        let path = tmp + "/pf.safetensors"
        try SafetensorsWriter.write(entries, to: path, dataStartModulo: 3)
        let r = try SafetensorsReader(path: path)
        XCTAssertThrowsError(try r.prefetchAlignedCopies(context: TS.ctx, isCancelled: { true })) {
            XCTAssertTrue($0 is CancellationError)
        }
        XCTAssertEqual(r.copiedTensorCount, 0, "a cancelled load keeps nothing")
        let n = try r.prefetchAlignedCopies(context: TS.ctx, threads: 4) { !$0.hasPrefix("skip.") }
        XCTAssertEqual(n, 2 * big.count * 4, "only the two U32 matrices are prefetched")
        XCTAssertEqual(r.copiedTensorCount, 2)
        let w1 = try r.bufferRef("w1.weight", context: TS.ctx), w2 = try r.bufferRef("w2.weight", context: TS.ctx)
        XCTAssertEqual(Array(UnsafeBufferPointer(start: w1.pointer(as: UInt32.self), count: big.count)), big)
        XCTAssertEqual(Array(UnsafeBufferPointer(start: w2.pointer(as: UInt32.self), count: big.count)), Array(big.reversed()))
        _ = try r.bufferRef("skip.weight", context: TS.ctx) // lazily copied on demand
        XCTAssertEqual(r.copiedTensorCount, 3)
        XCTAssertNil(r.shards.values.first?.existingBuffer)
    }

    // MARK: F_RDADVISE / packed experts / streamer

    func makeExpertSources(E: Int, I: Int, L: Int, seed: UInt64) -> (TS.AffineMat, TS.AffineMat) {
        (TS.AffineMat(rows: I, cols: L, bits: 2, experts: E, amp: 0.2, seed: seed),
         TS.AffineMat(rows: L, cols: I, bits: 2, experts: E, amp: 0.05, seed: seed + 1))
    }

    func testRDAdviseAndNoCache() throws {
        let p = tmp + "/blob.bin"
        try Data(count: 1 << 20).write(to: URL(fileURLWithPath: p))
        let fd = open(p, O_RDONLY)
        defer { close(fd) }
        XCTAssertTrue(RDAdvice.advise(fd: fd, offset: 0, length: 1 << 20))
        XCTAssertTrue(RDAdvice.advise(fd: fd, offset: 4096 * 3, length: 4096))
        XCTAssertTrue(RDAdvice.setNoCache(fd: fd))
        XCTAssertTrue(RDAdvice.setReadAhead(fd: fd, false))
    }

    func testPackedExpertsLayoutStreamerRoundTrip() throws {
        let E = 12, I = 256, L = 128
        let (w1, w2) = makeExpertSources(E: E, I: I, L: L, seed: 5)
        let srcs: [(String, TensorDType, [Int], Data)] = [
            ("w1.weight", .u32, [E, I, L / 16], w1.words.withUnsafeBytes { Data($0) }),
            ("w1.scales", .bf16, [E, I, L / 64], w1.scales.withUnsafeBytes { Data($0) }),
            ("w1.biases", .bf16, [E, I, L / 64], w1.biases.withUnsafeBytes { Data($0) }),
            ("w2.weight", .u32, [E, L, I / 16], w2.words.withUnsafeBytes { Data($0) }),
            ("w2.scales", .bf16, [E, L, I / 64], w2.scales.withUnsafeBytes { Data($0) }),
            ("w2.biases", .bf16, [E, L, I / 64], w2.biases.withUnsafeBytes { Data($0) }),
        ]
        let dir = tmp + "/packed_experts"
        var lay: PackedLayer!
        try withExtendedLifetime(srcs) {
            let nsd = srcs.map { $0.3 as NSData }
            let sources = zip(srcs, nsd).map { s, d in
                PackedExpertsWriter.Source(name: s.0, dtype: s.1, shape: s.2, bytes: d.bytes, byteCount: d.length)
            }
            lay = try PackedExpertsWriter.layout(layerIdx: 3, sources: sources, mode: "affine", bits: 2, groupSize: 64)
            try PackedExpertsWriter.writeLayer(lay, sources: sources, directory: dir)
            try PackedManifest(layers: [3: lay], source: "test").save(directory: dir)
        }
        XCTAssertEqual(lay.recordBytes % 4096, 0)
        XCTAssertEqual(lay.payloadBytes, srcs.reduce(0) { $0 + $1.3.count } / E)
        XCTAssertEqual(lay.inputDims, L)
        XCTAssertEqual(lay.hiddenDims, I)
        XCTAssertEqual(lay.segments.map(\.name), PackedExperts.segmentOrder)

        // manifest JSON uses the Python snake_case schema
        let json = try String(contentsOfFile: dir + "/manifest.json", encoding: .utf8)
        XCTAssertTrue(json.contains("\"record_bytes\""))
        XCTAssertTrue(json.contains("\"mfpack\""))
        let m = try PackedManifest.load(directory: dir)
        XCTAssertEqual(m.layer(3), lay)
        let size = try FileManager.default.attributesOfItem(atPath: dir + "/" + lay.file)[.size] as! Int
        XCTAssertEqual(size, E * lay.recordBytes)

        for noCache in [true, false] {
            let st = try PreadExpertStreamer(directory: dir, noCache: noCache)
            let slab = try ExpertSlab(context: TS.ctx, layout: lay, slots: 4)
            st.prefetch(layer: 3, experts: [9, 2, 5])
            try st.load(layer: 3, jobs: [(9, 0), (2, 3), (5, 1)], into: slab)
            XCTAssertEqual(st.stats.reads, 3)
            XCTAssertEqual(st.stats.bytes, 3 * lay.recordBytes)
            for (e, s) in [(9, 0), (2, 3), (5, 1)] {
                for seg in lay.segments {
                    let src = srcs.first { $0.0 == seg.name }!.3
                    let got = Data(bytes: slab.pointer(slot: s) + seg.offset, count: seg.nbytes)
                    XCTAssertEqual(got, src.subdata(in: (e * seg.nbytes)..<((e + 1) * seg.nbytes)), "\(seg.name) expert \(e)")
                }
            }
            // the slab is directly consumable by the fused MoE kernels
            let x = TS.randn(L, seed: 9)
            let h = TS.zeros(I), o = TS.zeros(L)
            let rec = lay.recordBytes
            try TS.ctx.run { e in
                try e.affine2ReLU2W1(x: TS.buf(x), weight: slab.segmentRef("w1.weight")!, scales: slab.segmentRef("w1.scales")!,
                                     biases: slab.segmentRef("w1.biases")!, indices: TS.bufI32([3]), scores: TS.buf([1]), out: h,
                                     inDim: L, outDim: I, topK: 1, nTok: 1, limit: 16, wStride: rec / 4, sStride: rec / 2)
                try e.affine2W2WeightedSum(h: h, weight: slab.segmentRef("w2.weight")!, scales: slab.segmentRef("w2.scales")!,
                                           biases: slab.segmentRef("w2.biases")!, indices: TS.bufI32([3]), scores: TS.buf([1]), out: o,
                                           inDim: I, outDim: L, topK: 1, nTok: 1, wStride: rec / 4, sStride: rec / 2)
            }
            let hv = TS.matvec(w1.dequant(expert: 2), rows: I, cols: L, x).map { TS.relu2c($0, 16) }
            TS.assertClose(TS.read(o, L), TS.matvec(w2.dequant(expert: 2), rows: L, cols: I, hv), rtol: 3e-3, atol: 2e-3, "slab MoE")
        }
    }

    // MARK: LFRU

    func testLFRUKeepsEveryMissInPlaceOfTheLeastUsedExpert() {
        let c = LFRUExpertCache(numExperts: 16, numSlots: 3)
        var r = c.access([1, 2])
        XCTAssertEqual(r.slot, [-1, -1])
        XCTAssertEqual(r.promoted, [0, 1], "empty slots first")
        for _ in 0..<5 { XCTAssertEqual(c.access([1]).slot, [0]) }
        XCTAssertEqual(c.access([7]).promoted, [2])
        // One use is enough to get in, whatever the others have done. Expert 2 was used once, longest ago.
        r = c.access([8])
        XCTAssertEqual(r.promoted, [1])
        XCTAssertEqual(r.evicted, [2])
        XCTAssertEqual(c.access([1, 7, 8]).slot, [0, 2, 1], "all three are cached now")
        // Six uses outlast newer single uses, but not forever.
        for e in 9..<13 { _ = c.access([e]) }
        XCTAssertEqual(c.slot(of: 1), 0)
        for _ in 0..<40 { _ = c.access([14]); _ = c.access([15]) }
        _ = c.access([13])
        XCTAssertEqual(c.slot(of: 1), -1)
        let m = c.snapshot
        XCTAssertEqual(m.hits + m.misses, 2 + 5 + 1 + 1 + 3 + 4 + 80 + 1)
        XCTAssertEqual(m.promotions, m.misses, "nothing was read and thrown away")
        XCTAssertEqual(m.evictions, m.promotions - 3)
        XCTAssertEqual(m.residentExperts, 3)
    }

    func testLFRUScoreCountsRecentRounds() {
        let c = LFRUExpertCache(numExperts: 4, numSlots: 2)
        _ = c.access([0])
        XCTAssertEqual(c.score(of: 0), 1, accuracy: 1e-12)
        _ = c.access([0, 1])
        XCTAssertEqual(c.score(of: 0), 1.98, accuracy: 1e-12)
        _ = c.access([1])
        XCTAssertEqual(c.score(of: 0), 1.98 * 0.98, accuracy: 1e-12)
        for _ in 0..<2_000 { _ = c.access([1]) }
        XCTAssertEqual(c.score(of: 1), 50, accuracy: 1e-6)
    }

    /// The cache raises the value of new uses instead of lowering every score, and rescales now and then. Over enough
    /// rounds for several rescales it must make the same choices as the plain definition.
    func testLFRUMatchesItsDefinitionOverManyRounds() {
        let experts = 48, slots = 12
        let c = LFRUExpertCache(numExperts: experts, numSlots: slots)
        var score = [Double](repeating: 0, count: experts)
        var held = [Int](repeating: -1, count: slots)
        var rng = SplitMix64(seed: 9)
        for round in 0..<8_000 {
            // Uneven popularity whose favorites drift, as in real routing.
            var used: [Int] = []
            while used.count < 5 {
                let u = Double(rng.uniform())
                let e = (Int(u * u * Double(experts)) + round / 200) % experts
                if !used.contains(e) { used.append(e) }
            }
            for e in 0..<experts { score[e] *= 0.98 }
            for e in used { score[e] += 1 }
            for e in used where !held.contains(e) {
                if let free = held.firstIndex(of: -1) { held[free] = e; continue }
                let lowest = held.indices.filter { !used.contains(held[$0]) }.min { score[held[$0]] < score[held[$1]] }
                held[lowest!] = e
            }
            _ = c.access(used)
            guard (0..<slots).map({ c.expert(in: $0) }) == held else { return XCTFail("different experts after round \(round)") }
        }
    }

    func testLFRUPinnedSlotsAreNotEvictedWithinStep() {
        let c = LFRUExpertCache(numExperts: 8, numSlots: 2)
        _ = c.access([0, 1])
        let r = c.access([0, 1, 5])
        XCTAssertEqual(r.slot, [0, 1, -1])
        XCTAssertEqual(r.promoted[2], -1, "both slots pinned in this step")
        XCTAssertEqual(c.expert(in: 0), 0)
        XCTAssertEqual(c.expert(in: 1), 1)
    }

    func testStreamedExpertLayerHotColdTiers() throws {
        let E = 10, I = 128, L = 64
        let (w1, w2) = makeExpertSources(E: E, I: I, L: L, seed: 77)
        let dir = tmp + "/pe"
        let blobs: [(String, TensorDType, [Int], [UInt8])] = [
            ("w1.weight", .u32, [E, I, L / 16], w1.words.withUnsafeBytes { Array($0) }),
            ("w1.scales", .bf16, [E, I, L / 64], w1.scales.withUnsafeBytes { Array($0) }),
            ("w1.biases", .bf16, [E, I, L / 64], w1.biases.withUnsafeBytes { Array($0) }),
            ("w2.weight", .u32, [E, L, I / 16], w2.words.withUnsafeBytes { Array($0) }),
            ("w2.scales", .bf16, [E, L, I / 64], w2.scales.withUnsafeBytes { Array($0) }),
            ("w2.biases", .bf16, [E, L, I / 64], w2.biases.withUnsafeBytes { Array($0) }),
        ]
        try blobs.map(\.3).withUnsafeBufferPointersHack { ptrs in
            let sources = zip(blobs, ptrs).map { b, p in
                PackedExpertsWriter.Source(name: b.0, dtype: b.1, shape: b.2, bytes: p, byteCount: b.3.count)
            }
            let lay = try PackedExpertsWriter.layout(layerIdx: 0, sources: sources, mode: "affine", bits: 2, groupSize: 64)
            try PackedExpertsWriter.writeLayer(lay, sources: sources, directory: dir)
            try PackedManifest(layers: [0: lay]).save(directory: dir)
        }
        let st = try PreadExpertStreamer(directory: dir)
        let layer = try StreamedExpertLayer(context: TS.ctx, streamer: st, layer: 0, hotSlots: 2, coldSlots: 3)
        let s1 = try layer.resolve(expertIds: [4, 6, 8])
        XCTAssertEqual(Set(s1.prefix(2)), Set([0, 1]), "first two fill the hot tier")
        XCTAssertGreaterThanOrEqual(Int(s1[2]), 2, "third goes to a cold staging slot")
        let rec = layer.slab.recordBytes
        for (e, s) in zip([4, 6, 8], s1) {
            let seg = layer.slab.layout.segment("w2.weight")!
            let got = Data(bytes: layer.slab.pointer(slot: Int(s)) + seg.offset, count: seg.nbytes)
            XCTAssertEqual(got, Data(blobs[3].3[(e * seg.nbytes)..<((e + 1) * seg.nbytes)]))
            XCTAssertEqual(rec % 4096, 0)
        }
        let s2 = try layer.resolve(expertIds: [4, 6])
        XCTAssertEqual(s2, Array(s1.prefix(2)), "hot hits keep their slots")
        XCTAssertEqual(layer.cache.snapshot.hits, 2)
    }

    func testPlanResolveOrdersByRouterWeightAndDecodeHitsDecay() throws {
        let E = 10, I = 128, L = 64
        let (w1, w2) = makeExpertSources(E: E, I: I, L: L, seed: 88)
        let dir = tmp + "/pe_weight"
        let blobs: [(String, TensorDType, [Int], [UInt8])] = [
            ("w1.weight", .u32, [E, I, L / 16], w1.words.withUnsafeBytes { Array($0) }),
            ("w1.scales", .bf16, [E, I, L / 64], w1.scales.withUnsafeBytes { Array($0) }),
            ("w1.biases", .bf16, [E, I, L / 64], w1.biases.withUnsafeBytes { Array($0) }),
            ("w2.weight", .u32, [E, L, I / 16], w2.words.withUnsafeBytes { Array($0) }),
            ("w2.scales", .bf16, [E, L, I / 64], w2.scales.withUnsafeBytes { Array($0) }),
            ("w2.biases", .bf16, [E, L, I / 64], w2.biases.withUnsafeBytes { Array($0) }),
        ]
        try blobs.map(\.3).withUnsafeBufferPointersHack { ptrs in
            let sources = zip(blobs, ptrs).map { b, p in
                PackedExpertsWriter.Source(name: b.0, dtype: b.1, shape: b.2, bytes: p, byteCount: b.3.count)
            }
            let lay = try PackedExpertsWriter.layout(layerIdx: 0, sources: sources, mode: "affine", bits: 2, groupSize: 64)
            try PackedExpertsWriter.writeLayer(lay, sources: sources, directory: dir)
            try PackedManifest(layers: [0: lay]).save(directory: dir)
        }
        let st = try PreadExpertStreamer(directory: dir)
        let layer = try StreamedExpertLayer(context: TS.ctx, streamer: st, layer: 0, hotSlots: 2, coldSlots: 3)
        // Before any loads, 2 empty hot slots absorb 2 of 4 unique misses -> only 2 cold slots needed.
        XCTAssertEqual(layer.maxColdStagingNeeded(for: [1, 2, 3, 4]), 2)
        // Expert 9 appears last with the highest weight (0.8), expert 5 second-highest (0.5): they must claim hot slots [0, 1].
        let slots = try layer.resolve(expertIds: [1, 2, 5, 9], scores: [0.05, 0.10, 0.50, 0.80])
        XCTAssertEqual(Set([slots[2], slots[3]]), Set([0, 1]), "highest-weight experts must claim hot slots first")
        XCTAssertGreaterThanOrEqual(Int(slots[0]), 2, "lowest-weight experts fall to cold staging")
        XCTAssertGreaterThanOrEqual(Int(slots[1]), 2)

        // Rounds the GPU routed by itself count too: expert 9 was hit in each of the three, expert 5 in none.
        let nine = layer.cache.score(of: 9), five = layer.cache.score(of: 5)
        layer.cache.recordResidentHits([(slot: layer.cache.slot(of: 9), hits: 20)], rounds: 3)
        let three = 0.98 * 0.98 * 0.98
        XCTAssertEqual(layer.cache.score(of: 9), nine * three + 1 + 0.98 + 0.98 * 0.98, accuracy: 1e-9)
        XCTAssertEqual(layer.cache.score(of: 5), five * three, accuracy: 1e-9)
    }

    func testPlanResolveWavesWarmFractionAndPrefetcherSplit() throws {
        let E = 16, I = 128, L = 64
        let (w1, w2) = makeExpertSources(E: E, I: I, L: L, seed: 99)
        let dir = tmp + "/pe_waves"
        let blobs: [(String, TensorDType, [Int], [UInt8])] = [
            ("w1.weight", .u32, [E, I, L / 16], w1.words.withUnsafeBytes { Array($0) }),
            ("w1.scales", .bf16, [E, I, L / 64], w1.scales.withUnsafeBytes { Array($0) }),
            ("w1.biases", .bf16, [E, I, L / 64], w1.biases.withUnsafeBytes { Array($0) }),
            ("w2.weight", .u32, [E, L, I / 16], w2.words.withUnsafeBytes { Array($0) }),
            ("w2.scales", .bf16, [E, L, I / 64], w2.scales.withUnsafeBytes { Array($0) }),
            ("w2.biases", .bf16, [E, L, I / 64], w2.biases.withUnsafeBytes { Array($0) }),
        ]
        var layout: PackedLayer!
        try blobs.map(\.3).withUnsafeBufferPointersHack { ptrs in
            let sources = zip(blobs, ptrs).map { b, p in
                PackedExpertsWriter.Source(name: b.0, dtype: b.1, shape: b.2, bytes: p, byteCount: b.3.count)
            }
            layout = try PackedExpertsWriter.layout(layerIdx: 0, sources: sources, mode: "affine", bits: 2, groupSize: 64)
            try PackedExpertsWriter.writeLayer(layout, sources: sources, directory: dir)
            try PackedManifest(layers: [0: layout]).save(directory: dir)
        }
        let st = try PreadExpertStreamer(directory: dir)
        // Test planResolveWaves with a SharedColdSlab (coldSlots=3) and 4 hot slots (2 pre-warmed -> warmFraction 0.5)
        let shared3 = try SharedColdSlab(context: TS.ctx, recordBytes: layout.recordBytes, slots: 3)
        let layer = try StreamedExpertLayer(context: TS.ctx, streamer: st, layer: 0, hotSlots: 4, coldSlots: 3, sharedColdSlab: shared3)
        XCTAssertEqual(layer.warmFraction, 0.0, accuracy: 1e-9)

        // Pre-warm 2 of 4 hot slots -> warmFraction = 0.50
        _ = try layer.resolve(expertIds: [2, 5])
        XCTAssertEqual(layer.warmFraction, 0.5, accuracy: 1e-9)

        // Request 12 slots: 11 unique active experts (2 hot hits [2,5] + 2 empty-hot promos + 7 cold misses -> 3 waves) + 1 zero-score slot
        let ids: [Int32]    = [14, 2, 11, 9, 0, 7, 14, 13, 3, 8, 5, 1, 12]
        let scores: [Float] = [0.2, 0.4, 0.1, 0.3, 0.0, 0.25, 0.15, 0.2, 0.5, 0.1, 0.35, 0.05, 0.08]
        let waves = layer.planResolveWaves(expertIds: ids, scores: scores)
        XCTAssertEqual(layer.warmFraction, 1.0, accuracy: 1e-9)
        XCTAssertEqual(waves.count, 3, "7 cold misses over 3 coldSlots requires 3 waves (3+3+1)")

        // Every active index appears in EXACTLY ONE wave; zero-score index 4 is -1 in every wave.
        var covered = [Int](repeating: 0, count: ids.count)
        for (wi, w) in waves.enumerated() {
            XCTAssertEqual(w.slots.count, ids.count)
            XCTAssertEqual(w.slots[4], -1, "zero-score slot must be -1 in wave \(wi)")
            let coldJobs = w.jobs.filter(\.isCold)
            XCTAssertLessThanOrEqual(coldJobs.count, 3)
            // Cold jobs must be in ascending expertId (ascending LBA) order
            let coldExperts = coldJobs.map(\.expert)
            XCTAssertEqual(coldExperts, coldExperts.sorted(), "wave \(wi) cold jobs must be sorted by ascending expertId")
            if wi > 0 {
                XCTAssertTrue(w.jobs.allSatisfy(\.isCold), "wave \(wi) must only contain cold jobs")
            }
            for i in 0..<ids.count where w.slots[i] >= 0 {
                covered[i] += 1
            }
        }
        for i in 0..<ids.count {
            XCTAssertEqual(covered[i], scores[i] > 0 ? 1 : 0, "slot \(i) must be covered exactly once iff active")
        }

        // With a staging slab, the layer's own slots come first, and the rest alternates between the slab's two halves.
        let own = try StreamedExpertLayer(context: TS.ctx, streamer: st, layer: 0, hotSlots: 4, coldSlots: 1)
        _ = try own.resolve(expertIds: [2, 5])
        let staged = own.planResolveWaves(expertIds: ids, scores: scores, staging: 3)
        XCTAssertEqual(staged.count, 4, "the layer's slots, then 7 cold misses by 3")
        XCTAssertTrue(staged[0].jobs.allSatisfy { !$0.isCold } && staged[0].slots.allSatisfy { $0 < 4 })
        XCTAssertEqual(staged.dropFirst().map { $0.jobs.map(\.slot) }, [[0, 1, 2], [3, 4, 5], [0]])
        XCTAssertTrue(staged.dropFirst().allSatisfy { $0.jobs.allSatisfy(\.isCold) })
        for i in 0..<ids.count {
            XCTAssertEqual(staged.filter { $0.slots[i] >= 0 }.count, scores[i] > 0 ? 1 : 0, "slot \(i)")
            for w in staged.dropFirst() where w.slots[i] >= 0 {
                XCTAssertEqual(w.jobs.first { $0.slot == Int(w.slots[i]) }?.expert, Int(ids[i]))
            }
        }

        // Verify SelfSpecPrefetcher 80-slot Region A/B split (20 fallback / 60 prefetch) and priority diagnostics
        let shared80 = try SharedColdSlab(context: TS.ctx, recordBytes: layout.recordBytes, slots: 80)
        let pf = try XCTUnwrap(SelfSpecPrefetcher(streamer: st, coldSlab: shared80, numLayers: 4))
        XCTAssertEqual(pf.fallbackSlots, 20)
        XCTAssertEqual(pf.prefetchSlots, 60)
        pf.beginRound()
        pf.enqueue(layer: 0, experts: [6, 7], highPriority: false)
        pf.enqueue(layer: 0, experts: [1, 2], highPriority: true)
        pf.stopAndWait()
        let d = pf.diagnostics
        XCTAssertEqual(d.highPriorityEnqueued, 2)
        XCTAssertEqual(d.normalPriorityEnqueued, 2)
        XCTAssertFalse(pf.isRunning)
    }

    func testPrefetchedExpertsTakingEmptyHotSlotsNeverOverflowStaging() throws {
        let E = 64, I = 128, L = 64
        let (w1, w2) = makeExpertSources(E: E, I: I, L: L, seed: 7)
        let dir = tmp + "/pe_staging"
        let blobs: [(String, TensorDType, [Int], [UInt8])] = [
            ("w1.weight", .u32, [E, I, L / 16], w1.words.withUnsafeBytes { Array($0) }),
            ("w1.scales", .bf16, [E, I, L / 64], w1.scales.withUnsafeBytes { Array($0) }),
            ("w1.biases", .bf16, [E, I, L / 64], w1.biases.withUnsafeBytes { Array($0) }),
            ("w2.weight", .u32, [E, L, I / 16], w2.words.withUnsafeBytes { Array($0) }),
            ("w2.scales", .bf16, [E, L, I / 64], w2.scales.withUnsafeBytes { Array($0) }),
            ("w2.biases", .bf16, [E, L, I / 64], w2.biases.withUnsafeBytes { Array($0) }),
        ]
        var layout: PackedLayer!
        try blobs.map(\.3).withUnsafeBufferPointersHack { ptrs in
            let sources = zip(blobs, ptrs).map { b, p in
                PackedExpertsWriter.Source(name: b.0, dtype: b.1, shape: b.2, bytes: p, byteCount: b.3.count)
            }
            layout = try PackedExpertsWriter.layout(layerIdx: 0, sources: sources, mode: "affine", bits: 2, groupSize: 64)
            try PackedExpertsWriter.writeLayer(layout, sources: sources, directory: dir)
            try PackedManifest(layers: [0: layout]).save(directory: dir)
        }
        let st = try PreadExpertStreamer(directory: dir)
        let shared = try SharedColdSlab(context: TS.ctx, recordBytes: layout.recordBytes, slots: 104)
        let pf = try XCTUnwrap(SelfSpecPrefetcher(streamer: st, coldSlab: shared, numLayers: 4))
        XCTAssertEqual(pf.fallbackSlots, 26)
        // 30 unpredicted misses don't fit, however many hot slots are empty: 10 prefetched experts can fill those.
        XCTAssertFalse(pf.canStage(unpredictedMisses: 30))
        XCTAssertTrue(pf.canStage(unpredictedMisses: 26))

        // The largest accepted count must plan without throwing in the worst case: this round needs every cached expert, so
        // none can be evicted, and prefetched experts outrank every other miss.
        let layer = try StreamedExpertLayer(context: TS.ctx, streamer: st, layer: 0, hotSlots: 20, coldSlots: 104,
                                            sharedColdSlab: shared)
        let cached = Array(0..<11), ready = Array(20..<30), unpredicted = Array(30..<56)
        _ = try layer.resolve(expertIds: cached.map(Int32.init))
        let plan = try layer.planResolvePrefetched(
            expertIds: (cached + ready + unpredicted).map(Int32.init), scores: (0..<47).map { 1 - Float($0) * 0.01 },
            prefetchedReady: Dictionary(uniqueKeysWithValues: ready.enumerated().map { ($1, pf.fallbackSlots + $0) }),
            prefetchedInFlight: [:], coldCap: pf.fallbackSlots)
        XCTAssertEqual(plan.jobs.filter(\.isCold).count, 26)
        XCTAssertTrue(plan.jobs.allSatisfy { !$0.isCold || $0.slot < pf.fallbackSlots })

        // A plan that doesn't fit loads nothing, so none of its experts may count as resident.
        let small = try StreamedExpertLayer(context: TS.ctx, streamer: st, layer: 0, hotSlots: 2, coldSlots: 3)
        XCTAssertThrowsError(try small.planResolve(expertIds: (0..<6).map(Int32.init)))
        XCTAssertEqual(small.residentExpertsByHeat(), [])
        XCTAssertEqual(small.warmFraction, 0)
    }

    func testHeadersThatDoNotMatchTheFileAreRejected() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        func write(_ name: String, _ tensor: String, shape: [Int], offsets: [Int]) throws -> String {
            let entry: [String: Any] = ["dtype": "BF16", "shape": shape, "data_offsets": offsets]
            let header = try JSONSerialization.data(withJSONObject: [tensor: entry])
            var d = withUnsafeBytes(of: UInt64(header.count).littleEndian) { Data($0) }
            d += header + Data(count: 16)
            let url = dir.appendingPathComponent(name)
            try d.write(to: url)
            return url.path
        }
        XCTAssertNoThrow(try SafetensorsReader(path: write("a.safetensors", "w", shape: [2, 4], offsets: [0, 16])))
        for (shape, offsets) in [([2, 5], [0, 16]), ([1 << 40, 1 << 40], [0, 16]), ([-2, -4], [0, 16]), ([2, 4], [-16, 0]),
                                 ([2, 4], [16, 0]), ([2, 8], [0, 32])] {
            XCTAssertThrowsError(try SafetensorsReader(path: write("a.safetensors", "w", shape: shape, offsets: offsets)), "\(shape) \(offsets)")
        }
        // The optional vision file is left out instead, so that text still works.
        _ = try write("a.safetensors", "w", shape: [2, 4], offsets: [0, 16])
        let vision = "vision_tower.ln_pre.weight"
        _ = try write("vision.safetensors", vision, shape: [2, 4], offsets: [-16, 0])
        try Data(#"{"weight_map":{"w":"a.safetensors"}}"#.utf8).write(to: dir.appendingPathComponent("model.safetensors.index.json"))
        XCTAssertNil(try SafetensorsReader(path: dir.path).visionInfo(vision))
        _ = try write("vision.safetensors", vision, shape: [2, 4], offsets: [0, 16])
        XCTAssertNotNil(try SafetensorsReader(path: dir.path).visionInfo(vision))
    }
}

extension Array where Element == [UInt8] {
    /// Run `body` with stable raw pointers to every inner array.
    func withUnsafeBufferPointersHack<R>(_ body: ([UnsafeRawPointer]) throws -> R) rethrows -> R {
        let copies = map { a -> UnsafeMutableRawPointer in
            let p = UnsafeMutableRawPointer.allocate(byteCount: Swift.max(1, a.count), alignment: 16)
            a.withUnsafeBytes { if let b = $0.baseAddress { p.copyMemory(from: b, byteCount: a.count) } }
            return p
        }
        defer { copies.forEach { $0.deallocate() } }
        return try body(copies.map { UnsafeRawPointer($0) })
    }
}
