import Foundation
import XCTest
@testable import ChatporteurCore

/// Nano's original 4-bit experts come from the SSD, and a long prompt chunk reads each one once instead of once per 8 tokens.
/// Neither the chunk size nor where the experts come from may change a bit of the result.
final class OriginalPromptChunkTests: XCTestCase {
    private static let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("original-chunks-\(UUID().uuidString)")
    /// The weights in memory, where they are aligned like packed ones and take the same kernels, and the pack.
    private static let made = Result { () throws -> (store: MemoryWeightStore, packed: String) in
        let cfg = PromptChunkTests.cfg, store = MemoryWeightStore(context: TS.ctx)
        for (key, e) in PromptChunkTests.store.entries where key.hasPrefix("mtp.") || !key.contains(".mlp.switch_mlp.") {
            try store.add(key, dtype: e.dtype, shape: e.shape, bytes: UnsafeRawBufferPointer(start: e.buffer.contents(), count: e.buffer.length))
        }
        var rng = SplitMix64(seed: 5)
        for spec in cfg.layerSpecs where spec.isMoE {
            let p = "model.layers.\(spec.index).mlp.switch_mlp"
            try SyntheticCheckpoint.mxfp4(store, "\(p).w1", rows: cfg.moeIntermediateSize, cols: cfg.moeLatentSize,
                                          experts: cfg.nRoutedExperts, scaleExp: 121, rng: &rng)
            try SyntheticCheckpoint.mxfp4(store, "\(p).w2", rows: cfg.moeLatentSize, cols: cfg.moeIntermediateSize,
                                          experts: cfg.nRoutedExperts, scaleExp: 119, rng: &rng)
        }
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        try store.writeSafetensors(path: tmp.path + "/model.safetensors")
        try JSONEncoder().encode(cfg).write(to: tmp.appendingPathComponent("config.json"))
        let packed = tmp.path + "/packed"
        XCTAssertTrue(PackedExperts.allMXFP4(try PackedExperts.packCheckpoint(modelDirectory: tmp.path, to: packed)))
        return (store, packed)
    }

    override class func tearDown() { try? FileManager.default.removeItem(at: tmp) }

    private func makeEngine(chunk: Int, streamed: Bool) throws -> MistralEngine {
        let (store, pack) = try Self.made.get()
        var o = EngineOptions()
        o.maxContext = 4_096
        o.prefillChunkRows = chunk; o.streamedPrefillChunkRows = chunk
        o.lmHeadPasses = 4
        o.pinResidency = false
        if streamed { o.packedExpertsDirectory = pack; o.hotSlots = 16; o.coldSlots = 12 }   // several groups of experts per chunk
        let e = streamed ? try MistralEngine.load(modelDirectory: Self.tmp.path, options: o, context: TS.ctx)
            : try MistralEngine(config: PromptChunkTests.cfg, weights: store, options: o, context: TS.ctx)
        XCTAssertEqual(e.chunkRows, chunk)
        XCTAssertEqual(e.streamedLayerCount > 0, streamed)
        return e
    }

    private func tokens(_ n: Int, seed: UInt64) -> [Int] {
        var r = SplitMix64(seed: seed)
        return (0..<n).map { _ in Int(r.next() % 512) }
    }

    private func check(chunk: Int, streamed: Bool) throws {
        let short = try makeEngine(chunk: 32, streamed: false), long = try makeEngine(chunk: chunk, streamed: streamed)
        for n in [chunk - 1, chunk, chunk + 37, 2_048 + chunk / 2 + 5] {
            let ids = tokens(n, seed: UInt64(n))
            short.reset(); long.reset()
            XCTAssertEqual(try short.forwardArgmax(ids), try long.forwardArgmax(ids), "chunk \(chunk), \(n) tokens")
            PromptChunkTests.assertSameState(long, short, lastRows: (PromptChunkTests.lastRow(long, n), PromptChunkTests.lastRow(short, n)),
                                             "chunk \(chunk), \(n) tokens")
        }
    }

    func testResidentChunksLeaveTheSameState() throws { try check(chunk: 256, streamed: false) }
    func testStreamedChunksOf32And96LeaveTheSameState() throws { for chunk in [32, 96] { try check(chunk: chunk, streamed: true) } }
    func testStreamedChunksOf256LeaveTheSameState() throws { try check(chunk: 256, streamed: true) }
    func testStreamedChunksOf1024LeaveTheSameState() throws { try check(chunk: 1_024, streamed: true) }

    func testRepliesMatchAndLongChunksReadLess() throws {
        let short = try makeEngine(chunk: 32, streamed: true), long = try makeEngine(chunk: 256, streamed: true)
        let resident = try makeEngine(chunk: 32, streamed: false), ids = tokens(600, seed: 9)
        for mtp in [true, false] {
            var o = GenerationOptions(maxTokens: 24, useMTP: mtp)
            o.stopOnEOS = false
            o.usePrefixCache = false
            let want = try resident.generateTokens(prompt: ids, options: o).tokens
            let a = try short.generateTokens(prompt: ids, options: o), b = try long.generateTokens(prompt: ids, options: o)
            XCTAssertEqual(a.tokens, want, "32, draft layer \(mtp)")
            XCTAssertEqual(b.tokens, want, "256, draft layer \(mtp)")
            XCTAssertLessThan(b.telemetry.streamedBytes, a.telemetry.streamedBytes / 2)
        }
    }

    /// A budget that fits the model but not the buffers of long chunks still loads, with chunks of 8.
    func testTightBudgetFallsBackToShortChunks() throws {
        let pack = try Self.made.get().packed, cfg = PromptChunkTests.cfg, context = 1 << 20
        let m = try PackedManifest.load(directory: pack), records = m.layers.values.reduce(0) { $0 + $1.recordBytes }
        let cold = PackedExperts.defaultColdSlots(config: cfg, manifest: m, maxRows: 32)
        let kv = cfg.kvCacheBytes(maxContext: context, includeMTP: true, maxRows: 32, fp8: cfg.supportsFP8Cache)
        // A context this long puts the headroom above its 2 GiB minimum, where the chunk buffers count.
        let short = PackedExperts.headroomBytes(forKVCacheBytes: kv)
        let long = PackedExperts.headroomBytes(forKVCacheBytes: kv, chunkBytes: cfg.longChunkBytes(rows: 1_024))
        XCTAssertGreaterThan(long, short)
        let model = try PackedExperts.nonStreamedBytes(in: Self.tmp.path, streamedLayers: m.layerIndices) + (cold + 16) * records
        func chunk(_ bytes: Int) throws -> Int {
            var o = EngineOptions()
            o.maxContext = context
            o.packedExpertsDirectory = pack
            o.pinResidency = false
            o.earlyLayerBoost = 1
            o.ramBudgetGB = Double(bytes) / Double(1 << 30)
            return try MistralEngine.load(modelDirectory: Self.tmp.path, options: o, context: TS.ctx).chunkRows
        }
        XCTAssertEqual(try chunk(model + long + 4_096), 1_024)
        XCTAssertEqual(try chunk(model + (short + long) / 2), 8)
        XCTAssertThrowsError(try chunk(model + short - (64 << 20)))
    }
}
