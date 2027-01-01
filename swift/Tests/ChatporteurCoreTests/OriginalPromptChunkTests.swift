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

    private func makeEngine(chunk: Int, streamed: Bool, pairs: Bool = false, staging: Int = 7, milestones: [Int]? = nil) throws -> MistralEngine {
        let (store, pack) = try Self.made.get()
        var o = EngineOptions()
        o.maxContext = 4_096
        o.prefillChunkRows = chunk; o.streamedPrefillChunkRows = chunk
        o.lmHeadPasses = 4
        o.pinResidency = false
        o.pairPromptChunks = pairs
        o.promptStagingSlots = staging   // several groups of experts per chunk
        if let milestones { o.checkpointMilestones = milestones }
        if streamed { o.packedExpertsDirectory = pack; o.hotSlots = 16; o.coldSlots = 12 }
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
        for overlap in [true, false] {
            for mtp in [true, false] {
                var o = GenerationOptions(maxTokens: 24, useMTP: mtp)
                o.stopOnEOS = false
                o.usePrefixCache = false
                o.asyncExpertOverlap = overlap
                let want = try resident.generateTokens(prompt: ids, options: o).tokens
                let a = try short.generateTokens(prompt: ids, options: o), b = try long.generateTokens(prompt: ids, options: o)
                XCTAssertEqual(a.tokens, want, "32, overlap \(overlap), draft layer \(mtp)")
                XCTAssertEqual(b.tokens, want, "256, overlap \(overlap), draft layer \(mtp)")
                XCTAssertLessThan(b.telemetry.streamedBytes, a.telemetry.streamedBytes / 2)
            }
        }
    }

    // MARK: Reads that overlap the GPU's work

    /// Experts are read while attention runs. Which of the two finishes first must not change a bit, for one-token steps,
    /// short blocks and long chunks, and for any size of the staging buffer.
    func testOverlapLeavesTheSameState() throws {
        for (chunk, staging) in [(256, 1), (256, 7), (256, 64), (32, 7)] {
            let plain = try makeEngine(chunk: chunk, streamed: true, staging: staging)
            let overlapped = try makeEngine(chunk: chunk, streamed: true, staging: staging)
            plain.asyncExpertOverlap = false
            XCTAssertTrue(overlapped.asyncExpertOverlap)
            XCTAssertEqual(overlapped.promptStaging?.perHalf, chunk > 32 ? staging : nil)
            for n in [1, 3, 19, 300, 2_300] {
                let ids = tokens(n, seed: UInt64(n)), last = PromptChunkTests.lastRow(plain, n)
                plain.reset(); overlapped.reset()
                let what = "chunk \(chunk), staging \(staging), \(n) tokens"
                XCTAssertEqual(try plain.forwardArgmax(ids), try overlapped.forwardArgmax(ids), what)
                PromptChunkTests.assertSameState(overlapped, plain, lastRows: (last, last), what)
            }
        }
    }

    /// An adapter on the shared experts adds a third term to a sum, whose order then matters.
    func testOverlapWithAnAdapterLeavesTheSameState() throws {
        let cfg = PromptChunkTests.cfg, r = 4, layer = try XCTUnwrap(cfg.layerSpecs.first(where: \.isMoE)).index
        let dir = Self.tmp.appendingPathComponent("adapter"), I = cfg.moeIntermediateSize * cfg.nSharedExperts
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var rng = SplitMix64(seed: 3)
        func bf16(_ n: Int) -> Data {
            (0..<n).map { _ in UInt16(truncatingIfNeeded: rng.symmetric(0.5).bitPattern >> 16) }.withUnsafeBytes { Data($0) }
        }
        let module = "model.layers.\(layer).mlp.shared_experts.w2"
        try SafetensorsWriter.write([
            .init(name: "\(module).lora_A.weight", dtype: .bf16, shape: [r, I], data: bf16(r * I)),
            .init(name: "\(module).lora_B.weight", dtype: .bf16, shape: [cfg.hiddenSize, r], data: bf16(cfg.hiddenSize * r)),
        ], to: dir.appendingPathComponent("adapter_model.safetensors").path)
        try JSONEncoder().encode(LoRAConfig(r: r, loraAlpha: 16)).write(to: dir.appendingPathComponent("adapter_config.json"))
        let plain = try makeEngine(chunk: 256, streamed: true), overlapped = try makeEngine(chunk: 256, streamed: true)
        let without = try makeEngine(chunk: 256, streamed: true)
        for e in [plain, overlapped] { try e.setLoRA(LoadedLoRAAdapter.load(directory: dir.path, config: cfg, context: TS.ctx)) }
        plain.asyncExpertOverlap = false
        for n in [3, 300] {
            let ids = tokens(n, seed: UInt64(n)), last = PromptChunkTests.lastRow(plain, n)
            for e in [plain, overlapped, without] { e.reset(); _ = try e.forwardArgmax(ids) }
            PromptChunkTests.assertSameState(overlapped, plain, lastRows: (last, last), "\(n) tokens")
            let changed = zip(PromptChunkTests.state(plain, lastRow: last), PromptChunkTests.state(without, lastRow: last))
                .contains { $0.values != $1.values }
            XCTAssertTrue(changed, "the adapter does something")
        }
    }

    /// Reads that fail or never return end the reply, in any group of experts, and the next reply is right again.
    func testFailedReadsEndTheReplyAndTheNextOneIsRight() throws {
        var o = GenerationOptions(maxTokens: 12, useMTP: true)
        o.stopOnEOS = false
        o.usePrefixCache = false
        let ids = tokens(600, seed: 51), want = try makeEngine(chunk: 256, streamed: false).generateTokens(prompt: ids, options: o).tokens
        for pairs in [true, false] {
            for failing in [1, 20, 45, 100] {
                let e = try makeEngine(chunk: 256, streamed: true, pairs: pairs), streamer = try XCTUnwrap(e.streamer)
                let reads = Counter()
                streamer.readCall = { fd, dst, count, offset in
                    if reads.next() == failing { errno = EIO; return -1 }
                    return pread(fd, dst, count, offset)
                }
                XCTAssertThrowsError(try e.generateTokens(prompt: ids, options: o), "read \(failing), pairs \(pairs)")
                XCTAssertEqual(try e.generateTokens(prompt: ids, options: o).tokens, want, "after read \(failing), pairs \(pairs)")
            }
        }
    }

    private final class Counter: @unchecked Sendable {
        private let lock = NSLock()
        private var n = 0
        func next() -> Int { lock.withLock { n += 1; return n } }
    }

    // MARK: Two chunks at once

    /// The memory plan counts exactly what pairs and the staging buffer allocate.
    func testPairsAndStagingAreCounted() throws {
        let m = try PackedManifest.load(directory: Self.made.get().packed)
        for chunk in [96, 256] {
            let e = try makeEngine(chunk: chunk, streamed: true, pairs: true)
            let own = Mirror(reflecting: e.scratch).children.compactMap { $0.value as? MTLBuffer }
            let extra = Mirror(reflecting: try XCTUnwrap(e.pairScratch)).children.compactMap { $0.value as? MTLBuffer }
                .filter { b in !own.contains { $0 === b } }
            XCTAssertEqual(extra.reduce(0) { $0 + $1.length }, e.config.chunkPairBytes(rows: chunk), "chunk \(chunk)")
            XCTAssertEqual(try XCTUnwrap(e.promptStaging).slab.buffer.length, PackedExperts.promptStagingBytes(m, slots: 7))
        }
        XCTAssertNil(try makeEngine(chunk: 32, streamed: true, pairs: true).pairScratch, "nothing to pair")
        XCTAssertNil(try makeEngine(chunk: 32, streamed: true).promptStaging)
        XCTAssertNil(try makeEngine(chunk: 256, streamed: false, pairs: true).pairScratch, "nothing to read")
        XCTAssertNil(try makeEngine(chunk: 256, streamed: false).promptStaging)
    }

    func testPairsLeaveTheSameState() throws {
        let one = try makeEngine(chunk: 256, streamed: true), two = try makeEngine(chunk: 256, streamed: true, pairs: true)
        for mtp in [true, false] {
            var o = GenerationOptions(maxTokens: 1, useMTP: mtp)
            o.stopOnEOS = false
            o.usePrefixCache = false
            for n in [250, 300, 536, 600, 2_570] {
                one.reset(); two.reset()
                let ids = tokens(n, seed: UInt64(n))
                let a = try one.generateTokens(prompt: ids, options: o), b = try two.generateTokens(prompt: ids, options: o)
                XCTAssertEqual(a.tokens, b.tokens, "\(n) tokens, draft layer \(mtp)")
                let last = PromptChunkTests.lastRow(one, n)
                PromptChunkTests.assertSameState(two, one, lastRows: (last, last), "\(n) tokens, draft layer \(mtp)")
                if n >= 536 { XCTAssertLessThan(b.telemetry.streamedBytes, a.telemetry.streamedBytes, "\(n) tokens") }
            }
        }
    }

    func testPairsKeepSnapshotsAndReplies() throws {
        for milestones in [[512], [256]] {
            let one = try makeEngine(chunk: 256, streamed: true, milestones: milestones)
            let two = try makeEngine(chunk: 256, streamed: true, pairs: true, milestones: milestones)
            for overlap in [true, false] {
                var o = GenerationOptions(maxTokens: 16, useMTP: true)
                o.stopOnEOS = false
                o.asyncExpertOverlap = overlap   // pairs need it, so this must fall back to single chunks
                let ids = tokens(1_100, seed: 31), edited = Array(ids[..<800]) + tokens(300, seed: 32)
                for (what, prompt) in [("first", ids), ("retry", ids), ("edited", edited), ("longer", ids + tokens(700, seed: 33))] {
                    let a = try one.generateTokens(prompt: prompt, options: o), b = try two.generateTokens(prompt: prompt, options: o)
                    XCTAssertEqual(a.tokens, b.tokens, "\(what), checkpoint \(milestones), overlap \(overlap)")
                    XCTAssertEqual(a.telemetry.cachedPrefixTokens, b.telemetry.cachedPrefixTokens, "\(what), checkpoint \(milestones)")
                }
            }
        }
    }

    func testStoppingInsideAPairGoesBackToItsStart() throws {
        let ids = tokens(1_200, seed: 41)
        var o = GenerationOptions(maxTokens: 16, useMTP: true)
        o.stopOnEOS = false
        let cold = try makeEngine(chunk: 256, streamed: true).generateTokens(prompt: ids, options: o).tokens
        for (stopAt, kept) in [(3, 0), (400, 0), (512 + 300, 512)] {
            let e = try makeEngine(chunk: 256, streamed: true, pairs: true)
            var processed = 0
            _ = try e.generateTokens(prompt: ids, options: o, isCancelled: { processed >= stopAt }) {
                if case .promptProgress(let n, _) = $0 { processed = n }
            }
            XCTAssertEqual(e.liveTokens, Array(ids[..<kept]), "stopped at \(stopAt)")
            let again = try e.generateTokens(prompt: ids, options: o)
            XCTAssertEqual(again.telemetry.cachedPrefixTokens, kept)
            XCTAssertEqual(again.tokens, cold, "stopped at \(stopAt)")
        }
    }

    /// A budget without room for pairs and staging still gets long chunks, and one without room for those gets chunks of 8.
    func testTightBudgetFallsBackToShortChunks() throws {
        let pack = try Self.made.get().packed, cfg = PromptChunkTests.cfg, context = 1 << 20
        let m = try PackedManifest.load(directory: pack), records = m.layers.values.reduce(0) { $0 + $1.recordBytes }
        let cold = PackedExperts.defaultColdSlots(config: cfg, manifest: m, maxRows: 32)
        let kv = cfg.kvCacheBytes(maxContext: context, includeMTP: true, maxRows: 32, fp8: cfg.supportsFP8Cache)
        // A context this long puts the headroom above its 2 GiB minimum, where the chunk buffers count.
        let short = PackedExperts.headroomBytes(forKVCacheBytes: kv)
        let long = PackedExperts.headroomBytes(forKVCacheBytes: kv, chunkBytes: cfg.longChunkBytes(rows: 1_024))
        let all = PackedExperts.headroomBytes(forKVCacheBytes: kv, chunkBytes: cfg.streamedChunkBytes + PackedExperts.promptStagingBytes(m))
        XCTAssertGreaterThan(all, long)
        XCTAssertGreaterThan(long, short)
        let model = try PackedExperts.nonStreamedBytes(in: Self.tmp.path, streamedLayers: m.layerIndices) + (cold + 16) * records
        func chunk(_ bytes: Int) throws -> [Int] {
            var o = EngineOptions()
            o.maxContext = context
            o.packedExpertsDirectory = pack
            o.pinResidency = false
            o.earlyLayerBoost = 1
            o.ramBudgetGB = Double(bytes) / Double(1 << 30)
            let e = try MistralEngine.load(modelDirectory: Self.tmp.path, options: o, context: TS.ctx)
            XCTAssertEqual(e.promptStaging != nil, e.pairScratch != nil)
            return [e.chunkRows, e.pairScratch != nil ? 2 : 1]
        }
        XCTAssertEqual(try chunk(model + all + 4_096), [1_024, 2])
        XCTAssertEqual(try chunk(model + long + 4_096), [1_024, 1])
        XCTAssertEqual(try chunk(model + (short + long) / 2), [8, 1])
        XCTAssertThrowsError(try chunk(model + short - (64 << 20)))
    }
}
