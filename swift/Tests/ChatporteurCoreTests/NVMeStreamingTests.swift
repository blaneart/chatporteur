import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

/// Thread-safe collector for `@Sendable` progress callbacks.
final class Box<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [T] = []
    func append(_ v: T) { lock.lock(); items.append(v); lock.unlock() }
    var all: [T] { lock.lock(); defer { lock.unlock() }; return items }
}

/// Reads files normally, except that a read at a chosen offset (or any read) hangs until `answer()`.
final class StallingSSD: @unchecked Sendable {
    private let cond = NSCondition()
    private var stalls = false, offset: Int?, _reads = 0
    var reads: Int { cond.withLock { _reads } }
    func stall(at offset: Int? = nil) { cond.withLock { stalls = true; self.offset = offset } }
    func answer() { cond.withLock { stalls = false; cond.broadcast() } }
    var read: @Sendable (Int32, UnsafeMutableRawPointer, Int, off_t) -> Int {
        { [self] fd, dst, count, at in
            cond.withLock {
                _reads += 1
                while stalls && (offset == nil || offset == Int(at)) { cond.wait() }
            }
            return pread(fd, dst, count, at)
        }
    }
}

final class NVMeStreamingTests: XCTestCase {
    static var cfg: MistralModelConfig { EngineTests.cfg }
    var moeLayers: [Int] { Self.cfg.layerSpecs.filter(\.isMoE).map(\.index) }

    /// Synthetic checkpoint dir (`model.safetensors` + `config.json`); `modulo` reproduces MLX's unpadded headers.
    func makeCheckpoint(modulo: Int? = nil) throws -> String {
        let dir = NSTemporaryDirectory() + "mfswift-nvme-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try EngineTests.store.writeSafetensors(path: dir + "/model.safetensors", dataStartModulo: modulo)
        try JSONEncoder().encode(Self.cfg).write(to: URL(fileURLWithPath: dir + "/config.json"))
        addTeardownBlock { try? FileManager.default.removeItem(atPath: dir) }
        return dir
    }

    func options(packed: String? = nil, hotSlots: Int = 6, ramBudgetGB: Double? = nil) -> EngineOptions {
        var o = EngineOptions()
        o.maxContext = 512
        o.maxBatchRows = 8
        o.lmHeadPasses = 4
        o.packedExpertsDirectory = packed
        o.hotSlots = hotSlots
        o.ramBudgetGB = ramBudgetGB
        return o
    }

    func greedy(_ e: MistralEngine, mtp: Bool = true, n: Int = 24,
                onEvent: ((GenerationEvent) -> Void)? = nil) throws -> [Int] {
        var o = GenerationOptions(maxTokens: n, useMTP: mtp)
        o.stopOnEOS = false
        o.telemetryInterval = 4
        let prompt = (0..<21).map { ($0 * 53 + 11) % 512 }
        return try e.generateTokens(prompt: prompt, options: o, onEvent: onEvent).tokens
    }

    // MARK: Packer

    func testDetectMoELayersIsHeaderOnlyAndExact() throws {
        let dir = try makeCheckpoint(modulo: 1)
        let det = try PackedExperts.detectMoELayers(in: dir)
        XCTAssertEqual(det.layers, moeLayers)
        XCTAssertEqual(det.mode, "affine")
        XCTAssertEqual(det.bits, 2)
        XCTAssertEqual(det.groupSize, 64)
        // exact: equals what the packer writes per layer
        let ref = try PackedExpertsWriter.pack(reader: SafetensorsReader(path: dir), layers: [moeLayers[0]],
                                               directory: dir + "/ref")
        let l = try XCTUnwrap(ref.layer(moeLayers[0]))
        XCTAssertEqual(det.estimatedBytesPerLayer, Int64(l.recordBytes * l.numExperts))
        XCTAssertEqual(l.recordBytes % PackedExperts.pageSize, 0)
        // MTP experts are never streamed
        XCTAssertFalse(det.layers.contains { $0 >= Self.cfg.numHiddenLayers })
    }

    func testPackCheckpointProgressMergeAndByteIdentity() throws {
        let dir = try makeCheckpoint(modulo: 3)
        let out = dir + "/packed"
        let progress = Box<PackProgress>()
        let first = try PackedExperts.packCheckpoint(modelDirectory: dir, to: out, layers: [moeLayers[0]],
                                                     onProgress: { progress.append($0) })
        XCTAssertEqual(first.layerIndices, [moeLayers[0]])
        let p = progress.all
        XCTAssertEqual(p.first?.completedLayers, 0)
        XCTAssertEqual(p.first?.currentLayer, moeLayers[0])
        XCTAssertEqual(p.last?.completedLayers, 1)
        XCTAssertEqual(p.last?.totalLayers, 1)
        let lay = try XCTUnwrap(first.layer(moeLayers[0]))
        XCTAssertEqual(p.last?.bytesWritten, Int64(lay.recordBytes * lay.numExperts))

        // packing the rest merges into the existing manifest
        let all = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: out)
        XCTAssertEqual(all.layerIndices, moeLayers)
        XCTAssertEqual(try PackedManifest.load(directory: out), all)

        // byte-identical to the reference packer
        let ref = try PackedExpertsWriter.pack(reader: SafetensorsReader(path: dir), layers: moeLayers, directory: dir + "/ref")
        XCTAssertEqual(ref.layers, all.layers)
        for li in moeLayers {
            let f = try XCTUnwrap(all.layer(li)).file
            XCTAssertEqual(try Data(contentsOf: URL(fileURLWithPath: out + "/" + f)),
                           try Data(contentsOf: URL(fileURLWithPath: dir + "/ref/" + f)), "layer \(li)")
        }
        XCTAssertThrowsError(try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: out, layers: [0]))
    }

    func testPackCheckpointCancellationKeepsCompletedLayersAndCleansTmp() throws {
        let dir = try makeCheckpoint()
        let out = dir + "/packed"
        let calls = Box<PackProgress>()
        XCTAssertThrowsError(try PackedExpertsWriter.packCheckpoint(
            modelDirectory: dir, to: out, isCancelled: { calls.all.count >= 3 }, onProgress: { calls.append($0) })) {
            XCTAssertTrue($0 is PackCancelled)
        }
        let files = try FileManager.default.contentsOfDirectory(atPath: out)
        XCTAssertFalse(files.contains { $0.hasSuffix(".tmp") }, "\(files)")
        // two layers finished before the cancel fired; their manifest survived
        XCTAssertEqual(try PackedManifest.load(directory: out).layerIndices, Array(moeLayers.prefix(2)))

        // mid-layer cancellation removes the partial file too
        let out2 = dir + "/packed2"
        let lay = try XCTUnwrap(PackedExpertsWriter.pack(reader: SafetensorsReader(path: dir), layers: [moeLayers[0]],
                                                         directory: dir + "/ref").layer(moeLayers[0]))
        let reader = try SafetensorsReader(path: dir)
        let sources = try PackedExperts.segmentOrder.compactMap { seg -> PackedExpertsWriter.Source? in
            let n = PackedExperts.switchPrefix(layer: moeLayers[0]) + seg
            guard let t = reader.tensors[n] else { return nil }
            return .init(name: seg, dtype: t.dtype, shape: t.shape, bytes: try reader.rawPointer(n), byteCount: t.byteCount)
        }
        var polls = 0
        XCTAssertThrowsError(try PackedExpertsWriter.writeLayer(lay, sources: sources, directory: out2,
                                                                isCancelled: { polls += 1; return polls > 2 }))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: out2), [])
    }

    // MARK: Planner

    func testPlanHotSlotsBudgetMath() {
        let GiB = 1 << 30, MiB = 1 << 20
        func plan(_ gb: Double) -> Int {
            PackedExperts.planHotSlots(ramBudgetGB: gb, numExperts: 512, coldSlots: 80, streamedLayers: 4,
                                       recordBytes: MiB, nonStreamedBytes: 8 * GiB, headroomBytes: 2 * GiB)
        }
        XCTAssertEqual(plan(10.5), 48)     // 0.5 GiB / (4 x 1 MiB) = 128 slots - 80 cold
        XCTAssertEqual(plan(11), 176)      // 1 GiB -> 256 - 80
        XCTAssertEqual(plan(9), 16)        // over budget -> floor 16
        XCTAssertEqual(plan(64), 512)      // ceiling numExperts
        // the planned layout really fits
        let hot = plan(11)
        XCTAssertLessThanOrEqual(8 * GiB + 4 * (hot + 80) * MiB + 2 * GiB, 11 * GiB)

        var cfg = MistralModelConfig()
        cfg.nRoutedExperts = 512; cfg.numExpertsPerTok = 10
        let layer = PackedLayer(layerIdx: 3, file: "layer_03.bin", numExperts: 512, recordBytes: MiB, payloadBytes: MiB,
                                mode: "affine", bits: 2, groupSize: 64, inputDims: 768, hiddenDims: 4096, segments: [])
        let m = PackedManifest(layers: [3: layer, 5: layer, 7: layer, 9: layer])
        XCTAssertEqual(PackedExperts.planHotSlots(ramBudgetGB: 11, config: cfg, manifest: m, nonStreamedBytes: 8 * GiB), 176)
        XCTAssertNil(PackedExperts.feasiblePerLayerHotSlots(ramBudgetGB: 10.1, config: cfg, manifest: m,
            nonStreamedBytes: 8 * GiB, coldSlots: 80, sharedColdSlab: false, headroomBytes: 2 * GiB))
        XCTAssertNotNil(PackedExperts.feasiblePerLayerHotSlots(ramBudgetGB: 11, config: cfg, manifest: m,
            nonStreamedBytes: 8 * GiB, coldSlots: 80, sharedColdSlab: false, headroomBytes: 2 * GiB))
        // A boost may round early layers below the floor; fall back to the exact floor plan
        // instead of rejecting a budget that can hold 16 slots in every layer.
        XCTAssertNotNil(PackedExperts.feasiblePerLayerHotSlots(ramBudgetGB: 10.375, config: cfg, manifest: m,
            nonStreamedBytes: 8 * GiB, coldSlots: 80, sharedColdSlab: false, earlyBoost: 1.5,
            headroomBytes: 2 * GiB))
    }

    // MARK: Engine memory skip + exactness

    private func nanoManifest(_ cfg: MistralModelConfig) -> PackedManifest {
        let record = 3_342_336
        let layers = cfg.layerSpecs.filter(\.isMoE).map(\.index)
        return PackedManifest(layers: Dictionary(uniqueKeysWithValues: layers.map {
            ($0, PackedLayer(layerIdx: $0, file: "layer.bin", numExperts: 512, recordBytes: record,
                             payloadBytes: record, mode: "mxfp4", bits: 4, groupSize: 32, inputDims: 768,
                             hiddenDims: 4096, segments: []))
        }))
    }

    func testNanoMXFP4InlineSlotBudget() {
        let cfg = MistralModelConfig()
        let manifest = nanoManifest(cfg)
        var cold = PackedExperts.defaultColdSlots(config: cfg, manifest: manifest)
        XCTAssertEqual(cold, 80)
        let plan = [3: 16, 4: 128, 5: 500]
        var hot = plan
        PackedExperts.retainInlineExperts(config: cfg, manifest: manifest, hot: &hot, cold: &cold)
        XCTAssertEqual(cold, 10)
        XCTAssertEqual(hot, [3: 86, 4: 198, 5: 512])
        for (i, slots) in hot {
            XCTAssertGreaterThanOrEqual(slots + cold, 8 * cfg.numExpertsPerTok)
            XCTAssertLessThanOrEqual(slots + cold, plan[i]! + 80)
        }
        var mixed = manifest
        mixed.layers["3"]!.mode = "affine"
        hot = plan
        cold = 80
        PackedExperts.retainInlineExperts(config: cfg, manifest: mixed, hot: &hot, cold: &cold)
        XCTAssertEqual(hot, plan)
        XCTAssertEqual(cold, 80)
    }

    func testNanoMXFP4ColdWarmAndOverflowMatchResident() throws {
        try checkNanoInline(mxfp4: true)
    }

    func testNanoQ2ColdWarmAndOverflowMatchResident() throws {
        try checkNanoInline(mxfp4: false)
    }

    private func checkNanoInline(mxfp4: Bool) throws {
        // Small projections with Nano's real number of experts and router width.
        var cfg = MistralModelConfig.synthetic(pattern: "ME", withMTP: false)
        let base = try SyntheticCheckpoint.build(config: cfg, context: TS.ctx)
        let store = MemoryWeightStore(context: TS.ctx)
        for (key, entry) in base.entries where !key.contains(".mlp.") {
            let bytes = UnsafeRawBufferPointer(start: entry.buffer.contents(), count: entry.buffer.length)
            try store.add(key, dtype: entry.dtype, shape: entry.shape, bytes: bytes)
        }
        cfg.nRoutedExperts = 512
        cfg.numExpertsPerTok = 10
        var rng = SplitMix64(seed: 174)
        try SyntheticCheckpoint.moe(store, "model.layers.0", cfg, mxfp4: mxfp4, wideShortcut: true, bits: 8, rng: &rng)
        let dir = NSTemporaryDirectory() + "mx-nano-\(UUID().uuidString)"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(atPath: dir) }
        try store.writeSafetensors(path: dir + "/model.safetensors")
        let packed = dir + "/packed"
        let manifest = try PackedExperts.packCheckpoint(modelDirectory: dir, to: packed)
        let record = try XCTUnwrap(manifest.layer(0)).recordBytes
        let fixed = try PackedExperts.nonStreamedBytes(in: dir, streamedLayers: [0]) + PackedExperts.defaultHeadroomBytes
        let budget = Double(fixed + 96 * record) / Double(1 << 30)
        func load(_ o: EngineOptions) throws -> MistralEngine {
            try MistralEngine.load(reader: SafetensorsReader(path: dir), config: cfg, options: o, context: TS.ctx)
        }
        let prompt = (0..<24).map { ($0 * 11 + 5) % 512 }
        var o = options(packed: packed, ramBudgetGB: budget)
        var old = o
        old.coldSlots = 80
        let control = try load(old)
        XCTAssertEqual(control.plannedHotSlots, 16)
        XCTAssertEqual(control.plannedColdSlots, 80)
        let ref = try control.debugTrace(tokens: prompt)
        func check(_ engine: MistralEngine, line: UInt = #line) throws {
            let trace = try engine.debugTrace(tokens: prompt)
            XCTAssertEqual(trace.map(\.name), ref.map(\.name), line: line)
            for (actual, expected) in zip(trace, ref) {
                let same = actual.values.elementsEqual(expected.values) { $0.bitPattern == $1.bitPattern }
                XCTAssertTrue(same, "\(actual.name) differs from the original 16 hot / 80 cold plan", line: line)
            }
        }
        // The packed slab and the in-memory store both use the same aligned fast kernels.
        let resident = try MistralEngine(config: cfg, weights: store, options: options(), context: TS.ctx)
        try check(resident)
        let auto = try load(o)
        XCTAssertEqual(auto.plannedHotSlots, 86)
        XCTAssertEqual(auto.plannedColdSlots, 10)
        try check(auto)
        try check(auto)
        // All active experts of a full eight-row dispatch fit in the new hot tier.
        // Replaying it must hit every slot even after earlier rounds have filled the slab.
        let batch = Array(prompt.prefix(8))
        _ = try auto.debugTrace(tokens: batch)
        let before = try XCTUnwrap(auto.expertCacheMetrics)
        _ = try auto.debugTrace(tokens: batch)
        let replay = try XCTUnwrap(auto.expertCacheMetrics) - before
        XCTAssertGreaterThan(replay.hits, control.plannedHotSlots)
        XCTAssertEqual(replay.misses, 0)
        o = options(packed: packed, hotSlots: 2)
        o.coldSlots = 10
        let overflow = try load(o)
        XCTAssertEqual(overflow.plannedHotSlots, 2)
        XCTAssertEqual(overflow.plannedColdSlots, 10)
        if mxfp4 {
            try check(overflow)
        } else {
            // The deliberately tiny manual plan falls back to one-row Q2 dots.
            let a = try overflow.debugTrace(tokens: prompt)
            XCTAssertEqual(a.map(\.name), ref.map(\.name))
            for (one, batch) in zip(a, ref) {
                XCTAssertEqual(one.values.count, batch.values.count)
                let error = zip(one.values, batch.values).map { abs($0 - $1) }.max() ?? 0
                XCTAssertLessThan(error, 1e-5, "\(batch.name) diverged on overflow")
                if batch.name == "logits" { XCTAssertEqual(one.values, batch.values) }
            }
        }

        let st = try PreadExpertStreamer(directory: packed)
        let layer = try StreamedExpertLayer(context: TS.ctx, streamer: st, layer: 0, hotSlots: 2, coldSlots: 10)
        XCTAssertEqual(layer.maxColdStagingNeeded(for: [0, 1, 2, 3]), 2)
        _ = try layer.resolve(expertIds: [0, 1])
        XCTAssertEqual(layer.maxColdStagingNeeded(for: [2, 3, 4, 5]), 2, "both old entries can be replaced")
        XCTAssertEqual(layer.maxColdStagingNeeded(for: [0, 1, 3, 3, 4], scores: [1, 1, 1, 1, 0]), 1)
        let slots = try layer.resolve(expertIds: [2, 3, 4, 5])
        XCTAssertEqual(Set(slots), Set([0, 1, 2, 3]))
    }

    func testStreamedLoadSkipsSwitchMLPWeightsAndMatchesResident() throws {
        for modulo in [nil, 1] as [Int?] {
            let dir = try makeCheckpoint(modulo: modulo)
            let packed = dir + "/packed"
            let manifest = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
            XCTAssertEqual(manifest.layerIndices, moeLayers)

            let resident = try MistralEngine.load(reader: SafetensorsReader(path: dir), config: Self.cfg,
                                                  options: options(), context: TS.ctx)
            let refTokens = try greedy(resident)
            let residentMem = resident.weightMemory

            let reader = try SafetensorsReader(path: dir)
            let streamed = try MistralEngine.load(reader: reader, config: Self.cfg, options: options(packed: packed),
                                                  context: TS.ctx)
            XCTAssertEqual(streamed.streamedLayerCount, moeLayers.count)
            let skipped = reader.excludedBytes
            XCTAssertEqual(reader.excludedTensors, PackedExperts.streamedTensorNames(manifest))
            XCTAssertGreaterThan(skipped, 0)
            let mem = streamed.weightMemory
            XCTAssertEqual(mem.mappedBytes, 0, "a shard holding streamed experts is never mapped whole (modulo \(String(describing: modulo)))")
            XCTAssertLessThanOrEqual(mem.totalBytes, residentMem.totalBytes - skipped,
                                     "streamed switch_mlp bytes are neither copied nor mapped")
            // no streamed tensor reached a Metal buffer / the residency set
            let labels = streamed.weights.allBuffers.compactMap(\.label)
            XCTAssertFalse(labels.contains { l in moeLayers.contains { l.hasPrefix(PackedExperts.switchPrefix(layer: $0)) } })
            XCTAssertThrowsError(try reader.bufferRef(PackedExperts.switchPrefix(layer: moeLayers[0]) + "w1.weight",
                                                      context: TS.ctx))

            // token-for-token identical, with live (not only final) LFRU telemetry
            var live: [CacheMetrics] = []
            let stTokens = try greedy(streamed) { ev in
                if case .telemetry(let t) = ev, let c = t.expertCache { live.append(c) }
            }
            XCTAssertEqual(stTokens, refTokens, "streamed == resident (modulo \(String(describing: modulo)))")
            XCTAssertFalse(live.isEmpty, "expert-cache metrics are emitted on .telemetry while decoding")
            XCTAssertGreaterThan(live.last!.hits + live.last!.misses, 0)
            XCTAssertEqual(try greedy(streamed, mtp: false), refTokens)
        }
    }

    func testRAMBudgetPlansHotSlots() throws {
        let dir = try makeCheckpoint()
        let packed = dir + "/packed"
        let manifest = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        let rec = try XCTUnwrap(manifest.layers.values.map(\.recordBytes).max())
        let reader = try SafetensorsReader(path: dir)
        let nonStreamed = reader.totalBytes - reader.tensors.values
            .filter { PackedExperts.streamedTensorNames(manifest).contains($0.name) }.reduce(0) { $0 + $1.byteCount }
        // budget sized for exactly 20 hot slots per layer (cold = topK * 8)
        let cold = Self.cfg.numExpertsPerTok * 8
        let bytes = nonStreamed + PackedExperts.defaultHeadroomBytes + moeLayers.count * (20 + cold) * rec
        let gb = Double(bytes) / Double(1 << 30) + 1e-9
        XCTAssertThrowsError(try MistralEngine.load(reader: reader, config: Self.cfg,
            options: options(packed: packed, ramBudgetGB: 1), context: TS.ctx)) { error in
            XCTAssertTrue(error is PackedExperts.InfeasibleRAMBudget)
        }
        XCTAssertEqual(reader.copiedBytes, 0)
        let e = try MistralEngine.load(reader: reader, config: Self.cfg, options: options(packed: packed, ramBudgetGB: gb),
                                       context: TS.ctx)
        XCTAssertEqual(e.plannedHotSlots, 20)
        let generous = try MistralEngine.load(reader: SafetensorsReader(path: dir), config: Self.cfg,
                                              options: options(packed: packed, ramBudgetGB: 64), context: TS.ctx)
        XCTAssertEqual(generous.plannedHotSlots, Self.cfg.nRoutedExperts)
        let fixed = try MistralEngine.load(reader: SafetensorsReader(path: dir), config: Self.cfg,
                                           options: options(packed: packed, hotSlots: 7), context: TS.ctx)
        XCTAssertEqual(fixed.plannedHotSlots, 7)
    }

    func testKVCacheBytesAndHeadroomScaleForLargeContext() {
        XCTAssertEqual(EngineOptions().maxContext, 32_768)
        let cfg = MistralModelConfig() // Nano: 8 full-attention MQA+indexer layers
        let kv8k = cfg.kvCacheBytes(maxContext: 8_192, includeMTP: false, maxRows: 32)
        // 8 * (256 + 256 + 128) + 32 = 5152 floats/tok -> 20,608 B/tok
        XCTAssertEqual(kv8k, 8_192 * 20_608)
        XCTAssertEqual(PackedExperts.headroomBytes(forKVCacheBytes: kv8k), PackedExperts.defaultHeadroomBytes)
        let kv128k = cfg.kvCacheBytes(maxContext: 131_072, includeMTP: false, maxRows: 32)
        XCTAssertGreaterThan(kv128k + (1 << 30), PackedExperts.defaultHeadroomBytes)
        XCTAssertEqual(PackedExperts.headroomBytes(forKVCacheBytes: kv128k), kv128k + (1 << 30))
    }

    // MARK: Pack identity

    /// A second checkpoint with the same architecture and other weights.
    func makeOtherCheckpoint(in existing: String? = nil) throws -> String {
        let dir = try existing ?? makeCheckpoint()
        try SyntheticCheckpoint.build(config: Self.cfg, context: TS.ctx, seed: 56).writeSafetensors(path: dir + "/model.safetensors")
        return dir
    }

    func load(_ dir: String, packed: String? = nil) throws -> MistralEngine {
        try MistralEngine.load(reader: SafetensorsReader(path: dir), config: Self.cfg, options: options(packed: packed),
                               context: TS.ctx)
    }

    func testAnotherCheckpointsPackIsRefused() throws {
        let a = try makeCheckpoint(), b = try makeOtherCheckpoint()
        let packA = a + "/packed", packB = b + "/packed"
        try PackedExpertsWriter.packCheckpoint(modelDirectory: a, to: packA)
        try PackedExpertsWriter.packCheckpoint(modelDirectory: b, to: packB)
        XCTAssertThrowsError(try load(b, packed: packA)) {
            let e = $0 as? PackedExperts.WrongCheckpoint
            XCTAssertEqual(e?.layers, moeLayers, "\($0)")
            XCTAssertTrue(e?.localizedDescription.contains(packA) ?? false, "the message names the pack: \($0)")
        }
        XCTAssertEqual(try greedy(load(b, packed: packB)), try greedy(load(b)))

        // One foreign layer is enough.
        let mixed = b + "/mixed"
        try FileManager.default.copyItem(atPath: packB, toPath: mixed)
        let file = try XCTUnwrap(PackedManifest.load(directory: mixed).layer(moeLayers[1])).file
        try FileManager.default.removeItem(atPath: mixed + "/" + file)
        try FileManager.default.copyItem(atPath: packA + "/" + file, toPath: mixed + "/" + file)
        XCTAssertThrowsError(try load(b, packed: mixed)) {
            XCTAssertEqual(($0 as? PackedExperts.WrongCheckpoint)?.layers, [moeLayers[1]], "\($0)")
        }

        // A copy of the checkpoint elsewhere has the same weights, so the pack fits.
        let copy = try makeCheckpoint(modulo: 1)
        XCTAssertEqual(try greedy(load(copy, packed: packA)), try greedy(load(a)))
    }

    func testRepackingReplacesLayersOfAnOlderRevision() throws {
        let dir = try makeCheckpoint()
        let packed = dir + "/packed"
        try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        _ = try makeOtherCheckpoint(in: dir)
        XCTAssertThrowsError(try load(dir, packed: packed))
        // Packing one layer drops the outdated rest instead of listing it as this revision's.
        XCTAssertEqual(try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed, layers: [moeLayers[0]]).layerIndices,
                       [moeLayers[0]])
        try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        XCTAssertEqual(try greedy(load(dir, packed: packed)), try greedy(load(dir)))
    }

    /// Overwrite bytes of one expert's tensor in a checkpoint file, in place.
    func edit(_ dir: String, layer: Int, expert: Int, segment: String, keepDates: Bool = false) throws {
        let path = dir + "/model.safetensors"
        let t = try SafetensorsReader(path: dir).info(PackedExperts.switchPrefix(layer: layer) + segment)
        var before = stat(), after = stat()
        XCTAssertEqual(stat(path, &before), 0)
        let h = try FileHandle(forUpdating: URL(fileURLWithPath: path))
        try h.seek(toOffset: UInt64(t.fileOffset + expert * (t.byteCount / t.shape[0])))
        let old = try XCTUnwrap(h.read(upToCount: 64))
        try h.seek(toOffset: UInt64(t.fileOffset + expert * (t.byteCount / t.shape[0])))
        try h.write(contentsOf: Data(old.map { ~$0 }))
        try h.close()
        guard keepDates else { return }
        // To the nanosecond, which `FileManager` can't do.
        XCTAssertEqual(utimensat(AT_FDCWD, path, [before.st_atimespec, before.st_mtimespec], 0), 0)
        XCTAssertEqual(stat(path, &after), 0)
        XCTAssertEqual(after.st_size, before.st_size)
        XCTAssertEqual(after.st_mtimespec.tv_sec, before.st_mtimespec.tv_sec)
        XCTAssertEqual(after.st_mtimespec.tv_nsec, before.st_mtimespec.tv_nsec)
    }

    /// Samples can miss a change to a single expert, so a checkpoint that changed since packing is compared in full.
    func testOneChangedExpertIsRefused() throws {
        for keepDates in [false, true] {
            let dir = try makeCheckpoint(), packed = dir + "/packed"
            try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
            XCTAssertEqual(try greedy(load(dir, packed: packed)), try greedy(load(dir)))
            // Expert 0's sample is taken from the first segment, not from this one.
            try edit(dir, layer: moeLayers[1], expert: 0, segment: "w2.weight", keepDates: keepDates)
            XCTAssertThrowsError(try load(dir, packed: packed), "keepDates=\(keepDates)") {
                XCTAssertEqual(($0 as? PackedExperts.WrongCheckpoint)?.layers, [moeLayers[1]], "\($0)")
            }
            // Packing another layer must not keep the outdated one either.
            XCTAssertFalse(try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed, layers: [moeLayers[0]])
                .layerIndices.contains(moeLayers[1]))
            try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
            XCTAssertEqual(try greedy(load(dir, packed: packed)), try greedy(load(dir)))
        }
    }

    /// Touching files, or an older pack without a record, costs one full comparison. The next load trusts its result.
    func testFullComparisonIsRememberedUntilAFileChanges() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        let manifest = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        func upToDate() throws -> Bool {
            let reader = try SafetensorsReader(path: dir), record = PackRecord.load(directory: packed)
            return try moeLayers.allSatisfy { li in
                let entry = PackRecord.entry(for: try XCTUnwrap(manifest.layer(li)), li, in: packed, tensors: reader)
                return entry != nil && record.layers[String(li)] == entry
            }
        }
        XCTAssertTrue(try upToDate())
        let changes: [() throws -> Void] = [
            { try FileManager.default.removeItem(atPath: packed + "/" + PackedExperts.verificationName) },
            { try FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: dir + "/model.safetensors") },
            { try FileManager.default.setAttributes([.modificationDate: Date()],
                                                    ofItemAtPath: packed + "/" + manifest.layer(self.moeLayers[0])!.file) },
        ]
        for change in changes {
            try change()
            XCTAssertFalse(try upToDate())
            _ = try load(dir, packed: packed)
            XCTAssertTrue(try upToDate())
        }
    }

    /// The files are the ones that were verified, but the manifest describes them differently. Reading experts from other
    /// offsets, or in another format, gives wrong answers without an error.
    func testEditedManifestIsRefused() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        let good = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        let key = String(moeLayers[1]), other = String(moeLayers[2])
        _ = try load(dir, packed: packed)
        let edits: [(String, (inout PackedManifest) -> Void)] = [
            ("reversed experts", {
                let l = $0.layers[key]!
                $0.layers[key]!.expertOffsets = (0..<l.numExperts).reversed().map { $0 * l.recordBytes }
                $0.layers[key]!.expertBytes = Array(repeating: l.recordBytes, count: l.numExperts)
            }),
            ("offsets without sizes", { m in
                let l = m.layers[key]!
                m.layers[key]!.expertOffsets = (0..<l.numExperts).map { $0 * l.recordBytes }
            }),
            ("swapped segments", {
                let a = $0.layers[key]!.segments[1].offset
                $0.layers[key]!.segments[1].offset = $0.layers[key]!.segments[2].offset
                $0.layers[key]!.segments[2].offset = a
            }),
            ("segment name", { $0.layers[key]!.segments[1].name = "w1.biases"; $0.layers[key]!.segments[2].name = "w1.scales" }),
            ("segment type", { $0.layers[key]!.segments[1].dtype = "float16" }),
            ("segment shape", { $0.layers[key]!.segments[0].shape.reverse() }),
            ("missing segment", { $0.layers[key]!.segments.removeLast() }),
            ("record size", { $0.layers[key]!.recordBytes += 4096 }),
            ("payload size", { $0.layers[key]!.payloadBytes -= 2 }),
            ("format", { $0.layers[key]!.mode = "mxfp4" }),
            ("bits", { $0.layers[key]!.bits = 4 }),
            ("group size", { $0.layers[key]!.groupSize = 32 }),
            ("fewer experts", { $0.layers[key]!.numExperts /= 2 }),
            ("hidden size", { $0.layers[key]!.hiddenDims *= 2 }),
            ("huge size", { $0.layers[key]!.inputDims = .max }),
            ("negative size", { $0.layers[key]!.numExperts = -1 }),
            ("pruned rows", { $0.layers[key]!.packedHiddenDims = 16 }),
            ("another layer's file", { m in
                let file = m.layers[key]!.file
                m.layers[key]!.file = m.layers[other]!.file
                m.layers[other]!.file = file
            }),
            ("another layer's number", { $0.layers[key]!.layerIdx = Int(other)! }),
            ("bad key", { $0.layers["0" + key] = $0.layers.removeValue(forKey: key) }),
            ("no layers", { $0.layers = [:] }),
        ]
        for (name, edit) in edits {
            var m = good
            edit(&m)
            try m.save(directory: packed)
            XCTAssertThrowsError(try load(dir, packed: packed), name) {
                XCTAssertTrue($0 is PackedExperts.DamagedPack, "\(name): \($0)")
            }
        }
        try good.save(directory: packed)
        XCTAssertEqual(try greedy(load(dir, packed: packed)), try greedy(load(dir)))

        // Repacking repairs a damaged manifest: the layer is not taken over as it is.
        var m = good
        m.layers[key]!.segments[1].offset += 2
        try m.save(directory: packed)
        let repaired = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed, layers: [moeLayers[1]])
        XCTAssertEqual(repaired.layers, good.layers)
        XCTAssertEqual(try greedy(load(dir, packed: packed)), try greedy(load(dir)))

        // What was compared once is only trusted for the layout it was compared with.
        let reader = try SafetensorsReader(path: dir), li = moeLayers[1]
        var layer = try XCTUnwrap(good.layer(li))
        XCTAssertEqual(PackRecord.load(directory: packed).layers[key], PackRecord.entry(for: layer, li, in: packed, tensors: reader))
        layer.expertOffsets = [0]
        XCTAssertNotEqual(PackRecord.load(directory: packed).layers[key], PackRecord.entry(for: layer, li, in: packed, tensors: reader))
    }

    /// Repacking for new weights deletes the old files first. Cancelled right then, there is no pack left.
    func testRepackCancelledBeforeTheFirstLayerLeavesNoPack() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        XCTAssertTrue(PackedExperts.hasPack(in: packed))
        _ = try makeOtherCheckpoint(in: dir)
        let polls = Box<Int>()
        XCTAssertThrowsError(try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed, isCancelled: {
            polls.append(1)
            return polls.all.count > 1   // the first poll comes before the old files are deleted
        })) { XCTAssertTrue($0 is PackCancelled, "\($0)") }
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: packed), [])
        XCTAssertFalse(PackedExperts.hasPack(in: packed))

        // Earlier versions left a manifest without layers behind.
        try PackedManifest(layers: [:], source: dir).save(directory: packed)
        XCTAssertFalse(PackedExperts.hasPack(in: packed))
        XCTAssertThrowsError(try load(dir, packed: packed)) { XCTAssertTrue($0 is PackedExperts.DamagedPack, "\($0)") }
        try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        XCTAssertTrue(PackedExperts.hasPack(in: packed))
        XCTAssertEqual(try greedy(load(dir, packed: packed)), try greedy(load(dir)))
    }

    /// A loaded model keeps the deleted files of its pack open, and they keep their space.
    func testRepackingDoesNotCountSpaceALoadedModelHolds() throws {
        for newWeights in [true, false] {
            let dir = try makeCheckpoint(), packed = dir + "/packed"
            let manifest = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
            if newWeights { _ = try makeOtherCheckpoint(in: dir) }
            let total = Int64(manifest.totalBytes), names = try FileManager.default.contentsOfDirectory(atPath: packed).sorted()
            func repack(free: Int64) throws {
                _ = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed, layers: nil, isCancelled: nil,
                                                           onProgress: nil, freeBytes: { _ in free })
            }
            var model: PreadExpertStreamer? = try PreadExpertStreamer(directory: packed)
            XCTAssertThrowsError(try repack(free: total - 1), "newWeights=\(newWeights)") {
                XCTAssertTrue("\($0)".contains("unload the model"), "\($0)")
            }
            XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: packed).sorted(), names, "nothing was deleted")
            withExtendedLifetime(model) {}
            model = nil
            // Outdated files are deleted up front. Current ones are replaced one by one.
            let layer = Int64(try XCTUnwrap(manifest.layer(moeLayers[0])).fileBytes)
            if !newWeights { XCTAssertThrowsError(try repack(free: layer - 1)) { XCTAssertFalse("\($0)".contains("unload"), "\($0)") } }
            try repack(free: newWeights ? 0 : layer)
            // With room for a second copy, a loaded model is no obstacle.
            model = try PreadExpertStreamer(directory: packed)
            try repack(free: total)
            withExtendedLifetime(model) {}
        }

        // Another hard link keeps the space too.
        let dir = try makeCheckpoint()
        try Data(count: 10).write(to: URL(fileURLWithPath: dir + "/a"))
        XCTAssertEqual(PackedExpertsWriter.filesKeepingTheirSpace(["a", "missing"], in: dir), [])
        try FileManager.default.linkItem(atPath: dir + "/a", toPath: dir + "/b")
        XCTAssertEqual(PackedExpertsWriter.filesKeepingTheirSpace(["a", "missing"], in: dir), ["a"])
    }

    /// Weights edited in place, between the sampled windows, with the file's dates put back.
    func testSavedSessionsEndWithTheirWeightsEvenIfDatesAreKept() throws {
        let dir = try makeCheckpoint(), cache = dir + "/sessions"
        func engine() throws -> MistralEngine {
            var o = options()
            o.sessionSlots = 1
            o.diskSessionCacheEnabled = true
            o.diskSessionCacheDirectory = cache
            return try MistralEngine.load(reader: SafetensorsReader(path: dir), config: Self.cfg, options: o, context: TS.ctx)
        }
        func generate(_ e: MistralEngine, _ prompt: [Int], cache: Bool = true) throws -> ([Int], TelemetrySnapshot) {
            var o = GenerationOptions(maxTokens: 6, useMTP: false)
            o.stopOnEOS = false
            o.usePrefixCache = cache
            let r = try e.generateTokens(prompt: prompt, options: o)
            return (r.tokens, r.telemetry)
        }
        let chat = (0..<30).map { ($0 * 31 + 5) % 512 }
        let first = try engine()
        _ = try generate(first, chat)
        let next = first.liveTokens + [8, 9]
        _ = try generate(first, [1, 2, 3])
        first.diskSessionStore?.flush()
        XCTAssertEqual(try generate(engine(), next).1.prefixCacheSource, "disk")

        try edit(dir, layer: moeLayers[1], expert: 0, segment: "w2.weight", keepDates: true)
        let changed = try engine()
        XCTAssertNotEqual(changed.sessionChecksum, first.sessionChecksum)
        let (tokens, tel) = try generate(changed, next)
        XCTAssertEqual(tel.cachedPrefixTokens, 0)
        XCTAssertEqual(tokens, try generate(changed, next, cache: false).0)

        // Files replaced after they were opened don't lend their identity to the weights already read.
        let reader = try SafetensorsReader(path: dir)
        try FileManager.default.copyItem(atPath: dir + "/model.safetensors", toPath: dir + "/copy")
        _ = try FileManager.default.replaceItemAt(URL(fileURLWithPath: dir + "/model.safetensors"),
                                                  withItemAt: URL(fileURLWithPath: dir + "/copy"))
        let opened = try MistralEngine.load(reader: reader, config: Self.cfg, options: options(), context: TS.ctx)
        XCTAssertEqual(opened.sessionChecksum, changed.sessionChecksum)
        XCTAssertNotEqual(try load(dir).sessionChecksum, changed.sessionChecksum)
    }

    func testRepackingCountsTheSpaceItFrees() {
        let layer = 100, all = Array(repeating: (old: layer, new: layer), count: 28)
        // Replacing in place needs room for one temporary file.
        XCTAssertEqual(PackedExpertsWriter.peakNewBytes(replacing: all, freed: 0), layer)
        let fresh = Array(repeating: (old: 0, new: layer), count: 28)
        XCTAssertEqual(PackedExpertsWriter.peakNewBytes(replacing: fresh, freed: 0), 28 * layer)
        // A new revision: the outdated files go first, so the pack fits where the old one was.
        XCTAssertEqual(PackedExpertsWriter.peakNewBytes(replacing: fresh, freed: 28 * layer), 0)
        XCTAssertEqual(PackedExpertsWriter.peakNewBytes(replacing: fresh, freed: 27 * layer), layer)
        XCTAssertEqual(PackedExpertsWriter.peakNewBytes(replacing: [(old: 50, new: 100), (old: 0, new: 100)], freed: 0), 150)
    }

    func testDamagedPackIsRefused() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        let layer = try XCTUnwrap(PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed).layer(moeLayers[2]))
        let w2 = try XCTUnwrap(layer.segment("w2.weight"))
        let h = try FileHandle(forUpdating: URL(fileURLWithPath: packed + "/" + layer.file))
        try h.seek(toOffset: UInt64(layer.fileOffset(expert: 0) + w2.offset))
        let old = try XCTUnwrap(h.read(upToCount: 1))
        try h.seek(toOffset: UInt64(layer.fileOffset(expert: 0) + w2.offset))
        try h.write(contentsOf: Data(old.map { ~$0 }))
        try h.close()
        XCTAssertThrowsError(try load(dir, packed: packed)) {
            XCTAssertEqual(($0 as? PackedExperts.WrongCheckpoint)?.layers, [moeLayers[2]], "\($0)")
        }
    }

    /// A layer left out of a repack can't be used any more, and nothing would list its file for deletion.
    func testPartialRepackRemovesOutdatedFiles() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        try Data("keep".utf8).write(to: URL(fileURLWithPath: packed + "/layer_99.bin"))
        _ = try makeOtherCheckpoint(in: dir)
        let m = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed, layers: [moeLayers[0]])
        let files = try FileManager.default.contentsOfDirectory(atPath: packed).filter { $0.hasSuffix(".bin") }
        XCTAssertEqual(files.sorted(), [try XCTUnwrap(m.layer(moeLayers[0])).file, "layer_99.bin"].sorted())
    }

    /// Flash ships without a second copy of its experts, so there is nothing to compare its pack with.
    func testPackThatIsTheOnlyCopyMustBelongToTheFolder() throws {
        let full = try makeCheckpoint()
        let expected = try greedy(load(full))
        let manifest = try PackedExpertsWriter.packCheckpoint(modelDirectory: full, to: full + "/packed")
        let slim = full + "/slim"
        try FileManager.default.createDirectory(atPath: slim, withIntermediateDirectories: true)
        let reader = try SafetensorsReader(path: full), streamed = PackedExperts.streamedTensorNames(manifest)
        try SafetensorsWriter.write(try reader.tensorNames.filter { !streamed.contains($0) }.map { name in
            let t = try reader.info(name)
            return .init(name: name, dtype: t.dtype, shape: t.shape,
                         data: Data(bytes: try reader.rawPointer(name), count: t.byteCount))
        }, to: slim + "/model.safetensors")

        XCTAssertThrowsError(try load(slim, packed: full + "/packed")) {
            XCTAssertEqual(($0 as? PackedExperts.WrongCheckpoint)?.layers, [], "\($0)")
        }
        // Stored with the model, here through a symbolic link.
        try FileManager.default.createSymbolicLink(atPath: slim + "/packed_experts", withDestinationPath: full + "/packed")
        let linked = try load(slim, packed: slim + "/packed_experts")
        XCTAssertEqual(try greedy(linked), expected)

        // Its bytes are part of the identity saved sessions are filed under.
        let before = linked.sessionChecksum
        let file = full + "/packed/" + (try XCTUnwrap(manifest.layer(moeLayers[0]))).file
        let h = try FileHandle(forUpdating: URL(fileURLWithPath: file))
        try h.write(contentsOf: Data([0xff, 0x00, 0xff]))
        try h.close()
        XCTAssertNotEqual(try load(slim, packed: slim + "/packed_experts").sessionChecksum, before)
    }

    // MARK: Failed reads

    func testFailedReadsLeaveNothingResidentAndRecover() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        let layout = try XCTUnwrap(PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed).layer(moeLayers[0]))
        let file = URL(fileURLWithPath: packed + "/" + layout.file)
        let good = try Data(contentsOf: file)
        // Rewritten in place, since the streamer keeps its file descriptor open.
        func write(_ data: Data) throws {
            let h = try FileHandle(forWritingTo: file)
            try h.truncate(atOffset: 0)
            try h.write(contentsOf: data)
            try h.close()
        }
        let streamer = try PreadExpertStreamer(directory: packed)
        let layer = try StreamedExpertLayer(context: TS.ctx, streamer: streamer, layer: moeLayers[0], hotSlots: 3, coldSlots: 4)
        let lut = layer.slotLUTBuffer.contents().assumingMemoryBound(to: Int32.self)
        func assertHolds(_ e: Int, _ slot: Int32) {
            let off = layout.fileOffset(expert: e)
            XCTAssertEqual(Data(bytes: layer.slab.pointer(slot: Int(slot)), count: layout.payloadBytes),
                           good.subdata(in: off..<(off + layout.payloadBytes)), "expert \(e)")
        }

        // Expert 0 is still readable, 5 and 7 are not: the whole batch is given up.
        try write(good.prefix(layout.recordBytes))
        XCTAssertThrowsError(try layer.resolve(expertIds: [0, 5, 7]))
        XCTAssertEqual(layer.residentExpertsByHeat(), [])
        XCTAssertEqual(layer.warmFraction, 0)
        XCTAssertTrue((0..<layout.numExperts).allSatisfy { lut[$0] == -1 })
        XCTAssertThrowsError(try layer.warmLoad(experts: [5, 7]))
        XCTAssertEqual(layer.residentExpertsByHeat(), [])

        try write(good)
        for (e, slot) in zip([0, 5, 7], try layer.resolve(expertIds: [0, 5, 7])) { assertHolds(e, slot) }
        XCTAssertEqual(layer.warmFraction, 1)

        // A failed replacement loses the newcomer and the expert it displaced, but not the others.
        try write(Data())
        XCTAssertThrowsError(try layer.resolve(expertIds: [9]))
        let left = Set(layer.residentExpertsByHeat())
        XCTAssertEqual(left.count, 2)
        XCTAssertTrue(left.isSubset(of: [0, 5, 7]))
        try write(good)
        for (e, slot) in zip([9, 0, 5, 7], try layer.resolve(expertIds: [9, 0, 5, 7])) { assertHolds(e, slot) }
    }

    /// Experts that a long prompt used in every row once kept newer ones out, and each round read those again.
    func testExpertsAreNotReadAgainInTheNextRound() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        let streamer = try PreadExpertStreamer(directory: packed)
        let layer = try StreamedExpertLayer(context: TS.ctx, streamer: streamer, layer: moeLayers[0], hotSlots: 4, coldSlots: 4)
        let prompt = (0..<32).flatMap { _ in [Int32](0..<4) }
        for _ in 0..<8 { _ = try layer.resolve(expertIds: prompt) }
        XCTAssertEqual(streamer.stats.reads, 4)
        for _ in 0..<5 { _ = try layer.resolve(expertIds: [20, 21]) }
        XCTAssertEqual(streamer.stats.reads, 6, "read once, then cached")
    }

    func testReplyAfterAFailedReadMatchesAFreshEngine() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        let manifest = try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        let expected = try greedy(load(dir))
        let file = URL(fileURLWithPath: packed + "/" + (try XCTUnwrap(manifest.layer(moeLayers[1]))).file)
        let good = try Data(contentsOf: file)
        let e = try load(dir, packed: packed)
        let h = try FileHandle(forWritingTo: file)
        try h.truncate(atOffset: 0)
        XCTAssertThrowsError(try greedy(e))
        XCTAssertThrowsError(try greedy(e), "still unreadable, so nothing may be answered from the failed load")
        try h.write(contentsOf: good)
        try h.close()
        XCTAssertEqual(try greedy(e), expected)
    }

    // MARK: Reads that never return

    func testStalledReadGivesUpAndBlocksTheSlabsUntilItReturns() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        let layout = try XCTUnwrap(PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed).layer(moeLayers[0]))
        let good = try Data(contentsOf: URL(fileURLWithPath: packed + "/" + layout.file))
        let ssd = StallingSSD()
        defer { ssd.answer() }
        let streamer = try PreadExpertStreamer(directory: packed)
        streamer.readCall = ssd.read
        streamer.stallSeconds = 0.2
        let layer = try StreamedExpertLayer(context: TS.ctx, streamer: streamer, layer: moeLayers[0], hotSlots: 3, coldSlots: 4)

        ssd.stall(at: layout.fileOffset(expert: 5))
        XCTAssertThrowsError(try layer.resolve(expertIds: [0, 5, 7])) {
            XCTAssertTrue("\($0)".contains(layout.file), "\($0)")
        }
        XCTAssertEqual(layer.residentExpertsByHeat(), [])
        // Expert 9 is readable, but the late read could still overwrite its slot.
        let before = ssd.reads
        XCTAssertThrowsError(try layer.resolve(expertIds: [9]))
        XCTAssertEqual(ssd.reads, before, "refused without reading")

        ssd.answer()
        let deadline = Date() + 5
        while (try? streamer.checkNotStalled()) == nil, Date() < deadline { usleep(1000) }
        for (e, slot) in zip([0, 5, 7], try layer.resolve(expertIds: [0, 5, 7])) {
            let off = layout.fileOffset(expert: e)
            XCTAssertEqual(Data(bytes: layer.slab.pointer(slot: Int(slot)), count: layout.payloadBytes),
                           good.subdata(in: off..<(off + layout.payloadBytes)), "expert \(e)")
        }
    }

    /// Slow is not stalled: a batch may take longer than the limit while its reads keep finishing.
    func testSlowReadsAreNotStalled() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        let streamer = try PreadExpertStreamer(directory: packed), oneAtATime = NSLock()
        streamer.stallSeconds = 0.4
        streamer.readCall = { fd, dst, count, offset in
            oneAtATime.withLock { usleep(100_000); return pread(fd, dst, count, offset) }
        }
        let layer = try StreamedExpertLayer(context: TS.ctx, streamer: streamer, layer: moeLayers[0], hotSlots: 10, coldSlots: 4)
        let start = Date()
        _ = try layer.resolve(expertIds: (0..<10).map(Int32.init))
        XCTAssertGreaterThan(Date().timeIntervalSince(start), 0.8)
    }

    func testStalledReadEndsTheReplyAndLetsTheModelUnload() throws {
        let dir = try makeCheckpoint(), packed = dir + "/packed"
        try PackedExpertsWriter.packCheckpoint(modelDirectory: dir, to: packed)
        let expected = try greedy(load(dir))
        let ssd = StallingSSD()
        defer { ssd.answer() }
        let e = try load(dir, packed: packed), streamer = try XCTUnwrap(e.streamer)
        streamer.readCall = ssd.read
        streamer.stallSeconds = 0.2
        ssd.stall()
        XCTAssertThrowsError(try greedy(e))
        XCTAssertThrowsError(try greedy(e), "the read is still pending")

        ssd.answer()
        let deadline = Date() + 5
        while (try? streamer.checkNotStalled()) == nil, Date() < deadline { usleep(1000) }
        XCTAssertEqual(try greedy(e), expected, "usable again once the read has returned")

        var other: MistralEngine? = try load(dir, packed: packed)
        other?.streamer?.readCall = ssd.read
        other?.streamer?.stallSeconds = 0.2
        ssd.stall()
        XCTAssertThrowsError(try greedy(XCTUnwrap(other)))
        let released = expectation(description: "unloaded while the read is still pending")
        DispatchQueue.global().async { [engine = other] in engine?.releaseResources(); released.fulfill() }
        wait(for: [released], timeout: 5)
        other = nil
    }
}
