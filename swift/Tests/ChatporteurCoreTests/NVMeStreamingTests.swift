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
}
