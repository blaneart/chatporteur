import Darwin
import Foundation

/// `.mfpack` packed-experts format (identical to `chatporteur.streaming.packed_experts`):
///
///     packed_experts/
///       manifest.json
///       layer_03.bin   # expert e lives at [e * record_bytes, e * record_bytes + payload_bytes)
///
/// Each record = `w1.weight, w1.scales, [w1.biases], w2.weight, w2.scales, [w2.biases]` for ONE expert,
/// padded to a 4096-byte multiple so a cold expert costs exactly one page-aligned `pread`.
public enum PackedExperts {
    public struct InfeasibleRAMBudget: Error, LocalizedError, CustomStringConvertible {
        public let budgetGiB: Double
        public var errorDescription: String? { description }
        public var description: String { "RAM budget of \(Int(budgetGiB)) GiB cannot fit the minimum expert cache, the context window and runtime headroom. Raise the budget or choose a smaller context window." }
        public init(budgetGiB: Double) { self.budgetGiB = budgetGiB }
    }
    public static let pageSize = 4096
    public static let manifestName = "manifest.json"
    /// `PackRecord`, next to the manifest.
    public static let verificationName = "verified.json"
    public static let formatName = "mfpack"
    public static let formatVersion = 1
    public static let segmentOrder = ["w1.weight", "w1.scales", "w1.biases", "w2.weight", "w2.scales", "w2.biases"]
    /// oQh2 puts `w2` and fixed-size `w1` metadata first so `w1.weight` can be truncated per expert on disk
    /// when dead neurons (`rscale < 2^-15`) are pruned, keeping all other segment offsets constant in the slab.
    public static let oqhSegmentOrder = ["w2.weight", "w2.rscale", "w1.rscale", "w1.row_idx", "w1.weight"]
    public static let allStreamedSegments = [
        "w1.weight", "w1.scales", "w1.biases", "w1.rscale",
        "w2.weight", "w2.scales", "w2.biases", "w2.rscale",
    ]

    @inline(__always) public static func roundUp(_ n: Int, _ a: Int = pageSize) -> Int { (n + a - 1) / a * a }

    /// Trunk MoE expert tensor prefix (`model.layers.N.mlp.switch_mlp.` or `.mlp.experts.`); MTP experts stay resident.
    public static func switchPrefix(layer: Int, prefix: String = "model.layers") -> String {
        "\(prefix).\(layer).mlp.switch_mlp."
    }

    public static func expertPrefix(reader: SafetensorsReader, layer: Int, prefix: String = "model.layers") -> String {
        let sw = switchPrefix(layer: layer, prefix: prefix)
        if reader.tensors[sw + "w1.weight"] != nil { return sw }
        return "\(prefix).\(layer).mlp.experts."
    }

    /// Names of the checkpoint tensors a manifest's layers replace (never loaded when streaming; keeps `oqh_signs` resident).
    public static func streamedTensorNames(_ manifest: PackedManifest, prefix: String = "model.layers") -> Set<String> {
        var names = Set<String>()
        for li in manifest.layerIndices {
            let isOqh = manifest.layer(li)?.mode == "oqh2"
            if isOqh {
                for seg in ["w1.weight", "w1.rscale", "w2.weight", "w2.rscale"] {
                    names.insert("\(prefix).\(li).mlp.experts.\(seg)")
                }
            } else {
                for seg in segmentOrder {
                    names.insert(switchPrefix(layer: li, prefix: prefix) + seg)
                }
            }
        }
        return names
    }

    // MARK: Header-only checkpoint inspection

    /// Per-layer packed geometry derived from safetensors headers only (no weight bytes are read).
    struct LayerGeometry { let layer: Int; let numExperts: Int; let recordBytes: Int; let mode: String; let bits: Int; let groupSize: Int }

    static func geometry(reader: SafetensorsReader, layer li: Int, prefix: String = "model.layers") -> LayerGeometry? {
        let p = expertPrefix(reader: reader, layer: li, prefix: prefix)
        guard let w1 = reader.tensors[p + "w1.weight"], w1.shape.count == 3, w1.shape[0] > 0 else { return nil }
        let E = w1.shape[0]
        if let r1 = reader.tensors[p + "w1.rscale"], r1.shape.count == 2 {
            var payload = 0
            for seg in oqhSegmentOrder {
                if let t = reader.tensors[p + seg] {
                    payload = roundUp(payload, 16)
                    payload += t.byteCount / E
                }
            }
            let block = reader.tensors[p + "w1.oqh_signs"]?.shape.last ?? 256
            return LayerGeometry(layer: li, numExperts: E, recordBytes: roundUp(payload), mode: "oqh2",
                                 bits: 2, groupSize: block)
        }
        guard let s1 = reader.tensors[p + "w1.scales"], s1.shape.count == 3 else { return nil }
        let affine = reader.tensors[p + "w1.biases"] != nil
        let group = affine ? 64 : 32
        let bits = s1.shape[2] > 0 ? w1.shape[2] * 32 / (s1.shape[2] * group) : (affine ? 2 : 4)
        var payload = 0
        for seg in segmentOrder { if let t = reader.tensors[p + seg] { payload += t.byteCount / E } }
        return LayerGeometry(layer: li, numExperts: E, recordBytes: roundUp(payload), mode: affine ? "affine" : "mxfp4",
                             bits: bits, groupSize: group)
    }

    static func moeLayerIndices(reader: SafetensorsReader, prefix: String = "model.layers") -> [Int] {
        let head = prefix + "."
        let tails = [".mlp.switch_mlp.w1.weight", ".mlp.experts.w1.weight"]
        var found = Set<Int>()
        for n in reader.tensors.keys where n.hasPrefix(head) {
            for tail in tails where n.hasSuffix(tail) {
                if let li = Int(n.dropFirst(head.count).dropLast(tail.count)) { found.insert(li) }
            }
        }
        return found.sorted()
    }

    /// All trunk MoE layers of a checkpoint, their quant format and the exact `.mfpack` bytes per layer — from the
    /// safetensors headers alone (milliseconds, zero weight reads).
    public static func detectMoELayers(in modelDirectory: String) throws
        -> (layers: [Int], estimatedBytesPerLayer: Int64, mode: String, bits: Int, groupSize: Int) {
        let reader = try SafetensorsReader(path: modelDirectory)
        let layers = moeLayerIndices(reader: reader)
        let geos = layers.compactMap { geometry(reader: reader, layer: $0) }
        guard let g = geos.first else { return (layers, 0, "affine", 2, 64) }
        let total = geos.reduce(Int64(0)) { $0 + Int64($1.recordBytes) * Int64($1.numExperts) }
        return (layers, total / Int64(geos.count), g.mode, g.bits, g.groupSize)
    }

    /// Bytes of every checkpoint tensor except the given streamed layers' MoE experts (header-only).
    public static func nonStreamedBytes(in modelDirectory: String, streamedLayers: [Int], includeMTP: Bool = true) throws -> Int {
        let reader = try SafetensorsReader(path: modelDirectory)
        var streamed = Set<String>()
        for li in streamedLayers {
            for sub in ["mlp.switch_mlp.", "mlp.experts."] {
                for seg in allStreamedSegments { streamed.insert("model.layers.\(li).\(sub)\(seg)") }
            }
        }
        return reader.tensors.values.reduce(0) { acc, t in
            streamed.contains(t.name) || (!includeMTP && t.name.hasPrefix("mtp.")) ? acc : acc + t.byteCount
        }
    }

    // MARK: Hot-slot budget planner

    /// Default KV / scratch / Metal-heap headroom kept free inside a RAM budget.
    public static let defaultHeadroomBytes = 2 << 30

    /// Headroom reserving at least `defaultHeadroomBytes` (2 GiB) and at least `kvCacheBytes + 1 GiB` for scratch/Metal heap.
    /// `chunkBytes` is `MistralModelConfig.longChunkBytes`, which that GiB doesn't cover.
    public static func headroomBytes(forKVCacheBytes kvCacheBytes: Int, chunkBytes: Int = 0) -> Int {
        max(defaultHeadroomBytes, kvCacheBytes + chunkBytes + (1 << 30))
    }

    /// Smart default cold staging slots per streamed layer:
    /// Nano (~42 MiB/slot across 28 layers) keeps `topK * 8` (80 slots = 3.4 GiB);
    /// large models like Flash 422B (~180 MiB/slot across 36 layers) use `max(topK * 2, 20)` (~3.6 GiB)
    /// so ~11 GiB stays available for hot LFRU slots (misses > coldSlots automatically split cleanly).
    public static func defaultColdSlots(config: MistralModelConfig, manifest: PackedManifest, maxRows: Int = 8) -> Int {
        let bytesPerSlot = manifest.layers.values.reduce(0) { $0 + $1.recordBytes }
        if bytesPerSlot > (100 << 20) {
            return max(config.numExpertsPerTok * 2, 20)
        }
        return config.numExpertsPerTok * max(1, min(8, maxRows))
    }

    /// Nano's original experts. Like oQh2 ones, they are read in long prompt chunks (`EngineOptions.streamedPrefillChunkRows`).
    public static func allMXFP4(_ manifest: PackedManifest) -> Bool {
        !manifest.layers.isEmpty && manifest.layers.values.allSatisfy { $0.mode == "mxfp4" }
    }

    /// Nano's hot slots sit in the same slab as its staging slots, so each can also serve a one-off read. Keep one full token
    /// in staging and let the other slots hold experts between rounds. Apply after budgeting: the total stays the same.
    public static func retainInlineExperts(config: MistralModelConfig, manifest: PackedManifest,
                                           hot: inout [Int: Int], cold: inout Int) {
        let layers = manifest.layers.values
        guard config.nRoutedExperts == 512, config.numExpertsPerTok == 10, cold > config.numExpertsPerTok, !layers.isEmpty,
              layers.allSatisfy({ $0.mode == "mxfp4" })
                || layers.allSatisfy({ $0.mode == "affine" && $0.bits == 2 && $0.numExperts == 512 }) else { return }
        let extra = cold - config.numExpertsPerTok
        hot = hot.mapValues { min(config.nRoutedExperts, $0 + extra) }
        cold = config.numExpertsPerTok
    }

    /// What `PromptStaging` allocates for experts. The app budgets for it too.
    public static func promptStagingBytes(_ manifest: PackedManifest, slots: Int = EngineOptions().promptStagingSlots) -> Int {
        2 * slots * (manifest.layers.values.map(\.recordBytes).max() ?? 0)
    }

    /// Staging slots in the single slab shared by all oQh2 layers. The engine allocates this many and the app budgets for
    /// it, so both must call this. 104 slots (~575 MB) gives ~78 Region B prefetch slots (> all ~68 row-0 misses across
    /// 36 Flash layers + early row-1 misses) and fits large wave-batched prefill chunks cleanly.
    public static func sharedColdSlots(config: MistralModelConfig) -> Int {
        max(config.numExpertsPerTok * 8, 104)
    }

    /// Largest LFRU hot-slot count per streamed layer (clamped to `16...numExperts`) such that
    /// `nonStreamedBytes + streamedLayers * (hotSlots + coldSlots) * recordBytes + headroom <= ramBudgetGB GiB`.
    public static func planHotSlots(ramBudgetGB: Double, numExperts: Int, coldSlots: Int, streamedLayers: Int,
                                    recordBytes: Int, nonStreamedBytes: Int,
                                    headroomBytes: Int = defaultHeadroomBytes) -> Int {
        let lo = min(16, max(1, numExperts)), hi = max(lo, numExperts)
        guard streamedLayers > 0, recordBytes > 0 else { return hi }
        let budget = ramBudgetGB * 1024 * 1024 * 1024
        let free = budget - Double(nonStreamedBytes) - Double(headroomBytes)
        let perSlot = Double(streamedLayers) * Double(recordBytes)
        let slots = Int((free / perSlot).rounded(.down)) - coldSlots
        return min(hi, max(lo, slots))
    }

    /// `planHotSlots` for a packed manifest (sums exact per-layer `recordBytes` so pruned layers buy extra hot slots).
    /// When `sharedColdSlab` is true, cold staging slots are allocated ONCE globally (`coldSlots * maxRecordBytes`)
    /// instead of once per layer, freeing ~3.5 GiB on Flash 422B (+18 hot slots/layer!).
    public static func planHotSlots(ramBudgetGB: Double, config: MistralModelConfig, manifest: PackedManifest,
                                    nonStreamedBytes: Int, coldSlots: Int? = nil,
                                    headroomBytes: Int = defaultHeadroomBytes,
                                    sharedColdSlab: Bool = false) -> Int {
        let totalPerSlot = manifest.layers.values.reduce(0) { $0 + $1.recordBytes }
        let maxRec = manifest.layers.values.map(\.recordBytes).max() ?? 0
        let E = manifest.layers.values.map(\.numExperts).max() ?? config.nRoutedExperts
        let cold = coldSlots ?? defaultColdSlots(config: config, manifest: manifest)
        if sharedColdSlab {
            let sharedColdBytes = cold * maxRec
            return planHotSlots(ramBudgetGB: ramBudgetGB, numExperts: E, coldSlots: 0,
                                streamedLayers: 1, recordBytes: totalPerSlot,
                                nonStreamedBytes: nonStreamedBytes + sharedColdBytes,
                                headroomBytes: headroomBytes)
        }
        return planHotSlots(ramBudgetGB: ramBudgetGB, numExperts: E, coldSlots: cold,
                            streamedLayers: 1, recordBytes: totalPerSlot, nonStreamedBytes: nonStreamedBytes,
                            headroomBytes: headroomBytes)
    }

    /// Non-uniform per-layer hot-slot allocation (`omlx #6752`): concentrates extra residency in early layers
    /// (`earlyBoost > 1.0`, e.g. `1.5` gives early layers 50% more slots while keeping total slab bytes within budget).
    public static func planPerLayerHotSlots(ramBudgetGB: Double, config: MistralModelConfig, manifest: PackedManifest,
                                            nonStreamedBytes: Int, coldSlots: Int, sharedColdSlab: Bool,
                                            earlyBoost: Double = 1.0,
                                            headroomBytes: Int = defaultHeadroomBytes) -> [Int: Int] {
        let indices = manifest.layerIndices
        guard !indices.isEmpty else { return [:] }
        let base = planHotSlots(ramBudgetGB: ramBudgetGB, config: config, manifest: manifest,
                                nonStreamedBytes: nonStreamedBytes, coldSlots: coldSlots,
                                headroomBytes: headroomBytes, sharedColdSlab: sharedColdSlab)
        if abs(earlyBoost - 1.0) < 0.01 {
            return Dictionary(uniqueKeysWithValues: indices.map { ($0, min(base, manifest.layer($0)?.numExperts ?? base)) })
        }
        // Compute exact slab byte budget available for hot slots across all streamed layers.
        let maxRec = manifest.layers.values.map(\.recordBytes).max() ?? 0
        let coldBytes = sharedColdSlab ? (coldSlots * maxRec) : manifest.layers.values.reduce(0) { $0 + coldSlots * $1.recordBytes }
        let budgetBytes = max(0.0, ramBudgetGB * 1024 * 1024 * 1024 - Double(nonStreamedBytes + headroomBytes + coldBytes))
        // Weight early third (and final 2 edge layers) higher; scale linearly to fit exact byte budget.
        let cut = indices.count / 3
        var weights: [Int: Double] = [:]
        for (pos, li) in indices.enumerated() {
            if pos < cut { weights[li] = earlyBoost }
            else if pos >= indices.count - 2 { weights[li] = 1.0 + (earlyBoost - 1.0) * 0.5 }
            else { weights[li] = 1.0 }
        }
        let weightedCost = indices.reduce(0.0) { acc, li in
            acc + (weights[li] ?? 1.0) * Double(manifest.layer(li)?.recordBytes ?? maxRec)
        }
        guard weightedCost > 0 else {
            return Dictionary(uniqueKeysWithValues: indices.map { ($0, base) })
        }
        let scale = budgetBytes / weightedCost
        var out: [Int: Int] = [:]
        for li in indices {
            let E = manifest.layer(li)?.numExperts ?? config.nRoutedExperts
            let s = Int(((weights[li] ?? 1.0) * scale).rounded(.down))
            out[li] = min(E, max(16, s))
        }
        return out
    }

    /// Returns nil when the budget cannot hold the resident tensors, headroom, cold slab and
    /// the minimum 16 hot slots per streamed layer. App and engine both use this exact plan.
    public static func feasiblePerLayerHotSlots(ramBudgetGB: Double, config: MistralModelConfig,
                                                manifest: PackedManifest, nonStreamedBytes: Int,
                                                coldSlots: Int, sharedColdSlab: Bool,
                                                earlyBoost: Double = 1.0,
                                                headroomBytes: Int = defaultHeadroomBytes) -> [Int: Int]? {
        guard ramBudgetGB.isFinite, ramBudgetGB > 0, ramBudgetGB < Double(Int.max) / 1_073_741_824,
              earlyBoost.isFinite, earlyBoost > 0, !manifest.layerIndices.isEmpty else { return nil }
        let layers = manifest.layerIndices
        let coldBytes = sharedColdSlab
            ? coldSlots * (manifest.layers.values.map(\.recordBytes).max() ?? 0)
            : layers.reduce(0) { $0 + coldSlots * (manifest.layer($1)?.recordBytes ?? 0) }
        let minimumHotBytes = layers.reduce(0) { $0 + min(16, manifest.layer($1)?.numExperts ?? config.nRoutedExperts) * (manifest.layer($1)?.recordBytes ?? 0) }
        let fixedBytes = nonStreamedBytes + headroomBytes + coldBytes
        guard Double(fixedBytes + minimumHotBytes) <= ramBudgetGB * 1_073_741_824 else { return nil }
        var plan = planPerLayerHotSlots(ramBudgetGB: ramBudgetGB, config: config, manifest: manifest,
                                        nonStreamedBytes: nonStreamedBytes, coldSlots: coldSlots,
                                        sharedColdSlab: sharedColdSlab, earlyBoost: earlyBoost,
                                        headroomBytes: headroomBytes)
        // Weighted rounding can push several layers up to the 16-slot floor at once. Preserve
        // feasibility by falling back to the exact floor plan when that happens near the limit.
        let bytesForHot: ([Int: Int]) -> Int = { slots in
            layers.reduce(0) { $0 + (slots[$1] ?? 0) * (manifest.layer($1)?.recordBytes ?? 0) }
        }
        let availableHotBytes = Int(ramBudgetGB * 1_073_741_824) - fixedBytes
        if bytesForHot(plan) > availableHotBytes {
            plan = Dictionary(uniqueKeysWithValues: layers.map { ($0, min(16, manifest.layer($0)?.numExperts ?? config.nRoutedExperts)) })
        }
        return bytesForHot(plan) <= availableHotBytes ? plan : nil
    }

    /// Pack a checkpoint's MoE experts (forwards to `PackedExpertsWriter.packCheckpoint`).
    @discardableResult
    public static func packCheckpoint(modelDirectory: String, to outputDirectory: String, layers: [Int]? = nil,
                                      isCancelled: (@Sendable () -> Bool)? = nil,
                                      onProgress: (@Sendable (PackProgress) -> Void)? = nil) throws -> PackedManifest {
        try PackedExpertsWriter.packCheckpoint(modelDirectory: modelDirectory, to: outputDirectory, layers: layers,
                                               isCancelled: isCancelled, onProgress: onProgress)
    }
}

/// Progress of `PackedExpertsWriter.packCheckpoint`.
public struct PackProgress: Sendable, Equatable {
    public let completedLayers: Int
    public let totalLayers: Int
    public let currentLayer: Int
    public let bytesWritten: Int64
    public init(completedLayers: Int, totalLayers: Int, currentLayer: Int, bytesWritten: Int64) {
        self.completedLayers = completedLayers; self.totalLayers = totalLayers
        self.currentLayer = currentLayer; self.bytesWritten = bytesWritten
    }
}

public struct PackCancelled: Error, LocalizedError, CustomStringConvertible {
    public init() {}
    public var description: String { "packing cancelled" }
    public var errorDescription: String? { description }
}

public struct PackedSegment: Codable, Sendable, Equatable {
    public var name: String
    public var dtype: String
    public var shape: [Int]
    public var offset: Int
    public var nbytes: Int
}

public struct PackedLayer: Codable, Sendable, Equatable {
    public var layerIdx: Int
    public var file: String
    public var numExperts: Int
    public var recordBytes: Int
    public var payloadBytes: Int
    public var mode: String
    public var bits: Int
    public var groupSize: Int
    public var inputDims: Int
    public var hiddenDims: Int
    public var segments: [PackedSegment]
    /// Optional compacted W1 row count (`<= hiddenDims`) when dead neurons (`rscale < 2^-15`) were pruned.
    public var packedHiddenDims: Int?
    /// Optional per-expert page-aligned file offsets & read sizes (variable-length on-disk records for pruned W1).
    public var expertOffsets: [Int]?
    public var expertBytes: [Int]?

    enum CodingKeys: String, CodingKey {
        case layerIdx = "layer_idx", file, numExperts = "num_experts", recordBytes = "record_bytes"
        case payloadBytes = "payload_bytes", mode, bits, groupSize = "group_size", inputDims = "input_dims"
        case hiddenDims = "hidden_dims", segments
        case packedHiddenDims = "packed_hidden_dims", expertOffsets = "expert_offsets", expertBytes = "expert_bytes"
    }

    public var hasBiases: Bool { segments.contains { $0.name.hasSuffix(".biases") } }
    public var isPrunedW1: Bool { segment("w1.row_idx") != nil }

    public func segment(_ name: String) -> PackedSegment? { segments.first { $0.name == name } }

    public func fileOffset(expert e: Int) -> Int {
        if let offs = expertOffsets, e >= 0, e < offs.count { return offs[e] }
        return e * recordBytes
    }

    public func readBytes(expert e: Int) -> Int {
        if let lens = expertBytes, e >= 0, e < lens.count { return lens[e] }
        return recordBytes
    }

    public var fileBytes: Int {
        if let offs = expertOffsets, let lens = expertBytes, !offs.isEmpty, offs.count == lens.count {
            return offs.last! + lens.last!
        }
        return recordBytes * numExperts
    }
}

public struct PackedManifest: Codable, Sendable, Equatable {
    public var format: String = PackedExperts.formatName
    public var version: Int = PackedExperts.formatVersion
    public var pageSize: Int = PackedExperts.pageSize
    public var source: String = ""
    public var layers: [String: PackedLayer]

    enum CodingKeys: String, CodingKey { case format, version, pageSize = "page_size", source, layers }

    public init(layers: [Int: PackedLayer], source: String = "") {
        self.layers = Dictionary(uniqueKeysWithValues: layers.map { (String($0.key), $0.value) })
        self.source = source
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        format = try c.decode(String.self, forKey: .format)
        version = try c.decodeIfPresent(Int.self, forKey: .version) ?? 0
        pageSize = try c.decodeIfPresent(Int.self, forKey: .pageSize) ?? PackedExperts.pageSize
        source = try c.decodeIfPresent(String.self, forKey: .source) ?? ""
        layers = try c.decode([String: PackedLayer].self, forKey: .layers)
        guard format == PackedExperts.formatName else {
            throw DecodingError.dataCorruptedError(forKey: .format, in: c, debugDescription: "not an mfpack manifest")
        }
        guard version == PackedExperts.formatVersion else {
            throw DecodingError.dataCorruptedError(forKey: .version, in: c, debugDescription: "unsupported version \(version)")
        }
    }

    public func layer(_ idx: Int) -> PackedLayer? { layers[String(idx)] }
    public var layerIndices: [Int] { layers.keys.compactMap(Int.init).sorted() }
    public var totalBytes: Int { layers.values.reduce(0) { $0 + $1.fileBytes } }

    public static func load(directory: String) throws -> PackedManifest {
        let url = URL(fileURLWithPath: directory).appendingPathComponent(PackedExperts.manifestName)
        return try JSONDecoder().decode(PackedManifest.self, from: Data(contentsOf: url))
    }

    public func save(directory: String) throws {
        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let url = URL(fileURLWithPath: directory).appendingPathComponent(PackedExperts.manifestName)
        try enc.encode(self).write(to: url, options: .atomic)
    }

    /// Save a pack being built, or remove its manifest while it holds no layers: one without layers would look like a
    /// finished pack to everything that only checks whether there is a manifest.
    func publish(directory: String) throws {
        guard layers.isEmpty else { return try save(directory: directory) }
        for name in [PackedExperts.manifestName, PackedExperts.verificationName] {
            let path = (directory as NSString).appendingPathComponent(name)
            guard unlink(path) == 0 || errno == ENOENT else {
                throw SafetensorsError.io("remove \(path): \(String(cString: strerror(errno)))")
            }
        }
    }
}

// MARK: - Packer

public enum PackedExpertsWriter {
    /// One full `[E, ...]` switch_mlp tensor in host memory.
    public struct Source {
        public var name: String       // "w1.weight" ...
        public var dtype: TensorDType
        public var shape: [Int]       // including the leading expert dim
        public var bytes: UnsafeRawPointer
        public var byteCount: Int
        public init(name: String, dtype: TensorDType, shape: [Int], bytes: UnsafeRawPointer, byteCount: Int) {
            self.name = name; self.dtype = dtype; self.shape = shape; self.bytes = bytes; self.byteCount = byteCount
        }
    }

    /// Derive the per-expert record layout.
    public static func layout(layerIdx: Int, sources: [Source], mode: String, bits: Int, groupSize: Int) throws -> PackedLayer {
        let byName = Dictionary(uniqueKeysWithValues: sources.map { ($0.name, $0) })
        let isOqh = mode == "oqh2"
        if isOqh {
            guard let w1 = byName["w1.weight"], let w2 = byName["w2.weight"],
                  byName["w1.rscale"] != nil, byName["w2.rscale"] != nil else {
                throw SafetensorsError.missingTensor("layer \(layerIdx) oqh2 w1/w2 weight/rscale")
            }
            let E = w1.shape[0]
            var segs: [PackedSegment] = []
            var off = 0
            for name in PackedExperts.oqhSegmentOrder {
                guard let s = byName[name] else { continue }
                guard s.shape[0] == E, s.byteCount % E == 0 else {
                    throw SafetensorsError.badHeader("layer \(layerIdx) \(name) not evenly split across \(E) experts")
                }
                off = PackedExperts.roundUp(off, 16)
                let per = s.byteCount / E
                segs.append(PackedSegment(name: name, dtype: s.dtype.numpyName, shape: Array(s.shape.dropFirst()),
                                          offset: off, nbytes: per))
                off += per
            }
            return PackedLayer(layerIdx: layerIdx, file: fileName(layer: layerIdx), numExperts: E,
                               recordBytes: PackedExperts.roundUp(off), payloadBytes: off, mode: mode, bits: bits,
                               groupSize: groupSize, inputDims: w2.shape[1], hiddenDims: w1.shape[1], segments: segs)
        }
        guard let w1 = byName["w1.weight"], let s1 = byName["w1.scales"], byName["w2.weight"] != nil,
              byName["w2.scales"] != nil else {
            throw SafetensorsError.missingTensor("layer \(layerIdx) switch_mlp w1/w2 weight/scales")
        }
        let E = w1.shape[0]
        var segs: [PackedSegment] = []
        var off = 0
        for name in PackedExperts.segmentOrder {
            guard let s = byName[name] else { continue }
            guard s.shape[0] == E, s.byteCount % E == 0 else {
                throw SafetensorsError.badHeader("layer \(layerIdx) \(name) not evenly split across \(E) experts")
            }
            let per = s.byteCount / E
            segs.append(PackedSegment(name: name, dtype: s.dtype.numpyName, shape: Array(s.shape.dropFirst()),
                                      offset: off, nbytes: per))
            off += per
        }
        return PackedLayer(layerIdx: layerIdx, file: fileName(layer: layerIdx), numExperts: E,
                           recordBytes: PackedExperts.roundUp(off), payloadBytes: off, mode: mode, bits: bits,
                           groupSize: groupSize, inputDims: s1.shape[2] * groupSize, hiddenDims: w1.shape[1],
                           segments: segs)
    }

    /// Write one `layer_XX.bin` (bounded memory: one record at a time). The output bypasses the unified-memory file
    /// cache (`F_NOCACHE`). On cancellation (polled every 16 experts) or error the partial `.tmp` file is removed.
    public static func writeLayer(_ layout: PackedLayer, sources: [Source], directory: String,
                                  isCancelled: (() -> Bool)? = nil) throws {
        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
        let path = (directory as NSString).appendingPathComponent(layout.file)
        let tmp = path + ".tmp"
        let fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0o644)
        guard fd >= 0 else { throw SafetensorsError.io("create \(tmp): \(String(cString: strerror(errno)))") }
        _ = fcntl(fd, F_NOCACHE, 1)
        var ok = false
        defer { if !ok { close(fd); unlink(tmp) } }
        let byName = Dictionary(uniqueKeysWithValues: sources.map { ($0.name, $0) })
        let rec = UnsafeMutableRawPointer.allocate(byteCount: layout.recordBytes, alignment: PackedExperts.pageSize)
        defer { rec.deallocate() }
        for e in 0..<layout.numExperts {
            if e % 16 == 0, isCancelled?() == true { throw PackCancelled() }
            memset(rec, 0, layout.recordBytes)
            for seg in layout.segments {
                guard let s = byName[seg.name] else { continue }
                memcpy(rec + seg.offset, s.bytes + e * seg.nbytes, seg.nbytes)
            }
            var done = 0
            while done < layout.recordBytes {
                let n = pwrite(fd, rec + done, layout.recordBytes - done, off_t(e * layout.recordBytes + done))
                if n < 0 && errno == EINTR { continue }
                if n <= 0 { throw SafetensorsError.io("pwrite \(tmp): \(String(cString: strerror(errno)))") }
                done += n
            }
        }
        guard fsync(fd) == 0 else { throw SafetensorsError.io("fsync \(tmp): \(String(cString: strerror(errno)))") }
        ok = true
        close(fd)
        guard rename(tmp, path) == 0 else {
            let message = String(cString: strerror(errno))
            unlink(tmp)
            throw SafetensorsError.io("Could not replace packed layer: " + message)
        }
    }

    /// Pack the selected (default: all) trunk MoE layers of a checkpoint directory into `outputDirectory`.
    ///
    /// Zero-copy: expert bytes are read straight from the safetensors `mmap` one record (~2 MB) at a time, and the
    /// source pages are released after every layer, so RAM stays bounded regardless of checkpoint size. Layers already
    /// in an existing manifest there are kept if their files are present and still match this checkpoint. A new revision
    /// may have replaced the weights in the same folder: files of the old one are deleted first, since they can't be used
    /// and the new ones need their space. The manifest is saved after every layer,
    /// so a cancelled run keeps its completed layers. A run cancelled before the first one leaves no manifest, and so no
    /// pack. Throws `PackCancelled` when `isCancelled` fires.
    @discardableResult
    public static func packCheckpoint(modelDirectory: String, to outputDirectory: String, layers: [Int]? = nil,
                                      isCancelled: (@Sendable () -> Bool)? = nil,
                                      onProgress: (@Sendable (PackProgress) -> Void)? = nil) throws -> PackedManifest {
        try packCheckpoint(modelDirectory: modelDirectory, to: outputDirectory, layers: layers, isCancelled: isCancelled,
                           onProgress: onProgress, freeBytes: availableBytes)
    }

    /// Space macOS can make available for files the user asked for, in bytes.
    static func availableBytes(on folder: URL) throws -> Int64 {
        let capacity = try folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        guard let free = capacity.volumeAvailableCapacityForImportantUsage else {
            throw SafetensorsError.io("Cannot check disk space for the expert cache.")
        }
        return free
    }

    static func packCheckpoint(modelDirectory: String, to outputDirectory: String, layers: [Int]?,
                               isCancelled: (@Sendable () -> Bool)?, onProgress: (@Sendable (PackProgress) -> Void)?,
                               freeBytes: (URL) throws -> Int64) throws -> PackedManifest {
        let reader = try SafetensorsReader(path: modelDirectory)
        let all = PackedExperts.moeLayerIndices(reader: reader)
        let wanted = layers.map { Set($0) }
        let todo = all.filter { wanted?.contains($0) ?? true }
        if let w = wanted, let bad = w.subtracting(all).sorted().first {
            throw SafetensorsError.missingTensor("model.layers.\(bad).mlp.switch_mlp (not a MoE layer)")
        }
        var out: [Int: PackedLayer] = [:]
        var outdated: [(file: String, bytes: Int)] = []
        let folder = URL(fileURLWithPath: outputDirectory)
        if FileManager.default.fileExists(atPath: folder.appendingPathComponent(PackedExperts.manifestName).path) {
            let old = try PackedManifest.load(directory: outputDirectory)
            guard !old.source.isEmpty, URL(fileURLWithPath: old.source).resolvingSymlinksInPath().path ==
                URL(fileURLWithPath: reader.directory).resolvingSymlinksInPath().path else {
                throw SafetensorsError.io("This expert folder belongs to a different checkpoint. Choose a new folder.")
            }
            func fileSize(_ l: PackedLayer) -> Int? {
                let p = (outputDirectory as NSString).appendingPathComponent(l.file)
                guard let attrs = try? FileManager.default.attributesOfItem(atPath: p),
                      attrs[.type] as? FileAttributeType == .typeRegular else { return nil }
                return attrs[.size] as? Int
            }
            for li in old.layerIndices {
                if let l = old.layer(li), l.problem(layer: li, in: outputDirectory) == nil { out[li] = l }
            }
            // Layers about to be replaced need no full comparison. If packing stops early, loading still does it.
            let kept = PackedManifest(layers: out, source: old.source)
            let found = try CheckpointIdentity.compare(kept, in: outputDirectory, with: reader,
                                                       complete: Set(out.keys).subtracting(todo))
            for li in found.foreign + found.damaged where !found.packOnly.contains(li) { out[li] = nil }
            // Only files this packer wrote and can write again. A layer the checkpoint has no copy of is never removed.
            for li in old.layerIndices where out[li] == nil && all.contains(li) {
                guard let l = old.layer(li), l.file == fileName(layer: li), let bytes = fileSize(l) else { continue }
                outdated.append((l.file, bytes))
            }
        }
        try FileManager.default.createDirectory(atPath: outputDirectory, withIntermediateDirectories: true)
        // A model streaming from the old files keeps reading them after they are deleted or replaced, and they keep their
        // disk space until it is unloaded.
        let old = outdated.map { (file: $0.file, bytes: $0.bytes) }
            + todo.compactMap { li in out[li].map { (file: $0.file, bytes: $0.fileBytes) } }
        let inUse = filesKeepingTheirSpace(old.map(\.file), in: outputDirectory)
        let sizes = try todo.map { li -> (old: Int, new: Int) in
            guard let geometry = PackedExperts.geometry(reader: reader, layer: li) else {
                throw SafetensorsError.missingTensor("Cannot determine the size of expert layer \(li).")
            }
            return (out[li].map { inUse.contains($0.file) ? 0 : $0.fileBytes } ?? 0, geometry.recordBytes * geometry.numExperts)
        }
        let peak = peakNewBytes(replacing: sizes, freed: outdated.reduce(0) { $0 + (inUse.contains($1.file) ? 0 : $1.bytes) })
        let free = try freeBytes(folder)
        guard free >= Int64(peak) else {
            func gib(_ bytes: Int64) -> Int { Int(ceil(Double(bytes) / 1_073_741_824)) }
            let held = old.reduce(Int64(0)) { $0 + (inUse.contains($1.file) ? Int64($1.bytes) : 0) }
            throw SafetensorsError.io("Free at least \(gib(Int64(peak) - free)) more GiB on the cache disk to pack these experts."
                + (held > 0 ? " The old pack takes \(gib(held)) GiB that can't be reused while a loaded model reads from it, "
                    + "so unload the model first, here and in any other app or server." : ""))
        }
        var record = PackRecord.load(directory: outputDirectory)
        record.layers = record.layers.filter { key, _ in Int(key).map { out[$0] != nil } ?? false }
        if !outdated.isEmpty {
            if isCancelled?() == true { throw PackCancelled() }
            try PackedManifest(layers: out, source: reader.directory).publish(directory: outputDirectory)
            for old in outdated { try FileManager.default.removeItem(at: folder.appendingPathComponent(old.file)) }
        }
        var written: Int64 = 0
        for (i, li) in todo.enumerated() {
            if isCancelled?() == true { throw PackCancelled() }
            onProgress?(PackProgress(completedLayers: i, totalLayers: todo.count, currentLayer: li, bytesWritten: written))
            guard let g = PackedExperts.geometry(reader: reader, layer: li) else {
                throw SafetensorsError.missingTensor(PackedExperts.expertPrefix(reader: reader, layer: li) + "w1")
            }
            let pfx = PackedExperts.expertPrefix(reader: reader, layer: li)
            let order = g.mode == "oqh2" ? PackedExperts.oqhSegmentOrder : PackedExperts.segmentOrder
            var sources: [Source] = []
            var infos: [TensorInfo] = []
            for seg in order {
                let name = pfx + seg
                guard let t = reader.tensors[name] else { continue }
                sources.append(Source(name: seg, dtype: t.dtype, shape: t.shape, bytes: try reader.rawPointer(name),
                                      byteCount: t.byteCount))
                infos.append(t)
            }
            let lay = try layout(layerIdx: li, sources: sources, mode: g.mode, bits: g.bits, groupSize: g.groupSize)
            try writeLayer(lay, sources: sources, directory: outputDirectory, isCancelled: isCancelled)
            reader.releasePages(infos)
            out[li] = lay
            written += Int64(lay.fileBytes)
            try PackedManifest(layers: out, source: reader.directory).save(directory: outputDirectory)
            // The reader stamped its files when it opened them, so a change since then is noticed at the next load.
            record.layers[String(li)] = PackRecord.entry(for: lay, li, in: outputDirectory, tensors: reader)
            record.save(directory: outputDirectory)
        }
        let m = PackedManifest(layers: out, source: reader.directory)
        try m.publish(directory: outputDirectory)
        onProgress?(PackProgress(completedLayers: todo.count, totalLayers: todo.count, currentLayer: todo.last ?? -1,
                                 bytesWritten: written))
        return m
    }

    static func fileName(layer: Int) -> String { String(format: "layer_%02d.bin", layer) }

    /// Those of `files` whose disk space is not released when they are deleted: a process of this user has them open or
    /// mapped (this one included), or they have another hard link.
    static func filesKeepingTheirSpace(_ files: [String], in directory: String) -> Set<String> {
        final class Found: @unchecked Sendable {
            private let lock = NSLock()
            private(set) var files = Set<String>()
            func insert(_ f: String) { lock.lock(); files.insert(f); lock.unlock() }
        }
        let found = Found()
        DispatchQueue.concurrentPerform(iterations: files.count) { i in
            let path = (directory as NSString).appendingPathComponent(files[i])
            var st = stat()
            guard stat(path, &st) == 0 else { return }
            var pids = [pid_t](repeating: 0, count: 64)
            let bytes = Int32(pids.count * MemoryLayout<pid_t>.stride)
            if st.st_nlink > 1 || proc_listpidspath(UInt32(PROC_ALL_PIDS), 0, path, 0, &pids, bytes) > 0 { found.insert(files[i]) }
        }
        return found.files
    }

    /// The most disk space packing needs at any moment, beyond what the folder already takes. Each layer is written to a
    /// temporary file before it replaces the old one, and `freed` bytes of outdated files are deleted up front. An old file
    /// that keeps its space while in use counts as 0 in both.
    static func peakNewBytes(replacing layers: [(old: Int, new: Int)], freed: Int) -> Int {
        var added = -freed, peak = 0
        for layer in layers {
            peak = max(peak, added + layer.new)
            added += layer.new - layer.old
        }
        return peak
    }

    /// Pack every `layers.N.mlp.switch_mlp.*` tensor of a (zero-copy) safetensors checkpoint.
    @discardableResult
    public static func pack(reader: SafetensorsReader, layers: [Int], prefix: String = "model.layers",
                            mode: String = "affine", bits: Int = 2, groupSize: Int = 64,
                            directory: String) throws -> PackedManifest {
        var out: [Int: PackedLayer] = [:]
        let order = mode == "oqh2" ? PackedExperts.oqhSegmentOrder : PackedExperts.segmentOrder
        for li in layers {
            let pfx = PackedExperts.expertPrefix(reader: reader, layer: li, prefix: prefix)
            var sources: [Source] = []
            for seg in order {
                let name = pfx + seg
                guard let t = reader.tensors[name] else { continue }
                sources.append(Source(name: seg, dtype: t.dtype, shape: t.shape, bytes: try reader.rawPointer(name),
                                      byteCount: t.byteCount))
            }
            let lay = try layout(layerIdx: li, sources: sources, mode: mode, bits: bits, groupSize: groupSize)
            try writeLayer(lay, sources: sources, directory: directory)
            out[li] = lay
        }
        let m = PackedManifest(layers: out, source: reader.directory)
        try m.save(directory: directory)
        return m
    }
}
