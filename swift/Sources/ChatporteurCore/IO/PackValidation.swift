import CryptoKit
import Darwin
import Foundation

extension PackedExperts {
    /// The manifest and the packed files don't belong together, or don't describe experts of this model.
    public struct DamagedPack: Error, LocalizedError, CustomStringConvertible {
        public let packDirectory: String
        public let reason: String
        public var errorDescription: String? { description }
        public var description: String {
            "The expert pack in \(packDirectory) is damaged: \(reason). Pack this model's experts again, "
                + "or download the model again if it came with its pack."
        }
    }

    /// Whether `directory` holds a pack with at least one layer. Cheap enough to ask while drawing the UI: the manifest is
    /// decoded again only after it changed.
    public static func hasPack(in directory: String) -> Bool {
        let path = (directory as NSString).appendingPathComponent(manifestName)
        guard let stamp = FileStamp.of(path: path) else { return false }
        return PackPresence.shared.hasLayers(path: path, stamp: stamp) {
            (try? PackedManifest.load(directory: directory))?.layers.isEmpty == false
        }
    }

    /// The model folder's own `packed_experts/` has experts that its safetensors files lack, so the model only runs when
    /// it streams them. Reads headers, no weights.
    public static func isOnlyCopyOfExperts(inModel modelDirectory: String) -> Bool {
        let directory = (modelDirectory as NSString).appendingPathComponent("packed_experts")
        guard hasPack(in: directory), let manifest = try? PackedManifest.load(directory: directory),
              let reader = try? SafetensorsReader(path: modelDirectory) else { return false }
        return !Set(manifest.layerIndices).isSubset(of: moeLayerIndices(reader: reader))
    }

    private final class PackPresence: @unchecked Sendable {
        static let shared = PackPresence()
        private let lock = NSLock()
        private var known: [String: (stamp: String, hasLayers: Bool)] = [:]

        func hasLayers(path: String, stamp: String, load: () -> Bool) -> Bool {
            lock.lock(); defer { lock.unlock() }
            if let k = known[path], k.stamp == stamp { return k.hasLayers }
            let value = load()
            known[path] = (stamp, value)
            return value
        }
    }

    /// Check everything the engine takes from the manifest, before anything is sized or read by it. The GPU would turn a
    /// wrong offset, stride or shape into wrong answers, not into an error.
    static func checkLayouts(_ manifest: PackedManifest, in directory: String, config: MistralModelConfig) throws {
        func damaged(_ reason: String) -> DamagedPack { DamagedPack(packDirectory: directory, reason: reason) }
        guard !manifest.layers.isEmpty else { throw damaged("it holds no layers") }
        for (key, layer) in manifest.layers.sorted(by: { $0.key < $1.key }) {
            guard let li = Int(key), String(li) == key else { throw damaged("\"\(key)\" is not a layer number") }
            if let why = layer.problem(layer: li, in: directory) { throw damaged("layer \(li): \(why)") }
            guard layer.numExperts == config.nRoutedExperts, layer.inputDims == config.moeLatentSize,
                  layer.hiddenDims == config.moeIntermediateSize else {
                throw damaged("layer \(li): \(layer.numExperts) experts of \(layer.inputDims) x \(layer.hiddenDims), but the "
                    + "model has \(config.nRoutedExperts) of \(config.moeLatentSize) x \(config.moeIntermediateSize)")
            }
        }
    }
}

extension PackedLayer {
    /// SHA-256 of everything the manifest says about this layer. Files alone don't show that an offset or a shape changed.
    var layoutDigest: String {
        let enc = JSONEncoder()
        enc.outputFormatting = .sortedKeys
        return SHA256.hash(data: (try? enc.encode(self)) ?? Data()).map { String(format: "%02x", $0) }.joined()
    }

    /// What keeps this from being a valid packed layer `li`, or nil. The packers know one layout for given dimensions, so
    /// any other one means the manifest is damaged or was edited.
    func problem(layer li: Int, in directory: String) -> String? {
        guard layerIdx == li, file == PackedExpertsWriter.fileName(layer: li) else {
            return "it is recorded as layer \(layerIdx) in \(file)"
        }
        // Bounds that keep the arithmetic below from overflowing.
        let sizes = [numExperts, inputDims, hiddenDims, packedHiddenDims ?? 1]
        guard sizes.allSatisfy({ (1...1 << 20).contains($0) }), let expected = expectedSegments else {
            return "unsupported dimensions or format (\(mode), \(bits)-bit)"
        }
        guard segments == expected.segments else { return "its tensors are not laid out as \(mode) experts are" }
        guard payloadBytes == expected.payload, recordBytes == PackedExperts.roundUp(expected.payload) else {
            return "its record size is wrong"
        }
        let pruned = packedHiddenDims != nil
        guard pruned == (expertOffsets != nil), pruned == (expertBytes != nil) else { return "its expert offsets are incomplete" }
        if let offsets = expertOffsets, let lengths = expertBytes, let weights = segment("w1.weight") {
            guard offsets.count == numExperts, lengths.count == numExperts else { return "its expert offsets are incomplete" }
            var next = 0
            for e in 0..<numExperts {
                guard offsets[e] == next, lengths[e] % PackedExperts.pageSize == 0,
                      lengths[e] >= weights.offset, lengths[e] <= recordBytes else { return "expert \(e) has a wrong offset or size" }
                next += lengths[e]
            }
        }
        var st = stat()
        guard stat((directory as NSString).appendingPathComponent(file), &st) == 0, Int(st.st_size) == fileBytes else {
            return "\(file) is missing or has the wrong size"
        }
        return nil
    }

    /// The segments the packers write for this layer's format and dimensions. Nil for formats there are no kernels for.
    private var expectedSegments: (segments: [PackedSegment], payload: Int)? {
        let input = inputDims, hidden = hiddenDims, rows = packedHiddenDims ?? hiddenDims
        // Pruned W1 rows are stored in multiples of 16.
        guard rows <= PackedExperts.roundUp(hidden, 16), packedHiddenDims == nil || mode == "oqh2" else { return nil }
        func words(_ dims: Int) -> Int? { dims * bits % 32 == 0 ? dims * bits / 32 : nil }
        guard (1...8).contains(bits), let inputWords = words(input), let hiddenWords = words(hidden) else { return nil }
        var parts: [(name: String, dtype: TensorDType, shape: [Int])]
        switch mode {
        case "oqh2":
            guard bits == 2 else { return nil }
            parts = [("w2.weight", .u32, [input, hiddenWords]), ("w2.rscale", .bf16, [input]), ("w1.rscale", .bf16, [rows])]
            if packedHiddenDims != nil { parts.append(("w1.row_idx", .u16, [rows])) }
            parts.append(("w1.weight", .u32, [rows, inputWords]))
        case "affine", "mxfp4":
            let affine = mode == "affine"
            let group = affine ? 64 : 32, scale: TensorDType = affine ? .bf16 : .u8
            guard groupSize == group, input % group == 0, hidden % group == 0 else { return nil }
            parts = []
            for (w, out, inWords, inDims) in [("w1", hidden, inputWords, input), ("w2", input, hiddenWords, hidden)] {
                parts.append(("\(w).weight", .u32, [out, inWords]))
                parts.append(("\(w).scales", scale, [out, inDims / group]))
                if affine { parts.append(("\(w).biases", scale, [out, inDims / group])) }
            }
        default:
            return nil
        }
        var offset = 0
        let segments = parts.map { part -> PackedSegment in
            if mode == "oqh2" { offset = PackedExperts.roundUp(offset, 16) }
            let bytes = part.shape.reduce(part.dtype.byteSize, *)
            defer { offset += bytes }
            return PackedSegment(name: part.name, dtype: part.dtype.numpyName, shape: part.shape, offset: offset, nbytes: bytes)
        }
        return (segments, offset)
    }

    /// Whether every pruned record says itself what the manifest says about it: the row numbers it keeps rise, end in
    /// padding, and add up to its size. A shifted or shortened record fails this even without a copy to compare with.
    func prunedRecordsAreConsistent(in directory: String) throws -> Bool {
        guard isPrunedW1, let rows = segment("w1.row_idx"), let weights = segment("w1.weight") else { return true }
        let path = (directory as NSString).appendingPathComponent(file)
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { throw SafetensorsError.io("open \(path): \(String(cString: strerror(errno)))") }
        defer { close(fd) }
        _ = fcntl(fd, F_NOCACHE, 1)
        let rowBytes = weights.nbytes / weights.shape[0], capacity = rows.shape[0]
        let results = Results(count: numExperts)
        DispatchQueue.concurrentPerform(iterations: numExperts) { e in
            var kept = [UInt16](repeating: 0, count: capacity)
            let read = kept.withUnsafeMutableBytes { pread(fd, $0.baseAddress, rows.nbytes, off_t(fileOffset(expert: e) + rows.offset)) }
            guard read == rows.nbytes else { return }
            let n = kept.firstIndex(of: .max) ?? capacity
            results.set(e, zip(kept[..<n], kept[..<n].dropFirst()).allSatisfy { $0 < $1 }
                && (n == 0 || Int(kept[n - 1]) < hiddenDims)
                && kept[n...].allSatisfy { $0 == .max }
                && readBytes(expert: e) == PackedExperts.roundUp(weights.offset + n * rowBytes))
        }
        return results.allTrue
    }

    private final class Results: @unchecked Sendable {
        private let lock = NSLock()
        private var ok: [Bool]
        init(count: Int) { ok = Array(repeating: false, count: count) }
        func set(_ i: Int, _ value: Bool) { lock.lock(); ok[i] = value; lock.unlock() }
        var allTrue: Bool { lock.lock(); defer { lock.unlock() }; return ok.allSatisfy { $0 } }
    }
}
