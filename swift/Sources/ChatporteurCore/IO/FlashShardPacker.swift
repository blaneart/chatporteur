import Foundation

/// The pinned Flash checkpoint splits each routed layer across two adjacent shards.
/// Keep the trunk, MTP and rotation signs resident, and release the first shard
/// once its last W1 tensor is packed. No full-size copy of the raw model is needed.
public enum FlashShardPacker {
    private static let segments = ["w1.weight", "w1.rscale", "w2.weight", "w2.rscale"]

    private static func routedLayer(_ name: String) -> Int? {
        let parts = name.split(separator: ".")
        guard parts.count == 7, name.hasPrefix("model.layers."), parts[3] == "mlp", parts[4] == "experts",
              segments.contains(parts.suffix(2).joined(separator: ".")) else { return nil }
        return Int(parts[2])
    }

    public static func prepare(current: URL, previous: URL?, resident: URL, packed: URL) throws {
        let reader = try SafetensorsReader(path: current.path, skipVision: false, stripLanguagePrefix: false)
        let names = reader.tensorNames.filter { routedLayer($0) == nil }
        if !names.isEmpty {
            // Largest alignment first. Metal can then map the resident weights without copying.
            let entries = try names.map { name -> SafetensorsWriter.Entry in
                let t = try reader.info(name)
                let ptr = try reader.rawPointer(name)
                return .init(name: name, dtype: t.dtype, shape: t.shape,
                             data: Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: ptr),
                                        count: t.byteCount, deallocator: .none))
            }.sorted { ($0.data.count % 16, $0.name) < ($1.data.count % 16, $1.name) }
            try withExtendedLifetime(reader) {
                try SafetensorsWriter.write(entries, to: resident.path, dataStartModulo: 0, stream: true)
            }
        }
        let completed = reader.tensorNames.filter { $0.hasSuffix(".w2.weight") }.compactMap(routedLayer)
        guard !completed.isEmpty else { return }
        guard let previous else { throw SafetensorsError.badHeader("Missing preceding Flash shard") }
        let first = try SafetensorsReader(path: previous.path)
        let manifestURL = packed.appendingPathComponent(PackedExperts.manifestName)
        var manifest = FileManager.default.fileExists(atPath: manifestURL.path)
            ? try PackedManifest.load(directory: packed.path) : PackedManifest(layers: [:])
        for layer in completed {
            let prefix = "model.layers.\(layer).mlp.experts."
            let sources = try segments.map { key -> PackedExpertsWriter.Source in
                let source = key.hasPrefix("w1") ? first : reader
                let t = try source.info(prefix + key)
                return .init(name: key, dtype: t.dtype, shape: t.shape,
                             bytes: try source.rawPointer(prefix + key), byteCount: t.byteCount)
            }
            manifest.layers[String(layer)] = try withExtendedLifetime((first, reader)) {
                try write(layer: layer, sources: sources, to: packed)
            }
            try manifest.save(directory: packed.path)
        }
    }

    /// Match stream_pack_flash_oqh2.py on the `dev` branch. For layers with at least 10% dead W1
    /// rows, store only the live rows plus their original UInt16 row numbers.
    private static func write(layer: Int, sources: [PackedExpertsWriter.Source], to packed: URL) throws -> PackedLayer {
        let w1 = sources[0], scale = sources[1], w2 = sources[2], secondScale = sources[3]
        guard w1.shape.count == 3, w2.shape.count == 3, w1.shape[0] > 0,
              w1.shape[1] > 0, w1.shape[1] <= 65535, w1.shape[2] > 0,
              w1.shape[0] == w2.shape[0], scale.shape == Array(w1.shape.prefix(2)),
              secondScale.shape == Array(w2.shape.prefix(2)), w1.dtype == .u32, w2.dtype == .u32,
              scale.dtype == .bf16, secondScale.dtype == .bf16,
              sources.allSatisfy({ $0.shape.reduce($0.dtype.byteSize, *) == $0.byteCount }) else {
            throw SafetensorsError.badHeader("Unexpected Flash tensor shapes at layer \(layer)")
        }
        var layout = try PackedExpertsWriter.layout(layerIdx: layer, sources: sources, mode: "oqh2", bits: 2, groupSize: 256)
        let experts = layout.numExperts, rows = layout.hiddenDims, stride = w1.shape[2] * 4
        func live(_ index: Int) -> Bool {
            let bits = scale.bytes.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
            return bits & 0x7fff >= 0x3800 // |BF16 scale| >= 2^-15
        }
        var counts = [Int](repeating: 0, count: experts)
        for e in 0..<experts {
            try Task.checkCancellation()
            for row in 0..<rows where live(e * rows + row) { counts[e] += 1 }
        }
        if counts.reduce(0, +) * 10 > experts * rows * 9 {
            try PackedExpertsWriter.writeLayer(layout, sources: sources, directory: packed.path,
                                               isCancelled: { Task.isCancelled })
            return layout
        }

        let capacity = PackedExperts.roundUp(max(16, counts.max() ?? 0), 16)
        let scales = layout.segments[2].offset
        let indices = scales + capacity * 2
        let weights = indices + capacity * 2
        layout.packedHiddenDims = capacity
        layout.segments.removeLast(2)
        layout.segments += [
            PackedSegment(name: "w1.rscale", dtype: "bfloat16", shape: [capacity], offset: scales, nbytes: capacity * 2),
            PackedSegment(name: "w1.row_idx", dtype: "uint16", shape: [capacity], offset: indices, nbytes: capacity * 2),
            PackedSegment(name: "w1.weight", dtype: "uint32", shape: [capacity, w1.shape[2]],
                          offset: weights, nbytes: capacity * stride)
        ]
        layout.payloadBytes = weights + capacity * stride
        layout.recordBytes = PackedExperts.roundUp(layout.payloadBytes)
        let sizes = counts.map { PackedExperts.roundUp(weights + $0 * stride) }
        layout.expertBytes = sizes
        var position = 0
        layout.expertOffsets = sizes.map { size in defer { position += size }; return position }

        try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
        let target = packed.appendingPathComponent(layout.file)
        let temp = target.appendingPathExtension("tmp")
        let fm = FileManager.default
        defer { try? fm.removeItem(at: temp) }
        try Data().write(to: temp)
        let handle = try FileHandle(forWritingTo: temp)
        defer { try? handle.close() }
        var buffer = Data(count: layout.recordBytes)
        for e in 0..<experts {
            try Task.checkCancellation()
            buffer.withUnsafeMutableBytes { raw in
                let dst = raw.baseAddress!
                memset(dst, 0, sizes[e])
                for (i, source) in [w2, secondScale].enumerated() {
                    let seg = layout.segments[i]
                    memcpy(dst + seg.offset, source.bytes + e * seg.nbytes, seg.nbytes)
                }
                memset(dst + indices, 0xff, capacity * 2)
                var n = 0
                for row in 0..<rows where live(e * rows + row) {
                    let index = e * rows + row
                    memcpy(dst + scales + n * 2, scale.bytes + index * 2, 2)
                    dst.storeBytes(of: UInt16(row), toByteOffset: indices + n * 2, as: UInt16.self)
                    memcpy(dst + weights + n * stride, w1.bytes + index * stride, stride)
                    n += 1
                }
            }
            try handle.write(contentsOf: buffer.prefix(sizes[e]))
        }
        try handle.synchronize()
        try handle.close()
        if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }
        try fm.moveItem(at: temp, to: target)
        return layout
    }
}
