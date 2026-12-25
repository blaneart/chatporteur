import Foundation
import Metal
import XCTest
@testable import ChatporteurCore

/// A small checkpoint laid out like Flash: rotated 2-bit (oQh2) experts and fused indexer projections. The first MoE layer
/// has 60% dead rows, which `pack` prunes. `pack` leaves the other layers as they are.
final class FlashFixture {
    let cfg: MistralModelConfig
    let tmp: URL
    let moeLayers: [Int]
    private var oqhLayers: [Int: (w1: [UInt32], rs1: [UInt16], w2: [UInt32], rs2: [UInt16])] = [:]

    init(config cfg: MistralModelConfig, context ctx: MetalContext, at tmp: URL) throws {
        self.cfg = cfg
        self.tmp = tmp
        // Build base synthetic store, then replace MoE switch_mlp -> mlp.experts (oQh2) and indexer wk/weights_proj -> wk_weights_proj
        let store = try SyntheticCheckpoint.build(config: cfg, context: ctx, seed: 777, denseBits: 4, headBits: 4)
        moeLayers = (0..<cfg.numHiddenLayers).filter { i in store.tensorNames.contains { $0.hasPrefix("model.layers.\(i).mlp.switch_mlp.") } }
        let indexed = (0..<cfg.numHiddenLayers).filter { store.has("model.layers.\($0).self_attn.indexer.wk.weight") }
        var rng = SplitMix64(seed: 888)
        let D = cfg.hiddenSize, L = cfg.moeLatentSize, I = cfg.moeIntermediateSize, E = cfg.nRoutedExperts

        // Convert indexer wk + weights_proj -> fused wk_weights_proj
        for p in indexed.map({ "model.layers.\($0)" }) + ["mtp.layers.0"] {
            let q = "\(p).self_attn.indexer"
            guard store.has("\(q).wk.weight") else { continue }
            let wkF = try store.floats("\(q).wk.weight")
            let wpF = try store.floats("\(q).weights_proj.weight")
            let fused = (wkF + wpF).map(BF16.fromFloat)
            let heads = p.hasPrefix("mtp.") ? (cfg.mtp?.dsaHeads ?? 2) : cfg.indexNHeads
            let dim = p.hasPrefix("mtp.") ? (cfg.mtp?.dsaHeadDim ?? 32) : cfg.indexHeadDim
            try store.add("\(q).wk_weights_proj.weight", dtype: .bf16, shape: [dim + heads, D], array: fused)
        }

        // Add oQh2 experts under `mlp.experts.*`
        for li in moeLayers + [-1] {
            let p = li < 0 ? "mtp.layers.0" : "model.layers.\(li)"
            let sgn1: [UInt16] = (0..<L).map { _ in BF16.fromFloat((rng.next() & 1) == 0 ? 1 : -1) }
            let sgn2: [UInt16] = (0..<I).map { _ in BF16.fromFloat((rng.next() & 1) == 0 ? 1 : -1) }
            var w1 = [UInt32](repeating: 0, count: E * I * (L / 16))
            var rs1 = [UInt16](repeating: 0, count: E * I)
            for e in 0..<E {
                for r in 0..<I {
                    let dead = (li == moeLayers[0]) && ((rng.next() % 10) < 6)  // 60% dead neurons
                    rs1[e * I + r] = BF16.fromFloat(dead ? 1e-8 : (0.01 + 0.02 * rng.uniform()))
                    for pk in 0..<(L / 16) { w1[(e * I + r) * (L / 16) + pk] = UInt32(truncatingIfNeeded: rng.next()) }
                }
            }
            var w2 = [UInt32](repeating: 0, count: E * L * (I / 16))
            var rs2 = [UInt16](repeating: 0, count: E * L)
            for i in 0..<w2.count { w2[i] = UInt32(truncatingIfNeeded: rng.next()) }
            for i in 0..<rs2.count { rs2[i] = BF16.fromFloat(0.01 + 0.02 * rng.uniform()) }
            try store.add("\(p).mlp.experts.w1.weight", dtype: .u32, shape: [E, I, L / 16], array: w1)
            try store.add("\(p).mlp.experts.w1.rscale", dtype: .bf16, shape: [E, I], array: rs1)
            try store.add("\(p).mlp.experts.w1.oqh_signs", dtype: .bf16, shape: [L / 256, 256], array: sgn1)
            try store.add("\(p).mlp.experts.w2.weight", dtype: .u32, shape: [E, L, I / 16], array: w2)
            try store.add("\(p).mlp.experts.w2.rscale", dtype: .bf16, shape: [E, L], array: rs2)
            try store.add("\(p).mlp.experts.w2.oqh_signs", dtype: .bf16, shape: [I / 256, 256], array: sgn2)
            if li >= 0 { oqhLayers[li] = (w1, rs1, w2, rs2) }
        }

        // Write clean Flash-layout safetensors checkpoint (no switch_mlp, no separate wk/weights_proj)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        var entries: [SafetensorsWriter.Entry] = []
        for name in store.tensorNames {
            if name.contains(".switch_mlp.") || name.hasSuffix(".wk.weight") || name.hasSuffix(".weights_proj.weight") { continue }
            let e = store.entries[name]!
            let n = e.shape.reduce(1, *) * e.dtype.byteSize
            entries.append(.init(name: name, dtype: e.dtype, shape: e.shape, data: Data(bytes: e.buffer.contents(), count: n)))
        }
        try SafetensorsWriter.write(entries, to: tmp.appendingPathComponent("model.safetensors").path)
        try JSONEncoder().encode(cfg).write(to: tmp.appendingPathComponent("config.json"))
    }

    /// Writes `packed_experts/` and returns its path.
    func pack() throws -> String {
        let L = cfg.moeLatentSize, I = cfg.moeIntermediateSize, E = cfg.nRoutedExperts
        let packDir = tmp.appendingPathComponent("packed_experts").path
        try FileManager.default.createDirectory(atPath: packDir, withIntermediateDirectories: true)
        var packedMap: [Int: PackedLayer] = [:]

        // The first MoE layer: pruned W1 + variable per-expert offsets
        let first = moeLayers[0], firstFile = String(format: "layer_%02d.bin", first)
        do {
            let d = oqhLayers[first]!
            let alive = (0..<E).map { e in (0..<I).filter { abs(BF16.toFloat(d.rs1[e * I + $0])) >= 3.0517578125e-5 } }
            let maxAlive = ((alive.map(\.count).max()! + 15) / 16) * 16
            let w2N = L * (I / 16) * 4, rs2N = L * 2, rs1N = maxAlive * 2, idxN = maxAlive * 2
            let w1RowBytes = (L / 16) * 4
            let w1MaxN = maxAlive * w1RowBytes
            let oW2 = 0
            let oRs2 = PackedExperts.roundUp(oW2 + w2N, 16)
            let oRs1 = PackedExperts.roundUp(oRs2 + rs2N, 16)
            let oIdx = PackedExperts.roundUp(oRs1 + rs1N, 16)
            let oW1 = PackedExperts.roundUp(oIdx + idxN, 16)
            let recBytes = PackedExperts.roundUp(oW1 + w1MaxN)

            var fileData = Data()
            var offs: [Int] = [], lens: [Int] = []
            for e in 0..<E {
                let live = alive[e]
                let exactBytes = PackedExperts.roundUp(oW1 + live.count * w1RowBytes)
                var rec = Data(count: exactBytes)
                rec.withUnsafeMutableBytes { ptr in
                    let base = ptr.baseAddress!
                    _ = d.w2.withUnsafeBytes { memcpy(base + oW2, $0.baseAddress! + e * w2N, w2N) }
                    _ = d.rs2.withUnsafeBytes { memcpy(base + oRs2, $0.baseAddress! + e * rs2N, rs2N) }
                    let rDst = (base + oRs1).assumingMemoryBound(to: UInt16.self)
                    let iDst = (base + oIdx).assumingMemoryBound(to: UInt16.self)
                    for j in 0..<maxAlive { rDst[j] = 0; iDst[j] = 0xFFFF }
                    d.w1.withUnsafeBytes { w1src in
                        for (j, origRow) in live.enumerated() {
                            rDst[j] = d.rs1[e * I + origRow]
                            iDst[j] = UInt16(origRow)
                            memcpy(base + oW1 + j * w1RowBytes,
                                   w1src.baseAddress! + (e * I + origRow) * w1RowBytes, w1RowBytes)
                        }
                    }
                }
                offs.append(fileData.count)
                lens.append(exactBytes)
                fileData.append(rec)
            }
            try fileData.write(to: URL(fileURLWithPath: (packDir as NSString).appendingPathComponent(firstFile)))
            let segs = [
                PackedSegment(name: "w2.weight", dtype: "uint32", shape: [L, I / 16], offset: oW2, nbytes: w2N),
                PackedSegment(name: "w2.rscale", dtype: "bfloat16", shape: [L], offset: oRs2, nbytes: rs2N),
                PackedSegment(name: "w1.rscale", dtype: "bfloat16", shape: [maxAlive], offset: oRs1, nbytes: rs1N),
                PackedSegment(name: "w1.row_idx", dtype: "uint16", shape: [maxAlive], offset: oIdx, nbytes: idxN),
                PackedSegment(name: "w1.weight", dtype: "uint32", shape: [maxAlive, L / 16], offset: oW1, nbytes: w1MaxN),
            ]
            packedMap[first] = PackedLayer(layerIdx: first, file: firstFile, numExperts: E, recordBytes: recBytes,
                                       payloadBytes: oW1 + w1MaxN, mode: "oqh2", bits: 2, groupSize: 256,
                                       inputDims: L, hiddenDims: I, segments: segs, packedHiddenDims: maxAlive,
                                       expertOffsets: offs, expertBytes: lens)
        }

        // The others as they are
        let rest = Array(moeLayers.dropFirst()), restDir = tmp.appendingPathComponent("packed_rest").path
        let packed = try PackedExperts.packCheckpoint(modelDirectory: tmp.path, to: restDir, layers: rest)
        for li in rest {
            let file = String(format: "layer_%02d.bin", li)
            try FileManager.default.copyItem(atPath: (restDir as NSString).appendingPathComponent(file),
                                             toPath: (packDir as NSString).appendingPathComponent(file))
            packedMap[li] = packed.layer(li)!
        }
        try PackedManifest(layers: packedMap, source: tmp.path).save(directory: packDir)
        return packDir
    }
}
