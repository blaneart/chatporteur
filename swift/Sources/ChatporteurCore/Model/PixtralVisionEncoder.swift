import Foundation
import Metal

/// Encoded visual embeddings ready to substitute into `[IMG]` positions during language-model prefill.
public struct EncodedVisionImage: Sendable {
    public let mergedRows: Int
    public let mergedCols: Int
    public let hiddenSize: Int
    /// Row-major FP32 `[mergedRows * mergedCols, hiddenSize]`.
    public let embeddings: [Float]
    public let encodeSeconds: Double

    public var tokenCount: Int { mergedRows * mergedCols }
}

/// Native Swift + Metal Pixtral Vision Tower + Mistral 3 Multimodal Projector.
///
/// Memory design for 48 GB Macs (where Nano's text weights already occupy ~33 GiB):
/// - Zero idle unified RAM overhead: vision weights are NOT loaded when the language model loads.
/// - During image encoding, the 30 BF16 vision transformer layers (~104 MB each) stream through
///   **two double-buffered Metal staging slots** (~208 MB transient) while CPU `pread` of layer `L + 1`
///   overlaps GPU execution of layer `L`, and all staging buffers are released immediately on return.
/// - FFN activations are chunked in slices of 1024 patches, keeping activation memory bounded even at
///   maximum 1540×1540 resolution.
/// - Encoded compact embeddings (up to 37 MB per image) are kept in a small 64 MiB LRU cache keyed by
///   SHA-256 so multi-turn follow-ups and retries skip re-encoding entirely.
public final class PixtralVisionEncoder: @unchecked Sendable {
    public enum WeightSource: @unchecked Sendable {
        case safetensors(SafetensorsReader)
        case store(WeightStore)
    }

    public let modelConfig: MistralModelConfig
    public let visionConfig: VisionConfig
    public let context: MetalContext
    private let source: WeightSource
    private let visionPrefix: String
    private let projectorPrefix: String

    // Compact LRU cache of encoded image embeddings (keyed by image SHA-256).
    private struct CacheEntry {
        let key: String
        let value: EncodedVisionImage
        let bytes: Int
        var stamp: UInt64
    }
    private let cacheLock = NSLock()
    private var cache: [String: CacheEntry] = [:]
    private var cacheBytes = 0
    private var cacheClock: UInt64 = 0
    private let maxCacheBytes: Int
    /// An image whose encoding was stopped: the activations before `layer`. A large image takes 17 s, so it goes on from
    /// here if it is needed after all. Only one encoding runs at a time.
    private var unfinished: (key: String, layer: Int, x: Data)?
    /// Tests only: layers run so far.
    private(set) var layersRun = 0
    private let ioQueue = DispatchQueue(label: "chatporteur.vision.io", qos: .userInitiated, attributes: .concurrent)

    /// Initialize if `source` contains all required Pixtral vision + multimodal projector tensors.
    public init?(config: MistralModelConfig, source: WeightSource, context: MetalContext,
                 maxCacheBytes: Int = 64 << 20) {
        guard let vc = config.vision else { return nil }
        guard vc.hiddenSize % 32 == 0, vc.intermediateSize % 32 == 0,
              vc.headDim <= 128, vc.headDim % 32 == 0,
              vc.numAttentionHeads * vc.headDim == vc.hiddenSize,
              config.hiddenSize % 32 == 0, config.spatialMergeSize >= 1 else {
            return nil
        }
        let vPfx: String
        let pPfx = "multi_modal_projector."
        func hasTensor(_ name: String) -> Bool {
            switch source {
            case .safetensors(let r): return r.visionInfo(name) != nil
            case .store(let s): return s.has(name)
            }
        }
        if hasTensor("vision_tower.patch_conv.weight") {
            vPfx = "vision_tower."
        } else if hasTensor("model.vision_tower.patch_conv.weight") {
            vPfx = "model.vision_tower."
        } else if hasTensor("language_model.vision_tower.patch_conv.weight") {
            vPfx = "language_model.vision_tower."
        } else {
            return nil
        }
        guard hasTensor("\(vPfx)ln_pre.weight"),
              hasTensor("\(vPfx)transformer.layers.0.attention.q_proj.weight"),
              hasTensor("\(vPfx)transformer.layers.\(vc.numHiddenLayers - 1).feed_forward.down_proj.weight"),
              hasTensor("\(pPfx)patch_merger.merging_layer.weight"),
              hasTensor("\(pPfx)linear_1.weight"),
              hasTensor("\(pPfx)linear_2.weight"),
              (!config.addPreMMProjectorLayerNorm || hasTensor("\(pPfx)norm.weight")) else {
            return nil
        }
        self.modelConfig = config
        self.visionConfig = vc
        self.source = source
        self.context = context
        self.visionPrefix = vPfx
        self.projectorPrefix = pPfx
        self.maxCacheBytes = maxCacheBytes
    }

    public func clearCache() {
        cacheLock.lock()
        cache.removeAll()
        cacheBytes = 0
        unfinished = nil
        cacheLock.unlock()
    }

    func isCached(_ image: ImageInput) -> Bool { cacheLock.withLock { cache[image.sha256Hex] != nil } }

    /// GPU memory that encoding an image of `tokens` merged tokens takes at most: every buffer `encode` makes, as if none were
    /// freed before the end. Debug builds do keep them all; optimized ones free some earlier (at 1540x1540,
    /// 0.80 of 0.99 GiB). It is freed again afterwards.
    func workingBytes(tokens: Int) -> Int {
        let D = visionConfig.hiddenSize, I = visionConfig.intermediateSize, textD = modelConfig.hiddenSize
        let merge = modelConfig.spatialMergeSize * modelConfig.spatialMergeSize, patches = tokens * merge
        let patchDim = visionConfig.patchSize * visionConfig.patchSize * visionConfig.numChannels
        let paddedPatchDim = (patchDim + 31) / 32 * 32, chunk = min(patches, 1024)
        let norm = D * 4
        // RoPE cos and sin, patches; x, norm, Q, K, V; FFN gate and up
        let activations = [patches * visionConfig.headDim / 2 * 4, patches * visionConfig.headDim / 2 * 4, patches * paddedPatchDim * 4]
            + Array(repeating: patches * D * 4, count: 5) + [chunk * I * 4, chunk * I * 4]
        // Patch convolution as stored and padded, ln_pre
        let embedding = [D * patchDim * 2, D * paddedPatchDim * 2, norm]
        let slot = Array(repeating: D * D * 2, count: 4) + Array(repeating: D * I * 2, count: 3) + [norm, norm]
        // Unfolded and merged patches, both linear outputs; their weights and the norm
        let projector = [tokens * merge * D * 4, tokens * D * 4, tokens * textD * 4, tokens * textD * 4,
                         merge * D * D * 2, textD * D * 2, textD * textD * 2, norm]
        let page = MetalContext.pageSize
        return (activations + embedding + slot + slot + projector).reduce(0) { $0 + ($1 + page - 1) / page * page }
    }

    /// Encode a raw image (uses SHA-256 LRU cache when available).
    public func encode(image: ImageInput) throws -> EncodedVisionImage {
        try encode(image: image, isCancelled: { false })!
    }

    /// Returns nil once `isCancelled` does. It is asked before every layer.
    func encode(image: ImageInput, isCancelled: () -> Bool) throws -> EncodedVisionImage? {
        if let hit = cachedEmbedding(for: image.sha256Hex) { return hit }
        let t0 = DispatchTime.now().uptimeNanoseconds
        let processed = try PixtralImageProcessor.process(image, config: modelConfig)
        guard let res = try encodeAndFree(processed: processed, startTimeNs: t0, key: image.sha256Hex, isCancelled: isCancelled) else { return nil }
        insertCache(key: image.sha256Hex, value: res)
        return res
    }

    /// Encode an already-preprocessed image (also used directly by numerical parity tests).
    public func encode(processed: ProcessedVisionImage) throws -> EncodedVisionImage {
        try encodeAndFree(processed: processed, startTimeNs: DispatchTime.now().uptimeNanoseconds, key: nil, isCancelled: { false })!
    }

    /// `MTLBuffer.contents()` autoreleases its buffer. Without a pool here, up to 150 MB per image would stay allocated until
    /// the generation thread exits, on top of what the next image needs.
    private func encodeAndFree(processed: ProcessedVisionImage, startTimeNs t0: UInt64, key: String?,
                               isCancelled: () -> Bool) throws -> EncodedVisionImage? {
        try autoreleasepool { try encode(processed: processed, startTimeNs: t0, key: key, isCancelled: isCancelled) }
    }

    private func encode(processed: ProcessedVisionImage, startTimeNs t0: UInt64, key: String?,
                        isCancelled: () -> Bool) throws -> EncodedVisionImage? {
        let vc = visionConfig
        let D = vc.hiddenSize
        let I = vc.intermediateSize
        let H = vc.numAttentionHeads
        let Dh = vc.headDim
        let eps = vc.rmsNormEps
        let textD = modelConfig.hiddenSize
        let textEps = modelConfig.rmsNormEps
        let mergeS = modelConfig.spatialMergeSize
        let N = processed.numPatches
        let M = processed.numMergedTokens
        guard N > 0, M > 0 else { throw VisionImageError.invalidData("empty image patch grid") }

        // 1. Precompute 2D axial RoPE cos/sin tables [N, Dh/2]
        let (cosTab, sinTab) = Self.buildRoPETables(patchH: processed.patchRows, patchW: processed.patchCols,
                                                    headDim: Dh, theta: vc.ropeTheta)
        let cosBuf = try context.makeBuffer(array: cosTab, label: "vision.rope_cos")
        let sinBuf = try context.makeBuffer(array: sinTab, label: "vision.rope_sin")

        // 2. Patch embedding (NHWC patches [N, paddedPatchDim] @ paddedPatchConv^T [D, paddedPatchDim]) + ln_pre
        let patchesBuf = try context.makeBuffer(array: processed.patches, label: "vision.patches")
        let xBuf = try context.makeBuffer(length: N * D * 4, label: "vision.x")
        let normBuf = try context.makeBuffer(length: N * D * 4, label: "vision.norm")
        let resumed = cacheLock.withLock { () -> (key: String, layer: Int, x: Data)? in
            defer { unfinished = nil }
            return unfinished?.key == key && unfinished?.x.count == xBuf.length ? unfinished : nil
        }
        let firstLayer = resumed?.layer ?? 0
        if let resumed {
            resumed.x.withUnsafeBytes { _ = memcpy(xBuf.contents(), $0.baseAddress!, $0.count) }
        } else {
            let patchConvBuf = try loadPaddedPatchConv(outDim: D, patchDim: processed.patchDim,
                                                       paddedDim: processed.paddedPatchDim)
            let lnPreBuf = try loadNormBuffer("\(visionPrefix)ln_pre.weight", dim: D)
            _ = try context.run { e in
                try e.denseQMMBF16(x: BufferRef(patchesBuf), weight: BufferRef(patchConvBuf),
                                   out: BufferRef(normBuf), rows: N, inDim: processed.paddedPatchDim, outDim: D)
                try e.rmsNorm(x: BufferRef(normBuf), weight: BufferRef(lnPreBuf), out: BufferRef(xBuf),
                              rows: N, dim: D, eps: eps)
            }
        }

        // 3. Transformer activation buffers (chunked FFN keeps peak memory bounded even at 1540x1540)
        let qBuf = try context.makeBuffer(length: N * D * 4, label: "vision.q")
        let kBuf = try context.makeBuffer(length: N * D * 4, label: "vision.k")
        let vBuf = try context.makeBuffer(length: N * D * 4, label: "vision.v")
        let ffnChunk = min(N, 1024)
        let gateBuf = try context.makeBuffer(length: ffnChunk * I * 4, label: "vision.ffn_gate")
        let upBuf = try context.makeBuffer(length: ffnChunk * I * 4, label: "vision.ffn_up")

        let scale = 1.0 / sqrtf(Float(Dh))
        let numLayers = vc.numHiddenLayers

        // 4. Double-buffered streaming over all 30 transformer layers
        let slots: [LayerSlot] = try (0..<(numLayers > 1 ? 2 : 1)).map { idx in
            try LayerSlot(context: context, dim: D, inter: I, index: idx)
        }
        try loadLayer(firstLayer, into: slots[firstLayer % slots.count])

        for layerIdx in firstLayer..<numLayers {
            if isCancelled() {
                let x = Data(bytes: xBuf.contents(), count: xBuf.length)
                if let key { cacheLock.withLock { unfinished = (key, layerIdx, x) } }
                return nil
            }
            layersRun += 1
            let cur = slots[layerIdx % slots.count]
            let nextIdx = layerIdx + 1
            let prefetchBox = ErrorBox()
            let prefetchGroup = DispatchGroup()
            if nextIdx < numLayers {
                let nxt = slots[nextIdx % slots.count]
                prefetchGroup.enter()
                ioQueue.async { [self] in
                    do { try self.loadLayer(nextIdx, into: nxt) } catch { prefetchBox.set(error) }
                    prefetchGroup.leave()
                }
            }

            // Execute layer on GPU while next layer streams in from disk/page cache
            guard let cb = context.queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder() else {
                prefetchGroup.wait()
                throw MetalError.commandBuffer("vision layer \(layerIdx): cannot create command buffer")
            }
            let ke = KernelEncoder(context: context, encoder: enc)
            // `normBuf` is free again once Q, K and V exist, so the attention output goes there.
            // Attention block: x += o_proj(sdpa(rope(q_proj(norm(x))), rope(k_proj(norm(x))), v_proj(norm(x))))
            try ke.rmsNorm(x: BufferRef(xBuf), weight: BufferRef(cur.attnNorm), out: BufferRef(normBuf),
                           rows: N, dim: D, eps: eps)
            try ke.denseQMMBF16(x: BufferRef(normBuf), weight: BufferRef(cur.qProj), out: BufferRef(qBuf),
                                rows: N, inDim: D, outDim: D)
            try ke.denseQMMBF16(x: BufferRef(normBuf), weight: BufferRef(cur.kProj), out: BufferRef(kBuf),
                                rows: N, inDim: D, outDim: D)
            try ke.denseQMMBF16(x: BufferRef(normBuf), weight: BufferRef(cur.vProj), out: BufferRef(vBuf),
                                rows: N, inDim: D, outDim: D)
            try ke.visionRoPE2D(q: BufferRef(qBuf), k: BufferRef(kBuf), cosTab: BufferRef(cosBuf),
                                sinTab: BufferRef(sinBuf), seqLen: N, nHeads: H, headDim: Dh)
            try ke.visionSDPABidirectional(q: BufferRef(qBuf), k: BufferRef(kBuf), v: BufferRef(vBuf),
                                           out: BufferRef(normBuf), seqLen: N, nHeads: H, headDim: Dh, scale: scale)
            try ke.denseQMMBF16(x: BufferRef(normBuf), weight: BufferRef(cur.oProj), out: BufferRef(xBuf),
                                rows: N, inDim: D, outDim: D, accumulate: true)

            // FFN block (chunked over rows): x += down_proj(silu(gate_proj(norm(x))) * up_proj(norm(x)))
            try ke.rmsNorm(x: BufferRef(xBuf), weight: BufferRef(cur.ffnNorm), out: BufferRef(normBuf),
                           rows: N, dim: D, eps: eps)
            var r0 = 0
            while r0 < N {
                let rows = min(ffnChunk, N - r0)
                let xSlice = BufferRef(xBuf, offset: r0 * D * 4)
                let nSlice = BufferRef(normBuf, offset: r0 * D * 4)
                try ke.denseQMMBF16(x: nSlice, weight: BufferRef(cur.gateProj), out: BufferRef(gateBuf),
                                    rows: rows, inDim: D, outDim: I)
                try ke.denseQMMBF16(x: nSlice, weight: BufferRef(cur.upProj), out: BufferRef(upBuf),
                                    rows: rows, inDim: D, outDim: I)
                try ke.siluMul(gate: BufferRef(gateBuf), up: BufferRef(upBuf), out: BufferRef(gateBuf),
                               count: rows * I)
                try ke.denseQMMBF16(x: BufferRef(gateBuf), weight: BufferRef(cur.downProj), out: xSlice,
                                    rows: rows, inDim: I, outDim: D, accumulate: true)
                r0 += rows
            }

            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            prefetchGroup.wait()
            if let err = cb.error { throw MetalError.commandBuffer("vision layer \(layerIdx): \(err)") }
            if let err = prefetchBox.get() { throw err }
        }

        // 5. Multimodal projector:
        //    [norm] -> patch_merger unfold (c, dy, dx) -> merging_layer -> linear_1 -> GELU -> linear_2
        let mergeInDim = D * mergeS * mergeS
        let unfoldBuf = try context.makeBuffer(length: M * mergeInDim * 4, label: "vision.unfold")
        let mergedBuf = try context.makeBuffer(length: M * D * 4, label: "vision.merged")
        let proj1Buf = try context.makeBuffer(length: M * textD * 4, label: "vision.proj1")
        let outBuf = try context.makeBuffer(length: M * textD * 4, label: "vision.out")

        let mergeW = try loadBF16Buffer("\(projectorPrefix)patch_merger.merging_layer.weight", rows: D, cols: mergeInDim)
        let lin1W = try loadBF16Buffer("\(projectorPrefix)linear_1.weight", rows: textD, cols: D)
        let lin2W = try loadBF16Buffer("\(projectorPrefix)linear_2.weight", rows: textD, cols: textD)
        let preNormBuf: MTLBuffer? = modelConfig.addPreMMProjectorLayerNorm
            ? try loadNormBuffer("\(projectorPrefix)norm.weight", dim: D) : nil

        _ = try context.run { e in
            let featSrc: MTLBuffer
            if let pnb = preNormBuf {
                try e.rmsNorm(x: BufferRef(xBuf), weight: BufferRef(pnb), out: BufferRef(normBuf),
                              rows: N, dim: D, eps: textEps)
                featSrc = normBuf
            } else {
                featSrc = xBuf
            }
            try e.visionPatchMergeUnfold(src: BufferRef(featSrc), dst: BufferRef(unfoldBuf),
                                         patchH: processed.patchRows, patchW: processed.patchCols,
                                         dim: D, mergeSize: mergeS)
            try e.denseQMMBF16(x: BufferRef(unfoldBuf), weight: BufferRef(mergeW), out: BufferRef(mergedBuf),
                               rows: M, inDim: mergeInDim, outDim: D)
            try e.denseQMMBF16(x: BufferRef(mergedBuf), weight: BufferRef(lin1W), out: BufferRef(proj1Buf),
                               rows: M, inDim: D, outDim: textD)
            try e.gelu(x: BufferRef(proj1Buf), out: BufferRef(proj1Buf), count: M * textD,
                       tanhApproximate: modelConfig.projectorGeluTanhApproximate)
            try e.denseQMMBF16(x: BufferRef(proj1Buf), weight: BufferRef(lin2W), out: BufferRef(outBuf),
                               rows: M, inDim: textD, outDim: textD)
        }

        let ptr = outBuf.contents().assumingMemoryBound(to: Float.self)
        let embeds = Array(UnsafeBufferPointer(start: ptr, count: M * textD))
        let secs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        return EncodedVisionImage(mergedRows: processed.mergedRows, mergedCols: processed.mergedCols,
                                  hiddenSize: textD, embeddings: embeds, encodeSeconds: secs)
    }

    // MARK: 2D axial RoPE

    /// Exact Pixtral 2D axial RoPE tables matching HuggingFace `PixtralVisionRotaryEmbedding`:
    /// first `headDim/4` entries use `h * inv_freq[0::2]`, next `headDim/4` entries use `w * inv_freq[1::2]`.
    public static func buildRoPETables(patchH: Int, patchW: Int, headDim: Int, theta: Float) -> (cos: [Float], sin: [Float]) {
        let half = headDim / 2
        let quarter = headDim / 4
        var invH = [Double](repeating: 0, count: quarter)
        var invW = [Double](repeating: 0, count: quarter)
        let base = Double(theta)
        let d = Double(headDim)
        for j in 0..<quarter {
            invH[j] = 1.0 / pow(base, Double(4 * j) / d)
            invW[j] = 1.0 / pow(base, Double(4 * j + 2) / d)
        }
        let n = patchH * patchW
        var cosOut = [Float](repeating: 0, count: n * half)
        var sinOut = [Float](repeating: 0, count: n * half)
        for ph in 0..<patchH {
            let h = Double(ph)
            for pw in 0..<patchW {
                let w = Double(pw)
                let baseIdx = (ph * patchW + pw) * half
                for j in 0..<quarter {
                    let th = h * invH[j]
                    cosOut[baseIdx + j] = Float(Foundation.cos(th))
                    sinOut[baseIdx + j] = Float(Foundation.sin(th))
                    let tw = w * invW[j]
                    cosOut[baseIdx + quarter + j] = Float(Foundation.cos(tw))
                    sinOut[baseIdx + quarter + j] = Float(Foundation.sin(tw))
                }
            }
        }
        return (cosOut, sinOut)
    }

    // MARK: Staging & weight loading

    private final class LayerSlot: @unchecked Sendable {
        let qProj, kProj, vProj, oProj: MTLBuffer
        let gateProj, upProj, downProj: MTLBuffer
        let attnNorm, ffnNorm: MTLBuffer

        init(context: MetalContext, dim: Int, inter: Int, index: Int) throws {
            let sqBytes = dim * dim * 2
            let ffnBytes = dim * inter * 2
            let normBytes = dim * 4
            qProj = try context.makeBuffer(length: sqBytes, label: "vision.slot\(index).q")
            kProj = try context.makeBuffer(length: sqBytes, label: "vision.slot\(index).k")
            vProj = try context.makeBuffer(length: sqBytes, label: "vision.slot\(index).v")
            oProj = try context.makeBuffer(length: sqBytes, label: "vision.slot\(index).o")
            gateProj = try context.makeBuffer(length: ffnBytes, label: "vision.slot\(index).gate")
            upProj = try context.makeBuffer(length: ffnBytes, label: "vision.slot\(index).up")
            downProj = try context.makeBuffer(length: ffnBytes, label: "vision.slot\(index).down")
            attnNorm = try context.makeBuffer(length: normBytes, label: "vision.slot\(index).attn_norm")
            ffnNorm = try context.makeBuffer(length: normBytes, label: "vision.slot\(index).ffn_norm")
        }
    }

    private final class ErrorBox: @unchecked Sendable {
        private let lock = NSLock()
        private var error: Error?
        func set(_ e: Error) { lock.lock(); if error == nil { error = e }; lock.unlock() }
        func get() -> Error? { lock.lock(); defer { lock.unlock() }; return error }
    }

    private func loadLayer(_ idx: Int, into slot: LayerSlot) throws {
        let pfx = "\(visionPrefix)transformer.layers.\(idx)"
        let D = visionConfig.hiddenSize
        let I = visionConfig.intermediateSize
        let items: [(String, BufferRef, Int)] = [
            ("\(pfx).attention.q_proj.weight", BufferRef(slot.qProj), D * D),
            ("\(pfx).attention.k_proj.weight", BufferRef(slot.kProj), D * D),
            ("\(pfx).attention.v_proj.weight", BufferRef(slot.vProj), D * D),
            ("\(pfx).attention.o_proj.weight", BufferRef(slot.oProj), D * D),
            ("\(pfx).feed_forward.gate_proj.weight", BufferRef(slot.gateProj), I * D),
            ("\(pfx).feed_forward.up_proj.weight", BufferRef(slot.upProj), I * D),
            ("\(pfx).feed_forward.down_proj.weight", BufferRef(slot.downProj), D * I),
        ]
        // Parallel pread across the 7 matrices saturates NVMe / OS buffer cache bandwidth
        let errBox = ErrorBox()
        DispatchQueue.concurrentPerform(iterations: items.count) { i in
            do {
                try self.readBF16Tensor(items[i].0, into: items[i].1.buffer, expectedElements: items[i].2)
            } catch {
                errBox.set(error)
            }
        }
        if let e = errBox.get() { throw e }
        try readNormTensor("\(pfx).attention_norm.weight", into: slot.attnNorm, dim: D)
        try readNormTensor("\(pfx).ffn_norm.weight", into: slot.ffnNorm, dim: D)
    }

    private func loadPaddedPatchConv(outDim: Int, patchDim: Int, paddedDim: Int) throws -> MTLBuffer {
        let name = "\(visionPrefix)patch_conv.weight"
        let dst = try context.makeBuffer(length: outDim * paddedDim * 2, label: "vision.patch_conv")
        memset(dst.contents(), 0, dst.length)
        var raw = Data(count: outDim * patchDim * 2)
        try readBF16Bytes(name, expectedElements: outDim * patchDim) { srcPtr in
            raw.withUnsafeMutableBytes { _ = memcpy($0.baseAddress!, srcPtr, outDim * patchDim * 2) }
        }
        raw.withUnsafeBytes { src in
            guard let base = src.baseAddress else { return }
            let dstBase = dst.contents()
            for r in 0..<outDim {
                memcpy(dstBase + r * paddedDim * 2, base + r * patchDim * 2, patchDim * 2)
            }
        }
        return dst
    }

    private func loadBF16Buffer(_ name: String, rows: Int, cols: Int) throws -> MTLBuffer {
        let b = try context.makeBuffer(length: rows * cols * 2, label: name)
        try readBF16Tensor(name, into: b, expectedElements: rows * cols)
        return b
    }

    private func loadNormBuffer(_ name: String, dim: Int) throws -> MTLBuffer {
        let b = try context.makeBuffer(length: dim * 4, label: name)
        try readNormTensor(name, into: b, dim: dim)
        return b
    }

    private func readBF16Tensor(_ name: String, into dst: MTLBuffer, expectedElements: Int) throws {
        switch source {
        case .safetensors(let r):
            guard let t = r.visionInfo(name) else { throw SafetensorsError.missingTensor(name) }
            guard t.elementCount == expectedElements else {
                throw SafetensorsError.badHeader("\(name): expected \(expectedElements) elements, got \(t.elementCount)")
            }
            if t.dtype == .bf16 {
                try r.readVisionTensor(name, into: dst.contents())
            } else {
                let floats = try r.readVisionFloats(name)
                let out = dst.contents().assumingMemoryBound(to: UInt16.self)
                for i in 0..<expectedElements { out[i] = BF16.fromFloat(floats[i]) }
            }
        case .store(let s):
            guard let (dt, shape) = s.tensorShape(name) else { throw SafetensorsError.missingTensor(name) }
            let n = shape.reduce(1, *)
            guard n == expectedElements else {
                throw SafetensorsError.badHeader("\(name): expected \(expectedElements) elements, got \(n)")
            }
            if dt == .bf16 {
                let p = try s.rawPointer(name)
                memcpy(dst.contents(), p, expectedElements * 2)
            } else {
                let floats = try s.floats(name)
                let out = dst.contents().assumingMemoryBound(to: UInt16.self)
                for i in 0..<expectedElements { out[i] = BF16.fromFloat(floats[i]) }
            }
        }
    }

    private func readBF16Bytes(_ name: String, expectedElements: Int, body: (UnsafeRawPointer) -> Void) throws {
        let tmp = try context.makeBuffer(length: expectedElements * 2, label: "vision.tmp")
        try readBF16Tensor(name, into: tmp, expectedElements: expectedElements)
        body(tmp.contents())
    }

    private func readNormTensor(_ name: String, into dst: MTLBuffer, dim: Int) throws {
        let floats: [Float]
        switch source {
        case .safetensors(let r): floats = try r.readVisionFloats(name)
        case .store(let s): floats = try s.floats(name)
        }
        guard floats.count == dim else {
            throw SafetensorsError.badHeader("\(name): expected \(dim) norm weights, got \(floats.count)")
        }
        floats.withUnsafeBytes { _ = memcpy(dst.contents(), $0.baseAddress!, dim * 4) }
    }

    // MARK: LRU embedding cache

    private func cachedEmbedding(for key: String) -> EncodedVisionImage? {
        cacheLock.lock(); defer { cacheLock.unlock() }
        guard var entry = cache[key] else { return nil }
        cacheClock += 1
        entry.stamp = cacheClock
        cache[key] = entry
        return entry.value
    }

    private func insertCache(key: String, value: EncodedVisionImage) {
        let bytes = value.embeddings.count * 4
        guard bytes <= maxCacheBytes else { return }
        cacheLock.lock(); defer { cacheLock.unlock() }
        if let old = cache.removeValue(forKey: key) { cacheBytes -= old.bytes }
        while cacheBytes + bytes > maxCacheBytes,
              let oldest = cache.values.min(by: { $0.stamp < $1.stamp }) {
            cache.removeValue(forKey: oldest.key)
            cacheBytes -= oldest.bytes
        }
        cacheClock += 1
        cache[key] = CacheEntry(key: key, value: value, bytes: bytes, stamp: cacheClock)
        cacheBytes += bytes
    }
}
