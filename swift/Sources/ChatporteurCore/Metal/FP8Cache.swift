import Metal

/// Row format of the FP8 (E4M3) attention cache; see `FP8CacheShaders.metal`.
///
/// Mistral 5 Nano was trained with this format on its main layers (`dsa.fp8_kv_cache` in params.json) but not
/// for the K/V of its MTP layer, so both FP8 and FP32 caches exist side by side.
public enum FP8Cache {
    /// Dimensions the format is defined for: one K and one V head of 256 values, and 128-value indexer keys.
    public static let headDim = 256
    public static let indexerDim = 128
    /// Values sharing one scale.
    public static let groupSize = 128
    /// K (256) | V (256) | FP32 scales K0, K1, V0, V1.
    public static let kvRowBytes = 528
    /// Key (128) | FP32 scale.
    public static let indexerRowBytes = 132
}

struct FP8WriteParams { var rows, srcStride, hasNorm: UInt32; var eps: Float }
struct FP8DecodeParams { var rows, rowWords, groups: UInt32 }
struct FP8CopyParams { var rows, rowWords: UInt32 }

/// Kernels in `FP8CacheShaders.metal`. `cache` arguments point at whole rows (row n is `n * rowBytes` further on).
/// The scoring and attention calls take the same parameters as their FP32 versions but ignore `kvStride`.
extension KernelEncoder {
    // ---- writing

    /// Encode K and V (`rows` x 256 FP32, `srcStride` floats apart) into 528-byte rows.
    public func fp8KVWrite(k: BufferRef, v: BufferRef, cache: BufferRef, rows: Int, srcStride: Int) throws {
        precondition(cache.offset % 16 == 0)
        try use("fp8_kv_write")
        set(k, 0); set(v, 1); set(cache, 2)
        setParams(FP8WriteParams(rows: Self.u(rows), srcStride: Self.u(srcStride), hasNorm: 0, eps: 0), 3)
        groups(rows, threads: 256)
    }

    /// Encode indexer keys (`rows` x 128 FP32) into 132-byte rows, applying `LayerNorm(weight, bias, eps)` first
    /// when `norm` is given. This replaces the `layerNorm` call that writes the FP32 key cache.
    public func fp8IndexerKeyWrite(x: BufferRef, norm: (weight: BufferRef, bias: BufferRef, eps: Float)?,
                                   cache: BufferRef, rows: Int, srcStride: Int) throws {
        try use("fp8_indexer_key_write")
        set(x, 0); set(norm?.weight ?? x, 1); set(norm?.bias ?? x, 2); set(cache, 3)
        setParams(FP8WriteParams(rows: Self.u(rows), srcStride: Self.u(srcStride), hasNorm: norm == nil ? 0 : 1,
                                 eps: norm?.eps ?? 0), 4)
        groups(rows, threads: 256)
    }

    /// Round contiguous FP32 values to FP8 and back in place, one scale per 128 values. For the indexer's queries
    /// (`count` = rows * heads * 128), which `fp8_indexer` covers as well as its keys.
    public func fp8RoundInPlace(x: BufferRef, count: Int) throws {
        precondition(count % FP8Cache.groupSize == 0)
        try use("fp8_round_groups")
        set(x, 0)
        setParams(Self.u(count / FP8Cache.groupSize), 1)
        groups(count / FP8Cache.groupSize, threads: 128)
    }

    /// Copy whole rows bit for bit. Source and destination must not overlap.
    public func fp8CopyRows(src: BufferRef, dst: BufferRef, rows: Int, rowBytes: Int) throws {
        precondition(rowBytes % 4 == 0)
        try use("fp8_copy_rows")
        set(src, 0); set(dst, 1)
        setParams(FP8CopyParams(rows: Self.u(rows), rowWords: Self.u(rowBytes / 4)), 2)
        grid(rowBytes / 4, rows, tg: 32)
    }

    /// Decode rows to FP32: 512 floats (K then V) per 528-byte row, 128 per 132-byte row.
    public func fp8DecodeRows(cache: BufferRef, out: BufferRef, rows: Int, rowBytes: Int) throws {
        precondition(rowBytes == FP8Cache.kvRowBytes || rowBytes == FP8Cache.indexerRowBytes)
        let n = rowBytes / FP8Cache.indexerRowBytes   // both formats spend 132 bytes per group
        try use("fp8_decode_rows")
        set(cache, 0); set(out, 1)
        setParams(FP8DecodeParams(rows: Self.u(rows), rowWords: Self.u(rowBytes / 4), groups: Self.u(n)), 2)
        grid(n * 32, rows, tg: 32)
    }

    // ---- indexer

    /// FP8 `indexerScores`.
    public func fp8IndexerScores(q: BufferRef, keys: BufferRef, weights: BufferRef, out: BufferRef,
                                 params p: IndexerParams) throws {
        precondition(p.headDim == 128)
        try use("fp8_indexer_scores")
        setIndexer(q, keys, weights, out, p)
        grid(Int(p.kvLen), Int(p.qLen), tg: 256)
    }

    /// FP8 `indexerScoresSmallT` (1...7 query rows).
    public func fp8IndexerScoresSmallT(q: BufferRef, keys: BufferRef, weights: BufferRef, out: BufferRef,
                                       params p: IndexerParams) throws {
        precondition(p.nHeads >= 1 && p.headDim == 128 && p.qLen >= 1 && p.qLen < 8)
        try use("fp8_indexer_scores_small_t")
        setIndexer(q, keys, weights, out, p)
        groups((Int(p.kvLen) + 31) / 32, threads: 128)
    }

    /// FP8 `indexerScoresTiled`.
    public func fp8IndexerScoresTiled(q: BufferRef, keys: BufferRef, weights: BufferRef, out: BufferRef,
                                      params p: IndexerParams) throws {
        precondition(p.nHeads >= 1 && p.headDim == 128)
        try use("fp8_indexer_scores_tiled")
        setIndexer(q, keys, weights, out, p)
        groups((Int(p.kvLen) + 31) / 32, (Int(p.qLen) + 31) / 32, threads: 128)
    }

    private func setIndexer(_ q: BufferRef, _ keys: BufferRef, _ weights: BufferRef, _ out: BufferRef, _ p: IndexerParams) {
        set(q, 0); set(keys, 1); set(weights, 2); set(out, 3)
        setParams(p, 4)
    }

    // ---- attention

    /// FP8 `mqaSDPA` (any head count).
    public func fp8MQASDPA(q: BufferRef, cache: BufferRef, selected: BufferRef?, out: BufferRef,
                           params p: SDPAParams) throws {
        precondition(p.headDim == 256 && p.qStride % 4 == 0 && q.offset % 16 == 0 && cache.offset % 16 == 0)
        try use("fp8_mqa_sdpa")
        set(q, 0); set(cache, 1); set(selected ?? q, 2); set(out, 3)
        setParams(p, 4)
        groups(Int(p.nHeads), Int(p.qLen), threads: 256)
    }

    /// FP8 `mqaSDPASimdgroup`.
    public func fp8MQASDPASimdgroup(q: BufferRef, cache: BufferRef, selected: BufferRef?, out: BufferRef,
                                    params p: SDPAParams) throws {
        precondition(p.nHeads % 16 == 0 && p.headDim == 256 && cache.offset % 16 == 0)
        try use("fp8_mqa_sdpa_sg")
        set(q, 0); set(cache, 1); set(selected ?? q, 2); set(out, 3)
        setParams(p, 4)
        groups(Int(p.qLen), Int(p.nHeads) / 16, threads: 128)
    }

    /// FP8 `mqaSDPASimdgroupSplitK`; the parts are merged by the FP32 version's reduce kernel.
    public func fp8MQASDPASimdgroupSplitK(q: BufferRef, cache: BufferRef, selected: BufferRef?,
                                          partO: BufferRef, partM: BufferRef, partL: BufferRef, out: BufferRef,
                                          params p: SDPAParams, nSplits: Int) throws {
        precondition(p.nHeads % 16 == 0 && p.headDim == 256 && nSplits >= 1 && cache.offset % 16 == 0)
        let sp = SDPASplitParams(p, nSplits: Self.u(nSplits))
        try use("fp8_mqa_sdpa_sg_splitk")
        set(q, 0); set(cache, 1); set(selected ?? q, 2)
        set(partO, 3); set(partM, 4); set(partL, 5)
        setParams(sp, 6)
        groups(Int(p.qLen), Int(p.nHeads) / 16, nSplits, threads: 128)

        try use("mqa_sdpa_splitk_reduce")
        set(partO, 0); set(partM, 1); set(partL, 2); set(out, 3)
        setParams(sp, 4)
        groups(Int(p.nHeads), Int(p.qLen), threads: 256)
    }
}
