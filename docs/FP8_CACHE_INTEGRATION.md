# Connecting the FP8 attention cache

Temporary note: delete it once the engine uses the FP8 cache. Line numbers are for commit 924490e.

The kernels ([FP8CacheShaders.metal](../swift/Sources/ChatporteurCore/Metal/FP8CacheShaders.metal)) and wrappers
([FP8Cache.swift](../swift/Sources/ChatporteurCore/Metal/FP8Cache.swift)) are built and tested. Nothing calls them yet.

## Format

| | Decision | Evidence |
|---|---|---|
| Which layers | FP8 K/V on the 8 main attention layers, unquantized K/V on the MTP layer | Mistral: `params.json`, `dsa.fp8_kv_cache` true, `mtp.dsa.fp8_kv_cache` false |
| K/V row | 528 bytes: K (256), V (256), FP32 scales K0, K1, V0, V1 | Mistral: `sparse_mqa_fp8_cache.py` |
| Indexer row | 132 bytes: key (128), one FP32 scale | Mistral: `indexer.py` (`indexer_cache_row`; vLLM keeps the scales at the end of each block, we keep them in the row) |
| Scale | One per 128 values: `max abs / 448` rounded up to a power of two | Mistral: both files |
| Rounding | Nearest, ties to even, saturating at 448 | Mistral clamps to 448 and casts to `float8e4nv`; Triton's default for that cast is ties-to-even |
| Scale floor | None | Mistral: the config parser sets every floor to 0 when `params.json` has none, as here. OXIL uses 1e-10 for indexer keys, which is only the reference's fallback |
| K and V | Quantized as they leave the QKV projection; this model has no K/V norm | Mistral: `sparse_mqa.py` |
| Indexer keys | Quantized after `k_norm` | Mistral: `_fused_indexer_k_norm_cache_kernel` |
| Indexer queries | Also quantized, one scale per head, after `wq_b` | Mistral: `_fused_indexer_q_quant_scale_kernel`. **OXIL does not do this** |

Mistral's code is [mistral/Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) at 16916ca, under
`vllm/models/mistral/mistral_large5/nvidia/`. It is the implementation the model README points to.

Our choices, where Mistral's code does not carry over:

- Mistral's K, V, normalized keys and queries are BF16 before they become FP8. Ours are FP32 and are rounded once, straight to FP8.
- A group with a NaN or infinity gets a NaN scale and reads back as NaN, so a fault stays visible.
- Scales stop at 2^119, and FP32 subnormals count as zero. Neither can matter for real activations.

**Open choice: the MTP indexer.** `params.json` says `mtp.dsa.fp8_indexer: true`. The plan keeps the whole MTP layer in FP32, which
is more precise than Mistral's setting. Following Mistral would save another 380 bytes per token (7,460 instead of 7,840), and the
indexer wrappers work for it unchanged.

## Memory

| Bytes per token | FP32 | FP8 main, FP32 MTP |
|---|---|---|
| Main layers (8) | 20,480 | 5,280 |
| MTP layer | 2,560 | 2,560 |
| Total | 23,040 | 7,840 |
| At 131,072 tokens | 2.81 GiB | 0.96 GiB |

## Changes in the engine

The format belongs to the layer (`MQALayer`), not to the call: `encodeMQA` serves main layers (1876, 2005, 2199, 3383) and the
MTP layer (3003).

1. **Option.** Add an engine option (load time, not per reply) and use FP8 on a main layer only if
   `numKeyValueHeads == 1 && headDim == 256 && vHeadDim == 256`, and its indexer has `dim == 128`. The converted `config.json` has no
   flag for the main layers, so `MistralModelConfig` cannot tell on its own. `MistralModelConfig.synthetic` uses 64-dim heads and
   32-dim indexer keys, so existing engine tests stay on FP32.

2. **`ContextRowBuffer`** (`Cache/ContextRowBuffer.swift`). Replace `rowFloats` with `rowBytes` in `init` and `resize`, and drop the
   three `* 4`. Growth already copies bytes, and zeroed FP8 rows read as 0.

3. **`MQALayer` and `Indexer`** (274-292, allocation 684-703). An FP8 layer has one K+V buffer instead of two. For example:

   ```swift
   enum KVRows { case fp32(k: ContextRowBuffer, v: ContextRowBuffer), fp8(ContextRowBuffer) }
   ```

   FP8 rows are `FP8Cache.kvRowBytes`; the indexer's `keyRows` become `FP8Cache.indexerRowBytes`. The `mqa(...)` builder is shared with
   the MTP layer (813), so it needs an `fp8` argument that is false there.

4. **`resizeContext`** (1332-1344). Resize every buffer the layer has, instead of `kRows` and `vRows`.

5. **`snapshotLayout`** (1497-1517). For an FP8 layer, append one K+V entry with `rowBytes` 528 and an indexer entry with 132. Capture,
   page sharing and restore use `bytes` and `rowBytes` only, so they need no change. `HotSessionCache.swift` and
   `DiskSessionStore.swift` hold opaque pages and need none either.

6. **`encodePendingMQATreeCopy`** (2303-2322). Main layers only. Use
   `fp8CopyRows(src:dst:rows:rowBytes:)` for the K+V rows and for the indexer rows. **Do not use `copyRows`:** it copies as FP32,
   which can flush codes that look like subnormals to zero (see `copy_u32`).

7. **`encodeMQA`, writing** (2389-2418). Offsets are `base * rowBytes`.
   - The two `copyRows` calls become one `fp8KVWrite(k:v:cache:rows:srcStride:)` with `k` at float `mqaQSize` of `sc.mqaQKV`, `v` at
     `mqaQSize + HD`, and stride `QS`.
   - Each `layerNorm` into `ix.keyCache` becomes `fp8IndexerKeyWrite(x: sc.idxNormed, norm: (kNormW, kNormB, eps), cache:rows:srcStride:)`,
     with stride `fuseDim` or `ix.dim`. It uses the same LayerNorm arithmetic.
   - After `ix.wqB.encode`, add `fp8RoundInPlace(x: sc.idxQ, count: T * ix.heads * ix.dim)`. This is the query quantization.

8. **`encodeMQA`, reading** (2428-2475). Same conditions, parameters and split counts, other wrappers. `kvStride` is ignored.

   | FP32 | FP8 |
   |---|---|
   | `indexerScoresTiled` / `indexerScoresSmallT` / `indexerScores` | `fp8IndexerScoresTiled` / `fp8IndexerScoresSmallT` / `fp8IndexerScores` |
   | `mqaSDPASimdgroup` / `mqaSDPASimdgroupSplitK` / `mqaSDPA` | `fp8MQASDPASimdgroup` / `fp8MQASDPASimdgroupSplitK` / `fp8MQASDPA` |

   The attention wrappers take one `cache` instead of `keys` and `values`. Given the same dequantized values, every FP8 kernel returns
   the same bits as its FP32 version, and the three indexer kernels agree with each other. Row counts above 32 work.

9. **Saved sessions.** Append the format to the string in `computeSessionChecksumBase` (1686-1692) when FP8 is on, for example
   `|cache=fp8-e4m3-128`, and leave the string alone when it is off.
   - `.m5session` files with FP32 rows then fail with `configMismatch`, and `.m5state` entries are never matched. Old files leave the
     disk through the normal size limit. `DiskSessionStore.manifestVersion` does not need to change.
   - `PrefixStateProfile` is for settings that change per reply, so the format does not belong there.
   - Second line of defence: `canRestore` compares the number and size of the blobs, and an FP8 layer has one blob fewer.
   - If the MTP indexer or the query quantization is changed later, change this string too.

10. **`MistralModelConfig.kvCacheBytes`** (407-416). It assumes 4-byte values throughout. With FP8, a main layer costs 528 bytes plus 132 if
    it has an indexer; the MTP layer and the `maxRows` score scratch stay at 4 bytes per value. Pass the format in, because the config does
    not know it. Callers: `MistralEngine.swift` 575 (RAM limit of the snapshot pool, which shrinks to about a third for the same number
    of conversations) and 654; `AppState.swift` 1454 and 1878, which must use the same option as the engine they describe.
    `NVMeStreamingTests.testKVCacheBytesAndHeadroomScaleForLargeContext` expects the FP32 numbers.

11. **Context limit** (uncommitted in `.claude/worktrees/context-window`).
    - `contextRowBytes` calls `kvCacheBytes(maxContext: 1, ...)` and must pass the format. Otherwise `allocatedWithoutContext` subtracts
      about three times too much, and the limit comes out wrong.
    - `measureContextRowsThatFit` takes the widest row as `max(headDim, vHeadDim, indexHeadDim) * 4`. Use the largest `rowBytes` of the real
      buffers: 1,024 with the MTP layer loaded, 528 without.
    - The memory that held about 115,000 tokens in FP32 holds about 338,000 in FP8 (calculated, not run).

12. **`prewarmCommonPipelines`** (`MetalContext.swift`, from 411). Add the `fp8_` names from the shader file, or the first reply compiles
    them. `fp8_decode_rows` is for tests only.

13. **`DESIGN.md`** describes the cache as FP32.

## Checks after connecting

- Add an engine test with 16 heads of 256 dims and 128-dim indexer keys. `HotSessionTests`, `ContextGrowthTests` and `LoRATests` use the
  small config and would never touch the FP8 path.
- Replies will differ from FP32 replies. Compare them on the quality set and by KL against the native checkpoint. Try with and without the
  query quantization: it is Mistral's setting, but nobody has measured it on our 2-bit checkpoint.
- Restore an old `.m5session` and an old disk session, and check that both are rejected.

## Timings

GPU milliseconds, FP32 → FP8, on the M4 Pro: the middle of three runs, each a median of 21 dispatches with cold caches. Attention
reads 2,048 selected keys per row from synthetic data. One attention layer; the engine has 8 with FP8.

| Rows | Indexer, 16K | Attention, 16K | Indexer, 100K | Attention, 100K | Writing the rows |
|---|---|---|---|---|---|
| 1 | 0.113 → 0.049 | 0.129 → 0.098 | 0.288 → 0.240 | 0.131 → 0.097 | 0.007 → 0.008 |
| 3 | 0.095 → 0.068 | 0.191 → 0.188 | 0.382 → 0.344 | 0.191 → 0.192 | 0.007 → 0.008 |
| 7 | 0.127 → 0.105 | 1.464 → 1.041 | 0.573 → 0.549 | 1.553 → 1.068 | 0.007 → 0.008 |
| 32 | 0.196 → 0.189 | 1.460 → 1.125 | 1.047 → 1.054 | 1.553 → 1.141 | 0.008 → 0.009 |
| 96 | 0.518 → 0.523 | 3.367 → 2.928 | 3.142 → 3.189 | 3.536 → 2.959 | 0.009 → 0.011 |

Reading FP8 is up to 1.5 times as fast (more for the one-row indexer at 16K, where runs vary) and never more than 2% slower.
Writing costs 1 to 3 microseconds more, including the query rounding. Whole replies have not been timed. To repeat:

```bash
FP8_BENCH=1 xcrun xctest -XCTest ChatporteurCoreTests.FP8CacheTests/testTimingAgainstFP32 .build/debug/ChatporteurCoreTests.xctest
```
