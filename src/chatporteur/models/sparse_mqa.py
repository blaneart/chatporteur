"""NoPE Sparse MQA and DSA Lightning Indexer for Mistral 5 (NemoChonk).

Supports:
  - BF16/FP16 KV cache (native mx.fast.scaled_dot_product_attention)
  - Q8 & Adaptive Hadamard-32 Q4 KV cache with zero-copy split-K FlashDecoding SDPA
  - Fused NoPE DSA 4-head x 128-dim lightning indexer + direct sparse top-2048 SDPA
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..cache import MQACache
from ..config import TextConfig
from ..kernels import dequantize_kv, fused_mqa_quant_sdpa, indexer_scores_h4_d128

_SPARSE_MQA_MICRO_CHUNK = 16


class MistralLarge5Indexer(nn.Module):
    """NoPE DSA lightning indexer (4 heads, dim 128, topk 2048)."""

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        head_dim: int,
        topk: int,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.index_topk = topk
        self.weights_scale = (head_dim**-0.5) * (n_heads**-0.5)

        self.q_input_norm = nn.LayerNorm(hidden_size, eps=norm_eps)
        self.wq_b = nn.Linear(hidden_size, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden_size, head_dim, bias=False)
        self.weights_proj = nn.Linear(hidden_size, n_heads, bias=False)
        self.k_norm = nn.LayerNorm(head_dim, eps=norm_eps)

    def _score_chunk(
        self,
        q_chunk: mx.array,
        k: mx.array,
        w_chunk: mx.array,
        q_offset: int,
        mask_chunk: Any | None,
    ) -> mx.array:
        batch, lc, n_heads, head_dim = q_chunk.shape
        kv_len = k.shape[2]
        if (
            mx.default_device() == mx.gpu
            and mask_chunk is None
            and n_heads == 4
            and head_dim == 128
            and lc <= 32
        ):
            return indexer_scores_h4_d128(
                q_chunk,
                k,
                w_chunk,
                q_offset,
                out_dtype=mx.float32,
                sentinel=-float("inf"),
            )

        q_h = q_chunk.transpose(0, 2, 1, 3)
        dots = mx.matmul(q_h, k.swapaxes(-1, -2)).astype(mx.float32)
        scores = mx.sum(
            mx.maximum(dots, 0.0) * w_chunk.transpose(0, 2, 1)[..., None],
            axis=1,
        )
        q_pos = mx.arange(q_offset, q_offset + lc, dtype=mx.int32)[None, :, None]
        k_pos = mx.arange(kv_len, dtype=mx.int32)[None, None, :]
        neg_inf = mx.array(-float("inf"), dtype=mx.float32)
        scores = mx.where(k_pos <= q_pos, scores, neg_inf)
        if isinstance(mask_chunk, mx.array):
            if mask_chunk.dtype == mx.bool_:
                scores = mx.where(mask_chunk.squeeze(1), scores, neg_inf)
            else:
                scores = scores + mask_chunk.squeeze(1).astype(mx.float32)
        return scores

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: MQACache | None = None,
    ) -> mx.array | None:
        batch, q_len, _ = x.shape
        q = self.wq_b(self.q_input_norm(x)).reshape(
            batch, q_len, self.n_heads, self.head_dim
        )
        k = self.k_norm(self.wk(x)).reshape(batch, 1, q_len, self.head_dim)
        weights = self.weights_proj(x).astype(mx.float32) * self.weights_scale

        if cache is not None:
            k = cache.update_indexer(k)

        kv_len = k.shape[2]
        if self.index_topk >= kv_len:
            return None

        offset = kv_len - q_len
        step = max(1, min(64, 524288 // max(1, kv_len)))
        picks: list[mx.array] = []
        for lo in range(0, q_len, step):
            hi = min(q_len, lo + step)
            mask_chunk = (
                mask[:, :, lo:hi, :]
                if isinstance(mask, mx.array) and mask.ndim == 4
                else None
            )
            scores = self._score_chunk(
                q[:, lo:hi], k, weights[:, lo:hi], offset + lo, mask_chunk
            )
            picks.append(
                mx.argpartition(-scores, kth=self.index_topk - 1, axis=-1)[
                    ..., : self.index_topk
                ].astype(mx.int32)
            )
        return picks[0] if len(picks) == 1 else mx.concatenate(picks, axis=1)


class MistralSparseMQAAttention(nn.Module):
    """NoPE Multi-Query Attention with optional DSA top-k sparse selection & quantized KV."""

    def __init__(
        self,
        config: TextConfig,
        *,
        has_indexer: bool = True,
        index_topk: int | None = None,
        index_n_heads: int | None = None,
        index_head_dim: int | None = None,
        indexer_norm_eps: float | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.v_head_dim = config.v_head_dim or config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.k_size = self.num_kv_heads * self.head_dim
        self.v_size = self.num_kv_heads * self.v_head_dim
        self.scale = self.head_dim**-0.5

        self.qkv_proj = nn.Linear(
            self.hidden_size, self.q_size + self.k_size + self.v_size, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim, self.hidden_size, bias=False
        )

        topk = index_topk if index_topk is not None else config.index_topk
        self.has_indexer = bool(has_indexer and topk is not None)
        if self.has_indexer:
            assert topk is not None
            self.indexer: MistralLarge5Indexer | None = MistralLarge5Indexer(
                hidden_size=config.hidden_size,
                n_heads=index_n_heads or config.index_n_heads,
                head_dim=index_head_dim or config.index_head_dim,
                topk=topk,
                norm_eps=indexer_norm_eps or config.indexer_norm_eps,
            )
        else:
            self.indexer = None

    def _sparse_mqa(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        topk_idx: mx.array,
        mask: Any | None,
    ) -> mx.array:
        batch, _, q_len, _ = queries.shape
        kv_len = keys.shape[2]
        offset = kv_len - q_len
        q_pos = mx.arange(offset, kv_len, dtype=mx.int32)[None, :, None]
        valid = topk_idx <= q_pos
        if isinstance(mask, mx.array) and mask.ndim == 4:
            valid = valid & mx.take_along_axis(mask[:, 0], topk_idx, axis=-1)

        if q_len == 1:
            idx_1 = topk_idx[:, 0, :]
            k_sel = mx.take_along_axis(keys.squeeze(1), idx_1[:, :, None], axis=1)[
                :, None, :, :
            ]
            v_sel = mx.take_along_axis(values.squeeze(1), idx_1[:, :, None], axis=1)[
                :, None, :, :
            ]
            return mx.fast.scaled_dot_product_attention(
                queries, k_sel, v_sel, scale=self.scale, mask=valid[:, None, :, :]
            )

        outs: list[mx.array] = []
        k_flat = keys.squeeze(1)
        v_flat = values.squeeze(1)
        topk = topk_idx.shape[-1]
        b_idx = mx.arange(batch, dtype=mx.int32)[:, None, None] if batch > 1 else None
        for start in range(0, q_len, _SPARSE_MQA_MICRO_CHUNK):
            end = min(start + _SPARSE_MQA_MICRO_CHUNK, q_len)
            chunk_len = end - start
            q_c = queries[:, :, start:end, :].transpose(0, 2, 1, 3)
            idx_c = topk_idx[:, start:end, :]
            val_c = valid[:, start:end, :]
            k_sel = k_flat[0][idx_c] if b_idx is None else k_flat[b_idx, idx_c]
            v_sel = v_flat[0][idx_c] if b_idx is None else v_flat[b_idx, idx_c]
            eff_b = batch * chunk_len
            out_c = mx.fast.scaled_dot_product_attention(
                q_c.reshape(eff_b, self.num_heads, 1, self.head_dim),
                k_sel.reshape(eff_b, 1, topk, self.head_dim),
                v_sel.reshape(eff_b, 1, topk, self.v_head_dim),
                scale=self.scale,
                mask=val_c.reshape(eff_b, 1, 1, topk),
            )
            outs.append(
                out_c.reshape(batch, chunk_len, self.num_heads, self.v_head_dim).transpose(
                    0, 2, 1, 3
                )
            )
        return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)

    def __call__(
        self,
        x: mx.array,
        mask: Any | None = None,
        cache: MQACache | None = None,
        shared_topk_idx: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        batch, q_len, _ = x.shape

        qkv = self.qkv_proj(x)
        queries, keys, values = mx.split(
            qkv, [self.q_size, self.q_size + self.k_size], axis=-1
        )
        queries = queries.reshape(batch, q_len, self.num_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        keys = keys.reshape(batch, q_len, self.num_kv_heads, self.head_dim).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(
            batch, q_len, self.num_kv_heads, self.v_head_dim
        ).transpose(0, 2, 1, 3)

        topk_idx = shared_topk_idx
        if self.indexer is not None:
            topk_idx = self.indexer(x, mask=mask, cache=cache)

        if cache is not None and cache.is_quantized:
            cache.update_kv(keys, values)
            kv_len = cache.offset
            q_offset = kv_len - q_len
            # Fast split-K FlashDecoding kernel over Q8/Q4-adaptive KV for decode & short verify!
            if (
                mx.default_device() == mx.gpu
                and batch == 1
                and self.num_kv_heads == 1
                and self.head_dim == 256
                and self.v_head_dim == 256
                and q_len <= 16
                and not isinstance(mask, mx.array)
            ):
                assert (
                    cache.k_q is not None
                    and cache.k_s is not None
                    and cache.v_q is not None
                    and cache.v_s is not None
                )
                output = fused_mqa_quant_sdpa(
                    queries,
                    cache.k_q,
                    cache.k_s,
                    cache.v_q,
                    cache.v_s,
                    q_offset=q_offset,
                    kv_len=kv_len,
                    topk_idx=topk_idx,
                )
            else:
                assert (
                    cache.k_q is not None
                    and cache.k_s is not None
                    and cache.v_q is not None
                    and cache.v_s is not None
                )
                dk = dequantize_kv(
                    cache.k_q[:, :, :kv_len, :], cache.k_s[:, :, :kv_len, :], dtype=queries.dtype
                )
                dv = dequantize_kv(
                    cache.v_q[:, :, :kv_len, :], cache.v_s[:, :, :kv_len, :], dtype=queries.dtype
                )
                if topk_idx is not None:
                    output = self._sparse_mqa(queries, dk, dv, topk_idx, mask)
                else:
                    output = mx.fast.scaled_dot_product_attention(
                        queries, dk, dv, scale=self.scale, mask=mask
                    )
        else:
            if cache is not None:
                keys, values = cache.update_kv(keys, values)
            if topk_idx is not None:
                output = self._sparse_mqa(queries, keys, values, topk_idx, mask)
            else:
                output = mx.fast.scaled_dot_product_attention(
                    queries, keys, values, scale=self.scale, mask=mask
                )

        output = output.transpose(0, 2, 1, 3).reshape(
            batch, q_len, self.num_heads * self.v_head_dim
        )
        return self.o_proj(output), topk_idx
