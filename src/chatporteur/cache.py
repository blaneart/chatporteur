"""KV, GDP recurrent state, and exact LRU prefix caches for Mistral 5 (NemoChonk).

Combines:
- O(1) snapshot rollback for GDP linear-attention conv + Householder matrix state
- Native BF16/FP16, Q8, and adaptive Hadamard-32 Q4 MQA KV cache storage
- Exact LRU PrefixCache (ported from loop-engine) snapshotting all 40 hybrid layers + MTP caches
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from .config import KVQuantMode


class GDPCache:
    """Recurrent state cache for one Gated DeltaProduct (GDP) linear-attention layer.

    Stores:
      - ``conv_state``: ``[B, conv_kernel_size - 1, conv_dim]``
      - ``state``: ``[B, Hv, Dv, Dk]`` float32 Householder matrix state
      - ``offset``: logical processed token count
    Supports O(1) shallow ``copy()`` (MLX arrays are immutable) for prefix caching
    and exact speculative rollback via snapshot history.
    """

    def __init__(self) -> None:
        self.conv_state: mx.array | None = None
        self.state: mx.array | None = None
        self.offset: int = 0

    def __getitem__(self, idx: int) -> mx.array | None:
        if idx == 0:
            return self.conv_state
        if idx == 1:
            return self.state
        raise IndexError(idx)

    def __setitem__(self, idx: int, value: mx.array | None) -> None:
        if idx == 0:
            self.conv_state = value
        elif idx == 1:
            self.state = value
        else:
            raise IndexError(idx)

    def advance(self, n: int) -> None:
        self.offset += int(n)

    def copy(self) -> GDPCache:
        out = GDPCache()
        out.conv_state = self.conv_state
        out.state = self.state
        out.offset = self.offset
        return out


class MQACache:
    """Pre-allocated MQA KV + optional DSA indexer key cache with Q8 / adaptive-Q4 KV support.

    Because NemoChonk uses MQA (``n_kv_heads = 1``, ``head_dim = 256``) on only 8 layers,
    even 16K context is tiny:
      - BF16/FP16: 8 layers × 2 × 256 × 2B = 8 KB/tok (~128 MB at 16K)
      - Q8:        ~4.25 KB/tok (~68 MB at 16K)
      - Q4-adapt:  ~2.25 KB/tok (~36 MB at 16K)
    """

    STEP = 512

    def __init__(
        self,
        *,
        kv_quant: KVQuantMode = "bf16",
        has_indexer: bool = False,
        max_tokens: int | None = None,
    ) -> None:
        self.kv_quant: KVQuantMode = kv_quant
        self.has_indexer = has_indexer
        self.max_tokens = max_tokens

        # Unquantized KV buffers [B, 1, cap, D]
        self.keys: mx.array | None = None
        self.values: mx.array | None = None

        # Quantized KV buffers: Q8 (int8, fp16 scales) or Q4-adaptive (uint8, fp16 signed scales)
        self.k_q: mx.array | None = None
        self.k_s: mx.array | None = None
        self.v_q: mx.array | None = None
        self.v_s: mx.array | None = None

        # Indexer keys [B, 1, cap, index_head_dim] (always BF16/FP16 for exact top-2048 scoring)
        self.idx_keys: mx.array | None = None

        self.offset: int = 0
        self.idx_offset: int = 0

    @property
    def is_quantized(self) -> bool:
        return self.kv_quant in ("q8", "q4-adaptive")

    @property
    def capacity(self) -> int:
        if self.is_quantized:
            return 0 if self.k_q is None else int(self.k_q.shape[2])
        return 0 if self.keys is None else int(self.keys.shape[2])

    def _grow_capacity(self, needed: int) -> int:
        cap = ((needed + self.STEP - 1) // self.STEP) * self.STEP
        if self.max_tokens is not None:
            cap = min(cap, max(needed, self.max_tokens))
        return cap

    def update_kv(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        """Append ``k, v`` of shape ``[B, nk, T, D]`` and return live KV (or dequantized on prefill)."""
        B, nk, T, D = k.shape
        prev = self.offset
        need = prev + T
        if self.is_quantized:
            from .kernels.kv_sdpa import quantize_kv_pair

            kq, ks, vq, vs = quantize_kv_pair(k, v, self.kv_quant)
            qD = kq.shape[-1]
            g = ks.shape[-1]
            if self.k_q is None or need > self.k_q.shape[2]:
                cap = self._grow_capacity(need)
                new_kq = mx.zeros((B, nk, cap, qD), dtype=kq.dtype)
                new_vq = mx.zeros((B, nk, cap, qD), dtype=vq.dtype)
                new_ks = mx.zeros((B, nk, cap, g), dtype=ks.dtype)
                new_vs = mx.zeros((B, nk, cap, g), dtype=vs.dtype)
                if self.k_q is not None and prev > 0:
                    new_kq[:, :, :prev, :] = self.k_q[:, :, :prev, :]
                    new_vq[:, :, :prev, :] = self.v_q[:, :, :prev, :]
                    new_ks[:, :, :prev, :] = self.k_s[:, :, :prev, :]
                    new_vs[:, :, :prev, :] = self.v_s[:, :, :prev, :]
                self.k_q, self.v_q = new_kq, new_vq
                self.k_s, self.v_s = new_ks, new_vs
            self.k_q[:, :, prev:need, :] = kq
            self.v_q[:, :, prev:need, :] = vq
            self.k_s[:, :, prev:need, :] = ks
            self.v_s[:, :, prev:need, :] = vs
            self.offset = need
            return self.k_q[:, :, :need, :], self.v_q[:, :, :need, :]

        store_dt = mx.float16 if self.kv_quant == "fp16" else k.dtype
        ks = k.astype(store_dt)
        vs = v.astype(store_dt)
        if self.keys is None or need > self.keys.shape[2]:
            cap = self._grow_capacity(need)
            new_k = mx.zeros((B, nk, cap, D), dtype=store_dt)
            new_v = mx.zeros((B, nk, cap, D), dtype=store_dt)
            if self.keys is not None and prev > 0:
                new_k[:, :, :prev, :] = self.keys[:, :, :prev, :]
                new_v[:, :, :prev, :] = self.values[:, :, :prev, :]
            self.keys, self.values = new_k, new_v
        self.keys[:, :, prev:need, :] = ks
        self.values[:, :, prev:need, :] = vs
        self.offset = need
        return self.keys[:, :, :need, :], self.values[:, :, :need, :]

    def update_indexer(self, idx_k: mx.array) -> mx.array:
        """Append DSA indexer keys ``[B, 1, T, idx_D]`` and return ``[B, 1, kv_len, idx_D]``."""
        B, nk, T, D = idx_k.shape
        prev = self.idx_offset
        need = prev + T
        if self.idx_keys is None or need > self.idx_keys.shape[2]:
            cap = self._grow_capacity(need)
            new_ik = mx.zeros((B, nk, cap, D), dtype=idx_k.dtype)
            if self.idx_keys is not None and prev > 0:
                new_ik[:, :, :prev, :] = self.idx_keys[:, :, :prev, :]
            self.idx_keys = new_ik
        self.idx_keys[:, :, prev:need, :] = idx_k
        self.idx_offset = need
        return self.idx_keys[:, :, :need, :]

    def trim(self, n: int) -> None:
        """Rewind KV and indexer offsets by ``n`` tokens in O(1)."""
        n = int(n)
        if n <= 0:
            return
        self.offset = max(0, self.offset - n)
        if self.has_indexer:
            self.idx_offset = max(0, self.idx_offset - n)

    def copy(self) -> MQACache:
        """Shallow snapshot copy safe for PrefixCache (slices prevent cross-mutation)."""
        out = MQACache(
            kv_quant=self.kv_quant,
            has_indexer=self.has_indexer,
            max_tokens=self.max_tokens,
        )
        out.offset = self.offset
        out.idx_offset = self.idx_offset
        if self.keys is not None and self.offset > 0:
            out.keys = mx.array(self.keys[:, :, : self.offset, :])
            out.values = mx.array(self.values[:, :, : self.offset, :])
        if self.k_q is not None and self.offset > 0:
            out.k_q = mx.array(self.k_q[:, :, : self.offset, :])
            out.v_q = mx.array(self.v_q[:, :, : self.offset, :])
            out.k_s = mx.array(self.k_s[:, :, : self.offset, :])
            out.v_s = mx.array(self.v_s[:, :, : self.offset, :])
        if self.idx_keys is not None and self.idx_offset > 0:
            out.idx_keys = mx.array(self.idx_keys[:, :, : self.idx_offset, :])
        return out


@dataclass
class PrefixEntry:
    tokens: tuple[int, ...]
    cache: list[GDPCache | MQACache]
    last_logits: mx.array | None
    last_hidden: mx.array | None = None
    mtp_cache: list[MQACache] | None = None


class PrefixCache:
    """Exact LRU prefix cache for multi-turn chat and shared system prompts.

    Snapshots both GDP recurrent states and MQA KV/indexer buffers at exact token boundaries.
    """

    def __init__(self, max_slots: int = 8) -> None:
        self.max_slots = max(1, int(max_slots))
        self._entries: OrderedDict[tuple[tuple[Any, ...], tuple[int, ...]], PrefixEntry] = OrderedDict()

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()

    def match(
        self, prompt_ids: list[int], *, namespace: tuple[Any, ...] = ()
    ) -> tuple[int, list[GDPCache | MQACache] | None, mx.array | None, mx.array | None, list[MQACache] | None]:
        """Return ``(matched_len, cache_copy, last_logits, last_hidden, mtp_cache_copy)``."""
        if not prompt_ids or not self._entries:
            return 0, None, None, None, None
        best_key = None
        best_len = 0
        pt = tuple(prompt_ids)
        pt_len = len(pt)
        for key, entry in self._entries.items():
            scope, tokens = key
            klen = len(tokens)
            if (
                scope == namespace
                and klen <= pt_len
                and klen > best_len
                and (entry.last_logits is not None or klen < pt_len)
                and pt[:klen] == tokens
            ):
                best_len = klen
                best_key = key
        if best_key is None:
            return 0, None, None, None, None
        entry = self._entries[best_key]
        self._entries.move_to_end(best_key)
        mtp_copy = [c.copy() for c in entry.mtp_cache] if entry.mtp_cache is not None else None
        return (
            best_len,
            [slot.copy() for slot in entry.cache],
            entry.last_logits,
            entry.last_hidden,
            mtp_copy,
        )

    def put(
        self,
        token_ids: list[int],
        cache: list[GDPCache | MQACache],
        last_logits: mx.array | None,
        *,
        last_hidden: mx.array | None = None,
        mtp_cache: list[MQACache] | None = None,
        namespace: tuple[Any, ...] = (),
    ) -> None:
        if not token_ids or not cache:
            return
        to_eval = [x for x in (last_logits, last_hidden) if x is not None]
        if to_eval:
            mx.eval(*to_eval)
        tokens = tuple(token_ids)
        key = (namespace, tokens)
        self._entries[key] = PrefixEntry(
            tokens=tokens,
            cache=[slot.copy() for slot in cache],
            last_logits=last_logits,
            last_hidden=last_hidden,
            mtp_cache=[c.copy() for c in mtp_cache] if mtp_cache is not None else None,
        )
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_slots:
            self._entries.popitem(last=False)
