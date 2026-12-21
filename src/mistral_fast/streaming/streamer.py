"""Hybrid NVMe expert streaming MoE block (TurboFieldfare direct I/O + Colibri LFRU tiering).

:class:`StreamingSwitchClampedReLU2MLP` is a drop-in replacement for
:class:`~mistral_fast.models.moe.SwitchClampedReLU2MLP`. Each streamed layer owns ONE
preallocated GPU slab per expert tensor (``w1.weight/scales/[biases]``,
``w2.weight/scales/[biases]``) with ``hot_slots + cold_slots`` expert rows:

* ``[0, hot_slots)``                 LFRU-managed pinned hot tier
* ``[hot_slots, hot_slots + cold)``  transient staging rows for misses that did not clear the
                                    25% + 4-frequency promotion hysteresis

Per routing step the active ``indices`` are resolved through :class:`LFRUExpertCache`; only the
cold misses (and promotions) are fetched with batched ``F_RDADVISE`` + parallel ``preadv``
straight into the unified-memory slab rows, ``indices`` are remapped to slab rows, and the very
same fused ``affine2`` / ``gather_qmm`` kernels as resident execution run on the slab, so the
output is bit-identical to the fully resident layer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import QuantizedSwitchLinear
import numpy as np

from ..models.moe import MistralLatentMoE, SwitchClampedReLU2MLP
from .lfru_cache import DEFAULT_DECAY_INTERVAL, LFRUExpertCache, plan_ram_budget
from .native_io import StreamFile
from .packed_experts import PackedLayer, load_manifest

_SEG_TARGETS = {
    "w1.weight": ("w1", "weight"),
    "w1.scales": ("w1", "scales"),
    "w1.biases": ("w1", "biases"),
    "w2.weight": ("w2", "weight"),
    "w2.scales": ("w2", "scales"),
    "w2.biases": ("w2", "biases"),
}


@dataclass
class StreamingStats:
    """Live counters for one streamed MoE layer (unique-expert granularity)."""

    layer_idx: int = -1
    hot_slots: int = 0
    cold_slots: int = 0
    total_experts: int = 0
    record_bytes: int = 0
    steps: int = 0
    hits: int = 0
    misses: int = 0
    promotions: int = 0
    evictions: int = 0
    cold_loads: int = 0
    nvme_bytes_read: int = 0
    io_ms: float = 0.0
    resolve_ms: float = 0.0

    @property
    def hit_rate(self) -> float:
        n = self.hits + self.misses
        return self.hits / n if n else 0.0

    def reset(self) -> None:
        for k in ("steps", "hits", "misses", "promotions", "evictions", "cold_loads", "nvme_bytes_read"):
            setattr(self, k, 0)
        self.io_ms = 0.0
        self.resolve_ms = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["hit_rate"] = round(self.hit_rate, 6)
        d["nvme_mb_read"] = round(self.nvme_bytes_read / 1e6, 3)
        d["io_ms"] = round(self.io_ms, 3)
        d["resolve_ms"] = round(self.resolve_ms, 3)
        return d


def _buffer_ptr(arr: mx.array) -> int:
    """Raw unified-memory address of an evaluated, contiguous MLX array (any dtype incl. bf16)."""
    return ctypes.addressof(ctypes.c_char.from_buffer(memoryview(arr)))


class StreamingSwitchClampedReLU2MLP(SwitchClampedReLU2MLP):
    """NVMe-streamed ``switch_mlp`` with a GPU hot tier + cold staging slab (bit-exact)."""

    streaming = True
    requires_host_sync = True

    def __init__(
        self,
        layout: PackedLayer,
        pack_file: str | Path,
        *,
        clamp_scale: float,
        hot_slots: int,
        cold_slots: int,
        use_nocache: bool = True,
        io_threads: int = 4,
        rdadvise: bool = True,
        decay_interval: int = DEFAULT_DECAY_INTERVAL,
        use_native_lfru: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        self.clamp_scale = clamp_scale
        self._bp_w1 = None
        self._bp_full_m = 10
        self.layout = layout
        self.num_experts = int(layout.num_experts)
        self.hot_slots = int(max(0, min(hot_slots, self.num_experts)))
        self.cold_slots = int(max(1, cold_slots))
        self.io_threads = int(max(1, io_threads))
        self.use_rdadvise = bool(rdadvise)
        n_slots = self.hot_slots + self.cold_slots

        mode = layout.mode
        self.w1 = QuantizedSwitchLinear(
            layout.input_dims, layout.hidden_dims, n_slots, bias=False,
            group_size=layout.group_size, bits=layout.bits, mode=mode,
        )
        self.w2 = QuantizedSwitchLinear(
            layout.hidden_dims, layout.input_dims, n_slots, bias=False,
            group_size=layout.group_size, bits=layout.bits, mode=mode,
        )
        for proj in (self.w1, self.w2):
            if "biases" in proj:
                del proj["biases"]
        slabs = []
        for seg in layout.segments:
            mod_name, attr = _SEG_TARGETS[seg.name]
            arr = mx.zeros((n_slots, *seg.shape), dtype=getattr(mx, seg.dtype))
            setattr(getattr(self, mod_name), attr, arr)
            slabs.append(arr)
        mx.eval(slabs)
        self._seg_names = tuple(s.name for s in layout.segments)
        self._seg_nbytes = np.array([s.nbytes for s in layout.segments], dtype=np.int64)
        if int(self._seg_nbytes.sum()) != layout.payload_bytes:
            raise ValueError(f"layer {layout.layer_idx}: segment sizes do not sum to payload")

        self.pack_path = str(pack_file)
        self._file = StreamFile(self.pack_path, use_nocache=use_nocache)
        self.cache = LFRUExpertCache(
            self.num_experts, self.hot_slots, self.cold_slots,
            decay_interval=decay_interval, use_native=use_native_lfru,
        )
        # numpy mirror of the tracker's expert->hot-slot map (changes only on promotions)
        self._e2s = np.full(self.num_experts, -1, dtype=np.int32)
        self._s2e = np.full(max(self.hot_slots, 1), -1, dtype=np.int32)
        self._pending: mx.array | None = None
        self.stats = StreamingStats(
            layer_idx=layout.layer_idx,
            hot_slots=self.hot_slots,
            cold_slots=self.cold_slots,
            total_experts=self.num_experts,
            record_bytes=layout.record_bytes,
        )
        self.eval()  # inference module: the fused decode kernels are gated on ``not training``

    # -- resident-layer API compatibility ---------------------------------------------------

    def enable_mxfp4_bitplane(self, full_m: int) -> bool:
        # bit-plane split caches are derived from a static weight tensor; the slab is dynamic.
        return False

    def close(self) -> None:
        self._file.close()

    # -- I/O ---------------------------------------------------------------------------------

    def _seg_bases(self) -> np.ndarray:
        out = np.empty(len(self._seg_names), dtype=np.uint64)
        for i, name in enumerate(self._seg_names):
            mod_name, attr = _SEG_TARGETS[name]
            out[i] = _buffer_ptr(getattr(self, mod_name)[attr])
        return out

    def _fence(self) -> None:
        """Ensure no queued GPU work still reads the slab rows we are about to overwrite."""
        if self._pending is not None:
            mx.eval(self._pending)
            self._pending = None

    def load_experts(self, experts: np.ndarray, slots: np.ndarray) -> int:
        """Read ``experts`` records from NVMe into slab rows ``slots`` (one ``preadv`` each)."""
        experts = np.ascontiguousarray(experts, dtype=np.int64)
        if experts.size == 0:
            return 0
        slots = np.ascontiguousarray(slots, dtype=np.int64)
        self._fence()
        t0 = time.perf_counter()
        offs = experts * int(self.layout.record_bytes)
        if self.use_rdadvise:
            self._file.rdadvise(offs, np.full(offs.shape, self.layout.payload_bytes, dtype=np.int64))
        bases = self._seg_bases()
        ptrs = bases[None, :] + (slots[:, None].astype(np.uint64) * self._seg_nbytes[None, :].astype(np.uint64))
        n = self._file.preadv_batch(offs, ptrs, self._seg_nbytes, num_threads=self.io_threads)
        self.stats.io_ms += (time.perf_counter() - t0) * 1e3
        self.stats.nvme_bytes_read += int(n)
        return int(n)

    def warm(self, experts: np.ndarray | list[int]) -> int:
        """Pin ``experts`` into the hot tier ahead of time (e.g. from a routing-heat profile)."""
        ex = [int(e) for e in experts][: self.hot_slots]
        if not ex:
            return 0
        slots = np.arange(len(ex), dtype=np.int64)
        for e, s in zip(ex, slots.tolist(), strict=True):
            old = int(self._s2e[s])
            if old >= 0:
                self._e2s[old] = -1
            self.cache.tracker.insert(e, s)
            self._e2s[e] = s
            self._s2e[s] = e
        return self.load_experts(np.array(ex), slots)

    # -- routing step ------------------------------------------------------------------------

    def _next_chunk_end(self, flat_idx: np.ndarray, start: int) -> int:
        """Largest ``end`` so tokens ``[start, end)`` need <= ``cold_slots`` non-hot unique experts.

        Evaluated against the CURRENT hot map, right before the chunk is resolved: promotions
        inside the chunk only turn misses into hot rows, and hot rows touched in this step are
        pinned, so the cold-staging need can only shrink.
        """
        n_tok = flat_idx.shape[0]
        if start == 0:
            uniq = np.unique(flat_idx)
            if int((self._e2s[uniq] < 0).sum()) <= self.cold_slots:
                return n_tok
        need: set[int] = set()
        for t in range(start, n_tok):
            merged = need | {int(e) for e in flat_idx[t] if self._e2s[int(e)] < 0}
            if t > start and len(merged) > self.cold_slots:
                return t
            need = merged
        return n_tok

    def _resolve(self, chunk_idx: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        uniq = np.unique(chunk_idx).astype(np.int32)
        plan = self.cache.resolve(uniq)
        for e, s in plan.hot_loads:
            old = int(self._s2e[s])
            if old >= 0:
                self._e2s[old] = -1
            self._e2s[e] = s
            self._s2e[s] = e
        n_cold = int(plan.cold.size)
        if n_cold > self.cold_slots:  # pragma: no cover - guarded by _next_chunk_end
            raise RuntimeError(f"{n_cold} cold misses exceed {self.cold_slots} staging slots")
        lut = np.full(self.num_experts, -1, dtype=np.int32)
        lut[plan.experts] = plan.slots
        cold_slots = self.hot_slots + np.arange(n_cold, dtype=np.int32)
        lut[plan.cold] = cold_slots
        st = self.stats
        st.steps += 1
        st.hits += plan.hits
        st.misses += int(uniq.size) - plan.hits
        st.promotions += plan.promotions
        st.evictions += plan.evictions
        st.cold_loads += n_cold
        st.resolve_ms += (time.perf_counter() - t0) * 1e3
        load_e = [e for e, _ in plan.hot_loads] + plan.cold.tolist()
        load_s = [s for _, s in plan.hot_loads] + cold_slots.tolist()
        if load_e:
            self.load_experts(np.array(load_e), np.array(load_s))
        return lut[chunk_idx]

    def __call__(self, x: mx.array, indices: mx.array, scores: mx.array) -> mx.array:
        lead = indices.shape[:-1]
        top_k = indices.shape[-1]
        mx.eval(indices)
        idx_np = np.array(indices, copy=True).reshape(-1, top_k)
        if idx_np.size and (int(idx_np.min()) < 0 or int(idx_np.max()) >= self.num_experts):
            raise IndexError("expert index out of range")
        n_tok = idx_np.shape[0]
        # kernel choice is made for the FULL step so token chunking can never change it
        path = self.select_path(n_tok, top_k, x.shape[-1])
        do_sort = indices.size >= 64
        end = self._next_chunk_end(idx_np, 0)
        if end == n_tok:
            slot_idx = mx.array(self._resolve(idx_np).reshape(indices.shape), dtype=indices.dtype)
            out = self.run_path(path, x, slot_idx, scores, do_sort=do_sort)
            self._pending = out
            return out
        # Too many distinct cold experts for the staging rows: run token chunks sequentially
        # with the full step's kernel (every kernel is token-independent).
        xf = x.reshape(1, -1, x.shape[-1])
        sf = scores.reshape(1, -1, top_k)
        outs = []
        start = 0
        while start < n_tok:
            if start > 0:
                end = self._next_chunk_end(idx_np, start)
            slot_idx = mx.array(self._resolve(idx_np[start:end])[None], dtype=indices.dtype)
            y = self.run_path(path, xf[:, start:end], slot_idx, sf[:, start:end], do_sort=do_sort)
            mx.eval(y)  # staging rows are rewritten by the next chunk
            outs.append(y)
            start = end
        self._pending = None
        out = mx.concatenate(outs, axis=1)
        return out.reshape(*lead, out.shape[-1])


# ---------------------------------------------------------------------------
# Model-level helpers
# ---------------------------------------------------------------------------


class StreamingPlaceholder(nn.Module):
    """Parameter-free stand-in for a streamed ``switch_mlp`` during checkpoint loading."""

    streaming = True

    def __call__(self, *args: Any, **kwargs: Any) -> mx.array:  # pragma: no cover
        raise RuntimeError("streamed switch_mlp not attached yet (call attach_streaming_experts)")


@dataclass(frozen=True)
class StreamingAttachInfo:
    packed_dir: str
    layers: tuple[int, ...]
    hot_slots: int
    cold_slots: int
    total_experts: int
    record_bytes: int
    slab_gib: float
    plan: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layers"] = list(self.layers)
        return d


def _moe_layers(model: nn.Module) -> list[tuple[int, MistralLatentMoE, Any]]:
    out = []
    for i, layer in enumerate(model.layers):
        mlp = getattr(layer, "mlp", None)
        if isinstance(mlp, MistralLatentMoE):
            out.append((i, mlp, layer))
    return out


def _resident_bytes(model: nn.Module, streamed: set[int]) -> int:
    total = 0
    for path, arr in tree_flatten(model.parameters()):
        parts = path.split(".")
        if (
            len(parts) > 4
            and parts[0] == "model"
            and parts[1] == "layers"
            and int(parts[2]) in streamed
            and parts[4] == "switch_mlp"
        ):
            continue
        total += int(arr.nbytes)
    return total


def attach_streaming_experts(
    model: nn.Module,
    packed_dir: str | Path,
    *,
    ram_budget_gb: float | None = None,
    hot_slots: int | None = None,
    cold_slots: int | None = None,
    use_nocache: bool = True,
    io_threads: int = 4,
    layers: list[int] | None = None,
    rdadvise: bool = True,
    use_native_lfru: bool = True,
) -> StreamingAttachInfo:
    """Replace every packed MoE layer's ``switch_mlp`` with :class:`StreamingSwitchClampedReLU2MLP`.

    ``hot_slots`` wins over ``ram_budget_gb``; with neither, the budget defaults to the device's
    unified memory size. Streamed decoder layers are excluded from ``mx.compile`` (host routing
    sync) and every stale compiled graph is dropped.
    """
    packed_dir = Path(packed_dir)
    manifest = load_manifest(packed_dir)
    moe = _moe_layers(model)
    wanted = set(manifest.layers) if layers is None else {int(x) for x in layers}
    targets = [(i, mlp, layer) for i, mlp, layer in moe if i in wanted and i in manifest.layers]
    if not targets:
        raise ValueError(f"No MoE layers of the model are packed in {packed_dir}")
    first = manifest.layers[targets[0][0]]
    num_experts = first.num_experts
    top_k = int(targets[0][1].top_k)
    rec = max(manifest.layers[i].record_bytes for i, _, _ in targets)
    plan_dict: dict[str, Any] | None = None
    if hot_slots is None:
        budget = ram_budget_gb
        if budget is None:
            budget = float(mx.device_info().get("memory_size", 16 * 2**30)) / 2**30
        plan = plan_ram_budget(
            float(budget),
            model.config,
            expert_record_bytes=rec,
            n_moe_layers=len(targets),
            resident_bytes=_resident_bytes(model, {i for i, _, _ in targets}),
            num_experts=num_experts,
            top_k=top_k,
            cold_slots=cold_slots,
        )
        plan_dict = plan.to_dict()
        hot = int(plan.hot_slots_per_layer)
        cold = int(cold_slots if cold_slots is not None else (plan.cold_slots_per_layer or 1))
    else:
        hot = int(hot_slots)
        cold = int(cold_slots if cold_slots is not None else max(1, top_k))
    hot = max(0, min(hot, num_experts))
    if hot >= num_experts:
        cold = max(1, cold if cold_slots is not None else 1)
    for i, mlp, layer in targets:
        lay = manifest.layers[i]
        old = mlp.switch_mlp
        if isinstance(old, StreamingSwitchClampedReLU2MLP):
            old.close()
        mlp.switch_mlp = StreamingSwitchClampedReLU2MLP(
            lay,
            packed_dir / lay.file,
            clamp_scale=float(getattr(old, "clamp_scale", model.config.activation_tanh_clamp_scale)),
            hot_slots=hot,
            cold_slots=cold,
            use_nocache=use_nocache,
            io_threads=io_threads,
            rdadvise=rdadvise,
            use_native_lfru=use_native_lfru,
        )
        layer.allow_compile = False
        if hasattr(layer, "clear_compiled"):
            layer.clear_compiled()
    mx.clear_cache()
    return StreamingAttachInfo(
        packed_dir=str(packed_dir),
        layers=tuple(i for i, _, _ in targets),
        hot_slots=hot,
        cold_slots=cold,
        total_experts=num_experts,
        record_bytes=rec,
        slab_gib=round(len(targets) * (hot + cold) * rec / 2**30, 3),
        plan=plan_dict,
    )


def streaming_modules(model: nn.Module) -> list[StreamingSwitchClampedReLU2MLP]:
    return [
        mlp.switch_mlp
        for _, mlp, _ in _moe_layers(model)
        if isinstance(mlp.switch_mlp, StreamingSwitchClampedReLU2MLP)
    ]


def collect_streaming_stats(model: nn.Module, *, per_layer: bool = False) -> dict[str, Any] | None:
    """Aggregate live streaming telemetry across layers (``None`` when nothing is streamed)."""
    mods = streaming_modules(model)
    if not mods:
        return None
    hits = sum(m.stats.hits for m in mods)
    misses = sum(m.stats.misses for m in mods)
    nbytes = sum(m.stats.nvme_bytes_read for m in mods)
    out: dict[str, Any] = {
        "enabled": True,
        "layers": len(mods),
        "hot_slots": mods[0].hot_slots,
        "cold_slots": mods[0].cold_slots,
        "total_experts": mods[0].num_experts,
        "hits": hits,
        "misses": misses,
        "hit_rate": round(hits / (hits + misses), 6) if hits + misses else 0.0,
        "promotions": sum(m.stats.promotions for m in mods),
        "evictions": sum(m.stats.evictions for m in mods),
        "cold_loads": sum(m.stats.cold_loads for m in mods),
        "nvme_bytes_read": nbytes,
        "nvme_mb_read": round(nbytes / 1e6, 3),
        "io_ms": round(sum(m.stats.io_ms for m in mods), 3),
        "resolve_ms": round(sum(m.stats.resolve_ms for m in mods), 3),
    }
    if per_layer:
        out["per_layer"] = [m.stats.to_dict() for m in mods]
    return out


def reset_streaming_stats(model: nn.Module) -> None:
    for m in streaming_modules(model):
        m.stats.reset()
