"""Colibri-style LFRU expert tiering (C11 tracker + pure-Python fallback) and RAM budget planning.

Each streamed MoE layer owns one GPU slab of ``hot_slots + cold_slots`` expert slots:

* ``[0, hot_slots)``                      pinned hot tier managed by the LFRU tracker
* ``[hot_slots, hot_slots + cold_slots)`` transient staging slots for misses that did not
  clear the promotion hysteresis (rewritten every routing step)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .native_io import get_stream_lib

DEFAULT_DECAY_INTERVAL = 512


class _PyLFRU:
    """Pure-Python mirror of ``mf_lfru_*`` (bit-identical decisions)."""

    def __init__(self, num_experts: int, num_slots: int, decay_interval: int) -> None:
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.decay_interval = decay_interval
        self.since_decay = 0
        self.clock = 1
        self.expert_to_slot = np.full(num_experts, -1, dtype=np.int32)
        self.slot_to_expert = np.full(max(num_slots, 1), -1, dtype=np.int32)
        self.heat = np.zeros(num_experts, dtype=np.uint32)
        self.last = np.zeros(num_experts, dtype=np.uint32)
        self.pin = np.zeros(max(num_slots, 1), dtype=np.uint32)
        self.counters = [0, 0, 0, 0, 0]  # hits, misses, promotions, evictions, decays

    @staticmethod
    def score(heat: int, last: int, clock: int) -> int:
        age = (clock - last) & 0xFFFFFFFF
        return (int(heat) << 8) | (255 - age if age < 255 else 0)

    def decay(self) -> None:
        self.heat >>= 1
        self.counters[4] += 1

    def insert(self, e: int, s: int) -> int:
        old = int(self.expert_to_slot[e])
        if old >= 0:
            self.slot_to_expert[old] = -1
        victim = int(self.slot_to_expert[s])
        if victim >= 0:
            self.expert_to_slot[victim] = -1
        self.slot_to_expert[s] = e
        self.expert_to_slot[e] = s
        return victim

    def access(self, experts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = int(experts.size)
        clk = self.clock
        out_slot = np.full(n, -1, dtype=np.int32)
        out_prom = np.full(n, -1, dtype=np.int32)
        out_evict = np.full(n, -1, dtype=np.int32)
        for i in range(n):
            e = int(experts[i])
            if not 0 <= e < self.num_experts:
                continue
            if self.heat[e] < 0xFFFFFF:
                self.heat[e] += 1
            self.last[e] = clk
            s = int(self.expert_to_slot[e])
            out_slot[i] = s
            if s >= 0:
                self.pin[s] = clk
        for i in range(n):
            e = int(experts[i])
            if not 0 <= e < self.num_experts:
                continue
            if out_slot[i] >= 0:
                self.counters[0] += 1
                continue
            self.counters[1] += 1
            if self.num_slots == 0:
                continue
            best, best_score = -1, None
            for s in range(self.num_slots):
                if self.pin[s] == clk:
                    continue
                r = int(self.slot_to_expert[s])
                if r < 0:
                    best, best_score = s, 0
                    break
                sc = self.score(int(self.heat[r]), int(self.last[r]), clk)
                if best_score is None or sc < best_score:
                    best, best_score = s, sc
            if best < 0:
                continue
            victim = int(self.slot_to_expert[best])
            if victim >= 0:
                assert best_score is not None
                hs = self.score(int(self.heat[e]), int(self.last[e]), clk)
                if not hs > best_score + (best_score >> 2) + (4 << 8):
                    continue
                self.expert_to_slot[victim] = -1
                self.counters[3] += 1
            self.slot_to_expert[best] = e
            self.expert_to_slot[e] = best
            self.pin[best] = clk
            self.counters[2] += 1
            out_prom[i] = best
            out_evict[i] = victim
        self.clock = (clk + 1) & 0xFFFFFFFF or 1
        if self.decay_interval > 0:
            self.since_decay += 1
            if self.since_decay >= self.decay_interval:
                self.since_decay = 0
                self.decay()
        return out_slot, out_prom, out_evict


class LFRUTracker:
    """Thin wrapper over the C11 ``mf_lfru_t`` tracker (falls back to :class:`_PyLFRU`)."""

    def __init__(
        self,
        num_experts: int,
        num_slots: int,
        *,
        decay_interval: int = DEFAULT_DECAY_INTERVAL,
        use_native: bool = True,
    ) -> None:
        self.num_experts = int(num_experts)
        self.num_slots = int(num_slots)
        self._lib = get_stream_lib() if use_native else None
        self._h: int | None = None
        self._py: _PyLFRU | None = None
        if self._lib is not None:
            h = self._lib.mf_lfru_create(self.num_experts, self.num_slots, int(decay_interval))
            if not h:
                raise MemoryError("mf_lfru_create failed")
            self._h = int(h)
        else:
            self._py = _PyLFRU(self.num_experts, self.num_slots, int(decay_interval))

    @property
    def native(self) -> bool:
        return self._h is not None

    def __del__(self) -> None:
        if getattr(self, "_h", None) is not None and self._lib is not None:
            self._lib.mf_lfru_destroy(self._h)
            self._h = None

    def access(self, experts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One routing step over UNIQUE expert ids -> ``(slot, promote_slot, evicted)`` int32 arrays."""
        ex = np.ascontiguousarray(experts, dtype=np.int32)
        if self._py is not None:
            return self._py.access(ex)
        assert self._lib is not None
        n = int(ex.size)
        slot = np.empty(n, dtype=np.int32)
        prom = np.empty(n, dtype=np.int32)
        evict = np.empty(n, dtype=np.int32)
        import ctypes

        p = ctypes.POINTER(ctypes.c_int32)
        self._lib.mf_lfru_access(
            self._h,
            ex.ctypes.data_as(p),
            n,
            slot.ctypes.data_as(p),
            prom.ctypes.data_as(p),
            evict.ctypes.data_as(p),
        )
        return slot, prom, evict

    def slot_of(self, e: int) -> int:
        if self._py is not None:
            return int(self._py.expert_to_slot[e])
        assert self._lib is not None
        return int(self._lib.mf_lfru_slot_of(self._h, int(e)))

    def expert_in(self, s: int) -> int:
        if self._py is not None:
            return int(self._py.slot_to_expert[s]) if 0 <= s < self.num_slots else -1
        assert self._lib is not None
        return int(self._lib.mf_lfru_expert_in(self._h, int(s)))

    def heat(self, e: int) -> int:
        if self._py is not None:
            return int(self._py.heat[e])
        assert self._lib is not None
        return int(self._lib.mf_lfru_heat(self._h, int(e)))

    @property
    def clock(self) -> int:
        if self._py is not None:
            return int(self._py.clock)
        assert self._lib is not None
        return int(self._lib.mf_lfru_clock(self._h))

    def set_state(self, e: int, heat: int, last: int) -> None:
        if self._py is not None:
            self._py.heat[e] = heat
            self._py.last[e] = last
            return
        assert self._lib is not None
        self._lib.mf_lfru_set(self._h, int(e), int(heat), int(last))

    def set_clock(self, clock: int) -> None:
        if self._py is not None:
            self._py.clock = int(clock)
            return
        assert self._lib is not None
        self._lib.mf_lfru_set_clock(self._h, int(clock))

    def insert(self, e: int, s: int) -> int:
        if self._py is not None:
            return self._py.insert(int(e), int(s))
        assert self._lib is not None
        return int(self._lib.mf_lfru_insert(self._h, int(e), int(s)))

    def decay(self) -> None:
        if self._py is not None:
            self._py.decay()
            return
        assert self._lib is not None
        self._lib.mf_lfru_decay(self._h)

    def counters(self) -> dict[str, int]:
        if self._py is not None:
            c = self._py.counters
        else:
            assert self._lib is not None
            import ctypes

            buf = (ctypes.c_uint64 * 5)()
            self._lib.mf_lfru_stats(self._h, buf)
            c = list(buf)
        return {
            "hits": int(c[0]),
            "misses": int(c[1]),
            "promotions": int(c[2]),
            "evictions": int(c[3]),
            "decays": int(c[4]),
        }

    def resident_experts(self) -> np.ndarray:
        return np.array([self.expert_in(s) for s in range(self.num_slots)], dtype=np.int32)


@dataclass
class ResolvePlan:
    """Slot assignment for one routing step (aligned with the unique expert list)."""

    experts: np.ndarray  # [U] unique expert ids
    slots: np.ndarray  # [U] slab slot for each expert (hot or cold staging)
    hot_loads: list[tuple[int, int]]  # (expert, hot slot) promotions to read from NVMe
    cold: np.ndarray  # [M] experts that need a transient staging slot (not promoted)
    hits: int
    promotions: int
    evictions: int


class LFRUExpertCache:
    """Per-layer LFRU hot tier + transient cold staging slot allocator."""

    def __init__(
        self,
        num_experts: int,
        hot_slots: int,
        cold_slots: int,
        *,
        decay_interval: int = DEFAULT_DECAY_INTERVAL,
        use_native: bool = True,
    ) -> None:
        if hot_slots < 0 or cold_slots < 1:
            raise ValueError("hot_slots must be >= 0 and cold_slots >= 1")
        self.num_experts = int(num_experts)
        self.hot_slots = int(min(hot_slots, num_experts))
        self.cold_slots = int(cold_slots)
        self.tracker = LFRUTracker(
            self.num_experts, self.hot_slots, decay_interval=decay_interval, use_native=use_native
        )

    @property
    def total_slots(self) -> int:
        return self.hot_slots + self.cold_slots

    def lookup(self, expert: int) -> int:
        """O(1) ``expert_to_slot`` lookup (-1 if not in the hot tier)."""
        return self.tracker.slot_of(expert)

    def resolve(self, experts: np.ndarray) -> ResolvePlan:
        """Register one routing step; misses that do not promote are left for cold staging."""
        ex = np.ascontiguousarray(experts, dtype=np.int32)
        slot, prom, evict = self.tracker.access(ex)
        hit_mask = slot >= 0
        prom_mask = prom >= 0
        slots = np.where(hit_mask, slot, np.where(prom_mask, prom, -1)).astype(np.int32)
        hot_loads = [(int(e), int(s)) for e, s in zip(ex[prom_mask].tolist(), prom[prom_mask].tolist(), strict=True)]
        cold = ex[(~hit_mask) & (~prom_mask)]
        return ResolvePlan(
            experts=ex,
            slots=slots,
            hot_loads=hot_loads,
            cold=cold,
            hits=int(hit_mask.sum()),
            promotions=int(prom_mask.sum()),
            evictions=int((evict >= 0).sum()),
        )


# ---------------------------------------------------------------------------
# RAM budget planning
# ---------------------------------------------------------------------------


@dataclass
class RamBudgetPlan:
    ram_budget_gib: float
    usable_gib: float
    os_reserve_gib: float
    resident_gib: float
    kv_headroom_gib: float
    runtime_overhead_gib: float
    cold_slots_per_layer: int
    cold_staging_gib: float
    expert_pool_gib: float
    hot_slots_per_layer: int
    num_experts: int
    n_moe_layers: int
    expert_record_bytes: int
    hot_fraction: float
    fully_resident: bool
    fits: bool
    resident_breakdown_gib: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def describe(self) -> str:
        return (
            f"budget {self.ram_budget_gib:.1f} GiB -> usable {self.usable_gib:.2f} GiB | "
            f"resident {self.resident_gib:.2f} GiB + KV {self.kv_headroom_gib:.2f} + "
            f"runtime {self.runtime_overhead_gib:.2f} + cold staging {self.cold_staging_gib:.2f} GiB "
            f"({self.cold_slots_per_layer}/layer) | hot {self.hot_slots_per_layer}/{self.num_experts} "
            f"experts/layer x {self.n_moe_layers} layers = {self.expert_pool_gib:.2f} GiB "
            f"({100 * self.hot_fraction:.1f}%)"
        )


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        tc = config.get("text_config", config)
        return tc.get(key, config.get(key, default))
    tc = getattr(config, "text_config", config)
    return getattr(tc, key, default)


def _quant_dict(config: Any) -> dict[str, Any] | None:
    if isinstance(config, dict):
        return config.get("quantization") or config.get("quantization_config")
    return getattr(config, "quantization", None)


def expert_record_bytes_for(config: Any, *, page_size: int = 4096) -> int:
    """Packed record size (bytes) for one routed expert given the checkpoint quantization."""
    quant = _quant_dict(config) or {}
    spec = {k: quant[k] for k in ("group_size", "bits", "mode") if k in quant}
    mode = str(spec.get("mode", "affine"))
    bits = int(spec.get("bits", 2))
    gs = int(spec.get("group_size", 64 if mode == "affine" else 32))
    d_in = int(_cfg_get(config, "moe_latent_size", 768))
    d_h = int(_cfg_get(config, "moe_intermediate_size", 4096))
    sc_bytes = 2 if mode == "affine" else 1

    def proj(out_d: int, in_d: int) -> int:
        w = out_d * in_d * bits // 8
        s = out_d * (in_d // gs) * sc_bytes
        b = s if mode == "affine" else 0
        return w + s + b

    payload = proj(d_h, d_in) + proj(d_in, d_h)
    return (payload + page_size - 1) // page_size * page_size


def estimate_resident_bytes(config: Any) -> dict[str, int]:
    """Estimate every non-routed-expert text weight (dense, GDP, MQA, lm_head, MTP) in bytes.

    Builds the NemoChonk module tree lazily (no weights are materialized) and prices each
    parameter with the checkpoint quantization map: per-path specs for dense / MTP modules,
    bf16 for unquantized tensors. Main-trunk ``switch_mlp`` experts are excluded (streamed).
    """
    from mlx.utils import tree_flatten

    from ..config import ModelConfig, TextConfig
    from ..models.nemochonk import NemoChonkModel

    if isinstance(config, dict):
        mc = ModelConfig.from_dict(config)
    elif isinstance(config, TextConfig):
        mc = None
    else:
        mc = config
    tc = mc.text_config if mc is not None else config
    quant = (mc.quantization if mc is not None else None) or {}
    per_path: dict[str, dict[str, Any]] = {}
    for k, v in quant.items():
        if isinstance(v, dict):
            nk = k[len("language_model.") :] if k.startswith("language_model.") else k
            per_path[nk] = v
    default = {k: quant[k] for k in ("group_size", "bits", "mode") if k in quant}

    model = NemoChonkModel(tc)
    model.attach_mtp()
    out: dict[str, int] = {"embed": 0, "lm_head": 0, "gdp": 0, "mqa": 0, "moe_dense": 0, "dense_ffn": 0, "mtp": 0, "other": 0}
    for path, arr in tree_flatten(model.parameters()):
        is_main_switch = path.startswith("model.layers.") and ".switch_mlp." in path
        if is_main_switch:
            continue
        mod_path, _, leaf = path.rpartition(".")
        spec = per_path.get(mod_path)
        if spec is None and ".switch_mlp." in path:
            spec = default or None
        if leaf == "weight" and spec is not None and arr.ndim >= 2:
            bits = int(spec.get("bits", 8))
            gs = int(spec.get("group_size", 64))
            mode = str(spec.get("mode", "affine"))
            numel = int(np.prod(arr.shape))
            groups = numel // gs
            nb = numel * bits // 8 + groups * (2 if mode == "affine" else 1) * (2 if mode == "affine" else 1)
        else:
            nb = int(np.prod(arr.shape)) * 2 if arr.dtype.size <= 2 else int(arr.nbytes)
        if path.startswith("mtp."):
            key = "mtp"
        elif path.startswith("model.embed_tokens"):
            key = "embed"
        elif path.startswith("lm_head"):
            key = "lm_head"
        elif ".self_attn." in path:
            layer_i = int(path.split(".")[2])
            key = "gdp" if tc.layer_types[layer_i] == "linear_attention" else "mqa"
        elif ".mlp." in path:
            layer_i = int(path.split(".")[2])
            key = "moe_dense" if tc.ffn_layer_types[layer_i] == "moe" else "dense_ffn"
        else:
            key = "other"
        out[key] += nb
    out["total"] = sum(v for k, v in out.items() if k != "total")
    return out


def resident_bytes_from_checkpoint(model_dir: str | Path, streamed_layers: set[int] | None = None) -> dict[str, int]:
    """Exact resident bytes from safetensors headers (text-only, excluding streamed switch_mlp)."""
    from .packed_experts import _SWITCH_RE, read_local_safetensors_header

    model_dir = Path(model_dir)
    total = 0
    experts = 0
    vision = 0
    for shard in sorted(model_dir.glob("*.safetensors")):
        for key, meta in read_local_safetensors_header(shard).items():
            if key.startswith(("vision_tower.", "multi_modal_projector.")):
                vision += meta["nbytes"]
                continue
            m = _SWITCH_RE.match(key)
            if m is not None and (streamed_layers is None or int(m.group(1)) in streamed_layers):
                experts += meta["nbytes"]
                continue
            total += meta["nbytes"]
    return {"total": total, "streamed_experts": experts, "vision_skipped": vision}


def plan_ram_budget(
    ram_budget_gb: float,
    config: Any,
    expert_record_bytes: int | None = None,
    n_moe_layers: int | None = None,
    *,
    resident_bytes: int | None = None,
    num_experts: int | None = None,
    top_k: int | None = None,
    cold_slots: int | None = None,
    kv_headroom_gb: float = 1.0,
    runtime_overhead_gb: float = 0.5,
    os_reserve_gb: float | None = None,
) -> RamBudgetPlan:
    """Compute ``hot_slots_per_layer`` for a unified-memory budget (GiB).

    ``usable = ram_budget - os_reserve`` (default reserve ``max(2, 22%)`` mirrors macOS's
    recommended GPU working set: 37.4 GiB on a 48 GB M4 Pro). From ``usable`` we reserve the
    resident non-expert weights (dense / GDP / MQA / lm_head / MTP), KV + prefix-cache headroom,
    runtime/allocator overhead, and ``cold_slots`` transient staging slots per layer; the rest is
    split evenly into pinned hot expert slots.
    """
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text(encoding="utf-8"))
    gib = float(2**30)
    E = int(num_experts or _cfg_get(config, "n_routed_experts", 512))
    K = int(top_k or _cfg_get(config, "num_experts_per_tok", 10))
    if n_moe_layers is None:
        ffn = _cfg_get(config, "ffn_layer_types", None)
        if not ffn:
            from ..config import parse_hybrid_layer_pattern

            _, ffn = parse_hybrid_layer_pattern(str(_cfg_get(config, "hybrid_layer_pattern")))
        n_moe_layers = sum(1 for f in ffn if f == "moe")
    L = int(n_moe_layers)
    rec = int(expert_record_bytes or expert_record_bytes_for(config))
    breakdown: dict[str, int]
    if resident_bytes is None:
        breakdown = estimate_resident_bytes(config)
        resident = int(breakdown["total"])
    else:
        resident = int(resident_bytes)
        breakdown = {"total": resident}
    cold = int(cold_slots if cold_slots is not None else K)
    reserve = float(os_reserve_gb) if os_reserve_gb is not None else max(2.0, 0.22 * float(ram_budget_gb))
    usable = float(ram_budget_gb) - reserve
    fixed = resident + (kv_headroom_gb + runtime_overhead_gb) * gib
    full_expert_bytes = L * E * rec
    if usable * gib >= fixed + full_expert_bytes:
        hot = E
        cold_used = 0
    else:
        cold_used = cold
        avail = usable * gib - fixed - L * cold_used * rec
        hot = int(max(0, math.floor(avail / (L * rec)))) if L else 0
        hot = min(hot, E)
    return RamBudgetPlan(
        ram_budget_gib=float(ram_budget_gb),
        usable_gib=round(usable, 3),
        os_reserve_gib=round(reserve, 3),
        resident_gib=round(resident / gib, 3),
        kv_headroom_gib=float(kv_headroom_gb),
        runtime_overhead_gib=float(runtime_overhead_gb),
        cold_slots_per_layer=cold_used,
        cold_staging_gib=round(L * cold_used * rec / gib, 3),
        expert_pool_gib=round(L * hot * rec / gib, 3),
        hot_slots_per_layer=hot,
        num_experts=E,
        n_moe_layers=L,
        expert_record_bytes=rec,
        hot_fraction=round(hot / E, 4) if E else 0.0,
        fully_resident=hot >= E,
        fits=(usable * gib - fixed - L * (hot + cold_used) * rec) >= 0 and (hot >= K or hot >= E or hot >= 0),
        resident_breakdown_gib={k: round(v / gib, 3) for k, v in breakdown.items()},
    )
