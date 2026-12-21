"""Real-checkpoint NVMe expert streaming benchmark + bit-exact parity check (Option 2).

1. Packs a few real MoE layers (default 3,4) of a local oQ2e/oQ4e checkpoint into ``--out``.
2. Runs ONLY the trunk prefix (embed + layers 0..max(layers)) on real tokenized text to capture
   genuine router traces ``(routed_in, indices, scores)`` for those layers.
3. Raw NVMe microbench: page cache evicted (``msync(MS_INVALIDATE)``), then ``F_RDADVISE`` +
   parallel ``preadv`` of top-k expert records at several thread counts.
4. Replays the traces token-by-token (decode, T=1) and as T=4 verify blocks through
   :class:`StreamingSwitchClampedReLU2MLP` for several ``hot_slots`` values, asserting a 0.0 max
   diff against the resident tensors and reporting cold (empty tier, text A) vs warm (text B)
   hit rates, NVMe MB/token and I/O latency.

Run under the GPU lock::

    lockf -k ~/.cache/mistral-fast/gpu.lock .venv/bin/python benchmarks/bench_streaming.py
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mistral_fast.config import ModelConfig
from mistral_fast.models.loader import _strip_lang_prefix, quantize_model_for_weights
from mistral_fast.models.moe import MistralLatentMoE
from mistral_fast.models.nemochonk import NemoChonkModel
from mistral_fast.models.tokenizer import load_tokenizer
from mistral_fast.streaming import StreamFile, StreamingSwitchClampedReLU2MLP, pack_model_experts

TEXT_A = (
    "The history of computing spans centuries, from mechanical calculators built by Pascal and "
    "Leibniz to Babbage's analytical engine, Lovelace's notes on programming, Turing's abstract "
    "machines, and the vacuum-tube giants of the 1940s. Transistors replaced tubes, integrated "
    "circuits replaced discrete transistors, and microprocessors put an entire CPU on one chip. "
) * 6
TEXT_B = (
    "def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n"
    "    left = merge_sort(xs[:mid])\n    right = merge_sort(xs[mid:])\n    out = []\n"
    "    while left and right:\n        out.append(left.pop(0) if left[0] <= right[0] else right.pop(0))\n"
    "    return out + left + right\n# Explain the complexity of this function in detail.\n"
    "Bonjour! Pouvez-vous m'expliquer la photosynthèse et le cycle de Calvin en termes simples ?\n"
) * 4


# ---------------------------------------------------------------------------
# page-cache eviction (no sudo): mmap + msync(MS_INVALIDATE)
# ---------------------------------------------------------------------------


def evict_page_cache(path: str | Path) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int64]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    size = os.path.getsize(path)
    fd = os.open(str(path), os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        if addr in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "mmap failed")
        libc.msync(addr, size, 2)  # MS_INVALIDATE
        libc.munmap(addr, size)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# trunk prefix: capture real routing traces
# ---------------------------------------------------------------------------


class _Recorder(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self._rec: list[Any] = []

    def __call__(self, x: mx.array, indices: mx.array, scores: mx.array) -> mx.array:
        self._rec.append((x, indices, scores))
        return self.inner(x, indices, scores)


def build_prefix(model_dir: Path, layers: list[int]) -> tuple[NemoChonkModel, dict[int, nn.Module]]:
    raw_cfg = json.loads((model_dir / "config.json").read_text())
    cfg = ModelConfig.from_dict(raw_cfg)
    model = NemoChonkModel(cfg.text_config)
    n_keep = max(layers) + 1
    model.model.layers = model.model.layers[:n_keep]
    wanted_prefix = tuple(f"model.layers.{i}." for i in range(n_keep)) + ("model.embed_tokens.",)
    weights: dict[str, mx.array] = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        raw = mx.load(str(shard))
        for k, v in raw.items():
            nk = _strip_lang_prefix(k)
            if nk.startswith(wanted_prefix) and not k.endswith((".qscale_weight", ".qscale_act")):
                weights[nk] = v
        del raw
    quantize_model_for_weights(model, weights, cfg.quantization)
    model.load_weights(list(weights.items()), strict=False)
    mx.eval([v for k, v in model.parameters().items() if k == "model"])
    model.eval()
    resident: dict[int, nn.Module] = {}
    for i in layers:
        mlp = model.layers[i].mlp
        assert isinstance(mlp, MistralLatentMoE)
        resident[i] = mlp.switch_mlp
    return model, resident


def capture_traces(model: NemoChonkModel, ids: list[int], layers: list[int]) -> dict[int, list[tuple]]:
    recs = {}
    for i in layers:
        mlp = model.layers[i].mlp
        recs[i] = _Recorder(mlp.switch_mlp)
        mlp.switch_mlp = recs[i]
    inp = mx.array([ids])
    _ = model.model(inp, cache=[None] * 64, compile_gdp=False)
    out: dict[int, list[tuple]] = {}
    for i in layers:
        (x, idx, sc) = recs[i]._rec[0]
        mx.eval(x, idx, sc)
        out[i] = [(x[:, t : t + 1], idx[:, t : t + 1], sc[:, t : t + 1]) for t in range(x.shape[1])]
        model.layers[i].mlp.switch_mlp = recs[i].inner
    return out


# ---------------------------------------------------------------------------
# benchmarks
# ---------------------------------------------------------------------------


def nvme_microbench(pack: Path, rec_bytes: int, payload: int, n_exp: int, top_k: int, rng) -> list[dict]:
    rows = []
    dst = np.empty((top_k, payload), dtype=np.uint8)
    for threads in (1, 2, 4, 8):
        evict_page_cache(pack)
        lat = []
        for _ in range(40):
            e = rng.choice(n_exp, size=top_k, replace=False).astype(np.int64)
            offs = e * rec_bytes
            ptrs = np.array([dst[i].ctypes.data for i in range(top_k)], dtype=np.uint64)[:, None]
            with StreamFile(pack, use_nocache=True) as sf:
                t0 = time.perf_counter()
                sf.rdadvise(offs, np.full(top_k, payload, dtype=np.int64))
                sf.preadv_batch(offs, ptrs, np.array([payload], dtype=np.int64), num_threads=threads)
                lat.append((time.perf_counter() - t0) * 1e3)
        lat_a = np.array(lat[1:])
        rows.append(
            {
                "threads": threads,
                "experts_per_batch": top_k,
                "batch_mb": round(top_k * payload / 1e6, 2),
                "p50_ms": round(float(np.median(lat_a)), 3),
                "p90_ms": round(float(np.percentile(lat_a, 90)), 3),
                "gb_per_s": round(top_k * payload / (float(np.median(lat_a)) * 1e-3) / 1e9, 2),
            }
        )
    return rows


def _maxdiff(a: mx.array, b: mx.array) -> float:
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())


def replay(
    mods: dict[int, StreamingSwitchClampedReLU2MLP],
    resident: dict[int, nn.Module],
    traces: dict[int, list[tuple]],
    *,
    block: int,
    check: bool,
) -> dict[str, Any]:
    for m in mods.values():
        m.stats.reset()
    layers = sorted(mods)
    n_tok = len(traces[layers[0]])
    max_diff = 0.0
    step_ms = []
    for t0 in range(0, n_tok - block + 1, block):
        t_start = time.perf_counter()
        outs = []
        for li in layers:
            seg = traces[li][t0 : t0 + block]
            x = mx.concatenate([s[0] for s in seg], axis=1)
            idx = mx.concatenate([s[1] for s in seg], axis=1)
            sc = mx.concatenate([s[2] for s in seg], axis=1)
            y = mods[li](x, idx, sc)
            mx.eval(y)
            outs.append((y, x, idx, sc, li))
        step_ms.append((time.perf_counter() - t_start) * 1e3)
        if check:
            for y, x, idx, sc, li in outs:
                ref = resident[li](x, idx, sc)
                max_diff = max(max_diff, _maxdiff(y, ref))
    hits = sum(m.stats.hits for m in mods.values())
    misses = sum(m.stats.misses for m in mods.values())
    nbytes = sum(m.stats.nvme_bytes_read for m in mods.values())
    io = sum(m.stats.io_ms for m in mods.values())
    n_steps = len(step_ms)
    sa = np.array(step_ms[1:] or step_ms)
    return {
        "steps": n_steps,
        "tokens": n_steps * block,
        "hit_rate": round(hits / max(1, hits + misses), 4),
        "promotions": sum(m.stats.promotions for m in mods.values()),
        "evictions": sum(m.stats.evictions for m in mods.values()),
        "nvme_mb_per_token_2layers": round(nbytes / 1e6 / (n_steps * block), 3),
        "io_ms_per_step_2layers": round(io / n_steps, 3),
        "step_ms_p50_2layers": round(float(np.median(sa)), 3),
        "nvme_gb_per_s": round(nbytes / max(io * 1e-3, 1e-9) / 1e9, 2),
        "max_diff": max_diff,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/nemochonk-nano-oq2e")
    ap.add_argument("--layers", default="3,4")
    ap.add_argument("--out", default="/tmp/mf_opt2_test")
    ap.add_argument("--hot", default="64,128,256,384,512")
    ap.add_argument("--io-threads", type=int, default=4)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument(
        "--no-rdadvise",
        action="store_true",
        help="skip F_RDADVISE so F_NOCACHE preadv never refills the page cache (pure NVMe cost)",
    )
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    model_dir = Path(args.model)
    layers = [int(x) for x in args.layers.split(",")]
    out = Path(args.out)
    rng = np.random.default_rng(0)
    report: dict[str, Any] = {
        "model": str(model_dir),
        "layers": layers,
        "device": mx.device_info().get("device_name"),
        "rdadvise": not args.no_rdadvise,
    }
    try:
        t0 = time.perf_counter()
        manifest = pack_model_experts(model_dir, out, layers)
        report["pack_s"] = round(time.perf_counter() - t0, 2)
        lay = manifest.layers[layers[0]]
        report["record_bytes"] = lay.record_bytes
        report["layer_file_gib"] = round(lay.record_bytes * lay.num_experts / 2**30, 3)

        model, resident = build_prefix(model_dir, layers)
        top_k = model.layers[layers[0]].mlp.top_k
        tok = load_tokenizer(model_dir)
        ids_a = tok.encode(TEXT_A)[:256]
        ids_b = tok.encode(TEXT_B)[:256]
        traces_a = capture_traces(model, ids_a, layers)
        traces_b = capture_traces(model, ids_b, layers)
        report["tokens_a"], report["tokens_b"] = len(ids_a), len(ids_b)
        uniq = {li: len(np.unique(np.concatenate([np.array(s[1]).ravel() for s in traces_a[li]]))) for li in layers}
        report["distinct_experts_text_a"] = uniq

        report["nvme_microbench"] = nvme_microbench(
            out / lay.file, lay.record_bytes, lay.payload_bytes, lay.num_experts, top_k, rng
        )

        # resident baseline step time (2 layers, T=1)
        rs = []
        for t in range(1, 65):
            s0 = time.perf_counter()
            for li in layers:
                x, idx, sc = traces_a[li][t]
                mx.eval(resident[li](x, idx, sc))
            rs.append((time.perf_counter() - s0) * 1e3)
        report["resident_step_ms_p50_2layers"] = round(float(np.median(rs)), 3)

        runs = []
        for hot in [int(h) for h in args.hot.split(",")]:
            for li in layers:
                evict_page_cache(out / manifest.layers[li].file)
            mods = {
                li: StreamingSwitchClampedReLU2MLP(
                    manifest.layers[li],
                    out / manifest.layers[li].file,
                    clamp_scale=float(resident[li].clamp_scale),
                    hot_slots=hot,
                    cold_slots=top_k if hot < lay.num_experts else 1,
                    io_threads=args.io_threads,
                    rdadvise=not args.no_rdadvise,
                )
                for li in layers
            }
            cold = replay(mods, resident, traces_a, block=1, check=True)
            warm = replay(mods, resident, traces_b, block=1, check=True)
            verify = replay(mods, resident, traces_a, block=4, check=True)
            row = {"hot_slots": hot, "cold": cold, "warm": warm, "verify_T4": verify}
            runs.append(row)
            print(
                f"hot={hot:3d}: cold hit {cold['hit_rate']:.3f} ({cold['nvme_mb_per_token_2layers']:.1f} MB/tok, "
                f"io {cold['io_ms_per_step_2layers']:.2f} ms, step {cold['step_ms_p50_2layers']:.2f} ms) | "
                f"warm hit {warm['hit_rate']:.3f} ({warm['nvme_mb_per_token_2layers']:.1f} MB/tok, "
                f"io {warm['io_ms_per_step_2layers']:.2f} ms, step {warm['step_ms_p50_2layers']:.2f} ms) | "
                f"T4 hit {verify['hit_rate']:.3f} | maxdiff {max(cold['max_diff'], warm['max_diff'], verify['max_diff'])}",
                flush=True,
            )
            for m in mods.values():
                m.close()
            del mods
            mx.clear_cache()
        report["runs"] = runs
        report["bit_exact"] = all(
            r[k]["max_diff"] == 0.0 for r in runs for k in ("cold", "warm", "verify_T4")
        )
        print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2))
        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=2))
    finally:
        if not args.keep and out.exists():
            shutil.rmtree(out)
            print(f"cleaned up {out}")
    return 0 if report.get("bit_exact") else 1


if __name__ == "__main__":
    raise SystemExit(main())
