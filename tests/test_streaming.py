"""Hybrid NVMe expert streaming: C11 I/O runtime, Colibri LFRU, packing, bit-exact streaming MoE."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import urllib.request

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from mistral_fast.models import loader as loader_mod
from mistral_fast.models.moe import MistralLatentMoE, SwitchClampedReLU2MLP
from mistral_fast.streaming import (
    LFRUExpertCache,
    LFRUTracker,
    StreamFile,
    StreamingSwitchClampedReLU2MLP,
    attach_streaming_experts,
    collect_streaming_stats,
    expert_record_bytes_for,
    lfru_score,
    lfru_should_promote,
    load_manifest,
    pack_model_experts,
    plan_ram_budget,
    plan_remote_hf_repack,
    repack_remote_hf_experts,
    stream_native_available,
)
from mistral_fast.streaming.packed_experts import RangeClient, read_local_safetensors_header

from tests.test_model_and_speculative import _make_mini_nemochonk

gpu_only = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal GPU required")


# ---------------------------------------------------------------------------
# 1. C11 runtime: F_RDADVISE + parallel pread / preadv
# ---------------------------------------------------------------------------


def test_native_stream_lib_compiles():
    assert stream_native_available()


@pytest.mark.parametrize("use_nocache", [True, False])
def test_rdadvise_and_parallel_pread_batch_exact(tmp_path: Path, use_nocache: bool):
    rng = np.random.default_rng(0)
    blob = rng.integers(0, 256, size=3 * 2**20 + 123, dtype=np.uint8)
    f = tmp_path / "blob.bin"
    f.write_bytes(blob.tobytes())
    n = 64
    offs = rng.integers(0, blob.size - 70000, size=n).astype(np.int64)
    lens = rng.integers(1, 65536, size=n).astype(np.int64)
    bufs = [np.zeros(int(ln), dtype=np.uint8) for ln in lens]
    ptrs = np.array([b.ctypes.data for b in bufs], dtype=np.uint64)
    with StreamFile(f, use_nocache=use_nocache) as sf:
        assert sf.rdadvise(offs, lens) == n
        for threads in (1, 4, 16):
            for b in bufs:
                b[:] = 0
            got = sf.pread_batch(offs, lens, ptrs, num_threads=threads)
            assert got == int(lens.sum())
            for o, ln, b in zip(offs.tolist(), lens.tolist(), bufs, strict=True):
                np.testing.assert_array_equal(b, blob[o : o + ln])

        # preadv: ONE syscall per record scattered into 3 destination segments
        seg = np.array([100, 4000, 37], dtype=np.int64)
        rec_offs = np.array([0, 8192, 2**20, 3 * 2**20 - 9000], dtype=np.int64)
        dst = np.zeros((rec_offs.size, int(seg.sum())), dtype=np.uint8)
        dptr = np.zeros((rec_offs.size, seg.size), dtype=np.uint64)
        # deliberately scatter segment s of record i into reversed record rows
        for i in range(rec_offs.size):
            pos = 0
            for s in range(seg.size):
                dptr[i, s] = dst[rec_offs.size - 1 - i].ctypes.data + pos
                pos += int(seg[s])
        assert sf.preadv_batch(rec_offs, dptr, seg, num_threads=4) == rec_offs.size * int(seg.sum())
        for i, o in enumerate(rec_offs.tolist()):
            np.testing.assert_array_equal(dst[rec_offs.size - 1 - i], blob[o : o + int(seg.sum())])

        with pytest.raises(OSError):
            sf.pread_batch(
                np.array([blob.size - 10], dtype=np.int64),
                np.array([100], dtype=np.int64),
                np.array([bufs[0].ctypes.data], dtype=np.uint64),
            )


# ---------------------------------------------------------------------------
# 2. Colibri LFRU scoring / hysteresis / promotion / eviction / decay
# ---------------------------------------------------------------------------


def test_lfru_score_and_hysteresis_boundary():
    assert lfru_score(3, 10, 10) == (3 << 8) | 255
    assert lfru_score(3, 10, 12) == (3 << 8) | 253
    assert lfru_score(7, 0, 1000) == 7 << 8  # stale -> recency byte saturates at 0
    cs = 1000
    thresh = cs + (cs >> 2) + (4 << 8)  # 25% + 4 frequency steps
    assert not lfru_should_promote(thresh, cs)
    assert lfru_should_promote(thresh + 1, cs)


@pytest.mark.parametrize("native", [True, False])
def test_lfru_promotion_hysteresis_no_thrash_and_eviction(native: bool):
    t = LFRUTracker(num_experts=8, num_slots=2, decay_interval=0, use_native=native)
    assert t.native is native
    slot, prom, ev = t.access(np.array([0, 1]))
    assert slot.tolist() == [-1, -1] and sorted(prom.tolist()) == [0, 1] and ev.tolist() == [-1, -1]
    # residents get warm
    for _ in range(3):
        slot, _, _ = t.access(np.array([0, 1]))
        assert (slot >= 0).all()
    # a challenger with less heat than the 25%+4 margin never evicts (no thrashing)
    promoted_at = None
    for step in range(1, 40):
        slot, prom, ev = t.access(np.array([5]))
        if prom[0] >= 0:
            promoted_at = step
            assert ev[0] in (0, 1)
            assert t.slot_of(int(ev[0])) == -1 and t.slot_of(5) == prom[0]
            break
    assert promoted_at is not None and promoted_at >= 4 + 1
    c = t.counters()
    assert c["promotions"] == 3 and c["evictions"] == 1 and c["hits"] == 6


def test_lfru_pinning_within_step_and_decay():
    t = LFRUTracker(num_experts=16, num_slots=2, decay_interval=4, use_native=True)
    t.access(np.array([1, 2]))
    # all slots hit this step -> pinned: misses in the same step cannot evict them
    for e in (1, 2):
        t.set_state(e, 1, t.clock)
    t.set_state(9, 10_000, 0)
    slot, prom, _ = t.access(np.array([1, 2, 9]))
    assert (slot[:2] >= 0).all() and prom[2] == -1
    h = t.heat(9)
    t.access(np.array([3]))
    t.access(np.array([3]))
    # decay_interval=4 accesses elapsed -> heat halved
    assert t.heat(9) == h >> 1
    assert t.counters()["decays"] == 1


def test_lfru_native_and_python_trackers_agree_on_random_trace():
    rng = np.random.default_rng(7)
    a = LFRUTracker(64, 12, decay_interval=16, use_native=True)
    b = LFRUTracker(64, 12, decay_interval=16, use_native=False)
    zipf = rng.zipf(1.3, size=(400, 6)) % 64
    for row in zipf:
        u = np.unique(row).astype(np.int32)
        ra = a.access(u)
        rb = b.access(u)
        for x, y in zip(ra, rb, strict=True):
            np.testing.assert_array_equal(x, y)
    assert a.counters() == b.counters()
    np.testing.assert_array_equal(a.resident_experts(), b.resident_experts())


def test_lfru_expert_cache_resolve_plan():
    c = LFRUExpertCache(num_experts=16, hot_slots=2, cold_slots=4)
    p = c.resolve(np.array([3, 4, 5]))
    assert p.promotions == 2 and p.hits == 0 and p.cold.tolist() == [5]
    assert sorted(s for _, s in p.hot_loads) == [0, 1]
    p2 = c.resolve(np.array([3, 4]))
    assert p2.hits == 2 and not p2.hot_loads and p2.cold.size == 0


# ---------------------------------------------------------------------------
# 3. Packing + bit-exact streaming parity (2-bit affine & 4-bit MXFP4)
# ---------------------------------------------------------------------------

_E, _DIN, _DH, _K, _LAYER = 16, 128, 256, 4, 3


def _quant_spec(mode: str) -> dict:
    return {"group_size": 64, "bits": 2, "mode": "affine"} if mode == "affine" else {
        "group_size": 32,
        "bits": 4,
        "mode": "mxfp4",
    }


def _make_resident_switch(mode: str, seed: int = 0) -> SwitchClampedReLU2MLP:
    mx.random.seed(seed)
    m = SwitchClampedReLU2MLP(_DIN, _DH, _E, clamp_scale=16.0)
    spec = _quant_spec(mode)
    nn.quantize(m, class_predicate=lambda _p, mod: spec if hasattr(mod, "to_quantized") else False)
    # checkpoint-like bf16 affine scales/biases (MXFP4 scales stay uint8 E8M0)
    if mode == "affine":
        for proj in (m.w1, m.w2):
            proj.scales = proj.scales.astype(mx.bfloat16)
            proj.biases = proj.biases.astype(mx.bfloat16)
    mx.eval(m.parameters())
    m.eval()
    return m


def _write_switch_checkpoint(model_dir: Path, m: SwitchClampedReLU2MLP, mode: str) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"language_model.model.layers.{_LAYER}.mlp.switch_mlp"
    tensors = {f"{prefix}.{k}": v for k, v in tree_flatten(m.parameters())}
    tensors["language_model.model.embed_tokens.weight"] = mx.zeros((4, 8), dtype=mx.bfloat16)
    # split across two shards to exercise multi-shard headers
    keys = sorted(tensors)
    mx.save_safetensors(str(model_dir / "model-00001-of-00002.safetensors"), {k: tensors[k] for k in keys[:3]})
    mx.save_safetensors(str(model_dir / "model-00002-of-00002.safetensors"), {k: tensors[k] for k in keys[3:]})
    spec = _quant_spec(mode)
    quant = dict(spec)
    for proj in ("w1", "w2"):
        quant[f"language_model.model.layers.{_LAYER}.mlp.switch_mlp.{proj}"] = dict(spec)
    (model_dir / "config.json").write_text(json.dumps({"quantization": quant}))


def _routing(rng: np.random.Generator, t: int, hot_bias: bool) -> tuple[mx.array, mx.array]:
    if hot_bias:  # skewed (zipf-like) routing so the hot tier actually matters
        p = 1.0 / np.arange(1, _E + 1) ** 1.2
        p /= p.sum()
        idx = np.stack([rng.choice(_E, size=_K, replace=False, p=p) for _ in range(t)])
    else:
        idx = np.stack([rng.permutation(_E)[:_K] for _ in range(t)])
    sc = rng.random((t, _K)).astype(np.float32)
    sc /= sc.sum(-1, keepdims=True)
    return mx.array(idx[None].astype(np.uint32)), mx.array(sc[None])


@gpu_only
@pytest.mark.parametrize("mode", ["affine", "mxfp4"])
def test_streaming_switch_mlp_bit_exact_vs_resident(tmp_path: Path, mode: str):
    resident = _make_resident_switch(mode)
    ckpt = tmp_path / "ckpt"
    _write_switch_checkpoint(ckpt, resident, mode)
    manifest = pack_model_experts(ckpt, tmp_path / "packed_experts", scratch_bytes=40_000)
    lay = manifest.layers[_LAYER]
    assert lay.mode == mode and lay.num_experts == _E and lay.record_bytes % 4096 == 0
    assert lay.has_biases is (mode == "affine")
    assert load_manifest(tmp_path / "packed_experts").layers[_LAYER] == lay

    streamed = StreamingSwitchClampedReLU2MLP(
        lay,
        tmp_path / "packed_experts" / lay.file,
        clamp_scale=16.0,
        hot_slots=4,
        cold_slots=_K,
    )
    assert streamed.w1.weight.shape[0] == 4 + _K
    rng = np.random.default_rng(1)
    for step in range(24):
        t = 1 if step % 2 == 0 else 4
        x = mx.array(rng.standard_normal((1, t, _DIN)).astype(np.float32)).astype(mx.bfloat16)
        idx, sc = _routing(rng, t, hot_bias=step < 16)
        ref = resident(x, idx, sc)
        out = streamed(x, idx, sc)
        mx.eval(ref, out)
        assert out.shape == ref.shape and out.dtype == ref.dtype
        diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
        assert diff == 0.0, f"step {step} (T={t}) max diff {diff}"
    st = streamed.stats
    assert st.hits > 0 and st.misses > 0 and st.promotions > 0
    assert st.nvme_bytes_read == (st.promotions + st.cold_loads) * lay.payload_bytes
    assert 0.0 < st.hit_rate < 1.0 and st.io_ms > 0.0
    # chunked T=4 steps (up to 16 distinct experts vs 4 staging rows) happened
    assert st.steps > 24
    streamed.close()


@gpu_only
def test_streaming_cold_only_and_fully_hot(tmp_path: Path):
    resident = _make_resident_switch("affine", seed=3)
    ckpt = tmp_path / "ckpt"
    _write_switch_checkpoint(ckpt, resident, "affine")
    lay = pack_model_experts(ckpt, tmp_path / "pk").layers[_LAYER]
    rng = np.random.default_rng(5)
    for hot, cold in ((0, _K), (_E, 1)):
        s = StreamingSwitchClampedReLU2MLP(lay, tmp_path / "pk" / lay.file, clamp_scale=16.0, hot_slots=hot, cold_slots=cold)
        for _ in range(6):
            x = mx.random.normal((1, 1, _DIN)).astype(mx.bfloat16)
            idx, sc = _routing(rng, 1, hot_bias=False)
            assert mx.array_equal(s(x, idx, sc), resident(x, idx, sc)).item()
        if hot == 0:
            assert s.stats.hits == 0 and s.stats.promotions == 0
        else:
            assert s.stats.cold_loads == 0
        s.close()


# ---------------------------------------------------------------------------
# 4. load_model(..., packed_experts_dir=...) skips resident expert weights
# ---------------------------------------------------------------------------


def _quant_map(model: nn.Module) -> dict:
    q: dict = {"group_size": 64, "bits": 8, "mode": "affine"}
    for path, mod in model.named_modules():
        if hasattr(mod, "bits") and hasattr(mod, "group_size") and "scales" in mod:
            q[path] = {"group_size": mod.group_size, "bits": mod.bits, "mode": mod.mode}
    return q


def _save_mini_checkpoint(model, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cfg = asdict(model.config)
    cfg["quantization"] = _quant_map(model)
    (out / "config.json").write_text(json.dumps(cfg))
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), weights)


@gpu_only
def test_load_model_with_packed_experts_skips_resident_switch_and_matches(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(loader_mod, "load_tokenizer", lambda _p: None)
    ref_model = _make_mini_nemochonk(with_quant=True)
    ckpt = tmp_path / "mini"
    _save_mini_checkpoint(ref_model, ckpt)
    moe_layers = [i for i, ly in enumerate(ref_model.layers) if isinstance(ly.mlp, MistralLatentMoE)]
    manifest = pack_model_experts(ckpt, ckpt / "packed_experts")
    assert sorted(manifest.layers) == moe_layers

    seen: list[str] = []
    orig = loader_mod._read_shard_filtered

    def spy(shard, skip_prefixes, skip_key=None):
        out = orig(shard, skip_prefixes, skip_key)
        seen.extend(out)
        return out

    monkeypatch.setattr(loader_mod, "_read_shard_filtered", spy)
    resident, _, info_r = loader_mod.load_model(ckpt, preset="exact")
    n_switch_resident = sum(".switch_mlp." in k and not k.startswith("mtp.") for k in seen)
    seen.clear()
    streamed, _, info = loader_mod.load_model(
        ckpt, preset="exact", packed_experts_dir="packed_experts", hot_slots=8, cold_slots=32
    )
    assert n_switch_resident == len(moe_layers) * 6
    assert not [k for k in seen if ".switch_mlp." in k and not k.startswith("mtp.")]
    assert info_r["streaming"] is None
    assert info["streaming"]["layers"] == moe_layers and info["streaming"]["hot_slots"] == 8
    for i in moe_layers:
        assert isinstance(streamed.layers[i].mlp.switch_mlp, StreamingSwitchClampedReLU2MLP)
        assert streamed.layers[i].allow_compile is False

    prompt = mx.array([[5, 17, 33, 2, 99, 101, 7, 8, 300, 41, 12, 77]])
    c_r = resident.make_cache()
    c_s = streamed.make_cache()
    lr = resident(prompt, c_r).logits
    ls = streamed(prompt, c_s).logits
    assert mx.max(mx.abs(lr.astype(mx.float32) - ls.astype(mx.float32))).item() == 0.0
    tok = mx.argmax(lr[:, -1:], axis=-1)
    for _ in range(6):  # single-token decode (resident uses compiled GDP graphs)
        lr = resident(tok, c_r, compile_gdp=False).logits
        ls = streamed(tok, c_s).logits
        assert mx.max(mx.abs(lr.astype(mx.float32) - ls.astype(mx.float32))).item() == 0.0
        tok = mx.argmax(lr[:, -1:], axis=-1)
    stats = collect_streaming_stats(streamed)
    assert stats is not None and stats["layers"] == len(moe_layers)
    assert stats["hits"] + stats["misses"] > 0 and stats["nvme_bytes_read"] > 0
    assert collect_streaming_stats(resident) is None
    # top_k / slab_rows * slab_bytes == top_k / E * all_expert_bytes
    act = streamed.estimate_active_bytes_per_token()
    assert act["routed_moe_mb"] == resident.estimate_active_bytes_per_token()["routed_moe_mb"] > 0


@gpu_only
def test_attach_streaming_experts_with_ram_budget(tmp_path: Path):
    model = _make_mini_nemochonk(with_quant=True)
    ckpt = tmp_path / "mini"
    _save_mini_checkpoint(model, ckpt)
    pack_model_experts(ckpt, ckpt / "pk")
    info = attach_streaming_experts(model, ckpt / "pk", ram_budget_gb=4.0)
    assert info.plan is not None and info.hot_slots == info.plan["hot_slots_per_layer"]
    assert info.hot_slots == model.config.n_routed_experts  # tiny model fits fully in 4 GB


# ---------------------------------------------------------------------------
# 5. RAM budget planning for the real 95B checkpoints
# ---------------------------------------------------------------------------

_NEMO_TEXT = {
    "n_routed_experts": 512,
    "num_experts_per_tok": 10,
    "moe_latent_size": 768,
    "moe_intermediate_size": 4096,
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
}
_GIB = 2**30


def _nemo_cfg(quant: dict) -> dict:
    return {"text_config": dict(_NEMO_TEXT), "quantization": quant}


def test_expert_record_bytes_match_real_checkpoint_layouts():
    assert expert_record_bytes_for(_nemo_cfg({"group_size": 64, "bits": 2, "mode": "affine"})) == 1966080
    assert expert_record_bytes_for(_nemo_cfg({"group_size": 32, "bits": 4, "mode": "mxfp4"})) == 3342336


def test_plan_ram_budget_oq4e_on_48gb_mac():
    cfg = _nemo_cfg({"group_size": 32, "bits": 4, "mode": "mxfp4"})
    rec = 3342336
    experts = 28 * 512 * rec
    resident = int(54.5 * _GIB) - experts  # oQ4e-mtp: 54.5 GiB text weights total
    p = plan_ram_budget(48.0, cfg, resident_bytes=resident)
    assert p.n_moe_layers == 28 and p.expert_record_bytes == rec
    assert not p.fully_resident and p.fits
    assert p.cold_slots_per_layer == 10
    assert 10 <= p.hot_slots_per_layer < 512
    used = resident + (p.kv_headroom_gib + p.runtime_overhead_gib) * _GIB + 28 * (
        p.hot_slots_per_layer + p.cold_slots_per_layer
    ) * rec
    assert used <= p.usable_gib * _GIB < used + 28 * rec + 1e6
    assert abs(p.usable_gib - (48.0 - 0.22 * 48.0)) < 1e-3
    assert 0.5 < p.hot_fraction < 0.6


def test_plan_ram_budget_oq2e_on_12gb_mac_and_64gb():
    cfg = _nemo_cfg({"group_size": 64, "bits": 2, "mode": "affine"})
    resident = int(6.688 * _GIB)  # measured from oQ2e-mtp safetensors headers (text, non-expert)
    p = plan_ram_budget(12.0, cfg, resident_bytes=resident)
    assert p.fits and not p.fully_resident
    assert p.hot_slots_per_layer >= p.cold_slots_per_layer == 10
    assert p.hot_slots_per_layer < 32
    big = plan_ram_budget(64.0, cfg, resident_bytes=resident)
    assert big.fully_resident and big.hot_slots_per_layer == 512 and big.cold_slots_per_layer == 0
    tiny = plan_ram_budget(8.0, cfg, resident_bytes=resident)
    assert tiny.hot_slots_per_layer == 0 and not tiny.fits


# ---------------------------------------------------------------------------
# 6. Remote HF HTTP Range repacker against a local http.server
# ---------------------------------------------------------------------------


class _RangeHandler(SimpleHTTPRequestHandler):
    """Static file server with single-range ``Range: bytes=a-b`` support (206)."""

    def log_message(self, *args) -> None:
        return

    def do_GET(self) -> None:
        prefix = "/org/repo/resolve/main/"
        if not self.path.startswith(prefix):
            self.send_error(404)
            return
        path = Path(self.directory) / self.path[len(prefix) :]
        if not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
        rng = self.headers.get("Range")
        with open(path, "rb") as f:
            if rng and rng.startswith("bytes="):
                a, b = rng[len("bytes=") :].split("-")
                a, b = int(a), min(int(b), size - 1)
                f.seek(a)
                data = f.read(b - a + 1)
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            else:
                data = f.read()
                self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_remote_hf_range_repacker_matches_local_pack(tmp_path: Path):
    resident = _make_resident_switch("affine", seed=11)
    ckpt = tmp_path / "remote"
    _write_switch_checkpoint(ckpt, resident, "affine")
    shards = sorted(p.name for p in ckpt.glob("*.safetensors"))
    wm = {}
    for s in shards:
        for k in read_local_safetensors_header(ckpt / s):
            wm[k] = s
    (ckpt / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (ckpt / "tokenizer_config.json").write_text("{}")
    local = pack_model_experts(ckpt, tmp_path / "local_pk")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(_RangeHandler, directory=str(ckpt)))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}/org/repo/resolve/main"
        cli = RangeClient(base)
        plan = plan_remote_hf_repack("org/repo", base_url=base, client=cli, scratch_bytes=8192)
        summ = plan.summary()
        assert summ["moe_layers"] == 1 and summ["num_experts"] == _E and summ["expert_mode"] == "affine"
        header_reqs = cli.requests
        assert header_reqs == 2 + 2 * len(shards)  # config + index + (len, header) per shard
        out = tmp_path / "out"
        m = repack_remote_hf_experts(plan, out, include_dense=True, client=cli)
        assert m.layers[_LAYER] == local.layers[_LAYER]
        assert (out / "packed_experts" / f"layer_{_LAYER:02d}.bin").read_bytes() == (
            tmp_path / "local_pk" / f"layer_{_LAYER:02d}.bin"
        ).read_bytes()
        # every data request respected the 8 KiB scratch bound
        assert cli.bytes_fetched - 0 <= sum(os.path.getsize(ckpt / s) for s in shards) + 10_000
        dense = mx.load(str(out / "model-dense.safetensors"))
        assert list(dense) == ["language_model.model.embed_tokens.weight"]
        assert (out / "config.json").exists() and (out / "tokenizer_config.json").exists()
        with urllib.request.urlopen(f"{base}/config.json") as r:
            assert json.loads(r.read())["quantization"]["bits"] == 2
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_range_client_refuses_servers_ignoring_range(tmp_path: Path):
    (tmp_path / "f.bin").write_bytes(b"x" * 1000)

    class _NoRange(_RangeHandler):
        def do_GET(self) -> None:
            del self.headers["Range"]
            super().do_GET()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(_NoRange, directory=str(tmp_path)))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    try:
        cli = RangeClient(f"http://127.0.0.1:{httpd.server_address[1]}/org/repo/resolve/main", retries=1)
        with pytest.raises(OSError):
            cli.get_range("f.bin", 10, 20)
    finally:
        httpd.shutdown()
        httpd.server_close()


# ---------------------------------------------------------------------------
# 7. Server telemetry
# ---------------------------------------------------------------------------


@gpu_only
def test_server_health_and_sse_expose_streaming_telemetry(tmp_path: Path):
    from mistral_fast.models.tokenizer import MISTRAL5_CHAT_TEMPLATE, Mistral5Tokenizer
    from mistral_fast.server import MistralServer, ServerConfig

    class _Tok:
        bos_token_id = 1
        eos_token_id = 2
        bos_token = "<s>"
        eos_token = "</s>"
        chat_template = MISTRAL5_CHAT_TEMPLATE

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [10 + (ord(c) % 400) for c in text[:32]] or [10]

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(65 + (i % 26)) for i in ids)

    model = _make_mini_nemochonk(with_quant=True)
    ckpt = tmp_path / "mini"
    _save_mini_checkpoint(model, ckpt)
    pack_model_experts(ckpt, ckpt / "pk")
    attach_streaming_experts(model, ckpt / "pk", hot_slots=4, cold_slots=16)
    srv = MistralServer(model, Mistral5Tokenizer(_Tok()), ServerConfig(port=0, speculative=True))
    httpd = srv.make_httpd()
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    keys = {"hit_rate", "nvme_mb_read", "hot_slots", "total_experts", "io_ms", "hits", "misses", "promotions"}
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as r:
            events = [
                json.loads(line[6:])
                for line in r.read().decode().splitlines()
                if line.startswith("data: {")
            ]
        final = events[-1]
        assert keys <= set(final["streaming"]) and keys <= set(final["usage"]["streaming"])
        assert final["streaming"]["hot_slots"] == 4 and final["streaming"]["total_experts"] == 32
        assert final["streaming"]["hits"] + final["streaming"]["misses"] > 0
        assert any("telemetry" in ev for ev in events[:-1])
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            health = json.loads(r.read())
        assert keys <= set(health["streaming"]) and health["streaming"]["nvme_mb_read"] > 0
    finally:
        httpd.shutdown()
        httpd.server_close()
        srv.worker.close()
