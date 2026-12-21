"""Exhaustive numerical parity tests for all mistral-fast Metal kernels and NEON helpers."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mistral_fast.kernels import (
    clamped_relu2,
    dequantize_kv,
    fused_affine2_relu2_moe,
    fused_affine2_w2_weighted_sum,
    fused_affine_decode_head,
    fused_affine_lm_head_argmax,
    fused_gdp_conv1d_silu,
    fused_mqa_quant_sdpa,
    fused_mxfp4_relu2_moe,
    fused_router_topk,
    gdp_recurrence,
    gdp_recurrence_ref,
    indexer_scores_h4_d128,
    quantize_kv_pair,
    rms_norm_gated_64,
    split_mxfp4_bitplanes,
    tiered_mxfp4_relu2_moe,
    wide_read2_rms_norm,
    wide_read_rms_norm,
    wide_write,
)
import mistral_fast.native as native_mod
from mistral_fast.native import fast_argmax_f32, native_available


def test_wide_residual_read_and_write_parity():
    mx.random.seed(1)
    streams = mx.random.normal((1, 4, 3, 512)).astype(mx.bfloat16)
    rl1 = mx.random.normal((3,))
    rl2 = mx.random.normal((3,))
    w1 = mx.random.normal((512,)).astype(mx.bfloat16)
    w2 = mx.random.normal((512,)).astype(mx.bfloat16)

    o1, o2 = wide_read2_rms_norm(streams, rl1, w1, rl2, w2, 1e-5)
    o1_s = wide_read_rms_norm(streams, rl1, w1, 1e-5)

    f1 = mx.sigmoid(rl1).astype(streams.dtype)
    mix1 = mx.sum(streams.astype(mx.float32) * f1.astype(mx.float32)[None, None, :, None], axis=-2).astype(streams.dtype)
    ref1 = mx.fast.rms_norm(mix1, w1, 1e-5)

    mx.eval(o1, o2, o1_s, ref1)
    assert mx.max(mx.abs(o1.astype(mx.float32) - o1_s.astype(mx.float32))).item() < 1e-4
    assert mx.allclose(o1.astype(mx.float32), ref1.astype(mx.float32), atol=1e-2, rtol=1.5e-2).item()

    upd = mx.random.normal((1, 4, 512)).astype(mx.bfloat16)
    wl, retl = mx.random.normal((3,)), mx.random.normal((3,))
    out_w = wide_write(streams, upd, wl, retl, 0.1)
    ww = 2.0 * mx.sigmoid(wl)
    rr = 1.0 - 0.1 * mx.sigmoid(-retl)
    ref_w = (streams.astype(mx.float32) * rr[None, None, :, None] + upd.astype(mx.float32)[:, :, None, :] * ww[None, None, :, None]).astype(streams.dtype)
    mx.eval(out_w, ref_w)
    assert mx.max(mx.abs(out_w.astype(mx.float32) - ref_w.astype(mx.float32))).item() < 2e-2


def test_rms_norm_gated_64_and_clamped_relu2():
    mx.random.seed(2)
    x = mx.random.normal((1, 3, 24 * 64)).astype(mx.bfloat16)
    g = mx.random.normal((1, 3, 24 * 64)).astype(mx.bfloat16)
    w = mx.random.normal((24 * 64,)).astype(mx.bfloat16)

    out = rms_norm_gated_64(x, g, w, 1e-5)
    xf = x.astype(mx.float32) * nn.silu(g.astype(mx.float32))
    xg = xf.reshape(1, 3, 24, 64)
    ref = ((xg * mx.rsqrt(mx.mean(xg * xg, axis=-1, keepdims=True) + 1e-5)).reshape(x.shape) * w.astype(mx.float32)).astype(mx.bfloat16)
    mx.eval(out, ref)
    assert mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item() < 2e-2

    c_out = clamped_relu2(x * 5.0, 16.0)
    c_ref = mx.maximum((16.0 * mx.tanh((x * 5.0).astype(mx.float32) / 16.0)).astype(mx.bfloat16), 0)
    c_ref = c_ref * c_ref
    mx.eval(c_out, c_ref)
    assert mx.max(mx.abs(c_out.astype(mx.float32) - c_ref.astype(mx.float32))).item() < 1e-1


@pytest.mark.parametrize("sigmoid", [True, False])
@pytest.mark.parametrize("top_p", [1.0, 0.80])
def test_fused_router_512_experts(sigmoid: bool, top_p: float):
    mx.random.seed(3)
    logits = mx.random.normal((1, 4, 512)).astype(mx.float32)
    bias = mx.random.normal((512,)).astype(mx.float32) * 0.2
    ids, wts = fused_router_topk(
        logits,
        bias,
        top_k=10,
        routed_scaling_factor=3.16,
        sigmoid=sigmoid,
        bias_on_logits=False,
        norm_topk_prob=True,
        top_p=top_p,
        min_k=4,
    )
    scores = mx.sigmoid(logits) if sigmoid else mx.softmax(logits, axis=-1)
    keys = scores + bias
    ref_ids = mx.argsort(-keys, axis=-1)[..., :10].astype(mx.int32)
    rw = mx.take_along_axis(scores, ref_ids, axis=-1)
    if top_p < 1.0:
        p = rw / mx.maximum(mx.sum(rw, axis=-1, keepdims=True), 1e-20)
        cum = mx.cumsum(p, axis=-1) - p
        keep = (mx.arange(10) < 4) | (cum < top_p)
        rw = mx.where(keep, rw, 0.0)
    rw = (rw / mx.maximum(mx.sum(rw, axis=-1, keepdims=True), 1e-20)) * 3.16
    mx.eval(ids, wts, ref_ids, rw)
    assert mx.array_equal(ids, ref_ids).item()
    assert mx.max(mx.abs(wts - rw)).item() < 1e-4


def test_fused_affine2_moe_and_zero_score_skip():
    mx.random.seed(4)
    E, IN, MID, K = 32, 768, 512, 10
    x = mx.random.normal((1, 4, IN)).astype(mx.bfloat16) * 0.3
    w1_f = mx.random.normal((E, MID, IN)).astype(mx.bfloat16) * 0.05
    w2_f = mx.random.normal((E, IN, MID)).astype(mx.bfloat16) * 0.05
    w1q, w1s, w1b = mx.quantize(w1_f, group_size=64, bits=2, mode="affine")
    w2q, w2s, w2b = mx.quantize(w2_f, group_size=64, bits=2, mode="affine")
    idx = mx.random.randint(0, E, (1, 4, K)).astype(mx.int32)
    scores = mx.softmax(mx.random.normal((1, 4, K)), axis=-1).astype(mx.float32)
    # Zero out last 3 slots to test dynamic top-p zero-DRAM-read skip
    scores = mx.where(mx.arange(K) < 7, scores, 0.0)

    h = fused_affine2_relu2_moe(x, w1q, w1s, w1b, idx, 16.0)
    y = fused_affine2_w2_weighted_sum(h, w2q, w2s, w2b, idx, scores)

    w1d = mx.dequantize(w1q, w1s, w1b, group_size=64, bits=2, mode="affine")
    w2d = mx.dequantize(w2q, w2s, w2b, group_size=64, bits=2, mode="affine")
    hr = clamped_relu2(
        mx.gather_mm(mx.expand_dims(x, (-2, -3)), w1d.swapaxes(-1, -2), rhs_indices=idx).squeeze(-2),
        16.0,
    )
    yr = mx.gather_mm(mx.expand_dims(hr, -2), w2d.swapaxes(-1, -2), rhs_indices=idx).squeeze(-2)
    yr = mx.sum(yr * scores[..., None].astype(yr.dtype), axis=-2)
    mx.eval(h, y, hr, yr)
    assert mx.max(mx.abs(h.astype(mx.float32) - hr.astype(mx.float32))).item() < 1e-2
    assert mx.max(mx.abs(y.astype(mx.float32) - yr.astype(mx.float32))).item() < 2e-2


def test_fused_mxfp4_and_bitplane_tiering():
    mx.random.seed(5)
    E, IN, MID, K = 16, 256, 256, 6
    x = mx.random.normal((1, 2, IN)).astype(mx.bfloat16) * 0.2
    w_f = mx.random.normal((E, MID, IN)).astype(mx.bfloat16) * 0.05
    wq, ws = mx.quantize(w_f, group_size=32, bits=4, mode="mxfp4")
    idx = mx.random.randint(0, E, (1, 2, K)).astype(mx.int32)

    h_full = fused_mxfp4_relu2_moe(x, wq, ws, idx, 16.0)
    b2, r2 = split_mxfp4_bitplanes(wq)
    # Tier 2 == exact 4-bit MXFP4; Tier 0 == exact zeros; Tier 1 == 2-bit base correlated with exact
    h_t2 = tiered_mxfp4_relu2_moe(x, b2, r2, ws, idx, mx.full(idx.shape, 2, dtype=mx.uint8), 16.0)
    h_t0 = tiered_mxfp4_relu2_moe(x, b2, r2, ws, idx, mx.zeros(idx.shape, dtype=mx.uint8), 16.0)
    h_t1 = tiered_mxfp4_relu2_moe(x, b2, r2, ws, idx, mx.ones(idx.shape, dtype=mx.uint8), 16.0)
    mx.eval(h_full, h_t2, h_t0, h_t1)
    assert mx.max(mx.abs(h_full.astype(mx.float32) - h_t2.astype(mx.float32))).item() < 1e-3
    assert mx.max(mx.abs(h_t0.astype(mx.float32))).item() == 0.0
    # Verify non-zero positive correlation for 2-bit base plane
    a = h_full.astype(mx.float32).reshape(-1)
    b = h_t1.astype(mx.float32).reshape(-1)
    cos = float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)) + 1e-8)).item())
    assert cos > 0.75


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("m", [1, 2, 4])
def test_fused_affine_decode_head(bits: int, m: int):
    mx.random.seed(6)
    x = mx.random.normal((1, m, 256)).astype(mx.float32)
    w = mx.random.normal((512, 256)).astype(mx.bfloat16) * 0.05
    wq, ws, wb = mx.quantize(w, group_size=64, bits=bits, mode="affine")
    out = fused_affine_decode_head(x, wq, ws, wb, bits=bits)
    ref = mx.quantized_matmul(x, wq, ws, wb, transpose=True, group_size=64, bits=bits, mode="affine")
    mx.eval(out, ref)
    assert mx.max(mx.abs(out - ref)).item() < 2e-3


def test_gdp_conv1d_and_recurrence_t1_and_wy_snapshots():
    mx.random.seed(7)
    cs = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
    cx = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
    conv = nn.Conv1d(256, 256, 4, groups=256, bias=False)
    out_k, ns_k = fused_gdp_conv1d_silu(cs, cx, conv.weight)
    ci = mx.concatenate([cs, cx], axis=1)
    out_r = nn.silu(conv(ci))
    ns_r = ci[:, -3:, :]
    mx.eval(out_k, ns_k, out_r, ns_r)
    assert mx.max(mx.abs(out_k.astype(mx.float32) - out_r.astype(mx.float32))).item() < 2e-2
    assert mx.array_equal(ns_k, ns_r).item()

    for T in (1, 4):
        q = mx.random.normal((1, T, 24, 128)).astype(mx.bfloat16) * 0.1
        k = mx.random.normal((1, T, 24, 3, 128)).astype(mx.bfloat16) * 0.1
        v = mx.random.normal((1, T, 24, 3, 64)).astype(mx.bfloat16) * 0.1
        g = mx.full((1, T, 24), 0.92, dtype=mx.float32)
        beta = mx.full((1, T, 24, 3), 0.25, dtype=mx.float32)
        st = mx.random.normal((1, 24, 64, 128)).astype(mx.float32) * 0.05
        y_gpu, s_gpu = gdp_recurrence(q, k, v, g, beta, state=st, return_all_states=(T > 1))
        y_ref, s_ref = gdp_recurrence_ref(q, k, v, g, beta, state=st, return_all_states=(T > 1))
        mx.eval(y_gpu, s_gpu, y_ref, s_ref)
        assert mx.max(mx.abs(y_gpu.astype(mx.float32) - y_ref.astype(mx.float32))).item() < 5e-3
        assert mx.max(mx.abs(s_gpu - s_ref)).item() < 1e-4


@pytest.mark.parametrize("mode", ["q8", "q4-adaptive"])
def test_mqa_quant_sdpa_dense_and_sparse_and_indexer(mode: str):
    mx.random.seed(8)
    q = mx.random.normal((1, 16, 2, 256)).astype(mx.bfloat16)
    k = mx.random.normal((1, 1, 160, 256)).astype(mx.bfloat16)
    v = mx.random.normal((1, 1, 160, 256)).astype(mx.bfloat16)
    kq, ks, vq, vs = quantize_kv_pair(k, v, mode)
    kd = dequantize_kv(kq, ks, dtype=mx.float32)
    vd = dequantize_kv(vq, vs, dtype=mx.float32)

    # Dense causal decode/verify
    out = fused_mqa_quant_sdpa(q, kq, ks, vq, vs, q_offset=158, kv_len=160)
    mask = mx.arange(160)[None, None, None, :] <= mx.array([158, 159])[None, None, :, None]
    ref = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), kd, vd, scale=256**-0.5, mask=mask
    ).astype(mx.bfloat16)
    mx.eval(out, ref)
    assert mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item() < 2e-2

    # Sparse top-k indexing (64 selected indices)
    topk = mx.broadcast_to(mx.arange(0, 128, 2, dtype=mx.int32)[None, None, :], (1, 2, 64))
    out_sp = fused_mqa_quant_sdpa(q, kq, ks, vq, vs, q_offset=158, kv_len=160, topk_idx=topk)
    ksel = kd[:, :, ::2, :][:, :, :64, :]
    vsel = vd[:, :, ::2, :][:, :, :64, :]
    ref_sp = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), ksel, vsel, scale=256**-0.5
    ).astype(mx.bfloat16)
    mx.eval(out_sp, ref_sp)
    assert mx.max(mx.abs(out_sp.astype(mx.float32) - ref_sp.astype(mx.float32))).item() < 2e-2

    # Indexer scores h=4 d=128
    iq = mx.random.normal((1, 2, 4, 128)).astype(mx.bfloat16)
    ik = mx.random.normal((1, 1, 64, 128)).astype(mx.bfloat16)
    iw = mx.random.normal((1, 2, 4)).astype(mx.float32)
    sc_k = indexer_scores_h4_d128(iq, ik, iw, q_offset=62)
    dots = mx.matmul(
        iq.astype(mx.float32).transpose(0, 2, 1, 3),
        ik.astype(mx.float32).swapaxes(-1, -2),
    )
    sc_r = mx.sum(mx.maximum(dots, 0.0) * iw.transpose(0, 2, 1)[..., None], axis=1)
    sc_r = mx.where(mx.arange(64)[None, None, :] <= mx.array([62, 63])[None, :, None], sc_r, -mx.inf)
    mx.eval(sc_k, sc_r)
    finite = mx.isfinite(sc_r)
    assert mx.max(mx.abs(mx.where(finite, sc_k - sc_r, 0.0))).item() < 1e-3


def test_native_neon_argmax():
    assert native_available()
    rng = np.random.default_rng(9)
    arr = rng.standard_normal(262144).astype(np.float32)
    arr[198765] = 42.5
    assert fast_argmax_f32(arr) == 198765


# ---------------------------------------------------------------------------
# Fused 2-stage affine lm_head + online (argmax, top1_prob)
# ---------------------------------------------------------------------------


def _quant_head(vocab: int, dim: int, bits: int, seed: int):
    mx.random.seed(seed)
    w = mx.random.normal((vocab, dim)).astype(mx.bfloat16) * 0.05
    wq, ws, wb = mx.quantize(w, group_size=64, bits=bits, mode="affine")
    mx.eval(wq, ws, wb)
    return wq, ws, wb


def _ref_head(x: mx.array, wq: mx.array, ws: mx.array, wb: mx.array, bits: int):
    """FP32 MLX reference: dequantized FP32 weights @ FP32 x -> (argmax, top1 softmax prob)."""
    # FP32 scales/biases so the dequantized weights are exact (bf16 dequantize would round them)
    wd = mx.dequantize(
        wq, ws.astype(mx.float32), wb.astype(mx.float32), group_size=64, bits=bits, mode="affine"
    )
    xf = x.astype(mx.float32).reshape(-1, x.shape[-1])
    logits = xf @ wd.T
    ids = mx.argmax(logits, axis=-1)
    probs = mx.exp(mx.max(logits, axis=-1) - mx.logsumexp(logits, axis=-1))
    mx.eval(logits, ids, probs)
    return logits, ids, probs


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("compute_prob", [False, True])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
@pytest.mark.parametrize("vocab", [1003, 4099])
def test_fused_lm_head_argmax_parity(bits: int, m: int, compute_prob: bool, dtype, vocab: int):
    # vocab 1003 / 4099 are NOT multiples of 8/16/32/64 rows-per-threadgroup -> exercises tails
    dim = 320  # 5 groups of 64; not a multiple of 32 lanes * 8 elems -> partial lane loops
    wq, ws, wb = _quant_head(vocab, dim, bits, seed=100 + bits)
    for scale in (1.0, 12.0):  # flat softmax (p1 ~ 1e-3) and peaked softmax (p1 ~ O(1))
        mx.random.seed(7 * m + int(scale))
        x = (mx.random.normal((1, m, dim)) * scale).astype(dtype)
        ids, probs = fused_affine_lm_head_argmax(x, wq, ws, wb, bits=bits, compute_prob=compute_prob)
        mx.eval(ids, probs)
        _, ref_ids, ref_probs = _ref_head(x, wq, ws, wb, bits)
        assert ids.dtype == mx.int32 and ids.shape == (m,)
        assert probs.dtype == mx.float32 and probs.shape == (m,)
        assert ids.tolist() == ref_ids.tolist()
        if compute_prob:
            assert mx.max(mx.abs(probs - ref_probs)).item() < 1e-5
        else:
            assert probs.tolist() == [1.0] * m


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("m", [1, 4])
def test_fused_lm_head_argmax_ties_first_index_wins(bits: int, m: int):
    vocab, dim = 2051, 128
    wq, ws, wb = _quant_head(vocab, dim, bits, seed=31)
    mx.random.seed(32)
    x = mx.random.normal((1, m, dim)).astype(mx.float32)
    _, ref_ids, _ = _ref_head(x, wq, ws, wb, bits)
    win = int(ref_ids[0].item())
    # Bit-identical copies of the winning row: in another threadgroup (low & high), and the
    # adjacent row (same threadgroup / SIMD group) -> every row of x sees an exact tie.
    copies = sorted({3, win + 1 if win + 1 < vocab else win - 1, vocab - 1} - {win})
    sel = mx.array([win] * len(copies), dtype=mx.int32)
    dst = mx.array(copies, dtype=mx.int32)
    wq, ws, wb = mx.array(wq), mx.array(ws), mx.array(wb)
    wq[dst] = wq[sel]
    ws[dst] = ws[sel]
    wb[dst] = wb[sel]
    x = mx.broadcast_to(x[:, :1], (1, m, dim))  # same query for all M rows -> same winner
    logits, ref_ids, ref_probs = _ref_head(x, wq, ws, wb, bits)
    expected = min([win, *copies])
    assert ref_ids.tolist() == [expected] * m  # mx.argmax also returns the first max index
    for cp in (False, True):
        ids, probs = fused_affine_lm_head_argmax(x, wq, ws, wb, bits=bits, compute_prob=cp)
        mx.eval(ids, probs)
        assert ids.tolist() == [expected] * m
        if cp:
            assert mx.max(mx.abs(probs - ref_probs)).item() < 1e-5


def test_fused_lm_head_argmax_nan_rows_never_win():
    vocab, dim, bits = 777, 128, 8
    wq, ws, wb = _quant_head(vocab, dim, bits, seed=41)
    mx.random.seed(42)
    x = mx.random.normal((1, 2, dim)).astype(mx.float32)
    logits, ref_ids, _ = _ref_head(x, wq, ws, wb, bits)
    nan_rows = mx.array([0, int(ref_ids[0].item()), int(ref_ids[1].item()), vocab - 1], dtype=mx.int32)
    ws = mx.array(ws)
    ws[nan_rows] = mx.array(float("nan"), dtype=ws.dtype)
    logits, _, _ = _ref_head(x, wq, ws, wb, bits)
    masked = mx.where(mx.isnan(logits), -mx.inf, logits)
    exp_ids = mx.argmax(masked, axis=-1)
    exp_p = mx.exp(mx.max(masked, axis=-1) - mx.logsumexp(masked, axis=-1))
    for xm in (x[:, :1], x):
        mm = xm.shape[1]
        ids, probs = fused_affine_lm_head_argmax(xm, wq, ws, wb, bits=bits, compute_prob=True)
        mx.eval(ids, probs)
        assert ids.tolist() == exp_ids.tolist()[:mm]
        assert not mx.any(mx.isnan(probs)).item()
        assert mx.max(mx.abs(probs - exp_p[:mm])).item() < 1e-5


def test_fused_lm_head_argmax_full_vocab_and_input_shapes():
    # Real 262,144-token vocab (+3 tail rows) at a small width to keep the test fast
    vocab, dim, bits = 262_147, 128, 4
    wq, ws, wb = _quant_head(vocab, dim, bits, seed=51)
    mx.random.seed(52)
    x = (mx.random.normal((1, 4, dim)) * 8.0).astype(mx.bfloat16)
    _, ref_ids, ref_probs = _ref_head(x, wq, ws, wb, bits)
    ids, probs = fused_affine_lm_head_argmax(x, wq, ws, wb, bits=bits, compute_prob=True)
    assert ids.tolist() == ref_ids.tolist()
    assert mx.max(mx.abs(probs - ref_probs)).item() < 1e-5
    # 1-D [D] and 2-D [M, D] inputs (1-D used to be mis-read as M = D rows)
    ids1, p1 = fused_affine_lm_head_argmax(x[0, 0], wq, ws, wb, bits=bits, compute_prob=True)
    assert ids1.tolist() == ref_ids.tolist()[:1]
    assert abs(p1.item() - ref_probs[0].item()) < 1e-5
    ids2, _ = fused_affine_lm_head_argmax(x[0, :3], wq, ws, wb, bits=bits)
    assert ids2.tolist() == ref_ids.tolist()[:3]
    # float16 input
    ids3, _ = fused_affine_lm_head_argmax(x.astype(mx.float16), wq, ws, wb, bits=bits)
    _, ref3, _ = _ref_head(x.astype(mx.float16), wq, ws, wb, bits)
    assert ids3.tolist() == ref3.tolist()


def test_fused_lm_head_argmax_rejects_unsupported_shapes():
    wq, ws, wb = _quant_head(256, 128, 4, seed=61)
    with pytest.raises(ValueError):
        fused_affine_lm_head_argmax(mx.zeros((1, 5, 128)), wq, ws, wb, bits=4)  # M > 4
    with pytest.raises(ValueError):
        fused_affine_lm_head_argmax(mx.zeros((1, 1, 128)), wq, ws, wb, bits=2)  # bits
    with pytest.raises(ValueError):
        fused_affine_lm_head_argmax(mx.zeros((1, 1, 128)), wq, ws, wb, bits=8)  # bits/weight mismatch
    with pytest.raises(ValueError):
        fused_affine_lm_head_argmax(mx.zeros((2, 1, 128)), wq, ws, wb, bits=4)  # batch > 1


# ---------------------------------------------------------------------------
# Branchless two-pass 16-lane NEON argmax (sample_argmax_f32)
# ---------------------------------------------------------------------------


def _serial_argmax(a: np.ndarray) -> int:
    """Reference serial scan: strict '>' (first max wins, NaN never wins, NaN@0 keeps 0)."""
    best_i, best_v = 0, a[0]
    for i in range(1, a.size):
        if a[i] > best_v:
            best_v, best_i = a[i], i
    return best_i


@pytest.fixture(params=["native", "numpy"])
def argmax_impl(request, monkeypatch):
    if request.param == "native":
        assert native_available()
    else:
        monkeypatch.setattr(native_mod, "_get_lib", lambda: None)
    return fast_argmax_f32


def test_native_argmax_sizes_and_ties(argmax_impl):
    rng = np.random.default_rng(10)
    for n in [*range(1, 70), 127, 128, 129, 1000, 4095, 32769, 262143]:
        a = rng.standard_normal(n).astype(np.float32)
        assert argmax_impl(a) == _serial_argmax(a), n
        # Tie: same max at several positions (in the 16-lane body and the scalar tail)
        a = rng.integers(-3, 3, n).astype(np.float32)
        assert argmax_impl(a) == _serial_argmax(a), n
    a = np.zeros(262144, dtype=np.float32)
    assert argmax_impl(a) == 0  # all-equal -> first index
    a[[5, 17, 200_000]] = 1.0
    assert argmax_impl(a) == 5
    a = np.full(37, -np.inf, dtype=np.float32)
    assert argmax_impl(a) == 0
    a[36] = -1e30
    assert argmax_impl(a) == 36
    a = np.array([-0.0, 0.0, 0.0], dtype=np.float32)  # +0 == -0 -> first index
    assert argmax_impl(a) == 0


def test_native_argmax_nan_handling(argmax_impl):
    rng = np.random.default_rng(11)
    for n in (1, 7, 16, 17, 33, 262144):
        a = rng.standard_normal(n).astype(np.float32)
        a[0] = np.nan
        assert argmax_impl(a) == 0, n  # NaN at index 0 keeps 0
    for n in (2, 15, 16, 31, 48, 1001, 262144):
        a = rng.standard_normal(n).astype(np.float32)
        win = _serial_argmax(a)
        nan_pos = rng.choice(n, size=max(1, n // 7), replace=False)
        nan_pos = nan_pos[(nan_pos != win) & (nan_pos != 0)]
        a[nan_pos] = np.nan
        if win != n - 1:
            a[n - 1] = np.nan  # NaN in the scalar tail too
        exp = _serial_argmax(a)
        assert exp == win
        assert not np.isnan(a[exp])
        assert argmax_impl(a) == exp, n  # NaN never wins
    a = np.full(40, np.nan, dtype=np.float32)
    a[0] = -5.0
    assert argmax_impl(a) == 0
    a[39] = -4.0
    assert argmax_impl(a) == 39


def test_native_argmax_262k_vocab(argmax_impl):
    rng = np.random.default_rng(12)
    for pos in (0, 1, 15, 16, 131_071, 262_128, 262_143):
        a = rng.standard_normal(262_144).astype(np.float32)
        a[pos] = 42.5
        assert argmax_impl(a) == pos
        a[pos + 1 if pos + 1 < a.size else pos - 1] = 42.5  # later duplicate never wins over earlier
        assert argmax_impl(a) == min(pos, pos + 1 if pos + 1 < a.size else pos - 1)
    # bf16-like heavy ties with a non-contiguous / float64 input
    a = np.round(rng.standard_normal(262_144) * 4.0) / 4.0
    assert argmax_impl(a[::1]) == int(np.argmax(a.astype(np.float32)))
