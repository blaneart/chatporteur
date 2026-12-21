"""Full NemoChonk-Nano-95B-A7B dimension Metal kernel microbenchmarks on Apple Silicon.

Measures exact wall-clock latency & effective DRAM bandwidth of every mistral-fast
custom Metal kernel against stock MLX at exact production shapes:
  - hidden_size = 3072, num_residual_streams = 3
  - GDP: 24 heads, dk=128, dv=64, H=3 Householder steps, conv_dim=16896
  - Latent MoE: 512 experts, top_k=10, latent=768 -> 4096 -> 768 (2-bit affine g=64 & MXFP4 g=32)
  - LM Head: vocab=262144 x 3072 (8-bit affine g=64 & 4-bit draft shadow)
  - Fused LM Head + online argmax/top1_prob: 4/6/8-bit, M=1..4 (zero 262k-logit DRAM write)
  - MQA + DSA: 16 Q heads, 1 KV head, head_dim=256, kv_len=4096, topk=2048
"""

from __future__ import annotations

import json
import statistics
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.switch_layers import QuantizedSwitchLinear

from mistral_fast.kernels import (
    clamped_relu2,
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
    quantize_kv_pair,
    split_mxfp4_bitplanes,
    tiered_mxfp4_relu2_moe,
    wide_read2_rms_norm,
)


def _time_ms(fn, *, warmup: int = 4, iters: int = 15) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times))


def run_all() -> dict:
    info = mx.device_info()
    print(f"Device: {info['device_name']} ({info['architecture']}), MLX {mx.__version__}\n")
    mx.random.seed(0)
    results = {}

    # 1. Dual Wide-Residual Read + RMSNorm (dim=3072, S=3)
    streams = mx.random.normal((1, 1, 3, 3072)).astype(mx.bfloat16)
    rl1, rl2 = mx.random.normal((3,)), mx.random.normal((3,))
    w1, w2 = mx.ones((3072,), dtype=mx.bfloat16), mx.ones((3072,), dtype=mx.bfloat16)

    def _stock_wide_read2():
        f1 = mx.sigmoid(rl1).astype(streams.dtype)
        m1 = mx.sum(streams.astype(mx.float32) * f1.astype(mx.float32)[None, None, :, None], axis=-2).astype(streams.dtype)
        f2 = mx.sigmoid(rl2).astype(streams.dtype)
        m2 = mx.sum(streams.astype(mx.float32) * f2.astype(mx.float32)[None, None, :, None], axis=-2).astype(streams.dtype)
        return mx.fast.rms_norm(m1, w1, 1e-5), mx.fast.rms_norm(m2, w2, 1e-5)

    t_stock = _time_ms(_stock_wide_read2)
    t_fused = _time_ms(lambda: wide_read2_rms_norm(streams, rl1, w1, rl2, w2, 1e-5))
    results["wide_read2_rms_3072_T1"] = {"stock_ms": t_stock, "fused_ms": t_fused, "speedup": t_stock / t_fused}

    # 2. 512-Expert Sigmoid Router Top-10 (dim=512, T=1 & T=4)
    for T in (1, 4):
        rlog = mx.random.normal((1, T, 512)).astype(mx.float32)
        rbias = mx.random.normal((512,)).astype(mx.float32) * 0.1

        def _stock_router(rlog=rlog, rbias=rbias):
            sc = mx.sigmoid(rlog)
            keys = sc + rbias
            inds = mx.argpartition(-keys, kth=9, axis=-1)[..., :10]
            wt = mx.take_along_axis(sc, inds, axis=-1)
            wt = (wt / mx.maximum(mx.sum(wt, axis=-1, keepdims=True), 1e-20)) * 3.16
            return inds, wt

        t_s = _time_ms(_stock_router)
        t_f = _time_ms(lambda rlog=rlog, rbias=rbias: fused_router_topk(rlog, rbias, top_k=10, routed_scaling_factor=3.16))
        results[f"router_512_top10_T{T}"] = {"stock_ms": t_s, "fused_ms": t_f, "speedup": t_s / t_f}

    # 3. 2-Bit Affine (g=64) Latent MoE: 512 experts, 768 -> 4096 -> 768, top_k=10 (oQ2e!)
    E, LAT, MID, K = 512, 768, 4096, 10
    sw1 = QuantizedSwitchLinear(LAT, MID, E, bias=False, group_size=64, bits=2, mode="affine")
    sw2 = QuantizedSwitchLinear(MID, LAT, E, bias=False, group_size=64, bits=2, mode="affine")
    mx.eval(sw1.parameters(), sw2.parameters())
    for T in (1, 4):
        x_m = mx.random.normal((1, T, LAT)).astype(mx.bfloat16)
        idx = mx.random.randint(0, E, (1, T, K)).astype(mx.int32)
        sc = mx.full((1, T, K), 0.316, dtype=mx.float32)

        def _stock_moe(x_m=x_m, idx=idx, sc=sc, sw1=sw1, sw2=sw2):
            h = sw1(mx.expand_dims(x_m, (-2, -3)), idx, sorted_indices=False)
            c = (16.0 * mx.tanh(h.astype(mx.float32) / 16.0)).astype(h.dtype)
            r = mx.maximum(c, 0)
            h = r * r
            y = sw2(h, idx, sorted_indices=False).squeeze(-2)
            return mx.sum(y * sc[..., None].astype(y.dtype), axis=-2)

        def _fused_moe(x_m=x_m, idx=idx, sc=sc, sw1=sw1, sw2=sw2):
            h = fused_affine2_relu2_moe(x_m, sw1.weight, sw1.scales, sw1.biases, idx, 16.0)
            return fused_affine2_w2_weighted_sum(h, sw2.weight, sw2.scales, sw2.biases, idx, sc)

        t_s = _time_ms(_stock_moe)
        t_f = _time_ms(_fused_moe)
        results[f"moe_affine2_512x768x4096_T{T}"] = {"stock_ms": t_s, "fused_ms": t_f, "speedup": t_s / t_f}

    # 4. MXFP4 (g=32) W1 + Clamped ReLU2 & Bit-Plane Tiered (MTP & oQ4e: 512 experts, 768 -> 4096)
    sw1m = QuantizedSwitchLinear(LAT, MID, E, bias=False, group_size=32, bits=4, mode="mxfp4")
    mx.eval(sw1m.parameters())
    b2, r2 = split_mxfp4_bitplanes(sw1m.weight)
    mx.eval(b2, r2)
    x_m1 = mx.random.normal((1, 1, LAT)).astype(mx.bfloat16)
    idx1 = mx.random.randint(0, E, (1, 1, K)).astype(mx.int32)
    tiers_4 = mx.array([[[2, 2, 2, 2, 1, 1, 1, 1, 1, 1]]], dtype=mx.uint8)

    def _stock_mxfp4(sw1m=sw1m):
        h = sw1m(mx.expand_dims(x_m1, (-2, -3)), idx1, sorted_indices=False)
        return clamped_relu2(h, 16.0)

    t_s = _time_ms(_stock_mxfp4)
    t_f = _time_ms(lambda sw1m=sw1m: fused_mxfp4_relu2_moe(x_m1, sw1m.weight, sw1m.scales, idx1, 16.0))
    t_bp = _time_ms(lambda sw1m=sw1m, b2=b2, r2=r2: tiered_mxfp4_relu2_moe(x_m1, b2, r2, sw1m.scales, idx1, tiers_4, 16.0))
    results["moe_mxfp4_w1_512x768x4096_T1"] = {
        "stock_ms": t_s,
        "fused_4b_ms": t_f,
        "bitplane_4full_6base_ms": t_bp,
        "speedup_exact": t_s / t_f,
        "speedup_bitplane": t_s / t_bp,
    }

    # 5. LM Head: vocab=262144 x dim=3072 (8-bit affine target & 4-bit affine draft shadow!)
    V, D = 262144, 3072
    head8 = nn.QuantizedLinear(D, V, bias=False, group_size=64, bits=8, mode="affine")
    head4 = nn.QuantizedLinear(D, V, bias=False, group_size=64, bits=4, mode="affine")
    mx.eval(head8.parameters(), head4.parameters())
    for M in (1, 4):
        xh = mx.random.normal((1, M, D)).astype(mx.float32)
        t_s8 = _time_ms(lambda xh=xh, h8=head8: h8(xh), warmup=2, iters=10)
        t_f8 = _time_ms(lambda xh=xh, h8=head8: fused_affine_decode_head(xh, h8.weight, h8.scales, h8.biases, bits=8), warmup=2, iters=10)
        t_f4 = _time_ms(lambda xh=xh, h4=head4: fused_affine_decode_head(xh, h4.weight, h4.scales, h4.biases, bits=4), warmup=2, iters=10)
        results[f"lm_head_262kx3072_M{M}"] = {
            "stock_8b_ms": t_s8,
            "fused_8b_ms": t_f8,
            "draft_4b_ms": t_f4,
            "speedup_8b": t_s8 / t_f8,
            "draft_4b_vs_8b": t_f8 / t_f4,
        }

    # 5b. Fused 2-stage lm_head + online (argmax, top1_prob): no [M, 262144] logits ever hit DRAM.
    #     Baseline = stock MLX FP32 quantized lm_head -> full logits -> mx.argmax (+ softmax top-1).
    head6 = nn.QuantizedLinear(D, V, bias=False, group_size=64, bits=6, mode="affine")
    mx.eval(head6.parameters())
    for bits, head in ((8, head8), (6, head6), (4, head4)):
        w_bytes = head.weight.nbytes + head.scales.nbytes + head.biases.nbytes
        for M in (1, 2, 3, 4):
            xa = mx.random.normal((1, M, D)).astype(mx.bfloat16)
            for prob in (False, True):

                def _stock_argmax(xa=xa, head=head, prob=prob):
                    lg = head(xa.astype(mx.float32))[0]
                    ids = mx.argmax(lg, axis=-1)
                    if prob:
                        return ids, mx.exp(mx.max(lg, axis=-1) - mx.logsumexp(lg, axis=-1))
                    return ids

                def _fused_argmax(xa=xa, head=head, bits=bits, prob=prob):
                    return fused_affine_lm_head_argmax(
                        xa, head.weight, head.scales, head.biases, bits=bits, compute_prob=prob
                    )

                t_s = _time_ms(_stock_argmax, warmup=3, iters=15)
                t_f = _time_ms(_fused_argmax, warmup=3, iters=15)
                results[f"lm_head_argmax_q{bits}_M{M}{'_prob' if prob else ''}"] = {
                    "stock_ms": t_s,
                    "fused_ms": t_f,
                    "speedup": t_s / t_f,
                    "fused_gbps": w_bytes / (t_f * 1e6),
                }
    del head6

    # 6. GDP Rank-3 Householder Recurrence + Conv1d+SiLU (24 heads, dk=128, dv=64, H=3)
    for T in (1, 4):
        q = mx.random.normal((1, T, 24, 128)).astype(mx.bfloat16)
        k = mx.random.normal((1, T, 24, 3, 128)).astype(mx.bfloat16)
        v = mx.random.normal((1, T, 24, 3, 64)).astype(mx.bfloat16)
        g = mx.full((1, T, 24), 0.95, dtype=mx.float32)
        beta = mx.full((1, T, 24, 3), 0.2, dtype=mx.float32)
        st0 = mx.zeros((1, 24, 64, 128), dtype=mx.float32)
        t_ref = _time_ms(lambda q=q, k=k, v=v, g=g, beta=beta, st0=st0: gdp_recurrence_ref(q, k, v, g, beta, state=st0))
        t_gpu = _time_ms(lambda q=q, k=k, v=v, g=g, beta=beta, st0=st0, T=T: gdp_recurrence(q, k, v, g, beta, state=st0, return_all_states=(T > 1)))
        results[f"gdp_householder3_24x128x64_T{T}"] = {"ref_ms": t_ref, "fused_ms": t_gpu, "speedup": t_ref / t_gpu}

    # 7. Fused Conv1d+SiLU (conv_dim=16896, K=4, T=1 & T=4)
    conv_w = mx.random.normal((16896, 4, 1)).astype(mx.bfloat16) * 0.1
    conv_layer = nn.Conv1d(16896, 16896, 4, groups=16896, bias=False)
    conv_layer.weight = conv_w
    for T in (1, 4):
        cs = mx.random.normal((1, 3, 16896)).astype(mx.bfloat16)
        cx = mx.random.normal((1, T, 16896)).astype(mx.bfloat16)
        t_s = _time_ms(lambda cs=cs, cx=cx: nn.silu(conv_layer(mx.concatenate([cs, cx], axis=1))))
        t_f = _time_ms(lambda cs=cs, cx=cx: fused_gdp_conv1d_silu(cs, cx, conv_w))
        results[f"gdp_conv1d_silu_16896_T{T}"] = {"stock_ms": t_s, "fused_ms": t_f, "speedup": t_s / t_f}

    # 8. MQA Split-K SDPA d=256 + DSA Indexer (kv_len=4096, topk=2048, 16 Q heads, 1 KV head)
    qk = mx.random.normal((1, 16, 1, 256)).astype(mx.bfloat16)
    kk = mx.random.normal((1, 1, 4096, 256)).astype(mx.bfloat16)
    vv = mx.random.normal((1, 1, 4096, 256)).astype(mx.bfloat16)
    topk_idx = mx.arange(2048, dtype=mx.int32)[None, None, :]
    kq8, ks8, vq8, vs8 = quantize_kv_pair(kk, vv, "q8")
    kq4, ks4, vq4, vs4 = quantize_kv_pair(kk, vv, "q4-adaptive")
    mx.eval(kq8, ks8, vq8, vs8, kq4, ks4, vq4, vs4)

    def _stock_sparse_gather():
        idx1 = topk_idx[:, 0, :]
        ksel = mx.take_along_axis(kk.squeeze(1), idx1[:, :, None], axis=1)[:, None, :, :]
        vsel = mx.take_along_axis(vv.squeeze(1), idx1[:, :, None], axis=1)[:, None, :, :]
        return mx.fast.scaled_dot_product_attention(qk, ksel, vsel, scale=256**-0.5)

    t_bf16 = _time_ms(_stock_sparse_gather)
    t_q8 = _time_ms(lambda: fused_mqa_quant_sdpa(qk, kq8, ks8, vq8, vs8, q_offset=4095, kv_len=4096, topk_idx=topk_idx))
    t_q4 = _time_ms(lambda: fused_mqa_quant_sdpa(qk, kq4, ks4, vq4, vs4, q_offset=4095, kv_len=4096, topk_idx=topk_idx))
    results["mqa_sparse_d256_kv4096_topk2048_T1"] = {
        "bf16_gather_ms": t_bf16,
        "q8_splitk_ms": t_q8,
        "q4_adapt_splitk_ms": t_q4,
        "speedup_q8": t_bf16 / t_q8,
        "speedup_q4": t_bf16 / t_q4,
    }

    # Print formatted table
    print(f"{'Kernel (Exact NemoChonk-Nano 95B Shapes)':42s} | {'Baseline ms':>11s} | {'Fused ms':>10s} | {'Speedup':>8s}")
    print("-" * 80)
    for name, r in results.items():
        if "stock_ms" in r and "fused_ms" in r:
            extra = f" ({r['fused_gbps']:.0f} GB/s)" if "fused_gbps" in r else ""
            print(f"{name:42s} | {r['stock_ms']:11.3f} | {r['fused_ms']:10.3f} | {r['speedup']:7.2f}x{extra}")
        elif "ref_ms" in r:
            print(f"{name:42s} | {r['ref_ms']:11.3f} | {r['fused_ms']:10.3f} | {r['speedup']:7.2f}x")
        elif "stock_8b_ms" in r:
            print(f"{name:42s} | {r['stock_8b_ms']:11.3f} | {r['fused_8b_ms']:10.3f} | {r['speedup_8b']:7.2f}x (4b draft: {r['draft_4b_ms']:.3f} ms, {r['draft_4b_vs_8b']:.2f}x)")
        elif "fused_4b_ms" in r:
            print(f"{name:42s} | {r['stock_ms']:11.3f} | {r['fused_4b_ms']:10.3f} | {r['speedup_exact']:7.2f}x (bitplane: {r['bitplane_4full_6base_ms']:.3f} ms, {r['speedup_bitplane']:.2f}x)")
        elif "bf16_gather_ms" in r:
            print(f"{name:42s} | {r['bf16_gather_ms']:11.3f} | {r['q8_splitk_ms']:10.3f} | {r['speedup_q8']:7.2f}x (Q4-adapt: {r['q4_adapt_splitk_ms']:.3f} ms, {r['speedup_q4']:.2f}x)")
    return results


if __name__ == "__main__":
    res = run_all()
    if "--json" in __import__("sys").argv:
        print("\n" + json.dumps(res, indent=2))
