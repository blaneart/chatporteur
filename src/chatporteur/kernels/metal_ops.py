"""Custom Apple Silicon Metal kernels for Mistral 5 (NemoChonk-Nano-95B-A7B).

All kernels run natively on Apple M4 Pro (non-NAX, G16S) as well as M5 Max:
  1. Single-pass wide-residual readout (+ dual mixer/shortcut) & RMSNorm
  2. Retention-discounted wide-residual stream write
  3. Mamba2-order grouped RMSNorm with SiLU gating (group_size=64)
  4. Fused tanh-clamped squared ReLU activation
  5. Fused 1-SIMD-group 512-expert sigmoid/softmax router + bias + top-k + optional top-p
  6. Fused 2-bit affine (group 64) switch_mlp.w1 + clamped ReLU2 (M4 Pro oQ2e hot path!)
  7. Fused 2-bit affine (group 64) switch_mlp.w2 + weighted top-k reduction (zero intermediate!)
  8. Fused 4-bit MXFP4 (group 32) switch_mlp.w1 + clamped ReLU2 (MTP & oQ4e hot path!)
  9. Fused 8-bit & 4-bit affine (group 64) decode lm_head (FP32 accumulation, M=1..6)
 10. Fused 2-stage 4/6/8-bit affine lm_head + online argmax / top-1 prob (M=1..4, zero logits DRAM)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

_KERNELS: dict[str, Any] = {}


def _get_kernel(
    name: str,
    inputs: list[str],
    outputs: list[str],
    source: str,
    *,
    header: str = "",
    ensure_row_contiguous: bool = True,
) -> Any:
    k = _KERNELS.get(name)
    if k is None:
        k = mx.fast.metal_kernel(
            name=name,
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=header,
            ensure_row_contiguous=ensure_row_contiguous,
        )
        _KERNELS[name] = k
    return k


# ---------------------------------------------------------------------------
# 1. Wide Residual Read + RMSNorm (single & dual) and Retention Write
# ---------------------------------------------------------------------------

_WIDE_READ_RMS_1PASS_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float factors[8];
    for (uint s = 0; s < S; ++s) {
        factors[s] = float(T_IO(1.0f / (1.0f + metal::exp(-read_logit[s]))));
    }

    const uint base = row * S * D;
    float m_buf[16];
    float sum_sq = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256u, ++k) {
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) {
            mix = fma(factors[s], float(streams[base + s * D + col]), mix);
        }
        float m_cast = float(T_IO(mix));
        m_buf[k] = m_cast;
        sum_sq = fma(m_cast, m_cast, sum_sq);
    }

    threadgroup float sg_sums[8];
    float sg_sum = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) sg_sums[tid >> 5] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8u) ? sg_sums[tid] : 0.0f;
    total = simd_sum(total);
    if (tid == 0u) sg_sums[0] = rsqrt(total / float(D) + eps[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];

    const uint out_base = row * D;
    k = 0;
    for (uint col = tid; col < D; col += 256u, ++k) {
        out[out_base + col] = T_IO(m_buf[k] * inv_rms * float(weight[col]));
    }
"""

_WIDE_READ2_RMS_1PASS_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];
    if (row >= N) return;

    float f1[8];
    float f2[8];
    for (uint s = 0; s < S; ++s) {
        f1[s] = float(T_IO(1.0f / (1.0f + metal::exp(-read_logit1[s]))));
        f2[s] = float(T_IO(1.0f / (1.0f + metal::exp(-read_logit2[s]))));
    }

    const uint base = row * S * D;
    float m1_buf[16];
    float m2_buf[16];
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256u, ++k) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint s = 0; s < S; ++s) {
            float xv = float(streams[base + s * D + col]);
            m1 = fma(f1[s], xv, m1);
            m2 = fma(f2[s], xv, m2);
        }
        float c1 = float(T_IO(m1));
        float c2 = float(T_IO(m2));
        m1_buf[k] = c1;
        m2_buf[k] = c2;
        sum_sq1 = fma(c1, c1, sum_sq1);
        sum_sq2 = fma(c2, c2, sum_sq2);
    }

    threadgroup float sg1[8];
    threadgroup float sg2[8];
    float s1 = simd_sum(sum_sq1);
    float s2 = simd_sum(sum_sq2);
    if ((tid & 31u) == 0u) {
        sg1[tid >> 5] = s1;
        sg2[tid >> 5] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot1 = (tid < 8u) ? sg1[tid] : 0.0f;
    float tot2 = (tid < 8u) ? sg2[tid] : 0.0f;
    tot1 = simd_sum(tot1);
    tot2 = simd_sum(tot2);
    if (tid == 0u) {
        sg1[0] = rsqrt(tot1 / float(D) + eps[0]);
        sg2[0] = rsqrt(tot2 / float(D) + eps[0]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv1 = sg1[0];
    const float inv2 = sg2[0];

    const uint out_base = row * D;
    k = 0;
    for (uint col = tid; col < D; col += 256u, ++k) {
        out1[out_base + col] = T_IO(m1_buf[k] * inv1 * float(weight1[col]));
        out2[out_base + col] = T_IO(m2_buf[k] * inv2 * float(weight2[col]));
    }
"""

_WIDE_WRITE_SOURCE = """
    const uint tid = thread_position_in_threadgroup.x;
    const uint col = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const uint N = streams_shape[0];
    const uint S = streams_shape[1];
    const uint D = streams_shape[2];

    threadgroup float w_sh[8];
    threadgroup float ret_sh[8];
    if (tid < S && S <= 8u) {
        const float mf = max_forget[0];
        w_sh[tid] = 2.0f / (1.0f + metal::exp(-write_logit[tid]));
        ret_sh[tid] = 1.0f - mf / (1.0f + metal::exp(retention_logit[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row >= N || col >= D) return;

    const float u = float(update[row * D + col]);
    const uint base = row * S * D + col;
    for (uint s = 0; s < S; ++s) {
        float x = float(streams[base + s * D]);
        out[base + s * D] = T_IO(fma(u, w_sh[s], x * ret_sh[s]));
    }
"""


def wide_read_rms_norm(
    streams: mx.array, read_logit: mx.array, weight: mx.array, eps: float
) -> mx.array:
    """Fused wide-residual stream readout + RMSNorm."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if mx.default_device() != mx.gpu or num_streams > 8 or hidden > 4096 or num_rows == 0:
        factors = mx.sigmoid(read_logit.astype(mx.float32)).astype(streams.dtype)
        mix = mx.sum(
            streams.astype(mx.float32) * factors.astype(mx.float32)[None, None, :, None],
            axis=-2,
        ).astype(streams.dtype)
        return mx.fast.rms_norm(mix, weight, eps)

    kernel = _get_kernel(
        "mf_wide_read_rms_1p",
        ["streams", "read_logit", "weight", "eps"],
        ["out"],
        _WIDE_READ_RMS_1PASS_SOURCE,
    )
    flat = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    (out,) = kernel(
        inputs=[
            flat,
            mx.contiguous(read_logit.astype(mx.float32)),
            mx.contiguous(weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, hidden)],
        output_dtypes=[streams.dtype],
    )
    return out.reshape(orig_shape[0], orig_shape[1], hidden)


def wide_read2_rms_norm(
    streams: mx.array,
    read_logit1: mx.array,
    weight1: mx.array,
    read_logit2: mx.array,
    weight2: mx.array,
    eps: float,
) -> tuple[mx.array, mx.array]:
    """Fused dual wide-residual readout + RMSNorm (mixer + MoE shortcut in one DRAM pass)."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if mx.default_device() != mx.gpu or num_streams > 8 or hidden > 4096 or num_rows == 0:
        return (
            wide_read_rms_norm(streams, read_logit1, weight1, eps),
            wide_read_rms_norm(streams, read_logit2, weight2, eps),
        )

    kernel = _get_kernel(
        "mf_wide_read2_rms_1p",
        ["streams", "read_logit1", "weight1", "read_logit2", "weight2", "eps"],
        ["out1", "out2"],
        _WIDE_READ2_RMS_1PASS_SOURCE,
    )
    flat = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    out1, out2 = kernel(
        inputs=[
            flat,
            mx.contiguous(read_logit1.astype(mx.float32)),
            mx.contiguous(weight1),
            mx.contiguous(read_logit2.astype(mx.float32)),
            mx.contiguous(weight2),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(256, num_rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(num_rows, hidden), (num_rows, hidden)],
        output_dtypes=[streams.dtype, streams.dtype],
    )
    out_shape = (orig_shape[0], orig_shape[1], hidden)
    return out1.reshape(out_shape), out2.reshape(out_shape)


def wide_write(
    streams: mx.array,
    update: mx.array,
    write_logit: mx.array,
    retention_logit: mx.array,
    max_forget: float,
) -> mx.array:
    """Fused retention-discounted wide-residual stream write."""
    orig_shape = streams.shape
    num_rows = orig_shape[0] * orig_shape[1]
    num_streams, hidden = orig_shape[2], orig_shape[3]
    if mx.default_device() != mx.gpu or num_streams > 8 or num_rows == 0:
        write_w = 2.0 * mx.sigmoid(write_logit.astype(mx.float32))
        retention = 1.0 - max_forget * mx.sigmoid(-retention_logit.astype(mx.float32))
        out = (
            streams.astype(mx.float32) * retention[None, None, :, None]
            + update.astype(mx.float32)[:, :, None, :] * write_w[None, None, :, None]
        )
        return out.astype(streams.dtype)

    kernel = _get_kernel(
        "mf_wide_write",
        ["streams", "update", "write_logit", "retention_logit", "max_forget"],
        ["out"],
        _WIDE_WRITE_SOURCE,
    )
    flat_s = mx.contiguous(streams.reshape(num_rows, num_streams, hidden))
    flat_u = mx.contiguous(update.reshape(num_rows, hidden))
    tg_x = min(256, hidden)
    grid_x = ((hidden + tg_x - 1) // tg_x) * tg_x
    (out,) = kernel(
        inputs=[
            flat_s,
            flat_u,
            mx.contiguous(write_logit.astype(mx.float32)),
            mx.contiguous(retention_logit.astype(mx.float32)),
            mx.array([max_forget], dtype=mx.float32),
        ],
        template=[("T_IO", streams.dtype)],
        grid=(grid_x, num_rows, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(num_rows, num_streams, hidden)],
        output_dtypes=[streams.dtype],
    )
    return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 2. Mamba2-order Grouped RMSNorm (group=64) & Clamped ReLU2
# ---------------------------------------------------------------------------

_RMS_NORM_GATED_64_SOURCE = """
    const uint lane = thread_position_in_grid.x;
    const uint g = thread_position_in_grid.y;
    const uint row = thread_position_in_grid.z;
    const uint N = x_shape[0];
    const uint G = x_shape[1];
    if (row >= N || g >= G) return;

    const uint base = (row * G + g) * 64u;
    const uint wbase = g * 64u;

    float x0 = float(x[base + lane]);
    float g0 = float(gate[base + lane]);
    float v0 = x0 * (g0 / (1.0f + metal::exp(-g0)));

    float x1 = float(x[base + lane + 32u]);
    float g1 = float(gate[base + lane + 32u]);
    float v1 = x1 * (g1 / (1.0f + metal::exp(-g1)));

    float sq = simd_sum(v0 * v0 + v1 * v1);
    float inv_rms = rsqrt(sq * (1.0f / 64.0f) + eps[0]);

    out[base + lane] = T_IO(v0 * inv_rms * float(weight[wbase + lane]));
    out[base + lane + 32u] = T_IO(v1 * inv_rms * float(weight[wbase + lane + 32u]));
"""

_CLAMPED_RELU2_SOURCE = """
    const uint idx = thread_position_in_grid.x;
    const uint total = x_shape[0];
    if (idx >= total) return;

    const float sc = clamp_scale[0];
    float xv = float(x[idx]);
    float clamped = float(T_IO(sc * metal::tanh(xv / sc)));
    float r = clamped > 0.0f ? clamped : 0.0f;
    out[idx] = T_IO(r * r);
"""


def rms_norm_gated_64(
    x: mx.array, gate: mx.array, weight: mx.array, eps: float
) -> mx.array:
    """Fused Mamba2-order grouped RMSNorm (group_size=64): rms_norm(x * silu(gate)) * w."""
    orig_shape = x.shape
    dim = orig_shape[-1]
    num_groups = dim // 64
    num_rows = x.size // dim
    if mx.default_device() != mx.gpu or dim % 64 != 0 or num_rows == 0:
        xf = x.astype(mx.float32) * (
            gate.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
        )
        xg = xf.reshape(*orig_shape[:-1], -1, 64)
        var = mx.mean(xg * xg, axis=-1, keepdims=True)
        normed = (xg * mx.rsqrt(var + eps)).reshape(orig_shape)
        return (normed * weight.astype(mx.float32)).astype(x.dtype)

    kernel = _get_kernel(
        "mf_rms_norm_gated_64",
        ["x", "gate", "weight", "eps"],
        ["out"],
        _RMS_NORM_GATED_64_SOURCE,
    )
    x_3d = mx.contiguous(x.reshape(num_rows, num_groups, 64))
    g_3d = mx.contiguous(gate.reshape(num_rows, num_groups, 64))
    tg_y = min(4, num_groups)
    grid_y = ((num_groups + tg_y - 1) // tg_y) * tg_y
    (out,) = kernel(
        inputs=[
            x_3d,
            g_3d,
            mx.contiguous(weight),
            mx.array([eps], dtype=mx.float32),
        ],
        template=[("T_IO", x.dtype)],
        grid=(32, grid_y, num_rows),
        threadgroup=(32, tg_y, 1),
        output_shapes=[(num_rows, num_groups, 64)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(orig_shape)


def clamped_relu2(x: mx.array, clamp_scale: float = 16.0) -> mx.array:
    """Fused tanh-clamped squared ReLU Metal kernel."""
    total = x.size
    if mx.default_device() != mx.gpu or total == 0:
        clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) / clamp_scale)).astype(x.dtype)
        relu = mx.maximum(clamped, 0)
        return relu * relu

    kernel = _get_kernel(
        "mf_clamped_relu2",
        ["x", "clamp_scale"],
        ["out"],
        _CLAMPED_RELU2_SOURCE,
    )
    tg = 256
    grid_x = ((total + tg - 1) // tg) * tg
    (out,) = kernel(
        inputs=[
            mx.contiguous(x.reshape(-1)),
            mx.array([clamp_scale], dtype=mx.float32),
        ],
        template=[("T_IO", x.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(total,)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(x.shape)


# ---------------------------------------------------------------------------
# 3. Fused 512-Expert Sigmoid/Softmax Router + Bias + Top-K + Optional Top-P
#    (Transferred and generalized from loop-engine's fused_router_topk)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _router_kernel(
    num_experts: int,
    top_k: int,
    sigmoid: bool,
    has_bias: bool,
    bias_on_logits: bool,
    norm_topk: bool,
    use_top_p: bool,
):
    per_lane = num_experts // 32
    score_expr = (
        "1.0f / (1.0f + metal::exp(-lv))"
        if sigmoid
        else "metal::exp(lv - row_max) * inv_sm_sum"
    )
    bias_key = (
        "(lv + b_val)"
        if (has_bias and bias_on_logits)
        else ("(sv + b_val)" if has_bias else "sv")
    )
    softmax_prep = (
        """
        float local_max = -INFINITY;
        for (uint j = 0; j < PL; ++j) {
            lvals[j] = float(logits[row * NE + lane + j * 32u]);
            local_max = max(local_max, lvals[j]);
        }
        float row_max = simd_max(local_max);
        float sm_sum = 0.0f;
        for (uint j = 0; j < PL; ++j) sm_sum += metal::exp(lvals[j] - row_max);
        float inv_sm_sum = 1.0f / simd_sum(sm_sum);
        """
        if not sigmoid
        else """
        for (uint j = 0; j < PL; ++j) {
            lvals[j] = float(logits[row * NE + lane + j * 32u]);
        }
        """
    )
    bias_load = "float b_val = bias[lane + j * 32u];" if has_bias else ""
    top_p_block = (
        """
        const float tp = params[1];
        const uint min_k = uint(params[2]);
        if (tp < 0.9999f) {
            float cum = 0.0f;
            float kept_sum = 0.0f;
            for (uint r = 0; r < K; ++r) {
                float p_norm = picked_scores[r] / denom;
                if (r >= min_k && cum >= tp) {
                    picked_scores[r] = 0.0f;
                } else {
                    cum += p_norm;
                    kept_sum += picked_scores[r];
                }
            }
            if (NORM_TOPK && kept_sum > 1e-20f) denom = kept_sum;
        }
        """
        if use_top_p
        else ""
    )
    source = f"""
        constexpr uint NE = {num_experts}u;
        constexpr uint PL = {per_lane}u;
        constexpr uint K = {top_k}u;
        constexpr bool NORM_TOPK = {"true" if norm_topk else "false"};
        const uint row = threadgroup_position_in_grid.y;
        const uint lane = thread_position_in_threadgroup.x;
        const float scale = params[0];

        float lvals[PL];
        {softmax_prep}
        float svals[PL];
        float kvals[PL];
        bool selected[PL];
        for (uint j = 0; j < PL; ++j) {{
            float lv = lvals[j];
            float sv = {score_expr};
            {bias_load}
            svals[j] = sv;
            kvals[j] = {bias_key};
            selected[j] = false;
        }}

        uint picked_ids[K];
        float picked_scores[K];
        float topk_sum = 0.0f;
        for (uint rank = 0; rank < K; ++rank) {{
            float best_k = -INFINITY;
            uint best_local_id = 0xffffffffu;
            float best_local_s = 0.0f;
            for (uint j = 0; j < PL; ++j) {{
                uint eid = lane + j * 32u;
                if (!selected[j]) {{
                    float kv = kvals[j];
                    if (kv > best_k || (kv == best_k && eid < best_local_id)) {{
                        best_k = kv;
                        best_local_id = eid;
                        best_local_s = svals[j];
                    }}
                }}
            }}
            float win_k = simd_max(best_k);
            uint win_id = simd_min(best_k == win_k ? best_local_id : 0xffffffffu);
            float win_s = simd_sum(best_local_id == win_id ? best_local_s : 0.0f);
            picked_ids[rank] = win_id;
            picked_scores[rank] = win_s;
            topk_sum += win_s;
            for (uint j = 0; j < PL; ++j) {{
                if (lane + j * 32u == win_id) selected[j] = true;
            }}
        }}

        float denom = NORM_TOPK ? max(topk_sum, 1e-20f) : 1.0f;
        {top_p_block}
        for (uint rank = lane; rank < K; rank += 32u) {{
            out_ids[row * K + rank] = int(picked_ids[rank]);
            out_weights[row * K + rank] = (picked_scores[rank] / denom) * scale;
        }}
    """
    inputs = ["logits", "bias", "params"] if has_bias else ["logits", "params"]
    return mx.fast.metal_kernel(
        name=(
            f"mf_router_e{num_experts}_k{top_k}_s{int(sigmoid)}"
            f"_b{int(has_bias)}_{int(bias_on_logits)}_n{int(norm_topk)}_p{int(use_top_p)}"
        ),
        input_names=inputs,
        output_names=["out_ids", "out_weights"],
        source=source,
        ensure_row_contiguous=True,
    )


def fused_router_topk(
    logits: mx.array,
    bias: mx.array | None,
    *,
    top_k: int = 10,
    routed_scaling_factor: float = 3.16,
    sigmoid: bool = True,
    bias_on_logits: bool = False,
    norm_topk_prob: bool = True,
    top_p: float = 1.0,
    min_k: int = 10,
) -> tuple[mx.array, mx.array]:
    """Fused router scoring + bias + exact top-k + renorm (+ optional device-side top-p).

    Accepts ``logits`` of shape ``[..., num_experts]``. Returns ``(indices [..., top_k] int32,
    weights [..., top_k] float32)`` ordered descending by routing key.
    """
    *lead, num_experts = logits.shape
    rows = logits.size // num_experts
    use_top_p = top_p < 0.9999 and min_k < top_k
    if (
        mx.default_device() != mx.gpu
        or num_experts % 32 != 0
        or num_experts > 1024
        or rows == 0
    ):
        lf = logits.astype(mx.float32)
        scores = mx.sigmoid(lf) if sigmoid else mx.softmax(lf, axis=-1)
        if bias is None:
            keys = scores
        else:
            keys = (lf if bias_on_logits else scores) + bias.astype(mx.float32)
        # Sort descending via argsort for deterministic ordering when top_p is active
        order = mx.argsort(-keys, axis=-1)[..., :top_k].astype(mx.int32)
        w = mx.take_along_axis(scores, order, axis=-1)
        if use_top_p:
            denom = mx.maximum(mx.sum(w, axis=-1, keepdims=True), 1e-20)
            probs = w / denom
            cum = mx.cumsum(probs, axis=-1) - probs
            rank = mx.arange(top_k, dtype=mx.int32)
            keep = (rank < min_k) | (cum < top_p)
            w = mx.where(keep, w, 0.0)
        if norm_topk_prob:
            w = w / mx.maximum(mx.sum(w, axis=-1, keepdims=True), 1e-20)
        return order, w * routed_scaling_factor

    flat_logits = mx.contiguous(logits.reshape(rows, num_experts).astype(mx.float32))
    params = mx.array([float(routed_scaling_factor), float(top_p), float(min_k)], dtype=mx.float32)
    kernel = _router_kernel(
        int(num_experts),
        int(top_k),
        bool(sigmoid),
        bias is not None,
        bool(bias_on_logits),
        bool(norm_topk_prob),
        bool(use_top_p),
    )
    inputs = (
        [flat_logits, mx.contiguous(bias.astype(mx.float32)), params]
        if bias is not None
        else [flat_logits, params]
    )
    ids, weights = kernel(
        inputs=inputs,
        grid=(32, rows, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, top_k), (rows, top_k)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return ids.reshape(*lead, top_k), weights.reshape(*lead, top_k)


# ---------------------------------------------------------------------------
# 4. Fused 2-Bit Affine (group 64) MoE W1 + Clamped ReLU2 & W2 + Weighted Sum
#    Engineered specifically for Apple M4 Pro on NemoChonk oQ2e-mtp!
# ---------------------------------------------------------------------------

_AFFINE2_RELU2_W1_SOURCE = """
    // 16 lanes per 4 output rows, float4 vectorized 2-bit unpack (zero scalar FMA chain).
    // Skips any slot whose score == 0.0f with zero DRAM reads (powers dynamic top-p!).
    // Grid: ((OUT_DIM / 4) * 16, N * K, 1), threadgroup: (64, 1, 1).
    const uint gid_x = thread_position_in_grid.x;
    const uint slot = thread_position_in_grid.y;
    const uint rlane = gid_x & 15u;
    const uint row0 = (gid_x >> 4) * 4u;
    if (row0 >= uint(OUT_DIM)) return;
    if (scores[slot] == 0.0f) return;

    const uint tok = slot / uint(TOP_K);
    const uint expert = uint(indices[slot]);
    const uint in_base = tok * uint(IN_DIM);
    const uint n_u32 = uint(N_U32);
    const uint n_grp = uint(N_GRP);
    const uint e_wbase = expert * uint(OUT_DIM);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint p = rlane; p < n_u32; p += 16u) {
        const uint g = p >> 2;
        const device vec<T_IO, 4>* x4 = reinterpret_cast<const device vec<T_IO, 4>*>(x + in_base + p * 16u);
        const float4 a0 = float4(x4[0]);
        const float4 a1 = float4(x4[1]);
        const float4 a2 = float4(x4[2]);
        const float4 a3 = float4(x4[3]);
        const float4 asum = (a0 + a1) + (a2 + a3);
        const float xsum = (asum.x + asum.y) + (asum.z + asum.w);

        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            const uint row = e_wbase + min(row0 + r, uint(OUT_DIM) - 1u);
            const uint w = weight[row * n_u32 + p];
            const float sc = float(scales[row * n_grp + g]);
            const float bi = float(biases[row * n_grp + g]);
            float4 d = a0 * float4(float(w & 3u), float((w >> 2u) & 3u), float((w >> 4u) & 3u), float((w >> 6u) & 3u));
            d = fma(a1, float4(float((w >> 8u) & 3u), float((w >> 10u) & 3u), float((w >> 12u) & 3u), float((w >> 14u) & 3u)), d);
            d = fma(a2, float4(float((w >> 16u) & 3u), float((w >> 18u) & 3u), float((w >> 20u) & 3u), float((w >> 22u) & 3u)), d);
            d = fma(a3, float4(float((w >> 24u) & 3u), float((w >> 26u) & 3u), float((w >> 28u) & 3u), float((w >> 30u) & 3u)), d);
            const float dot = (d.x + d.y) + (d.z + d.w);
            acc[r] = fma(dot, sc, fma(xsum, bi, acc[r]));
        }
    }

    const float lim = limit[0];
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        float val = acc[r];
        val += simd_shuffle_xor(val, 8u);
        val += simd_shuffle_xor(val, 4u);
        val += simd_shuffle_xor(val, 2u);
        val += simd_shuffle_xor(val, 1u);
        if (rlane == 0u && row0 + r < uint(OUT_DIM)) {
            float z = float(T_IO(val));
            z = float(T_IO(lim * metal::tanh(z / lim)));
            z = z > 0.0f ? z : 0.0f;
            out[slot * uint(OUT_DIM) + row0 + r] = T_IO(z * z);
        }
    }
"""


def fused_affine2_relu2_moe(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    indices: mx.array,
    clamp_scale: float = 16.0,
    scores: mx.array | None = None,
) -> mx.array:
    """Fused 2-bit affine group-64 SwitchLinear W1 + clamped ReLU2 (with zero-read top-p skip).

    Args:
        x: ``[B, T, in_dim]`` (in_dim % 64 == 0, e.g. 768)
        weight: ``[E, out_dim, in_dim // 16]`` uint32
        scales, biases: ``[E, out_dim, in_dim // 64]`` bf16/fp16
        indices: ``[B, T, K]`` int32
        scores: optional ``[B, T, K]`` float32; slots with ``score == 0`` skip DRAM reads!
    Returns:
        ``[B, T, K, out_dim]`` with clamped squared ReLU applied in registers.
    """
    *lead, in_dim = x.shape
    top_k = indices.shape[-1]
    out_dim = weight.shape[1]
    n_u32 = weight.shape[2]
    n_grp = scales.shape[2]
    n_tok = x.size // in_dim
    n_slots = n_tok * top_k
    sc_flat = (
        mx.contiguous(scores.reshape(n_slots).astype(mx.float32))
        if scores is not None
        else mx.ones((n_slots,), dtype=mx.float32)
    )

    kernel = _get_kernel(
        "mf_affine2_relu2_w1",
        ["x", "weight", "scales", "biases", "indices", "scores", "limit"],
        ["out"],
        _AFFINE2_RELU2_W1_SOURCE,
    )
    row_groups = (out_dim + 3) // 4
    (out,) = kernel(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            weight,
            scales,
            biases,
            mx.contiguous(indices.reshape(n_slots).astype(mx.int32)),
            sc_flat,
            mx.array([float(clamp_scale)], dtype=mx.float32),
        ],
        template=[
            ("T_IO", x.dtype),
            ("IN_DIM", in_dim),
            ("OUT_DIM", out_dim),
            ("N_U32", n_u32),
            ("N_GRP", n_grp),
            ("TOP_K", top_k),
        ],
        grid=(row_groups * 16, n_slots, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n_slots, out_dim)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(*lead, top_k, out_dim)


_AFFINE2_W2_WSUM_SOURCE = """
    // 32 lanes (1 SIMD group) compute 4 output rows with low register pressure (16 floats, no spill)
    // and float4 vectorized 2-bit unpack, fusing top-k weighted reduction across all active experts.
    // Skips any expert whose score == 0.0f (zero-DRAM-read dynamic top-p).
    // Grid: ((OUT_DIM / 4) * 32, N, 1), threadgroup: (64, 1, 1).
    const uint lane = thread_position_in_grid.x & 31u;
    const uint row0 = (thread_position_in_grid.x >> 5) * 4u;
    const uint tok = thread_position_in_grid.y;
    if (row0 >= uint(OUT_DIM)) return;

    const uint n_u32 = uint(N_U32);
    const uint n_grp = uint(N_GRP);
    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k = 0; k < uint(TOP_K); ++k) {
        const uint slot = tok * uint(TOP_K) + k;
        const float sc_k = scores[slot];
        if (sc_k == 0.0f) continue;
        const uint expert = uint(indices[slot]);
        const uint e_wbase = expert * uint(OUT_DIM);
        const uint h_base = slot * uint(IN_DIM);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint p = lane; p < n_u32; p += 32u) {
            const uint g = p >> 2;
            const device vec<T_IO, 4>* h4 = reinterpret_cast<const device vec<T_IO, 4>*>(h + h_base + p * 16u);
            const float4 a0 = float4(h4[0]);
            const float4 a1 = float4(h4[1]);
            const float4 a2 = float4(h4[2]);
            const float4 a3 = float4(h4[3]);
            const float4 asum = (a0 + a1) + (a2 + a3);
            const float xsum = (asum.x + asum.y) + (asum.z + asum.w);

            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                const uint row = e_wbase + min(row0 + r, uint(OUT_DIM) - 1u);
                const uint w = weight[row * n_u32 + p];
                const float sc = float(scales[row * n_grp + g]);
                const float bi = float(biases[row * n_grp + g]);
                float4 d = a0 * float4(float(w & 3u), float((w >> 2u) & 3u), float((w >> 4u) & 3u), float((w >> 6u) & 3u));
                d = fma(a1, float4(float((w >> 8u) & 3u), float((w >> 10u) & 3u), float((w >> 12u) & 3u), float((w >> 14u) & 3u)), d);
                d = fma(a2, float4(float((w >> 16u) & 3u), float((w >> 18u) & 3u), float((w >> 20u) & 3u), float((w >> 22u) & 3u)), d);
                d = fma(a3, float4(float((w >> 24u) & 3u), float((w >> 26u) & 3u), float((w >> 28u) & 3u), float((w >> 30u) & 3u)), d);
                const float dot = (d.x + d.y) + (d.z + d.w);
                acc[r] = fma(dot, sc, fma(xsum, bi, acc[r]));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            total[r] = fma(acc[r], sc_k, total[r]);
        }
    }

    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        float val = simd_sum(total[r]);
        if (lane == 0u && row0 + r < uint(OUT_DIM)) {
            out[tok * uint(OUT_DIM) + row0 + r] = T_IO(val);
        }
    }
"""


def fused_affine2_w2_weighted_sum(
    h: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    indices: mx.array,
    scores: mx.array,
) -> mx.array:
    """Fused 2-bit affine group-64 SwitchLinear W2 + weighted expert sum -> ``[B, T, out_dim]``."""
    *lead, top_k, in_dim = h.shape
    out_dim = weight.shape[1]
    n_u32 = weight.shape[2]
    n_grp = scales.shape[2]
    n_tok = h.size // (top_k * in_dim)

    kernel = _get_kernel(
        "mf_affine2_w2_wsum",
        ["h", "weight", "scales", "biases", "indices", "scores"],
        ["out"],
        _AFFINE2_W2_WSUM_SOURCE,
    )
    row_groups = (out_dim + 3) // 4
    (out,) = kernel(
        inputs=[
            mx.contiguous(h.reshape(n_tok * top_k, in_dim)),
            weight,
            scales,
            biases,
            mx.contiguous(indices.reshape(n_tok * top_k).astype(mx.int32)),
            mx.contiguous(scores.reshape(n_tok * top_k).astype(mx.float32)),
        ],
        template=[
            ("T_IO", h.dtype),
            ("IN_DIM", in_dim),
            ("OUT_DIM", out_dim),
            ("N_U32", n_u32),
            ("N_GRP", n_grp),
            ("TOP_K", top_k),
        ],
        grid=(row_groups * 32, n_tok, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n_tok, out_dim)],
        output_dtypes=[h.dtype],
    )
    return out.reshape(*lead, out_dim)


# ---------------------------------------------------------------------------
# 5. Fused 4-Bit MXFP4 (group 32) MoE W1 + Clamped ReLU2 (MTP & oQ4e, no NAX!)
# ---------------------------------------------------------------------------

_MXFP4_RELU2_W1_SOURCE = """
    const uint lane = thread_position_in_grid.x & 31u;
    const uint slot = thread_position_in_grid.y;
    const uint row0 = (thread_position_in_grid.x >> 5) * 4u;
    if (row0 >= uint(OUT_DIM)) return;

    const uint tok = slot / uint(TOP_K);
    const uint expert = uint(indices[slot]);
    const uint n_u32 = uint(N_U32);
    const uint n_grp = uint(N_GRP);
    const uint e_wbase = expert * uint(OUT_DIM);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint p = lane; p < n_u32; p += 32u) {
        float a[8];
        const uint a_off = tok * uint(IN_DIM) + p * 8u;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) a[i] = float(x[a_off + i]);
        const uint g = p >> 2;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            const uint row = e_wbase + min(row0 + r, uint(OUT_DIM) - 1u);
            const uint word = weight[row * n_u32 + p];
            const uint e = uint(scales[row * n_grp + g]);
            const float scale = as_type<float>(
                e == 0u ? 0x400000u : (e == 255u ? 0x7fc00000u : (e << 23u))
            );
            float d[8];
            #pragma unroll
            for (uint i = 0; i < 8u; ++i) {
                uint bits = word >> (4u * i);
                ushort h16 = ushort(((bits & 7u) << 9u) | ((bits & 8u) << 12u));
                d[i] = float(as_type<half>(h16) * half(16384.0h));
            }
            float dot = (a[0]*d[0] + a[1]*d[1] + a[2]*d[2] + a[3]*d[3])
                      + (a[4]*d[4] + a[5]*d[5] + a[6]*d[6] + a[7]*d[7]);
            acc[r] = fma(dot, scale, acc[r]);
        }
    }
    const float lim = limit[0];
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        float value = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < uint(OUT_DIM)) {
            float z = float(T_IO(value));
            z = float(T_IO(lim * metal::tanh(z / lim)));
            z = z > 0.0f ? z : 0.0f;
            out[slot * uint(OUT_DIM) + row0 + r] = T_IO(z * z);
        }
    }
"""


def fused_mxfp4_relu2_moe(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    indices: mx.array,
    clamp_scale: float = 16.0,
) -> mx.array:
    """Fused 4-bit MXFP4 group-32 SwitchLinear W1 + clamped ReLU2 (works on M4 Pro & M5 Max)."""
    *lead, in_dim = x.shape
    top_k = indices.shape[-1]
    out_dim = weight.shape[1]
    n_u32 = weight.shape[2]
    n_grp = scales.shape[2]
    n_tok = x.size // in_dim
    n_slots = n_tok * top_k

    kernel = _get_kernel(
        "mf_mxfp4_relu2_w1",
        ["x", "weight", "scales", "indices", "limit"],
        ["out"],
        _MXFP4_RELU2_W1_SOURCE,
    )
    row_groups = (out_dim + 3) // 4
    (out,) = kernel(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            weight,
            scales,
            mx.contiguous(indices.reshape(n_slots).astype(mx.int32)),
            mx.array([float(clamp_scale)], dtype=mx.float32),
        ],
        template=[
            ("T_IO", x.dtype),
            ("IN_DIM", in_dim),
            ("OUT_DIM", out_dim),
            ("N_U32", n_u32),
            ("N_GRP", n_grp),
            ("TOP_K", top_k),
        ],
        grid=(row_groups * 32, n_slots, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n_slots, out_dim)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(*lead, top_k, out_dim)


# ---------------------------------------------------------------------------
# 6. Fused 8-Bit and 4-Bit Affine (group 64) Decode LM Head (FP32 accum, M=1..6)
#    Runs natively on M4 Pro without NAX gate!
# ---------------------------------------------------------------------------

_AFFINE8_HEAD_SOURCE = """
    // x: [M, IN_DIM] fp32, weight: [V, IN_DIM/4] uint32, scales/biases: [V, IN_DIM/64] bf16/fp16
    const uint tid = thread_position_in_grid.x;
    const uint vocab = weight_shape[0];
    const uint n_u2 = uint(IN_DIM) / 8u;   // uint2 = 8 bytes = 8 8-bit weights
    const uint n_grp = uint(IN_DIM) / 64u;
    const device uint2* packed = (const device uint2*)weight;

    if constexpr (M == 1) {
        const uint lane = tid & 31u;
        const uint base = (tid >> 5) * 2u;
        if (base >= vocab) return;
        float acc[2] = {0.0f, 0.0f};
        for (uint p = lane; p < n_u2; p += 32u) {
            float a[8];
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                a[j] = x[p * 8u + j];
                sum += a[j];
            }
            const uint g = p >> 3;
            #pragma unroll
            for (uint r = 0; r < 2u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const uint2 u = packed[row * n_u2 + p];
                float dot = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    dot = fma(a[j], float((u[j >> 2] >> (8u * (j & 3u))) & 255u), dot);
                }
                const uint g_off = row * n_grp + g;
                acc[r] = fma(float(scales[g_off]), dot, fma(float(biases[g_off]), sum, acc[r]));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 2u; ++r) {
            float val = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) out[base + r] = val;
        }
    } else {
        const uint lane = tid & 7u;
        const uint row = tid >> 3;
        if (row >= vocab) return;
        float acc[M];
        #pragma unroll
        for (uint m = 0; m < M; ++m) acc[m] = 0.0f;
        for (uint g = lane; g < n_grp; g += 8u) {
            const uint g_off = row * n_grp + g;
            const float sc = float(scales[g_off]);
            const float bi = float(biases[g_off]);
            for (uint p = 0; p < 8u; ++p) {
                const uint2 u = packed[g_off * 8u + p];
                float d[8];
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    d[j] = fma(sc, float((u[j >> 2] >> (8u * (j & 3u))) & 255u), bi);
                }
                const uint col_base = g * 64u + p * 8u;
                #pragma unroll
                for (uint m = 0; m < M; ++m) {
                    float dot = 0.0f;
                    const uint x_off = m * uint(IN_DIM) + col_base;
                    #pragma unroll
                    for (uint j = 0; j < 8u; ++j) dot = fma(x[x_off + j], d[j], dot);
                    acc[m] += dot;
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            float v = acc[m];
            v += simd_shuffle_down(v, 4u);
            v += simd_shuffle_down(v, 2u);
            v += simd_shuffle_down(v, 1u);
            if (lane == 0u) out[m * vocab + row] = v;
        }
    }
"""

_AFFINE4_HEAD_SOURCE = """
    // x: [M, IN_DIM] fp32, weight: [V, IN_DIM/8] uint32, scales/biases: [V, IN_DIM/64] bf16/fp16
    const uint tid = thread_position_in_grid.x;
    const uint vocab = weight_shape[0];
    const uint n_u32 = uint(IN_DIM) / 8u;
    const uint n_grp = uint(IN_DIM) / 64u;

    if constexpr (M == 1) {
        const uint lane = tid & 31u;
        const uint base = (tid >> 5) * 4u;
        if (base >= vocab) return;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint p = lane; p < n_u32; p += 32u) {
            float a[8];
            float sum = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                a[j] = x[p * 8u + j];
                sum += a[j];
            }
            const uint g = p >> 3;
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const uint u = weight[row * n_u32 + p];
                float dot = 0.0f;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    dot = fma(a[j], float((u >> (4u * j)) & 15u), dot);
                }
                const uint g_off = row * n_grp + g;
                acc[r] = fma(float(scales[g_off]), dot, fma(float(biases[g_off]), sum, acc[r]));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            float val = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) out[base + r] = val;
        }
    } else {
        const uint lane = tid & 7u;
        const uint row = tid >> 3;
        if (row >= vocab) return;
        float acc[M];
        #pragma unroll
        for (uint m = 0; m < M; ++m) acc[m] = 0.0f;
        for (uint g = lane; g < n_grp; g += 8u) {
            const uint g_off = row * n_grp + g;
            const float sc = float(scales[g_off]);
            const float bi = float(biases[g_off]);
            for (uint p = 0; p < 8u; ++p) {
                const uint u = weight[g_off * 8u + p];
                float d[8];
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    d[j] = fma(sc, float((u >> (4u * j)) & 15u), bi);
                }
                const uint col_base = g * 64u + p * 8u;
                #pragma unroll
                for (uint m = 0; m < M; ++m) {
                    float dot = 0.0f;
                    const uint x_off = m * uint(IN_DIM) + col_base;
                    #pragma unroll
                    for (uint j = 0; j < 8u; ++j) dot = fma(x[x_off + j], d[j], dot);
                    acc[m] += dot;
                }
            }
        }
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            float v = acc[m];
            v += simd_shuffle_down(v, 4u);
            v += simd_shuffle_down(v, 2u);
            v += simd_shuffle_down(v, 1u);
            if (lane == 0u) out[m * vocab + row] = v;
        }
    }
"""


def fused_affine_decode_head(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
) -> mx.array:
    """Fast FP32-accumulating 8-bit or 4-bit affine (g=64) lm_head for M=1..6 decode/verify."""
    rows, in_dim = x.shape[1], x.shape[2]
    vocab = weight.shape[0]
    if bits == 8:
        kernel = _get_kernel(
            "mf_affine8_head",
            ["x", "weight", "scales", "biases"],
            ["out"],
            _AFFINE8_HEAD_SOURCE,
        )
        grid_x = ((vocab + 1) // 2 * 32) if rows == 1 else (vocab * 8)
    elif bits == 4:
        kernel = _get_kernel(
            "mf_affine4_head",
            ["x", "weight", "scales", "biases"],
            ["out"],
            _AFFINE4_HEAD_SOURCE,
        )
        grid_x = ((vocab + 3) // 4 * 32) if rows == 1 else (vocab * 8)
    else:
        raise ValueError(f"Unsupported bits={bits}; expected 4 or 8")

    (out,) = kernel(
        inputs=[mx.contiguous(x.astype(mx.float32)), weight, scales, biases],
        template=[("M", rows), ("IN_DIM", in_dim)],
        grid=(grid_x, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, rows, vocab)],
        output_dtypes=[mx.float32],
    )
    return out


# ---------------------------------------------------------------------------
# 7. Fused 2-Stage LM Head + Online (Argmax, Top-1 Prob) — Zero 262k Logits DRAM!
#    Inspired by turbo-fieldfare's LMHeadChainInt4, generalized to 4/6/8-bit affine
#    group-64 weights with exact FP32 accumulation & M=1..4 weight reuse on M4 Pro.
# ---------------------------------------------------------------------------

# Shared online (max, first-argmax, sum_exp) state helpers. Semantics match a serial
# ``mx.argmax`` over the FP32 logits: ties resolve to the lowest index, NaN never wins,
# and ``-inf`` / tied values never produce ``exp(-inf - -inf) = NaN`` in the running sum.
_LMHEAD_HEADER = """
#define MF_AM_NONE 0xffffffffu

template <int PROB>
inline void mf_am_push(thread float& bv, thread uint& bi, thread float& bs, float v, uint i) {
    if (v != v) return;
    if (bi == MF_AM_NONE) { bv = v; bi = i; bs = 1.0f; return; }
    if (v > bv) {
        if (PROB == 1) bs = bs * metal::exp(bv - v) + 1.0f;
        bv = v; bi = i;
    } else {
        if (v == bv && i < bi) bi = i;
        if (PROB == 1) bs += (v == bv) ? 1.0f : metal::exp(v - bv);
    }
}

template <int PROB>
inline void mf_am_merge(thread float& bv, thread uint& bi, thread float& bs, float mv, uint mi, float ms) {
    if (mi == MF_AM_NONE) return;
    if (bi == MF_AM_NONE) { bv = mv; bi = mi; bs = ms; return; }
    if (mv > bv) {
        if (PROB == 1) bs = bs * metal::exp(bv - mv) + ms;
        bv = mv; bi = mi;
    } else {
        if (mv == bv && mi < bi) bi = mi;
        if (PROB == 1) bs += (mv == bv) ? ms : ms * metal::exp(mv - bv);
    }
}
"""

_LMHEAD_S1_M1_PROLOGUE = """
    // 64 threads/TG (2 SIMD groups). Reads bf16/fp16/fp32 x directly, exact FP32 accumulation,
    // online (argmax, max, sum_exp) without ever materializing logits in DRAM.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint vocab = weight_shape[0];
    const uint n_grp = uint(IN_DIM) / 64u;
    const device vec<T_IN, 4>* x4 = (const device vec<T_IN, 4>*)x;

    float best_v = -INFINITY;
    uint best_i = MF_AM_NONE;
    float online_sum = 0.0f;
"""

_LMHEAD_S1_M1_EPILOGUE = """
    threadgroup float tg_max[2];
    threadgroup uint tg_idx[2];
    threadgroup float tg_sum[2];
    if (lane == 0u) { tg_max[sg] = best_v; tg_idx[sg] = best_i; tg_sum[sg] = online_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fm = tg_max[0]; uint fi = tg_idx[0]; float fs = tg_sum[0];
        mf_am_merge<COMPUTE_PROB>(fm, fi, fs, tg_max[1], tg_idx[1], tg_sum[1]);
        part_max[tg_id] = fm;
        part_idx[tg_id] = int(fi);
        part_sum[tg_id] = fs;
    }
"""

_LMHEAD_S1_M1_Q4_SOURCE = (
    _LMHEAD_S1_M1_PROLOGUE
    + """
    const uint n_u32 = uint(IN_DIM) / 8u;
    const uint tg_row0 = tg_id * (uint(PASSES) * 8u);
    for (uint pass = 0; pass < uint(PASSES); ++pass) {
        const uint base = tg_row0 + (pass * 2u + sg) * 4u;
        if (base >= vocab) break;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint p = lane; p < n_u32; p += 32u) {
            const float4 a0 = float4(x4[p * 2u]);
            const float4 a1 = float4(x4[p * 2u + 1u]);
            const float4 s = a0 + a1;
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = p >> 3;
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const uint u = weight[row * n_u32 + p];
                const uint g_off = row * n_grp + g;
                float4 d = a0 * float4(float(u & 15u), float((u >> 4u) & 15u), float((u >> 8u) & 15u), float((u >> 12u) & 15u));
                d = fma(a1, float4(float((u >> 16u) & 15u), float((u >> 20u) & 15u), float((u >> 24u) & 15u), float((u >> 28u) & 15u)), d);
                const float dot = (d.x + d.y) + (d.z + d.w);
                acc[r] = fma(float(scales[g_off]), dot, fma(float(biases[g_off]), xsum, acc[r]));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            float val = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) {
                mf_am_push<COMPUTE_PROB>(best_v, best_i, online_sum, val, base + r);
            }
        }
    }
"""
    + _LMHEAD_S1_M1_EPILOGUE
)

_LMHEAD_S1_M1_Q6_SOURCE = (
    _LMHEAD_S1_M1_PROLOGUE
    + """
    const uint n_blk = uint(IN_DIM) / 16u;
    const uint n_u32 = n_blk * 3u;
    const uint tg_row0 = tg_id * (uint(PASSES) * 4u);
    for (uint pass = 0; pass < uint(PASSES); ++pass) {
        const uint base = tg_row0 + (pass * 2u + sg) * 2u;
        if (base >= vocab) break;
        float acc[2] = {0.0f, 0.0f};
        for (uint p = lane; p < n_blk; p += 32u) {
            const float4 a0 = float4(x4[p * 4u + 0u]);
            const float4 a1 = float4(x4[p * 4u + 1u]);
            const float4 a2 = float4(x4[p * 4u + 2u]);
            const float4 a3 = float4(x4[p * 4u + 3u]);
            const float4 s = (a0 + a1) + (a2 + a3);
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = p >> 2;
            const uint p3 = p * 3u;
            #pragma unroll
            for (uint r = 0; r < 2u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const uint woff = row * n_u32 + p3;
                const uint b0 = weight[woff];
                const uint b1 = weight[woff + 1u];
                const uint b2 = weight[woff + 2u];
                const uint g_off = row * n_grp + g;
                float4 d = a0 * float4(float(b0 & 63u), float((b0 >> 6u) & 63u), float((b0 >> 12u) & 63u), float((b0 >> 18u) & 63u));
                d = fma(a1, float4(float((b0 >> 24u) & 63u), float(((b0 >> 30u) | ((b1 & 15u) << 2u))), float((b1 >> 4u) & 63u), float((b1 >> 10u) & 63u)), d);
                d = fma(a2, float4(float((b1 >> 16u) & 63u), float((b1 >> 22u) & 63u), float(((b1 >> 28u) | ((b2 & 3u) << 4u))), float((b2 >> 2u) & 63u)), d);
                d = fma(a3, float4(float((b2 >> 8u) & 63u), float((b2 >> 14u) & 63u), float((b2 >> 20u) & 63u), float((b2 >> 26u) & 63u)), d);
                const float dot = (d.x + d.y) + (d.z + d.w);
                acc[r] = fma(float(scales[g_off]), dot, fma(float(biases[g_off]), xsum, acc[r]));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 2u; ++r) {
            float val = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) {
                mf_am_push<COMPUTE_PROB>(best_v, best_i, online_sum, val, base + r);
            }
        }
    }
"""
    + _LMHEAD_S1_M1_EPILOGUE
)

_LMHEAD_S1_M1_Q8_SOURCE = (
    _LMHEAD_S1_M1_PROLOGUE
    + """
    const uint n_u2 = uint(IN_DIM) / 8u;
    const device uchar4* wb = (const device uchar4*)weight;
    const uint tg_row0 = tg_id * (uint(PASSES) * 4u);
    for (uint pass = 0; pass < uint(PASSES); ++pass) {
        const uint base = tg_row0 + (pass * 2u + sg) * 2u;
        if (base >= vocab) break;
        float acc[2] = {0.0f, 0.0f};
        for (uint p = lane; p < n_u2; p += 32u) {
            const float4 a0 = float4(x4[p * 2u]);
            const float4 a1 = float4(x4[p * 2u + 1u]);
            const float4 s = a0 + a1;
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = p >> 3;
            #pragma unroll
            for (uint r = 0; r < 2u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const uint woff = row * (n_u2 * 2u) + p * 2u;
                const uint g_off = row * n_grp + g;
                float4 d = a0 * float4(wb[woff]);
                d = fma(a1, float4(wb[woff + 1u]), d);
                const float dot = (d.x + d.y) + (d.z + d.w);
                acc[r] = fma(float(scales[g_off]), dot, fma(float(biases[g_off]), xsum, acc[r]));
            }
        }
        #pragma unroll
        for (uint r = 0; r < 2u; ++r) {
            float val = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) {
                mf_am_push<COMPUTE_PROB>(best_v, best_i, online_sum, val, base + r);
            }
        }
    }
"""
    + _LMHEAD_S1_M1_EPILOGUE
)

_LMHEAD_S1_MULTI_PROLOGUE = """
    // 128 threads/TG (4 SIMD groups). Each dequantized weight is reused across all M rows.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint tg_id = threadgroup_position_in_grid.x;
    const uint vocab = weight_shape[0];
    const uint n_grp = uint(IN_DIM) / 64u;
    const device vec<T_IN, 4>* x4 = (const device vec<T_IN, 4>*)x;
    const uint x_stride4 = uint(IN_DIM) / 4u;

    float best_v[M];
    uint best_i[M];
    float best_s[M];
    #pragma unroll
    for (uint m = 0; m < M; ++m) { best_v[m] = -INFINITY; best_i[m] = MF_AM_NONE; best_s[m] = 0.0f; }
"""

_LMHEAD_S1_MULTI_EPILOGUE = """
    threadgroup float tg_max[4][M];
    threadgroup uint tg_idx[4][M];
    threadgroup float tg_sum[4][M];
    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0; m < M; ++m) { tg_max[sg][m] = best_v[m]; tg_idx[sg][m] = best_i[m]; tg_sum[sg][m] = best_s[m]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint num_tg = threadgroups_per_grid.x;
    if (tid < M) {
        float fm = tg_max[0][tid]; uint fi = tg_idx[0][tid]; float fs = tg_sum[0][tid];
        for (uint s = 1u; s < 4u; ++s) {
            mf_am_merge<COMPUTE_PROB>(fm, fi, fs, tg_max[s][tid], tg_idx[s][tid], tg_sum[s][tid]);
        }
        part_max[tid * num_tg + tg_id] = fm;
        part_idx[tid * num_tg + tg_id] = int(fi);
        part_sum[tid * num_tg + tg_id] = fs;
    }
"""

_LMHEAD_S1_MULTI_Q4_SOURCE = (
    _LMHEAD_S1_MULTI_PROLOGUE
    + """
    const uint n_u32 = uint(IN_DIM) / 8u;
    const uint tg_row0 = tg_id * (uint(PASSES) * 8u);
    for (uint pass = 0; pass < uint(PASSES); ++pass) {
        const uint base = tg_row0 + (pass * 4u + sg) * 2u;
        if (base >= vocab) break;
        float acc0[M];
        float acc1[M];
        #pragma unroll
        for (uint m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
        const uint row0 = base;
        const uint row1 = min(base + 1u, vocab - 1u);
        for (uint p = lane; p < n_u32; p += 32u) {
            const uint g = p >> 3;
            const uint u0 = weight[row0 * n_u32 + p];
            const float sc0 = float(scales[row0 * n_grp + g]);
            const float bi0 = float(biases[row0 * n_grp + g]);
            const float4 w0a = float4(float(u0 & 15u), float((u0 >> 4u) & 15u), float((u0 >> 8u) & 15u), float((u0 >> 12u) & 15u));
            const float4 w0b = float4(float((u0 >> 16u) & 15u), float((u0 >> 20u) & 15u), float((u0 >> 24u) & 15u), float((u0 >> 28u) & 15u));

            const uint u1 = weight[row1 * n_u32 + p];
            const float sc1 = float(scales[row1 * n_grp + g]);
            const float bi1 = float(biases[row1 * n_grp + g]);
            const float4 w1a = float4(float(u1 & 15u), float((u1 >> 4u) & 15u), float((u1 >> 8u) & 15u), float((u1 >> 12u) & 15u));
            const float4 w1b = float4(float((u1 >> 16u) & 15u), float((u1 >> 20u) & 15u), float((u1 >> 24u) & 15u), float((u1 >> 28u) & 15u));

            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                const uint xo = m * x_stride4 + p * 2u;
                const float4 a0 = float4(x4[xo]);
                const float4 a1 = float4(x4[xo + 1u]);
                const float4 s = a0 + a1;
                const float xsum = (s.x + s.y) + (s.z + s.w);
                float4 d0 = fma(a1, w0b, a0 * w0a);
                acc0[m] = fma(sc0, (d0.x + d0.y) + (d0.z + d0.w), fma(bi0, xsum, acc0[m]));
                float4 d1 = fma(a1, w1b, a0 * w1a);
                acc1[m] = fma(sc1, (d1.x + d1.y) + (d1.z + d1.w), fma(bi1, xsum, acc1[m]));
            }
        }
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            float v0 = simd_sum(acc0[m]);
            float v1 = simd_sum(acc1[m]);
            if (lane == 0u) {
                mf_am_push<COMPUTE_PROB>(best_v[m], best_i[m], best_s[m], v0, row0);
                if (base + 1u < vocab) mf_am_push<COMPUTE_PROB>(best_v[m], best_i[m], best_s[m], v1, row1);
            }
        }
    }
"""
    + _LMHEAD_S1_MULTI_EPILOGUE
)

_LMHEAD_S1_MULTI_Q6_SOURCE = (
    _LMHEAD_S1_MULTI_PROLOGUE
    + """
    const uint n_blk = uint(IN_DIM) / 16u;
    const uint n_u32 = n_blk * 3u;
    const uint tg_row0 = tg_id * (uint(PASSES) * 4u);
    for (uint pass = 0; pass < uint(PASSES); ++pass) {
        const uint row = tg_row0 + pass * 4u + sg;
        if (row >= vocab) break;
        float acc[M];
        #pragma unroll
        for (uint m = 0; m < M; ++m) acc[m] = 0.0f;
        for (uint p = lane; p < n_blk; p += 32u) {
            const uint g = p >> 2;
            const uint woff = row * n_u32 + p * 3u;
            const uint b0 = weight[woff];
            const uint b1 = weight[woff + 1u];
            const uint b2 = weight[woff + 2u];
            const float sc = float(scales[row * n_grp + g]);
            const float bi = float(biases[row * n_grp + g]);
            const float4 w0 = float4(float(b0 & 63u), float((b0 >> 6u) & 63u), float((b0 >> 12u) & 63u), float((b0 >> 18u) & 63u));
            const float4 w1 = float4(float((b0 >> 24u) & 63u), float(((b0 >> 30u) | ((b1 & 15u) << 2u))), float((b1 >> 4u) & 63u), float((b1 >> 10u) & 63u));
            const float4 w2 = float4(float((b1 >> 16u) & 63u), float((b1 >> 22u) & 63u), float(((b1 >> 28u) | ((b2 & 3u) << 4u))), float((b2 >> 2u) & 63u));
            const float4 w3 = float4(float((b2 >> 8u) & 63u), float((b2 >> 14u) & 63u), float((b2 >> 20u) & 63u), float((b2 >> 26u) & 63u));
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                const uint xo = m * x_stride4 + p * 4u;
                const float4 a0 = float4(x4[xo]);
                const float4 a1 = float4(x4[xo + 1u]);
                const float4 a2 = float4(x4[xo + 2u]);
                const float4 a3 = float4(x4[xo + 3u]);
                const float4 s = (a0 + a1) + (a2 + a3);
                const float xsum = (s.x + s.y) + (s.z + s.w);
                float4 d = fma(a3, w3, fma(a2, w2, fma(a1, w1, a0 * w0)));
                acc[m] = fma(sc, (d.x + d.y) + (d.z + d.w), fma(bi, xsum, acc[m]));
            }
        }
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            float v = simd_sum(acc[m]);
            if (lane == 0u) mf_am_push<COMPUTE_PROB>(best_v[m], best_i[m], best_s[m], v, row);
        }
    }
"""
    + _LMHEAD_S1_MULTI_EPILOGUE
)

_LMHEAD_S1_MULTI_Q8_SOURCE = (
    _LMHEAD_S1_MULTI_PROLOGUE
    + """
    const uint n_u2 = uint(IN_DIM) / 8u;
    const device uchar4* wb = (const device uchar4*)weight;
    const uint tg_row0 = tg_id * (uint(PASSES) * 4u);
    for (uint pass = 0; pass < uint(PASSES); ++pass) {
        const uint row = tg_row0 + pass * 4u + sg;
        if (row >= vocab) break;
        float acc[M];
        #pragma unroll
        for (uint m = 0; m < M; ++m) acc[m] = 0.0f;
        for (uint p = lane; p < n_u2; p += 32u) {
            const uint g = p >> 3;
            const uint woff = row * (n_u2 * 2u) + p * 2u;
            const float4 w0 = float4(wb[woff]);
            const float4 w1 = float4(wb[woff + 1u]);
            const float sc = float(scales[row * n_grp + g]);
            const float bi = float(biases[row * n_grp + g]);
            #pragma unroll
            for (uint m = 0; m < M; ++m) {
                const uint xo = m * x_stride4 + p * 2u;
                const float4 a0 = float4(x4[xo]);
                const float4 a1 = float4(x4[xo + 1u]);
                const float4 s = a0 + a1;
                const float xsum = (s.x + s.y) + (s.z + s.w);
                float4 d = fma(a1, w1, a0 * w0);
                acc[m] = fma(sc, (d.x + d.y) + (d.z + d.w), fma(bi, xsum, acc[m]));
            }
        }
        #pragma unroll
        for (uint m = 0; m < M; ++m) {
            float v = simd_sum(acc[m]);
            if (lane == 0u) mf_am_push<COMPUTE_PROB>(best_v[m], best_i[m], best_s[m], v, row);
        }
    }
"""
    + _LMHEAD_S1_MULTI_EPILOGUE
)

_LMHEAD_S2_REDUCE_SOURCE = """
    // One 256-thread TG per row m: merges all stage-1 partials (lowest index wins on ties).
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint m_idx = threadgroup_position_in_grid.y;
    const uint n_parts = part_max_shape[1];
    const uint base = m_idx * n_parts;

    float best_v = -INFINITY;
    uint best_i = MF_AM_NONE;
    float sum_e = 0.0f;
    for (uint i = tid; i < n_parts; i += 256u) {
        mf_am_merge<COMPUTE_PROB>(best_v, best_i, sum_e, part_max[base + i], uint(part_idx[base + i]), part_sum[base + i]);
    }

    const bool valid = best_i != MF_AM_NONE;
    const float sg_max = simd_max(valid ? best_v : -INFINITY);
    const bool at_max = valid && best_v == sg_max;
    const uint sg_idx = simd_min(at_max ? best_i : MF_AM_NONE);
    float sg_sum = 0.0f;
    if (COMPUTE_PROB == 1) {
        sg_sum = simd_sum(valid ? (at_max ? sum_e : sum_e * metal::exp(best_v - sg_max)) : 0.0f);
    }

    threadgroup float sh_max[8];
    threadgroup uint sh_idx[8];
    threadgroup float sh_sum[8];
    if (lane == 0u) { sh_max[sg] = sg_max; sh_idx[sg] = sg_idx; sh_sum[sg] = sg_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fm = -INFINITY; uint fi = MF_AM_NONE; float fs = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            mf_am_merge<COMPUTE_PROB>(fm, fi, fs, sh_max[s], sh_idx[s], sh_sum[s]);
        }
        out_idx[m_idx] = int(fi);
        out_prob[m_idx] = (COMPUTE_PROB == 1 && fs > 0.0f) ? (1.0f / fs) : 1.0f;
    }
"""

_LMHEAD_STAGE1 = {
    # (rows == 1, bits) -> (kernel name, source, rows per threadgroup per pass, threads per TG)
    (True, 4): ("mf_lmhead_s1_m1_q4", _LMHEAD_S1_M1_Q4_SOURCE, 8, 64),
    (True, 6): ("mf_lmhead_s1_m1_q6", _LMHEAD_S1_M1_Q6_SOURCE, 4, 64),
    (True, 8): ("mf_lmhead_s1_m1_q8", _LMHEAD_S1_M1_Q8_SOURCE, 4, 64),
    (False, 4): ("mf_lmhead_s1_multi_q4", _LMHEAD_S1_MULTI_Q4_SOURCE, 8, 128),
    (False, 6): ("mf_lmhead_s1_multi_q6", _LMHEAD_S1_MULTI_Q6_SOURCE, 4, 128),
    (False, 8): ("mf_lmhead_s1_multi_q8", _LMHEAD_S1_MULTI_Q8_SOURCE, 4, 128),
}


def fused_affine_lm_head_argmax(
    x: mx.array,
    weight: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    bits: int,
    compute_prob: bool = False,
) -> tuple[mx.array, mx.array]:
    """2-stage fused affine (g=64) lm_head + exact FP32 online (argmax, top1_prob).

    Never materializes the ``[M, vocab]`` logits tensor in DRAM. Supports ``bits in (4, 6, 8)``,
    ``M = 1..4`` rows (``M >= 2`` reuses every dequantized weight across rows) and optional
    ``compute_prob`` (exact online softmax top-1 probability). ``x`` may be ``[D]``, ``[M, D]``
    or ``[1, M, D]`` in float32 / bfloat16 / float16. Ties resolve to the lowest index and
    NaN logits never win, matching ``mx.argmax`` over finite FP32 logits.

    Returns ``(token_ids [M] int32, top1_probs [M] float32)``; probs are ``1.0`` when
    ``compute_prob`` is False.
    """
    if bits not in (4, 6, 8):
        raise ValueError(f"Unsupported bits={bits}; expected 4, 6, or 8")
    in_dim = int(x.shape[-1])
    if x.ndim == 3 and int(x.shape[0]) != 1:
        raise ValueError(f"fused_affine_lm_head_argmax supports batch=1 only, got x.shape={x.shape}")
    rows = int(x.size // in_dim) if in_dim > 0 else 0
    if not 1 <= rows <= 4:
        raise ValueError(f"fused_affine_lm_head_argmax supports M in 1..4 rows, got M={rows}")
    if in_dim % 64 != 0:
        raise ValueError(f"in_dim={in_dim} must be a multiple of the affine group size 64")
    vocab = int(weight.shape[0])
    if (
        weight.dtype != mx.uint32
        or weight.ndim != 2
        or int(weight.shape[1]) * 32 != in_dim * bits
        or tuple(scales.shape) != (vocab, in_dim // 64)
        or tuple(biases.shape) != (vocab, in_dim // 64)
    ):
        raise ValueError(
            f"weight/scales/biases shapes {weight.shape}/{scales.shape}/{biases.shape} do not match "
            f"a {bits}-bit affine group-64 [{vocab}, {in_dim}] matrix"
        )

    x_in = x.reshape(rows, in_dim)
    if x_in.dtype not in (mx.float32, mx.bfloat16, mx.float16):
        x_in = x_in.astype(mx.float32)
    x_in = mx.contiguous(x_in)
    prob = int(bool(compute_prob))

    name, source, rows_per_pass, threads = _LMHEAD_STAGE1[(rows == 1, bits)]
    passes = 2 if rows == 1 else 4
    rpg = passes * rows_per_pass
    num_tg = (vocab + rpg - 1) // rpg
    k1 = _get_kernel(
        name,
        ["x", "weight", "scales", "biases"],
        ["part_max", "part_idx", "part_sum"],
        source,
        header=_LMHEAD_HEADER,
    )
    template: list[tuple[str, Any]] = [("T_IN", x_in.dtype), ("IN_DIM", in_dim), ("PASSES", passes)]
    if rows > 1:
        template.append(("M", rows))
    template.append(("COMPUTE_PROB", prob))
    pm, pi, ps = k1(
        inputs=[x_in.reshape(in_dim) if rows == 1 else x_in, weight, scales, biases],
        template=template,
        grid=(num_tg * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, num_tg)] * 3,
        output_dtypes=[mx.float32, mx.int32, mx.float32],
    )
    k2 = _get_kernel(
        "mf_lmhead_s2_reduce",
        ["part_max", "part_idx", "part_sum"],
        ["out_idx", "out_prob"],
        _LMHEAD_S2_REDUCE_SOURCE,
        header=_LMHEAD_HEADER,
    )
    out_idx, out_prob = k2(
        inputs=[pm, pi, ps],
        template=[("COMPUTE_PROB", prob)],
        grid=(256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows,), (rows,)],
        output_dtypes=[mx.int32, mx.float32],
    )
    return out_idx, out_prob
