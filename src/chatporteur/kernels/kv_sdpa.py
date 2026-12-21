"""Quantized KV (Q8 / adaptive Walsh-Hadamard-32 Q4), DSA indexer, and split-K MQA SDPA kernels.

Transfers loop-engine's Q8 & adaptive Hadamard-32 Q4 KV cache quantization and split-K
FlashDecoding SDPA directly to Mistral 5's NoPE MQA (n_kv_heads=1, n_heads=16, head_dim=256)
with optional direct DSA top-k sparse indexing (zero intermediate gather allocation!).
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
from mlx.core import fast

# ---------------------------------------------------------------------------
# 1. Symmetric Group-32 Q8 & Adaptive Scalar/Walsh-Hadamard-32 Q4 KV Quantization
# ---------------------------------------------------------------------------

_KV_HADAMARD_HEADER = """
inline float kv_hadamard_lane(float x, uint lane) {
    for (uint step = 1; step < 32; step *= 2) {
        float partner = simd_shuffle_xor(x, step);
        x = partner + ((lane & step) ? -x : x);
    }
    return x * 0.1767766952966369f;
}
"""


@lru_cache(maxsize=1)
def _kv_q8_pair_kernel():
    return fast.metal_kernel(
        "mf_kv_q8_quantize_pair",
        ["xk", "xv"],
        ["kq_out", "ks_out", "vq_out", "vs_out"],
        """
        const uint grp = thread_position_in_grid.x / 32u;
        const uint lane = thread_position_in_grid.x % 32u;
        const uint ng = uint(NUM_GROUPS);
        if (grp >= 2u * ng) return;
        const bool is_v = grp >= ng;
        const uint g = is_v ? (grp - ng) : grp;
        const uint idx = g * 32u + lane;
        const float v = is_v ? float(xv[idx]) : float(xk[idx]);
        const float amax = simd_max(metal::abs(v));
        const float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int qi = clamp(int(metal::rint(v * inv)), -127, 127);
        if (is_v) {
            vq_out[idx] = char(qi);
            if (lane == 0u) vs_out[g] = half(scale);
        } else {
            kq_out[idx] = char(qi);
            if (lane == 0u) ks_out[g] = half(scale);
        }
        """,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _kv_q4_pair_kernel():
    return fast.metal_kernel(
        "mf_kv_q4_adaptive_pair",
        ["xk", "xv"],
        ["k_packed", "k_scales", "v_packed", "v_scales"],
        """
        const uint total = uint(NUM_ELEMS);
        const uint gid = thread_position_in_grid.x;
        const bool is_v = gid >= total;
        const uint idx = is_v ? (gid - total) : gid;
        const uint lane = thread_index_in_simdgroup;
        float raw = is_v ? float(xv[idx]) : float(xk[idx]);
        float rotated = kv_hadamard_lane(raw, lane);
        float2 pair = float2(raw, rotated);
        float2 peak = float2(simd_max(abs(raw)), simd_max(abs(rotated)));
        float2 scale = max(float2(half2(peak / 7.0f)), float2(0x1p-24f));
        float2 codes = clamp(rint(pair / scale), -7.0f, 7.0f);
        float2 delta = pair - scale * codes;
        bool rotate = simd_sum(delta.y * delta.y) < simd_sum(delta.x * delta.x);
        uchar code = uchar((rotate ? codes.y : codes.x) + 8.0f);
        uchar other = simd_shuffle_xor(code, 1);
        if (is_v) {
            if ((lane & 1u) == 0u) v_packed[idx / 2u] = code | (other << 4u);
            if (lane == 0u) v_scales[idx / 32u] = half(rotate ? -scale.y : scale.x);
        } else {
            if ((lane & 1u) == 0u) k_packed[idx / 2u] = code | (other << 4u);
            if (lane == 0u) k_scales[idx / 32u] = half(rotate ? -scale.y : scale.x);
        }
        """,
        header=_KV_HADAMARD_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _kv_q4_unpack_kernel():
    return fast.metal_kernel(
        "mf_kv_q4_adaptive_unpack",
        ["packed", "scales"],
        ["out"],
        """
        const uint idx = thread_position_in_grid.x;
        const uint nibble = (packed[idx / 2u] >> ((idx & 1u) * 4u)) & 15u;
        float scale = float(scales[idx / 32u]);
        float x = (float(nibble) - 8.0f) * abs(scale);
        if (scale < 0.0f) x = kv_hadamard_lane(x, thread_index_in_simdgroup);
        out[idx] = T_OUT(x);
        """,
        header=_KV_HADAMARD_HEADER,
        ensure_row_contiguous=True,
    )


def quantize_kv_pair(k: mx.array, v: mx.array, mode: str):
    """Quantize matching (k, v) tensors [B, nk, T, D] (D % 32 == 0) in one GPU launch."""
    *lead, D = k.shape
    if D % 32 != 0:
        raise ValueError(f"Quantized KV requires head_dim % 32 == 0, got {D}")
    g = D // 32
    if mode == "q8":
        if mx.default_device() != mx.gpu:
            def _q8_cpu(x):
                xr = x.astype(mx.float32).reshape(*lead, g, 32)
                amax = mx.max(mx.abs(xr), axis=-1, keepdims=True)
                sc = mx.where(amax > 0, amax / 127.0, 1.0)
                q = mx.clip(mx.round(xr / sc), -127.0, 127.0).astype(mx.int8).reshape(*lead, D)
                return q, sc[..., 0].astype(mx.float16)
            kq, ks = _q8_cpu(k)
            vq, vs = _q8_cpu(v)
            return kq, ks, vq, vs
        total_groups = k.size // 32
        return _kv_q8_pair_kernel()(
            inputs=[mx.contiguous(k.astype(mx.float32)), mx.contiguous(v.astype(mx.float32))],
            template=[("NUM_GROUPS", total_groups)],
            grid=(2 * total_groups * 32, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(*lead, D), (*lead, g), (*lead, D), (*lead, g)],
            output_dtypes=[mx.int8, mx.float16, mx.int8, mx.float16],
        )
    if mode == "q4-adaptive":
        if mx.default_device() != mx.gpu:
            def _q4_cpu(x):
                grp = x.astype(mx.float32).reshape(*lead, g, 32)
                def enc(y):
                    peak = mx.max(mx.abs(y), axis=-1, keepdims=True)
                    sc = mx.maximum((peak / 7.0).astype(mx.float16).astype(mx.float32), 2.0**-24)
                    c = mx.clip(mx.round(y / sc), -7.0, 7.0)
                    err = mx.sum(mx.square(y - c * sc), axis=-1, keepdims=True)
                    return c, sc, err
                rc, rs, re = enc(grp)
                hc, hs, he = enc(mx.hadamard_transform(grp))
                rot = he < re
                codes = (mx.where(rot, hc, rc) + 8.0).astype(mx.uint8).reshape(*lead, D)
                packed = codes[..., ::2] | (codes[..., 1::2] << 4)
                ssc = mx.where(rot, -hs, rs)[..., 0].astype(mx.float16)
                return packed, ssc
            kq, ks = _q4_cpu(k)
            vq, vs = _q4_cpu(v)
            return kq, ks, vq, vs
        gk = mx.contiguous(k.astype(mx.float32).reshape(*lead, g, 32))
        gv = mx.contiguous(v.astype(mx.float32).reshape(*lead, g, 32))
        return _kv_q4_pair_kernel()(
            inputs=[gk, gv],
            template=[("NUM_ELEMS", k.size)],
            grid=(2 * k.size, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(*lead, D // 2), (*lead, g), (*lead, D // 2), (*lead, g)],
            output_dtypes=[mx.uint8, mx.float16, mx.uint8, mx.float16],
        )
    raise ValueError(f"Unsupported kv_quant={mode!r}")


def dequantize_kv(q: mx.array, scales: mx.array, *, dtype: mx.Dtype = mx.bfloat16) -> mx.array:
    """Dequantize Q8 (int8) or adaptive-Q4 (uint8) KV tensor back to ``dtype``."""
    if q.dtype == mx.int8:
        *lead, D = q.shape
        g = D // 32
        return (
            q.astype(mx.float32).reshape(*lead, g, 32) * scales.astype(mx.float32)[..., None]
        ).reshape(*lead, D).astype(dtype)
    shape = (*q.shape[:-1], q.shape[-1] * 2)
    if mx.default_device() == mx.gpu:
        return _kv_q4_unpack_kernel()(
            inputs=[mx.contiguous(q), mx.contiguous(scales)],
            template=[("T_OUT", dtype)],
            grid=(q.size * 2, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[shape],
            output_dtypes=[dtype],
        )[0]
    low, high = q & 15, q >> 4
    codes = mx.stack([low, high], axis=-1).reshape(*scales.shape, 32).astype(mx.float32) - 8.0
    groups = codes * mx.abs(scales.astype(mx.float32))[..., None]
    decoded = mx.where(scales[..., None] < 0, mx.hadamard_transform(groups), groups)
    return decoded.reshape(shape).astype(dtype)


# ---------------------------------------------------------------------------
# 2. Fused NoPE DSA Lightning Indexer Scores (4 heads x 128 dim)
# ---------------------------------------------------------------------------

_INDEXER_SCORES_H4_D128_SOURCE = """
    const uint lane = thread_position_in_threadgroup.x;
    const uint tile = threadgroup_position_in_grid.y;
    const uint bl = threadgroup_position_in_grid.z;
    const uint B = q_shape[0];
    const uint L = q_shape[1];
    const uint kv_len = k_shape[1];
    if (bl >= B * L) return;

    const uint b = bl / L;
    const uint l = bl % L;
    const uint k_start = tile * 16u;
    if (k_start >= kv_len) return;

    const uint q_pos = uint(q_offset[0]) + l;

    float q0[4], q1[4], q2[4], q3[4];
    const uint q_base = (bl * 4u) * 128u + lane * 4u;
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        q0[i] = float(q[q_base + 0u * 128u + i]);
        q1[i] = float(q[q_base + 1u * 128u + i]);
        q2[i] = float(q[q_base + 2u * 128u + i]);
        q3[i] = float(q[q_base + 3u * 128u + i]);
    }
    const float w0 = w[bl * 4u + 0u];
    const float w1 = w[bl * 4u + 1u];
    const float w2 = w[bl * 4u + 2u];
    const float w3 = w[bl * 4u + 3u];

    const uint k_end = min(k_start + 16u, kv_len);
    const uint k_batch_base = b * kv_len * 128u;
    const uint out_base = bl * kv_len;

    for (uint kp = k_start; kp < k_end; ++kp) {
        if (kp > q_pos) {
            if (lane == 0u) out[out_base + kp] = T_OUT(sentinel[0]);
            continue;
        }
        const uint k_off = k_batch_base + kp * 128u + lane * 4u;
        float k0 = float(k[k_off + 0u]);
        float k1 = float(k[k_off + 1u]);
        float k2 = float(k[k_off + 2u]);
        float k3 = float(k[k_off + 3u]);

        float d0 = simd_sum(fma(q0[0], k0, fma(q0[1], k1, fma(q0[2], k2, q0[3] * k3))));
        float d1 = simd_sum(fma(q1[0], k0, fma(q1[1], k1, fma(q1[2], k2, q1[3] * k3))));
        float d2 = simd_sum(fma(q2[0], k0, fma(q2[1], k1, fma(q2[2], k2, q2[3] * k3))));
        float d3 = simd_sum(fma(q3[0], k0, fma(q3[1], k1, fma(q3[2], k2, q3[3] * k3))));

        if (lane == 0u) {
            float sc = (d0 > 0.0f ? d0 : 0.0f) * w0
                     + (d1 > 0.0f ? d1 : 0.0f) * w1
                     + (d2 > 0.0f ? d2 : 0.0f) * w2
                     + (d3 > 0.0f ? d3 : 0.0f) * w3;
            out[out_base + kp] = T_OUT(sc);
        }
    }
"""


@lru_cache(maxsize=1)
def _indexer_kernel():
    return fast.metal_kernel(
        "mf_indexer_scores_h4_d128",
        ["q", "k", "w", "q_offset", "sentinel"],
        ["out"],
        _INDEXER_SCORES_H4_D128_SOURCE,
        ensure_row_contiguous=True,
    )


def indexer_scores_h4_d128(
    q_chunk: mx.array,
    k: mx.array,
    w_chunk: mx.array,
    q_offset: int,
    *,
    out_dtype: mx.Dtype = mx.float32,
    sentinel: float = -float("inf"),
) -> mx.array:
    """Fused NoPE DSA lightning indexer scores for H=4, D=128."""
    batch, lc, n_heads, head_dim = q_chunk.shape
    kv_len = k.shape[2]
    assert n_heads == 4 and head_dim == 128
    n_tiles = (kv_len + 15) // 16
    (out,) = _indexer_kernel()(
        inputs=[
            mx.contiguous(q_chunk),
            mx.contiguous(k.squeeze(1)),
            mx.contiguous(w_chunk.astype(mx.float32)),
            mx.array([q_offset], dtype=mx.int32),
            mx.array([sentinel], dtype=mx.float32),
        ],
        template=[("T_IO", q_chunk.dtype), ("T_OUT", out_dtype)],
        grid=(32, n_tiles, batch * lc),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, lc, kv_len)],
        output_dtypes=[out_dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 3. Split-K FlashDecoding MQA SDPA for head_dim=256 (Q8 & Q4-Adaptive, Dense & Sparse!)
# ---------------------------------------------------------------------------

_Q4_SDPA_HEADER = """
inline float4 kv_hadamard32(float4 x, uint lane) {
    float4 a = float4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
    x = float4(a.xy + a.zw, a.xy - a.zw);
    for (uint step = 1; step < 8; step *= 2) {
        float4 other = simd_shuffle_xor(x, step);
        x = other + ((lane & step) ? -x : x);
    }
    return x * 0.1767766952966369f;
}
inline float4 kv_unpack4(ushort word) {
    return float4(word & 15u, (word >> 4u) & 15u, (word >> 8u) & 15u, word >> 12u) - 8.0f;
}
"""


@lru_cache(maxsize=16)
def _mqa_quant_sdpa_split_kernel(q4: bool, sparse: bool, head_group: int, num_splits: int):
    """Split-K FlashDecoding for NoPE MQA head_dim=256 over Q8 or adaptive-Q4 KV.

    Each SIMD group processes ``head_group`` query heads simultaneously (sharing K/V loads!).
    Lane 0..31 handles 8 channels of D=256 via two float4 vectors:
      lo = channels [lane*4 .. lane*4+3]       (group g0 = lane >> 3 in 0..3)
      hi = channels [128+lane*4 .. 128+lane*4+3] (group g1 = 4 + (lane >> 3) in 4..7)
    """
    word = "ushort" if q4 else "char4"
    if q4:
        load_kv = """
            const float sk0 = float(k_s[ucol * 8u + g0]);
            const float sk1 = float(k_s[ucol * 8u + g1]);
            const float sv0 = float(v_s[ucol * 8u + g0]);
            const float sv1 = float(v_s[ucol * 8u + g1]);
            const float4 kk0 = kv_unpack4(kq_w[ucol * 64u + lane]) * abs(sk0);
            const float4 kk1 = kv_unpack4(kq_w[ucol * 64u + 32u + lane]) * abs(sk1);
            const float4 vv0 = kv_unpack4(vq_w[ucol * 64u + lane]) * abs(sv0);
            const float4 vv1 = kv_unpack4(vq_w[ucol * 64u + 32u + lane]) * abs(sv1);
            const bool kr0 = sk0 < 0.0f, kr1 = sk1 < 0.0f;
            const float vr0 = sv0 < 0.0f ? 1.0f : 0.0f;
            const float vr1 = sv1 < 0.0f ? 1.0f : 0.0f;
        """
    else:
        load_kv = """
            const float4 kk0 = float4(kq_w[ucol * 64u + lane]) * float(k_s[ucol * 8u + g0]);
            const float4 kk1 = float4(kq_w[ucol * 64u + 32u + lane]) * float(k_s[ucol * 8u + g1]);
            const float4 vv0 = float4(vq_w[ucol * 64u + lane]) * float(v_s[ucol * 8u + g0]);
            const float4 vv1 = float4(vq_w[ucol * 64u + 32u + lane]) * float(v_s[ucol * 8u + g1]);
        """

    col_fetch = (
        """
            const int raw_col = topk_idx[tok * uint(SPAN) + uint(step)];
            const bool valid = (raw_col >= 0 && raw_col <= q_pos);
            const uint ucol = valid ? uint(raw_col) : 0u;
        """
        if sparse
        else """
            const bool valid = (step <= q_pos);
            const uint ucol = valid ? uint(step) : 0u;
        """
    )

    inputs = ["q", "k_q", "k_s", "v_q", "v_s", "q_offset"] + (["topk_idx"] if sparse else [])
    return fast.metal_kernel(
        f"mf_mqa_d256_q{4 if q4 else 8}_sp{int(sparse)}_hg{head_group}_s{num_splits}",
        inputs,
        ["part_out", "part_m", "part_l"],
        f"""
        const uint lane = thread_position_in_threadgroup.x;
        const uint hg_id = threadgroup_position_in_grid.y;
        const uint split_tok = threadgroup_position_in_grid.z;
        const uint split_id = split_tok % {num_splits}u;
        const uint tok = split_tok / {num_splits}u;
        const uint NQ = uint(HEADS);
        const uint T = uint(TOKENS);
        const uint SPAN_U = uint(SPAN);
        constexpr uint HG = {head_group}u;
        const uint g0 = lane >> 3u;
        const uint g1 = g0 + 4u;
        const float scale = 0.0625f;  // 1 / sqrt(256)

        float4 q0[HG], q1[HG];
        {"float4 rq0[HG], rq1[HG];" if q4 else ""}
        float m_cur[HG], l_cur[HG];
        float4 acc0[HG], acc1[HG];
        {"float4 acc_r0[HG], acc_r1[HG];" if q4 else ""}
        #pragma unroll
        for (uint j = 0; j < HG; ++j) {{
            const uint h = min(hg_id * HG + j, NQ - 1u);
            const device float4* qh = reinterpret_cast<const device float4*>(q + (h * T + tok) * 256u);
            q0[j] = qh[lane] * scale;
            q1[j] = qh[32u + lane] * scale;
            {"rq0[j] = kv_hadamard32(q0[j], lane); rq1[j] = kv_hadamard32(q1[j], lane);" if q4 else ""}
            m_cur[j] = -INFINITY;
            l_cur[j] = 0.0f;
            acc0[j] = float4(0.0f);
            acc1[j] = float4(0.0f);
            {"acc_r0[j] = float4(0.0f); acc_r1[j] = float4(0.0f);" if q4 else ""}
        }}

        const int q_pos = q_offset[0] + int(tok);
        const int total_steps = int(SPAN_U);
        const int chunk = (total_steps + {num_splits} - 1) / {num_splits};
        const int c_lo = int(split_id) * chunk;
        const int c_hi = min(total_steps, c_lo + chunk);

        const device {word}* kq_w = reinterpret_cast<const device {word}*>(k_q);
        const device {word}* vq_w = reinterpret_cast<const device {word}*>(v_q);

        for (int step = c_lo; step < c_hi; ++step) {{
            {col_fetch}
            if (!valid) continue;
            {load_kv}
            #pragma unroll
            for (uint j = 0; j < HG; ++j) {{
                float sc = simd_sum(
                    dot({"kr0 ? rq0[j] : q0[j]" if q4 else "q0[j]"}, kk0)
                    + dot({"kr1 ? rq1[j] : q1[j]" if q4 else "q1[j]"}, kk1)
                );
                if (sc > m_cur[j] + 16.0f) {{
                    float resc = (m_cur[j] == -INFINITY) ? 0.0f : metal::exp(m_cur[j] - sc);
                    l_cur[j] *= resc;
                    acc0[j] *= resc;
                    acc1[j] *= resc;
                    {"acc_r0[j] *= resc; acc_r1[j] *= resc;" if q4 else ""}
                    m_cur[j] = sc;
                }}
                const float w = metal::exp(sc - m_cur[j]);
                l_cur[j] += w;
                {"acc_r0[j] = fma(vv0, float4(w * vr0), acc_r0[j]); acc_r1[j] = fma(vv1, float4(w * vr1), acc_r1[j]);" if q4 else ""}
                acc0[j] = fma(vv0, float4(w{" * (1.0f - vr0)" if q4 else ""}), acc0[j]);
                acc1[j] = fma(vv1, float4(w{" * (1.0f - vr1)" if q4 else ""}), acc1[j]);
            }}
        }}
        {"for (uint j = 0; j < HG; ++j) { acc0[j] += kv_hadamard32(acc_r0[j], lane); acc1[j] += kv_hadamard32(acc_r1[j], lane); }" if q4 else ""}

        #pragma unroll
        for (uint j = 0; j < HG; ++j) {{
            const uint h = hg_id * HG + j;
            if (h < NQ) {{
                const uint slot = (tok * {num_splits}u + split_id) * NQ + h;
                device float4* po = reinterpret_cast<device float4*>(part_out + slot * 256u);
                po[lane] = acc0[j];
                po[32u + lane] = acc1[j];
                if (lane == 0u) {{
                    part_m[slot] = m_cur[j];
                    part_l[slot] = l_cur[j];
                }}
            }}
        }}
        """,
        header=_Q4_SDPA_HEADER if q4 else "",
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=8)
def _mqa_d256_merge_kernel(num_splits: int):
    return fast.metal_kernel(
        f"mf_mqa_d256_merge_s{num_splits}",
        ["part_out", "part_m", "part_l"],
        ["out"],
        f"""
        const uint lane = thread_position_in_threadgroup.x;
        const uint h = threadgroup_position_in_grid.y;
        const uint tok = threadgroup_position_in_grid.z;
        const uint NQ = uint(HEADS);
        const uint T = uint(TOKENS);
        const uint pbase = tok * {num_splits}u * NQ;

        float m_all = -INFINITY;
        for (uint s = 0; s < {num_splits}u; ++s) {{
            m_all = max(m_all, part_m[pbase + s * NQ + h]);
        }}
        float l_all = 0.0f;
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        for (uint s = 0; s < {num_splits}u; ++s) {{
            const uint slot = pbase + s * NQ + h;
            const float ls = part_l[slot];
            if (ls > 0.0f) {{
                const float w = metal::exp(part_m[slot] - m_all);
                l_all += ls * w;
                const device float4* p4 = reinterpret_cast<const device float4*>(part_out + slot * 256u);
                acc0 = fma(p4[lane], float4(w), acc0);
                acc1 = fma(p4[32u + lane], float4(w), acc1);
            }}
        }}
        const float inv_l = l_all > 0.0f ? (1.0f / l_all) : 0.0f;
        device float4* o4 = reinterpret_cast<device float4*>(out + (h * T + tok) * 256u);
        o4[lane] = acc0 * inv_l;
        o4[32u + lane] = acc1 * inv_l;
        """,
        ensure_row_contiguous=True,
    )


def fused_mqa_quant_sdpa(
    q: mx.array,
    k_q: mx.array,
    k_s: mx.array,
    v_q: mx.array,
    v_s: mx.array,
    *,
    q_offset: int,
    kv_len: int,
    topk_idx: mx.array | None = None,
) -> mx.array:
    """Split-K FlashDecoding over Q8 or adaptive-Q4 MQA KV cache (n_kv_heads=1, head_dim=256).

    Supports both dense full attention (``topk_idx is None``) and direct DSA sparse top-k
    attention (``topk_idx`` shape ``[1, T, topk]``) with zero intermediate gather copy.
    """
    B, nq, T, D = q.shape
    assert B == 1 and D == 256 and k_q.shape[1] == 1
    q4 = k_q.dtype == mx.uint8
    sparse = topk_idx is not None
    span = int(topk_idx.shape[-1]) if topk_idx is not None else int(kv_len)
    num_splits = 4 if span <= 256 else (16 if span <= 1024 else 32)
    head_group = 4 if nq % 4 == 0 else 1

    inputs = [
        mx.contiguous(q.astype(mx.float32)),
        mx.contiguous(k_q[:, :, :kv_len, :]),
        mx.contiguous(k_s[:, :, :kv_len, :]),
        mx.contiguous(v_q[:, :, :kv_len, :]),
        mx.contiguous(v_s[:, :, :kv_len, :]),
        mx.array([q_offset], dtype=mx.int32),
    ]
    if topk_idx is not None:
        inputs.append(mx.contiguous(topk_idx.astype(mx.int32)))

    n_hg = (nq + head_group - 1) // head_group
    part_out, part_m, part_l = _mqa_quant_sdpa_split_kernel(q4, sparse, head_group, num_splits)(
        inputs=inputs,
        template=[("HEADS", nq), ("TOKENS", T), ("SPAN", span)],
        grid=(32, n_hg, num_splits * T),
        threadgroup=(32, 1, 1),
        output_shapes=[(T * num_splits, nq, 256), (T * num_splits, nq), (T * num_splits, nq)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _mqa_d256_merge_kernel(num_splits)(
        inputs=[part_out, part_m, part_l],
        template=[("HEADS", nq), ("TOKENS", T)],
        grid=(32, nq, T),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, nq, T, 256)],
        output_dtypes=[mx.float32],
    )
    return out.astype(q.dtype)
