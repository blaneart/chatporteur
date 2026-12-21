"""Custom Metal kernels for Gated DeltaProduct (GDP) rank-3 Householder linear attention.

Includes:
  1. Register-resident 8-lane-per-row GDP kernel (optimal for T=1 single-token decode)
  2. Token-blocked WY Householder solver (optimal for T>=2 prefill & speculative verify,
     tuned for Apple M4 Pro GPU core count with single-pass state snapshot capture for O(1) rollback)
  3. Fused 4-tap depthwise conv1d + SiLU kernel for T=1..8 decode/verify steps
  4. Pure-MLX FP32 reference implementation for exact parity verification
"""

from __future__ import annotations

from functools import lru_cache
import subprocess
from typing import Any

import mlx.core as mx

_GDP_TOKEN_BLOCK = 8
_GDP_ROWS_PER_GROUP = 16
_GDP_WY_GROUPS_PER_CORE = 5  # M4 Pro (20 cores) holds 24*4=96 groups cleanly (96 <= 100)


@lru_cache(maxsize=1)
def _gpu_cores() -> int:
    try:
        out = subprocess.check_output(
            ["ioreg", "-r", "-d", "1", "-c", "AGXAccelerator"],
            text=True,
            timeout=1.5,
        )
        for line in out.splitlines():
            if "gpu-core-count" in line:
                val = int(line.split("=")[-1].strip())
                if val > 0:
                    return val
    except Exception:
        pass
    return 20


# ---------------------------------------------------------------------------
# 1. Fused Depthwise Conv1d + SiLU (for decode & short verify T=1..8)
# ---------------------------------------------------------------------------

_FUSED_CONV1D_SILU_SOURCE = """
    // Vectorized 4-channel-per-thread depthwise causal conv1d + SiLU (C % 4 == 0).
    // conv_state: [B, K-1, C], x: [B, T, C], weight: [C, K] -> out: [B, T, C], new_state: [B, K-1, C]
    // Grid: (C/4, B, 1), threadgroup: (min(256, C/4), 1, 1)
    const uint c4 = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint C4 = uint(CHANNELS) / 4u;
    const uint T = uint(SEQ_LEN);
    constexpr uint K = uint(KERNEL_SIZE);
    constexpr uint KM1 = K - 1u;
    if (c4 >= C4) return;

    float4 w[K];
    #pragma unroll
    for (uint k = 0; k < K; ++k) {
        w[k] = float4(
            float(weight[(c4 * 4u + 0u) * K + k]),
            float(weight[(c4 * 4u + 1u) * K + k]),
            float(weight[(c4 * 4u + 2u) * K + k]),
            float(weight[(c4 * 4u + 3u) * K + k])
        );
    }

    const device vec<T_IO, 4>* st4 = reinterpret_cast<const device vec<T_IO, 4>*>(conv_state);
    const device vec<T_IO, 4>* x4 = reinterpret_cast<const device vec<T_IO, 4>*>(x);
    device vec<T_IO, 4>* out4 = reinterpret_cast<device vec<T_IO, 4>*>(out);
    device vec<T_IO, 4>* nst4 = reinterpret_cast<device vec<T_IO, 4>*>(new_state);

    float4 hist[KM1 + 8u];
    const uint sb = b * KM1 * C4 + c4;
    #pragma unroll
    for (uint k = 0; k < KM1; ++k) {
        hist[k] = float4(st4[sb + k * C4]);
    }
    const uint xb = b * T * C4 + c4;
    for (uint t = 0; t < T; ++t) {
        hist[KM1 + t] = float4(x4[xb + t * C4]);
    }

    for (uint t = 0; t < T; ++t) {
        float4 acc = float4(0.0f);
        #pragma unroll
        for (uint k = 0; k < K; ++k) {
            acc = fma(hist[t + k], w[k], acc);
        }
        float4 v = float4(vec<T_IO, 4>(acc));
        float4 s = v / (1.0f + metal::exp(-v));
        out4[xb + t * C4] = vec<T_IO, 4>(s);
    }

    #pragma unroll
    for (uint k = 0; k < KM1; ++k) {
        nst4[sb + k * C4] = vec<T_IO, 4>(hist[T + k]);
    }
"""


@lru_cache(maxsize=8)
def _get_conv1d_silu_kernel(kernel_size: int):
    return mx.fast.metal_kernel(
        name=f"mf_gdp_conv1d_silu_v4_k{kernel_size}",
        input_names=["conv_state", "x", "weight"],
        output_names=["out", "new_state"],
        source=_FUSED_CONV1D_SILU_SOURCE,
        ensure_row_contiguous=True,
    )


def fused_gdp_conv1d_silu(
    conv_state: mx.array,
    x: mx.array,
    weight: mx.array,
) -> tuple[mx.array, mx.array]:
    """Fused vectorized depthwise causal conv1d + SiLU for short T <= 8 steps."""
    batch, seq_len, channels = x.shape
    kernel_size = weight.shape[1]
    if (
        mx.default_device() != mx.gpu
        or seq_len > 8
        or channels % 4 != 0
        or kernel_size < 2
        or kernel_size > 8
    ):
        conv_in = mx.concatenate([conv_state, x], axis=1)
        new_state = conv_in[:, -(kernel_size - 1) :, :]
        w2 = weight.squeeze(-1)  # [C, K]
        acc = mx.zeros_like(x, dtype=mx.float32)
        for tap in range(kernel_size):
            acc = acc + conv_in[:, tap : tap + seq_len, :].astype(mx.float32) * w2[:, tap].astype(
                mx.float32
            )
        out = acc.astype(x.dtype)
        out = (out.astype(mx.float32) * mx.sigmoid(out.astype(mx.float32))).astype(x.dtype)
        return out, new_state

    kernel = _get_conv1d_silu_kernel(kernel_size)
    c4 = channels // 4
    tg_x = min(256, c4)
    grid_x = ((c4 + tg_x - 1) // tg_x) * tg_x
    out, new_state = kernel(
        inputs=[
            mx.contiguous(conv_state),
            mx.contiguous(x),
            mx.contiguous(weight.reshape(channels, kernel_size)),
        ],
        template=[
            ("T_IO", x.dtype),
            ("CHANNELS", channels),
            ("SEQ_LEN", seq_len),
            ("KERNEL_SIZE", kernel_size),
        ],
        grid=(grid_x, batch, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(batch, seq_len, channels), (batch, kernel_size - 1, channels)],
        output_dtypes=[x.dtype, x.dtype],
    )
    return out, new_state


# ---------------------------------------------------------------------------
# 2. Register-Resident 8-Lane-Per-Row GDP Kernel (decode T=1 & general fallback)
# ---------------------------------------------------------------------------

_GDP_METAL_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint row_in_sg = lane >> 3;
    uint rlane = lane & 7u;
    uint v_row = threadgroup_position_in_grid.y * 4u + row_in_sg;
    uint bh = threadgroup_position_in_grid.z;

    const uint T = q_shape[1];
    const uint HV = q_shape[2];
    const uint B_HV = q_shape[0] * HV;
    if (bh >= B_HV) return;

    uint b = bh / HV;
    uint h = bh % HV;

    const uint state_row_off = (bh * DV + v_row) * DK;
    float s[K_PER_LANE];
    for (uint c = 0; c < K_CHUNKS; ++c) {
        const uint base = state_row_off + c * 32u + rlane * 4u;
        s[c * 4 + 0] = state_in[base + 0];
        s[c * 4 + 1] = state_in[base + 1];
        s[c * 4 + 2] = state_in[base + 2];
        s[c * 4 + 3] = state_in[base + 3];
    }

    const float q_scale = rsqrt(float(DK));
    const float eps = 1e-6f;

    for (uint t = 0; t < T; ++t) {
        const uint bth = (b * T + t) * HV + h;
__MASK_CHECK__

        float g_val = g[bth];
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            s[ki] *= g_val;
        }

        for (uint m = 0; m < H_STEPS; ++m) {
            const uint bthm = bth * H_STEPS + m;
            const uint k_base = bthm * DK;
            float kv[K_PER_LANE];
            float k_sq = 0.0f;
            for (uint c = 0; c < K_CHUNKS; ++c) {
                const uint off = k_base + c * 32u + rlane * 4u;
                float k0 = float(k[off + 0]);
                float k1 = float(k[off + 1]);
                float k2 = float(k[off + 2]);
                float k3 = float(k[off + 3]);
                kv[c * 4 + 0] = k0;
                kv[c * 4 + 1] = k1;
                kv[c * 4 + 2] = k2;
                kv[c * 4 + 3] = k3;
                k_sq = fma(k0, k0, fma(k1, k1, fma(k2, k2, fma(k3, k3, k_sq))));
            }
            k_sq += simd_shuffle_xor(k_sq, 4);
            k_sq += simd_shuffle_xor(k_sq, 2);
            k_sq += simd_shuffle_xor(k_sq, 1);
            float k_inv = rsqrt(k_sq + eps);

            float pred = 0.0f;
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                kv[ki] *= k_inv;
                pred = fma(s[ki], kv[ki], pred);
            }
            pred += simd_shuffle_xor(pred, 4);
            pred += simd_shuffle_xor(pred, 2);
            pred += simd_shuffle_xor(pred, 1);

            float delta = beta[bthm] * (float(v[bthm * DV + v_row]) - pred);
            for (uint ki = 0; ki < K_PER_LANE; ++ki) {
                s[ki] = fma(delta, kv[ki], s[ki]);
            }
        }

        const uint q_base = bth * DK;
        float qv[K_PER_LANE];
        float q_sq = 0.0f;
        for (uint c = 0; c < K_CHUNKS; ++c) {
            const uint off = q_base + c * 32u + rlane * 4u;
            float q0 = float(q[off + 0]);
            float q1 = float(q[off + 1]);
            float q2 = float(q[off + 2]);
            float q3 = float(q[off + 3]);
            qv[c * 4 + 0] = q0;
            qv[c * 4 + 1] = q1;
            qv[c * 4 + 2] = q2;
            qv[c * 4 + 3] = q3;
            q_sq = fma(q0, q0, fma(q1, q1, fma(q2, q2, fma(q3, q3, q_sq))));
        }
        q_sq += simd_shuffle_xor(q_sq, 4);
        q_sq += simd_shuffle_xor(q_sq, 2);
        q_sq += simd_shuffle_xor(q_sq, 1);
        float q_inv = rsqrt(q_sq + eps) * q_scale;

        float acc = 0.0f;
        for (uint ki = 0; ki < K_PER_LANE; ++ki) {
            acc = fma(s[ki], qv[ki] * q_inv, acc);
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (rlane == 0) {
            y[bth * DV + v_row] = T_IO(acc);
        }
__STEP_STORE__
    }

__FINAL_STORE__
"""

_GDP_STEP_STORE = """
        {
            const uint step_row_off = (bth * DV + v_row) * DK;
            for (uint c = 0; c < K_CHUNKS; ++c) {
                const uint sbase = step_row_off + c * 32u + rlane * 4u;
                state_out[sbase + 0] = s[c * 4 + 0];
                state_out[sbase + 1] = s[c * 4 + 1];
                state_out[sbase + 2] = s[c * 4 + 2];
                state_out[sbase + 3] = s[c * 4 + 3];
            }
        }
"""

_GDP_FINAL_STORE = """
    for (uint c = 0; c < K_CHUNKS; ++c) {
        const uint base = state_row_off + c * 32u + rlane * 4u;
        state_out[base + 0] = s[c * 4 + 0];
        state_out[base + 1] = s[c * 4 + 1];
        state_out[base + 2] = s[c * 4 + 2];
        state_out[base + 3] = s[c * 4 + 3];
    }
"""

_GDP_MASK_CHECK = """
        if (!mask[b * T + t]) {
            if (rlane == 0) y[bth * DV + v_row] = T_IO(0.0f);
__MASK_STEP_STORE__
            continue;
        }
"""


@lru_cache(maxsize=32)
def _get_gdp_kernel(has_mask: bool, k_chunks: int, return_all_states: bool = False) -> Any:
    inputs = ["q", "k", "v", "g", "beta", "state_in"] + (["mask"] if has_mask else [])
    mask_code = (
        _GDP_MASK_CHECK.replace("__MASK_STEP_STORE__", _GDP_STEP_STORE if return_all_states else "")
        if has_mask
        else ""
    )
    source = (
        _GDP_METAL_SOURCE.replace("__MASK_CHECK__", mask_code)
        .replace("__STEP_STORE__", _GDP_STEP_STORE if return_all_states else "")
        .replace("__FINAL_STORE__", "" if return_all_states else _GDP_FINAL_STORE)
    )
    return mx.fast.metal_kernel(
        name=f"mf_gdp_recur8_m{int(has_mask)}_c{k_chunks}_a{int(return_all_states)}",
        input_names=inputs,
        output_names=["y", "state_out"],
        source=source,
    )


# ---------------------------------------------------------------------------
# 3. Token-Blocked WY Householder Rank-H Solver (T >= 2 prefill & verify)
# ---------------------------------------------------------------------------

def _gdp_wy_source(h_steps: int, return_all_states: bool) -> str:
    steps = range(h_steps)
    pairs = [(a, b) for a in steps for b in steps if a < b]
    sc_g = {pair: 2 * h_steps + 1 + i for i, pair in enumerate(pairs)}
    sc_gt = 2 * h_steps + 1 + len(pairs)
    sc_beta = sc_gt + 1
    sc_mask = sc_beta + h_steps
    n_sc = sc_mask + 1

    prework_decl = " ".join(
        [f"float n{m} = 0.0f, kq{m} = 0.0f;" for m in steps]
        + ["float nq = 0.0f;"]
        + [f"float g{a}{b} = 0.0f;" for a, b in pairs]
    )
    prework_body = "".join(
        [f"const float a{m} = float(k_s[r][{m}][c]);\n" for m in steps]
        + ["const float aq = float(q_s[r][c]);\n", "nq = fma(aq, aq, nq);\n"]
        + [f"n{m} = fma(a{m}, a{m}, n{m}); kq{m} = fma(a{m}, aq, kq{m});\n" for m in steps]
        + [f"g{a}{b} = fma(a{a}, a{b}, g{a}{b});\n" for a, b in pairs]
    )
    prework_sum = "".join(
        [f"n{m} = simd_sum(n{m}); kq{m} = simd_sum(kq{m});\n" for m in steps]
        + ["nq = simd_sum(nq);\n"]
        + [f"g{a}{b} = simd_sum(g{a}{b});\n" for a, b in pairs]
    )
    prework_store = "".join(
        [f"const float i{m} = rsqrt(n{m} + 1e-6f); sc_s[r][{m}] = i{m};\n" for m in steps]
        + [f"const float iq = rsqrt(nq + 1e-6f) * q_scale; sc_s[r][{h_steps}] = iq;\n"]
        + [f"sc_s[r][{h_steps + 1 + m}] = kq{m} * i{m} * iq;\n" for m in steps]
        + [f"sc_s[r][{sc_g[(a, b)]}] = g{a}{b} * i{a} * i{b};\n" for a, b in pairs]
        + [f"sc_s[r][{sc_gt}] = g[bth];\n"]
        + [f"sc_s[r][{sc_beta + m}] = beta[bth * {h_steps} + {m}];\n" for m in steps]
        + [f"sc_s[r][{sc_mask}] = MASK_VALUE;\n"]
    )

    def tg_vec(src: str) -> str:
        return f"float4(*(const threadgroup vec<T_IO, 4>*)(&{src}[4 * (seg + 8 * i)]))"

    dots = (
        "".join(f"float4 a{m} = 0.0f;\n" for m in steps)
        + "float4 aq = 0.0f;\nfor (int i = 0; i < 4; ++i) {\n"
        + "".join(f"a{m} = fma(st[i], {tg_vec(f'k_s[r][{m}]')}, a{m});\n" for m in steps)
        + f"aq = fma(st[i], {tg_vec('q_s[r]')}, aq);\n}}\n"
        + "".join(f"float d{m} = (a{m}.x + a{m}.y) + (a{m}.z + a{m}.w);\n" for m in steps)
        + "float dq = (aq.x + aq.y) + (aq.z + aq.w);\n"
    )
    reduce = "".join(
        "".join(f"d{m} += simd_shuffle_xor(d{m}, {lvl}); " for m in steps)
        + f"dq += simd_shuffle_xor(dq, {lvl});\n"
        for lvl in (4, 2, 1)
    )
    solve = "".join(
        f"const float u{m} = sc_s[r][{sc_beta + m}] * (v_s[r][{m}][rg] - gt * d{m} * sc_s[r][{m}]"
        + "".join(f" - sc_s[r][{sc_g[(a, m)]}] * u{a}" for a in range(m))
        + ");\n"
        for m in steps
    )
    out = (
        f"const float yv = gt * dq * sc_s[r][{h_steps}]"
        + "".join(f" + sc_s[r][{h_steps + 1 + m}] * u{m}" for m in steps)
        + ";\n"
        + "".join(f"const float c{m} = u{m} * sc_s[r][{m}];\n" for m in steps)
    )
    update = "st[i] * gt"
    for m in steps:
        update = f"fma(float4(c{m}), {tg_vec(f'k_s[r][{m}]')}, {update})"
    step_store = (
        """
            {
                device float4* s_step = (device float4*)(state_out
                    + ((((size_t)b * T + t0 + r) * HV + hv) * DV + dv0 + rg) * DK);
                for (int i = 0; i < 4; ++i) s_step[seg + 8 * i] = st[i];
            }"""
        if return_all_states
        else ""
    )
    final_store = (
        ""
        if return_all_states
        else """
    {
        device float4* s_out = (device float4*)(
            state_out + (((size_t)b * HV + hv) * DV + dv0 + rg) * DK);
        for (int i = 0; i < 4; ++i) s_out[seg + 8 * i] = st[i];
    }"""
    )
    return f"""
    constexpr int NT = DB * 8;
    constexpr int HS = {h_steps};
    const int tid = thread_position_in_threadgroup.x;
    const int hv = threadgroup_position_in_grid.y;
    const int b = threadgroup_position_in_grid.z;
    const int dv0 = threadgroup_position_in_grid.x * DB;
    const int rg = tid / 8;
    const int seg = tid % 8;
    const int sg = tid / 32;
    const int lane = tid % 32;
    const int T = q_shape[1];
    const int HV = q_shape[2];

    threadgroup T_IO k_s[TB][HS][DK];
    threadgroup T_IO q_s[TB][DK];
    threadgroup float v_s[TB][HS][DB];
    threadgroup float sc_s[TB][{n_sc}];
    threadgroup T_IO y_s[TB][DB];

    const size_t qrow = q_strides[1];
    const size_t krow = k_strides[1];
    const size_t vrow = v_strides[1];
    const size_t ksub = k_strides[3];
    const size_t vsub = v_strides[3];
    const size_t yrow = (size_t)HV * DV;
    const device T_IO* q_base = q + b * q_strides[0] + hv * q_strides[2];
    const device T_IO* k_base = k + b * k_strides[0] + hv * k_strides[2];
    const device T_IO* v_base = v + b * v_strides[0] + hv * v_strides[2] + dv0;
    device T_IO* y_base = y + ((size_t)b * T * HV + hv) * DV + dv0;

    float4 st[4];
    {{
        const device float4* s_in = (const device float4*)(
            state_in + (((size_t)b * HV + hv) * DV + dv0 + rg) * DK);
        for (int i = 0; i < 4; ++i) st[i] = s_in[seg + 8 * i];
    }}
    const float q_scale = rsqrt(float(DK));

    for (int t0 = 0; t0 < T; t0 += TB) {{
        const int tt = min(TB, T - t0);
        for (int p = tid; p < tt * (HS + 1) * (DK / 4); p += NT) {{
            const int r = p / ((HS + 1) * (DK / 4));
            const int which = (p % ((HS + 1) * (DK / 4))) / (DK / 4);
            const int c4 = p % (DK / 4);
            const size_t tok = (size_t)(t0 + r);
            if (which < HS) {{
                *(threadgroup vec<T_IO, 4>*)(&k_s[r][which][4 * c4]) =
                    *(const device vec<T_IO, 4>*)(k_base + tok * krow + which * ksub + 4 * c4);
            }} else {{
                *(threadgroup vec<T_IO, 4>*)(&q_s[r][4 * c4]) =
                    *(const device vec<T_IO, 4>*)(q_base + tok * qrow + 4 * c4);
            }}
        }}
        for (int p = tid; p < tt * HS * DB; p += NT) {{
            const int r = p / (HS * DB);
            const int m = (p % (HS * DB)) / DB;
            v_s[r][m][p % DB] = float(v_base[(size_t)(t0 + r) * vrow + m * vsub + p % DB]);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = sg; r < tt; r += NT / 32) {{
            {prework_decl}
            for (int c = lane; c < DK; c += 32) {{
{prework_body}
            }}
{prework_sum}
            if (lane == 0) {{
                const size_t bth = ((size_t)b * T + t0 + r) * HV + hv;
{prework_store}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < tt; ++r) {{
            if (sc_s[r][{sc_mask}] != 0.0f) {{
{dots}
{reduce}
                const float gt = sc_s[r][{sc_gt}];
{solve}
{out}
                for (int i = 0; i < 4; ++i) st[i] = {update};
                if (seg == 0) y_s[r][rg] = T_IO(yv);
            }} else if (seg == 0) {{
                y_s[r][rg] = T_IO(0.0f);
            }}{step_store}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int p = tid; p < tt * DB; p += NT) {{
            y_base[(size_t)(t0 + p / DB) * yrow + p % DB] = y_s[p / DB][p % DB];
        }}
    }}
{final_store}
"""


@lru_cache(maxsize=16)
def _gdp_wy_kernel(has_mask: bool, h_steps: int, return_all_states: bool):
    mask_value = "(mask[(size_t)b * T + t0 + r] ? 1.0f : 0.0f)" if has_mask else "1.0f"
    return mx.fast.metal_kernel(
        name=f"mf_gdp_wy_m{int(has_mask)}_h{h_steps}_a{int(return_all_states)}",
        input_names=["q", "k", "v", "g", "beta", "state_in"] + (["mask"] if has_mask else []),
        output_names=["y", "state_out"],
        source=_gdp_wy_source(h_steps, return_all_states).replace("MASK_VALUE", mask_value),
        ensure_row_contiguous=False,
    )


def _use_wy(batch: int, seq_len: int, n_heads: int, head_k: int, head_v: int) -> bool:
    if seq_len < 2 or head_k != 128 or head_v % _GDP_ROWS_PER_GROUP != 0:
        return False
    groups = batch * n_heads * (head_v // _GDP_ROWS_PER_GROUP)
    return groups <= _GDP_WY_GROUPS_PER_CORE * _gpu_cores()


def gdp_recurrence_ref(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
    return_all_states: bool = False,
) -> tuple[mx.array, mx.array]:
    """Pure-MLX FP32 reference implementation of Gated DeltaProduct recurrence."""
    batch, seq_len, n_heads, head_k = q.shape
    h_steps = k.shape[3]
    head_v = v.shape[-1]
    io_dtype = q.dtype
    scale = head_k**-0.5

    s = (
        mx.zeros((batch, n_heads, head_v, head_k), dtype=mx.float32)
        if state is None
        else state.astype(mx.float32)
    )
    q_f = q.astype(mx.float32)
    k_f = k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    g_f = g.astype(mx.float32)
    beta_f = beta.astype(mx.float32)

    q_f = q_f * mx.rsqrt(mx.sum(q_f * q_f, axis=-1, keepdims=True) + 1e-6) * scale
    k_f = k_f * mx.rsqrt(mx.sum(k_f * k_f, axis=-1, keepdims=True) + 1e-6)

    outs = []
    state_hist = [] if return_all_states else None
    for t in range(seq_len):
        s_prev = s
        s = s * g_f[:, t, :, None, None]
        for m in range(h_steps):
            km = k_f[:, t, :, m, :]
            vm = v_f[:, t, :, m, :]
            bm = beta_f[:, t, :, m]
            pred = mx.sum(s * km[:, :, None, :], axis=-1)
            delta = bm[:, :, None] * (vm - pred)
            s = s + delta[:, :, :, None] * km[:, :, None, :]
        qt = q_f[:, t, :, :]
        yt = mx.sum(s * qt[:, :, None, :], axis=-1)
        if mask is not None:
            mt = mask[:, t].astype(mx.bool_)[:, None, None]
            s = mx.where(mt[:, :, :, None], s, s_prev)
            yt = mx.where(mt, yt, mx.zeros_like(yt))
        outs.append(yt)
        if state_hist is not None:
            state_hist.append(s)

    final_state = mx.stack(state_hist, axis=1) if state_hist is not None else s
    return mx.stack(outs, axis=1).astype(io_dtype), final_state


def gdp_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state: mx.array | None = None,
    mask: mx.array | None = None,
    return_all_states: bool = False,
) -> tuple[mx.array, mx.array]:
    """Run Gated DeltaProduct recurrence on Apple Silicon Metal GPU."""
    batch, seq_len, n_heads, head_k = q.shape
    h_steps = k.shape[3]
    head_v = v.shape[-1]
    if head_k % 32 != 0 or head_v % 4 != 0 or mx.default_device() != mx.gpu:
        return gdp_recurrence_ref(
            q, k, v, g, beta, state=state, mask=mask, return_all_states=return_all_states
        )

    io_dtype = q.dtype
    state_in = (
        mx.zeros((batch, n_heads, head_v, head_k), dtype=mx.float32)
        if state is None
        else state.astype(mx.float32)
    )
    if _use_wy(batch, seq_len, n_heads, head_k, head_v):
        inputs = [
            q,
            k,
            v,
            mx.contiguous(g.astype(mx.float32)),
            mx.contiguous(beta.astype(mx.float32)),
            mx.contiguous(state_in),
        ]
        if mask is not None:
            inputs.append(mx.contiguous(mask.astype(mx.bool_)))
        return _gdp_wy_kernel(mask is not None, h_steps, return_all_states)(
            inputs=inputs,
            template=[
                ("T_IO", io_dtype),
                ("DK", head_k),
                ("DV", head_v),
                ("TB", _GDP_TOKEN_BLOCK),
                ("DB", _GDP_ROWS_PER_GROUP),
            ],
            grid=(8 * head_v, n_heads, batch),
            threadgroup=(8 * _GDP_ROWS_PER_GROUP, 1, 1),
            output_shapes=[
                (batch, seq_len, n_heads, head_v),
                (
                    (batch, seq_len, n_heads, head_v, head_k)
                    if return_all_states
                    else (batch, n_heads, head_v, head_k)
                ),
            ],
            output_dtypes=[io_dtype, mx.float32],
        )

    k_chunks = head_k // 32
    k_per_lane = head_k // 8
    has_mask = mask is not None
    inputs = [
        mx.contiguous(q),
        mx.contiguous(k),
        mx.contiguous(v),
        mx.contiguous(g.astype(mx.float32)),
        mx.contiguous(beta.astype(mx.float32)),
        mx.contiguous(state_in),
    ]
    if has_mask:
        inputs.append(mx.contiguous(mask.astype(mx.bool_)))
    return _get_gdp_kernel(has_mask, k_chunks, return_all_states=return_all_states)(
        inputs=inputs,
        template=[
            ("T_IO", io_dtype),
            ("DV", head_v),
            ("DK", head_k),
            ("H_STEPS", h_steps),
            ("K_PER_LANE", k_per_lane),
            ("K_CHUNKS", k_chunks),
        ],
        grid=(32, head_v // 4, batch * n_heads),
        threadgroup=(32, 1, 1),
        output_shapes=[
            (batch, seq_len, n_heads, head_v),
            (
                (batch, seq_len, n_heads, head_v, head_k)
                if return_all_states
                else (batch, n_heads, head_v, head_k)
            ),
        ],
        output_dtypes=[io_dtype, mx.float32],
    )
