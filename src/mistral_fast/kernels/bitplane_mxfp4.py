"""Progressive Bit-Plane MXFP4 MoE experts (transferred from loop-engine frontier.py).

Losslessly splits each 4-bit E2M1 nibble (b3, b2, b1, b0) in group-32 MXFP4 weights into:
  - 2-bit base plane (b3, b2): sign + magnitude tier (MMSE centroids +/-0.826, +/-3.583)
  - 2-bit refine plane (b1, b0): exact sub-tier refinement

Zero extra RAM (base + refine has identical byte size to packed MXFP4):
  - tier == 0: skip expert (0 DRAM reads)
  - tier == 1: read base plane only (~44% less weight bandwidth, 8.28 dB SNR / 0.923 cos)
  - tier == 2: read base + refine (100% bit-exact lossless MXFP4!)

Useful on MTP's MXFP4 experts and full oQ4e-mtp checkpoints.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

_BITPLANE_HEADER = """
inline float4 decode_base2_4(uint b8) {
    float4 w = select(
        float4(0.826f),
        float4(3.583f),
        bool4((b8 & 1u) != 0u, (b8 & 4u) != 0u, (b8 & 16u) != 0u, (b8 & 64u) != 0u)
    );
    return select(
        w,
        -w,
        bool4((b8 & 2u) != 0u, (b8 & 8u) != 0u, (b8 & 32u) != 0u, (b8 & 128u) != 0u)
    );
}

inline float4 decode_e2m1_4(uint b8, uint r8) {
    float4 r = float4(
        float(r8 & 3u),
        float((r8 >> 2u) & 3u),
        float((r8 >> 4u) & 3u),
        float((r8 >> 6u) & 3u)
    );
    float4 lo = 0.5f * r;
    float4 hi = select(2.0f + r, float4(6.0f), r == 3.0f);
    float4 w = select(
        lo,
        hi,
        bool4((b8 & 1u) != 0u, (b8 & 4u) != 0u, (b8 & 16u) != 0u, (b8 & 64u) != 0u)
    );
    return select(
        w,
        -w,
        bool4((b8 & 2u) != 0u, (b8 & 8u) != 0u, (b8 & 32u) != 0u, (b8 & 128u) != 0u)
    );
}

inline float decode_e8m0(uchar e) {
    return (e == 0u) ? as_type<float>(0x400000u)
                     : ((e == 255u) ? 0.0f : as_type<float>(uint(e) << 23u));
}
"""


@lru_cache(maxsize=1)
def _split_mxfp4_kernel():
    """Split packed MXFP4 uint32 [..., N_U32] (8 nibbles/u32) -> (base2, refine2) uint32 [..., N_U32/2]."""
    return mx.fast.metal_kernel(
        name="mf_split_mxfp4_bitplanes",
        input_names=["packed"],
        output_names=["base2", "refine2"],
        source="""
        const uint idx = thread_position_in_grid.x;
        const uint total_pairs = uint(TOTAL_PAIRS);
        if (idx >= total_pairs) return;
        const uint w0 = packed[idx * 2u];
        const uint w1 = packed[idx * 2u + 1u];
        uint b = 0u;
        uint r = 0u;
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            uint nib0 = (w0 >> (4u * i)) & 15u;
            b |= ((nib0 >> 2u) & 3u) << (2u * i);
            r |= (nib0 & 3u) << (2u * i);
        }
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            uint nib1 = (w1 >> (4u * i)) & 15u;
            b |= ((nib1 >> 2u) & 3u) << (16u + 2u * i);
            r |= (nib1 & 3u) << (16u + 2u * i);
        }
        base2[idx] = b;
        refine2[idx] = r;
        """,
        ensure_row_contiguous=True,
    )


def split_mxfp4_bitplanes(packed: mx.array) -> tuple[mx.array, mx.array]:
    """Losslessly split packed MXFP4 uint32 tensor [..., N_U32] into 2-bit base & refine planes."""
    *lead, n_u32 = packed.shape
    if n_u32 % 2 != 0:
        raise ValueError(f"Expected even uint32 count for bitplane split, got {n_u32}")
    out_shape = (*lead, n_u32 // 2)
    total_pairs = packed.size // 2
    if mx.default_device() != mx.gpu:
        p = packed.reshape(-1, 2)
        b = mx.zeros((total_pairs,), dtype=mx.uint32)
        r = mx.zeros((total_pairs,), dtype=mx.uint32)
        for i in range(8):
            nib0 = (p[:, 0] >> (4 * i)) & 15
            b = b | (((nib0 >> 2) & 3) << (2 * i))
            r = r | ((nib0 & 3) << (2 * i))
            nib1 = (p[:, 1] >> (4 * i)) & 15
            b = b | (((nib1 >> 2) & 3) << (16 + 2 * i))
            r = r | ((nib1 & 3) << (16 + 2 * i))
        return b.reshape(out_shape), r.reshape(out_shape)

    b, r = _split_mxfp4_kernel()(
        inputs=[mx.contiguous(packed.reshape(-1))],
        template=[("TOTAL_PAIRS", total_pairs)],
        grid=(((total_pairs + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(total_pairs,), (total_pairs,)],
        output_dtypes=[mx.uint32, mx.uint32],
    )
    return b.reshape(out_shape), r.reshape(out_shape)


@lru_cache(maxsize=1)
def _tiered_mxfp4_relu2_kernel():
    """Fused tiered-bit MXFP4 group-32 W1 + clamped ReLU2 (tier: 0=skip, 1=2bit base, 2=4bit exact)."""
    return mx.fast.metal_kernel(
        name="mf_tiered_mxfp4_relu2_w1",
        input_names=["x", "base2", "refine2", "scales", "indices", "tiers", "limit"],
        output_names=["out"],
        source="""
        const uint lane = thread_position_in_grid.x & 31u;
        const uint slot = thread_position_in_grid.y;
        const uint row0 = (thread_position_in_grid.x >> 5) * 4u;
        if (row0 >= uint(OUT_DIM)) return;

        const uint tier = uint(tiers[slot]);
        if (tier == 0u) {
            if (lane == 0u) {
                #pragma unroll
                for (uint r = 0; r < 4u; ++r) {
                    if (row0 + r < uint(OUT_DIM)) out[slot * uint(OUT_DIM) + row0 + r] = T_IO(0.0f);
                }
            }
            return;
        }

        const uint tok = slot / uint(TOP_K);
        const uint expert = uint(indices[slot]);
        const uint n_b2 = uint(N_B2);   // 16 weights per u32 -> 2 u32 per group of 32
        const uint n_grp = uint(N_GRP);
        const uint e_wbase = expert * uint(OUT_DIM);

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint p = lane; p < n_b2; p += 32u) {
            const uint a_off = tok * uint(IN_DIM) + p * 16u;
            float4 v0 = float4(float(x[a_off + 0]), float(x[a_off + 1]), float(x[a_off + 2]), float(x[a_off + 3]));
            float4 v1 = float4(float(x[a_off + 4]), float(x[a_off + 5]), float(x[a_off + 6]), float(x[a_off + 7]));
            float4 v2 = float4(float(x[a_off + 8]), float(x[a_off + 9]), float(x[a_off + 10]), float(x[a_off + 11]));
            float4 v3 = float4(float(x[a_off + 12]), float(x[a_off + 13]), float(x[a_off + 14]), float(x[a_off + 15]));
            const uint g = p >> 1;
            #pragma unroll
            for (uint r = 0; r < 4u; ++r) {
                const uint row = e_wbase + min(row0 + r, uint(OUT_DIM) - 1u);
                const uint bw = base2[row * n_b2 + p];
                const float sc = decode_e8m0(scales[row * n_grp + g]);
                float4 d;
                if (tier == 1u) {
                    d = v0 * decode_base2_4(bw & 0xFFu);
                    d = fma(v1, decode_base2_4((bw >> 8u) & 0xFFu), d);
                    d = fma(v2, decode_base2_4((bw >> 16u) & 0xFFu), d);
                    d = fma(v3, decode_base2_4(bw >> 24u), d);
                } else {
                    const uint rw = refine2[row * n_b2 + p];
                    d = v0 * decode_e2m1_4(bw & 0xFFu, rw & 0xFFu);
                    d = fma(v1, decode_e2m1_4((bw >> 8u) & 0xFFu, (rw >> 8u) & 0xFFu), d);
                    d = fma(v2, decode_e2m1_4((bw >> 16u) & 0xFFu, (rw >> 16u) & 0xFFu), d);
                    d = fma(v3, decode_e2m1_4(bw >> 24u, rw >> 24u), d);
                }
                acc[r] = fma(d.x + d.y + d.z + d.w, sc, acc[r]);
            }
        }
        const float lim = limit[0];
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            float val = simd_sum(acc[r]);
            if (lane == 0u && row0 + r < uint(OUT_DIM)) {
                float z = float(T_IO(val));
                z = float(T_IO(lim * metal::tanh(z / lim)));
                z = z > 0.0f ? z : 0.0f;
                out[slot * uint(OUT_DIM) + row0 + r] = T_IO(z * z);
            }
        }
        """,
        header=_BITPLANE_HEADER,
        ensure_row_contiguous=True,
    )


def tiered_mxfp4_relu2_moe(
    x: mx.array,
    base2: mx.array,
    refine2: mx.array,
    scales: mx.array,
    indices: mx.array,
    tiers: mx.array,
    clamp_scale: float = 16.0,
) -> mx.array:
    """Fused tiered-bit MXFP4 W1 + clamped ReLU2 (tier 0=skip, 1=2bit base, 2=4bit exact)."""
    *lead, in_dim = x.shape
    top_k = indices.shape[-1]
    out_dim = base2.shape[1]
    n_b2 = base2.shape[2]
    n_grp = scales.shape[2]
    n_tok = x.size // in_dim
    n_slots = n_tok * top_k
    row_groups = (out_dim + 3) // 4
    (out,) = _tiered_mxfp4_relu2_kernel()(
        inputs=[
            mx.contiguous(x.reshape(n_tok, in_dim)),
            base2,
            refine2,
            scales,
            mx.contiguous(indices.reshape(n_slots).astype(mx.int32)),
            mx.contiguous(tiers.reshape(n_slots).astype(mx.uint8)),
            mx.array([float(clamp_scale)], dtype=mx.float32),
        ],
        template=[
            ("T_IO", x.dtype),
            ("IN_DIM", in_dim),
            ("OUT_DIM", out_dim),
            ("N_B2", n_b2),
            ("N_GRP", n_grp),
            ("TOP_K", top_k),
        ],
        grid=(row_groups * 32, n_slots, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(n_slots, out_dim)],
        output_dtypes=[x.dtype],
    )
    return out.reshape(*lead, top_k, out_dim)
