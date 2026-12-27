// MistralShaders.metal — Apple Silicon Metal compute kernels for Mistral 5 (NemoChonk-Nano-95B-A7B).
//
// Native ports of `src/chatporteur/kernels/*` (MLX metal_kernel sources) with identical math.
// All activations are FP32; quantized weights keep their checkpoint layout (MLX affine packing:
// little-endian bit-stream, `w = scale * q + bias` per group; MXFP4 = E2M1 nibbles + E8M0 scale).
//
// Every kernel takes a small `constant` parameter struct made only of 32-bit fields so that the
// Swift mirror structs (MetalContext.swift) have an identical memory layout.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------------

inline float mf_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// Sum a value over a 256-thread (8 SIMD-group) threadgroup; every thread receives the total.
inline float mf_block_sum_256(float v, threadgroup float* sh, uint tid) {
    const float s = simd_sum(v);
    if ((tid & 31u) == 0u) sh[tid >> 5] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = tid & 31u;
    float t = (lane < 8u) ? sh[lane] : 0.0f;
    t = simd_sum(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// ---------------------------------------------------------------------------------------------
// 1. Wide residual readout + RMSNorm (single & dual) and retention-discounted write
// ---------------------------------------------------------------------------------------------

struct WideReadParams {
    uint rows;
    uint streams;
    uint dim;
    float eps;
    uint precomputed;
};

// streams: [rows, S, D]; read_logit: [S]; weight: [D] -> out: [rows, D]. 256 threads per row (float4 vectorized).
kernel void wide_read_rms(device const float* streams [[buffer(0)]],
                          device const float* read_logit [[buffer(1)]],
                          device const float* weight [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant WideReadParams& p [[buffer(4)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint row [[threadgroup_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint S = p.streams;
    const uint D = p.dim;
    float f[8];
    for (uint s = 0; s < S; ++s) f[s] = (p.precomputed != 0u) ? read_logit[s] : mf_sigmoid(read_logit[s]);
    const uint base = row * S * D;
    threadgroup float sh[8];
    if ((D & 3u) == 0u) {
        const uint D4 = D >> 2;
        const device float4* s4 = (const device float4*)(streams + base);
        const device float4* w4 = (const device float4*)weight;
        device float4* o4 = (device float4*)(out + row * D);
        float4 mbuf[8];
        float ss = 0.0f;
        uint k = 0;
        for (uint c = tid; c < D4; c += 256u, ++k) {
            float4 mix = float4(0.0f);
            for (uint s = 0; s < S; ++s) mix = fma(f[s], s4[s * D4 + c], mix);
            mbuf[k] = mix;
            const float4 sq = mix * mix;
            ss += (sq.x + sq.y) + (sq.z + sq.w);
        }
        const float total = mf_block_sum_256(ss, sh, tid);
        const float inv = rsqrt(total / float(D) + p.eps);
        k = 0;
        for (uint c = tid; c < D4; c += 256u, ++k) o4[c] = mbuf[k] * inv * w4[c];
        return;
    }
    float mbuf[32];
    float ss = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256u, ++k) {
        float mix = 0.0f;
        for (uint s = 0; s < S; ++s) mix = fma(f[s], streams[base + s * D + col], mix);
        mbuf[k] = mix;
        ss = fma(mix, mix, ss);
    }
    const float total = mf_block_sum_256(ss, sh, tid);
    const float inv = rsqrt(total / float(D) + p.eps);
    k = 0;
    for (uint col = tid; col < D; col += 256u, ++k) out[row * D + col] = mbuf[k] * inv * weight[col];
}

// Dual readout (mixer input + MoE shortcut) in a single pass over the streams (float4 vectorized).
kernel void wide_read2_rms(device const float* streams [[buffer(0)]],
                           device const float* read_logit1 [[buffer(1)]],
                           device const float* weight1 [[buffer(2)]],
                           device const float* read_logit2 [[buffer(3)]],
                           device const float* weight2 [[buffer(4)]],
                           device float* out1 [[buffer(5)]],
                           device float* out2 [[buffer(6)]],
                           constant WideReadParams& p [[buffer(7)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint row [[threadgroup_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint S = p.streams;
    const uint D = p.dim;
    float f1[8];
    float f2[8];
    for (uint s = 0; s < S; ++s) {
        f1[s] = (p.precomputed != 0u) ? read_logit1[s] : mf_sigmoid(read_logit1[s]);
        f2[s] = (p.precomputed != 0u) ? read_logit2[s] : mf_sigmoid(read_logit2[s]);
    }
    const uint base = row * S * D;
    threadgroup float sh[8];
    if ((D & 3u) == 0u) {
        const uint D4 = D >> 2;
        const device float4* s4 = (const device float4*)(streams + base);
        const device float4* w1_4 = (const device float4*)weight1;
        const device float4* w2_4 = (const device float4*)weight2;
        device float4* o1_4 = (device float4*)(out1 + row * D);
        device float4* o2_4 = (device float4*)(out2 + row * D);
        float4 m1b[8];
        float4 m2b[8];
        float ss1 = 0.0f;
        float ss2 = 0.0f;
        uint k = 0;
        for (uint c = tid; c < D4; c += 256u, ++k) {
            float4 m1 = float4(0.0f);
            float4 m2 = float4(0.0f);
            for (uint s = 0; s < S; ++s) {
                const float4 xv = s4[s * D4 + c];
                m1 = fma(f1[s], xv, m1);
                m2 = fma(f2[s], xv, m2);
            }
            m1b[k] = m1;
            m2b[k] = m2;
            const float4 q1 = m1 * m1;
            const float4 q2 = m2 * m2;
            ss1 += (q1.x + q1.y) + (q1.z + q1.w);
            ss2 += (q2.x + q2.y) + (q2.z + q2.w);
        }
        const float t1 = mf_block_sum_256(ss1, sh, tid);
        const float t2 = mf_block_sum_256(ss2, sh, tid);
        const float inv1 = rsqrt(t1 / float(D) + p.eps);
        const float inv2 = rsqrt(t2 / float(D) + p.eps);
        k = 0;
        for (uint c = tid; c < D4; c += 256u, ++k) {
            o1_4[c] = m1b[k] * inv1 * w1_4[c];
            o2_4[c] = m2b[k] * inv2 * w2_4[c];
        }
        return;
    }
    float m1b[32];
    float m2b[32];
    float ss1 = 0.0f;
    float ss2 = 0.0f;
    uint k = 0;
    for (uint col = tid; col < D; col += 256u, ++k) {
        float m1 = 0.0f;
        float m2 = 0.0f;
        for (uint s = 0; s < S; ++s) {
            const float xv = streams[base + s * D + col];
            m1 = fma(f1[s], xv, m1);
            m2 = fma(f2[s], xv, m2);
        }
        m1b[k] = m1;
        m2b[k] = m2;
        ss1 = fma(m1, m1, ss1);
        ss2 = fma(m2, m2, ss2);
    }
    const float t1 = mf_block_sum_256(ss1, sh, tid);
    const float t2 = mf_block_sum_256(ss2, sh, tid);
    const float inv1 = rsqrt(t1 / float(D) + p.eps);
    const float inv2 = rsqrt(t2 / float(D) + p.eps);
    k = 0;
    for (uint col = tid; col < D; col += 256u, ++k) {
        out1[row * D + col] = m1b[k] * inv1 * weight1[col];
        out2[row * D + col] = m2b[k] * inv2 * weight2[col];
    }
}

struct WideWriteParams {
    uint rows;
    uint streams;
    uint dim;
    float max_forget;
    uint precomputed;
};

// In-place: streams[r, s, c] = update[r, c] * 2*sigmoid(write_logit[s])
//                              + streams[r, s, c] * (1 - max_forget * sigmoid(-retention_logit[s]))
// Vectorized float4 (grid: ceil(dim/4) x rows): 4x fewer exp() calls and 128-bit coalesced traffic!
// When p.precomputed != 0, write_logit holds precomputed 2*sigmoid(write_logit) and retention_logit holds
// precomputed 1 - max_forget * sigmoid(-retention_logit) (0 exp() calls per thread!).
kernel void wide_write(device float* streams [[buffer(0)]],
                       device const float* update [[buffer(1)]],
                       device const float* write_logit [[buffer(2)]],
                       device const float* retention_logit [[buffer(3)]],
                       constant WideWriteParams& p [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const uint col0 = gid.x * 4u;
    const uint row = gid.y;
    if (row >= p.rows || col0 >= p.dim) return;
    const uint S = p.streams;
    const uint D = p.dim;
    float w_c[8];
    float r_c[8];
    for (uint s = 0; s < S; ++s) {
        w_c[s] = (p.precomputed != 0u) ? write_logit[s] : (2.0f / (1.0f + exp(-write_logit[s])));
        r_c[s] = (p.precomputed != 0u) ? retention_logit[s] : (1.0f - p.max_forget / (1.0f + exp(retention_logit[s])));
    }
    if (col0 + 3u < D && (D & 3u) == 0u) {
        const float4 u = *(const device float4*)(update + row * D + col0);
        const uint base = row * S * D + col0;
        for (uint s = 0; s < S; ++s) {
            device float4* sp = (device float4*)(streams + base + s * D);
            *sp = fma(u, w_c[s], (*sp) * r_c[s]);
        }
        return;
    }
    const uint base = row * S * D;
    for (uint c = col0; c < min(col0 + 4u, D); ++c) {
        const float u = update[row * D + c];
        for (uint s = 0; s < S; ++s) {
            const float x = streams[base + s * D + c];
            streams[base + s * D + c] = fma(u, w_c[s], x * r_c[s]);
        }
    }
}

struct BroadcastParams {
    uint rows;
    uint streams;
    uint dim;
};

// streams[r, s, :] = h[r, :]
kernel void broadcast_streams(device const float* h [[buffer(0)]],
                              device float* streams [[buffer(1)]],
                              constant BroadcastParams& p [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint row = gid.y;
    if (row >= p.rows || col >= p.dim) return;
    const float v = h[row * p.dim + col];
    for (uint s = 0; s < p.streams; ++s) streams[(row * p.streams + s) * p.dim + col] = v;
}

// ---------------------------------------------------------------------------------------------
// 2. RMSNorm / LayerNorm / Mamba2-order grouped gated RMSNorm / clamped ReLU2
// ---------------------------------------------------------------------------------------------

struct NormParams {
    uint rows;
    uint dim;
    float eps;
    uint in_stride;
    uint out_stride;
};

kernel void rms_norm(device const float* x [[buffer(0)]],
                     device const float* weight [[buffer(1)]],
                     device float* out [[buffer(2)]],
                     constant NormParams& p [[buffer(3)]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint row [[threadgroup_position_in_grid]]) {
    if (row >= p.rows) return;
    const device float* xr = x + row * p.in_stride;
    float ss = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) ss = fma(xr[c], xr[c], ss);
    threadgroup float sh[8];
    const float total = mf_block_sum_256(ss, sh, tid);
    const float inv = rsqrt(total / float(p.dim) + p.eps);
    device float* orow = out + row * p.out_stride;
    for (uint c = tid; c < p.dim; c += 256u) orow[c] = xr[c] * inv * weight[c];
}

kernel void layer_norm(device const float* x [[buffer(0)]],
                       device const float* weight [[buffer(1)]],
                       device const float* bias [[buffer(2)]],
                       device float* out [[buffer(3)]],
                       constant NormParams& p [[buffer(4)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint row [[threadgroup_position_in_grid]]) {
    if (row >= p.rows) return;
    const device float* xr = x + row * p.in_stride;
    float s = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) s += xr[c];
    threadgroup float sh[8];
    const float mean = mf_block_sum_256(s, sh, tid) / float(p.dim);
    float v = 0.0f;
    for (uint c = tid; c < p.dim; c += 256u) {
        const float d = xr[c] - mean;
        v = fma(d, d, v);
    }
    const float var = mf_block_sum_256(v, sh, tid) / float(p.dim);
    const float inv = rsqrt(var + p.eps);
    device float* orow = out + row * p.out_stride;
    for (uint c = tid; c < p.dim; c += 256u) orow[c] = (xr[c] - mean) * inv * weight[c] + bias[c];
}

struct GatedNormParams {
    uint rows;
    uint groups;
    float eps;
    uint x_stride;
    uint gate_stride;
    uint out_stride;
};

// out = rms_norm_group64(x * silu(gate)) * weight. Grid: (32, groups, rows), threadgroup (32, <=4, 1).
kernel void rms_norm_gated_64(device const float* x [[buffer(0)]],
                              device const float* gate [[buffer(1)]],
                              device const float* weight [[buffer(2)]],
                              device float* out [[buffer(3)]],
                              constant GatedNormParams& p [[buffer(4)]],
                              uint3 gid [[thread_position_in_grid]]) {
    const uint lane = gid.x;
    const uint g = gid.y;
    const uint row = gid.z;
    if (row >= p.rows || g >= p.groups || lane >= 32u) return;
    const uint xb = row * p.x_stride + g * 64u;
    const uint gb = row * p.gate_stride + g * 64u;
    const uint wb = g * 64u;
    const float x0 = x[xb + lane];
    const float g0 = gate[gb + lane];
    const float v0 = x0 * (g0 / (1.0f + exp(-g0)));
    const float x1 = x[xb + lane + 32u];
    const float g1 = gate[gb + lane + 32u];
    const float v1 = x1 * (g1 / (1.0f + exp(-g1)));
    const float sq = simd_sum(v0 * v0 + v1 * v1);
    const float inv = rsqrt(sq * (1.0f / 64.0f) + p.eps);
    const uint ob = row * p.out_stride + g * 64u;
    out[ob + lane] = v0 * inv * weight[wb + lane];
    out[ob + lane + 32u] = v1 * inv * weight[wb + lane + 32u];
}

struct EltwiseParams {
    uint count;
    float scalar;
};

// out = (max(0, c * tanh(x / c)))^2  (in-place allowed)
kernel void clamped_relu2(device const float* x [[buffer(0)]],
                          device float* out [[buffer(1)]],
                          constant EltwiseParams& p [[buffer(2)]],
                          uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    const float c = p.scalar;
    const float z = c * tanh(x[idx] / c);
    const float r = z > 0.0f ? z : 0.0f;
    out[idx] = r * r;
}

kernel void add_f32(device const float* a [[buffer(0)]],
                    device const float* b [[buffer(1)]],
                    device float* out [[buffer(2)]],
                    constant EltwiseParams& p [[buffer(3)]],
                    uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    out[idx] = a[idx] + b[idx];
}

struct CopyRowsParams {
    uint rows;
    uint cols;
    uint src_stride;
    uint dst_stride;
};

// dst[r * dst_stride + c] = src[r * src_stride + c]
kernel void copy_rows_f32(device const float* src [[buffer(0)]],
                          device float* dst [[buffer(1)]],
                          constant CopyRowsParams& p [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.cols || gid.y >= p.rows) return;
    dst[gid.y * p.dst_stride + gid.x] = src[gid.y * p.src_stride + gid.x];
}

// Bit-exact uint32 copy (safe for small Int32 token IDs; avoids Metal FP32 FTZ flushing subnormals to 0).
kernel void copy_u32(device const uint* src [[buffer(0)]],
                     device uint* dst [[buffer(1)]],
                     constant uint& count [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid < count) dst[gid] = src[gid];
}

// ---------------------------------------------------------------------------------------------
// 3. Fused 1-SIMD-group router: sigmoid/softmax + bias + exact top-k + optional top-p
// ---------------------------------------------------------------------------------------------

struct RouterParams {
    uint rows;
    uint top_k;          // <= 32
    float scale;         // routed_scaling_factor
    float top_p;
    uint min_k;
    uint use_sigmoid;
    uint has_bias;
    uint bias_on_logits;
    uint norm_topk;
    uint use_top_p;
    float cache_bias;    // > 0: soft preference for resident experts on ranks >= exact_top_j;
                         // < 0: zero-sync resident-only GPU-direct mode (routes among slot_lut >= 0 & outputs slot IDs!)
    uint exact_top_j;    // number of top ranks selected strictly without cache bias when cache_bias > 0
    float block_bias;    // > 0: soft/hard preference for sibling-token experts in the same verify block (T=2..8)
    uint block_exact_j;  // top ranks per token selected before block-coalescing (and broadcast to sibling tokens)
    uint max_k;          // > 0: hard cap on active experts kept per token after top-p / block selection (0 = top_k)
    uint tree_split;     // 0 = chain; > 0 = branch B starts at row tree_split (parent = 0, skips 1..<tree_split)
    uint flags;          // bit 0: write row-0 telemetry to router_stats[0..7]; bit 1: accumulate row-0 hits to slot_hits
    uint true_max_k;     // > 0: cap on resident true-top-K experts when resident_only (0 = use max_k)
};

template <uint NE>
inline void router_topk_impl(device const float* logits, device const float* bias,
                             device int* out_ids, device float* out_w,
                             constant RouterParams& p, device const int* slot_lut,
                             device uint* router_stats, device atomic_uint* slot_hits,
                             uint lane, uint row) {
    constexpr uint PL = NE / 32u;
    if (row >= p.rows) return;
    const uint K = p.top_k;
    const bool use_cache_bias = (p.cache_bias > 0.0f);
    const bool resident_only = (p.cache_bias < 0.0f);
    float lv[PL];
    float sv[PL];
    float kv[PL];
    int slot_v[PL];
    bool sel[PL];
    for (uint j = 0; j < PL; ++j) lv[j] = logits[row * NE + lane + j * 32u];
    float row_max = 0.0f;
    float inv_sum = 1.0f;
    if (p.use_sigmoid == 0u) {
        float lm = -INFINITY;
        for (uint j = 0; j < PL; ++j) lm = max(lm, lv[j]);
        row_max = simd_max(lm);
        float se = 0.0f;
        for (uint j = 0; j < PL; ++j) se += exp(lv[j] - row_max);
        inv_sum = 1.0f / simd_sum(se);
    }
    for (uint j = 0; j < PL; ++j) {
        const uint eid = lane + j * 32u;
        const float l = lv[j];
        const float s = (p.use_sigmoid != 0u) ? (1.0f / (1.0f + exp(-l))) : (exp(l - row_max) * inv_sum);
        sv[j] = s;
        if (p.has_bias != 0u) {
            const float b = bias[eid];
            kv[j] = (p.bias_on_logits != 0u) ? (l + b) : (s + b);
        } else {
            kv[j] = s;
        }
        const int sl = (use_cache_bias || resident_only) ? slot_lut[eid] : -1;
        slot_v[j] = sl;
        sel[j] = resident_only && (sl < 0);
    }
    uint my_id = 0u;
    int my_slot = -1;
    float my_s = 0.0f;
    float my_k = -INFINITY;

    if (resident_only) {
        // True-Top-K-Aware Zero-Sync Resident Routing:
        // Pass 1: find exact unmasked true top-K over all NE experts in registers.
        // Resident true-top-K hits populate lanes [0 .. true_res_count) directly in true-rank order.
        bool tsel[PL];
        for (uint j = 0; j < PL; ++j) tsel[j] = false;
        uint true_res_count = 0u;
        float true_topk_sum = 0.0f;
        float true_res_sum = 0.0f;
        float true_kth_s = 0.0f;
        float true_kth_k = -INFINITY;
        int miss_e0 = -1, miss_e1 = -1;
        float miss_s0 = 0.0f, miss_s1 = 0.0f;
        uint top2_missed = 0u;
        uint miss_count = 0u;
        uint my_miss_packed = 0xffffffffu;
        for (uint r = 0; r < K; ++r) {
            float best_k = -INFINITY;
            uint best_id = 0xffffffffu;
            float best_s = 0.0f;
            int best_slot = -1;
            for (uint j = 0; j < PL; ++j) {
                const uint eid = lane + j * 32u;
                if (!tsel[j]) {
                    const float k = kv[j];
                    if (k > best_k || (k == best_k && eid < best_id)) {
                        best_k = k; best_id = eid; best_s = sv[j]; best_slot = slot_v[j];
                    }
                }
            }
            const float win_k = simd_max(best_k);
            const uint win_id = simd_min(best_k == win_k ? best_id : 0xffffffffu);
            if (win_id == 0xffffffffu) break;
            const float win_s = simd_sum(best_id == win_id ? best_s : 0.0f);
            const int win_slot = simd_sum(best_id == win_id ? best_slot : 0);
            true_topk_sum += win_s;
            true_kth_s = win_s;
            true_kth_k = win_k;
            if (win_slot >= 0) {
                if (lane == true_res_count) {
                    my_id = win_id;
                    my_slot = win_slot;
                    my_s = win_s;
                    my_k = win_k;
                }
                true_res_count += 1u;
                true_res_sum += win_s;
                for (uint j = 0; j < PL; ++j) {
                    if (lane + j * 32u == win_id) { tsel[j] = true; sel[j] = true; }
                }
            } else {
                if (r < 2u) top2_missed |= (1u << r);
                if (miss_e0 < 0) { miss_e0 = int(win_id); miss_s0 = win_s; }
                else if (miss_e1 < 0) { miss_e1 = int(win_id); miss_s1 = win_s; }
                if (lane == miss_count) my_miss_packed = ((r & 0xffu) << 24u) | (win_id & 0x00ffffffu);
                miss_count += 1u;
                for (uint j = 0; j < PL; ++j) {
                    if (lane + j * 32u == win_id) tsel[j] = true;
                }
            }
        }
        // Pass 2: only search non-top-K resident fallback candidates when true_res_count < min_k.
        const uint fb_end = min(K, max(true_res_count, p.min_k));
        for (uint r = true_res_count; r < fb_end; ++r) {
            float best_k = -INFINITY;
            uint best_id = 0xffffffffu;
            float best_s = 0.0f;
            int best_slot = -1;
            for (uint j = 0; j < PL; ++j) {
                const uint eid = lane + j * 32u;
                if (!sel[j]) {
                    const float k = kv[j];
                    if (k > best_k || (k == best_k && eid < best_id)) {
                        best_k = k; best_id = eid; best_s = sv[j]; best_slot = slot_v[j];
                    }
                }
            }
            const float win_k = simd_max(best_k);
            const uint win_id = simd_min(best_k == win_k ? best_id : 0xffffffffu);
            if (win_id == 0xffffffffu) break;
            const float win_s = simd_sum(best_id == win_id ? best_s : 0.0f);
            const int win_slot = simd_sum(best_id == win_id ? best_slot : 0);
            if (lane == r) {
                my_id = win_id;
                my_slot = win_slot;
                my_s = win_s;
                my_k = win_k;
            }
            for (uint j = 0; j < PL; ++j) {
                if (lane + j * 32u == win_id) sel[j] = true;
            }
        }
        const uint eff_max_k = (p.max_k > 0u && p.max_k < K) ? p.max_k : K;
        const uint true_cap = (p.true_max_k > 0u && p.true_max_k <= K) ? p.true_max_k : eff_max_k;
        const float true_denom = max(true_topk_sum, 1e-20f);
        const float pn_true = (lane < true_res_count) ? (my_s / true_denom) : 0.0f;
        const float cum_true = simd_prefix_exclusive_sum(pn_true);
        const bool use_tp = (p.use_top_p != 0u && p.top_p < 0.9999f);
        const bool logit_space = (p.has_bias != 0u && p.bias_on_logits != 0u);
        bool keep = false;
        if (lane < true_res_count) {
            keep = (lane < true_cap) && ((lane < p.min_k) || !use_tp || (cum_true < p.top_p));
        } else if (lane < fb_end && my_slot >= 0) {
            if (true_res_count >= 2u) {
                const bool close = logit_space ? (my_k >= true_kth_k - 0.70f) : (my_s >= 0.50f * true_kth_s);
                keep = close && (!use_tp || (cum_true < p.top_p));
            } else if (true_res_count == 1u) {
                const bool close = logit_space ? (my_k >= true_kth_k - 1.05f) : (my_s >= 0.35f * true_kth_s);
                keep = (lane == 1u) && close;
            } else {
                const bool close = logit_space ? (my_k >= true_kth_k - 1.40f) : (my_s >= 0.25f * true_kth_s);
                keep = (lane < 2u) && close;
            }
        }
        const float w = (lane < K && keep && my_slot >= 0) ? my_s : 0.0f;
        const float kept_sum = simd_sum(w);
        const uint kept_count = simd_sum(uint(lane < K && keep && my_slot >= 0));
        const float denom = (p.norm_topk != 0u) ? max(kept_sum, 1e-20f) : 1.0f;
        const float w_out = (w > 0.0f) ? ((w / denom) * p.scale) : 0.0f;
        if (lane < K) {
            out_ids[row * K + lane] = (w_out > 0.0f) ? my_slot : 0;
            out_w[row * K + lane] = w_out;
        }
        if (row < 8u && (p.flags & 1u) != 0u) {
            device uint* rs = router_stats + row * 24u;
            if (lane == 0u) {
                rs[0] = uint(clamp(true_res_sum / true_denom, 0.0f, 1.0f) * 65535.0f + 0.5f);
                rs[1] = true_res_count;
                rs[2] = kept_count;
                rs[3] = uint(miss_e0);
                rs[4] = uint(clamp(miss_s0 / true_denom, 0.0f, 1.0f) * 65535.0f + 0.5f);
                rs[5] = uint(miss_e1);
                rs[6] = uint(clamp(miss_s1 / true_denom, 0.0f, 1.0f) * 65535.0f + 0.5f);
                rs[7] = top2_missed;
            }
            if (lane < 16u) {
                rs[8u + lane] = (lane < miss_count) ? my_miss_packed : 0xffffffffu;
            }
        }
        if (row == 0u && (p.flags & 2u) != 0u && lane < K && w_out > 0.0f && my_slot >= 0) {
            const uint inc = max(1u, uint(clamp((w / denom) * 16.0f, 1.0f, 16.0f) + 0.5f));
            atomic_fetch_add_explicit(&slot_hits[my_slot], inc, memory_order_relaxed);
        }
        return;
    }

    my_slot = 0;
    float topk_sum = 0.0f;
    for (uint r = 0; r < K; ++r) {
        const bool apply_cb = use_cache_bias && (r >= p.exact_top_j);
        float best_k = -INFINITY;
        uint best_id = 0xffffffffu;
        float best_s = 0.0f;
        int best_slot = 0;
        for (uint j = 0; j < PL; ++j) {
            const uint eid = lane + j * 32u;
            if (!sel[j]) {
                const float k = (apply_cb && slot_v[j] >= 0) ? (kv[j] + p.cache_bias) : kv[j];
                if (k > best_k || (k == best_k && eid < best_id)) {
                    best_k = k;
                    best_id = eid;
                    best_s = sv[j];
                    best_slot = slot_v[j];
                }
            }
        }
        const float win_k = simd_max(best_k);
        const uint win_id = simd_min(best_k == win_k ? best_id : 0xffffffffu);
        const float win_s = simd_sum(best_id == win_id ? best_s : 0.0f);
        const int win_slot = simd_sum(best_id == win_id ? best_slot : 0);
        if (lane == r) {
            my_id = (win_id == 0xffffffffu) ? 0u : win_id;
            my_slot = win_slot;
            my_s = win_s;
        }
        topk_sum += win_s;
        for (uint j = 0; j < PL; ++j) {
            if (lane + j * 32u == win_id) sel[j] = true;
        }
    }
    float denom = (p.norm_topk != 0u) ? max(topk_sum, 1e-20f) : 1.0f;
    float w = (lane < K) ? my_s : 0.0f;
    const uint eff_max_k = (p.max_k > 0u && p.max_k < K) ? p.max_k : K;
    if ((p.use_top_p != 0u && p.top_p < 0.9999f) || eff_max_k < K) {
        // Kept ranks always form a prefix: keep[r] = (r < eff_max_k) && ((r < min_k) || !use_top_p || (cum < top_p)).
        const float pn = (lane < K) ? (my_s / denom) : 0.0f;
        const float cum = simd_prefix_exclusive_sum(pn);
        const bool keep = (lane < eff_max_k) && ((lane < p.min_k) || (p.use_top_p == 0u) || (p.top_p >= 0.9999f) || (cum < p.top_p));
        w = (lane < K && keep) ? my_s : 0.0f;
        const float kept = simd_sum(w);
        if (p.norm_topk != 0u && kept > 1e-20f) denom = kept;
    }
    if (lane < K) {
        out_ids[row * K + lane] = int(my_id);
        out_w[row * K + lane] = (w / denom) * p.scale;
    }
}

#define MF_ROUTER_KERNEL(NE)                                                                     \
    kernel void fused_router_##NE##_topk(device const float* logits [[buffer(0)]],               \
                                         device const float* bias [[buffer(1)]],                 \
                                         device int* out_ids [[buffer(2)]],                      \
                                         device float* out_w [[buffer(3)]],                      \
                                         constant RouterParams& p [[buffer(4)]],                 \
                                         device const int* slot_lut [[buffer(5)]],               \
                                         device uint* router_stats [[buffer(6)]],                \
                                         device atomic_uint* slot_hits [[buffer(7)]],            \
                                         uint lane [[thread_index_in_simdgroup]],                \
                                         uint row [[threadgroup_position_in_grid]]) {            \
        router_topk_impl<NE>(logits, bias, out_ids, out_w, p, slot_lut, router_stats, slot_hits, lane, row); \
    }

MF_ROUTER_KERNEL(512)
MF_ROUTER_KERNEL(256)
MF_ROUTER_KERNEL(128)
MF_ROUTER_KERNEL(64)
MF_ROUTER_KERNEL(32)

// Strictly-causal block-coalesced GPU-direct 512-expert router for verify blocks (T = 2..8, 1 TG of T * 32 threads):
// Phase 1: row 0 (guaranteed verified anchor) runs 100% independently/causally with ZERO influence from future draft
// tokens and publishes its active kept experts into sh_rmask[0]; rows 1..T-1 select their own exact top-`block_exact_j`
// experts into sh_rmask[row].
// Phase 1: row 0 runs full exact top-K (+ top-p/max_k) and publishes its active experts to `sh_rmask[16]`.
// Phase 2: each row r >= 1 picks its own exact top-`bj` experts, then coalesces remaining ranks toward row 0's
// committed active expert pool `sh_rmask` — 100% strictly causal for both chains and trees, invariant across T=5..8,
// and never polluted by unverified draft rows!
kernel void fused_router_512_block_topk(device const float* logits [[buffer(0)]],
                                        device const float* bias [[buffer(1)]],
                                        device int* out_ids [[buffer(2)]],
                                        device float* out_w [[buffer(3)]],
                                        constant RouterParams& p [[buffer(4)]],
                                        device const int* slot_lut [[buffer(5)]],
                                        device uint* router_stats [[buffer(6)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint row [[simdgroup_index_in_threadgroup]]) {
    constexpr uint NE = 512u;
    constexpr uint PL = 16u;
    threadgroup atomic_uint sh_rmask[16];
    if (tid < 16u) {
        atomic_store_explicit(&sh_rmask[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_row = row < p.rows;
    const uint K = p.top_k;
    const bool use_cache_bias = (p.cache_bias > 0.0f);
    const bool resident_only = (p.cache_bias < 0.0f);
    const uint bj = min(K, p.block_exact_j);
    const uint eff_max_k = (p.max_k > 0u && p.max_k < K) ? p.max_k : K;
    float lv[PL], sv[PL], kv[PL];
    int slot_v[PL];
    bool sel[PL];
    if (valid_row) {
        for (uint j = 0; j < PL; ++j) lv[j] = logits[row * NE + lane + j * 32u];
        float row_max = 0.0f, inv_sum = 1.0f;
        if (p.use_sigmoid == 0u) {
            float lm = -INFINITY;
            for (uint j = 0; j < PL; ++j) lm = max(lm, lv[j]);
            row_max = simd_max(lm);
            float se = 0.0f;
            for (uint j = 0; j < PL; ++j) se += exp(lv[j] - row_max);
            inv_sum = 1.0f / simd_sum(se);
        }
        for (uint j = 0; j < PL; ++j) {
            const uint eid = lane + j * 32u;
            const float l = lv[j];
            const float s = (p.use_sigmoid != 0u) ? (1.0f / (1.0f + exp(-l))) : (exp(l - row_max) * inv_sum);
            sv[j] = s;
            if (p.has_bias != 0u) {
                const float b = bias[eid];
                kv[j] = (p.bias_on_logits != 0u) ? (l + b) : (s + b);
            } else {
                kv[j] = s;
            }
            const int sl = (use_cache_bias || resident_only) ? slot_lut[eid] : -1;
            slot_v[j] = sl;
            sel[j] = resident_only && (sl < 0);
        }
        // When telemetry/prefetch recording is enabled in resident_only mode, record exact unmasked true-top-K stats & misses!
        if (resident_only && row < 8u && (p.flags & 1u) != 0u) {
            bool tsel[PL];
            for (uint j = 0; j < PL; ++j) tsel[j] = false;
            uint true_res_count = 0u, top2_missed = 0u, miss_count = 0u;
            float true_topk_sum = 0.0f, true_res_sum = 0.0f, miss_s0 = 0.0f, miss_s1 = 0.0f;
            int miss_e0 = -1, miss_e1 = -1;
            uint my_miss_packed = 0xffffffffu;
            for (uint r = 0; r < K; ++r) {
                float best_k = -INFINITY, best_s = 0.0f;
                uint best_id = 0xffffffffu;
                int best_slot = -1;
                for (uint j = 0; j < PL; ++j) {
                    const uint eid = lane + j * 32u;
                    if (!tsel[j]) {
                        const float k = kv[j];
                        if (k > best_k || (k == best_k && eid < best_id)) {
                            best_k = k; best_id = eid; best_s = sv[j]; best_slot = slot_v[j];
                        }
                    }
                }
                const float win_k = simd_max(best_k);
                const uint win_id = simd_min(best_k == win_k ? best_id : 0xffffffffu);
                if (win_id == 0xffffffffu) break;
                const float win_s = simd_sum(best_id == win_id ? best_s : 0.0f);
                const int win_slot = simd_sum(best_id == win_id ? best_slot : 0);
                true_topk_sum += win_s;
                if (win_slot >= 0) {
                    true_res_count += 1u;
                    true_res_sum += win_s;
                } else {
                    if (r < 2u) top2_missed |= (1u << r);
                    if (miss_e0 < 0) { miss_e0 = int(win_id); miss_s0 = win_s; }
                    else if (miss_e1 < 0) { miss_e1 = int(win_id); miss_s1 = win_s; }
                    if (lane == miss_count) my_miss_packed = ((r & 0xffu) << 24u) | (win_id & 0x00ffffffu);
                    miss_count += 1u;
                }
                for (uint j = 0; j < PL; ++j) if (lane + j * 32u == win_id) tsel[j] = true;
            }
            const float true_denom = max(true_topk_sum, 1e-20f);
            device uint* rs = router_stats + row * 24u;
            if (lane == 0u) {
                rs[0] = uint(clamp(true_res_sum / true_denom, 0.0f, 1.0f) * 65535.0f + 0.5f);
                rs[1] = true_res_count;
                rs[2] = eff_max_k;
                rs[3] = uint(miss_e0);
                rs[4] = uint(clamp(miss_s0 / true_denom, 0.0f, 1.0f) * 65535.0f + 0.5f);
                rs[5] = uint(miss_e1);
                rs[6] = uint(clamp(miss_s1 / true_denom, 0.0f, 1.0f) * 65535.0f + 0.5f);
                rs[7] = top2_missed;
            }
            if (lane < 16u) {
                rs[8u + lane] = (lane < miss_count) ? my_miss_packed : 0xffffffffu;
            }
        }
    }
    uint my_id = 0u;
    int my_slot = 0;
    float my_s = 0.0f;
    float topk_sum = 0.0f;
    bool my_in_block = false;

    // Phase 1: row 0 runs full 100% causal independent selection and publishes its active experts to sh_rmask[0];
    // rows 1..T-1 pick their own exact top-bj experts and publish to sh_rmask[row].
    if (valid_row && row == 0u) {
        for (uint r = 0; r < K; ++r) {
            const bool apply_cb = use_cache_bias && (r >= p.exact_top_j);
            float best_k = -INFINITY, best_s = 0.0f;
            uint best_id = 0xffffffffu;
            int best_slot = 0;
            for (uint j = 0; j < PL; ++j) {
                const uint eid = lane + j * 32u;
                if (!sel[j]) {
                    const float k = (apply_cb && slot_v[j] >= 0) ? (kv[j] + p.cache_bias) : kv[j];
                    if (k > best_k || (k == best_k && eid < best_id)) {
                        best_k = k; best_id = eid; best_s = sv[j]; best_slot = slot_v[j];
                    }
                }
            }
            const float win_k = simd_max(best_k);
            const uint win_id = simd_min(best_k == win_k ? best_id : 0xffffffffu);
            const float win_s = simd_sum(best_id == win_id ? best_s : 0.0f);
            const int win_slot = simd_sum(best_id == win_id ? best_slot : 0);
            if (lane == r) { my_id = (win_id == 0xffffffffu) ? 0u : win_id; my_slot = win_slot; my_s = win_s; }
            topk_sum += win_s;
            for (uint j = 0; j < PL; ++j) if (lane + j * 32u == win_id) sel[j] = true;
        }
        float denom = (p.norm_topk != 0u) ? max(topk_sum, 1e-20f) : 1.0f;
        float w = (lane < K) ? my_s : 0.0f;
        bool keep = (lane < eff_max_k);
        if ((p.use_top_p != 0u && p.top_p < 0.9999f) || eff_max_k < K) {
            const float pn = (lane < K) ? (my_s / denom) : 0.0f;
            const float cum = simd_prefix_exclusive_sum(pn);
            keep = (lane < eff_max_k) && ((lane < p.min_k) || (p.use_top_p == 0u) || (p.top_p >= 0.9999f) || (cum < p.top_p));
            w = (lane < K && keep) ? my_s : 0.0f;
            const float kept = simd_sum(w);
            if (p.norm_topk != 0u && kept > 1e-20f) denom = kept;
        }
        if (lane < K) {
            out_ids[lane] = resident_only ? my_slot : int(my_id);
            out_w[lane] = (w / denom) * p.scale;
            if (keep && my_id < NE) {
                atomic_fetch_or_explicit(&sh_rmask[my_id >> 5], 1u << (my_id & 31u), memory_order_relaxed);
            }
        }
    } else if (valid_row) {
        for (uint r = 0; r < bj; ++r) {
            const bool apply_cb = use_cache_bias && (r >= p.exact_top_j);
            float best_k = -INFINITY, best_s = 0.0f;
            uint best_id = 0xffffffffu;
            int best_slot = 0;
            for (uint j = 0; j < PL; ++j) {
                const uint eid = lane + j * 32u;
                if (!sel[j]) {
                    const float k = (apply_cb && slot_v[j] >= 0) ? (kv[j] + p.cache_bias) : kv[j];
                    if (k > best_k || (k == best_k && eid < best_id)) {
                        best_k = k; best_id = eid; best_s = sv[j]; best_slot = slot_v[j];
                    }
                }
            }
            const float win_k = simd_max(best_k);
            const uint win_id = simd_min(best_k == win_k ? best_id : 0xffffffffu);
            const float win_s = simd_sum(best_id == win_id ? best_s : 0.0f);
            const int win_slot = simd_sum(best_id == win_id ? best_slot : 0);
            if (lane == r) { my_id = (win_id == 0xffffffffu) ? 0u : win_id; my_slot = win_slot; my_s = win_s; my_in_block = true; }
            topk_sum += win_s;
            for (uint j = 0; j < PL; ++j) if (lane + j * 32u == win_id) sel[j] = true;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!valid_row || row == 0u) return;

    // Strictly causal Row-0 anchor pool: every row r >= 1 (both Branch A and Branch B!) coalesces only into
    // Row 0's committed ground-truth active experts — invariant across T=5..8 and immune to draft-row bloat!
    uint in_block[PL];
    for (uint j = 0; j < PL; ++j) {
        const uint eid = lane + j * 32u;
        const uint mask_word = atomic_load_explicit(&sh_rmask[eid >> 5], memory_order_relaxed);
        in_block[j] = (mask_word >> (eid & 31u)) & 1u;
    }

    // Phase 2: remaining ranks coalesce toward Row 0's committed ground-truth active pool.
    for (uint r = bj; r < K; ++r) {
        const bool apply_cb = use_cache_bias && (r >= p.exact_top_j);
        float best_k = -INFINITY, best_s = 0.0f;
        uint best_id = 0xffffffffu;
        int best_slot = 0;
        uint best_ib = 0u;
        for (uint j = 0; j < PL; ++j) {
            const uint eid = lane + j * 32u;
            if (!sel[j]) {
                float k = kv[j];
                if (apply_cb && slot_v[j] >= 0) k += p.cache_bias;
                if (in_block[j] != 0u) k += p.block_bias;
                if (k > best_k || (k == best_k && eid < best_id)) {
                    best_k = k; best_id = eid; best_s = sv[j]; best_slot = slot_v[j]; best_ib = in_block[j];
                }
            }
        }
        const float win_k = simd_max(best_k);
        const uint win_id = simd_min(best_k == win_k ? best_id : 0xffffffffu);
        const float win_s = simd_sum(best_id == win_id ? best_s : 0.0f);
        const int win_slot = simd_sum(best_id == win_id ? best_slot : 0);
        const uint win_ib = simd_sum(best_id == win_id ? best_ib : 0u);
        if (lane == r) { my_id = (win_id == 0xffffffffu) ? 0u : win_id; my_slot = win_slot; my_s = win_s; my_in_block = (win_ib != 0u); }
        topk_sum += win_s;
        for (uint j = 0; j < PL; ++j) if (lane + j * 32u == win_id) sel[j] = true;
    }

    float denom = (p.norm_topk != 0u) ? max(topk_sum, 1e-20f) : 1.0f;
    float w = (lane < K) ? my_s : 0.0f;
    const bool pool_cap = (p.block_bias >= 10.0f);
    if ((p.use_top_p != 0u && p.top_p < 0.9999f) || eff_max_k < K || pool_cap) {
        const float pn = (lane < K) ? (my_s / denom) : 0.0f;
        const float cum = simd_prefix_exclusive_sum(pn);
        const bool tp_ok = (p.use_top_p == 0u) || (p.top_p >= 0.9999f) || (cum < p.top_p);
        const bool keep = (lane < eff_max_k) && ((lane < p.min_k) || (tp_ok && (!pool_cap || my_in_block)));
        w = (lane < K && keep) ? my_s : 0.0f;
        const float kept = simd_sum(w);
        if (p.norm_topk != 0u && kept > 1e-20f) denom = kept;
    }
    if (lane < K) {
        out_ids[row * K + lane] = resident_only ? my_slot : int(my_id);
        out_w[row * K + lane] = (w / denom) * p.scale;
    }
}

// ---------------------------------------------------------------------------------------------
// 4. Fused 2-bit affine (g=64) MoE: W1 + clamped ReLU2, and W2 + weighted top-k sum.
//    Expert addressing: base + index * stride (resident [E, ...] tensors or LFRU slab slots).
//    Any slot whose score == 0 is skipped with zero DRAM reads (dynamic top-p).
// ---------------------------------------------------------------------------------------------

struct MoEParams {
    uint in_dim;
    uint out_dim;
    uint top_k;
    uint n_slots;     // n_tok * top_k
    float limit;      // clamp scale (W1 only)
    uint w_stride;    // per-expert stride of `weight` in uint32 elements
    uint s_stride;    // per-expert stride of `scales` / `biases` in elements
    uint n_tok;
};

inline float mf_dot2(uint w, float4 a0, float4 a1, float4 a2, float4 a3) {
    float4 d = a0 * float4(float(w & 3u), float((w >> 2u) & 3u), float((w >> 4u) & 3u), float((w >> 6u) & 3u));
    d = fma(a1, float4(float((w >> 8u) & 3u), float((w >> 10u) & 3u), float((w >> 12u) & 3u), float((w >> 14u) & 3u)), d);
    d = fma(a2, float4(float((w >> 16u) & 3u), float((w >> 18u) & 3u), float((w >> 20u) & 3u), float((w >> 22u) & 3u)), d);
    d = fma(a3, float4(float((w >> 24u) & 3u), float((w >> 26u) & 3u), float((w >> 28u) & 3u), float((w >> 30u) & 3u)), d);
    return (d.x + d.y) + (d.z + d.w);
}

// x: [n_tok, IN] -> out: [n_slots, OUT]. 16 lanes per 4 output rows.
// Grid threads: (ceil(OUT/4) * 16, n_slots, 1); threadgroup (64, 1, 1).
kernel void affine2_relu2_w1(device const float* x [[buffer(0)]],
                             device const uint* weight [[buffer(1)]],
                             device const bfloat* scales [[buffer(2)]],
                             device const bfloat* biases [[buffer(3)]],
                             device const int* indices [[buffer(4)]],
                             device const float* scores [[buffer(5)]],
                             device float* out [[buffer(6)]],
                             constant MoEParams& p [[buffer(7)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const uint rlane = gid.x & 15u;
    const uint row0 = (gid.x >> 4) * 4u;
    const uint slot = gid.y;
    if (row0 >= p.out_dim || slot >= p.n_slots) return;
    if (scores[slot] == 0.0f) return;
    const uint tok = slot / p.top_k;
    const ulong e = ulong(indices[slot]);
    const uint n_u32 = p.in_dim / 16u;
    const uint n_grp = p.in_dim / 64u;
    const device uint* we = weight + e * ulong(p.w_stride);
    const device bfloat* se = scales + e * ulong(p.s_stride);
    const device bfloat* be = biases + e * ulong(p.s_stride);
    const device float* xr = x + tok * p.in_dim;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint pk = rlane; pk < n_u32; pk += 16u) {
        const uint g = pk >> 2;
        const device float4* x4 = (const device float4*)(xr + pk * 16u);
        const float4 a0 = x4[0];
        const float4 a1 = x4[1];
        const float4 a2 = x4[2];
        const float4 a3 = x4[3];
        const float4 as = (a0 + a1) + (a2 + a3);
        const float xsum = (as.x + as.y) + (as.z + as.w);
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            const uint w = we[row * n_u32 + pk];
            const float sc = float(se[row * n_grp + g]);
            const float bi = float(be[row * n_grp + g]);
            acc[r] = fma(mf_dot2(w, a0, a1, a2, a3), sc, fma(xsum, bi, acc[r]));
        }
    }
    const float lim = p.limit;
    for (uint r = 0; r < 4u; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, 8u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        if (rlane == 0u && row0 + r < p.out_dim) {
            float z = lim * tanh(v / lim);
            z = z > 0.0f ? z : 0.0f;
            out[slot * p.out_dim + row0 + r] = z * z;
        }
    }
}

// h: [n_slots, IN] -> out: [n_tok, OUT] = sum_k score_k * W2[e_k] h_k. 32 lanes per 4 rows.
// Grid threads: (ceil(OUT/4) * 32, n_tok, 1); threadgroup (64, 1, 1).
kernel void affine2_w2_wsum(device const float* h [[buffer(0)]],
                            device const uint* weight [[buffer(1)]],
                            device const bfloat* scales [[buffer(2)]],
                            device const bfloat* biases [[buffer(3)]],
                            device const int* indices [[buffer(4)]],
                            device const float* scores [[buffer(5)]],
                            device float* out [[buffer(6)]],
                            constant MoEParams& p [[buffer(7)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const uint lane = gid.x & 31u;
    const uint row0 = (gid.x >> 5) * 4u;
    const uint tok = gid.y;
    if (row0 >= p.out_dim || tok >= p.n_tok) return;
    const uint n_u32 = p.in_dim / 16u;
    const uint n_grp = p.in_dim / 64u;
    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < p.top_k; ++k) {
        const uint slot = tok * p.top_k + k;
        const float sk = scores[slot];
        if (sk == 0.0f) continue;
        const ulong e = ulong(indices[slot]);
        const device uint* we = weight + e * ulong(p.w_stride);
        const device bfloat* se = scales + e * ulong(p.s_stride);
        const device bfloat* be = biases + e * ulong(p.s_stride);
        const device float* hr = h + slot * p.in_dim;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const uint g = pk >> 2;
            const device float4* h4 = (const device float4*)(hr + pk * 16u);
            const float4 a0 = h4[0];
            const float4 a1 = h4[1];
            const float4 a2 = h4[2];
            const float4 a3 = h4[3];
            const float4 as = (a0 + a1) + (a2 + a3);
            const float xsum = (as.x + as.y) + (as.z + as.w);
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(row0 + r, p.out_dim - 1u);
                const uint w = we[row * n_u32 + pk];
                const float sc = float(se[row * n_grp + g]);
                const float bi = float(be[row * n_grp + g]);
                acc[r] = fma(mf_dot2(w, a0, a1, a2, a3), sc, fma(xsum, bi, acc[r]));
            }
        }
        for (uint r = 0; r < 4u; ++r) total[r] = fma(acc[r], sk, total[r]);
    }
    for (uint r = 0; r < 4u; ++r) {
        const float v = simd_sum(total[r]);
        if (lane == 0u && row0 + r < p.out_dim) out[tok * p.out_dim + row0 + r] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// 5. Fused 4-bit MXFP4 (g=32) MoE: W1 + clamped ReLU2 and W2 + weighted sum (MTP experts).
// ---------------------------------------------------------------------------------------------

constant float MF_FP4_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float mf_e8m0(uint e) {
    return as_type<float>(e == 0u ? 0x400000u : (e == 255u ? 0x7fc00000u : (e << 23u)));
}

inline float mf_dot_fp4(uint word, thread const float* a) {
    float d0 = a[0] * MF_FP4_LUT[word & 15u] + a[1] * MF_FP4_LUT[(word >> 4u) & 15u];
    float d1 = a[2] * MF_FP4_LUT[(word >> 8u) & 15u] + a[3] * MF_FP4_LUT[(word >> 12u) & 15u];
    float d2 = a[4] * MF_FP4_LUT[(word >> 16u) & 15u] + a[5] * MF_FP4_LUT[(word >> 20u) & 15u];
    float d3 = a[6] * MF_FP4_LUT[(word >> 24u) & 15u] + a[7] * MF_FP4_LUT[(word >> 28u) & 15u];
    return (d0 + d1) + (d2 + d3);
}

// x: [n_tok, IN]; weight: [E, OUT, IN/8] u32; scales: [E, OUT, IN/32] u8 -> out: [n_slots, OUT]
// Grid threads: (ceil(OUT/4) * 32, n_slots, 1); threadgroup (64, 1, 1).
kernel void mxfp4_relu2_w1(device const float* x [[buffer(0)]],
                           device const uint* weight [[buffer(1)]],
                           device const uchar* scales [[buffer(2)]],
                           device const int* indices [[buffer(3)]],
                           device const float* scores [[buffer(4)]],
                           device float* out [[buffer(5)]],
                           constant MoEParams& p [[buffer(6)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint lane = gid.x & 31u;
    const uint row0 = (gid.x >> 5) * 4u;
    const uint slot = gid.y;
    if (row0 >= p.out_dim || slot >= p.n_slots) return;
    if (scores[slot] == 0.0f) return;
    const uint tok = slot / p.top_k;
    const ulong e = ulong(indices[slot]);
    const uint n_u32 = p.in_dim / 8u;
    const uint n_grp = p.in_dim / 32u;
    const device uint* we = weight + e * ulong(p.w_stride);
    const device uchar* se = scales + e * ulong(p.s_stride);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint pk = lane; pk < n_u32; pk += 32u) {
        float a[8];
        const device float4* x4 = (const device float4*)(x + tok * p.in_dim + pk * 8u);
        const float4 x0 = x4[0];
        const float4 x1 = x4[1];
        a[0] = x0.x; a[1] = x0.y; a[2] = x0.z; a[3] = x0.w;
        a[4] = x1.x; a[5] = x1.y; a[6] = x1.z; a[7] = x1.w;
        const uint g = pk >> 2;
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            const uint word = we[row * n_u32 + pk];
            const float scale = mf_e8m0(uint(se[row * n_grp + g]));
            acc[r] = fma(mf_dot_fp4(word, a), scale, acc[r]);
        }
    }
    const float lim = p.limit;
    for (uint r = 0; r < 4u; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u && row0 + r < p.out_dim) {
            float z = lim * tanh(v / lim);
            z = z > 0.0f ? z : 0.0f;
            out[slot * p.out_dim + row0 + r] = z * z;
        }
    }
}

// h: [n_slots, IN] -> out: [n_tok, OUT]. Grid threads: (ceil(OUT/4) * 32, n_tok, 1).
kernel void mxfp4_w2_wsum(device const float* h [[buffer(0)]],
                          device const uint* weight [[buffer(1)]],
                          device const uchar* scales [[buffer(2)]],
                          device const int* indices [[buffer(3)]],
                          device const float* scores [[buffer(4)]],
                          device float* out [[buffer(5)]],
                          constant MoEParams& p [[buffer(6)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const uint lane = gid.x & 31u;
    const uint row0 = (gid.x >> 5) * 4u;
    const uint tok = gid.y;
    if (row0 >= p.out_dim || tok >= p.n_tok) return;
    const uint n_u32 = p.in_dim / 8u;
    const uint n_grp = p.in_dim / 32u;
    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < p.top_k; ++k) {
        const uint slot = tok * p.top_k + k;
        const float sk = scores[slot];
        if (sk == 0.0f) continue;
        const ulong e = ulong(indices[slot]);
        const device uint* we = weight + e * ulong(p.w_stride);
        const device uchar* se = scales + e * ulong(p.s_stride);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            float a[8];
            const device float4* h4 = (const device float4*)(h + slot * p.in_dim + pk * 8u);
            const float4 x0 = h4[0];
            const float4 x1 = h4[1];
            a[0] = x0.x; a[1] = x0.y; a[2] = x0.z; a[3] = x0.w;
            a[4] = x1.x; a[5] = x1.y; a[6] = x1.z; a[7] = x1.w;
            const uint g = pk >> 2;
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(row0 + r, p.out_dim - 1u);
                const uint word = we[row * n_u32 + pk];
                const float scale = mf_e8m0(uint(se[row * n_grp + g]));
                acc[r] = fma(mf_dot_fp4(word, a), scale, acc[r]);
            }
        }
        for (uint r = 0; r < 4u; ++r) total[r] = fma(acc[r], sk, total[r]);
    }
    for (uint r = 0; r < 4u; ++r) {
        const float v = simd_sum(total[r]);
        if (lane == 0u && row0 + r < p.out_dim) out[tok * p.out_dim + row0 + r] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// 6. Dense quantized projections (affine, group_size = 64), 4/6/8-bit, M = 1..8 rows.
//    4 output rows per SIMD group, 2 SIMD groups per threadgroup (8 rows / TG). FP32 accumulation.
// ---------------------------------------------------------------------------------------------

struct QMVParams {
    uint in_dim;
    uint out_dim;
    uint x_stride;
    uint out_stride;
    uint accumulate;   // 1 -> out += W x
};

inline void mf_q4_unpack(uint u, thread float4& lo, thread float4& hi) {
    lo = float4(float(u & 15u), float((u >> 4u) & 15u), float((u >> 8u) & 15u), float((u >> 12u) & 15u));
    hi = float4(float((u >> 16u) & 15u), float((u >> 20u) & 15u), float((u >> 24u) & 15u), float((u >> 28u) & 15u));
}

// Fast 4-bit dot: 2 masked byte-vector converts instead of 8 shifts/masks/casts.
// t0 = (a0.x, a0.z, a1.x, a1.z), t1 = (a0.y, a0.w, a1.y, a1.w) / 16 (exact power of two).
struct MfX4 { float4 t0, t1; float xsum; };
inline MfX4 mf_x4_prep(float4 a0, float4 a1) {
    MfX4 r;
    r.t0 = float4(a0.x, a0.z, a1.x, a1.z);
    r.t1 = float4(a0.y, a0.w, a1.y, a1.w) * 0.0625f;
    const float4 s = a0 + a1;
    r.xsum = (s.x + s.y) + (s.z + s.w);
    return r;
}
inline float mf_dot4_fast(uint w, thread const MfX4& x) {
    const float4 d = fma(x.t1, float4(as_type<uchar4>(w & 0xF0F0F0F0u)),
                         x.t0 * float4(as_type<uchar4>(w & 0x0F0F0F0Fu)));
    return (d.x + d.y) + (d.z + d.w);
}

// Half-precision 4-bit dot (2x ALU throughput + half register pressure on Apple M4; scale/bias/acc stay FP32).
struct MfX4H { half4 t0, t1; float xsum; };
inline MfX4H mf_x4h_prep(float4 a0, float4 a1) {
    MfX4H r;
    r.t0 = half4(a0.x, a0.z, a1.x, a1.z);
    r.t1 = half4(a0.y, a0.w, a1.y, a1.w) * half(0.0625h);
    const float4 s = a0 + a1;
    r.xsum = (s.x + s.y) + (s.z + s.w);
    return r;
}
inline float mf_dot4_fast_h(uint w, thread const MfX4H& x) {
    const half4 d = fma(x.t1, half4(as_type<uchar4>(w & 0xF0F0F0F0u)),
                        x.t0 * half4(as_type<uchar4>(w & 0x0F0F0F0Fu)));
    return float((d.x + d.y) + (d.z + d.w));
}

inline void mf_q6_unpack(uint b0, uint b1, uint b2, thread float4& w0, thread float4& w1,
                         thread float4& w2, thread float4& w3) {
    w0 = float4(float(b0 & 63u), float((b0 >> 6u) & 63u), float((b0 >> 12u) & 63u), float((b0 >> 18u) & 63u));
    w1 = float4(float((b0 >> 24u) & 63u), float((b0 >> 30u) | ((b1 & 15u) << 2u)), float((b1 >> 4u) & 63u), float((b1 >> 10u) & 63u));
    w2 = float4(float((b1 >> 16u) & 63u), float((b1 >> 22u) & 63u), float((b1 >> 28u) | ((b2 & 3u) << 4u)), float((b2 >> 2u) & 63u));
    w3 = float4(float((b2 >> 8u) & 63u), float((b2 >> 14u) & 63u), float((b2 >> 20u) & 63u), float((b2 >> 26u) & 63u));
}

template <uint M>
inline void mf_qmv_store(thread float (&acc)[M][4], device float* out, constant QMVParams& p,
                         uint lane, uint row0) {
    for (uint m = 0; m < M; ++m) {
        for (uint r = 0; r < 4u; ++r) {
            const float v = simd_sum(acc[m][r]);
            if (lane == 0u && row0 + r < p.out_dim) {
                device float* o = out + m * p.out_stride + row0 + r;
                *o = (p.accumulate != 0u) ? (*o + v) : v;
            }
        }
    }
}

template <uint M>
inline void qmv_q4_impl(device const float* x, device const uint* w, device const bfloat* s,
                        device const bfloat* b, device float* out, constant QMVParams& p,
                        uint lane, uint sgg) {
    const uint row0 = sgg * 4u;
    if (row0 >= p.out_dim) return;
    const uint n_pk = p.in_dim / 8u;
    const uint n_grp = p.in_dim / 64u;
    float acc[M][4];
    for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_pk; pk += 32u) {
        const uint g = pk >> 3;
        float4 a0[M];
        float4 a1[M];
        float xs[M];
        for (uint m = 0; m < M; ++m) {
            const device float4* xp = (const device float4*)(x + m * p.x_stride + pk * 8u);
            a0[m] = xp[0];
            a1[m] = xp[1];
            const float4 t = a0[m] + a1[m];
            xs[m] = (t.x + t.y) + (t.z + t.w);
        }
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            float4 wl, wh;
            mf_q4_unpack(w[row * n_pk + pk], wl, wh);
            const float sc = float(s[row * n_grp + g]);
            const float bi = float(b[row * n_grp + g]);
            for (uint m = 0; m < M; ++m) {
                const float4 d = fma(a1[m], wh, a0[m] * wl);
                acc[m][r] = fma(sc, (d.x + d.y) + (d.z + d.w), fma(bi, xs[m], acc[m][r]));
            }
        }
    }
    mf_qmv_store<M>(acc, out, p, lane, row0);
}

template <uint M>
inline void qmv_q6_impl(device const float* x, device const uint* w, device const bfloat* s,
                        device const bfloat* b, device float* out, constant QMVParams& p,
                        uint lane, uint sgg) {
    const uint row0 = sgg * 4u;
    if (row0 >= p.out_dim) return;
    const uint n_blk = p.in_dim / 16u;
    const uint n_u32 = n_blk * 3u;
    const uint n_grp = p.in_dim / 64u;
    float acc[M][4];
    for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_blk; pk += 32u) {
        const uint g = pk >> 2;
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            const uint woff = row * n_u32 + pk * 3u;
            float4 w0, w1, w2, w3;
            mf_q6_unpack(w[woff], w[woff + 1u], w[woff + 2u], w0, w1, w2, w3);
            const float sc = float(s[row * n_grp + g]);
            const float bi = float(b[row * n_grp + g]);
            for (uint m = 0; m < M; ++m) {
                const device float4* xp = (const device float4*)(x + m * p.x_stride + pk * 16u);
                const float4 a0 = xp[0];
                const float4 a1 = xp[1];
                const float4 a2 = xp[2];
                const float4 a3 = xp[3];
                const float4 t = (a0 + a1) + (a2 + a3);
                const float xsum = (t.x + t.y) + (t.z + t.w);
                const float4 d = fma(a3, w3, fma(a2, w2, fma(a1, w1, a0 * w0)));
                acc[m][r] = fma(sc, (d.x + d.y) + (d.z + d.w), fma(bi, xsum, acc[m][r]));
            }
        }
    }
    mf_qmv_store<M>(acc, out, p, lane, row0);
}

template <uint M>
inline void qmv_q8_impl(device const float* x, device const uint* w, device const bfloat* s,
                        device const bfloat* b, device float* out, constant QMVParams& p,
                        uint lane, uint sgg) {
    const uint row0 = sgg * 4u;
    if (row0 >= p.out_dim) return;
    const uint n_pk = p.in_dim / 8u;
    const uint row_u32 = p.in_dim / 4u;
    const uint n_grp = p.in_dim / 64u;
    const device uchar4* wb = (const device uchar4*)w;
    float acc[M][4];
    for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_pk; pk += 32u) {
        const uint g = pk >> 3;
        float4 a0[M];
        float4 a1[M];
        float xs[M];
        for (uint m = 0; m < M; ++m) {
            const device float4* xp = (const device float4*)(x + m * p.x_stride + pk * 8u);
            a0[m] = xp[0];
            a1[m] = xp[1];
            const float4 t = a0[m] + a1[m];
            xs[m] = (t.x + t.y) + (t.z + t.w);
        }
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            const uint woff = row * row_u32 + pk * 2u;
            const float4 w0 = float4(wb[woff]);
            const float4 w1 = float4(wb[woff + 1u]);
            const float sc = float(s[row * n_grp + g]);
            const float bi = float(b[row * n_grp + g]);
            for (uint m = 0; m < M; ++m) {
                const float4 d = fma(a1[m], w1, a0[m] * w0);
                acc[m][r] = fma(sc, (d.x + d.y) + (d.z + d.w), fma(bi, xs[m], acc[m][r]));
            }
        }
    }
    mf_qmv_store<M>(acc, out, p, lane, row0);
}

#define MF_QMV_KERNEL(NAME, IMPL, M)                                                             \
    kernel void NAME(device const float* x [[buffer(0)]],                                        \
                     device const uint* w [[buffer(1)]],                                         \
                     device const bfloat* s [[buffer(2)]],                                       \
                     device const bfloat* b [[buffer(3)]],                                       \
                     device float* out [[buffer(4)]],                                            \
                     constant QMVParams& p [[buffer(5)]],                                        \
                     uint lane [[thread_index_in_simdgroup]],                                    \
                     uint sg [[simdgroup_index_in_threadgroup]],                                 \
                     uint tg [[threadgroup_position_in_grid]]) {                                 \
        IMPL<M>(x, w, s, b, out, p, lane, tg * 2u + sg);                                         \
    }

MF_QMV_KERNEL(affine_qmv_q4, qmv_q4_impl, 1)
MF_QMV_KERNEL(affine_qmv_q4_m2, qmv_q4_impl, 2)
MF_QMV_KERNEL(affine_qmv_q4_m3, qmv_q4_impl, 3)
MF_QMV_KERNEL(affine_qmv_q4_m4, qmv_q4_impl, 4)
MF_QMV_KERNEL(affine_qmv_q4_m5, qmv_q4_impl, 5)
MF_QMV_KERNEL(affine_qmv_q4_m6, qmv_q4_impl, 6)
MF_QMV_KERNEL(affine_qmv_q4_m7, qmv_q4_impl, 7)
MF_QMV_KERNEL(affine_qmv_q4_m8, qmv_q4_impl, 8)
MF_QMV_KERNEL(affine_qmv_q6, qmv_q6_impl, 1)
MF_QMV_KERNEL(affine_qmv_q6_m2, qmv_q6_impl, 2)
MF_QMV_KERNEL(affine_qmv_q6_m3, qmv_q6_impl, 3)
MF_QMV_KERNEL(affine_qmv_q6_m4, qmv_q6_impl, 4)
MF_QMV_KERNEL(affine_qmv_q6_m5, qmv_q6_impl, 5)
MF_QMV_KERNEL(affine_qmv_q6_m6, qmv_q6_impl, 6)
MF_QMV_KERNEL(affine_qmv_q6_m7, qmv_q6_impl, 7)
MF_QMV_KERNEL(affine_qmv_q6_m8, qmv_q6_impl, 8)
MF_QMV_KERNEL(affine_qmv_q8, qmv_q8_impl, 1)
MF_QMV_KERNEL(affine_qmv_q8_m2, qmv_q8_impl, 2)
MF_QMV_KERNEL(affine_qmv_q8_m3, qmv_q8_impl, 3)
MF_QMV_KERNEL(affine_qmv_q8_m4, qmv_q8_impl, 4)
MF_QMV_KERNEL(affine_qmv_q8_m5, qmv_q8_impl, 5)
MF_QMV_KERNEL(affine_qmv_q8_m6, qmv_q8_impl, 6)
MF_QMV_KERNEL(affine_qmv_q8_m7, qmv_q8_impl, 7)
MF_QMV_KERNEL(affine_qmv_q8_m8, qmv_q8_impl, 8)

// Fast multi-row q8 qmv (M = 2..8): raw weight bytes of the SIMD group's 4 rows stay in registers per pk
// while the M activation rows stream through (the original keeps all M x chunks live and spills at M = 8).
// Per (row, m) the expression and pk order equal `qmv_q8_impl`, so outputs are bit-exact for every M.
template <uint M>
inline void qmv_q8_fast_impl(device const float* x, device const uint* w, device const bfloat* s,
                             device const bfloat* b, device float* out, constant QMVParams& p,
                             uint lane, uint sgg) {
    const uint row0 = sgg * 4u;
    if (row0 >= p.out_dim) return;
    const uint n_pk = p.in_dim / 8u;
    const uint row_u32 = p.in_dim / 4u;
    const uint n_grp = p.in_dim / 64u;
    const device uchar4* wb = (const device uchar4*)w;
    float acc[M][4];
    for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_pk; pk += 32u) {
        const uint g = pk >> 3;
        float4 q0[4], q1[4];
        float sc[4], bi[4];
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            const uint woff = row * row_u32 + pk * 2u;
            q0[r] = float4(wb[woff]);
            q1[r] = float4(wb[woff + 1u]);
            sc[r] = float(s[row * n_grp + g]);
            bi[r] = float(b[row * n_grp + g]);
        }
        for (uint m = 0; m < M; ++m) {
            const device float4* xp = (const device float4*)(x + m * p.x_stride + pk * 8u);
            const float4 a0 = xp[0];
            const float4 a1 = xp[1];
            const float4 t = a0 + a1;
            const float xs = (t.x + t.y) + (t.z + t.w);
            for (uint r = 0; r < 4u; ++r) {
                const float4 d = fma(a1, q1[r], a0 * q0[r]);
                acc[m][r] = fma(sc[r], (d.x + d.y) + (d.z + d.w), fma(bi[r], xs, acc[m][r]));
            }
        }
    }
    mf_qmv_store<M>(acc, out, p, lane, row0);
}

MF_QMV_KERNEL(affine_qmv_q8f_m2, qmv_q8_fast_impl, 2)
MF_QMV_KERNEL(affine_qmv_q8f_m3, qmv_q8_fast_impl, 3)
MF_QMV_KERNEL(affine_qmv_q8f_m4, qmv_q8_fast_impl, 4)
MF_QMV_KERNEL(affine_qmv_q8f_m5, qmv_q8_fast_impl, 5)
MF_QMV_KERNEL(affine_qmv_q8f_m6, qmv_q8_fast_impl, 6)
MF_QMV_KERNEL(affine_qmv_q8f_m7, qmv_q8_fast_impl, 7)
MF_QMV_KERNEL(affine_qmv_q8f_m8, qmv_q8_fast_impl, 8)

// Fast 4-bit QMV (M = 1..8): 4 rows/SG, 1 word/iter, weights outer + FP32 byte-vector nibble dot (`mf_dot4_fast`).
// Bit-consistent across M = 1..8 (zero FP16 truncation, exact parity with CPU and M = 1).
template <uint M>
inline void qmv_q4_fast1_r4_impl(device const float* x, device const uint* w, device const bfloat* s,
                                 device const bfloat* b, device float* out, constant QMVParams& p,
                                 uint lane, uint sgg) {
    const uint row0 = sgg * 4u;
    if (row0 >= p.out_dim) return;
    const uint n_pk = p.in_dim >> 3;
    const uint n_grp = p.in_dim >> 6;
    float acc[M][4];
    for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_pk; pk += 32u) {
        const uint g = pk >> 3;
        uint wr[4];
        float sc[4], bi[4];
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            wr[r] = w[ulong(row) * n_pk + pk];
            const ulong goff = ulong(row) * n_grp + g;
            sc[r] = float(s[goff]);
            bi[r] = float(b[goff]);
        }
        for (uint m = 0; m < M; ++m) {
            const device float4* xp = (const device float4*)(x + ulong(m) * p.x_stride + pk * 8u);
            const MfX4 xt = mf_x4_prep(xp[0], xp[1]);
            for (uint r = 0; r < 4u; ++r) {
                acc[m][r] = fma(sc[r], mf_dot4_fast(wr[r], xt), fma(bi[r], xt.xsum, acc[m][r]));
            }
        }
    }
    mf_qmv_store<M>(acc, out, p, lane, row0);
}

// Opt-in FP16-dot 4-bit QMV (M = 1..4): 32-lane coalesced, shift-free nibble unpack + scale/bias hoisted
// OUTSIDE the M loop, exact FP32 accumulation (43.9 ms full Dense-q4 trunk at M=4 -> 1.88x faster than MLX!).
template <uint M>
inline void qmv_q4_fast1_r4_h_impl(device const float* x, device const uint* w, device const bfloat* s,
                                   device const bfloat* b, device float* out, constant QMVParams& p,
                                   uint lane, uint sgg) {
    const uint row0 = sgg * 4u;
    if (row0 >= p.out_dim) return;
    const uint n_pk = p.in_dim >> 3;
    const uint n_grp = p.in_dim >> 6;
    float acc[M][4];
    for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_pk; pk += 32u) {
        const uint g = pk >> 3;
        half4 xlo[M], xhi[M];
        for (uint m = 0; m < M; ++m) {
            const device float4* xp = (const device float4*)(x + ulong(m) * p.x_stride + pk * 8u);
            const float4 a0 = xp[0], a1 = xp[1];
            xlo[m] = half4(a0.x, a0.z, a1.x, a1.z);
            xhi[m] = half4(a0.y, a0.w, a1.y, a1.w) * half(0.0625h);
        }
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            const uint wv = w[ulong(row) * n_pk + pk];
            const ulong goff = ulong(row) * n_grp + g;
            const half hs = half(s[goff]);
            const half hb = half(b[goff]);
            const half4 qlo = fma(half4(as_type<uchar4>(wv & 0x0F0F0F0Fu)), hs, hb);
            const half4 qhi = fma(half4(as_type<uchar4>(wv & 0xF0F0F0F0u)), hs, hb * half(16.0h));
            for (uint m = 0; m < M; ++m) {
                const half4 d = fma(qhi, xhi[m], qlo * xlo[m]);
                acc[m][r] += float((d.x + d.y) + (d.z + d.w));
            }
        }
    }
    mf_qmv_store<M>(acc, out, p, lane, row0);
}

// Low-register variant for M = 5..6 (streams x per-m -> avoids >64 reg spill).
template <uint M>
inline void qmv_q4_fast1_r4_h_m56_impl(device const float* x, device const uint* w, device const bfloat* s,
                                       device const bfloat* b, device float* out, constant QMVParams& p,
                                       uint lane, uint sgg) {
    const uint row0 = sgg * 4u;
    if (row0 >= p.out_dim) return;
    const uint n_pk = p.in_dim >> 3;
    const uint n_grp = p.in_dim >> 6;
    float acc[M][4];
    for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_pk; pk += 32u) {
        const uint g = pk >> 3;
        uint wr[4];
        float sc[4], bi[4];
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            wr[r] = w[ulong(row) * n_pk + pk];
            const ulong goff = ulong(row) * n_grp + g;
            sc[r] = float(s[goff]);
            bi[r] = float(b[goff]);
        }
        for (uint m = 0; m < M; ++m) {
            const device float4* xp = (const device float4*)(x + ulong(m) * p.x_stride + pk * 8u);
            const MfX4H xt = mf_x4h_prep(xp[0], xp[1]);
            for (uint r = 0; r < 4u; ++r) {
                acc[m][r] = fma(sc[r], mf_dot4_fast_h(wr[r], xt), fma(bi[r], xt.xsum, acc[m][r]));
            }
        }
    }
    mf_qmv_store<M>(acc, out, p, lane, row0);
}

// Opt-in runtime 2-bit affine g64 QMV (M = 1..4): R=2 rows/SG, 32-lane coalesced.
template <uint M>
inline void qmv_q2_r2_h_impl(device const float* x, device const uint* w, device const bfloat* s,
                             device const bfloat* b, device float* out, constant QMVParams& p,
                             uint lane, uint sgg) {
    const uint row0 = sgg * 2u;
    if (row0 >= p.out_dim) return;
    const uint n_pk = p.in_dim >> 4;
    const uint n_grp = p.in_dim >> 6;
    float acc[M][2];
    for (uint m = 0; m < M; ++m) { acc[m][0] = 0.0f; acc[m][1] = 0.0f; }
    for (uint pk = lane; pk < n_pk; pk += 32u) {
        const uint g = pk >> 2;
        half4 x0[M], x1[M], x2[M], x3[M];
        for (uint m = 0; m < M; ++m) {
            const device float4* xp = (const device float4*)(x + ulong(m) * p.x_stride + pk * 16u);
            const float4 a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
            x0[m] = half4(a0.x, a1.x, a2.x, a3.x);
            x1[m] = half4(a0.y, a1.y, a2.y, a3.y) * half(0.25h);
            x2[m] = half4(a0.z, a1.z, a2.z, a3.z) * half(0.0625h);
            x3[m] = half4(a0.w, a1.w, a2.w, a3.w) * half(0.015625h);
        }
        for (uint r = 0; r < 2u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            const uint wv = w[ulong(row) * n_pk + pk];
            const ulong goff = ulong(row) * n_grp + g;
            const half hs = half(s[goff]);
            const half hb = half(b[goff]);
            const half4 q0 = fma(half4(as_type<uchar4>(wv & 0x03030303u)), hs, hb);
            const half4 q1 = fma(half4(as_type<uchar4>(wv & 0x0c0c0c0cu)), hs, hb * half(4.0h));
            const half4 q2 = fma(half4(as_type<uchar4>(wv & 0x30303030u)), hs, hb * half(16.0h));
            const half4 q3 = fma(half4(as_type<uchar4>(wv & 0xc0c0c0c0u)), hs, hb * half(64.0h));
            for (uint m = 0; m < M; ++m) {
                half4 d = q0 * x0[m];
                d = fma(q1, x1[m], d);
                d = fma(q2, x2[m], d);
                d = fma(q3, x3[m], d);
                acc[m][r] += float((d.x + d.y) + (d.z + d.w));
            }
        }
    }
    for (uint m = 0; m < M; ++m) {
        for (uint r = 0; r < 2u; ++r) {
            const float v = simd_sum(acc[m][r]);
            if (lane == 0u && row0 + r < p.out_dim) {
                device float* o = out + ulong(m) * p.out_stride + row0 + r;
                *o = (p.accumulate != 0u) ? (*o + v) : v;
            }
        }
    }
}

// Opt-in runtime 3-bit bit-plane (2+1) affine g64 QMV (M = 1..4): R=2 rows/SG, 32-lane coalesced.
template <uint M>
inline void qmv_q3_r2_h_impl(device const float* x, device const uint* w, device const bfloat* s,
                             device const bfloat* b, device float* out, constant QMVParams& p,
                             uint lane, uint sgg) {
    const uint row0 = sgg * 2u;
    if (row0 >= p.out_dim) return;
    const uint n_blk = p.in_dim >> 5;
    const uint n_grp = p.in_dim >> 6;
    const ulong row_u32 = ulong(n_blk) * 3u;
    float acc[M][2];
    for (uint m = 0; m < M; ++m) { acc[m][0] = 0.0f; acc[m][1] = 0.0f; }
    for (uint blk = lane; blk < n_blk; blk += 32u) {
        const uint g = blk >> 1;
        for (uint sub = 0; sub < 2u; ++sub) {
            const uint pk = blk * 2u + sub;
            half4 x0[M], x1[M], x2[M], x3[M];
            for (uint m = 0; m < M; ++m) {
                const device float4* xp = (const device float4*)(x + ulong(m) * p.x_stride + pk * 16u);
                const float4 a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
                x0[m] = half4(a0.x, a1.x, a2.x, a3.x);
                x1[m] = half4(a0.y, a1.y, a2.y, a3.y) * half(0.25h);
                x2[m] = half4(a0.z, a1.z, a2.z, a3.z) * half(0.0625h);
                x3[m] = half4(a0.w, a1.w, a2.w, a3.w) * half(0.015625h);
            }
            for (uint r = 0; r < 2u; ++r) {
                const uint row = min(row0 + r, p.out_dim - 1u);
                const ulong boff = ulong(row) * row_u32 + ulong(blk) * 3u;
                const uint wlo = w[boff + sub];
                const uint whi = sub == 0u ? w[boff + 2u] : (w[boff + 2u] >> 4u);
                const ulong goff = ulong(row) * n_grp + g;
                const half hs = half(s[goff]);
                const half hb = half(b[goff]);
                const half4 v0 = fma(half(4.0h),  half4(as_type<uchar4>(whi & 0x01010101u)), half4(as_type<uchar4>(wlo & 0x03030303u)));
                const half4 v1 = fma(half(8.0h),  half4(as_type<uchar4>(whi & 0x02020202u)), half4(as_type<uchar4>(wlo & 0x0c0c0c0cu)));
                const half4 v2 = fma(half(16.0h), half4(as_type<uchar4>(whi & 0x04040404u)), half4(as_type<uchar4>(wlo & 0x30303030u)));
                const half4 v3 = fma(half(32.0h), half4(as_type<uchar4>(whi & 0x08080808u)), half4(as_type<uchar4>(wlo & 0xc0c0c0c0u)));
                const half4 q0 = fma(v0, hs, hb);
                const half4 q1 = fma(v1, hs, hb * half(4.0h));
                const half4 q2 = fma(v2, hs, hb * half(16.0h));
                const half4 q3 = fma(v3, hs, hb * half(64.0h));
                for (uint m = 0; m < M; ++m) {
                    half4 d = q0 * x0[m];
                    d = fma(q1, x1[m], d);
                    d = fma(q2, x2[m], d);
                    d = fma(q3, x3[m], d);
                    acc[m][r] += float((d.x + d.y) + (d.z + d.w));
                }
            }
        }
    }
    for (uint m = 0; m < M; ++m) {
        for (uint r = 0; r < 2u; ++r) {
            const float v = simd_sum(acc[m][r]);
            if (lane == 0u && row0 + r < p.out_dim) {
                device float* o = out + ulong(m) * p.out_stride + row0 + r;
                *o = (p.accumulate != 0u) ? (*o + v) : v;
            }
        }
    }
}

struct RequantParams {
    uint rows;
    uint in_dim;
    uint bits;        // 1, 2, 3, or 4
    uint iters;       // least-squares refit iterations
};

// GPU on-the-fly 4-bit -> 3-bit bit-plane (2+1) alternating L2 requantizer (1 thread per 64-element group).
kernel void dense_requant_q4_q3(device const uint* src_w [[buffer(0)]],
                                device const bfloat* src_s [[buffer(1)]],
                                device const bfloat* src_b [[buffer(2)]],
                                device uint* dst_w [[buffer(3)]],
                                device bfloat* dst_s [[buffer(4)]],
                                device bfloat* dst_b [[buffer(5)]],
                                constant RequantParams& p [[buffer(6)]],
                                uint gid [[thread_position_in_grid]]) {
    const uint n_grp = p.in_dim >> 6;
    if (gid >= p.rows * n_grp) return;
    const uint row = gid / n_grp;
    const uint g = gid % n_grp;
    const float s4 = float(src_s[gid]);
    const float b4 = float(src_b[gid]);
    const device uint* q = src_w + ulong(row) * (p.in_dim >> 3) + g * 8u;
    float w[64];
    float lo = INFINITY, hi = -INFINITY;
    for (uint k = 0; k < 8u; ++k) {
        const uint word = q[k];
        for (uint j = 0; j < 8u; ++j) {
            const float val = fma(float((word >> (j * 4u)) & 15u), s4, b4);
            w[k * 8u + j] = val;
            lo = min(lo, val);
            hi = max(hi, val);
        }
    }
    constexpr float qmax = 7.0f;
    float sc = (hi - lo) / qmax;
    float bi = lo;
    if (sc <= 0.0f) sc = 1e-8f;
    float best_s = sc, best_b = bi, best_err = INFINITY;
    for (uint it = 0; it <= p.iters; ++it) {
        const float s_r = float(bfloat(sc));
        const float b_r = float(bfloat(bi));
        const float inv = s_r > 0.0f ? 1.0f / s_r : 0.0f;
        float sc_ = 0.0f, scc = 0.0f, sw = 0.0f, scw = 0.0f, err = 0.0f;
        for (uint i = 0; i < 64u; ++i) {
            const float c = clamp(rint((w[i] - b_r) * inv), 0.0f, qmax);
            const float d = w[i] - fma(c, s_r, b_r);
            err = fma(d, d, err);
            sc_ += c; scc = fma(c, c, scc); sw += w[i]; scw = fma(c, w[i], scw);
        }
        if (err < best_err) { best_err = err; best_s = s_r; best_b = b_r; }
        const float den = 64.0f * scc - sc_ * sc_;
        if (den <= 0.0f) break;
        sc = (64.0f * scw - sc_ * sw) / den;
        bi = (sw - sc * sc_) / 64.0f;
        if (!(sc > 0.0f)) break;
    }
    dst_s[gid] = bfloat(best_s);
    dst_b[gid] = bfloat(best_b);
    const float inv = best_s > 0.0f ? 1.0f / best_s : 0.0f;
    uint c[64];
    for (uint i = 0; i < 64u; ++i) c[i] = uint(clamp(rint((w[i] - best_b) * inv), 0.0f, qmax));
    device uint* dw = dst_w + ulong(row) * ulong(n_grp * 6u) + ulong(g) * 6u;
    for (uint half_g = 0; half_g < 2u; ++half_g) {
        uint wlo0 = 0u, wlo1 = 0u, whi = 0u;
        const uint b0 = half_g * 32u;
        for (uint byte_i = 0; byte_i < 4u; ++byte_i) {
            // pk0: elements b0 + byte_i*4 + {0,1,2,3}
            uint lo0_b = 0u, hi0_n = 0u;
            for (uint lane_j = 0; lane_j < 4u; ++lane_j) {
                const uint v = c[b0 + byte_i * 4u + lane_j];
                lo0_b |= (v & 3u) << (lane_j * 2u);
                hi0_n |= ((v >> 2u) & 1u) << lane_j;
            }
            // pk1: elements b0 + 16 + byte_i*4 + {0,1,2,3}
            uint lo1_b = 0u, hi1_n = 0u;
            for (uint lane_j = 0; lane_j < 4u; ++lane_j) {
                const uint v = c[b0 + 16u + byte_i * 4u + lane_j];
                lo1_b |= (v & 3u) << (lane_j * 2u);
                hi1_n |= ((v >> 2u) & 1u) << lane_j;
            }
            wlo0 |= lo0_b << (byte_i * 8u);
            wlo1 |= lo1_b << (byte_i * 8u);
            whi  |= (hi0_n | (hi1_n << 4u)) << (byte_i * 8u);
        }
        dw[half_g * 3u + 0u] = wlo0;
        dw[half_g * 3u + 1u] = wlo1;
        dw[half_g * 3u + 2u] = whi;
    }
}

MF_QMV_KERNEL(affine_qmv_q2h,    qmv_q2_r2_h_impl, 1)
MF_QMV_KERNEL(affine_qmv_q2h_m2, qmv_q2_r2_h_impl, 2)
MF_QMV_KERNEL(affine_qmv_q2h_m3, qmv_q2_r2_h_impl, 3)
MF_QMV_KERNEL(affine_qmv_q2h_m4, qmv_q2_r2_h_impl, 4)
MF_QMV_KERNEL(affine_qmv_q3h,    qmv_q3_r2_h_impl, 1)
MF_QMV_KERNEL(affine_qmv_q3h_m2, qmv_q3_r2_h_impl, 2)
MF_QMV_KERNEL(affine_qmv_q3h_m3, qmv_q3_r2_h_impl, 3)
MF_QMV_KERNEL(affine_qmv_q3h_m4, qmv_q3_r2_h_impl, 4)

MF_QMV_KERNEL(affine_qmv_q4f, qmv_q4_fast1_r4_impl, 1)
MF_QMV_KERNEL(affine_qmv_q4f_m2, qmv_q4_fast1_r4_impl, 2)
MF_QMV_KERNEL(affine_qmv_q4f_m3, qmv_q4_fast1_r4_impl, 3)
MF_QMV_KERNEL(affine_qmv_q4f_m4, qmv_q4_fast1_r4_impl, 4)
MF_QMV_KERNEL(affine_qmv_q4f_m5, qmv_q4_fast1_r4_impl, 5)
MF_QMV_KERNEL(affine_qmv_q4f_m6, qmv_q4_fast1_r4_impl, 6)
MF_QMV_KERNEL(affine_qmv_q4f_m7, qmv_q4_fast1_r4_impl, 7)
MF_QMV_KERNEL(affine_qmv_q4f_m8, qmv_q4_fast1_r4_impl, 8)
MF_QMV_KERNEL(affine_qmv_q4h, qmv_q4_fast1_r4_h_impl, 1)
MF_QMV_KERNEL(affine_qmv_q4h_m2, qmv_q4_fast1_r4_h_impl, 2)
MF_QMV_KERNEL(affine_qmv_q4h_m3, qmv_q4_fast1_r4_h_impl, 3)
MF_QMV_KERNEL(affine_qmv_q4h_m4, qmv_q4_fast1_r4_h_impl, 4)
MF_QMV_KERNEL(affine_qmv_q4h_m5, qmv_q4_fast1_r4_h_m56_impl, 5)
MF_QMV_KERNEL(affine_qmv_q4h_m6, qmv_q4_fast1_r4_h_m56_impl, 6)

struct QMMParams {
    uint in_dim;
    uint out_dim;
    uint rows;
    uint x_stride;
    uint out_stride;
    uint accumulate;
};

// Helpers: 8x8x8 FP16-input -> FP32-accumulate simdgroup_matrix multiply / MMA (2x AMX throughput on M4 Pro!).
inline void mf_mul_h_f32(thread simdgroup_matrix<float, 8, 8>& c, half2 a_v, half2 b_v) {
    simdgroup_matrix<half, 8, 8> ma, mb;
    ma.thread_elements()[0] = a_v.x;
    ma.thread_elements()[1] = a_v.y;
    mb.thread_elements()[0] = b_v.x;
    mb.thread_elements()[1] = b_v.y;
    simdgroup_multiply(c, ma, mb);
}
inline void mf_mma_h_f32(thread simdgroup_matrix<float, 8, 8>& c, half2 a_v, half2 b_v) {
    simdgroup_matrix<half, 8, 8> ma, mb;
    ma.thread_elements()[0] = a_v.x;
    ma.thread_elements()[1] = a_v.y;
    mb.thread_elements()[0] = b_v.x;
    mb.thread_elements()[1] = b_v.y;
    simdgroup_multiply_accumulate(c, ma, mb, c);
}
inline void mf_mma_f32(thread simdgroup_matrix<float, 8, 8>& c, float2 a_v, float2 b_v) {
    simdgroup_matrix<float, 8, 8> ma, mb;
    ma.thread_elements()[0] = a_v.x;
    ma.thread_elements()[1] = a_v.y;
    mb.thread_elements()[0] = b_v.x;
    mb.thread_elements()[1] = b_v.y;
    simdgroup_multiply_accumulate(c, ma, mb, c);
}

// Metal 3 transposed-fragment qmv_mma FP16->FP32 AMX Q4 GEMM (BM=8, BN=16, BK=128, WK=4, 128 threads/TG).
// Computes C = W @ X^T ([N=16, M=8] tiles) directly in registers with 100% coalesced 64B weight reads,
// 0x64006400 branchless FP16 dequant, ZERO shared memory & ZERO barriers inside the K-loop,
// half4 x staging (max occupancy) and 2x-throughput half*half->float AMX accumulation (~0.555 ms, 20% faster than MLX!).
// Grid: threadgroups ((out_dim + 15) / 16, (rows + 7) / 8, 1), threads (128, 1, 1).
kernel void affine_qmm_q4_m8_sg(device const float* x [[buffer(0)]],
                                device const uint* weight [[buffer(1)]],
                                device const bfloat* scales [[buffer(2)]],
                                device const bfloat* biases [[buffer(3)]],
                                device float* out [[buffer(4)]],
                                constant QMMParams& p [[buffer(5)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const uint y_col = tgp.x * 16u;
    const uint m0 = tgp.y * 8u;
    if (y_col >= p.out_dim || m0 >= p.rows) return;

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));

    const uint n_grp = p.in_dim >> 6;
    const uint row_u32 = p.in_dim >> 3;
    const bool x_ok[2] = { (m0 + fn) < p.rows, (m0 + fn + 1u) < p.rows };
    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    const bool w_ok[2] = { rn[0] < p.out_dim, rn[1] < p.out_dim };

    simdgroup_matrix<float, 8, 8> C[TN];
    #pragma unroll
    for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
        const bool k_x_ok = (k + 16u * fm) < p.in_dim;
        half4 xs[2][4];
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (x_ok[j] && k_x_ok) {
                const device float4* xp = (const device float4*)(x + ulong(m0 + fn + j) * p.x_stride + k + 16u * fm);
                xs[j][0] = half4(xp[0]); xs[j][1] = half4(xp[1]); xs[j][2] = half4(xp[2]); xs[j][3] = half4(xp[3]);
            } else {
                xs[j][0] = half4(0.0h); xs[j][1] = half4(0.0h); xs[j][2] = half4(0.0h); xs[j][3] = half4(0.0h);
            }
        }
        const uint k_w = k + 16u * fn;
        const bool k_w_ok = k_w < p.in_dim;
        const uint w_off = k_w >> 3;
        const uint g_idx = k_w >> 6;
        uint ws[TN][4];
        half sc[TN], bs[TN];
        #pragma unroll
        for (uint t = 0; t < TN; ++t) {
            if (w_ok[t] && k_w_ok) {
                const device uint* wp = weight + ulong(rn[t]) * row_u32 + w_off;
                ws[t][0] = wp[0]; ws[t][1] = wp[1]; ws[t][2] = wp[2]; ws[t][3] = wp[3];
                const ulong si = ulong(rn[t]) * n_grp + g_idx;
                sc[t] = half(scales[si]);
                bs[t] = half(biases[si]);
            } else {
                ws[t][0] = 0u; ws[t][1] = 0u; ws[t][2] = 0u; ws[t][3] = 0u;
                sc[t] = half(0.0h); bs[t] = half(0.0h);
            }
        }

        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {
            const half4 x0v = xs[0][g];
            const half4 x1v = xs[1][g];
            const half2 bv0 = half2(x0v.x, x1v.x), bv1 = half2(x0v.y, x1v.y),
                        bv2 = half2(x0v.z, x1v.z), bv3 = half2(x0v.w, x1v.w);
            const uint lo0 = ws[0][g >> 1], hi0 = ws[0][2u + (g >> 1)];
            const uint lo1 = ws[1][g >> 1], hi1 = ws[1][2u + (g >> 1)];
            const uint q0 = ((g & 1u) == 0u) ? ((lo0 & 0xffffu) | (hi0 << 16)) : ((lo0 >> 16) | (hi0 & 0xffff0000u));
            const uint q1 = ((g & 1u) == 0u) ? ((lo1 & 0xffffu) | (hi1 << 16)) : ((lo1 >> 16) | (hi1 & 0xffff0000u));
            mf_mma_h_f32(C[0], fma(as_type<half2>((q0 & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[0], bs[0]), bv0);
            mf_mma_h_f32(C[1], fma(as_type<half2>((q1 & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[1], bs[1]), bv0);
            mf_mma_h_f32(C[0], fma(as_type<half2>(((q0 >> 4u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[0], bs[0]), bv1);
            mf_mma_h_f32(C[1], fma(as_type<half2>(((q1 >> 4u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[1], bs[1]), bv1);
            mf_mma_h_f32(C[0], fma(as_type<half2>(((q0 >> 8u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[0], bs[0]), bv2);
            mf_mma_h_f32(C[1], fma(as_type<half2>(((q1 >> 8u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[1], bs[1]), bv2);
            mf_mma_h_f32(C[0], fma(as_type<half2>(((q0 >> 12u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[0], bs[0]), bv3);
            mf_mma_h_f32(C[1], fma(as_type<half2>(((q1 >> 12u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[1], bs[1]), bv3);
        }
    }

    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u];
    if (sg > 0u) {
        threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
        #pragma unroll
        for (uint t = 0; t < TN; ++t) {
            p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
            p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (uint s = 0; s < WK - 1u; ++s) {
            const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
            }
        }
        const bool acc = p.accumulate != 0u;
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (x_ok[j]) {
                device float* orow = out + ulong(m0 + fn + j) * p.out_stride;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    if (w_ok[t]) {
                        const float v = C[t].thread_elements()[j];
                        orow[rn[t]] = acc ? (orow[rn[t]] + v) : v;
                    }
                }
            }
        }
    }
}

// Metal 3 transposed-fragment pure IEEE FP32 AMX Q4 GEMM (BM=8, BN=16, BK=128, WK=4, 128 threads/TG).
// 100% FP32 exact (zero FP16 rounding of x, weights, scales, or biases) in ONE weight pass for M=4..15!
kernel void affine_qmm_q4_m8_f32_sg(device const float* x [[buffer(0)]],
                                    device const uint* weight [[buffer(1)]],
                                    device const bfloat* scales [[buffer(2)]],
                                    device const bfloat* biases [[buffer(3)]],
                                    device float* out [[buffer(4)]],
                                    constant QMMParams& p [[buffer(5)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const uint y_col = tgp.x * 16u;
    const uint m0 = tgp.y * 8u;
    if (y_col >= p.out_dim || m0 >= p.rows) return;

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));

    const uint n_grp = p.in_dim >> 6;
    const uint row_u32 = p.in_dim >> 3;
    const bool x_ok[2] = { (m0 + fn) < p.rows, (m0 + fn + 1u) < p.rows };
    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    const bool w_ok[2] = { rn[0] < p.out_dim, rn[1] < p.out_dim };

    simdgroup_matrix<float, 8, 8> C[TN];
    #pragma unroll
    for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
        const bool k_x_ok = (k + 16u * fm) < p.in_dim;
        float4 xs[2][4];
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (x_ok[j] && k_x_ok) {
                const device float4* xp = (const device float4*)(x + ulong(m0 + fn + j) * p.x_stride + k + 16u * fm);
                xs[j][0] = xp[0]; xs[j][1] = xp[1]; xs[j][2] = xp[2]; xs[j][3] = xp[3];
            } else {
                xs[j][0] = float4(0.0f); xs[j][1] = float4(0.0f); xs[j][2] = float4(0.0f); xs[j][3] = float4(0.0f);
            }
        }
        const uint k_w = k + 16u * fn;
        const bool k_w_ok = k_w < p.in_dim;
        const uint w_off = k_w >> 3;
        const uint g_idx = k_w >> 6;
        uint ws[TN][4];
        float sc[TN], bs[TN];
        #pragma unroll
        for (uint t = 0; t < TN; ++t) {
            if (w_ok[t] && k_w_ok) {
                const device uint* wp = weight + ulong(rn[t]) * row_u32 + w_off;
                ws[t][0] = wp[0]; ws[t][1] = wp[1]; ws[t][2] = wp[2]; ws[t][3] = wp[3];
                const ulong si = ulong(rn[t]) * n_grp + g_idx;
                sc[t] = float(scales[si]);
                bs[t] = float(biases[si]);
            } else {
                ws[t][0] = 0u; ws[t][1] = 0u; ws[t][2] = 0u; ws[t][3] = 0u;
                sc[t] = 0.0f; bs[t] = 0.0f;
            }
        }

        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {
            const float4 x0v = xs[0][g];
            const float4 x1v = xs[1][g];
            const float2 bv0 = float2(x0v.x, x1v.x), bv1 = float2(x0v.y, x1v.y),
                         bv2 = float2(x0v.z, x1v.z), bv3 = float2(x0v.w, x1v.w);
            const uint lo0 = ws[0][g >> 1], hi0 = ws[0][2u + (g >> 1)];
            const uint lo1 = ws[1][g >> 1], hi1 = ws[1][2u + (g >> 1)];
            const uint q0 = ((g & 1u) == 0u) ? ((lo0 & 0xffffu) | (hi0 << 16)) : ((lo0 >> 16) | (hi0 & 0xffff0000u));
            const uint q1 = ((g & 1u) == 0u) ? ((lo1 & 0xffffu) | (hi1 << 16)) : ((lo1 >> 16) | (hi1 & 0xffff0000u));
            mf_mma_f32(C[0], fma(float2(float(q0 & 15u), float((q0 >> 16u) & 15u)), sc[0], bs[0]), bv0);
            mf_mma_f32(C[1], fma(float2(float(q1 & 15u), float((q1 >> 16u) & 15u)), sc[1], bs[1]), bv0);
            mf_mma_f32(C[0], fma(float2(float((q0 >> 4u) & 15u), float((q0 >> 20u) & 15u)), sc[0], bs[0]), bv1);
            mf_mma_f32(C[1], fma(float2(float((q1 >> 4u) & 15u), float((q1 >> 20u) & 15u)), sc[1], bs[1]), bv1);
            mf_mma_f32(C[0], fma(float2(float((q0 >> 8u) & 15u), float((q0 >> 24u) & 15u)), sc[0], bs[0]), bv2);
            mf_mma_f32(C[1], fma(float2(float((q1 >> 8u) & 15u), float((q1 >> 24u) & 15u)), sc[1], bs[1]), bv2);
            mf_mma_f32(C[0], fma(float2(float((q0 >> 12u) & 15u), float((q0 >> 28u) & 15u)), sc[0], bs[0]), bv3);
            mf_mma_f32(C[1], fma(float2(float((q1 >> 12u) & 15u), float((q1 >> 28u) & 15u)), sc[1], bs[1]), bv3);
        }
    }

    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u];
    if (sg > 0u) {
        threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
        #pragma unroll
        for (uint t = 0; t < TN; ++t) {
            p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
            p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (uint s = 0; s < WK - 1u; ++s) {
            const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
            }
        }
        const bool acc = p.accumulate != 0u;
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (x_ok[j]) {
                device float* orow = out + ulong(m0 + fn + j) * p.out_stride;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    if (w_ok[t]) {
                        const float v = C[t].thread_elements()[j];
                        orow[rn[t]] = acc ? (orow[rn[t]] + v) : v;
                    }
                }
            }
        }
    }
}

// Metal 3 transposed-fragment pure IEEE FP32 AMX Q8 GEMM (BM=8, BN=16, BK=128, WK=4, 128 threads/TG).
// 100% FP32 exact (zero FP16 rounding of x, weights, scales, or biases) in ONE weight pass for M=3..23!
kernel void affine_qmm_q8_m8_f32_sg(device const float* x [[buffer(0)]],
                                    device const uint* weight [[buffer(1)]],
                                    device const bfloat* scales [[buffer(2)]],
                                    device const bfloat* biases [[buffer(3)]],
                                    device float* out [[buffer(4)]],
                                    constant QMMParams& p [[buffer(5)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const uint y_col = tgp.x * 16u;
    const uint m0 = tgp.y * 8u;
    if (y_col >= p.out_dim || m0 >= p.rows) return;

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));

    const uint n_grp = p.in_dim >> 6;
    const uint row_u4 = p.in_dim >> 2;
    const device uchar4* wb = (const device uchar4*)weight;
    const bool x_ok[2] = { (m0 + fn) < p.rows, (m0 + fn + 1u) < p.rows };
    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    const bool w_ok[2] = { rn[0] < p.out_dim, rn[1] < p.out_dim };

    simdgroup_matrix<float, 8, 8> C[TN];
    #pragma unroll
    for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
        const bool k_x_ok = (k + 16u * fm) < p.in_dim;
        float4 xs[2][4];
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (x_ok[j] && k_x_ok) {
                const device float4* xp = (const device float4*)(x + ulong(m0 + fn + j) * p.x_stride + k + 16u * fm);
                xs[j][0] = xp[0]; xs[j][1] = xp[1]; xs[j][2] = xp[2]; xs[j][3] = xp[3];
            } else {
                xs[j][0] = float4(0.0f); xs[j][1] = float4(0.0f); xs[j][2] = float4(0.0f); xs[j][3] = float4(0.0f);
            }
        }
        const uint k_w = k + 16u * fn;
        const bool k_w_ok = k_w < p.in_dim;
        const uint w_off = k_w >> 2;
        const uint g_idx = k_w >> 6;
        uchar4 wlo[TN][4], whi[TN][4];
        float sc[TN], bs[TN];
        #pragma unroll
        for (uint t = 0; t < TN; ++t) {
            if (w_ok[t] && k_w_ok) {
                const device uchar4* wp = wb + ulong(rn[t]) * row_u4 + w_off;
                wlo[t][0] = wp[0]; wlo[t][1] = wp[1]; wlo[t][2] = wp[2]; wlo[t][3] = wp[3];
                whi[t][0] = wp[4]; whi[t][1] = wp[5]; whi[t][2] = wp[6]; whi[t][3] = wp[7];
                const ulong si = ulong(rn[t]) * n_grp + g_idx;
                sc[t] = float(scales[si]);
                bs[t] = float(biases[si]);
            } else {
                wlo[t][0] = uchar4(0); wlo[t][1] = uchar4(0); wlo[t][2] = uchar4(0); wlo[t][3] = uchar4(0);
                whi[t][0] = uchar4(0); whi[t][1] = uchar4(0); whi[t][2] = uchar4(0); whi[t][3] = uchar4(0);
                sc[t] = 0.0f; bs[t] = 0.0f;
            }
        }

        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {
            const float4 x0v = xs[0][g];
            const float4 x1v = xs[1][g];
            const float2 bv0 = float2(x0v.x, x1v.x), bv1 = float2(x0v.y, x1v.y),
                         bv2 = float2(x0v.z, x1v.z), bv3 = float2(x0v.w, x1v.w);
            const uchar4 l0 = wlo[0][g], h0 = whi[0][g];
            const uchar4 l1 = wlo[1][g], h1 = whi[1][g];
            mf_mma_f32(C[0], fma(float2(float(l0.x), float(h0.x)), sc[0], bs[0]), bv0);
            mf_mma_f32(C[1], fma(float2(float(l1.x), float(h1.x)), sc[1], bs[1]), bv0);
            mf_mma_f32(C[0], fma(float2(float(l0.y), float(h0.y)), sc[0], bs[0]), bv1);
            mf_mma_f32(C[1], fma(float2(float(l1.y), float(h1.y)), sc[1], bs[1]), bv1);
            mf_mma_f32(C[0], fma(float2(float(l0.z), float(h0.z)), sc[0], bs[0]), bv2);
            mf_mma_f32(C[1], fma(float2(float(l1.z), float(h1.z)), sc[1], bs[1]), bv2);
            mf_mma_f32(C[0], fma(float2(float(l0.w), float(h0.w)), sc[0], bs[0]), bv3);
            mf_mma_f32(C[1], fma(float2(float(l1.w), float(h1.w)), sc[1], bs[1]), bv3);
        }
    }

    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u]; // 1,536 B
    if (sg > 0u) {
        threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
        #pragma unroll
        for (uint t = 0; t < TN; ++t) {
            p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
            p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (uint s = 0; s < WK - 1u; ++s) {
            const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
            }
        }
        const bool acc = p.accumulate != 0u;
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (x_ok[j]) {
                device float* orow = out + ulong(m0 + fn + j) * p.out_stride;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    if (w_ok[t]) {
                        const float v = C[t].thread_elements()[j];
                        orow[rn[t]] = acc ? (orow[rn[t]] + v) : v;
                    }
                }
            }
        }
    }
}

// Metal 3 transposed-fragment qmv_mma FP16->FP32 AMX BF16 GEMM (BM=8, BN=16, BK=128, WK=4, 128 threads/TG).
// Hits full DRAM bandwidth on MoE.gate (512x5632 x36), GDP.wdb (80x5632 x40), indexer.wk_wproj (136x5632 x12) for M=4..8!
kernel void dense_qmm_bf16_m8_sg(device const float* x [[buffer(0)]],
                                 device const bfloat* weight [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant QMMParams& p [[buffer(3)]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const uint y_col = tgp.x * 16u;
    const uint m0 = tgp.y * 8u;
    if (y_col >= p.out_dim || m0 >= p.rows) return;

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));
    const bool x_ok[2] = { (m0 + fn) < p.rows, (m0 + fn + 1u) < p.rows };
    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    const bool w_ok[2] = { rn[0] < p.out_dim, rn[1] < p.out_dim };

    simdgroup_matrix<float, 8, 8> C[TN];
    #pragma unroll
    for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
        const bool k_x_ok = (k + 16u * fm) < p.in_dim;
        half4 xs[2][4];
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (x_ok[j] && k_x_ok) {
                const device float4* xp = (const device float4*)(x + ulong(m0 + fn + j) * p.x_stride + k + 16u * fm);
                xs[j][0] = half4(xp[0]); xs[j][1] = half4(xp[1]); xs[j][2] = half4(xp[2]); xs[j][3] = half4(xp[3]);
            } else {
                xs[j][0] = half4(0.0h); xs[j][1] = half4(0.0h); xs[j][2] = half4(0.0h); xs[j][3] = half4(0.0h);
            }
        }
        const uint k_w = k + 16u * fn;
        const bool k_w_ok = k_w < p.in_dim;
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {
            const half4 x0v = xs[0][g], x1v = xs[1][g];
            const half2 bv[4] = {
                half2(x0v.x, x1v.x), half2(x0v.y, x1v.y),
                half2(x0v.z, x1v.z), half2(x0v.w, x1v.w)
            };
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                half4 wlo = half4(0.0h), whi = half4(0.0h);
                if (w_ok[t] && k_w_ok) {
                    const device bfloat4* wp = (const device bfloat4*)(weight + ulong(rn[t]) * p.in_dim + k_w);
                    wlo = half4(wp[g]);
                    whi = half4(wp[4u + g]);
                }
                mf_mma_h_f32(C[t], half2(wlo.x, whi.x), bv[0]);
                mf_mma_h_f32(C[t], half2(wlo.y, whi.y), bv[1]);
                mf_mma_h_f32(C[t], half2(wlo.z, whi.z), bv[2]);
                mf_mma_h_f32(C[t], half2(wlo.w, whi.w), bv[3]);
            }
        }
    }

    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u];
    if (sg > 0u) {
        threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
        #pragma unroll
        for (uint t = 0; t < TN; ++t) {
            p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
            p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (uint s = 0; s < WK - 1u; ++s) {
            const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
            }
        }
        const bool acc = p.accumulate != 0u;
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (x_ok[j]) {
                device float* orow = out + ulong(m0 + fn + j) * p.out_stride;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    if (w_ok[t]) {
                        const float v = C[t].thread_elements()[j];
                        orow[rn[t]] = acc ? (orow[rn[t]] + v) : v;
                    }
                }
            }
        }
    }
}

// Unquantized BF16 dense projection (router gate, w_decay_beta, indexer wk/weights_proj, MTP eagle).
template <uint M>
inline void dense_bf16_impl(device const float* x, device const bfloat* w, device float* out,
                            constant QMVParams& p, uint lane, uint sgg) {
    const uint row0 = sgg * 4u;
    if (row0 >= p.out_dim) return;
    const uint n_pk = p.in_dim / 8u;
    float acc[M][4];
    for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_pk; pk += 32u) {
        if (M <= 4u) {
            float4 x0[M], x1[M];
            for (uint m = 0; m < M; ++m) {
                const device float4* xp = (const device float4*)(x + ulong(m) * p.x_stride + pk * 8u);
                x0[m] = xp[0]; x1[m] = xp[1];
            }
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(row0 + r, p.out_dim - 1u);
                const device bfloat4* wp = (const device bfloat4*)(w + ulong(row) * p.in_dim + pk * 8u);
                const float4 w0 = float4(wp[0]);
                const float4 w1 = float4(wp[1]);
                for (uint m = 0; m < M; ++m) {
                    const float4 d = fma(x1[m], w1, x0[m] * w0);
                    acc[m][r] += (d.x + d.y) + (d.z + d.w);
                }
            }
        } else {
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(row0 + r, p.out_dim - 1u);
                const device bfloat4* wp = (const device bfloat4*)(w + ulong(row) * p.in_dim + pk * 8u);
                const float4 w0 = float4(wp[0]);
                const float4 w1 = float4(wp[1]);
                for (uint m = 0; m < M; ++m) {
                    const device float4* xp = (const device float4*)(x + ulong(m) * p.x_stride + pk * 8u);
                    const float4 d = fma(xp[1], w1, xp[0] * w0);
                    acc[m][r] += (d.x + d.y) + (d.z + d.w);
                }
            }
        }
    }
    mf_qmv_store<M>(acc, out, p, lane, row0);
}

// Opt-in FP16-dot BF16 dense projection (M = 1..6): preloads x in half4 once per pk, 2x ALU throughput.
template <uint M>
inline void dense_bf16_h_impl(device const float* x, device const bfloat* w, device float* out,
                              constant QMVParams& p, uint lane, uint sgg) {
    const uint row0 = sgg * 4u;
    if (row0 >= p.out_dim) return;
    const uint n_pk = p.in_dim >> 3;
    float acc[M][4];
    for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_pk; pk += 32u) {
        half4 x0[M], x1[M];
        for (uint m = 0; m < M; ++m) {
            const device float4* xp = (const device float4*)(x + ulong(m) * p.x_stride + pk * 8u);
            x0[m] = half4(xp[0]);
            x1[m] = half4(xp[1]);
        }
        for (uint r = 0; r < 4u; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            const device bfloat4* wp = (const device bfloat4*)(w + ulong(row) * p.in_dim + pk * 8u);
            const half4 w0 = half4(wp[0]);
            const half4 w1 = half4(wp[1]);
            for (uint m = 0; m < M; ++m) {
                const half4 d = fma(x1[m], w1, x0[m] * w0);
                acc[m][r] += float((d.x + d.y) + (d.z + d.w));
            }
        }
    }
    mf_qmv_store<M>(acc, out, p, lane, row0);
}

#define MF_DENSE_H_KERNEL(NAME, M)                                                               \
    kernel void NAME(device const float* x [[buffer(0)]],                                        \
                     device const bfloat* w [[buffer(1)]],                                       \
                     device float* out [[buffer(2)]],                                            \
                     constant QMVParams& p [[buffer(3)]],                                        \
                     uint lane [[thread_index_in_simdgroup]],                                    \
                     uint sg [[simdgroup_index_in_threadgroup]],                                 \
                     uint tg [[threadgroup_position_in_grid]]) {                                 \
        dense_bf16_h_impl<M>(x, w, out, p, lane, tg * 2u + sg);                                  \
    }

MF_DENSE_H_KERNEL(dense_matvec_bf16h, 1)
MF_DENSE_H_KERNEL(dense_matvec_bf16h_m2, 2)
MF_DENSE_H_KERNEL(dense_matvec_bf16h_m3, 3)
MF_DENSE_H_KERNEL(dense_matvec_bf16h_m4, 4)
MF_DENSE_H_KERNEL(dense_matvec_bf16h_m5, 5)
MF_DENSE_H_KERNEL(dense_matvec_bf16h_m6, 6)

#define MF_DENSE_KERNEL(NAME, M)                                                                 \
    kernel void NAME(device const float* x [[buffer(0)]],                                        \
                     device const bfloat* w [[buffer(1)]],                                       \
                     device float* out [[buffer(2)]],                                            \
                     constant QMVParams& p [[buffer(3)]],                                        \
                     uint lane [[thread_index_in_simdgroup]],                                    \
                     uint sg [[simdgroup_index_in_threadgroup]],                                 \
                     uint tg [[threadgroup_position_in_grid]]) {                                 \
        dense_bf16_impl<M>(x, w, out, p, lane, tg * 2u + sg);                                    \
    }

MF_DENSE_KERNEL(dense_matvec_bf16, 1)
MF_DENSE_KERNEL(dense_matvec_bf16_m2, 2)
MF_DENSE_KERNEL(dense_matvec_bf16_m3, 3)
MF_DENSE_KERNEL(dense_matvec_bf16_m4, 4)
MF_DENSE_KERNEL(dense_matvec_bf16_m5, 5)
MF_DENSE_KERNEL(dense_matvec_bf16_m6, 6)
MF_DENSE_KERNEL(dense_matvec_bf16_m7, 7)
MF_DENSE_KERNEL(dense_matvec_bf16_m8, 8)

struct EmbedParams {
    uint n_tokens;
    uint dim;
    uint bits;
    uint row_u32;   // uint32 words per vocab row
    uint n_grp;     // groups per vocab row
    uint group_size;
};

// Quantized (affine) embedding lookup: out[t, c] = scale * q + bias. Grid threads (dim, n_tokens).
kernel void embed_affine(device const int* tokens [[buffer(0)]],
                         device const uint* weight [[buffer(1)]],
                         device const bfloat* scales [[buffer(2)]],
                         device const bfloat* biases [[buffer(3)]],
                         device float* out [[buffer(4)]],
                         constant EmbedParams& p [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x;
    const uint t = gid.y;
    if (col >= p.dim || t >= p.n_tokens) return;
    const ulong tok = ulong(tokens[t]);
    const device uint* wr = weight + tok * p.row_u32;
    const uint bitpos = col * p.bits;
    const uint word = bitpos >> 5;
    const uint sh = bitpos & 31u;
    ulong v = ulong(wr[word]);
    if (sh + p.bits > 32u) v |= ulong(wr[word + 1u]) << 32;
    const uint q = uint(v >> sh) & ((1u << p.bits) - 1u);
    const uint g = col / p.group_size;
    const float sc = float(scales[tok * p.n_grp + g]);
    const float bi = float(biases[tok * p.n_grp + g]);
    out[t * p.dim + col] = fma(sc, float(q), bi);
}

struct EmbedDenseParams {
    uint n_tokens;
    uint dim;
};

kernel void embed_bf16(device const int* tokens [[buffer(0)]],
                       device const bfloat* weight [[buffer(1)]],
                       device float* out [[buffer(2)]],
                       constant EmbedDenseParams& p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.dim || gid.y >= p.n_tokens) return;
    out[gid.y * p.dim + gid.x] = float(weight[ulong(tokens[gid.y]) * p.dim + gid.x]);
}

// ---------------------------------------------------------------------------------------------
// 7. Fused 2-stage lm_head + online (argmax, top-1 prob) — zero 262k-logit DRAM traffic.
//    Ties resolve to the lowest index, NaN never wins, -inf never produces NaN sums.
// ---------------------------------------------------------------------------------------------

#define MF_AM_NONE 0xffffffffu

inline void mf_am_push(thread float& bv, thread uint& bi, thread float& bs, float v, uint i, bool prob) {
    if (v != v) return;
    if (bi == MF_AM_NONE) { bv = v; bi = i; bs = 1.0f; return; }
    if (v > bv) {
        if (prob) bs = bs * exp(bv - v) + 1.0f;
        bv = v;
        bi = i;
    } else {
        if (v == bv && i < bi) bi = i;
        if (prob) bs += (v == bv) ? 1.0f : exp(v - bv);
    }
}

inline void mf_am_merge(thread float& bv, thread uint& bi, thread float& bs, float mv, uint mi, float ms, bool prob) {
    if (mi == MF_AM_NONE) return;
    if (bi == MF_AM_NONE) { bv = mv; bi = mi; bs = ms; return; }
    if (mv > bv) {
        if (prob) bs = bs * exp(bv - mv) + ms;
        bv = mv;
        bi = mi;
    } else {
        if (mv == bv && mi < bi) bi = mi;
        if (prob) bs += (mv == bv) ? ms : ms * exp(mv - bv);
    }
}

struct LMHeadParams {
    uint in_dim;
    uint vocab;
    uint passes;
    uint compute_prob;
    uint n_tg;
};

// Threadgroup scratch must be declared at kernel scope (MSL forbids it in plain helper functions).
inline void mf_lm_s1_m1_epilogue(float best_v, uint best_i, float online_sum, uint tid, uint tg_id,
                                 bool prob, device float* part_max, device int* part_idx,
                                 device float* part_sum, threadgroup float* tg_max,
                                 threadgroup uint* tg_idx, threadgroup float* tg_sum) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) {
        tg_max[sg] = best_v;
        tg_idx[sg] = best_i;
        tg_sum[sg] = online_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fm = tg_max[0];
        uint fi = tg_idx[0];
        float fs = tg_sum[0];
        mf_am_merge(fm, fi, fs, tg_max[1], tg_idx[1], tg_sum[1], prob);
        part_max[tg_id] = fm;
        part_idx[tg_id] = int(fi);
        part_sum[tg_id] = fs;
    }
}

#define MF_LM_S1_SIG(NAME)                                                                       \
    kernel void NAME(device const float* x [[buffer(0)]],                                        \
                     device const uint* weight [[buffer(1)]],                                    \
                     device const bfloat* scales [[buffer(2)]],                                  \
                     device const bfloat* biases [[buffer(3)]],                                  \
                     device float* part_max [[buffer(4)]],                                       \
                     device int* part_idx [[buffer(5)]],                                         \
                     device float* part_sum [[buffer(6)]],                                       \
                     constant LMHeadParams& p [[buffer(7)]],                                     \
                     uint tid [[thread_index_in_threadgroup]],                                   \
                     uint tg_id [[threadgroup_position_in_grid]])

// 64 threads / TG; each pass covers 8 rows (2 SIMD groups x 4 rows).
MF_LM_S1_SIG(lm_head_stage1_q4) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_grp = p.in_dim / 64u;
    const uint n_u32 = p.in_dim / 8u;
    const device float4* x4 = (const device float4*)x;
    float best_v = -INFINITY;
    uint best_i = MF_AM_NONE;
    float online_sum = 0.0f;
    const uint tg_row0 = tg_id * (p.passes * 8u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 2u + sg) * 4u;
        if (base >= vocab) break;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const float4 a0 = x4[pk * 2u];
            const float4 a1 = x4[pk * 2u + 1u];
            const float4 s = a0 + a1;
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = pk >> 3;
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                float4 wl, wh;
                mf_q4_unpack(weight[row * n_u32 + pk], wl, wh);
                const uint g_off = row * n_grp + g;
                const float4 d = fma(a1, wh, a0 * wl);
                acc[r] = fma(float(scales[g_off]), (d.x + d.y) + (d.z + d.w), fma(float(biases[g_off]), xsum, acc[r]));
            }
        }
        for (uint r = 0; r < 4u; ++r) {
            const float val = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) mf_am_push(best_v, best_i, online_sum, val, base + r, prob);
        }
    }
    threadgroup float tg_max[2];
    threadgroup uint tg_idx[2];
    threadgroup float tg_sum[2];
    mf_lm_s1_m1_epilogue(best_v, best_i, online_sum, tid, tg_id, prob, part_max, part_idx, part_sum,
                         tg_max, tg_idx, tg_sum);
}


// 64 threads / TG; each pass covers 4 rows (2 SIMD groups x 2 rows).
MF_LM_S1_SIG(lm_head_stage1_q6) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_grp = p.in_dim / 64u;
    const uint n_blk = p.in_dim / 16u;
    const uint n_u32 = n_blk * 3u;
    const device float4* x4 = (const device float4*)x;
    float best_v = -INFINITY;
    uint best_i = MF_AM_NONE;
    float online_sum = 0.0f;
    const uint tg_row0 = tg_id * (p.passes * 4u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 2u + sg) * 2u;
        if (base >= vocab) break;
        float acc[2] = {0.0f, 0.0f};
        for (uint pk = lane; pk < n_blk; pk += 32u) {
            const float4 a0 = x4[pk * 4u + 0u];
            const float4 a1 = x4[pk * 4u + 1u];
            const float4 a2 = x4[pk * 4u + 2u];
            const float4 a3 = x4[pk * 4u + 3u];
            const float4 s = (a0 + a1) + (a2 + a3);
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = pk >> 2;
            for (uint r = 0; r < 2u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const uint woff = row * n_u32 + pk * 3u;
                float4 w0, w1, w2, w3;
                mf_q6_unpack(weight[woff], weight[woff + 1u], weight[woff + 2u], w0, w1, w2, w3);
                const uint g_off = row * n_grp + g;
                float4 d = a0 * w0;
                d = fma(a1, w1, d);
                d = fma(a2, w2, d);
                d = fma(a3, w3, d);
                acc[r] = fma(float(scales[g_off]), (d.x + d.y) + (d.z + d.w), fma(float(biases[g_off]), xsum, acc[r]));
            }
        }
        for (uint r = 0; r < 2u; ++r) {
            const float val = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) mf_am_push(best_v, best_i, online_sum, val, base + r, prob);
        }
    }
    threadgroup float tg_max[2];
    threadgroup uint tg_idx[2];
    threadgroup float tg_sum[2];
    mf_lm_s1_m1_epilogue(best_v, best_i, online_sum, tid, tg_id, prob, part_max, part_idx, part_sum,
                         tg_max, tg_idx, tg_sum);
}


// 64 threads / TG; each pass covers 4 rows (2 SIMD groups x 2 rows).
MF_LM_S1_SIG(lm_head_stage1_q8) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_grp = p.in_dim / 64u;
    const uint n_u2 = p.in_dim / 8u;
    const device uchar4* wb = (const device uchar4*)weight;
    const device float4* x4 = (const device float4*)x;
    float best_v = -INFINITY;
    uint best_i = MF_AM_NONE;
    float online_sum = 0.0f;
    const uint tg_row0 = tg_id * (p.passes * 4u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 2u + sg) * 2u;
        if (base >= vocab) break;
        float acc[2] = {0.0f, 0.0f};
        for (uint pk = lane; pk < n_u2; pk += 32u) {
            const float4 a0 = x4[pk * 2u];
            const float4 a1 = x4[pk * 2u + 1u];
            const float4 s = a0 + a1;
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = pk >> 3;
            for (uint r = 0; r < 2u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const uint woff = row * (n_u2 * 2u) + pk * 2u;
                const uint g_off = row * n_grp + g;
                float4 d = a0 * float4(wb[woff]);
                d = fma(a1, float4(wb[woff + 1u]), d);
                acc[r] = fma(float(scales[g_off]), (d.x + d.y) + (d.z + d.w), fma(float(biases[g_off]), xsum, acc[r]));
            }
        }
        for (uint r = 0; r < 2u; ++r) {
            const float val = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) mf_am_push(best_v, best_i, online_sum, val, base + r, prob);
        }
    }
    threadgroup float tg_max[2];
    threadgroup uint tg_idx[2];
    threadgroup float tg_sum[2];
    mf_lm_s1_m1_epilogue(best_v, best_i, online_sum, tid, tg_id, prob, part_max, part_idx, part_sum,
                         tg_max, tg_idx, tg_sum);
}


// ---- multi-row (M = 2..4) stage-1 variants: 128 threads / TG, every dequantized weight reused M times.

template <uint M>
inline void mf_lm_s1_multi_epilogue(thread float* best_v, thread uint* best_i,
                                    thread float* best_s, uint tid, uint tg_id, uint num_tg,
                                    bool prob, device float* part_max, device int* part_idx,
                                    device float* part_sum, threadgroup float* tg_max,
                                    threadgroup uint* tg_idx, threadgroup float* tg_sum) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) {
        for (uint m = 0; m < M; ++m) {
            tg_max[sg * M + m] = best_v[m];
            tg_idx[sg * M + m] = best_i[m];
            tg_sum[sg * M + m] = best_s[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < M) {
        float fm = tg_max[tid];
        uint fi = tg_idx[tid];
        float fs = tg_sum[tid];
        for (uint s = 1u; s < 4u; ++s) mf_am_merge(fm, fi, fs, tg_max[s * M + tid], tg_idx[s * M + tid], tg_sum[s * M + tid], prob);
        part_max[tid * num_tg + tg_id] = fm;
        part_idx[tid * num_tg + tg_id] = int(fi);
        part_sum[tid * num_tg + tg_id] = fs;
    }
}

template <uint M>
inline void lm_s1_multi_q4(device const float* x, device const uint* weight, device const bfloat* scales,
                           device const bfloat* biases, device float* part_max, device int* part_idx,
                           device float* part_sum, constant LMHeadParams& p, uint tid, uint tg_id,
                           threadgroup float* tg_max, threadgroup uint* tg_idx, threadgroup float* tg_sum) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_grp = p.in_dim / 64u;
    const uint n_u32 = p.in_dim / 8u;
    const uint xs4 = p.in_dim / 4u;
    const device float4* x4 = (const device float4*)x;
    float best_v[M];
    uint best_i[M];
    float best_s[M];
    for (uint m = 0; m < M; ++m) { best_v[m] = -INFINITY; best_i[m] = MF_AM_NONE; best_s[m] = 0.0f; }
    const uint tg_row0 = tg_id * (p.passes * 8u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 4u + sg) * 2u;
        if (base >= vocab) break;
        float acc0[M];
        float acc1[M];
        for (uint m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
        const uint row0 = base;
        const uint row1 = min(base + 1u, vocab - 1u);
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const uint g = pk >> 3;
            float4 w0a, w0b, w1a, w1b;
            mf_q4_unpack(weight[row0 * n_u32 + pk], w0a, w0b);
            mf_q4_unpack(weight[row1 * n_u32 + pk], w1a, w1b);
            const float sc0 = float(scales[row0 * n_grp + g]);
            const float bi0 = float(biases[row0 * n_grp + g]);
            const float sc1 = float(scales[row1 * n_grp + g]);
            const float bi1 = float(biases[row1 * n_grp + g]);
            for (uint m = 0; m < M; ++m) {
                const uint xo = m * xs4 + pk * 2u;
                const float4 a0 = x4[xo];
                const float4 a1 = x4[xo + 1u];
                const float4 s = a0 + a1;
                const float xsum = (s.x + s.y) + (s.z + s.w);
                const float4 d0 = fma(a1, w0b, a0 * w0a);
                acc0[m] = fma(sc0, (d0.x + d0.y) + (d0.z + d0.w), fma(bi0, xsum, acc0[m]));
                const float4 d1 = fma(a1, w1b, a0 * w1a);
                acc1[m] = fma(sc1, (d1.x + d1.y) + (d1.z + d1.w), fma(bi1, xsum, acc1[m]));
            }
        }
        for (uint m = 0; m < M; ++m) {
            const float v0 = simd_sum(acc0[m]);
            const float v1 = simd_sum(acc1[m]);
            if (lane == 0u) {
                mf_am_push(best_v[m], best_i[m], best_s[m], v0, row0, prob);
                if (base + 1u < vocab) mf_am_push(best_v[m], best_i[m], best_s[m], v1, row1, prob);
            }
        }
    }
    mf_lm_s1_multi_epilogue<M>(best_v, best_i, best_s, tid, tg_id, p.n_tg, prob, part_max, part_idx, part_sum,
                               tg_max, tg_idx, tg_sum);
}

template <uint M>
inline void lm_s1_multi_q6(device const float* x, device const uint* weight, device const bfloat* scales,
                           device const bfloat* biases, device float* part_max, device int* part_idx,
                           device float* part_sum, constant LMHeadParams& p, uint tid, uint tg_id,
                           threadgroup float* tg_max, threadgroup uint* tg_idx, threadgroup float* tg_sum) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_grp = p.in_dim / 64u;
    const uint n_blk = p.in_dim / 16u;
    const uint n_u32 = n_blk * 3u;
    const uint xs4 = p.in_dim / 4u;
    const device float4* x4 = (const device float4*)x;
    float best_v[M];
    uint best_i[M];
    float best_s[M];
    for (uint m = 0; m < M; ++m) { best_v[m] = -INFINITY; best_i[m] = MF_AM_NONE; best_s[m] = 0.0f; }
    const uint tg_row0 = tg_id * (p.passes * 4u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint row = tg_row0 + pass * 4u + sg;
        if (row >= vocab) break;
        float acc[M];
        for (uint m = 0; m < M; ++m) acc[m] = 0.0f;
        for (uint pk = lane; pk < n_blk; pk += 32u) {
            const uint g = pk >> 2;
            const uint woff = row * n_u32 + pk * 3u;
            float4 w0, w1, w2, w3;
            mf_q6_unpack(weight[woff], weight[woff + 1u], weight[woff + 2u], w0, w1, w2, w3);
            const float sc = float(scales[row * n_grp + g]);
            const float bi = float(biases[row * n_grp + g]);
            for (uint m = 0; m < M; ++m) {
                const uint xo = m * xs4 + pk * 4u;
                const float4 a0 = x4[xo];
                const float4 a1 = x4[xo + 1u];
                const float4 a2 = x4[xo + 2u];
                const float4 a3 = x4[xo + 3u];
                const float4 s = (a0 + a1) + (a2 + a3);
                const float xsum = (s.x + s.y) + (s.z + s.w);
                const float4 d = fma(a3, w3, fma(a2, w2, fma(a1, w1, a0 * w0)));
                acc[m] = fma(sc, (d.x + d.y) + (d.z + d.w), fma(bi, xsum, acc[m]));
            }
        }
        for (uint m = 0; m < M; ++m) {
            const float v = simd_sum(acc[m]);
            if (lane == 0u) mf_am_push(best_v[m], best_i[m], best_s[m], v, row, prob);
        }
    }
    mf_lm_s1_multi_epilogue<M>(best_v, best_i, best_s, tid, tg_id, p.n_tg, prob, part_max, part_idx, part_sum,
                               tg_max, tg_idx, tg_sum);
}

template <uint M>
inline void lm_s1_multi_q8(device const float* x, device const uint* weight, device const bfloat* scales,
                           device const bfloat* biases, device float* part_max, device int* part_idx,
                           device float* part_sum, constant LMHeadParams& p, uint tid, uint tg_id,
                           threadgroup float* tg_max, threadgroup uint* tg_idx, threadgroup float* tg_sum) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_grp = p.in_dim / 64u;
    const uint n_u2 = p.in_dim / 8u;
    const uint xs4 = p.in_dim / 4u;
    const device uchar4* wb = (const device uchar4*)weight;
    const device float4* x4 = (const device float4*)x;
    float best_v[M];
    uint best_i[M];
    float best_s[M];
    for (uint m = 0; m < M; ++m) { best_v[m] = -INFINITY; best_i[m] = MF_AM_NONE; best_s[m] = 0.0f; }
    const uint tg_row0 = tg_id * (p.passes * 4u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint row = tg_row0 + pass * 4u + sg;
        if (row >= vocab) break;
        float acc[M];
        for (uint m = 0; m < M; ++m) acc[m] = 0.0f;
        for (uint pk = lane; pk < n_u2; pk += 32u) {
            const uint g = pk >> 3;
            const uint woff = row * (n_u2 * 2u) + pk * 2u;
            const float4 w0 = float4(wb[woff]);
            const float4 w1 = float4(wb[woff + 1u]);
            const float sc = float(scales[row * n_grp + g]);
            const float bi = float(biases[row * n_grp + g]);
            for (uint m = 0; m < M; ++m) {
                const uint xo = m * xs4 + pk * 2u;
                const float4 a0 = x4[xo];
                const float4 a1 = x4[xo + 1u];
                const float4 s = a0 + a1;
                const float xsum = (s.x + s.y) + (s.z + s.w);
                const float4 d = fma(a1, w1, a0 * w0);
                acc[m] = fma(sc, (d.x + d.y) + (d.z + d.w), fma(bi, xsum, acc[m]));
            }
        }
        for (uint m = 0; m < M; ++m) {
            const float v = simd_sum(acc[m]);
            if (lane == 0u) mf_am_push(best_v[m], best_i[m], best_s[m], v, row, prob);
        }
    }
    mf_lm_s1_multi_epilogue<M>(best_v, best_i, best_s, tid, tg_id, p.n_tg, prob, part_max, part_idx, part_sum,
                               tg_max, tg_idx, tg_sum);
}

#define MF_LM_S1_MULTI(NAME, IMPL, M)                                                            \
    MF_LM_S1_SIG(NAME) {                                                                         \
        threadgroup float tg_max[4 * M];                                                         \
        threadgroup uint tg_idx[4 * M];                                                          \
        threadgroup float tg_sum[4 * M];                                                         \
        IMPL<M>(x, weight, scales, biases, part_max, part_idx, part_sum, p, tid, tg_id,          \
                tg_max, tg_idx, tg_sum);                                                         \
    }

MF_LM_S1_MULTI(lm_head_stage1_q4_m2, lm_s1_multi_q4, 2)
MF_LM_S1_MULTI(lm_head_stage1_q4_m3, lm_s1_multi_q4, 3)
MF_LM_S1_MULTI(lm_head_stage1_q4_m4, lm_s1_multi_q4, 4)
MF_LM_S1_MULTI(lm_head_stage1_q6_m2, lm_s1_multi_q6, 2)
MF_LM_S1_MULTI(lm_head_stage1_q6_m3, lm_s1_multi_q6, 3)
MF_LM_S1_MULTI(lm_head_stage1_q6_m4, lm_s1_multi_q6, 4)
MF_LM_S1_MULTI(lm_head_stage1_q8_m2, lm_s1_multi_q8, 2)
MF_LM_S1_MULTI(lm_head_stage1_q8_m3, lm_s1_multi_q8, 3)
MF_LM_S1_MULTI(lm_head_stage1_q8_m4, lm_s1_multi_q8, 4)
// M = 5..8 (wide PLD verify blocks): identical per-row math, so every row's argmax is bit-exact vs M = 1..4.
MF_LM_S1_MULTI(lm_head_stage1_q8_m5, lm_s1_multi_q8, 5)
MF_LM_S1_MULTI(lm_head_stage1_q8_m6, lm_s1_multi_q8, 6)
MF_LM_S1_MULTI(lm_head_stage1_q8_m7, lm_s1_multi_q8, 7)
MF_LM_S1_MULTI(lm_head_stage1_q8_m8, lm_s1_multi_q8, 8)

// ---- fast multi-row (M = 2..8) q8 stage 1: 4 vocab rows per SIMD group per pass (x chunk reused 4x, the
//      M=1 kernel's 2:1 activation:weight ratio instead of 16:1). Per (row, m) the accumulation order over pk is
//      identical to `lm_head_stage1_q8` / `lm_s1_multi_q8`, so every logit — and thus the argmax — is bit-exact.
//      128 threads / TG; each pass covers 16 rows.
template <uint M>
inline void lm_s1_multi_q8_r4(device const float* x, device const uint* weight, device const bfloat* scales,
                              device const bfloat* biases, device float* part_max, device int* part_idx,
                              device float* part_sum, constant LMHeadParams& p, uint tid, uint tg_id,
                              threadgroup float* tg_max, threadgroup uint* tg_idx, threadgroup float* tg_sum) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_grp = p.in_dim / 64u;
    const uint n_u2 = p.in_dim / 8u;
    const uint xs4 = p.in_dim / 4u;
    const device uchar4* wb = (const device uchar4*)weight;
    const device float4* x4 = (const device float4*)x;
    float best_v[M];
    uint best_i[M];
    float best_s[M];
    for (uint m = 0; m < M; ++m) { best_v[m] = -INFINITY; best_i[m] = MF_AM_NONE; best_s[m] = 0.0f; }
    const uint tg_row0 = tg_id * (p.passes * 16u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 4u + sg) * 4u;
        if (base >= vocab) break;
        float acc[M][4];
        for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
        for (uint pk = lane; pk < n_u2; pk += 32u) {
            const uint g = pk >> 3;
            float4 w0[4], w1[4];
            float sc[4], bi[4];
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const uint woff = row * (n_u2 * 2u) + pk * 2u;
                w0[r] = float4(wb[woff]);
                w1[r] = float4(wb[woff + 1u]);
                sc[r] = float(scales[row * n_grp + g]);
                bi[r] = float(biases[row * n_grp + g]);
            }
            for (uint m = 0; m < M; ++m) {
                const uint xo = m * xs4 + pk * 2u;
                const float4 a0 = x4[xo];
                const float4 a1 = x4[xo + 1u];
                const float4 s = a0 + a1;
                const float xsum = (s.x + s.y) + (s.z + s.w);
                for (uint r = 0; r < 4u; ++r) {
                    const float4 d = fma(a1, w1[r], a0 * w0[r]);
                    acc[m][r] = fma(sc[r], (d.x + d.y) + (d.z + d.w), fma(bi[r], xsum, acc[m][r]));
                }
            }
        }
        for (uint m = 0; m < M; ++m) {
            for (uint r = 0; r < 4u; ++r) {
                const float v = simd_sum(acc[m][r]);
                if (lane == 0u && base + r < vocab) mf_am_push(best_v[m], best_i[m], best_s[m], v, base + r, prob);
            }
        }
    }
    mf_lm_s1_multi_epilogue<M>(best_v, best_i, best_s, tid, tg_id, p.n_tg, prob, part_max, part_idx, part_sum,
                               tg_max, tg_idx, tg_sum);
}

MF_LM_S1_MULTI(lm_head_stage1_q8r4_m2, lm_s1_multi_q8_r4, 2)
MF_LM_S1_MULTI(lm_head_stage1_q8r4_m3, lm_s1_multi_q8_r4, 3)
MF_LM_S1_MULTI(lm_head_stage1_q8r4_m4, lm_s1_multi_q8_r4, 4)
MF_LM_S1_MULTI(lm_head_stage1_q8r4_m6, lm_s1_multi_q8_r4, 6)
MF_LM_S1_MULTI(lm_head_stage1_q8r4_m8, lm_s1_multi_q8_r4, 8)

// ---- BF16 stage 1 (M = 1..4), for the output head of Mistral's original weights. Laid out like `lm_s1_multi_q8_r4`:
//      128 threads / TG; each pass covers 16 rows.
template <uint M>
inline void lm_s1_multi_bf16(device const float* x, device const bfloat* weight, device float* part_max,
                             device int* part_idx, device float* part_sum, constant LMHeadParams& p, uint tid, uint tg_id,
                             threadgroup float* tg_max, threadgroup uint* tg_idx, threadgroup float* tg_sum) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_pk = p.in_dim / 8u;
    const uint xs4 = p.in_dim / 4u;
    const device bfloat4* w4 = (const device bfloat4*)weight;
    const device float4* x4 = (const device float4*)x;
    float best_v[M];
    uint best_i[M];
    float best_s[M];
    for (uint m = 0; m < M; ++m) { best_v[m] = -INFINITY; best_i[m] = MF_AM_NONE; best_s[m] = 0.0f; }
    const uint tg_row0 = tg_id * (p.passes * 16u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 4u + sg) * 4u;
        if (base >= vocab) break;
        float acc[M][4];
        for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
        for (uint pk = lane; pk < n_pk; pk += 32u) {
            float4 a0[M], a1[M];
            for (uint m = 0; m < M; ++m) {
                a0[m] = x4[m * xs4 + pk * 2u];
                a1[m] = x4[m * xs4 + pk * 2u + 1u];
            }
            for (uint r = 0; r < 4u; ++r) {
                const uint woff = min(base + r, vocab - 1u) * xs4 + pk * 2u;
                const float4 w0 = float4(w4[woff]);
                const float4 w1 = float4(w4[woff + 1u]);
                for (uint m = 0; m < M; ++m) {
                    const float4 d = fma(a1[m], w1, a0[m] * w0);
                    acc[m][r] += (d.x + d.y) + (d.z + d.w);
                }
            }
        }
        for (uint m = 0; m < M; ++m) {
            for (uint r = 0; r < 4u; ++r) {
                const float v = simd_sum(acc[m][r]);
                if (lane == 0u && base + r < vocab) mf_am_push(best_v[m], best_i[m], best_s[m], v, base + r, prob);
            }
        }
    }
    mf_lm_s1_multi_epilogue<M>(best_v, best_i, best_s, tid, tg_id, p.n_tg, prob, part_max, part_idx, part_sum,
                               tg_max, tg_idx, tg_sum);
}

#define MF_LM_S1_BF16(NAME, M)                                                                   \
    kernel void NAME(device const float* x [[buffer(0)]],                                        \
                     device const bfloat* weight [[buffer(1)]],                                  \
                     device float* part_max [[buffer(2)]],                                       \
                     device int* part_idx [[buffer(3)]],                                         \
                     device float* part_sum [[buffer(4)]],                                       \
                     constant LMHeadParams& p [[buffer(5)]],                                     \
                     uint tid [[thread_index_in_threadgroup]],                                   \
                     uint tg_id [[threadgroup_position_in_grid]]) {                              \
        threadgroup float tg_max[4 * M];                                                         \
        threadgroup uint tg_idx[4 * M];                                                          \
        threadgroup float tg_sum[4 * M];                                                         \
        lm_s1_multi_bf16<M>(x, weight, part_max, part_idx, part_sum, p, tid, tg_id,              \
                            tg_max, tg_idx, tg_sum);                                             \
    }

MF_LM_S1_BF16(lm_head_stage1_bf16, 1)
MF_LM_S1_BF16(lm_head_stage1_bf16_m2, 2)
MF_LM_S1_BF16(lm_head_stage1_bf16_m3, 3)
MF_LM_S1_BF16(lm_head_stage1_bf16_m4, 4)

// ---- fast multi-row (M = 2..8) q4 stage 1: 4 vocab rows per SIMD group per pass (16 rows/pass),
//      weights outer + fast nibble dot `mf_dot4_fast` -> 2x faster than `lm_s1_multi_q4` at M=4 and supports M=5..8.
template <uint M>
inline void lm_s1_multi_q4_r4(device const float* x, device const uint* weight, device const bfloat* scales,
                              device const bfloat* biases, device float* part_max, device int* part_idx,
                              device float* part_sum, constant LMHeadParams& p, uint tid, uint tg_id,
                              threadgroup float* tg_max, threadgroup uint* tg_idx, threadgroup float* tg_sum) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u32 = p.in_dim >> 3;
    const uint xs4 = p.in_dim >> 2;
    const device float4* x4 = (const device float4*)x;
    float best_v[M];
    uint best_i[M];
    float best_s[M];
    for (uint m = 0; m < M; ++m) { best_v[m] = -INFINITY; best_i[m] = MF_AM_NONE; best_s[m] = 0.0f; }
    const uint tg_row0 = tg_id * (p.passes * 16u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 4u + sg) * 4u;
        if (base >= vocab) break;
        float acc[M][4];
        for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const uint g = pk >> 3;
            uint wr[4];
            float sc[4], bi[4];
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                wr[r] = weight[ulong(row) * n_u32 + pk];
                const ulong goff = ulong(row) * n_grp + g;
                sc[r] = float(scales[goff]);
                bi[r] = float(biases[goff]);
            }
            for (uint m = 0; m < M; ++m) {
                const uint xo = m * xs4 + pk * 2u;
                const MfX4 xt = mf_x4_prep(x4[xo], x4[xo + 1u]);
                for (uint r = 0; r < 4u; ++r) {
                    acc[m][r] = fma(sc[r], mf_dot4_fast(wr[r], xt), fma(bi[r], xt.xsum, acc[m][r]));
                }
            }
        }
        for (uint m = 0; m < M; ++m) {
            for (uint r = 0; r < 4u; ++r) {
                const float v = simd_sum(acc[m][r]);
                if (lane == 0u && base + r < vocab) mf_am_push(best_v[m], best_i[m], best_s[m], v, base + r, prob);
            }
        }
    }
    mf_lm_s1_multi_epilogue<M>(best_v, best_i, best_s, tid, tg_id, p.n_tg, prob, part_max, part_idx, part_sum,
                               tg_max, tg_idx, tg_sum);
}

MF_LM_S1_MULTI(lm_head_stage1_q4r4_m2, lm_s1_multi_q4_r4, 2)
MF_LM_S1_MULTI(lm_head_stage1_q4r4_m3, lm_s1_multi_q4_r4, 3)
MF_LM_S1_MULTI(lm_head_stage1_q4r4_m4, lm_s1_multi_q4_r4, 4)
MF_LM_S1_MULTI(lm_head_stage1_q4r4_m5, lm_s1_multi_q4_r4, 5)
MF_LM_S1_MULTI(lm_head_stage1_q4r4_m6, lm_s1_multi_q4_r4, 6)
MF_LM_S1_MULTI(lm_head_stage1_q4r4_m7, lm_s1_multi_q4_r4, 7)
MF_LM_S1_MULTI(lm_head_stage1_q4r4_m8, lm_s1_multi_q4_r4, 8)

// Opt-in FP16-dot multi-row q4 lm_head stage 1 (32-lane coalesced, 4 rows/SG -> 4.98 ms at M=4!).
template <uint M>
inline void lm_s1_multi_q4_r4_h(device const float* x, device const uint* weight, device const bfloat* scales,
                                device const bfloat* biases, device float* part_max, device int* part_idx,
                                device float* part_sum, constant LMHeadParams& p, uint tid, uint tg_id,
                                threadgroup float* tg_max, threadgroup uint* tg_idx, threadgroup float* tg_sum) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint vocab = p.vocab;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u32 = p.in_dim >> 3;
    const uint xs4 = p.in_dim >> 2;
    const device float4* x4 = (const device float4*)x;
    float best_v[M];
    uint best_i[M];
    float best_s[M];
    for (uint m = 0; m < M; ++m) { best_v[m] = -INFINITY; best_i[m] = MF_AM_NONE; best_s[m] = 0.0f; }
    const uint tg_row0 = tg_id * (p.passes * 16u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 4u + sg) * 4u;
        if (base >= vocab) break;
        if (M <= 4u) {
            float acc[M][4];
            for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
            for (uint pk = lane; pk < n_u32; pk += 32u) {
                const uint g = pk >> 3;
                half4 xlo[M], xhi[M];
                for (uint m = 0; m < M; ++m) {
                    const uint xo = m * xs4 + pk * 2u;
                    const float4 a0 = x4[xo], a1 = x4[xo + 1u];
                    xlo[m] = half4(a0.x, a0.z, a1.x, a1.z);
                    xhi[m] = half4(a0.y, a0.w, a1.y, a1.w) * half(0.0625h);
                }
                for (uint r = 0; r < 4u; ++r) {
                    const uint row = min(base + r, vocab - 1u);
                    const uint wv = weight[ulong(row) * n_u32 + pk];
                    const ulong goff = ulong(row) * n_grp + g;
                    const half hs = half(scales[goff]);
                    const half hb = half(biases[goff]);
                    const half4 qlo = fma(half4(as_type<uchar4>(wv & 0x0F0F0F0Fu)), hs, hb);
                    const half4 qhi = fma(half4(as_type<uchar4>(wv & 0xF0F0F0F0u)), hs, hb * half(16.0h));
                    for (uint m = 0; m < M; ++m) {
                        const half4 d = fma(qhi, xhi[m], qlo * xlo[m]);
                        acc[m][r] += float((d.x + d.y) + (d.z + d.w));
                    }
                }
            }
            for (uint m = 0; m < M; ++m) {
                for (uint r = 0; r < 4u; ++r) {
                    const float v = simd_sum(acc[m][r]);
                    if (lane == 0u && base + r < vocab) mf_am_push(best_v[m], best_i[m], best_s[m], v, base + r, prob);
                }
            }
        } else {
            float acc[M][4];
            for (uint m = 0; m < M; ++m) for (uint r = 0; r < 4u; ++r) acc[m][r] = 0.0f;
            for (uint pk = lane; pk < n_u32; pk += 32u) {
                const uint g = pk >> 3;
                uint wr[4];
                float sc[4], bi[4];
                for (uint r = 0; r < 4u; ++r) {
                    const uint row = min(base + r, vocab - 1u);
                    wr[r] = weight[ulong(row) * n_u32 + pk];
                    const ulong goff = ulong(row) * n_grp + g;
                    sc[r] = float(scales[goff]);
                    bi[r] = float(biases[goff]);
                }
                for (uint m = 0; m < M; ++m) {
                    const uint xo = m * xs4 + pk * 2u;
                    const MfX4H xt = mf_x4h_prep(x4[xo], x4[xo + 1u]);
                    for (uint r = 0; r < 4u; ++r) {
                        acc[m][r] = fma(sc[r], mf_dot4_fast_h(wr[r], xt), fma(bi[r], xt.xsum, acc[m][r]));
                    }
                }
            }
            for (uint m = 0; m < M; ++m) {
                for (uint r = 0; r < 4u; ++r) {
                    const float v = simd_sum(acc[m][r]);
                    if (lane == 0u && base + r < vocab) mf_am_push(best_v[m], best_i[m], best_s[m], v, base + r, prob);
                }
            }
        }
    }
    mf_lm_s1_multi_epilogue<M>(best_v, best_i, best_s, tid, tg_id, p.n_tg, prob, part_max, part_idx, part_sum,
                               tg_max, tg_idx, tg_sum);
}

MF_LM_S1_MULTI(lm_head_stage1_q4r4h_m2, lm_s1_multi_q4_r4_h, 2)
MF_LM_S1_MULTI(lm_head_stage1_q4r4h_m3, lm_s1_multi_q4_r4_h, 3)
MF_LM_S1_MULTI(lm_head_stage1_q4r4h_m4, lm_s1_multi_q4_r4_h, 4)
MF_LM_S1_MULTI(lm_head_stage1_q4r4h_m5, lm_s1_multi_q4_r4_h, 5)
MF_LM_S1_MULTI(lm_head_stage1_q4r4h_m6, lm_s1_multi_q4_r4_h, 6)

struct LMHeadSGParams {
    uint in_dim;
    uint vocab;
    uint rows;      // 1..8
    uint passes;    // 64 vocab rows per pass per TG
    uint n_tg;
};

// Metal 3 transposed-fragment qmv_mma FP32 AMX lm_head stage-1 argmax for M = 1..8 (BN=16, WK=4, BK=128).
// Exact FP32 AMX accumulation; flat ~3.5 ms across M = 4..8!
kernel void lm_head_stage1_q4_sg(device const float* x [[buffer(0)]],
                                 device const uint* weight [[buffer(1)]],
                                 device const bfloat* scales [[buffer(2)]],
                                 device const bfloat* biases [[buffer(3)]],
                                 device float* part_max [[buffer(4)]],
                                 device int* part_idx [[buffer(5)]],
                                 device float* part_sum [[buffer(6)]],
                                 constant LMHeadSGParams& p [[buffer(7)]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint tg_id [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));

    const uint n_grp = p.in_dim >> 6;
    const uint row_u32 = p.in_dim >> 3;
    const bool x_ok[2] = { fn < p.rows, (fn + 1u) < p.rows };

    float best_v[2] = { -INFINITY, -INFINITY };
    uint best_i[2] = { MF_AM_NONE, MF_AM_NONE };
    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u];

    const uint base_tg = tg_id * p.passes * 16u;
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint y_col = base_tg + pass * 16u;
        if (y_col >= p.vocab) break;
        const uint rn[2] = { y_col + fm, y_col + 8u + fm };
        const bool w_ok[2] = { rn[0] < p.vocab, rn[1] < p.vocab };

        simdgroup_matrix<float, 8, 8> C[TN];
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            half4 xs[2][4];
            for (uint j = 0; j < 2u; ++j) {
                if (x_ok[j] && k_x_ok) {
                    const device float4* xp = (const device float4*)(x + ulong(fn + j) * p.in_dim + k + 16u * fm);
                    xs[j][0] = half4(xp[0]); xs[j][1] = half4(xp[1]); xs[j][2] = half4(xp[2]); xs[j][3] = half4(xp[3]);
                } else {
                    xs[j][0] = half4(0.0h); xs[j][1] = half4(0.0h); xs[j][2] = half4(0.0h); xs[j][3] = half4(0.0h);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 3;
            const uint g_idx = k_w >> 6;
            uint ws[TN][4];
            half sc[TN], bs[TN];
            for (uint t = 0; t < TN; ++t) {
                if (w_ok[t] && k_w_ok) {
                    const device uint* wp = weight + ulong(rn[t]) * row_u32 + w_off;
                    ws[t][0] = wp[0]; ws[t][1] = wp[1]; ws[t][2] = wp[2]; ws[t][3] = wp[3];
                    const ulong si = ulong(rn[t]) * n_grp + g_idx;
                    sc[t] = half(scales[si]);
                    bs[t] = half(biases[si]);
                } else {
                    ws[t][0] = 0u; ws[t][1] = 0u; ws[t][2] = 0u; ws[t][3] = 0u;
                    sc[t] = half(0.0h); bs[t] = half(0.0h);
                }
            }
            for (uint g = 0; g < 4u; ++g) {
                const half4 x0v = xs[0][g];
                const half4 x1v = xs[1][g];
                const half2 bv[4] = {
                    half2(x0v.x, x1v.x), half2(x0v.y, x1v.y),
                    half2(x0v.z, x1v.z), half2(x0v.w, x1v.w)
                };
                for (uint t = 0; t < TN; ++t) {
                    const uint lo = ws[t][g >> 1];
                    const uint hi = ws[t][2u + (g >> 1)];
                    const uint q = ((g & 1u) == 0u) ? ((lo & 0xffffu) | (hi << 16))
                                                    : ((lo >> 16) | (hi & 0xffff0000u));
                    for (uint i = 0; i < 4u; ++i) {
                        const uint pk = (q >> (4u * i)) & 0x000f000fu;
                        const half2 v = as_type<half2>(pk | 0x64006400u) - half2(1024.0h);
                        mf_mma_h_f32(C[t], fma(v, sc[t], bs[t]), bv[i]);
                    }
                }
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            for (uint j = 0; j < 2u; ++j) {
                if (x_ok[j]) {
                    for (uint t = 0; t < TN; ++t) {
                        if (w_ok[t]) {
                            const float v = C[t].thread_elements()[j];
                            const uint idx = rn[t];
                            if (v > best_v[j] || (v == best_v[j] && idx < best_i[j])) { best_v[j] = v; best_i[j] = idx; }
                        }
                    }
                }
            }
        }
        if (pass + 1u < p.passes) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        threadgroup float sh_v[8][8];
        threadgroup uint sh_i[8][8];
        for (uint j = 0; j < 2u; ++j) {
            sh_v[fn + j][fm] = best_v[j];
            sh_i[fn + j][fm] = best_i[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < p.rows) {
            float bv = -INFINITY;
            uint bi = MF_AM_NONE;
            for (uint r = 0; r < 8u; ++r) {
                const float v = sh_v[lane][r];
                const uint idx = sh_i[lane][r];
                if (idx != MF_AM_NONE && (v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
            }
            part_max[lane * p.n_tg + tg_id] = bv;
            part_idx[lane * p.n_tg + tg_id] = int(bi);
            part_sum[lane * p.n_tg + tg_id] = 0.0f;
        }
    }
}

struct LMReduceParams {
    uint n_parts;
    uint compute_prob;
};

// One 256-thread TG per row m: merges every stage-1 partial (lowest index wins ties).
kernel void lm_head_stage2_reduce(device const float* part_max [[buffer(0)]],
                                  device const int* part_idx [[buffer(1)]],
                                  device const float* part_sum [[buffer(2)]],
                                  device int* out_idx [[buffer(3)]],
                                  device float* out_prob [[buffer(4)]],
                                  constant LMReduceParams& p [[buffer(5)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint m_idx = tgp.y;
    const bool prob = p.compute_prob != 0u;
    const uint base = m_idx * p.n_parts;
    float best_v = -INFINITY;
    uint best_i = MF_AM_NONE;
    float sum_e = 0.0f;
    for (uint i = tid; i < p.n_parts; i += 256u) {
        mf_am_merge(best_v, best_i, sum_e, part_max[base + i], uint(part_idx[base + i]), part_sum[base + i], prob);
    }
    const bool valid = best_i != MF_AM_NONE;
    const float sg_max = simd_max(valid ? best_v : -INFINITY);
    const bool at_max = valid && best_v == sg_max;
    const uint sg_idx = simd_min(at_max ? best_i : MF_AM_NONE);
    float sg_sum = 0.0f;
    if (prob) sg_sum = simd_sum(valid ? (at_max ? sum_e : sum_e * exp(best_v - sg_max)) : 0.0f);
    threadgroup float sh_max[8];
    threadgroup uint sh_idx[8];
    threadgroup float sh_sum[8];
    if (lane == 0u) {
        sh_max[sg] = sg_max;
        sh_idx[sg] = sg_idx;
        sh_sum[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fm = -INFINITY;
        uint fi = MF_AM_NONE;
        float fs = 0.0f;
        for (uint s = 0u; s < 8u; ++s) mf_am_merge(fm, fi, fs, sh_max[s], sh_idx[s], sh_sum[s], prob);
        out_idx[m_idx] = int(fi);
        out_prob[m_idx] = prob ? ((fs > 0.0f) ? (1.0f / fs) : 1.0f) : fm;
    }
}

// Single-row stage-2 top-2 reduction: writes global #1 to out_idx[0] and distinct #2 to out_idx[1] (for 2-branch tree MTP).
kernel void lm_head_stage2_top2(device const float* part_max [[buffer(0)]],
                                device const int* part_idx [[buffer(1)]],
                                device int* out_idx [[buffer(2)]],
                                constant LMReduceParams& p [[buffer(3)]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    float v0 = -INFINITY, v1 = -INFINITY;
    uint i0 = MF_AM_NONE, i1 = MF_AM_NONE;
    for (uint i = tid; i < p.n_parts; i += 256u) {
        const float v = part_max[i];
        const uint idx = uint(part_idx[i]);
        if (idx == MF_AM_NONE) continue;
        if (idx == i0) { if (v > v0) v0 = v; }
        else if (v > v0 || (v == v0 && idx < i0)) { v1 = v0; i1 = i0; v0 = v; i0 = idx; }
        else if (idx == i1) { if (v > v1) v1 = v; }
        else if (v > v1 || (v == v1 && idx < i1)) { v1 = v; i1 = idx; }
    }
    threadgroup float sh_v0[256], sh_v1[256];
    threadgroup uint sh_i0[256], sh_i1[256];
    sh_v0[tid] = v0; sh_i0[tid] = i0;
    sh_v1[tid] = v1; sh_i1[tid] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        float bv0 = -INFINITY, bv1 = -INFINITY;
        uint bi0 = MF_AM_NONE, bi1 = MF_AM_NONE;
        const uint b = sg * 32u;
        for (uint k = 0; k < 32u; ++k) {
            const float a0 = sh_v0[b + k], a1 = sh_v1[b + k];
            const uint j0 = sh_i0[b + k], j1 = sh_i1[b + k];
            if (j0 != MF_AM_NONE) {
                if (j0 == bi0) { if (a0 > bv0) bv0 = a0; }
                else if (a0 > bv0 || (a0 == bv0 && j0 < bi0)) { bv1 = bv0; bi1 = bi0; bv0 = a0; bi0 = j0; }
                else if (j0 != bi1 && (a0 > bv1 || (a0 == bv1 && j0 < bi1))) { bv1 = a0; bi1 = j0; }
            }
            if (j1 != MF_AM_NONE) {
                if (j1 == bi0) { if (a1 > bv0) bv0 = a1; }
                else if (a1 > bv0 || (a1 == bv0 && j1 < bi0)) { bv1 = bv0; bi1 = bi0; bv0 = a1; bi0 = j1; }
                else if (j1 != bi1 && (a1 > bv1 || (a1 == bv1 && j1 < bi1))) { bv1 = a1; bi1 = j1; }
            }
        }
        sh_v0[sg] = bv0; sh_i0[sg] = bi0;
        sh_v1[sg] = bv1; sh_i1[sg] = bi1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv0 = -INFINITY, fv1 = -INFINITY;
        uint fi0 = MF_AM_NONE, fi1 = MF_AM_NONE;
        for (uint s = 0; s < 8u; ++s) {
            const float a0 = sh_v0[s], a1 = sh_v1[s];
            const uint j0 = sh_i0[s], j1 = sh_i1[s];
            if (j0 != MF_AM_NONE) {
                if (j0 == fi0) { if (a0 > fv0) fv0 = a0; }
                else if (a0 > fv0 || (a0 == fv0 && j0 < fi0)) { fv1 = fv0; fi1 = fi0; fv0 = a0; fi0 = j0; }
                else if (j0 != fi1 && (a0 > fv1 || (a0 == fv1 && j0 < fi1))) { fv1 = a0; fi1 = j0; }
            }
            if (j1 != MF_AM_NONE) {
                if (j1 == fi0) { if (a1 > fv0) fv0 = a1; }
                else if (a1 > fv0 || (a1 == fv0 && j1 < fi0)) { fv1 = fv0; fi1 = fi0; fv0 = a1; fi0 = j1; }
                else if (j1 != fi1 && (a1 > fv1 || (a1 == fv1 && j1 < fi1))) { fv1 = a1; fi1 = j1; }
            }
        }
        out_idx[0] = int(fi0);
        out_idx[1] = int(fi1 == MF_AM_NONE ? fi0 : fi1);
    }
}

// ---------------------------------------------------------------------------------------------
// 8. Gated DeltaProduct (GDP): depthwise causal conv1d + SiLU, and the register-resident
//    rank-H Householder recurrence (8 lanes per state row, 4 rows per SIMD group).
// ---------------------------------------------------------------------------------------------

struct ConvParams {
    uint channels;     // multiple of 4
    uint seq_len;
    uint kernel_size;  // <= 8
    uint x_stride;
    uint out_stride;
    uint tree_split;   // 0 = chain; > 0 = branch B starts at t = tree_split from post-t0 history
    uint flags;        // bit 0: read_only (do NOT mutate conv_state, conv_backup, conv_in_save)
                       // bit 1: capture   (write pre-block hist -> conv_backup, x -> conv_in_save)
                       // bit 2: has_rollback (reconstruct initial hist from conv_backup + conv_in_save)
    uint rb_keep;      // accepted count from previous block (when has_rollback)
    uint rb_branch;    // branchStart (1 for linear/branch A, treeSplit for branch B)
};

// conv_state: [K-1, C] (updated in place unless flags & 1); x: [T, x_stride]; weight: [C, K] -> out: [T, out_stride].
// out[t] = silu(sum_k w[k] * concat(state, x)[t + k]). One thread per 4 channels.
// Folds rollback (bit 2), capture of conv_backup/conv_in_save (bit 1), and read-only discard (bit 0) into 1 dispatch
// (race-free in-place because thread c4 exclusively owns column c4 across all rows!).
kernel void gdp_conv1d_silu(device float* conv_state [[buffer(0)]],
                            device const float* x [[buffer(1)]],
                            device const float* weight [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant ConvParams& p [[buffer(4)]],
                            device float* conv_backup [[buffer(5)]],
                            device float* conv_in_save [[buffer(6)]],
                            uint c4 [[thread_position_in_grid]]) {
    const uint C4 = p.channels / 4u;
    if (c4 >= C4) return;
    const uint K = p.kernel_size;
    const uint KM1 = K - 1u;
    const bool read_only = (p.flags & 1u) != 0u;
    const bool do_capture = !read_only && ((p.flags & 2u) != 0u);
    const bool has_rb = (p.flags & 4u) != 0u;
    float4 w[8];
    for (uint k = 0; k < 8u; ++k) {
        if (k < K) {
            w[k] = float4(weight[(c4 * 4u + 0u) * K + k], weight[(c4 * 4u + 1u) * K + k],
                          weight[(c4 * 4u + 2u) * K + k], weight[(c4 * 4u + 3u) * K + k]);
        } else {
            w[k] = float4(0.0f);
        }
    }
    device float4* st4 = (device float4*)conv_state;
    device float4* bk4 = (device float4*)conv_backup;
    device float4* in4 = (device float4*)conv_in_save;
    float4 hist[8];
    float4 hist0[8];
    if (has_rb) {
        for (uint k = 0; k < 8u; ++k) {
            if (k < KM1) {
                const uint r = p.rb_keep + k;
                if (r < KM1)       hist[k] = bk4[r * C4 + c4];
                else if (r == KM1) hist[k] = in4[0u * C4 + c4];
                else               hist[k] = in4[(p.rb_branch + (r - K)) * C4 + c4];
            } else {
                hist[k] = float4(0.0f);
            }
        }
    } else {
        for (uint k = 0; k < 8u; ++k) hist[k] = (k < KM1) ? st4[k * C4 + c4] : float4(0.0f);
    }
    if (do_capture) {
        for (uint k = 0; k < 7u; ++k) {
            if (k < KM1) bk4[k * C4 + c4] = hist[k];
        }
    }
    for (uint t = 0; t < p.seq_len; ++t) {
        if (p.tree_split > 0u && t == p.tree_split) {
            for (uint k = 0; k < 8u; ++k) hist[k] = hist0[k];
        }
        const float4 xt = *((const device float4*)(x + ulong(t) * p.x_stride + c4 * 4u));
        if (do_capture) in4[t * C4 + c4] = xt;
        float4 acc = xt * w[KM1];
        for (uint k = 0; k < 7u; ++k) {
            if (k < KM1) acc = fma(hist[k], w[k], acc);
        }
        for (uint k = 0; k + 1u < 8u; ++k) {
            if (k + 1u < KM1) hist[k] = hist[k + 1u];
        }
        if (KM1 > 0u) hist[KM1 - 1u] = xt;
        if (p.tree_split > 0u && t == 0u) {
            for (uint k = 0; k < 8u; ++k) hist0[k] = hist[k];
        }
        const float4 s = acc / (1.0f + exp(-acc));
        *((device float4*)(out + ulong(t) * p.out_stride + c4 * 4u)) = s;
    }
    if (!read_only) {
        for (uint k = 0; k < 7u; ++k) {
            if (k < KM1) st4[k * C4 + c4] = hist[k];
        }
    }
}

struct GDPParams {
    uint seq_len;
    uint n_heads;
    uint dv;
    uint h_steps;
    uint qkv_stride;   // row stride of the conv output
    uint q_off;
    uint k_off;
    uint v_off;
    uint db_stride;    // row stride of decay_beta ([HV] decay, then [HV, H] beta logits)
    uint y_stride;
    uint store_history; // 0=normal, 1=per-row hist (legacy), 2=capture linear (ping-pong, skip final write),
                        // 3=standalone replay (skip q/y, write to state), 4=capture tree (post-t0 snap, skip final write),
                        // 5=read-only discard (self-spec single-shot: never mutate committed buffer!)
    uint has_lower_bound;
    float lower_bound;
    uint tree_split;   // 0 = chain; > 0 = branch B starts at t = tree_split from post-t0 snapshot
    uint prev_len;     // >0: replay prev_len steps from prev_qkv/prev_db in registers BEFORE seq_len!
    uint write_pre_snap; // for store_history==2: 1=write post-replay pre-t0 to target snap; 0=skip write (ping-pong!)
};

template <uint DK>
inline void gdp_step_state(thread float* s, device const float* row, device const float* dbt,
                           float A, float dtb, constant GDPParams& p, uint v_row, uint h, uint rl) {
    constexpr uint KPL = DK / 8u;
    constexpr uint KCH = DK / 32u;
    const uint HV = p.n_heads;
    const uint DV = p.dv;
    const uint H = p.h_steps;
    const float eps = 1e-6f;
    const float xg = dbt[h] + dtb;
    const float sp = max(xg, 0.0f) + log(1.0f + exp(-fabs(xg)));
    float logd = -A * sp;
    if (p.has_lower_bound != 0u) logd = max(logd, p.lower_bound);
    const float g = exp(logd);
    for (uint i = 0; i < KPL; ++i) s[i] *= g;
    for (uint m = 0; m < H; ++m) {
        const device float4* kp = (const device float4*)(row + p.k_off + (h * H + m) * DK);
        float kv[KPL];
        float ksq = 0.0f;
        for (uint c = 0; c < KCH; ++c) {
            const float4 v = kp[c * 8u + rl];
            kv[c * 4u + 0u] = v.x; kv[c * 4u + 1u] = v.y; kv[c * 4u + 2u] = v.z; kv[c * 4u + 3u] = v.w;
            ksq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, ksq))));
        }
        ksq += simd_shuffle_xor(ksq, 4u);
        ksq += simd_shuffle_xor(ksq, 2u);
        ksq += simd_shuffle_xor(ksq, 1u);
        const float kinv = rsqrt(ksq + eps);
        float pred = 0.0f;
        for (uint i = 0; i < KPL; ++i) {
            kv[i] *= kinv;
            pred = fma(s[i], kv[i], pred);
        }
        pred += simd_shuffle_xor(pred, 4u);
        pred += simd_shuffle_xor(pred, 2u);
        pred += simd_shuffle_xor(pred, 1u);
        const float beta = 1.0f / (1.0f + exp(-dbt[HV + h * H + m]));
        const float vv = row[p.v_off + (h * H + m) * DV + v_row];
        const float delta = beta * (vv - pred);
        for (uint i = 0; i < KPL; ++i) s[i] = fma(delta, kv[i], s[i]);
    }
}

// state: [HV, DV, DK] FP32. y: [T, y_stride] (head h at h*DV). hist: [T, HV, DV, DK] or single ping-pong snapshot.
// Gates fused: g = exp(-exp(A_log) * softplus(decay + dt_bias)), beta = sigmoid(beta_logit).
template <uint DK>
inline void gdp_t1_impl(device const float* qkv, device const float* db, device const float* a_log,
                        device const float* dt_bias, device float* state, device float* y,
                        device float* hist, constant GDPParams& p,
                        device const float* prev_qkv, device const float* prev_db,
                        uint lane, uint rowgrp, uint h) {
    constexpr uint KPL = DK / 8u;
    constexpr uint KCH = DK / 32u;
    const uint row_in = lane >> 3;
    const uint rl = lane & 7u;
    const uint v_row = rowgrp * 4u + row_in;
    const uint HV = p.n_heads;
    const uint DV = p.dv;
    if (h >= HV || v_row >= DV) return;
    const ulong soff = (ulong(h) * DV + v_row) * DK;
    const bool load_hist = (p.store_history == 3u) || (p.prev_len > 0u);
    const device float4* src_row = (const device float4*)((load_hist ? hist : state) + soff);
    float s[KPL];
    for (uint c = 0; c < KCH; ++c) {
        const float4 v = src_row[c * 8u + rl];
        s[c * 4u + 0u] = v.x; s[c * 4u + 1u] = v.y; s[c * 4u + 2u] = v.z; s[c * 4u + 3u] = v.w;
    }
    const float q_scale = rsqrt(float(DK));
    const float eps = 1e-6f;
    const float A = exp(a_log[h]);
    const float dtb = dt_bias[h];

    // 1. Fused in-register prefix replay from previous block (skips q dot & y write!).
    for (uint r = 0; r < p.prev_len; ++r) {
        gdp_step_state<DK>(s, prev_qkv + ulong(r) * p.qkv_stride, prev_db + ulong(r) * p.db_stride,
                           A, dtb, p, v_row, h, rl);
    }

    // 2. Optional pre-t0 checkpoint write for linear capture (ping-pong dead buffer when prev_len > 0, or hist when prev_len == 0).
    if (p.store_history == 2u && p.write_pre_snap != 0u) {
        device float4* snap_dst = (device float4*)(((p.prev_len > 0u) ? state : hist) + soff);
        for (uint c = 0; c < KCH; ++c) {
            snap_dst[c * 8u + rl] = float4(s[c * 4u + 0u], s[c * 4u + 1u], s[c * 4u + 2u], s[c * 4u + 3u]);
        }
    }

    // 3. Main sequence steps
    for (uint t = 0; t < p.seq_len; ++t) {
        if (p.tree_split > 0u && t == p.tree_split) {
            // Tree branch B: reload post-t0 state from the dead ping-pong buffer!
            const device float4* snap_src = (const device float4*)(((p.prev_len > 0u) ? state : hist) + soff);
            for (uint c = 0; c < KCH; ++c) {
                const float4 v = snap_src[c * 8u + rl];
                s[c * 4u + 0u] = v.x; s[c * 4u + 1u] = v.y; s[c * 4u + 2u] = v.z; s[c * 4u + 3u] = v.w;
            }
        }
        const device float* row = qkv + ulong(t) * p.qkv_stride;
        const device float* dbt = db + ulong(t) * p.db_stride;
        gdp_step_state<DK>(s, row, dbt, A, dtb, p, v_row, h, rl);
        if (p.store_history == 3u) continue;
        const device float4* qp = (const device float4*)(row + p.q_off + h * DK);
        float qv[KPL];
        float qsq = 0.0f;
        for (uint c = 0; c < KCH; ++c) {
            const float4 v = qp[c * 8u + rl];
            qv[c * 4u + 0u] = v.x; qv[c * 4u + 1u] = v.y; qv[c * 4u + 2u] = v.z; qv[c * 4u + 3u] = v.w;
            qsq = fma(v.x, v.x, fma(v.y, v.y, fma(v.z, v.z, fma(v.w, v.w, qsq))));
        }
        qsq += simd_shuffle_xor(qsq, 4u);
        qsq += simd_shuffle_xor(qsq, 2u);
        qsq += simd_shuffle_xor(qsq, 1u);
        const float qinv = rsqrt(qsq + eps) * q_scale;
        float acc = 0.0f;
        for (uint i = 0; i < KPL; ++i) acc = fma(s[i], qv[i] * qinv, acc);
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (rl == 0u) y[ulong(t) * p.y_stride + h * DV + v_row] = acc;
        if (p.store_history == 1u) {
            device float4* hrow = (device float4*)(hist + ((ulong(t) * HV + h) * DV + v_row) * DK);
            for (uint c = 0; c < KCH; ++c) {
                hrow[c * 8u + rl] = float4(s[c * 4u + 0u], s[c * 4u + 1u], s[c * 4u + 2u], s[c * 4u + 3u]);
            }
        } else if ((p.store_history == 4u || (p.store_history == 5u && p.tree_split > 0u)) && t == 0u) {
            // Tree snapshot (store==4) or discard-mode tree temp (store==5): write post-t0 to the DEAD ping-pong buffer!
            device float4* snap_dst = (device float4*)(((p.prev_len > 0u) ? state : hist) + soff);
            for (uint c = 0; c < KCH; ++c) {
                snap_dst[c * 8u + rl] = float4(s[c * 4u + 0u], s[c * 4u + 1u], s[c * 4u + 2u], s[c * 4u + 3u]);
            }
        }
    }

    // 4. Final write: skip for ping-pong capture (2, 4) and self-spec discard (5)!
    if (p.store_history == 0u || p.store_history == 1u || p.store_history == 3u) {
        device float4* srow = (device float4*)(state + soff);
        for (uint c = 0; c < KCH; ++c) {
            srow[c * 8u + rl] = float4(s[c * 4u + 0u], s[c * 4u + 1u], s[c * 4u + 2u], s[c * 4u + 3u]);
        }
    }
}

#define MF_GDP_KERNEL(NAME, DK)                                                                  \
    kernel void NAME(device const float* qkv [[buffer(0)]],                                      \
                     device const float* decay_beta [[buffer(1)]],                               \
                     device const float* a_log [[buffer(2)]],                                    \
                     device const float* dt_bias [[buffer(3)]],                                  \
                     device float* state [[buffer(4)]],                                          \
                     device float* y [[buffer(5)]],                                              \
                     device float* hist [[buffer(6)]],                                           \
                     constant GDPParams& p [[buffer(7)]],                                        \
                     device const float* prev_qkv [[buffer(8)]],                                 \
                     device const float* prev_db [[buffer(9)]],                                  \
                     uint lane [[thread_index_in_simdgroup]],                                    \
                     uint2 tgp [[threadgroup_position_in_grid]]) {                               \
        gdp_t1_impl<DK>(qkv, decay_beta, a_log, dt_bias, state, y, hist, p, prev_qkv, prev_db,   \
                        lane, tgp.x, tgp.y);                                                     \
    }

MF_GDP_KERNEL(gdp_householder3_t1, 128)
MF_GDP_KERNEL(gdp_householder3_t1_dk64, 64)
MF_GDP_KERNEL(gdp_householder3_t1_dk32, 32)

// ---------------------------------------------------------------------------------------------
// 9. NoPE MQA (1 KV head) online-softmax SDPA, dense-causal or DSA top-k sparse.
//    One 256-thread TG per (q head, query token); 8 SIMD groups split the keys, merged at the end.
// ---------------------------------------------------------------------------------------------

struct SDPAParams {
    uint n_heads;
    uint head_dim;     // multiple of 32, <= 256
    uint kv_len;
    uint q_len;
    uint n_sel;        // 0 -> dense causal over all keys
    float scale;
    uint q_stride;
    uint out_stride;
    uint kv_stride;
    uint tree_split;   // 0 = chain; > 0 = branch B rows >= tree_split mask out branch A keys [b0+1 ..< b0+tree_split]
};

kernel void mqa_sparse_sdpa(device const float* q [[buffer(0)]],
                            device const float* kc [[buffer(1)]],
                            device const float* vc [[buffer(2)]],
                            device const int* sel [[buffer(3)]],
                            device float* out [[buffer(4)]],
                            constant SDPAParams& p [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (h >= p.n_heads || t >= p.q_len) return;
    const uint dpl = p.head_dim / 32u;
    const uint d0 = lane * dpl;
    const int q_pos = int(p.kv_len) - int(p.q_len) + int(t);
    float qv[8];
    float acc[8];
    const device float* qr = q + ulong(t) * p.q_stride + h * p.head_dim + d0;
    for (uint i = 0; i < 8u; ++i) {
        qv[i] = (i < dpl) ? qr[i] : 0.0f;
        acc[i] = 0.0f;
    }
    const uint n = (p.n_sel > 0u) ? p.n_sel : uint(q_pos + 1);
    float mrun = -INFINITY;
    float lrun = 0.0f;
    const int b0 = int(p.kv_len) - int(p.q_len);
    const bool in_branch_b = (p.tree_split > 0u) && (t >= p.tree_split);
    for (uint j = sg; j < n; j += 8u) {
        const int key = (p.n_sel > 0u) ? sel[ulong(t) * p.n_sel + j] : int(j);
        if (key < 0 || key > q_pos) continue;
        if (in_branch_b && key > b0 && key < b0 + int(p.tree_split)) continue;
        const device float* kr = kc + ulong(key) * p.kv_stride + d0;
        float dot = 0.0f;
        for (uint i = 0; i < 8u; ++i) {
            if (i < dpl) dot = fma(qv[i], kr[i], dot);
        }
        dot = simd_sum(dot) * p.scale;
        const float mnew = max(mrun, dot);
        const float corr = exp(mrun - mnew);
        const float pe = exp(dot - mnew);
        lrun = lrun * corr + pe;
        const device float* vr = vc + ulong(key) * p.kv_stride + d0;
        for (uint i = 0; i < 8u; ++i) {
            if (i < dpl) acc[i] = fma(pe, vr[i], acc[i] * corr);
        }
        mrun = mnew;
    }
    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_acc[8][256];
    if (lane == 0u) {
        sh_m[sg] = mrun;
        sh_l[sg] = lrun;
    }
    for (uint i = 0; i < 8u; ++i) {
        if (i < dpl) sh_acc[sg][d0 + i] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.head_dim) {
        float M = -INFINITY;
        for (uint s = 0; s < 8u; ++s) M = max(M, sh_m[s]);
        float L = 0.0f;
        float o = 0.0f;
        if (M != -INFINITY) {
            for (uint s = 0; s < 8u; ++s) {
                if (sh_m[s] == -INFINITY) continue;
                const float f = exp(sh_m[s] - M);
                L = fma(sh_l[s], f, L);
                o = fma(sh_acc[s][tid], f, o);
            }
        }
        out[ulong(t) * p.out_stride + h * p.head_dim + tid] = (L > 0.0f) ? (o / L) : 0.0f;
    }
}

struct IndexerParams {
    uint n_heads;
    uint head_dim;
    uint kv_len;
    uint q_len;
    uint kv_stride;
    uint q_stride;
    uint w_stride;
    float w_scale;
    uint tree_split;
};

// DSA lightning indexer: score[t, j] = sum_h relu(q[t, h] . k[j]) * w[t, h] * w_scale (causal, -inf masked).
kernel void indexer_scores(device const float* q [[buffer(0)]],
                           device const float* kc [[buffer(1)]],
                           device const float* w [[buffer(2)]],
                           device float* out [[buffer(3)]],
                           constant IndexerParams& p [[buffer(4)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x;
    const uint t = gid.y;
    if (j >= p.kv_len || t >= p.q_len) return;
    const int b0 = int(p.kv_len) - int(p.q_len);
    const int q_pos = b0 + int(t);
    if (int(j) > q_pos || (p.tree_split > 0u && t >= p.tree_split && int(j) > b0 && int(j) < b0 + int(p.tree_split))) {
        out[ulong(t) * p.kv_len + j] = -INFINITY;
        return;
    }
    const device float* kr = kc + ulong(j) * p.kv_stride;
    float score = 0.0f;
    for (uint hh = 0; hh < p.n_heads; ++hh) {
        const device float* qr = q + ulong(t) * p.q_stride + hh * p.head_dim;
        float d = 0.0f;
        for (uint i = 0; i < p.head_dim; ++i) d = fma(qr[i], kr[i], d);
        score = fma(max(d, 0.0f), w[ulong(t) * p.w_stride + hh] * p.w_scale, score);
    }
    out[ulong(t) * p.kv_len + j] = score;
}

// ---------------------------------------------------------------------------------------------
// 10. Zero-loss fast paths (all opt-in; the original kernels above stay as the A/B fallback).
// ---------------------------------------------------------------------------------------------

// ---- 10a. MoE expert grouping: one entry per *unique* active expert, listing every slot (token)
//      that selected it, so the fast MoE kernels read each expert's weights once per verify block.
//      Deterministic: unique experts in first-occurrence order, members in slot order; slots with
//      score == 0 (dynamic top-p) are dropped exactly like the original kernels skip them.

struct MoEGroupParams {
    uint n_slots;
    uint n_tok;
};

// Single threadgroup, >= n_slots threads (n_slots <= 1024, multiple of 32).
// O(1) per slot via TG atomics + 1-SIMDgroup prefix sum (replaces O(N^2) loops), preserving exact
// first-occurrence order in g_expert and ascending slot order in g_members, while safely ignoring
// any indices[s] < 0 (wave-batched prefill) or scores[s] == 0.0f (dynamic top-p).
// g_hdr[0] = unique count; g_expert[u]; g_count[u]; g_members[u * n_tok + j] = slot.
kernel void moe_expert_group(device const int* indices [[buffer(0)]],
                             device const float* scores [[buffer(1)]],
                             device int* g_hdr [[buffer(2)]],
                             device int* g_expert [[buffer(3)]],
                             device int* g_count [[buffer(4)]],
                             device int* g_members [[buffer(5)]],
                             constant MoEGroupParams& p [[buffer(6)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint tg_size [[threads_per_threadgroup]]) {
    threadgroup atomic_uint sh_first[1024];
    threadgroup atomic_uint sh_cnt[1024];
    threadgroup uint sh_sg_cnt[32];
    threadgroup uint sh_sg_off[32];

    for (uint i = tid; i < 1024u; i += tg_size) {
        atomic_store_explicit(&sh_first[i], 0xffffffffu, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int e = -1;
    if (tid < p.n_slots && scores[tid] != 0.0f) {
        const int raw = indices[tid];
        if (raw >= 0 && raw < 1024) {
            e = raw;
            atomic_fetch_min_explicit(&sh_first[e], tid, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool lead = (e >= 0) && (atomic_load_explicit(&sh_first[e], memory_order_relaxed) == tid);
    const uint lead_u = lead ? 1u : 0u;
    const uint in_sg_rank = simd_prefix_exclusive_sum(lead_u);
    const uint sg_total = simd_sum(lead_u);
    if (lane == 0u) sh_sg_cnt[sg] = sg_total;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_sg = (tg_size + 31u) >> 5;
    if (sg == 0u) {
        const uint v = (lane < n_sg) ? sh_sg_cnt[lane] : 0u;
        sh_sg_off[lane] = simd_prefix_exclusive_sum(v);
        const uint total = simd_sum(v);
        if (lane == 0u) g_hdr[0] = int(total);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rank = sh_sg_off[sg] + in_sg_rank;
    if (lead) {
        atomic_store_explicit(&sh_first[e], rank, memory_order_relaxed);
        atomic_store_explicit(&sh_cnt[e], 0u, memory_order_relaxed);
        g_expert[rank] = e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (e >= 0) {
        const uint r = atomic_load_explicit(&sh_first[e], memory_order_relaxed);
        const uint pos = atomic_fetch_add_explicit(&sh_cnt[e], 1u, memory_order_relaxed);
        if (pos < p.n_tok) g_members[r * p.n_tok + pos] = int(tid);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    if (lead) {
        const uint cnt = atomic_load_explicit(&sh_cnt[e], memory_order_relaxed);
        const uint lim = min(cnt, p.n_tok);
        g_count[rank] = int(lim);
        if (lim > 1u) {
            device int* row = g_members + rank * p.n_tok;
            for (uint i = 1u; i < lim; ++i) {
                const int key = row[i];
                int j = int(i) - 1;
                while (j >= 0 && row[j] > key) {
                    row[j + 1] = row[j];
                    --j;
                }
                row[j + 1] = key;
            }
        }
    }
}

// Cheaper 2-bit dot for the fast paths: 4 masked byte-vector converts instead of 16 shift/and/convert
// sequences. `t*` are the 16 activations transposed + pre-scaled by exact powers of two:
// t0 = (x0, x4, x8, x12), t1 = (x1, x5, x9, x13)/4, t2 = (..)/16, t3 = (..)/64.
struct MfX2 { float4 t0, t1, t2, t3; float xsum; };
inline MfX2 mf_x2_prep(float4 a0, float4 a1, float4 a2, float4 a3) {
    MfX2 r;
    r.t0 = float4(a0.x, a1.x, a2.x, a3.x);
    r.t1 = float4(a0.y, a1.y, a2.y, a3.y) * 0.25f;
    r.t2 = float4(a0.z, a1.z, a2.z, a3.z) * 0.0625f;
    r.t3 = float4(a0.w, a1.w, a2.w, a3.w) * 0.015625f;
    const float4 as = (a0 + a1) + (a2 + a3);
    r.xsum = (as.x + as.y) + (as.z + as.w);
    return r;
}
inline float mf_dot2_fast(uint w, thread const MfX2& x) {
    float4 d = x.t0 * float4(as_type<uchar4>(w & 0x03030303u));
    d = fma(x.t1, float4(as_type<uchar4>(w & 0x0c0c0c0cu)), d);
    d = fma(x.t2, float4(as_type<uchar4>(w & 0x30303030u)), d);
    d = fma(x.t3, float4(as_type<uchar4>(w & 0xc0c0c0c0u)), d);
    return (d.x + d.y) + (d.z + d.w);
}

struct MoEFastParams {
    uint in_dim;
    uint out_dim;
    uint top_k;
    uint n_slots;
    float limit;
    uint w_stride;
    uint s_stride;
    uint n_tok;
    uint grouped;     // 1 -> units are unique experts from moe_expert_group; 0 -> one unit per slot
};

// Resolve work unit `u` -> (expert, member slots). Returns member count (0 -> nothing to do).
inline uint mf_moe_unit(uint u, constant MoEFastParams& p, device const int* indices,
                        device const float* scores, device const int* g_hdr, device const int* g_expert,
                        device const int* g_count, thread ulong& e) {
    if (p.grouped != 0u) {
        if (int(u) >= g_hdr[0]) return 0u;
        e = ulong(g_expert[u]);
        return uint(g_count[u]);
    }
    if (u >= p.n_slots || scores[u] == 0.0f) return 0u;
    const int raw_e = indices[u];
    if (raw_e < 0) return 0u;
    e = ulong(raw_e);
    return 1u;
}

inline uint mf_moe_member(uint u, uint j, constant MoEFastParams& p, device const int* g_members) {
    return p.grouped != 0u ? uint(g_members[u * p.n_tok + j]) : u;
}

// Fast W1 + clamped ReLU2. Same lane/pk mapping and xor-butterfly as `affine2_relu2_w1` (FP32, within
// ~1e-7 relative: only the 16-term dot order differs, see mf_dot2_fast); the gains come from RPH rows per half-SIMD
// (x chunk reused RPH times from registers), many more in-flight loads, and reading each unique expert
// once for all of its member tokens (chunks of exactly MC = 2 or 1 members).
// Grid: threadgroups (ceil(OUT / (4*RPH)), n_units); 64 threads (2 SIMD groups x 2 halves x RPH rows).
template <uint RPH, uint MC>
inline void affine2_w1_chunk(device const float* x, device const uint* we, device const bfloat* se,
                             device const bfloat* be, device float* out, constant MoEFastParams& p,
                             thread const uint* slot, uint rlane, uint row0) {
    const uint n_u32 = p.in_dim / 16u;
    const uint n_grp = p.in_dim / 64u;
    const device float* xr[MC];
    for (uint m = 0; m < MC; ++m) xr[m] = x + (slot[m] / p.top_k) * p.in_dim;
    float acc[MC][RPH];
    for (uint m = 0; m < MC; ++m) for (uint r = 0; r < RPH; ++r) acc[m][r] = 0.0f;
    for (uint pk = rlane; pk < n_u32; pk += 16u) {
        const uint g = pk >> 2;
        uint w[RPH];
        float sc[RPH], bi[RPH];
        for (uint r = 0; r < RPH; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            w[r] = we[row * n_u32 + pk];
            sc[r] = float(se[row * n_grp + g]);
            bi[r] = float(be[row * n_grp + g]);
        }
        for (uint m = 0; m < MC; ++m) {
            const device float4* x4 = (const device float4*)(xr[m] + pk * 16u);
            const MfX2 xt = mf_x2_prep(x4[0], x4[1], x4[2], x4[3]);
            for (uint r = 0; r < RPH; ++r) {
                acc[m][r] = fma(mf_dot2_fast(w[r], xt), sc[r], fma(xt.xsum, bi[r], acc[m][r]));
            }
        }
    }
    const float lim = p.limit;
    for (uint m = 0; m < MC; ++m) {
        for (uint r = 0; r < RPH; ++r) {
            float v = acc[m][r];
            v += simd_shuffle_xor(v, 8u);
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
            if (rlane == 0u && row0 + r < p.out_dim) {
                float z = lim * tanh(v / lim);
                z = z > 0.0f ? z : 0.0f;
                out[slot[m] * p.out_dim + row0 + r] = z * z;
            }
        }
    }
}

template <uint RPH>
inline void affine2_w1_fast_impl(device const float* x, device const uint* weight, device const bfloat* scales,
                                 device const bfloat* biases, device const int* indices, device const float* scores,
                                 device float* out, constant MoEFastParams& p, device const int* g_hdr,
                                 device const int* g_expert, device const int* g_count, device const int* g_members,
                                 uint tid, uint2 tgp) {
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_moe_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    const uint half_id = tid >> 4;          // 0..3
    const uint rlane = tid & 15u;
    const uint row0 = (tgp.x * 4u + half_id) * RPH;
    if (row0 >= p.out_dim) return;
    const device uint* we = weight + e * ulong(p.w_stride);
    const device bfloat* se = scales + e * ulong(p.s_stride);
    const device bfloat* be = biases + e * ulong(p.s_stride);
    uint m0 = 0;
    for (; m0 + 2u <= nm; m0 += 2u) {
        const uint slot[2] = {mf_moe_member(u, m0, p, g_members), mf_moe_member(u, m0 + 1u, p, g_members)};
        affine2_w1_chunk<RPH, 2>(x, we, se, be, out, p, slot, rlane, row0);
    }
    if (m0 < nm) {
        const uint slot[1] = {mf_moe_member(u, m0, p, g_members)};
        affine2_w1_chunk<RPH, 1>(x, we, se, be, out, p, slot, rlane, row0);
    }
}

// Fast W2: per-slot *unweighted* row dots (32 lanes per row, same pk order as `affine2_w2_wsum`),
// R rows per SIMD group (h chunk reused R times), each unique expert read once for its members.
// part: [n_slots, OUT]. The weighted top-k sum happens in `moe_wsum_rms_norm` in fixed k order, so a
// token's result never depends on which other tokens share the block (serial == verify, bit-exact).
// Grid: threadgroups (ceil(OUT / (2*R)), n_units); 64 threads.
template <uint R, uint MC>
inline void affine2_w2_chunk(device const float* h, device const uint* we, device const bfloat* se,
                             device const bfloat* be, device float* part, constant MoEFastParams& p,
                             thread const uint* slot, uint lane, uint row0) {
    const uint n_u32 = p.in_dim / 16u;
    const uint n_grp = p.in_dim / 64u;
    float acc[MC][R];
    for (uint m = 0; m < MC; ++m) for (uint r = 0; r < R; ++r) acc[m][r] = 0.0f;
    for (uint pk = lane; pk < n_u32; pk += 32u) {
        const uint g = pk >> 2;
        uint w[R];
        float sc[R], bi[R];
        for (uint r = 0; r < R; ++r) {
            const uint row = min(row0 + r, p.out_dim - 1u);
            w[r] = we[row * n_u32 + pk];
            sc[r] = float(se[row * n_grp + g]);
            bi[r] = float(be[row * n_grp + g]);
        }
        for (uint m = 0; m < MC; ++m) {
            const device float4* h4 = (const device float4*)(h + slot[m] * p.in_dim + pk * 16u);
            const MfX2 xt = mf_x2_prep(h4[0], h4[1], h4[2], h4[3]);
            for (uint r = 0; r < R; ++r) {
                acc[m][r] = fma(mf_dot2_fast(w[r], xt), sc[r], fma(xt.xsum, bi[r], acc[m][r]));
            }
        }
    }
    for (uint m = 0; m < MC; ++m) {
        for (uint r = 0; r < R; ++r) {
            const float v = simd_sum(acc[m][r]);
            if (lane == 0u && row0 + r < p.out_dim) part[slot[m] * p.out_dim + row0 + r] = v;
        }
    }
}

template <uint R>
inline void affine2_w2_fast_impl(device const float* h, device const uint* weight, device const bfloat* scales,
                                 device const bfloat* biases, device const int* indices, device const float* scores,
                                 device float* part, constant MoEFastParams& p, device const int* g_hdr,
                                 device const int* g_expert, device const int* g_count, device const int* g_members,
                                 uint tid, uint2 tgp) {
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_moe_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint row0 = (tgp.x * 2u + sg) * R;
    if (row0 >= p.out_dim) return;
    const device uint* we = weight + e * ulong(p.w_stride);
    const device bfloat* se = scales + e * ulong(p.s_stride);
    const device bfloat* be = biases + e * ulong(p.s_stride);
    uint m0 = 0;
    for (; m0 + 2u <= nm; m0 += 2u) {
        const uint slot[2] = {mf_moe_member(u, m0, p, g_members), mf_moe_member(u, m0 + 1u, p, g_members)};
        affine2_w2_chunk<R, 2>(h, we, se, be, part, p, slot, lane, row0);
    }
    if (m0 < nm) {
        const uint slot[1] = {mf_moe_member(u, m0, p, g_members)};
        affine2_w2_chunk<R, 1>(h, we, se, be, part, p, slot, lane, row0);
    }
}

#define MF_MOE_FAST_SIG(NAME, XNAME)                                                             \
    kernel void NAME(device const float* XNAME [[buffer(0)]],                                    \
                     device const uint* weight [[buffer(1)]],                                    \
                     device const bfloat* scales [[buffer(2)]],                                  \
                     device const bfloat* biases [[buffer(3)]],                                  \
                     device const int* indices [[buffer(4)]],                                    \
                     device const float* scores [[buffer(5)]],                                   \
                     device float* out [[buffer(6)]],                                            \
                     constant MoEFastParams& p [[buffer(7)]],                                    \
                     device const int* g_hdr [[buffer(8)]],                                      \
                     device const int* g_expert [[buffer(9)]],                                   \
                     device const int* g_count [[buffer(10)]],                                   \
                     device const int* g_members [[buffer(11)]],                                 \
                     uint tid [[thread_index_in_threadgroup]],                                   \
                     uint2 tgp [[threadgroup_position_in_grid]])

MF_MOE_FAST_SIG(affine2_w1_fast_r8, x) {
    affine2_w1_fast_impl<8>(x, weight, scales, biases, indices, scores, out, p, g_hdr, g_expert, g_count, g_members, tid, tgp);
}
MF_MOE_FAST_SIG(affine2_w1_fast_r4, x) {
    affine2_w1_fast_impl<4>(x, weight, scales, biases, indices, scores, out, p, g_hdr, g_expert, g_count, g_members, tid, tgp);
}
MF_MOE_FAST_SIG(affine2_w2_fast_r8, h) {
    affine2_w2_fast_impl<8>(h, weight, scales, biases, indices, scores, out, p, g_hdr, g_expert, g_count, g_members, tid, tgp);
}
MF_MOE_FAST_SIG(affine2_w2_fast_r4, h) {
    affine2_w2_fast_impl<4>(h, weight, scales, biases, indices, scores, out, p, g_hdr, g_expert, g_count, g_members, tid, tgp);
}

// Pure IEEE FP32 AMX 2-bit affine MoE W1 (+ clamped ReLU2): nm >= 3 reads shared expert ONCE per 8 tokens;
// nm <= 2 reuses register-only affine2_w1_chunk<2, MC>. Only 1.5 KB TG memory (<< 8 KB occupancy ceiling).
// Grid: ((out_dim + 15) / 16, n_units, 1), threads 128. Requires in_dim % 64 == 0.
kernel void affine2_w1_fast_f32_sg(device const float* x [[buffer(0)]],
                                   device const uint* weight [[buffer(1)]],
                                   device const bfloat* scales [[buffer(2)]],
                                   device const bfloat* biases [[buffer(3)]],
                                   device const int* indices [[buffer(4)]],
                                   device const float* scores [[buffer(5)]],
                                   device float* out [[buffer(6)]],
                                   constant MoEFastParams& p [[buffer(7)]],
                                   device const int* g_hdr [[buffer(8)]],
                                   device const int* g_expert [[buffer(9)]],
                                   device const int* g_count [[buffer(10)]],
                                   device const int* g_members [[buffer(11)]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_moe_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    const uint y_col = tgp.x * 16u;
    if (y_col >= p.out_dim) return;

    const device uint* we = weight + e * ulong(p.w_stride);
    const device bfloat* se = scales + e * ulong(p.s_stride);
    const device bfloat* be = biases + e * ulong(p.s_stride);

    if (nm <= 2u) {
        const uint tid = sg * 32u + lane;
        const uint half_id = tid >> 4;   // 0..7
        const uint rlane = tid & 15u;
        const uint row0 = y_col + half_id * 2u;
        if (row0 < p.out_dim) {
            if (nm == 2u) {
                const uint slot[2] = { mf_moe_member(u, 0u, p, g_members), mf_moe_member(u, 1u, p, g_members) };
                affine2_w1_chunk<2, 2>(x, we, se, be, out, p, slot, rlane, row0);
            } else {
                const uint slot[1] = { mf_moe_member(u, 0u, p, g_members) };
                affine2_w1_chunk<2, 1>(x, we, se, be, out, p, slot, rlane, row0);
            }
        }
        return;
    }

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));
    const uint n_u32 = p.in_dim >> 4;
    const uint n_grp = p.in_dim >> 6;
    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    const bool w_ok[2] = { rn[0] < p.out_dim, rn[1] < p.out_dim };
    const float lim = p.limit, inv_lim = 1.0f / p.limit;

    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u]; // 1,536 B

    for (uint m0 = 0; m0 < nm; m0 += 8u) {
        const uint cnt = min(8u, nm - m0);
        const bool m_ok[2] = { fn < cnt, (fn + 1u) < cnt };
        const uint sl[2] = {
            m_ok[0] ? mf_moe_member(u, m0 + fn, p, g_members) : 0u,
            m_ok[1] ? mf_moe_member(u, m0 + fn + 1u, p, g_members) : 0u
        };
        const uint tk[2] = { sl[0] / p.top_k, sl[1] / p.top_k };

        simdgroup_matrix<float, 8, 8> C[TN];
        #pragma unroll
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            float4 xs[2][4];
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j] && k_x_ok) {
                    const device float4* xp = (const device float4*)(x + ulong(tk[j]) * p.in_dim + k + 16u * fm);
                    xs[j][0] = xp[0]; xs[j][1] = xp[1]; xs[j][2] = xp[2]; xs[j][3] = xp[3];
                } else {
                    xs[j][0] = float4(0.0f); xs[j][1] = float4(0.0f); xs[j][2] = float4(0.0f); xs[j][3] = float4(0.0f);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 4;
            const uint g_idx = k_w >> 6;
            uint wlo[TN], whi[TN];
            float sc[TN], bs[TN];
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                if (w_ok[t] && k_w_ok) {
                    const device uint* wp = we + ulong(rn[t]) * n_u32 + w_off;
                    wlo[t] = wp[0]; whi[t] = wp[1];
                    const ulong si = ulong(rn[t]) * n_grp + g_idx;
                    sc[t] = float(se[si]);
                    bs[t] = float(be[si]);
                } else {
                    wlo[t] = 0u; whi[t] = 0u;
                    sc[t] = 0.0f; bs[t] = 0.0f;
                }
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                const float4 x0v = xs[0][g], x1v = xs[1][g];
                const float2 bv0 = float2(x0v.x, x1v.x), bv1 = float2(x0v.y, x1v.y),
                             bv2 = float2(x0v.z, x1v.z), bv3 = float2(x0v.w, x1v.w);
                const uint q0 = ((wlo[0] >> (8u * g)) & 0xffu) | (((whi[0] >> (8u * g)) & 0xffu) << 16);
                const uint q1 = ((wlo[1] >> (8u * g)) & 0xffu) | (((whi[1] >> (8u * g)) & 0xffu) << 16);
                mf_mma_f32(C[0], fma(float2(float(q0 & 3u), float((q0 >> 16u) & 3u)), sc[0], bs[0]), bv0);
                mf_mma_f32(C[1], fma(float2(float(q1 & 3u), float((q1 >> 16u) & 3u)), sc[1], bs[1]), bv0);
                mf_mma_f32(C[0], fma(float2(float((q0 >> 2u) & 3u), float((q0 >> 18u) & 3u)), sc[0], bs[0]), bv1);
                mf_mma_f32(C[1], fma(float2(float((q1 >> 2u) & 3u), float((q1 >> 18u) & 3u)), sc[1], bs[1]), bv1);
                mf_mma_f32(C[0], fma(float2(float((q0 >> 4u) & 3u), float((q0 >> 20u) & 3u)), sc[0], bs[0]), bv2);
                mf_mma_f32(C[1], fma(float2(float((q1 >> 4u) & 3u), float((q1 >> 20u) & 3u)), sc[1], bs[1]), bv2);
                mf_mma_f32(C[0], fma(float2(float((q0 >> 6u) & 3u), float((q0 >> 22u) & 3u)), sc[0], bs[0]), bv3);
                mf_mma_f32(C[1], fma(float2(float((q1 >> 6u) & 3u), float((q1 >> 22u) & 3u)), sc[1], bs[1]), bv3);
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma unroll
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j]) {
                    device float* orow = out + ulong(sl[j]) * p.out_dim;
                    #pragma unroll
                    for (uint t = 0; t < TN; ++t) {
                        if (w_ok[t]) {
                            const float v = C[t].thread_elements()[j];
                            float y = 0.0f;
                            if (v > 0.0f) { const float z = lim * tanh(v * inv_lim); y = z * z; }
                            orow[rn[t]] = y;
                        }
                    }
                }
            }
        }
        if (m0 + 8u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pure IEEE FP32 AMX 2-bit affine MoE W2 (unweighted partials -> moe_wsum_rms_norm in fixed k order).
// nm >= 3 reads shared expert ONCE per 8 tokens; nm <= 2 reuses register-only affine2_w2_chunk<4, MC>.
// Only 1.5 KB TG memory. Grid: ((out_dim + 15) / 16, n_units, 1), threads 128. Requires in_dim % 64 == 0.
kernel void affine2_w2_fast_f32_sg(device const float* h [[buffer(0)]],
                                   device const uint* weight [[buffer(1)]],
                                   device const bfloat* scales [[buffer(2)]],
                                   device const bfloat* biases [[buffer(3)]],
                                   device const int* indices [[buffer(4)]],
                                   device const float* scores [[buffer(5)]],
                                   device float* part [[buffer(6)]],
                                   constant MoEFastParams& p [[buffer(7)]],
                                   device const int* g_hdr [[buffer(8)]],
                                   device const int* g_expert [[buffer(9)]],
                                   device const int* g_count [[buffer(10)]],
                                   device const int* g_members [[buffer(11)]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_moe_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    const uint y_col = tgp.x * 16u;
    if (y_col >= p.out_dim) return;

    const device uint* we = weight + e * ulong(p.w_stride);
    const device bfloat* se = scales + e * ulong(p.s_stride);
    const device bfloat* be = biases + e * ulong(p.s_stride);

    if (nm <= 2u) {
        const uint row0 = y_col + sg * 4u;
        if (row0 < p.out_dim) {
            if (nm == 2u) {
                const uint slot[2] = { mf_moe_member(u, 0u, p, g_members), mf_moe_member(u, 1u, p, g_members) };
                affine2_w2_chunk<4, 2>(h, we, se, be, part, p, slot, lane, row0);
            } else {
                const uint slot[1] = { mf_moe_member(u, 0u, p, g_members) };
                affine2_w2_chunk<4, 1>(h, we, se, be, part, p, slot, lane, row0);
            }
        }
        return;
    }

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));
    const uint n_u32 = p.in_dim >> 4;
    const uint n_grp = p.in_dim >> 6;
    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    const bool w_ok[2] = { rn[0] < p.out_dim, rn[1] < p.out_dim };

    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u]; // 1,536 B

    for (uint m0 = 0; m0 < nm; m0 += 8u) {
        const uint cnt = min(8u, nm - m0);
        const bool m_ok[2] = { fn < cnt, (fn + 1u) < cnt };
        const uint sl[2] = {
            m_ok[0] ? mf_moe_member(u, m0 + fn, p, g_members) : 0u,
            m_ok[1] ? mf_moe_member(u, m0 + fn + 1u, p, g_members) : 0u
        };

        simdgroup_matrix<float, 8, 8> C[TN];
        #pragma unroll
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            float4 xs[2][4];
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j] && k_x_ok) {
                    const device float4* hp = (const device float4*)(h + ulong(sl[j]) * p.in_dim + k + 16u * fm);
                    xs[j][0] = hp[0]; xs[j][1] = hp[1]; xs[j][2] = hp[2]; xs[j][3] = hp[3];
                } else {
                    xs[j][0] = float4(0.0f); xs[j][1] = float4(0.0f); xs[j][2] = float4(0.0f); xs[j][3] = float4(0.0f);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 4;
            const uint g_idx = k_w >> 6;
            uint wlo[TN], whi[TN];
            float sc[TN], bs[TN];
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                if (w_ok[t] && k_w_ok) {
                    const device uint* wp = we + ulong(rn[t]) * n_u32 + w_off;
                    wlo[t] = wp[0]; whi[t] = wp[1];
                    const ulong si = ulong(rn[t]) * n_grp + g_idx;
                    sc[t] = float(se[si]);
                    bs[t] = float(be[si]);
                } else {
                    wlo[t] = 0u; whi[t] = 0u;
                    sc[t] = 0.0f; bs[t] = 0.0f;
                }
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                const float4 x0v = xs[0][g], x1v = xs[1][g];
                const float2 bv0 = float2(x0v.x, x1v.x), bv1 = float2(x0v.y, x1v.y),
                             bv2 = float2(x0v.z, x1v.z), bv3 = float2(x0v.w, x1v.w);
                const uint q0 = ((wlo[0] >> (8u * g)) & 0xffu) | (((whi[0] >> (8u * g)) & 0xffu) << 16);
                const uint q1 = ((wlo[1] >> (8u * g)) & 0xffu) | (((whi[1] >> (8u * g)) & 0xffu) << 16);
                mf_mma_f32(C[0], fma(float2(float(q0 & 3u), float((q0 >> 16u) & 3u)), sc[0], bs[0]), bv0);
                mf_mma_f32(C[1], fma(float2(float(q1 & 3u), float((q1 >> 16u) & 3u)), sc[1], bs[1]), bv0);
                mf_mma_f32(C[0], fma(float2(float((q0 >> 2u) & 3u), float((q0 >> 18u) & 3u)), sc[0], bs[0]), bv1);
                mf_mma_f32(C[1], fma(float2(float((q1 >> 2u) & 3u), float((q1 >> 18u) & 3u)), sc[1], bs[1]), bv1);
                mf_mma_f32(C[0], fma(float2(float((q0 >> 4u) & 3u), float((q0 >> 20u) & 3u)), sc[0], bs[0]), bv2);
                mf_mma_f32(C[1], fma(float2(float((q1 >> 4u) & 3u), float((q1 >> 20u) & 3u)), sc[1], bs[1]), bv2);
                mf_mma_f32(C[0], fma(float2(float((q0 >> 6u) & 3u), float((q0 >> 22u) & 3u)), sc[0], bs[0]), bv3);
                mf_mma_f32(C[1], fma(float2(float((q1 >> 6u) & 3u), float((q1 >> 22u) & 3u)), sc[1], bs[1]), bv3);
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma unroll
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j]) {
                    device float* prow = part + ulong(sl[j]) * p.out_dim;
                    #pragma unroll
                    for (uint t = 0; t < TN; ++t) {
                        if (w_ok[t]) prow[rn[t]] = C[t].thread_elements()[j];
                    }
                }
            }
        }
        if (m0 + 8u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Weighted top-k sum of per-slot W2 partials (fixed k order, score == 0 skipped) fused with the
// routed-expert RMSNorm (same math as `rms_norm`). One 256-thread TG per token.
struct WSumNormParams {
    uint dim;
    uint top_k;
    float eps;
};

kernel void moe_wsum_rms_norm(device const float* part [[buffer(0)]],
                              device const float* scores [[buffer(1)]],
                              device const float* weight [[buffer(2)]],
                              device float* raw [[buffer(3)]],
                              device float* out [[buffer(4)]],
                              constant WSumNormParams& p [[buffer(5)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint tok [[threadgroup_position_in_grid]]) {
    const uint D = p.dim;
    device float* rr = raw + tok * D;
    float ss = 0.0f;
    for (uint c = tid; c < D; c += 256u) {
        float y = 0.0f;
        for (uint k = 0; k < p.top_k; ++k) {
            const uint slot = tok * p.top_k + k;
            const float sk = scores[slot];
            if (sk != 0.0f) y = fma(part[slot * D + c], sk, y);
        }
        rr[c] = y;
        ss = fma(y, y, ss);
    }
    threadgroup float sh[8];
    const float total = mf_block_sum_256(ss, sh, tid);
    const float inv = rsqrt(total / float(D) + p.eps);
    device float* orow = out + tok * D;
    for (uint c = tid; c < D; c += 256u) orow[c] = rr[c] * inv * weight[c];
}

// ---- 10b. Fast draft-only lm_head: built on the GPU from the official 8-bit lm_head (which is never
//      modified). Stage 1 screens all rows with a low-bit (2/4-bit, g=64, MSE-refit) shadow and keeps the
//      top-C rows of every threadgroup partition; stage 2 rescores only those candidates with the exact
//      official 8-bit rows (same per-row math as `lm_head_stage1_q8`) and feeds `lm_head_stage2_reduce`.

// One thread per (row, group of 64). Source: MLX 8-bit affine. Dest: MLX-layout `bits` affine + bf16 s/b.
kernel void lm_head_requant_q8_lowbit(device const uchar* src_w [[buffer(0)]],
                                      device const bfloat* src_s [[buffer(1)]],
                                      device const bfloat* src_b [[buffer(2)]],
                                      device uint* dst_w [[buffer(3)]],
                                      device bfloat* dst_s [[buffer(4)]],
                                      device bfloat* dst_b [[buffer(5)]],
                                      constant RequantParams& p [[buffer(6)]],
                                      uint gid [[thread_position_in_grid]]) {
    const uint n_grp = p.in_dim / 64u;
    if (gid >= p.rows * n_grp) return;
    const uint row = gid / n_grp;
    const uint g = gid % n_grp;
    const float s8 = float(src_s[gid]);
    const float b8 = float(src_b[gid]);
    const device uchar* q = src_w + ulong(row) * p.in_dim + g * 64u;
    float w[64];
    float lo = INFINITY, hi = -INFINITY;
    for (uint i = 0; i < 64u; ++i) {
        w[i] = fma(float(q[i]), s8, b8);
        lo = min(lo, w[i]);
        hi = max(hi, w[i]);
    }
    const uint bits = p.bits;
    const float qmax = float((1u << bits) - 1u);
    float sc = (hi - lo) / qmax;
    float bi = lo;
    if (sc <= 0.0f) sc = 1e-8f;
    float best_s = sc, best_b = bi, best_err = INFINITY;
    for (uint it = 0; it <= p.iters; ++it) {
        // round s, b to the stored bf16 precision before assigning codes
        const float s_r = float(bfloat(sc));
        const float b_r = float(bfloat(bi));
        const float inv = s_r > 0.0f ? 1.0f / s_r : 0.0f;
        float n = 64.0f, sc_ = 0.0f, scc = 0.0f, sw = 0.0f, scw = 0.0f, err = 0.0f;
        for (uint i = 0; i < 64u; ++i) {
            const float c = clamp(rint((w[i] - b_r) * inv), 0.0f, qmax);
            const float d = w[i] - fma(c, s_r, b_r);
            err = fma(d, d, err);
            sc_ += c; scc = fma(c, c, scc); sw += w[i]; scw = fma(c, w[i], scw);
        }
        if (err < best_err) { best_err = err; best_s = s_r; best_b = b_r; }
        const float den = n * scc - sc_ * sc_;
        if (den <= 0.0f) break;
        sc = (n * scw - sc_ * sw) / den;
        bi = (sw - sc * sc_) / n;
        if (!(sc > 0.0f)) break;
    }
    dst_s[gid] = bfloat(best_s);
    dst_b[gid] = bfloat(best_b);
    const float inv = best_s > 0.0f ? 1.0f / best_s : 0.0f;
    const uint per_word = 32u / bits;
    const uint words = 64u / per_word;
    device uint* dw = dst_w + ulong(row) * (p.in_dim * bits / 32u) + g * words;
    for (uint k = 0; k < words; ++k) {
        uint word = 0;
        for (uint j = 0; j < per_word; ++j) {
            const uint c = uint(clamp(rint((w[k * per_word + j] - best_b) * inv), 0.0f, qmax));
            word |= c << (j * bits);
        }
        dw[k] = word;
    }
}

struct ShortlistParams {
    uint in_dim;
    uint vocab;
    uint passes;
    uint cands;       // C candidates kept per threadgroup (<= 8)
};

inline void mf_topc_push(thread float* tv, thread uint* ti, uint C, float v, uint i) {
    if (v != v) return;
    // keep descending by value, ties -> lower index first
    if (ti[C - 1u] != MF_AM_NONE && !(v > tv[C - 1u] || (v == tv[C - 1u] && i < ti[C - 1u]))) return;
    uint pos = C - 1u;
    while (pos > 0u && (ti[pos - 1u] == MF_AM_NONE || v > tv[pos - 1u] || (v == tv[pos - 1u] && i < ti[pos - 1u]))) {
        tv[pos] = tv[pos - 1u];
        ti[pos] = ti[pos - 1u];
        --pos;
    }
    tv[pos] = v;
    ti[pos] = i;
}

inline void mf_shortlist_epilogue(thread float* tv, thread uint* ti, uint C, uint tid, uint tg_id,
                                  device int* cand, threadgroup float* sh_v, threadgroup uint* sh_i) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (lane == 0u) for (uint j = 0; j < C; ++j) { sh_v[sg * 8u + j] = tv[j]; sh_i[sg * 8u + j] = ti[j]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv[8];
        uint fi[8];
        for (uint j = 0; j < 8u; ++j) { fv[j] = -INFINITY; fi[j] = MF_AM_NONE; }
        for (uint s = 0; s < 2u; ++s)
            for (uint j = 0; j < C; ++j)
                if (sh_i[s * 8u + j] != MF_AM_NONE) mf_topc_push(fv, fi, C, sh_v[s * 8u + j], sh_i[s * 8u + j]);
        for (uint j = 0; j < C; ++j) cand[tg_id * C + j] = fi[j] == MF_AM_NONE ? -1 : int(fi[j]);
    }
}

// 2-bit screening: 64 threads / TG; each pass covers 16 rows (2 SIMD groups x 8 rows; x chunk reused 8x).
// 1-bit binary screening: 64 threads / TG (2 SGs x 8 rows/pass = 16 rows/pass).
// Half the weight traffic of 2-bit shortlist (277 MB vs 461 MB on 262K vocab -> ~1.25ms/draft step, 100% zero-loss
// because the exact 4-bit/8-bit head rescores all shortlisted candidates and verifies every drafted token!).
kernel void lm_head_shortlist_q1(device const float* x [[buffer(0)]],
                                 device const uint* weight [[buffer(1)]],
                                 device const bfloat* scales [[buffer(2)]],
                                 device const bfloat* biases [[buffer(3)]],
                                 device int* cand [[buffer(4)]],
                                 constant ShortlistParams& p [[buffer(5)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint tg_id [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint vocab = p.vocab;
    const uint C = p.cands;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u32 = p.in_dim >> 5;
    const device float4* x4 = (const device float4*)x;
    float tv[8];
    uint ti[8];
    for (uint j = 0; j < 8u; ++j) { tv[j] = -INFINITY; ti[j] = MF_AM_NONE; }
    const uint tg_row0 = tg_id * (p.passes * 16u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 2u + sg) * 8u;
        if (base >= vocab) break;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint g = lane; g < n_grp; g += 32u) {
            float gsum = 0.0f;
            float dot_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (uint wpart = 0; wpart < 2u; ++wpart) {
                const uint xoff = g * 16u + wpart * 8u;
                const float4 v0 = x4[xoff + 0u], v1 = x4[xoff + 1u];
                const float4 v2 = x4[xoff + 2u], v3 = x4[xoff + 3u];
                const float4 v4 = x4[xoff + 4u], v5 = x4[xoff + 5u];
                const float4 v6 = x4[xoff + 6u], v7 = x4[xoff + 7u];
                const float4 sv = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
                gsum += (sv.x + sv.y) + (sv.z + sv.w);
                const half4 t0 = half4(v0.x, v2.x, v4.x, v6.x);
                const half4 t1 = half4(v0.y, v2.y, v4.y, v6.y);
                const half4 t2 = half4(v0.z, v2.z, v4.z, v6.z);
                const half4 t3 = half4(v0.w, v2.w, v4.w, v6.w);
                const half4 t4 = half4(v1.x, v3.x, v5.x, v7.x);
                const half4 t5 = half4(v1.y, v3.y, v5.y, v7.y);
                const half4 t6 = half4(v1.z, v3.z, v5.z, v7.z);
                const half4 t7 = half4(v1.w, v3.w, v5.w, v7.w);
                const uint wcol = g * 2u + wpart;
                for (uint r = 0; r < 8u; ++r) {
                    const uint row = min(base + r, vocab - 1u);
                    const uint wv = weight[ulong(row) * n_u32 + wcol];
                    half4 d = t0 * half4(as_type<uchar4>(wv & 0x01010101u));
                    d = fma(t1, half4(as_type<uchar4>((wv >> 1u) & 0x01010101u)), d);
                    d = fma(t2, half4(as_type<uchar4>((wv >> 2u) & 0x01010101u)), d);
                    d = fma(t3, half4(as_type<uchar4>((wv >> 3u) & 0x01010101u)), d);
                    d = fma(t4, half4(as_type<uchar4>((wv >> 4u) & 0x01010101u)), d);
                    d = fma(t5, half4(as_type<uchar4>((wv >> 5u) & 0x01010101u)), d);
                    d = fma(t6, half4(as_type<uchar4>((wv >> 6u) & 0x01010101u)), d);
                    d = fma(t7, half4(as_type<uchar4>((wv >> 7u) & 0x01010101u)), d);
                    dot_r[r] += float((d.x + d.y) + (d.z + d.w));
                }
            }
            for (uint r = 0; r < 8u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const ulong g_off = ulong(row) * n_grp + g;
                acc[r] = fma(dot_r[r], float(scales[g_off]), fma(gsum, float(biases[g_off]), acc[r]));
            }
        }
        for (uint r = 0; r < 8u; ++r) {
            const float v = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) mf_topc_push(tv, ti, C, v, base + r);
        }
    }
    threadgroup float sh_v[16];
    threadgroup uint sh_i[16];
    mf_shortlist_epilogue(tv, ti, C, tid, tg_id, cand, sh_v, sh_i);
}

kernel void lm_head_shortlist_q2(device const float* x [[buffer(0)]],
                                 device const uint* weight [[buffer(1)]],
                                 device const bfloat* scales [[buffer(2)]],
                                 device const bfloat* biases [[buffer(3)]],
                                 device int* cand [[buffer(4)]],
                                 constant ShortlistParams& p [[buffer(5)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint tg_id [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint vocab = p.vocab;
    const uint C = p.cands;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u32 = p.in_dim >> 4;
    const device float4* x4 = (const device float4*)x;
    float tv[8];
    uint ti[8];
    for (uint j = 0; j < 8u; ++j) { tv[j] = -INFINITY; ti[j] = MF_AM_NONE; }
    const uint tg_row0 = tg_id * (p.passes * 16u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 2u + sg) * 8u;
        if (base >= vocab) break;
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const float4 a0 = x4[pk * 4u], a1 = x4[pk * 4u + 1u], a2 = x4[pk * 4u + 2u], a3 = x4[pk * 4u + 3u];
            const half4 t0 = half4(a0.x, a1.x, a2.x, a3.x);
            const half4 t1 = half4(a0.y, a1.y, a2.y, a3.y) * half(0.25h);
            const half4 t2 = half4(a0.z, a1.z, a2.z, a3.z) * half(0.0625h);
            const half4 t3 = half4(a0.w, a1.w, a2.w, a3.w) * half(0.015625h);
            const float4 xs4 = (a0 + a1) + (a2 + a3);
            const float xsum = (xs4.x + xs4.y) + (xs4.z + xs4.w);
            const uint g = pk >> 2;
            for (uint r = 0; r < 8u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                const ulong g_off = ulong(row) * n_grp + g;
                const uint wv = weight[ulong(row) * n_u32 + pk];
                half4 d = t0 * half4(as_type<uchar4>(wv & 0x03030303u));
                d = fma(t1, half4(as_type<uchar4>(wv & 0x0c0c0c0cu)), d);
                d = fma(t2, half4(as_type<uchar4>(wv & 0x30303030u)), d);
                d = fma(t3, half4(as_type<uchar4>(wv & 0xc0c0c0c0u)), d);
                acc[r] = fma(float((d.x + d.y) + (d.z + d.w)), float(scales[g_off]),
                             fma(xsum, float(biases[g_off]), acc[r]));
            }
        }
        for (uint r = 0; r < 8u; ++r) {
            const float v = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) mf_topc_push(tv, ti, C, v, base + r);
        }
    }
    threadgroup float sh_v[16];
    threadgroup uint sh_i[16];
    mf_shortlist_epilogue(tv, ti, C, tid, tg_id, cand, sh_v, sh_i);
}

// 4-bit screening: 64 threads / TG; each pass covers 8 rows (same math as lm_head_stage1_q4).
kernel void lm_head_shortlist_q4(device const float* x [[buffer(0)]],
                                 device const uint* weight [[buffer(1)]],
                                 device const bfloat* scales [[buffer(2)]],
                                 device const bfloat* biases [[buffer(3)]],
                                 device int* cand [[buffer(4)]],
                                 constant ShortlistParams& p [[buffer(5)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint tg_id [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint vocab = p.vocab;
    const uint C = p.cands;
    const uint n_grp = p.in_dim / 64u;
    const uint n_u32 = p.in_dim / 8u;
    const device float4* x4 = (const device float4*)x;
    float tv[8];
    uint ti[8];
    for (uint j = 0; j < 8u; ++j) { tv[j] = -INFINITY; ti[j] = MF_AM_NONE; }
    const uint tg_row0 = tg_id * (p.passes * 8u);
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint base = tg_row0 + (pass * 2u + sg) * 4u;
        if (base >= vocab) break;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const float4 a0 = x4[pk * 2u];
            const float4 a1 = x4[pk * 2u + 1u];
            const float4 s = a0 + a1;
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = pk >> 3;
            for (uint r = 0; r < 4u; ++r) {
                const uint row = min(base + r, vocab - 1u);
                float4 wl, wh;
                mf_q4_unpack(weight[row * n_u32 + pk], wl, wh);
                const uint g_off = row * n_grp + g;
                const float4 d = fma(a1, wh, a0 * wl);
                acc[r] = fma(float(scales[g_off]), (d.x + d.y) + (d.z + d.w), fma(float(biases[g_off]), xsum, acc[r]));
            }
        }
        for (uint r = 0; r < 4u; ++r) {
            const float v = simd_sum(acc[r]);
            if (lane == 0u && base + r < vocab) mf_topc_push(tv, ti, C, v, base + r);
        }
    }
    threadgroup float sh_v[16];
    threadgroup uint sh_i[16];
    mf_shortlist_epilogue(tv, ti, C, tid, tg_id, cand, sh_v, sh_i);
}

struct RescoreParams {
    uint in_dim;
    uint n_cand;
    uint per_tg;      // candidates per threadgroup (each SIMD group takes every other one)
    uint compute_prob;
    float inv_t;      // 1 / temperature when drafting for a sampled reply, 0 for greedy
    uint seed_lo, seed_hi, index;
};

// What a draft ranks tokens by. For a sampled reply that is logit / T plus the random number `Sampler.uniform` gives this
// token at this position, so the draft tends to pick what the sampler will.
inline float mf_draft_key(float logit, uint token, constant RescoreParams& p) {
    if (!(p.inv_t > 0.0f)) return logit;
    uint4 v = uint4(p.seed_lo, p.seed_hi, p.index, token) * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    const float u = clamp((float(v.x) + 0.5f) * 0x1p-32f, 0x1p-33f, 1.0f - 0x1p-24f);
    return logit * p.inv_t - log(-log(u));
}

// Exact official 8-bit logits for the shortlisted rows (per-row math identical to lm_head_stage1_q8:
// lane pk = lane + 32j, xsum/bias fma order, simd_sum), reduced to stage-1-style partials.
kernel void lm_head_rescore_q8(device const float* x [[buffer(0)]],
                               device const uint* weight [[buffer(1)]],
                               device const bfloat* scales [[buffer(2)]],
                               device const bfloat* biases [[buffer(3)]],
                               device const int* cand [[buffer(4)]],
                               device float* part_max [[buffer(5)]],
                               device int* part_idx [[buffer(6)]],
                               device float* part_sum [[buffer(7)]],
                               constant RescoreParams& p [[buffer(8)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tg_id [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint n_grp = p.in_dim / 64u;
    const uint n_u2 = p.in_dim / 8u;
    const device uchar4* wb = (const device uchar4*)weight;
    const device float4* x4 = (const device float4*)x;
    float best_v = -INFINITY;
    uint best_i = MF_AM_NONE;
    float online_sum = 0.0f;
    const uint c0 = tg_id * p.per_tg;
    for (uint j = sg; j < p.per_tg; j += 2u) {
        const uint ci = c0 + j;
        if (ci >= p.n_cand) break;
        const int row_s = cand[ci];
        if (row_s < 0) continue;
        const uint row = uint(row_s);
        float acc = 0.0f;
        for (uint pk = lane; pk < n_u2; pk += 32u) {
            const float4 a0 = x4[pk * 2u];
            const float4 a1 = x4[pk * 2u + 1u];
            const float4 s = a0 + a1;
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = pk >> 3;
            const uint woff = row * (n_u2 * 2u) + pk * 2u;
            const uint g_off = row * n_grp + g;
            float4 d = a0 * float4(wb[woff]);
            d = fma(a1, float4(wb[woff + 1u]), d);
            acc = fma(float(scales[g_off]), (d.x + d.y) + (d.z + d.w), fma(float(biases[g_off]), xsum, acc));
        }
        const float val = mf_draft_key(simd_sum(acc), row, p);
        if (lane == 0u) mf_am_push(best_v, best_i, online_sum, val, row, prob);
    }
    threadgroup float tg_max[2];
    threadgroup uint tg_idx[2];
    threadgroup float tg_sum[2];
    mf_lm_s1_m1_epilogue(best_v, best_i, online_sum, tid, tg_id, prob, part_max, part_idx, part_sum,
                         tg_max, tg_idx, tg_sum);
}

// Requantize an official 4-bit MLX affine lm_head (g=64) to a 2-bit draft-only screening shadow.
kernel void lm_head_requant_q4_lowbit(device const uint* src_w [[buffer(0)]],
                                      device const bfloat* src_s [[buffer(1)]],
                                      device const bfloat* src_b [[buffer(2)]],
                                      device uint* dst_w [[buffer(3)]],
                                      device bfloat* dst_s [[buffer(4)]],
                                      device bfloat* dst_b [[buffer(5)]],
                                      constant RequantParams& p [[buffer(6)]],
                                      uint gid [[thread_position_in_grid]]) {
    const uint n_grp = p.in_dim >> 6;
    if (gid >= p.rows * n_grp) return;
    const uint row = gid / n_grp;
    const uint g = gid % n_grp;
    const float s4 = float(src_s[gid]);
    const float b4 = float(src_b[gid]);
    const device uint* q = src_w + ulong(row) * (p.in_dim >> 3) + g * 8u;
    float w[64];
    float lo = INFINITY, hi = -INFINITY;
    for (uint k = 0; k < 8u; ++k) {
        const uint word = q[k];
        for (uint j = 0; j < 8u; ++j) {
            const float val = fma(float((word >> (j * 4u)) & 15u), s4, b4);
            w[k * 8u + j] = val;
            lo = min(lo, val);
            hi = max(hi, val);
        }
    }
    const uint bits = p.bits;
    const float qmax = float((1u << bits) - 1u);
    float sc = (hi - lo) / qmax;
    float bi = lo;
    if (sc <= 0.0f) sc = 1e-8f;
    float best_s = sc, best_b = bi, best_err = INFINITY;
    for (uint it = 0; it <= p.iters; ++it) {
        const float s_r = float(bfloat(sc));
        const float b_r = float(bfloat(bi));
        const float inv = s_r > 0.0f ? 1.0f / s_r : 0.0f;
        float n = 64.0f, sc_ = 0.0f, scc = 0.0f, sw = 0.0f, scw = 0.0f, err = 0.0f;
        for (uint i = 0; i < 64u; ++i) {
            const float c = clamp(rint((w[i] - b_r) * inv), 0.0f, qmax);
            const float d = w[i] - fma(c, s_r, b_r);
            err = fma(d, d, err);
            sc_ += c; scc = fma(c, c, scc); sw += w[i]; scw = fma(c, w[i], scw);
        }
        if (err < best_err) { best_err = err; best_s = s_r; best_b = b_r; }
        const float den = n * scc - sc_ * sc_;
        if (den <= 0.0f) break;
        sc = (n * scw - sc_ * sw) / den;
        bi = (sw - sc * sc_) / n;
        if (!(sc > 0.0f)) break;
    }
    dst_s[gid] = bfloat(best_s);
    dst_b[gid] = bfloat(best_b);
    const float inv = best_s > 0.0f ? 1.0f / best_s : 0.0f;
    const uint per_word = 32u / bits;
    const uint words = 64u / per_word;
    device uint* dw = dst_w + ulong(row) * (p.in_dim * bits / 32u) + g * words;
    for (uint k = 0; k < words; ++k) {
        uint word = 0;
        for (uint j = 0; j < per_word; ++j) {
            const uint c = uint(clamp(rint((w[k * per_word + j] - best_b) * inv), 0.0f, qmax));
            word |= c << (j * bits);
        }
        dw[k] = word;
    }
}

// Exact official 4-bit rescoring of shortlisted candidate rows -> stage-1 partials.
kernel void lm_head_rescore_q4(device const float* x [[buffer(0)]],
                               device const uint* weight [[buffer(1)]],
                               device const bfloat* scales [[buffer(2)]],
                               device const bfloat* biases [[buffer(3)]],
                               device const int* cand [[buffer(4)]],
                               device float* part_max [[buffer(5)]],
                               device int* part_idx [[buffer(6)]],
                               device float* part_sum [[buffer(7)]],
                               constant RescoreParams& p [[buffer(8)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tg_id [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool prob = p.compute_prob != 0u;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u32 = p.in_dim >> 3;
    const device float4* x4 = (const device float4*)x;
    float best_v = -INFINITY;
    uint best_i = MF_AM_NONE;
    float online_sum = 0.0f;
    const uint c0 = tg_id * p.per_tg;
    for (uint j = sg; j < p.per_tg; j += 2u) {
        const uint ci = c0 + j;
        if (ci >= p.n_cand) break;
        const int row_s = cand[ci];
        if (row_s < 0) continue;
        const uint row = uint(row_s);
        float acc = 0.0f;
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const MfX4 xt = mf_x4_prep(x4[pk * 2u], x4[pk * 2u + 1u]);
            const uint g = pk >> 3;
            const ulong goff = ulong(row) * n_grp + g;
            acc = fma(float(scales[goff]), mf_dot4_fast(weight[ulong(row) * n_u32 + pk], xt),
                      fma(float(biases[goff]), xt.xsum, acc));
        }
        const float val = mf_draft_key(simd_sum(acc), row, p);
        if (lane == 0u) mf_am_push(best_v, best_i, online_sum, val, row, prob);
    }
    threadgroup float tg_max[2];
    threadgroup uint tg_idx[2];
    threadgroup float tg_sum[2];
    mf_lm_s1_m1_epilogue(best_v, best_i, online_sum, tid, tg_id, prob, part_max, part_idx, part_sum,
                         tg_max, tg_idx, tg_sum);
}

// Exact official 4-bit rescoring emitting top-2 distinct candidates per TG (for 2-branch Eagle-2 tree MTP step-1!).
kernel void lm_head_rescore_q4_top2(device const float* x [[buffer(0)]],
                                    device const uint* weight [[buffer(1)]],
                                    device const bfloat* scales [[buffer(2)]],
                                    device const bfloat* biases [[buffer(3)]],
                                    device const int* cand [[buffer(4)]],
                                    device float* part_max [[buffer(5)]],
                                    device int* part_idx [[buffer(6)]],
                                    constant RescoreParams& p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint tg_id [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u32 = p.in_dim >> 3;
    const device float4* x4 = (const device float4*)x;
    float v0 = -INFINITY, v1 = -INFINITY;
    uint i0 = MF_AM_NONE, i1 = MF_AM_NONE;
    const uint c0 = tg_id * p.per_tg;
    for (uint j = sg; j < p.per_tg; j += 2u) {
        const uint ci = c0 + j;
        if (ci >= p.n_cand) break;
        const int row_s = cand[ci];
        if (row_s < 0) continue;
        const uint row = uint(row_s);
        float acc = 0.0f;
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const MfX4 xt = mf_x4_prep(x4[pk * 2u], x4[pk * 2u + 1u]);
            const uint g = pk >> 3;
            const ulong goff = ulong(row) * n_grp + g;
            acc = fma(float(scales[goff]), mf_dot4_fast(weight[ulong(row) * n_u32 + pk], xt),
                      fma(float(biases[goff]), xt.xsum, acc));
        }
        const float val = mf_draft_key(simd_sum(acc), row, p);
        if (lane == 0u) {
            if (row == i0) { if (val > v0) v0 = val; }
            else if (val > v0 || (val == v0 && row < i0)) { v1 = v0; i1 = i0; v0 = val; i0 = row; }
            else if (row != i1 && (val > v1 || (val == v1 && row < i1))) { v1 = val; i1 = row; }
        }
    }
    threadgroup float sv0[2], sv1[2];
    threadgroup uint si0[2], si1[2];
    if (lane == 0u) { sv0[sg] = v0; si0[sg] = i0; sv1[sg] = v1; si1[sg] = i1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv0 = sv0[0], fv1 = sv1[0];
        uint fi0 = si0[0], fi1 = si1[0];
        const float av[2] = { sv0[1], sv1[1] };
        const uint ai[2] = { si0[1], si1[1] };
        for (uint k = 0; k < 2u; ++k) {
            const uint r = ai[k]; const float v = av[k];
            if (r == MF_AM_NONE) continue;
            if (r == fi0) { if (v > fv0) fv0 = v; }
            else if (v > fv0 || (v == fv0 && r < fi0)) { fv1 = fv0; fi1 = fi0; fv0 = v; fi0 = r; }
            else if (r != fi1 && (v > fv1 || (v == fv1 && r < fi1))) { fv1 = v; fi1 = r; }
        }
        part_max[tg_id * 2u + 0u] = fv0; part_idx[tg_id * 2u + 0u] = int(fi0);
        part_max[tg_id * 2u + 1u] = fv1; part_idx[tg_id * 2u + 1u] = int(fi1);
    }
}

// Exact official 8-bit rescoring emitting top-2 distinct candidates per TG (for 2-branch Eagle-2 tree MTP step-1!).
kernel void lm_head_rescore_q8_top2(device const float* x [[buffer(0)]],
                                    device const uint* weight [[buffer(1)]],
                                    device const bfloat* scales [[buffer(2)]],
                                    device const bfloat* biases [[buffer(3)]],
                                    device const int* cand [[buffer(4)]],
                                    device float* part_max [[buffer(5)]],
                                    device int* part_idx [[buffer(6)]],
                                    constant RescoreParams& p [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint tg_id [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u2 = p.in_dim >> 3;
    const device uchar4* wb = (const device uchar4*)weight;
    const device float4* x4 = (const device float4*)x;
    float v0 = -INFINITY, v1 = -INFINITY;
    uint i0 = MF_AM_NONE, i1 = MF_AM_NONE;
    const uint c0 = tg_id * p.per_tg;
    for (uint j = sg; j < p.per_tg; j += 2u) {
        const uint ci = c0 + j;
        if (ci >= p.n_cand) break;
        const int row_s = cand[ci];
        if (row_s < 0) continue;
        const uint row = uint(row_s);
        float acc = 0.0f;
        for (uint pk = lane; pk < n_u2; pk += 32u) {
            const float4 a0 = x4[pk * 2u];
            const float4 a1 = x4[pk * 2u + 1u];
            const float4 s = a0 + a1;
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = pk >> 3;
            const ulong woff = ulong(row) * (n_u2 * 2u) + pk * 2u;
            const ulong g_off = ulong(row) * n_grp + g;
            float4 d = a0 * float4(wb[woff]);
            d = fma(a1, float4(wb[woff + 1u]), d);
            acc = fma(float(scales[g_off]), (d.x + d.y) + (d.z + d.w), fma(float(biases[g_off]), xsum, acc));
        }
        const float val = mf_draft_key(simd_sum(acc), row, p);
        if (lane == 0u) {
            if (row == i0) { if (val > v0) v0 = val; }
            else if (val > v0 || (val == v0 && row < i0)) { v1 = v0; i1 = i0; v0 = val; i0 = row; }
            else if (row != i1 && (val > v1 || (val == v1 && row < i1))) { v1 = val; i1 = row; }
        }
    }
    threadgroup float sv0[2], sv1[2];
    threadgroup uint si0[2], si1[2];
    if (lane == 0u) { sv0[sg] = v0; si0[sg] = i0; sv1[sg] = v1; si1[sg] = i1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv0 = sv0[0], fv1 = sv1[0];
        uint fi0 = si0[0], fi1 = si1[0];
        const float av[2] = { sv0[1], sv1[1] };
        const uint ai[2] = { si0[1], si1[1] };
        for (uint k = 0; k < 2u; ++k) {
            const uint r = ai[k]; const float v = av[k];
            if (r == MF_AM_NONE) continue;
            if (r == fi0) { if (v > fv0) fv0 = v; }
            else if (v > fv0 || (v == fv0 && r < fi0)) { fv1 = fv0; fi1 = fi0; fv0 = v; fi0 = r; }
            else if (r != fi1 && (v > fv1 || (v == fv1 && r < fi1))) { fv1 = v; fi1 = r; }
        }
        part_max[tg_id * 2u + 0u] = fv0; part_idx[tg_id * 2u + 0u] = int(fi0);
        part_max[tg_id * 2u + 1u] = fv1; part_idx[tg_id * 2u + 1u] = int(fi1);
    }
}

struct ShortlistSGParams {
    uint in_dim;
    uint vocab;
    uint rows;         // 1..8
    uint passes;       // 16 vocab rows per pass (e.g. 8 -> 128 rows/TG)
    uint cand_stride;  // output stride per batch row in `cand`
};

// Multi-row (M = 1..8) AMX 2-bit lm_head shortlister: emits top-2 candidates per TG per row (~1.1 ms for V=65536!).
kernel void lm_head_shortlist_q2_sg(device const float* x [[buffer(0)]],
                                    device const uint* weight [[buffer(1)]],
                                    device const bfloat* scales [[buffer(2)]],
                                    device const bfloat* biases [[buffer(3)]],
                                    device int* cand [[buffer(4)]],
                                    constant ShortlistSGParams& p [[buffer(5)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint tg_id [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));
    const uint n_grp = p.in_dim >> 6;
    const uint row_u32 = p.in_dim >> 4;
    const bool x_ok[2] = { fn < p.rows, (fn + 1u) < p.rows };

    float v0[2] = { -INFINITY, -INFINITY }, v1[2] = { -INFINITY, -INFINITY };
    int i0[2] = { -1, -1 }, i1[2] = { -1, -1 };
    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u];

    const uint base_tg = tg_id * p.passes * 16u;
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint y_col = base_tg + pass * 16u;
        if (y_col >= p.vocab) break;
        const uint rn[2] = { y_col + fm, y_col + 8u + fm };
        const bool w_ok[2] = { rn[0] < p.vocab, rn[1] < p.vocab };

        simdgroup_matrix<float, 8, 8> C[TN];
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            half4 xs[2][4];
            for (uint j = 0; j < 2u; ++j) {
                if (x_ok[j] && k_x_ok) {
                    const device float4* xp = (const device float4*)(x + ulong(fn + j) * p.in_dim + k + 16u * fm);
                    xs[j][0] = half4(xp[0]); xs[j][1] = half4(xp[1]); xs[j][2] = half4(xp[2]); xs[j][3] = half4(xp[3]);
                } else {
                    xs[j][0] = half4(0.0h); xs[j][1] = half4(0.0h); xs[j][2] = half4(0.0h); xs[j][3] = half4(0.0h);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 4;
            const uint g_idx = k_w >> 6;
            uint wlo[TN], whi[TN];
            half sc[TN], bs[TN];
            for (uint t = 0; t < TN; ++t) {
                if (w_ok[t] && k_w_ok) {
                    const device uint* wp = weight + ulong(rn[t]) * row_u32 + w_off;
                    wlo[t] = wp[0]; whi[t] = wp[1];
                    const ulong si = ulong(rn[t]) * n_grp + g_idx;
                    sc[t] = half(scales[si]); bs[t] = half(biases[si]);
                } else {
                    wlo[t] = 0u; whi[t] = 0u;
                    sc[t] = half(0.0h); bs[t] = half(0.0h);
                }
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                const half4 x0v = xs[0][g], x1v = xs[1][g];
                const half2 bv[4] = { half2(x0v.x, x1v.x), half2(x0v.y, x1v.y), half2(x0v.z, x1v.z), half2(x0v.w, x1v.w) };
                const uint q0 = ((wlo[0] >> (8u * g)) & 0xffu) | (((whi[0] >> (8u * g)) & 0xffu) << 16);
                const uint q1 = ((wlo[1] >> (8u * g)) & 0xffu) | (((whi[1] >> (8u * g)) & 0xffu) << 16);
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) {
                    const half2 v0h = as_type<half2>(((q0 >> (2u * i)) & 0x00030003u) | 0x64006400u) - half2(1024.0h);
                    const half2 v1h = as_type<half2>(((q1 >> (2u * i)) & 0x00030003u) | 0x64006400u) - half2(1024.0h);
                    mf_mma_h_f32(C[0], fma(v0h, sc[0], bs[0]), bv[i]);
                    mf_mma_h_f32(C[1], fma(v1h, sc[1], bs[1]), bv[i]);
                }
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            for (uint j = 0; j < 2u; ++j) {
                if (x_ok[j]) {
                    for (uint t = 0; t < TN; ++t) {
                        if (w_ok[t]) {
                            const float val = C[t].thread_elements()[j];
                            const int idx = int(rn[t]);
                            if (val > v0[j]) { v1[j] = v0[j]; i1[j] = i0[j]; v0[j] = val; i0[j] = idx; }
                            else if (val > v1[j]) { v1[j] = val; i1[j] = idx; }
                        }
                    }
                }
            }
        }
        if (pass + 1u < p.passes) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        threadgroup float sh_v[8][16];
        threadgroup int sh_i[8][16];
        for (uint j = 0; j < 2u; ++j) {
            sh_v[fn + j][fm * 2u + 0u] = v0[j]; sh_i[fn + j][fm * 2u + 0u] = i0[j];
            sh_v[fn + j][fm * 2u + 1u] = v1[j]; sh_i[fn + j][fm * 2u + 1u] = i1[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < p.rows) {
            float b0 = -INFINITY, b1 = -INFINITY;
            int id0 = -1, id1 = -1;
            for (uint r = 0; r < 16u; ++r) {
                const float val = sh_v[lane][r];
                const int idx = sh_i[lane][r];
                if (idx < 0) continue;
                if (val > b0) { b1 = b0; id1 = id0; b0 = val; id0 = idx; }
                else if (val > b1) { b1 = val; id1 = idx; }
            }
            cand[lane * p.cand_stride + tg_id * 2u + 0u] = id0;
            cand[lane * p.cand_stride + tg_id * 2u + 1u] = id1;
        }
    }
}

// Multi-row (M = 1..8) AMX 1-bit lm_head shortlister: scans ALL 262,144 vocab rows in ~1.5 ms (277 MB, 0 banned tokens!)
// and emits top-2 candidates per TG per row for exact official 4-bit rescoring.
kernel void lm_head_shortlist_q1_sg(device const float* x [[buffer(0)]],
                                    device const uint* weight [[buffer(1)]],
                                    device const bfloat* scales [[buffer(2)]],
                                    device const bfloat* biases [[buffer(3)]],
                                    device int* cand [[buffer(4)]],
                                    constant ShortlistSGParams& p [[buffer(5)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint tg_id [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));
    const uint n_grp = p.in_dim >> 6;
    const uint row_u32 = p.in_dim >> 5;
    const bool x_ok[2] = { fn < p.rows, (fn + 1u) < p.rows };

    float v0[2] = { -INFINITY, -INFINITY }, v1[2] = { -INFINITY, -INFINITY };
    int i0[2] = { -1, -1 }, i1[2] = { -1, -1 };
    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u];

    const uint base_tg = tg_id * p.passes * 16u;
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint y_col = base_tg + pass * 16u;
        if (y_col >= p.vocab) break;
        const uint rn[2] = { y_col + fm, y_col + 8u + fm };
        const bool w_ok[2] = { rn[0] < p.vocab, rn[1] < p.vocab };

        simdgroup_matrix<float, 8, 8> C[TN];
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            half4 xs[2][4];
            for (uint j = 0; j < 2u; ++j) {
                if (x_ok[j] && k_x_ok) {
                    const device float4* xp = (const device float4*)(x + ulong(fn + j) * p.in_dim + k + 16u * fm);
                    xs[j][0] = half4(xp[0]); xs[j][1] = half4(xp[1]); xs[j][2] = half4(xp[2]); xs[j][3] = half4(xp[3]);
                } else {
                    xs[j][0] = half4(0.0h); xs[j][1] = half4(0.0h); xs[j][2] = half4(0.0h); xs[j][3] = half4(0.0h);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 5;
            const uint g_idx = k_w >> 6;
            uint w[TN];
            half sc[TN], bs[TN];
            for (uint t = 0; t < TN; ++t) {
                if (w_ok[t] && k_w_ok) {
                    w[t] = weight[ulong(rn[t]) * row_u32 + w_off];
                    const ulong si = ulong(rn[t]) * n_grp + g_idx;
                    sc[t] = half(scales[si]); bs[t] = half(biases[si]);
                } else {
                    w[t] = 0u;
                    sc[t] = half(0.0h); bs[t] = half(0.0h);
                }
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                const half4 x0v = xs[0][g], x1v = xs[1][g];
                const half2 bv[4] = { half2(x0v.x, x1v.x), half2(x0v.y, x1v.y), half2(x0v.z, x1v.z), half2(x0v.w, x1v.w) };
                const uint q0 = ((w[0] >> (4u * g)) & 0xfu) | (((w[0] >> (16u + 4u * g)) & 0xfu) << 16);
                const uint q1 = ((w[1] >> (4u * g)) & 0xfu) | (((w[1] >> (16u + 4u * g)) & 0xfu) << 16);
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) {
                    const half2 v0h = as_type<half2>(((q0 >> i) & 0x00010001u) | 0x64006400u) - half2(1024.0h);
                    const half2 v1h = as_type<half2>(((q1 >> i) & 0x00010001u) | 0x64006400u) - half2(1024.0h);
                    mf_mma_h_f32(C[0], fma(v0h, sc[0], bs[0]), bv[i]);
                    mf_mma_h_f32(C[1], fma(v1h, sc[1], bs[1]), bv[i]);
                }
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            for (uint j = 0; j < 2u; ++j) {
                if (x_ok[j]) {
                    for (uint t = 0; t < TN; ++t) {
                        if (w_ok[t]) {
                            const float val = C[t].thread_elements()[j];
                            const int idx = int(rn[t]);
                            if (val > v0[j]) { v1[j] = v0[j]; i1[j] = i0[j]; v0[j] = val; i0[j] = idx; }
                            else if (val > v1[j]) { v1[j] = val; i1[j] = idx; }
                        }
                    }
                }
            }
        }
        if (pass + 1u < p.passes) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        threadgroup float sh_v[8][16];
        threadgroup int sh_i[8][16];
        for (uint j = 0; j < 2u; ++j) {
            sh_v[fn + j][fm * 2u + 0u] = v0[j]; sh_i[fn + j][fm * 2u + 0u] = i0[j];
            sh_v[fn + j][fm * 2u + 1u] = v1[j]; sh_i[fn + j][fm * 2u + 1u] = i1[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < p.rows) {
            float b0 = -INFINITY, b1 = -INFINITY;
            int id0 = -1, id1 = -1;
            for (uint r = 0; r < 16u; ++r) {
                const float val = sh_v[lane][r];
                const int idx = sh_i[lane][r];
                if (idx < 0) continue;
                if (val > b0) { b1 = b0; id1 = id0; b0 = val; id0 = idx; }
                else if (val > b1) { b1 = val; id1 = idx; }
            }
            cand[lane * p.cand_stride + tg_id * 2u + 0u] = id0;
            cand[lane * p.cand_stride + tg_id * 2u + 1u] = id1;
        }
    }
}

struct SelectGroupsParams {
    uint in_dim;
    uint rows;
    uint n_sub;   // even number of selected g=64 groups (e.g. 24 or 32)
};

// Selects the top `n_sub` highest-energy g=64 groups of x weighted by `col_energy[g]` in ~3 us (1 TG, zero CPU sync!).
// Grid: threadgroups (1, 1, 1), threads (128, 1, 1).
kernel void select_top_groups_64(device const float* x [[buffer(0)]],
                                 device const float* col_energy [[buffer(1)]],
                                 device uint* out_groups [[buffer(2)]],
                                 constant SelectGroupsParams& p [[buffer(3)]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const uint n_grp = p.in_dim >> 6;
    threadgroup float scores[128];
    threadgroup uint ids[128];
    float sc = -1.0f;
    if (tid < n_grp) {
        float e = 0.0f;
        for (uint r = 0; r < p.rows; ++r) {
            const device float4* x4 = (const device float4*)(x + ulong(r) * p.in_dim + tid * 64u);
            for (uint j = 0; j < 16u; ++j) {
                const float4 v = x4[j];
                e += dot(v, v);
            }
        }
        sc = e * col_energy[tid];
    }
    scores[tid] = sc;
    ids[tid] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Single-thread selection of top `n_sub` out of <=128 groups (88 * 24 = 2112 compares = < 2 us!)
    if (tid == 0u) {
        const uint k = min(p.n_sub, n_grp);
        for (uint i = 0; i < k; ++i) {
            uint best = i;
            float bv = scores[i];
            for (uint j = i + 1u; j < n_grp; ++j) {
                if (scores[j] > bv) { bv = scores[j]; best = j; }
            }
            if (best != i) {
                const float ts = scores[i]; scores[i] = scores[best]; scores[best] = ts;
                const uint ti = ids[i]; ids[i] = ids[best]; ids[best] = ti;
            }
            out_groups[i] = ids[i];
        }
    }
}

struct ShortlistSubKParams {
    uint in_dim;
    uint vocab;
    uint rows;         // 1..8
    uint passes;       // 16 vocab rows per pass (e.g. 16 -> 256 rows/TG -> 2048 cands for 262K)
    uint cand_stride;
    uint n_pairs;      // number of g=64 group pairs (= n_sub / 2, e.g. 12 for 24 groups)
};

// Multi-row (M = 1..8) AMX 4-bit Sub-K lm_head shortlister (WK=4, 16 rows/pass, coalesced across 4 SGs -> 2.38 ms for 24/88!).
// Uses ZERO extra weight memory (reads official 4-bit lm_head!), scans ALL 262,144 tokens over only the top `2*n_pairs`
// energy-weighted g=64 groups, emitting top-2 candidates per TG per row for exact official 4-bit rescoring.
kernel void lm_head_shortlist_q4_subk_sg(device const float* x [[buffer(0)]],
                                         device const uint* weight [[buffer(1)]],
                                         device const bfloat* scales [[buffer(2)]],
                                         device const bfloat* biases [[buffer(3)]],
                                         device const uint* group_ids [[buffer(4)]],
                                         device int* cand [[buffer(5)]],
                                         constant ShortlistSubKParams& p [[buffer(6)]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint tg_id [[threadgroup_position_in_grid]]) {
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));
    const uint n_grp = p.in_dim >> 6;
    const uint row_u32 = p.in_dim >> 3;
    const bool x_ok[2] = { fn < p.rows, (fn + 1u) < p.rows };

    float v0[2] = { -INFINITY, -INFINITY }, v1[2] = { -INFINITY, -INFINITY };
    int i0[2] = { -1, -1 }, i1[2] = { -1, -1 };
    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u];

    const uint base_tg = tg_id * p.passes * 16u;
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint y_col = base_tg + pass * 16u;
        if (y_col >= p.vocab) break;
        const uint rn[2] = { y_col + fm, y_col + 8u + fm };
        const bool w_ok[2] = { rn[0] < p.vocab, rn[1] < p.vocab };

        simdgroup_matrix<float, 8, 8> C[TN];
        C[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint pair = sg; pair < p.n_pairs; pair += WK) {
            const uint g0 = group_ids[pair * 2u + 0u];
            const uint g1 = group_ids[pair * 2u + 1u];
            const uint gx = (fm < 4u) ? g0 : g1;
            const uint kx = gx * 64u + 16u * (fm & 3u);
            half4 xs[2][4];
            for (uint j = 0; j < 2u; ++j) {
                if (x_ok[j]) {
                    const device float4* xp = (const device float4*)(x + ulong(fn + j) * p.in_dim + kx);
                    xs[j][0] = half4(xp[0]); xs[j][1] = half4(xp[1]); xs[j][2] = half4(xp[2]); xs[j][3] = half4(xp[3]);
                } else {
                    xs[j][0] = half4(0.0h); xs[j][1] = half4(0.0h); xs[j][2] = half4(0.0h); xs[j][3] = half4(0.0h);
                }
            }
            const uint gw = (fn < 4u) ? g0 : g1;
            const uint kw = gw * 64u + 16u * (fn & 3u);
            const uint w_off = kw >> 3;
            uint ws[TN][4];
            half sc[TN], bs[TN];
            for (uint t = 0; t < TN; ++t) {
                if (w_ok[t]) {
                    const device uint* wp = weight + ulong(rn[t]) * row_u32 + w_off;
                    ws[t][0] = wp[0]; ws[t][1] = wp[1]; ws[t][2] = wp[2]; ws[t][3] = wp[3];
                    const ulong si = ulong(rn[t]) * n_grp + gw;
                    sc[t] = half(scales[si]); bs[t] = half(biases[si]);
                } else {
                    ws[t][0] = 0u; ws[t][1] = 0u; ws[t][2] = 0u; ws[t][3] = 0u;
                    sc[t] = half(0.0h); bs[t] = half(0.0h);
                }
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                const half4 x0v = xs[0][g], x1v = xs[1][g];
                const half2 bv0 = half2(x0v.x, x1v.x), bv1 = half2(x0v.y, x1v.y),
                            bv2 = half2(x0v.z, x1v.z), bv3 = half2(x0v.w, x1v.w);
                const uint lo0 = ws[0][g >> 1], hi0 = ws[0][2u + (g >> 1)];
                const uint lo1 = ws[1][g >> 1], hi1 = ws[1][2u + (g >> 1)];
                const uint q0 = ((g & 1u) == 0u) ? ((lo0 & 0xffffu) | (hi0 << 16)) : ((lo0 >> 16) | (hi0 & 0xffff0000u));
                const uint q1 = ((g & 1u) == 0u) ? ((lo1 & 0xffffu) | (hi1 << 16)) : ((lo1 >> 16) | (hi1 & 0xffff0000u));
                mf_mma_h_f32(C[0], fma(as_type<half2>((q0 & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[0], bs[0]), bv0);
                mf_mma_h_f32(C[1], fma(as_type<half2>((q1 & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[1], bs[1]), bv0);
                mf_mma_h_f32(C[0], fma(as_type<half2>(((q0 >> 4u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[0], bs[0]), bv1);
                mf_mma_h_f32(C[1], fma(as_type<half2>(((q1 >> 4u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[1], bs[1]), bv1);
                mf_mma_h_f32(C[0], fma(as_type<half2>(((q0 >> 8u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[0], bs[0]), bv2);
                mf_mma_h_f32(C[1], fma(as_type<half2>(((q1 >> 8u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[1], bs[1]), bv2);
                mf_mma_h_f32(C[0], fma(as_type<half2>(((q0 >> 12u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[0], bs[0]), bv3);
                mf_mma_h_f32(C[1], fma(as_type<half2>(((q1 >> 12u) & 0x000f000fu) | 0x64006400u) - half2(1024.0h), sc[1], bs[1]), bv3);
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            for (uint j = 0; j < 2u; ++j) {
                if (x_ok[j]) {
                    for (uint t = 0; t < TN; ++t) {
                        if (w_ok[t]) {
                            const float val = C[t].thread_elements()[j];
                            const int idx = int(rn[t]);
                            if (val > v0[j]) { v1[j] = v0[j]; i1[j] = i0[j]; v0[j] = val; i0[j] = idx; }
                            else if (val > v1[j]) { v1[j] = val; i1[j] = idx; }
                        }
                    }
                }
            }
        }
        if (pass + 1u < p.passes) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        threadgroup float sh_v[8][16];
        threadgroup int sh_i[8][16];
        for (uint j = 0; j < 2u; ++j) {
            sh_v[fn + j][fm * 2u + 0u] = v0[j]; sh_i[fn + j][fm * 2u + 0u] = i0[j];
            sh_v[fn + j][fm * 2u + 1u] = v1[j]; sh_i[fn + j][fm * 2u + 1u] = i1[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < p.rows) {
            float b0 = -INFINITY, b1 = -INFINITY;
            int id0 = -1, id1 = -1;
            for (uint r = 0; r < 16u; ++r) {
                const float val = sh_v[lane][r];
                const int idx = sh_i[lane][r];
                if (idx < 0) continue;
                if (val > b0) { b1 = b0; id1 = id0; b0 = val; id0 = idx; }
                else if (val > b1) { b1 = val; id1 = idx; }
            }
            cand[lane * p.cand_stride + tg_id * 2u + 0u] = id0;
            cand[lane * p.cand_stride + tg_id * 2u + 1u] = id1;
        }
    }
}

struct RescoreMultiParams {
    uint in_dim;
    uint n_cand;
    uint n_extra;
    uint cand_stride;
    uint per_tg;
    uint n_tg;
};

// Multi-row exact official 4-bit rescoring of shortlisted + shared extra high-ID candidates -> stage-2 reduce.
// Grid: threadgroups (n_tg, rows, 1), threads (64, 1, 1).
kernel void lm_head_rescore_q4_multi(device const float* x [[buffer(0)]],
                                     device const uint* weight [[buffer(1)]],
                                     device const bfloat* scales [[buffer(2)]],
                                     device const bfloat* biases [[buffer(3)]],
                                     device const int* cand [[buffer(4)]],
                                     device const int* extra_cand [[buffer(5)]],
                                     device float* part_max [[buffer(6)]],
                                     device int* part_idx [[buffer(7)]],
                                     device float* part_sum [[buffer(8)]],
                                     constant RescoreMultiParams& p [[buffer(9)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint m = tgp.y;
    const uint tg_id = tgp.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u32 = p.in_dim >> 3;
    const device float4* x4 = (const device float4*)(x + ulong(m) * p.in_dim);
    const uint total = p.n_cand + p.n_extra;
    float best_v = -INFINITY;
    uint best_i = MF_AM_NONE;
    const uint c0 = tg_id * p.per_tg;
    for (uint j = sg; j < p.per_tg; j += 2u) {
        const uint ci = c0 + j;
        if (ci >= total) break;
        const int row_s = (ci < p.n_cand) ? cand[m * p.cand_stride + ci] : extra_cand[ci - p.n_cand];
        if (row_s < 0) continue;
        const uint row = uint(row_s);
        float acc = 0.0f;
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const MfX4 xt = mf_x4_prep(x4[pk * 2u], x4[pk * 2u + 1u]);
            const uint g = pk >> 3;
            const ulong goff = ulong(row) * n_grp + g;
            acc = fma(float(scales[goff]), mf_dot4_fast(weight[ulong(row) * n_u32 + pk], xt),
                      fma(float(biases[goff]), xt.xsum, acc));
        }
        const float val = simd_sum(acc);
        if (lane == 0u && (val > best_v || (val == best_v && row < best_i))) { best_v = val; best_i = row; }
    }
    threadgroup float tg_max[2];
    threadgroup uint tg_idx[2];
    if (lane == 0u) { tg_max[sg] = best_v; tg_idx[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = tg_max[0]; uint bi = tg_idx[0];
        if (tg_max[1] > bm || (tg_max[1] == bm && tg_idx[1] < bi)) { bm = tg_max[1]; bi = tg_idx[1]; }
        const uint out_off = m * p.n_tg + tg_id;
        part_max[out_off] = bm;
        part_idx[out_off] = int(bi);
        part_sum[out_off] = 0.0f;
    }
}

struct ScoreTokensParams {
    uint in_dim;
    uint rows;
};

// Exact official 4-bit logit evaluation for specific target token IDs (1 per verify row; ~0.005 ms for 3..7 tokens!).
// Grid: threadgroups (rows, 1, 1), threads (32, 1, 1).
kernel void lm_head_score_tokens_q4(device const float* x [[buffer(0)]],
                                    device const uint* weight [[buffer(1)]],
                                    device const bfloat* scales [[buffer(2)]],
                                    device const bfloat* biases [[buffer(3)]],
                                    device const int* token_ids [[buffer(4)]],
                                    device float* out_logits [[buffer(5)]],
                                    constant ScoreTokensParams& p [[buffer(6)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint m [[threadgroup_position_in_grid]]) {
    if (m >= p.rows) return;
    const int tok_s = token_ids[m];
    if (tok_s < 0) { if (lane == 0u) out_logits[m] = -INFINITY; return; }
    const uint row = uint(tok_s);
    const uint n_grp = p.in_dim >> 6;
    const uint n_u32 = p.in_dim >> 3;
    const device float4* x4 = (const device float4*)(x + ulong(m) * p.in_dim);
    float acc = 0.0f;
    for (uint pk = lane; pk < n_u32; pk += 32u) {
        const MfX4 xt = mf_x4_prep(x4[pk * 2u], x4[pk * 2u + 1u]);
        const uint g = pk >> 3;
        const ulong goff = ulong(row) * n_grp + g;
        acc = fma(float(scales[goff]), mf_dot4_fast(weight[ulong(row) * n_u32 + pk], xt),
                  fma(float(biases[goff]), xt.xsum, acc));
    }
    const float val = simd_sum(acc);
    if (lane == 0u) out_logits[m] = val;
}

// ---------------------------------------------------------------------------------------------
// 11. Metal 3 non-NAX (M1-M4) prefill & MXFP4 fast kernels
//     Parts of 11a to 11d are adapted from oMLX (https://github.com/jundot/omlx, PR #6729),
//     Copyright 2025 oMLX contributors, licensed under the Apache License, Version 2.0. Modified for Chatporteur. See NOTICE.
//     All FP32 simdgroup_matrix<float, 8, 8> accumulation — zero BF16 truncation, exact parity.
// ---------------------------------------------------------------------------------------------

// ---- 11a. Tiled Metal 3 simdgroup_matrix DSA Indexer (any H, D=128, BM=32, BN=32).
//      Stages K tile [128, 32] transposed once in bank-conflict-free TG memory (20.48 KB < 32 KB),
//      reuses across all H heads (4 for Nano, 8 for Flash) and 32 queries, fuses ReLU * w * w_scale
//      and causal mask, and skips strictly above-diagonal tiles early.
//      Grid: threadgroups ((kv_len + 31) / 32, (q_len + 31) / 32, 1), threads (128, 1, 1).
kernel void indexer_scores_tiled(device const float* q [[buffer(0)]],
                                 device const float* kc [[buffer(1)]],
                                 device const float* w [[buffer(2)]],
                                 device float* out [[buffer(3)]],
                                 constant IndexerParams& p [[buffer(4)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr int D = 128;
    const int H = int(p.n_heads);
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int WN = 2;
    constexpr int NT = 128;
    constexpr int TM_STRIDE = 16;
    constexpr int TN_STRIDE = 16;
    constexpr int kTileRows = 2;
    constexpr int kTileCols = 2;
    constexpr int kSubTiles = 4;
    constexpr int BT_STRIDE = 40;  // BN + 8 eliminates 32-bank conflicts (20.48 KB)

    const int M = int(p.q_len);
    const int N = int(p.kv_len);
    const int q_offset = N - M;

    const int c_col = int(tgp.x) * BN;
    const int c_row = int(tgp.y) * BM;
    if (c_row >= M || c_col >= N) return;

    // Uniform fast-path: entire BM x BN block is strictly above the causal diagonal.
    const int max_q_pos = q_offset + min(c_row + BM - 1, M - 1);
    if (c_col > max_q_pos) {
        for (int idx = int(tid); idx < BM * BN; idx += NT) {
            const int r = c_row + idx / BN;
            const int c = c_col + idx % BN;
            if (r < M && c < N) out[ulong(r) * ulong(N) + ulong(c)] = -INFINITY;
        }
        return;
    }

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(lane) & 1) << 1);
    const int sm = 8 * int(sg / WN) + int(fm);
    const int sn = 8 * int(sg % WN) + int(fn);

    // Stage K[c_col..c_col+BN-1, 0..127] transposed as [D, BT_STRIDE] once.
    threadgroup float buf_bt[D * BT_STRIDE];
    for (int c = int(tid); c < BN * (D / 4); c += NT) {
        const int n = c >> 5;            // 0..31
        const int k4 = (c & 31) * 4;     // 0, 4, ..., 124
        const int ns = min(c_col + n, N - 1);
        const float4 kv = *(const device float4*)(kc + ulong(ns) * p.kv_stride + uint(k4));
        buf_bt[(k4 + 0) * BT_STRIDE + n] = kv.x;
        buf_bt[(k4 + 1) * BT_STRIDE + n] = kv.y;
        buf_bt[(k4 + 2) * BT_STRIDE + n] = kv.z;
        buf_bt[(k4 + 3) * BT_STRIDE + n] = kv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float accum[kSubTiles * 2];
    for (int i = 0; i < kSubTiles * 2; ++i) accum[i] = 0.0f;

    simdgroup_matrix<float, 8, 8> c_tiles[kSubTiles];

    for (int h = 0; h < H; ++h) {
        for (int kk = 0; kk < D / 8; ++kk) {
            const int kidx = kk * 8 + int(fn);
            simdgroup_matrix<float, 8, 8> a_frags[kTileRows];
            for (int ti = 0; ti < kTileRows; ++ti) {
                const int ar = min(c_row + sm + ti * TM_STRIDE, M - 1);
                const device float* ap = q + ulong(ar) * p.q_stride + uint(h * D + kidx);
                a_frags[ti].thread_elements()[0] = ap[0];
                a_frags[ti].thread_elements()[1] = ap[1];
            }

            simdgroup_matrix<float, 8, 8> b_frags[kTileCols];
            const threadgroup float* brow = buf_bt + (kk * 8 + int(fm)) * BT_STRIDE;
            for (int tj = 0; tj < kTileCols; ++tj) {
                const int b_col = sn + tj * TN_STRIDE;
                b_frags[tj].thread_elements()[0] = brow[b_col];
                b_frags[tj].thread_elements()[1] = brow[b_col + 1];
            }

            if (kk == 0) {
                for (int ti = 0; ti < kTileRows; ++ti)
                    for (int tj = 0; tj < kTileCols; ++tj)
                        simdgroup_multiply(c_tiles[ti * kTileCols + tj], a_frags[ti], b_frags[tj]);
            } else {
                for (int ti = 0; ti < kTileRows; ++ti)
                    for (int tj = 0; tj < kTileCols; ++tj)
                        simdgroup_multiply_accumulate(c_tiles[ti * kTileCols + tj], a_frags[ti], b_frags[tj],
                                                      c_tiles[ti * kTileCols + tj]);
            }
        }

        for (int ti = 0; ti < kTileRows; ++ti) {
            const int row = c_row + sm + ti * TM_STRIDE;
            const float wv = (row < M) ? (w[ulong(row) * p.w_stride + uint(h)] * p.w_scale) : 0.0f;
            for (int tj = 0; tj < kTileCols; ++tj) {
                const int sidx = ti * kTileCols + tj;
                const float c0 = c_tiles[sidx].thread_elements()[0];
                const float c1 = c_tiles[sidx].thread_elements()[1];
                accum[sidx * 2 + 0] = fma(max(c0, 0.0f), wv, accum[sidx * 2 + 0]);
                accum[sidx * 2 + 1] = fma(max(c1, 0.0f), wv, accum[sidx * 2 + 1]);
            }
        }
    }

    // Store with fused causal (+ optional 2-branch tree) mask.
    for (int ti = 0; ti < kTileRows; ++ti) {
        const int row = c_row + sm + ti * TM_STRIDE;
        if (row >= M) continue;
        const int q_pos = q_offset + row;
        const bool in_b = (p.tree_split > 0u) && (row >= int(p.tree_split));
        device float* orow = out + ulong(row) * ulong(N);
        for (int tj = 0; tj < kTileCols; ++tj) {
            const int sidx = ti * kTileCols + tj;
            const int col0 = c_col + sn + tj * TN_STRIDE;
            if (col0 < N) {
                const bool ok0 = (col0 <= q_pos) && (!in_b || col0 <= q_offset || col0 >= q_offset + int(p.tree_split));
                orow[col0] = ok0 ? accum[sidx * 2 + 0] : -INFINITY;
            }
            if (col0 + 1 < N) {
                const bool ok1 = (col0 + 1 <= q_pos) && (!in_b || col0 + 1 <= q_offset || col0 + 1 >= q_offset + int(p.tree_split));
                orow[col0 + 1] = ok1 ? accum[sidx * 2 + 1] : -INFINITY;
            }
        }
    }
}

// ---- 11a2. Coalesced SIMDgroup DSA Indexer for small q_len (1 <= q_len <= 7, D=128, any n_heads).
//      128 threads/TG = 4 SIMDgroups; cooperatively loads 32 keys x 128 dims into bank-conflict-free
//      TG memory ONCE (100% coalesced float4 loads across all 32 lanes), then computes 4 heads at a time,
//      1 SIMDgroup per head with 1 key per lane.
//      Head terms are added in head order, exactly like indexer_scores: FP32 addition is not associative, and
//      a last-bit difference between nearly tied keys at the top-k cutoff selects a different key.
//      Grid: threadgroups ((kv_len + 31) / 32, 1, 1), threads (128, 1, 1).
kernel void indexer_scores_small_t(device const float* q [[buffer(0)]],
                                   device const float* kc [[buffer(1)]],
                                   device const float* w [[buffer(2)]],
                                   device float* out [[buffer(3)]],
                                   constant IndexerParams& p [[buffer(4)]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint tgp [[threadgroup_position_in_grid]]) {
    const uint j_base = tgp * 32u;
    if (j_base >= p.kv_len) return;

    threadgroup float sh_k[128][33];
    threadgroup float sh_dot[4][7][32];

    // 1. Load 32 keys x 128 dims ONCE: each SIMDgroup reads 1 full key (512 contiguous bytes).
    const uint d4 = lane * 4u;
    for (uint r = 0u; r < 8u; ++r) {
        const uint k = sg + r * 4u;
        const uint j_load = j_base + k;
        if (j_load < p.kv_len) {
            const float4 kv = *(const device float4*)(kc + ulong(j_load) * p.kv_stride + d4);
            sh_k[d4 + 0u][k] = kv.x;
            sh_k[d4 + 1u][k] = kv.y;
            sh_k[d4 + 2u][k] = kv.z;
            sh_k[d4 + 3u][k] = kv.w;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_len = p.q_len;
    const uint q_stride = p.q_stride;
    const uint n_heads = p.n_heads;
    float scores[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};   // SIMDgroup 0 only

    for (uint h0 = 0u; h0 < n_heads; h0 += 4u) {
        // 2. SIMDgroup sg computes q[t, h0 + sg] . k for all 32 keys (lane = key 0..31).
        const uint h = h0 + sg;
        if (h < n_heads) {
            const device float* qh = q + h * 128u;
            if (q_len == 1u) {
                float a0 = 0.0f;
                for (uint d = 0u; d < 128u; ++d) a0 = fma(sh_k[d][lane], qh[d], a0);
                sh_dot[sg][0][lane] = a0;
            } else if (q_len <= 4u) {
                const device float* q1 = qh + q_stride;
                const device float* q2 = qh + ulong(q_len > 2u ? 2u : 0u) * q_stride;
                const device float* q3 = qh + ulong(q_len > 3u ? 3u : 0u) * q_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint d = 0u; d < 128u; ++d) {
                    const float kv = sh_k[d][lane];
                    a0 = fma(kv, qh[d], a0);
                    a1 = fma(kv, q1[d], a1);
                    a2 = fma(kv, q2[d], a2);
                    a3 = fma(kv, q3[d], a3);
                }
                sh_dot[sg][0][lane] = a0; sh_dot[sg][1][lane] = a1;
                sh_dot[sg][2][lane] = a2; sh_dot[sg][3][lane] = a3;
            } else {
                const device float* q1 = qh + q_stride;
                const device float* q2 = qh + ulong(2u) * q_stride;
                const device float* q3 = qh + ulong(3u) * q_stride;
                const device float* q4 = qh + ulong(4u) * q_stride;
                const device float* q5 = qh + ulong(q_len > 5u ? 5u : 0u) * q_stride;
                const device float* q6 = qh + ulong(q_len > 6u ? 6u : 0u) * q_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
                for (uint d = 0u; d < 128u; ++d) {
                    const float kv = sh_k[d][lane];
                    a0 = fma(kv, qh[d], a0);
                    a1 = fma(kv, q1[d], a1);
                    a2 = fma(kv, q2[d], a2);
                    a3 = fma(kv, q3[d], a3);
                    a4 = fma(kv, q4[d], a4);
                    a5 = fma(kv, q5[d], a5);
                    a6 = fma(kv, q6[d], a6);
                }
                sh_dot[sg][0][lane] = a0; sh_dot[sg][1][lane] = a1;
                sh_dot[sg][2][lane] = a2; sh_dot[sg][3][lane] = a3;
                sh_dot[sg][4][lane] = a4; sh_dot[sg][5][lane] = a5;
                sh_dot[sg][6][lane] = a6;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Add this round's heads to the running score, in head order.
        if (sg == 0u) {
            const uint n = min(4u, n_heads - h0);
            for (uint g = 0u; g < n; ++g) {
                for (uint t = 0u; t < q_len; ++t) {
                    scores[t] = fma(max(sh_dot[g][t][lane], 0.0f), w[ulong(t) * p.w_stride + h0 + g] * p.w_scale, scores[t]);
                }
            }
        }
        if (h0 + 4u < n_heads) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Write with causal + tree_split mask.
    if (sg == 0u) {
        const uint j = j_base + lane;
        if (j < p.kv_len) {
            const int b0 = int(p.kv_len) - int(q_len);
            for (uint t = 0u; t < q_len; ++t) {
                const int q_pos = b0 + int(t);
                const bool masked = (int(j) > q_pos) ||
                    (p.tree_split > 0u && t >= p.tree_split && int(j) > b0 && int(j) < b0 + int(p.tree_split));
                out[ulong(t) * p.kv_len + j] = masked ? -INFINITY : scores[t];
            }
        }
    }
}

// ---- 11b. Metal 3 simdgroup_matrix Gather-in-Place Sparse & Dense MQA Attention (D=256, 16 heads/TG).
//      4 simdgroups (128 threads = 2 head-groups x 2 D-halves), BK=16 in pure FP32:
//      overlaid KV buffer (24 KB) + score exchange (2 KB) = 26 KB < 32 KB.
//      Loads each K and V row ONCE across all 16 MQA query heads (16x less K/V memory traffic).
//      Grid: threadgroups (q_len, n_heads / 16, 1), threads (128, 1, 1).
kernel void mqa_sparse_sdpa_sg(device const float* q [[buffer(0)]],
                               device const float* kc [[buffer(1)]],
                               device const float* vc [[buffer(2)]],
                               device const int* sel [[buffer(3)]],
                               device float* out [[buffer(4)]],
                               constant SDPAParams& p [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr int D = 256;
    constexpr int DH = 128;
    constexpr int BK = 16;
    constexpr int NT = 128;
    constexpr int LDK = BK + 8;   // 24 (256 * 24 * 4 = 24,576 B)
    constexpr int LDV = D + 4;    // 260 (16 * 260 * 4 = 16,640 B <= 24,576 B)
    constexpr float LOG2E = 1.4426950408889634f;

    threadgroup float kv_s[D * LDK];
    threadgroup float xchg[2][2][32 * 4];  // 2 KB

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint sg_h = sg >> 1;    // 0: heads 0..7, 1: heads 8..15
    const uint sg_d = sg & 1u;    // 0: dims 0..127, 1: dims 128..255
    const int d_off = int(sg_d) * DH;

    const int tq = int(tgp.x);
    const int hg = int(tgp.y);
    if (tq >= int(p.q_len) || hg * 16 >= int(p.n_heads)) return;

    const short qid = short(lane >> 2);
    const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(lane) & 1) << 1);

    const int kL = int(p.kv_len);
    const int q_pos = kL - int(p.q_len) + tq;
    const int h = hg * 16 + int(sg_h) * 8 + int(fm);
    const float scale2 = p.scale * LOG2E;
    const bool sparse = p.n_sel > 0u;
    const int n_total = sparse ? int(p.n_sel) : (q_pos + 1);

    // Load half the head dim (16 8x8 FP32 fragments) of Q[tq, h, d_off..d_off+127].
    simdgroup_matrix<float, 8, 8> Qf[DH / 8];
    const device float* q_row = q + ulong(tq) * p.q_stride + ulong(h) * D + d_off;
    for (int db = 0; db < DH / 8; ++db) {
        const device float* qp = q_row + db * 8 + int(fn);
        Qf[db].thread_elements()[0] = qp[0];
        Qf[db].thread_elements()[1] = qp[1];
    }

    simdgroup_matrix<float, 8, 8> Of[DH / 8];
    for (int db = 0; db < DH / 8; ++db) Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m = -INFINITY;
    float l = 0.0f;

    for (int s0 = 0; s0 < n_total; s0 += BK) {
        // 1. Coalesced gather of BK=16 K rows into kv_s transposed [D, LDK].
        for (int c = int(tid); c < BK * (D / 4); c += NT) {
            const int r = c >> 6;           // 0..15
            const int col = (c & 63) * 4;   // 0, 4, ..., 252
            const int s = s0 + r;
            const int raw = (s < n_total) ? (sparse ? sel[ulong(tq) * p.n_sel + uint(s)] : s) : 0;
            const int krow = clamp(raw, 0, kL - 1);
            const float4 kv = *(const device float4*)(kc + ulong(krow) * p.kv_stride + uint(col));
            kv_s[(col + 0) * LDK + r] = kv.x;
            kv_s[(col + 1) * LDK + r] = kv.y;
            kv_s[(col + 2) * LDK + r] = kv.z;
            kv_s[(col + 3) * LDK + r] = kv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Partial S = Q_half @ K_half^T -> [8, 16] in FP32.
        simdgroup_matrix<float, 8, 8> Sf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int db = 0; db < DH / 8; ++db) {
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_matrix<float, 8, 8> Kt;
                simdgroup_load(Kt, kv_s + (d_off + db * 8) * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }
        for (int kb = 0; kb < BK / 8; ++kb) {
            xchg[sg_h][sg_d][lane * 4 + kb * 2 + 0] = Sf[kb].thread_elements()[0];
            xchg[sg_h][sg_d][lane * 4 + kb * 2 + 1] = Sf[kb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Combine peer D-half scores + gather V into overlaid kv_s + online FP32 softmax.
        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb].thread_elements()[0] += xchg[sg_h][1 - sg_d][lane * 4 + kb * 2 + 0];
            Sf[kb].thread_elements()[1] += xchg[sg_h][1 - sg_d][lane * 4 + kb * 2 + 1];
        }

        for (int c = int(tid); c < BK * (D / 4); c += NT) {
            const int r = c >> 6;
            const int col = (c & 63) * 4;
            const int s = s0 + r;
            const int raw = (s < n_total) ? (sparse ? sel[ulong(tq) * p.n_sel + uint(s)] : s) : 0;
            const int krow = clamp(raw, 0, kL - 1);
            *(threadgroup float4*)(kv_s + r * LDV + col) =
                *(const device float4*)(vc + ulong(krow) * p.kv_stride + uint(col));
        }

        const int b0 = kL - int(p.q_len);
        const bool in_b = (p.tree_split > 0u) && (tq >= int(p.tree_split));
        float rmax = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int s = s0 + kb * 8 + int(fn) + e;
                const int raw = (s < n_total) ? (sparse ? sel[ulong(tq) * p.n_sel + uint(s)] : s) : -1;
                const bool tree_ok = !in_b || (raw <= b0) || (raw >= b0 + int(p.tree_split));
                const bool ok = (s < n_total) && (raw >= 0 && raw <= q_pos && raw < kL) && tree_ok;
                const float sv = ok ? (Sf[kb].thread_elements()[e] * scale2) : -INFINITY;
                Sf[kb].thread_elements()[e] = sv;
                rmax = max(rmax, sv);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        const float m_new = max(m, rmax);
        const float factor = (m_new > -INFINITY && m > -INFINITY) ? fast::exp2(m - m_new) : (m_new > -INFINITY ? 0.0f : 1.0f);

        float rsum = 0.0f;
        simdgroup_matrix<float, 8, 8> Pf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float sv = Sf[kb].thread_elements()[e];
                const float pv = (sv > -INFINITY) ? fast::exp2(sv - m_new) : 0.0f;
                Pf[kb].thread_elements()[e] = pv;
                rsum += pv;
            }
        }
        rsum += simd_shuffle_xor(rsum, ushort(1));
        rsum += simd_shuffle_xor(rsum, ushort(8));
        l = l * factor + rsum;
        m = m_new;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale running O_half and accumulate O_half += P @ V_half.
        const bool need_rescale = simd_any(factor != 1.0f);
        for (int db = 0; db < DH / 8; ++db) {
            if (need_rescale) {
                Of[db].thread_elements()[0] *= factor;
                Of[db].thread_elements()[1] *= factor;
            }
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_matrix<float, 8, 8> Vm;
                simdgroup_load(Vm, kv_s + kb * 8 * LDV + d_off + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* op = out + ulong(tq) * p.out_stride + ulong(h) * D + d_off;
    for (int db = 0; db < DH / 8; ++db) {
        op[db * 8 + int(fn)]     = Of[db].thread_elements()[0] * inv;
        op[db * 8 + int(fn) + 1] = Of[db].thread_elements()[1] * inv;
    }
}

// ---- 11b2. Zero-sync exact GPU DSA Indexer Top-K (3-pass 11/11/10-bit radix select + ascending compaction)
//            and Split-K multi-head MQA decode (T = 1..3, 16 heads/TG -> 16x less KV DRAM traffic!).

struct IndexerTopKParams {
    uint rows;
    uint kv_len;
    uint top_k;
    uint _pad;
};

inline uint mf_f32_to_ord(float f) {
    if (isnan(f)) f = -INFINITY;
    uint u = as_type<uint>(f == 0.0f ? 0.0f : f);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

inline void mf_radix_desc_pick(threadgroup atomic_uint* hist, uint nbins, uint rem, uint tid,
                               threadgroup uint* sh_sg, threadgroup uint* sh_res) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint chunk = nbins >> 4; // 64 (nbins=1024) or 128 (nbins=2048)
    const uint d0 = sg * chunk;
    uint ssum = 0u;
    for (uint off = lane; off < chunk; off += 32u) {
        const uint b = (nbins - 1u) - (d0 + off);
        ssum += atomic_load_explicit(&hist[b], memory_order_relaxed);
    }
    const uint sg_tot = simd_sum(ssum);
    if (lane == 0u) sh_sg[sg] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cum = 0u;
        uint chosen_sg = 15u;
        uint base_cum = 0u;
        for (uint s = 0; s < 16u; ++s) {
            const uint c = sh_sg[s];
            if (cum + c >= rem) {
                chosen_sg = s;
                base_cum = cum;
                break;
            }
            cum += c;
        }
        uint acc = base_cum;
        uint picked = 0u;
        const uint start_d = chosen_sg * chunk;
        for (uint off = 0; off < chunk; ++off) {
            const uint b = (nbins - 1u) - (start_d + off);
            const uint cnt = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (acc + cnt >= rem) {
                picked = b;
                break;
            }
            acc += cnt;
        }
        sh_res[0] = picked;
        sh_res[1] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// 100% exact top-K selection with lowest-index tie-breaking (identical set to CPU selectTopK), emitted in ascending
// key order for optimal L1/L2 locality in mqa_sparse_sdpa*. Grid: groups(rows, threads: 512), 8.1 KB TG mem.
kernel void indexer_topk_radix(device const float* scores [[buffer(0)]],
                               device int* sel [[buffer(1)]],
                               constant IndexerTopKParams& p [[buffer(2)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint t [[threadgroup_position_in_grid]]) {
    const uint K = p.top_k;
    const uint kv_len = p.kv_len;
    if (t >= p.rows || K == 0u) return;
    if (kv_len <= K) {
        for (uint j = tid; j < K; j += 512u) sel[ulong(t) * K + j] = (j < kv_len) ? int(j) : -1;
        return;
    }

    const device float* row = scores + ulong(t) * kv_len;
    threadgroup atomic_uint hist[2048];
    threadgroup uint sh_sg[16];
    threadgroup uint sh_res[2];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    // Pass 1: bits 31..21 (2048 bins)
    for (uint i = tid; i < 2048u; i += 512u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < kv_len; j += 512u) {
        const uint b = mf_f32_to_ord(row[j]) >> 21u;
        atomic_fetch_add_explicit(&hist[b], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mf_radix_desc_pick(hist, 2048u, K, tid, sh_sg, sh_res);
    const uint b0 = sh_res[0];
    uint rem = K - sh_res[1];
    uint prefix = b0 << 21u;

    // Pass 2: bits 20..10 (2048 bins)
    for (uint i = tid; i < 2048u; i += 512u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < kv_len; j += 512u) {
        const uint u = mf_f32_to_ord(row[j]);
        if ((u >> 21u) == b0) {
            atomic_fetch_add_explicit(&hist[(u >> 10u) & 2047u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mf_radix_desc_pick(hist, 2048u, rem, tid, sh_sg, sh_res);
    const uint b1 = sh_res[0];
    rem -= sh_res[1];
    prefix |= (b1 << 10u);

    // Pass 3: bits 9..0 (1024 bins)
    const uint pfx_hi22 = prefix >> 10u;
    for (uint i = tid; i < 1024u; i += 512u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = tid; j < kv_len; j += 512u) {
        const uint u = mf_f32_to_ord(row[j]);
        if ((u >> 10u) == pfx_hi22) {
            atomic_fetch_add_explicit(&hist[u & 1023u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mf_radix_desc_pick(hist, 1024u, rem, tid, sh_sg, sh_res);
    const uint b2 = sh_res[0];
    const uint tau_ord = prefix | b2;
    const uint eq_quota = rem - sh_res[1];

    // Pass 4: Exact lowest-index tie-breaking compaction in ascending key order
    uint eq_seen = 0u, out_seen = 0u;
    for (uint base = 0u; base < kv_len; base += 512u) {
        const uint j = base + tid;
        const bool valid = j < kv_len;
        const uint u = valid ? mf_f32_to_ord(row[j]) : 0u;
        const bool is_gt = valid && (u > tau_ord);
        const bool is_eq = valid && (u == tau_ord);

        const uint eq_v = is_eq ? 1u : 0u;
        const uint eq_sg_pref = simd_prefix_exclusive_sum(eq_v);
        const uint eq_sg_tot = simd_sum(eq_v);
        if (lane == 0u) sh_sg[sg] = eq_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint eq_sg_base = 0u, chunk_eq_tot = 0u;
        for (uint s = 0; s < 16u; ++s) {
            if (s < sg) eq_sg_base += sh_sg[s];
            chunk_eq_tot += sh_sg[s];
        }
        const uint eq_rank = eq_seen + eq_sg_base + eq_sg_pref;
        const bool keep = is_gt || (is_eq && eq_rank < eq_quota);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint kv = keep ? 1u : 0u;
        const uint k_sg_pref = simd_prefix_exclusive_sum(kv);
        const uint k_sg_tot = simd_sum(kv);
        if (lane == 0u) sh_sg[sg] = k_sg_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_sg_base = 0u, chunk_k_tot = 0u;
        for (uint s = 0; s < 16u; ++s) {
            if (s < sg) k_sg_base += sh_sg[s];
            chunk_k_tot += sh_sg[s];
        }
        const uint out_pos = out_seen + k_sg_base + k_sg_pref;
        if (keep && out_pos < K) sel[ulong(t) * K + out_pos] = int(j);
        eq_seen += chunk_eq_tot;
        out_seen += chunk_k_tot;
        if (out_seen >= K) break;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct SDPASplitParams {
    uint n_heads;
    uint head_dim;
    uint kv_len;
    uint q_len;
    uint n_sel;
    float scale;
    uint q_stride;
    uint out_stride;
    uint kv_stride;
    uint tree_split;
    uint n_splits;
    uint _pad;
};

// Stage 1: Split-K Metal 3 simdgroup_matrix MQA attention (16 heads/TG, D=256, T=1..3 -> 16x less KV DRAM traffic!).
// Grid: groups(q_len, n_heads / 16, n_splits, threads: 128).
kernel void mqa_sparse_sdpa_sg_splitk(device const float* q [[buffer(0)]],
                                      device const float* kc [[buffer(1)]],
                                      device const float* vc [[buffer(2)]],
                                      device const int* sel [[buffer(3)]],
                                      device float* part_o [[buffer(4)]],
                                      device float* part_m [[buffer(5)]],
                                      device float* part_l [[buffer(6)]],
                                      constant SDPASplitParams& p [[buffer(7)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint3 tgp [[threadgroup_position_in_grid]]) {
    constexpr int D = 256;
    constexpr int DH = 128;
    constexpr int BK = 16;
    constexpr int NT = 128;
    constexpr int LDK = BK + 8;   // 24 (24,576 B)
    constexpr int LDV = D + 4;    // 260 (16,640 B <= 24,576 B)
    constexpr float LOG2E = 1.4426950408889634f;

    threadgroup float kv_s[D * LDK];
    threadgroup float xchg[2][2][32 * 4];  // 2 KB

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint sg_h = sg >> 1;
    const uint sg_d = sg & 1u;
    const int d_off = int(sg_d) * DH;

    const int tq = int(tgp.x);
    const int hg = int(tgp.y);
    const int split_id = int(tgp.z);
    if (tq >= int(p.q_len) || hg * 16 >= int(p.n_heads) || split_id >= int(p.n_splits)) return;

    const short qid = short(lane >> 2);
    const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(lane) & 1) << 1);

    const int kL = int(p.kv_len);
    const int q_pos = kL - int(p.q_len) + tq;
    const int h = hg * 16 + int(sg_h) * 8 + int(fm);
    const float scale2 = p.scale * LOG2E;
    const bool sparse = p.n_sel > 0u;
    const int n_total = sparse ? int(p.n_sel) : (q_pos + 1);
    const int chunk = (((n_total + int(p.n_splits) - 1) / int(p.n_splits)) + BK - 1) / BK * BK;
    const int s_start = split_id * chunk;
    const int s_end = min(n_total, s_start + chunk);

    simdgroup_matrix<float, 8, 8> Qf[DH / 8];
    const device float* q_row = q + ulong(tq) * p.q_stride + ulong(h) * D + d_off;
    for (int db = 0; db < DH / 8; ++db) {
        const device float* qp = q_row + db * 8 + int(fn);
        Qf[db].thread_elements()[0] = qp[0];
        Qf[db].thread_elements()[1] = qp[1];
    }

    simdgroup_matrix<float, 8, 8> Of[DH / 8];
    for (int db = 0; db < DH / 8; ++db) Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    float m = -INFINITY;
    float l = 0.0f;

    for (int s0 = s_start; s0 < s_end; s0 += BK) {
        for (int c = int(tid); c < BK * (D / 4); c += NT) {
            const int r = c >> 6;
            const int col = (c & 63) * 4;
            const int s = s0 + r;
            const int raw = (s < s_end) ? (sparse ? sel[ulong(tq) * p.n_sel + uint(s)] : s) : 0;
            const int krow = clamp(raw, 0, kL - 1);
            const float4 kv = *(const device float4*)(kc + ulong(krow) * p.kv_stride + uint(col));
            kv_s[(col + 0) * LDK + r] = kv.x;
            kv_s[(col + 1) * LDK + r] = kv.y;
            kv_s[(col + 2) * LDK + r] = kv.z;
            kv_s[(col + 3) * LDK + r] = kv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> Sf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int db = 0; db < DH / 8; ++db) {
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_matrix<float, 8, 8> Kt;
                simdgroup_load(Kt, kv_s + (d_off + db * 8) * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }
        for (int kb = 0; kb < BK / 8; ++kb) {
            xchg[sg_h][sg_d][lane * 4 + kb * 2 + 0] = Sf[kb].thread_elements()[0];
            xchg[sg_h][sg_d][lane * 4 + kb * 2 + 1] = Sf[kb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kb = 0; kb < BK / 8; ++kb) {
            Sf[kb].thread_elements()[0] += xchg[sg_h][1 - sg_d][lane * 4 + kb * 2 + 0];
            Sf[kb].thread_elements()[1] += xchg[sg_h][1 - sg_d][lane * 4 + kb * 2 + 1];
        }

        for (int c = int(tid); c < BK * (D / 4); c += NT) {
            const int r = c >> 6;
            const int col = (c & 63) * 4;
            const int s = s0 + r;
            const int raw = (s < s_end) ? (sparse ? sel[ulong(tq) * p.n_sel + uint(s)] : s) : 0;
            const int krow = clamp(raw, 0, kL - 1);
            *(threadgroup float4*)(kv_s + r * LDV + col) =
                *(const device float4*)(vc + ulong(krow) * p.kv_stride + uint(col));
        }

        const int b0 = kL - int(p.q_len);
        const bool in_b = (p.tree_split > 0u) && (tq >= int(p.tree_split));
        float rmax = -INFINITY;
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int s = s0 + kb * 8 + int(fn) + e;
                const int raw = (s < s_end) ? (sparse ? sel[ulong(tq) * p.n_sel + uint(s)] : s) : -1;
                const bool tree_ok = !in_b || (raw <= b0) || (raw >= b0 + int(p.tree_split));
                const bool ok = (s < s_end) && (raw >= 0 && raw <= q_pos && raw < kL) && tree_ok;
                const float sv = ok ? (Sf[kb].thread_elements()[e] * scale2) : -INFINITY;
                Sf[kb].thread_elements()[e] = sv;
                rmax = max(rmax, sv);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        const float m_new = max(m, rmax);
        const float factor = (m_new > -INFINITY && m > -INFINITY) ? fast::exp2(m - m_new) : (m_new > -INFINITY ? 0.0f : 1.0f);

        float rsum = 0.0f;
        simdgroup_matrix<float, 8, 8> Pf[BK / 8];
        for (int kb = 0; kb < BK / 8; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const float sv = Sf[kb].thread_elements()[e];
                const float pv = (sv > -INFINITY) ? fast::exp2(sv - m_new) : 0.0f;
                Pf[kb].thread_elements()[e] = pv;
                rsum += pv;
            }
        }
        rsum += simd_shuffle_xor(rsum, ushort(1));
        rsum += simd_shuffle_xor(rsum, ushort(8));
        l = l * factor + rsum;
        m = m_new;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool need_rescale = simd_any(factor != 1.0f);
        for (int db = 0; db < DH / 8; ++db) {
            if (need_rescale) {
                Of[db].thread_elements()[0] *= factor;
                Of[db].thread_elements()[1] *= factor;
            }
            for (int kb = 0; kb < BK / 8; ++kb) {
                simdgroup_matrix<float, 8, 8> Vm;
                simdgroup_load(Vm, kv_s + kb * 8 * LDV + d_off + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const ulong slot = (ulong(tq) * p.n_heads + ulong(h)) * p.n_splits + ulong(split_id);
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    device float* op = part_o + slot * D + d_off;
    for (int db = 0; db < DH / 8; ++db) {
        op[db * 8 + int(fn)]     = Of[db].thread_elements()[0] * inv;
        op[db * 8 + int(fn) + 1] = Of[db].thread_elements()[1] * inv;
    }
    if (sg_d == 0u && fn == 0) {
        part_m[slot] = m;
        part_l[slot] = l;
    }
}

// Stage 2: Log-sum-exp reduction across splits (uses fast::exp2 matching Stage 1's base-2 log max!).
// Grid: groups(n_heads, q_len, threads: 256).
kernel void mqa_sdpa_splitk_reduce(device const float* part_o [[buffer(0)]],
                                   device const float* part_m [[buffer(1)]],
                                   device const float* part_l [[buffer(2)]],
                                   device float* out [[buffer(3)]],
                                   constant SDPASplitParams& p [[buffer(4)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint h = tgp.x;
    const uint tq = tgp.y;
    if (h >= p.n_heads || tq >= p.q_len) return;
    const ulong base = (ulong(tq) * p.n_heads + ulong(h)) * p.n_splits;
    float M = -INFINITY;
    for (uint s = 0; s < p.n_splits; ++s) M = max(M, part_m[base + s]);
    float L = 0.0f, acc = 0.0f;
    if (M > -INFINITY) {
        for (uint s = 0; s < p.n_splits; ++s) {
            const float sm = part_m[base + s], sl = part_l[base + s];
            if (sm == -INFINITY || sl <= 0.0f) continue;
            const float w = sl * fast::exp2(sm - M);
            L += w;
            acc = fma(w, part_o[(base + s) * 256u + tid], acc);
        }
    }
    out[ulong(tq) * p.out_stride + ulong(h) * 256u + tid] = (L > 0.0f) ? (acc / L) : 0.0f;
}

// ---- 11c. Metal 3 simdgroup_matrix Tiled Prefill GEMM (BM=32, BN=32 or 64, BK=32) for Q8, Q4, and BF16.
//      Reads dense projection weights ONCE per 32 prefill tokens instead of 8x (M=4 QMV).
//      4 simdgroups (128 threads), 9.2 KB (BF16) or 13.3 KB TG memory, exact FP32 accumulation.
//      BF16 grid: threadgroups ((out_dim + 31) / 32, (rows + 31) / 32, 1), threads (128, 1, 1).

// QMMParams declared above in section 6.

inline void mf_qmm_store_32x32(thread simdgroup_matrix<float, 8, 8>* c_tiles,
                               device float* out, constant QMMParams& p,
                               uint m0, uint n0, uint sg, uint lane) {
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(lane) & 1) << 1);
    const uint sm = 8u * (sg >> 1) + uint(fm);
    const uint sn = 8u * (sg & 1u) + uint(fn);
    const bool acc = p.accumulate != 0u;
    for (uint ti = 0; ti < 2u; ++ti) {
        const uint r = m0 + sm + ti * 16u;
        if (r >= p.rows) continue;
        device float* orow = out + ulong(r) * p.out_stride;
        for (uint tj = 0; tj < 2u; ++tj) {
            const uint c = n0 + sn + tj * 16u;
            const uint idx = ti * 2u + tj;
            if (c < p.out_dim) {
                const float v0 = c_tiles[idx].thread_elements()[0];
                orow[c] = acc ? (orow[c] + v0) : v0;
            }
            if (c + 1u < p.out_dim) {
                const float v1 = c_tiles[idx].thread_elements()[1];
                orow[c + 1u] = acc ? (orow[c + 1u] + v1) : v1;
            }
        }
    }
}

inline void mf_qmm_mma_32x32(threadgroup const float* x_sh, threadgroup const float* w_sh,
                             thread simdgroup_matrix<float, 8, 8>* c_tiles, uint sg) {
    constexpr uint STRIDE = 36;
    const uint sg_m = 8u * (sg >> 1);
    const uint sg_n = 8u * (sg & 1u);
    for (uint kk = 0; kk < 4u; ++kk) {
        simdgroup_matrix<float, 8, 8> a0, a1, b0, b1;
        simdgroup_load(a0, x_sh + (sg_m +  0u) * STRIDE + kk * 8u, STRIDE);
        simdgroup_load(a1, x_sh + (sg_m + 16u) * STRIDE + kk * 8u, STRIDE);
        simdgroup_load(b0, w_sh + (kk * 8u) * STRIDE + (sg_n +  0u), STRIDE);
        simdgroup_load(b1, w_sh + (kk * 8u) * STRIDE + (sg_n + 16u), STRIDE);
        simdgroup_multiply_accumulate(c_tiles[0], a0, b0, c_tiles[0]);
        simdgroup_multiply_accumulate(c_tiles[1], a0, b1, c_tiles[1]);
        simdgroup_multiply_accumulate(c_tiles[2], a1, b0, c_tiles[2]);
        simdgroup_multiply_accumulate(c_tiles[3], a1, b1, c_tiles[3]);
    }
}

inline void mf_qmm_stage_x_32x32(device const float* x, threadgroup float* x_sh,
                                 constant QMMParams& p, uint m0, uint k0, uint tid) {
    constexpr uint STRIDE = 36;
    for (uint i = tid; i < 256u; i += 128u) {
        const uint m = i >> 3;           // 0..31
        const uint k4 = (i & 7u) * 4u;   // 0, 4, ..., 28
        float4 xv = float4(0.0f);
        if (m0 + m < p.rows) xv = *(const device float4*)(x + ulong(m0 + m) * p.x_stride + k0 + k4);
        *(threadgroup float4*)(x_sh + m * STRIDE + k4) = xv;
    }
}

// Q8 / Q4 use 64 output columns: rows staged once serve twice the columns, with half the barriers per product.
// Grid: threadgroups ((out_dim + 63) / 64, (rows + 31) / 32, 1), threads (128, 1, 1).
template <uint BITS>
inline void affine_qmm_32x64(device const float* x, device const uint* weight, device const bfloat* scales,
                            device const bfloat* biases, device float* out, constant QMMParams& p,
                            threadgroup float* x_sh, threadgroup float* w_sh, uint tid, uint2 tgp) {
    constexpr uint XS = 36, WS = 68;
    const uint n0 = tgp.x * 64u, m0 = tgp.y * 32u;
    if (n0 >= p.out_dim || m0 >= p.rows) return;
    const uint sg = tid >> 5, lane = tid & 31u;
    const uint n_grp = p.in_dim >> 6;
    const uint row_u32 = p.in_dim * BITS / 32u;
    const uint sg_m = 8u * (sg >> 1), sg_n = 32u * (sg & 1u);
    const uint wn = tid >> 1, k16 = (tid & 1u) * 16u;   // 2 threads per output column, 16 weights each
    const uint wrow = n0 + wn;
    const bool w_ok = wrow < p.out_dim;
    const device uint* wr = weight + (w_ok ? ulong(wrow) * row_u32 + k16 * BITS / 32u : 0ul);
    const device bfloat* sp = scales + (w_ok ? ulong(wrow) * n_grp : 0ul);
    const device bfloat* bp = biases + (w_ok ? ulong(wrow) * n_grp : 0ul);

    simdgroup_matrix<float, 8, 8> C[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; ++i)
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.in_dim; k0 += 32u) {
        mf_qmm_stage_x_32x32(x, x_sh, p, m0, k0, tid);
        const float sc = float(sp[k0 >> 6]), bi = float(bp[k0 >> 6]);
        const device uint* wp = wr + k0 * BITS / 32u;
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {
            float4 v;
            if (BITS == 8u) {
                v = float4(as_type<uchar4>(wp[g]));
            } else {
                const uint q = wp[g >> 1] >> (16u * (g & 1u));
                v = float4(uint4(q, q >> 4, q >> 8, q >> 12) & 15u);
            }
            v = fma(sc, v, bi);
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) w_sh[(k16 + g * 4u + i) * WS + wn] = v[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_matrix<float, 8, 8> a0, a1;
            simdgroup_load(a0, x_sh + sg_m * XS + kk, XS);
            simdgroup_load(a1, x_sh + (sg_m + 16u) * XS + kk, XS);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_matrix<float, 8, 8> b;
                simdgroup_load(b, w_sh + kk * WS + sg_n + j * 8u, WS);
                simdgroup_multiply_accumulate(C[0][j], a0, b, C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], a1, b, C[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint r = m0 + sg_m + i * 16u + fm;
        if (r >= p.rows) continue;
        device float* o = out + ulong(r) * p.out_stride;
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const uint c = n0 + sg_n + (j >> 1) * 8u + fn + (j & 1u);
            const float v = C[i][j >> 1].thread_elements()[j & 1u];
            if (c < p.out_dim) o[c] = p.accumulate != 0u ? o[c] + v : v;
        }
    }
}

#define MF_AFFINE_QMM_KERNEL(NAME, BITS)                                                         \
    kernel void NAME(device const float* x [[buffer(0)]],                                        \
                     device const uint* weight [[buffer(1)]],                                    \
                     device const bfloat* scales [[buffer(2)]],                                  \
                     device const bfloat* biases [[buffer(3)]],                                  \
                     device float* out [[buffer(4)]],                                            \
                     constant QMMParams& p [[buffer(5)]],                                        \
                     uint tid [[thread_index_in_threadgroup]],                                   \
                     uint2 tgp [[threadgroup_position_in_grid]]) {                               \
        threadgroup float x_sh[32 * 36], w_sh[32 * 68];                                          \
        affine_qmm_32x64<BITS>(x, weight, scales, biases, out, p, x_sh, w_sh, tid, tgp);         \
    }

MF_AFFINE_QMM_KERNEL(affine_qmm_q8_sg, 8)
MF_AFFINE_QMM_KERNEL(affine_qmm_q4_sg, 4)

kernel void dense_qmm_bf16_sg(device const float* x [[buffer(0)]],
                              device const bfloat* weight [[buffer(1)]],
                              device float* out [[buffer(2)]],
                              constant QMMParams& p [[buffer(3)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint STRIDE = 36;
    const uint n0 = tgp.x * 32u;
    const uint m0 = tgp.y * 32u;
    if (n0 >= p.out_dim || m0 >= p.rows) return;

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;

    threadgroup float x_sh[32 * STRIDE];
    threadgroup float w_sh[32 * STRIDE];

    simdgroup_matrix<float, 8, 8> c_tiles[4];
    for (uint i = 0; i < 4u; ++i) c_tiles[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint wn = tid >> 2;
    const uint wsub = tid & 3u;
    const uint wrow = n0 + wn;
    const bool wvalid = wrow < p.out_dim;

    for (uint k0 = 0; k0 < p.in_dim; k0 += 32u) {
        mf_qmm_stage_x_32x32(x, x_sh, p, m0, k0, tid);
        const uint k8 = wsub * 8u;
        if (wvalid) {
            const device bfloat4* wp = (const device bfloat4*)(weight + ulong(wrow) * p.in_dim + k0 + k8);
            const float4 v0 = float4(wp[0]);
            const float4 v1 = float4(wp[1]);
            w_sh[(k8 + 0u) * STRIDE + wn] = v0.x;
            w_sh[(k8 + 1u) * STRIDE + wn] = v0.y;
            w_sh[(k8 + 2u) * STRIDE + wn] = v0.z;
            w_sh[(k8 + 3u) * STRIDE + wn] = v0.w;
            w_sh[(k8 + 4u) * STRIDE + wn] = v1.x;
            w_sh[(k8 + 5u) * STRIDE + wn] = v1.y;
            w_sh[(k8 + 6u) * STRIDE + wn] = v1.z;
            w_sh[(k8 + 7u) * STRIDE + wn] = v1.w;
        } else {
            for (uint j = 0; j < 8u; ++j) w_sh[(k8 + j) * STRIDE + wn] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mf_qmm_mma_32x32(x_sh, w_sh, c_tiles, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    mf_qmm_store_32x32(c_tiles, out, p, m0, n0, sg, lane);
}

// ---- 11c2. Routed experts for prompt chunks. The more tokens a chunk has, the more of them share an expert, so the slots are
//      sorted by expert and cut into tiles of up to 24, and an expert's weights are decoded once per tile. The GPU sizes
//      the dispatches itself: no empty threadgroups for unused slots, and no limit on the number of slots.
//      One kernel serves every tile size and always adds in the same order, so a slot's result doesn't depend, even in
//      the last bit, on how many other tokens of the chunk use its expert. (`affine2_w1_fast_f32_sg` is faster for one or
//      two slots per expert but adds those in another order.)

struct MoETileParams {
    uint n_slots;
    uint n_experts;   // <= 1024
    uint w1_groups;   // threadgroups per tile
    uint w2_groups;
};

constant uint MF_TILE_SLOTS = 24u;

inline float mf_clamped_relu2(float v, float lim) {
    const float z = v > 0.0f ? lim * tanh(v / lim) : 0.0f;
    return z * z;
}

// tiles: {expert, first index into slots, count, 0}. args: indirect dispatches {groups, tiles, 1, 0} for W1 and W2.
// Skips scores of 0 and negative indices. The order of slots within an expert varies and has no effect on their results.
// Grid: one threadgroup of 256.
kernel void moe_expert_tiles(device const int* indices [[buffer(0)]],
                             device const float* scores [[buffer(1)]],
                             device uint* args [[buffer(2)]],
                             device uint4* tiles [[buffer(3)]],
                             device uint* slots [[buffer(4)]],
                             constant MoETileParams& p [[buffer(5)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint tg_size [[threads_per_threadgroup]]) {
    threadgroup atomic_uint next[1024];
    for (uint e = tid; e < p.n_experts; e += tg_size) atomic_store_explicit(&next[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < p.n_slots; s += tg_size) {
        if (scores[s] != 0.0f && uint(indices[s]) < p.n_experts)
            atomic_fetch_add_explicit(&next[indices[s]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint first = 0u, n = 0u;
        for (uint e = 0; e < p.n_experts; ++e) {
            const uint count = atomic_load_explicit(&next[e], memory_order_relaxed);
            atomic_store_explicit(&next[e], first, memory_order_relaxed);
            for (uint i = 0; i < count; i += MF_TILE_SLOTS) tiles[n++] = uint4(e, first + i, min(MF_TILE_SLOTS, count - i), 0u);
            first += count;
        }
        args[0] = p.w1_groups; args[1] = n; args[2] = 1u; args[3] = 0u;
        args[4] = p.w2_groups; args[5] = n; args[6] = 1u; args[7] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tid; s < p.n_slots; s += tg_size) {
        if (scores[s] != 0.0f && uint(indices[s]) < p.n_experts)
            slots[atomic_fetch_add_explicit(&next[indices[s]], 1u, memory_order_relaxed)] = s;
    }
}

// 16 output rows x up to 8 * MT slots in one SIMD group: C = W @ X^T in 8x8 tiles, 128 inputs per step.
// Lane (fm, fn) holds W[row0 + fm, k + 16 fn ..] and X[slot fn, k + 16 fm ..], as in `affine2_w1_fast_f32_sg`.
template <bool W1, uint MT>
inline void affine2_tile_mma(device const float* x, device const uint* we, device const bfloat* se,
                             device const bfloat* be, device const uint* slots, uint count, device float* out,
                             constant MoEFastParams& p, uint lane, uint row0) {
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    const uint n_u32 = p.in_dim >> 4, n_grp = p.in_dim >> 6;
    const uint row[2] = { row0 + fm, row0 + 8u + fm };
    const bool row_ok[2] = { row[0] < p.out_dim, row[1] < p.out_dim };

    uint slot[MT][2];
    uint src[MT][2];
    bool ok[MT][2];
    simdgroup_matrix<float, 8, 8> C[MT][2];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            ok[m][j] = m * 8u + fn + j < count;
            slot[m][j] = slots[ok[m][j] ? m * 8u + fn + j : 0u];
            src[m][j] = (W1 ? slot[m][j] / p.top_k : slot[m][j]) * p.in_dim + 16u * fm;
            C[m][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint k = 0; k < p.in_dim; k += 128u) {
        const bool x_ok = k + 16u * fm < p.in_dim;
        const uint kw = k + 16u * fn;
        uint lo[2], hi[2];
        float sc[2], bi[2];
        #pragma unroll
        for (uint t = 0; t < 2u; ++t) {
            const bool w_ok = row_ok[t] && kw < p.in_dim;
            const device uint* wp = we + ulong(w_ok ? row[t] * n_u32 + (kw >> 4) : 0u);
            const uint g = w_ok ? row[t] * n_grp + (kw >> 6) : 0u;
            lo[t] = wp[0]; hi[t] = wp[1];
            sc[t] = w_ok ? float(se[g]) : 0.0f;
            bi[t] = w_ok ? float(be[g]) : 0.0f;
        }
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {
            float4 xv[MT][2];
            #pragma unroll
            for (uint m = 0; m < MT; ++m) {
                #pragma unroll
                for (uint j = 0; j < 2u; ++j)
                    xv[m][j] = (ok[m][j] && x_ok) ? *(const device float4*)(x + src[m][j] + k + 4u * g) : float4(0.0f);
            }
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                const uint sh = 8u * g + 2u * i;
                #pragma unroll
                for (uint t = 0; t < 2u; ++t) {
                    const float2 w = fma(float2(float((lo[t] >> sh) & 3u), float((hi[t] >> sh) & 3u)), sc[t], bi[t]);
                    #pragma unroll
                    for (uint m = 0; m < MT; ++m) mf_mma_f32(C[m][t], w, float2(xv[m][0][i], xv[m][1][i]));
                }
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (!ok[m][j]) continue;
            device float* o = out + ulong(slot[m][j]) * p.out_dim;
            #pragma unroll
            for (uint t = 0; t < 2u; ++t) {
                float v = C[m][t].thread_elements()[j];
                if (W1) v = mf_clamped_relu2(v, p.limit);
                if (row_ok[t]) o[row[t]] = v;
            }
        }
    }
}

template <bool W1>
inline void affine2_tile_impl(device const float* x, device const uint* weight, device const bfloat* scales,
                              device const bfloat* biases, device const uint4* tiles, device const uint* slots,
                              device float* out, constant MoEFastParams& p, uint lane, uint2 tgp) {
    const uint4 tile = tiles[tgp.y];
    const uint row0 = tgp.x * 16u, count = tile.z;
    const device uint* we = weight + ulong(tile.x) * p.w_stride;
    const device bfloat* se = scales + ulong(tile.x) * p.s_stride;
    const device bfloat* be = biases + ulong(tile.x) * p.s_stride;
    const device uint* s = slots + tile.y;
    if (count <= 8u) affine2_tile_mma<W1, 1>(x, we, se, be, s, count, out, p, lane, row0);
    else if (count <= 16u) affine2_tile_mma<W1, 2>(x, we, se, be, s, count, out, p, lane, row0);
    else affine2_tile_mma<W1, 3>(x, we, se, be, s, count, out, p, lane, row0);
}

// Indirect grid: (out_dim + 15) / 16 x tiles, 32 threads. Requires in_dim % 64 == 0.
#define MF_MOE_TILE_KERNEL(NAME, W1)                                                             \
    kernel void NAME(device const float* x [[buffer(0)]],                                        \
                     device const uint* weight [[buffer(1)]],                                    \
                     device const bfloat* scales [[buffer(2)]],                                  \
                     device const bfloat* biases [[buffer(3)]],                                  \
                     device const uint4* tiles [[buffer(4)]],                                    \
                     device const uint* slots [[buffer(5)]],                                     \
                     device float* out [[buffer(6)]],                                            \
                     constant MoEFastParams& p [[buffer(7)]],                                    \
                     uint lane [[thread_index_in_simdgroup]],                                    \
                     uint2 tgp [[threadgroup_position_in_grid]]) {                               \
        affine2_tile_impl<W1>(x, weight, scales, biases, tiles, slots, out, p, lane, tgp);       \
    }

MF_MOE_TILE_KERNEL(affine2_w1_tiles, true)
MF_MOE_TILE_KERNEL(affine2_w2_tiles, false)

// The same for MXFP4 experts: 4-bit floats in groups of 32 that share a power-of-two scale, so every decoded weight is exact.
inline float2 mf_fp4_pair(uint a, uint b) {
    const uint2 n = uint2(a, b);
    const ushort2 h = ushort2(((n & 7u) << 9u) | ((n & 8u) << 12u));   // half-precision bits of the value / 2^14
    return float2(as_type<half2>(h));
}

template <bool W1, uint MT>
inline void mxfp4_tile_mma(device const float* x, device const uint* we, device const uchar* se, device const uint* slots,
                           uint count, device float* out, constant MoEFastParams& p, uint lane, uint row0) {
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    const uint n_u32 = p.in_dim >> 3, n_grp = p.in_dim >> 5;
    const uint row[2] = { row0 + fm, row0 + 8u + fm };
    const bool row_ok[2] = { row[0] < p.out_dim, row[1] < p.out_dim };

    uint slot[MT][2];
    uint src[MT][2];
    bool ok[MT][2];
    simdgroup_matrix<float, 8, 8> C[MT][2];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            ok[m][j] = m * 8u + fn + j < count;
            slot[m][j] = slots[ok[m][j] ? m * 8u + fn + j : 0u];
            src[m][j] = (W1 ? slot[m][j] / p.top_k : slot[m][j]) * p.in_dim + 16u * fm;
            C[m][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint k = 0; k < p.in_dim; k += 128u) {
        const bool x_ok = k + 16u * fm < p.in_dim;
        const uint kw = k + 16u * fn;   // a multiple of 32: both halves of this lane share a scale
        uint4 w4[2];
        float sc[2];
        #pragma unroll
        for (uint t = 0; t < 2u; ++t) {
            const bool w_ok = row_ok[t] && kw < p.in_dim;
            w4[t] = *(const device uint4*)(we + ulong(w_ok ? row[t] * n_u32 + (kw >> 3) : 0u));
            sc[t] = w_ok ? 16384.0f * mf_e8m0(uint(se[row[t] * n_grp + (kw >> 5)])) : 0.0f;
        }
        #pragma unroll
        for (uint g = 0; g < 4u; ++g) {
            float4 xv[MT][2];
            #pragma unroll
            for (uint m = 0; m < MT; ++m) {
                #pragma unroll
                for (uint j = 0; j < 2u; ++j)
                    xv[m][j] = (ok[m][j] && x_ok) ? *(const device float4*)(x + src[m][j] + k + 4u * g) : float4(0.0f);
            }
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                const uint sh = 16u * (g & 1u) + 4u * i;
                #pragma unroll
                for (uint t = 0; t < 2u; ++t) {
                    const float2 w = mf_fp4_pair(w4[t][g >> 1] >> sh, w4[t][2u + (g >> 1)] >> sh) * sc[t];
                    #pragma unroll
                    for (uint m = 0; m < MT; ++m) mf_mma_f32(C[m][t], w, float2(xv[m][0][i], xv[m][1][i]));
                }
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (!ok[m][j]) continue;
            device float* o = out + ulong(slot[m][j]) * p.out_dim;
            #pragma unroll
            for (uint t = 0; t < 2u; ++t) {
                float v = C[m][t].thread_elements()[j];
                if (W1) v = mf_clamped_relu2(v, p.limit);
                if (row_ok[t]) o[row[t]] = v;
            }
        }
    }
}

// Indirect grid: (out_dim + 15) / 16 x tiles, 32 threads. Requires in_dim % 32 == 0 and weights aligned to 16 bytes.
#define MF_MXFP4_TILE_KERNEL(NAME, W1)                                                           \
    kernel void NAME(device const float* x [[buffer(0)]],                                        \
                     device const uint* weight [[buffer(1)]],                                    \
                     device const uchar* scales [[buffer(2)]],                                   \
                     device const uint4* tiles [[buffer(4)]],                                    \
                     device const uint* slots [[buffer(5)]],                                     \
                     device float* out [[buffer(6)]],                                            \
                     constant MoEFastParams& p [[buffer(7)]],                                    \
                     uint lane [[thread_index_in_simdgroup]],                                    \
                     uint2 tgp [[threadgroup_position_in_grid]]) {                               \
        const uint4 tile = tiles[tgp.y];                                                         \
        const uint row0 = tgp.x * 16u, count = tile.z;                                           \
        const device uint* we = weight + ulong(tile.x) * p.w_stride;                             \
        const device uchar* se = scales + ulong(tile.x) * p.s_stride;                            \
        const device uint* s = slots + tile.y;                                                   \
        if (count <= 8u) mxfp4_tile_mma<W1, 1>(x, we, se, s, count, out, p, lane, row0);         \
        else if (count <= 16u) mxfp4_tile_mma<W1, 2>(x, we, se, s, count, out, p, lane, row0);   \
        else mxfp4_tile_mma<W1, 3>(x, we, se, s, count, out, p, lane, row0);                     \
    }

MF_MXFP4_TILE_KERNEL(mxfp4_w1_tiles, true)
MF_MXFP4_TILE_KERNEL(mxfp4_w2_tiles, false)

// ---- 11d. Vectorized MXFP4 MoE kernels (adapted from oMLX PR #6729, see the head of this section: bit-twiddled E2M1 -> half4, uint4 loads,
//           bank-conflict-free TG-cached x for W1, and 5-simdgroup fused weighted sum for W2).

inline void mf_acc8_fp4_f4(uint word, float4 lo, float4 hi, thread float4& s) {
    // FP4 E2M1 -> unscaled half (value * 2^-14), exact power-of-2 shift (16384.0f) deferred to scale.
    uint u0 = word;
    ushort4 h0 = ushort4(
        ushort(((u0 & 0x0007u) << 9) | ((u0 & 0x0008u) << 12)),
        ushort(((u0 & 0x0070u) << 5) | ((u0 & 0x0080u) <<  8)),
        ushort(((u0 & 0x0700u) << 1) | ((u0 & 0x0800u) <<  4)),
        ushort(((u0 & 0x7000u) >> 3) |  (u0 & 0x8000u))
    );
    uint u1 = word >> 16;
    ushort4 h1 = ushort4(
        ushort(((u1 & 0x0007u) << 9) | ((u1 & 0x0008u) << 12)),
        ushort(((u1 & 0x0070u) << 5) | ((u1 & 0x0080u) <<  8)),
        ushort(((u1 & 0x0700u) << 1) | ((u1 & 0x0800u) <<  4)),
        ushort(((u1 & 0x7000u) >> 3) |  (u1 & 0x8000u))
    );
    s = fma(lo, float4(as_type<half4>(h0)), s);
    s = fma(hi, float4(as_type<half4>(h1)), s);
}

inline float mf_dot32_fp4_f4(uint4 w,
                             float4 a0, float4 a1, float4 a2, float4 a3,
                             float4 a4, float4 a5, float4 a6, float4 a7) {
    float4 s = float4(0.0f);
    mf_acc8_fp4_f4(w.x, a0, a1, s);
    mf_acc8_fp4_f4(w.y, a2, a3, s);
    mf_acc8_fp4_f4(w.z, a4, a5, s);
    mf_acc8_fp4_f4(w.w, a6, a7, s);
    return (s.x + s.y) + (s.z + s.w);
}

// 4 simdgroups (128 threads), 8 lanes/row, 2 rows/lane-group -> 32 output rows/TG.
// Grid: threadgroups ((out_dim + 31) / 32, n_slots, 1), threads (128, 1, 1).
kernel void mxfp4_relu2_w1_fast(device const float* x [[buffer(0)]],
                                device const uint* weight [[buffer(1)]],
                                device const uchar* scales [[buffer(2)]],
                                device const int* indices [[buffer(3)]],
                                device const float* scores [[buffer(4)]],
                                device float* out [[buffer(5)]],
                                constant MoEParams& p [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint NUM_SG = 4;
    constexpr uint R_PER_LG = 2;
    constexpr uint TGS = NUM_SG * 32;
    constexpr uint ROWS_PER_TG = NUM_SG * 4 * R_PER_LG;  // 32

    const uint slot = tgp.y;
    if (slot >= p.n_slots) return;
    if (scores[slot] == 0.0f) return;

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint lg = lane >> 3;
    const uint rlane = lane & 7u;
    const uint row_base = tgp.x * ROWS_PER_TG + (sg * 4u + lg) * R_PER_LG;
    if (row_base >= p.out_dim) return;

    const uint tok = slot / p.top_k;
    const ulong expert = ulong(indices[slot]);
    const uint n_grp = p.in_dim >> 5;  // in_dim / 32
    const device uint4* w4 = (const device uint4*)(weight + expert * ulong(p.w_stride));
    const device uchar* se = scales + expert * ulong(p.s_stride);

    threadgroup float4 x_sh[24][9];  // padded stride 9 -> bank-conflict-free (3,456 B)
    float acc[R_PER_LG] = {0.0f, 0.0f};

    for (uint g0 = 0; g0 < n_grp; g0 += 24u) {
        const uint ng = min(24u, n_grp - g0);
        const device float4* x4 = (const device float4*)(x + ulong(tok) * p.in_dim + g0 * 32u);
        for (uint idx4 = tid; idx4 < ng * 8u; idx4 += TGS) {
            x_sh[idx4 >> 3][idx4 & 7u] = x4[idx4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint g = rlane; g < ng; g += 8u) {
            const float4 a0 = x_sh[g][0], a1 = x_sh[g][1], a2 = x_sh[g][2], a3 = x_sh[g][3];
            const float4 a4 = x_sh[g][4], a5 = x_sh[g][5], a6 = x_sh[g][6], a7 = x_sh[g][7];
            const uint gg = g0 + g;
            for (uint r = 0; r < R_PER_LG; ++r) {
                const uint row = min(row_base + r, p.out_dim - 1u);
                const ulong idx = ulong(row) * n_grp + gg;
                const uint4 w = w4[idx];
                const float scale = mf_e8m0(uint(se[idx]));
                const float dot = mf_dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
                acc[r] = fma(dot * 16384.0f, scale, acc[r]);
            }
        }
        if (g0 + 24u < n_grp) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float lim = p.limit;
    const float inv_lim = 1.0f / lim;
    for (uint r = 0; r < R_PER_LG; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, ushort(4));
        v += simd_shuffle_xor(v, ushort(2));
        v += simd_shuffle_xor(v, ushort(1));
        if (rlane == 0u && row_base + r < p.out_dim) {
            float z = lim * tanh(v * inv_lim);
            z = z > 0.0f ? z : 0.0f;
            out[ulong(slot) * p.out_dim + row_base + r] = z * z;
        }
    }
}

// 5 simdgroups (160 threads) splitting top_k experts across simdgroups, 2 rows/TG (384 TGs -> full GPU occupancy).
// Grid: threadgroups ((out_dim + 1) / 2, n_tok, 1), threads (160, 1, 1).
kernel void mxfp4_w2_wsum_fast(device const float* h [[buffer(0)]],
                               device const uint* weight [[buffer(1)]],
                               device const uchar* scales [[buffer(2)]],
                               device const int* indices [[buffer(3)]],
                               device const float* scores [[buffer(4)]],
                               device float* out [[buffer(5)]],
                               constant MoEParams& p [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint K_SG = 5;
    constexpr uint R_PER_TG = 2;

    const uint tok = tgp.y;
    const uint row_base = tgp.x * R_PER_TG;
    if (tok >= p.n_tok || row_base >= p.out_dim) return;

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint n_grp = p.in_dim >> 5;

    float acc[R_PER_TG] = {0.0f, 0.0f};
    const uint slot_base = tok * p.top_k;

    for (uint k = sg; k < p.top_k; k += K_SG) {
        const uint slot = slot_base + k;
        const float sc = scores[slot];
        if (sc == 0.0f) continue;
        const ulong expert = ulong(indices[slot]);
        const device float4* h4 = (const device float4*)(h + ulong(slot) * p.in_dim);
        const device uint4* w4 = (const device uint4*)(weight + expert * ulong(p.w_stride));
        const device uchar* se = scales + expert * ulong(p.s_stride);

        for (uint g = lane; g < n_grp; g += 32u) {
            const uint b = g * 8u;
            const float4 a0 = h4[b + 0u], a1 = h4[b + 1u], a2 = h4[b + 2u], a3 = h4[b + 3u];
            const float4 a4 = h4[b + 4u], a5 = h4[b + 5u], a6 = h4[b + 6u], a7 = h4[b + 7u];
            for (uint r = 0; r < R_PER_TG; ++r) {
                const uint row = min(row_base + r, p.out_dim - 1u);
                const ulong idx = ulong(row) * n_grp + g;
                const uint4 w = w4[idx];
                const float scale = mf_e8m0(uint(se[idx]));
                const float dot = mf_dot32_fp4_f4(w, a0, a1, a2, a3, a4, a5, a6, a7);
                acc[r] = fma((dot * 16384.0f) * scale, sc, acc[r]);
            }
        }
    }

    threadgroup float sg_partial[K_SG][R_PER_TG];
    for (uint r = 0; r < R_PER_TG; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) sg_partial[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < R_PER_TG && row_base + lane < p.out_dim) {
        float total = 0.0f;
        for (uint s = 0; s < K_SG; ++s) total += sg_partial[s][lane];
        out[ulong(tok) * p.out_dim + row_base + lane] = total;
    }
}

// ---------------------------------------------------------------------------------------------
// 12. Walsh-Hadamard rotated 2-bit oQh2 MoE kernels (NemoChonk-Flash-422B-A24B-MLX-oQh2)
//     - Zero-TG-memory, zero-barrier simdgroup block-256 Walsh-Hadamard + sign multiply
//     - Fast 2-bit oQh2 W1 (+ clamped ReLU2, dead-neuron rscale skip & optional pruned scatter)
//     - Fast 2-bit oQh2 W2 (expert-grouped partial dots -> existing moe_wsum_rms_norm)
// ---------------------------------------------------------------------------------------------

struct OqhHadamardParams {
    uint rows;
    uint dim;      // multiple of 256
    uint has_scores;
};

// In-place safe signed block-256 Walsh-Hadamard transform:
//   out[r, b*256 .. b*256+255] = H_256(x[r, b*256 ..] * signs[b*256 ..]) / 16.
// 1 simdgroup (32 lanes x 8 floats) per 256-block, 4 simdgroups (128 threads) per TG.
// Skips zero-score MoE slots early when has_scores != 0 (saves 50%+ bandwidth under dynamic top-p!).
// Grid: threadgroups ((dim / 256 + 3) / 4, rows, 1), threads (128, 1, 1).
kernel void oqh_hadamard_256(device const float* x [[buffer(0)]],
                             device const bfloat* signs [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant OqhHadamardParams& p [[buffer(3)]],
                             device const float* scores [[buffer(4)]],
                             device const int* indices [[buffer(5)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint row = tgp.y;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint blk = tgp.x * 4u + sg;
    const uint n_blk = p.dim >> 8;
    if (row >= p.rows || blk >= n_blk) return;
    if ((p.has_scores & 1u) != 0u && scores[row] == 0.0f) return;
    if ((p.has_scores & 2u) != 0u && indices[row] < 0) return;

    const uint blk_off = blk * 256u + lane * 8u;
    const ulong off = ulong(row) * p.dim + blk_off;
    const float4 a0 = *(const device float4*)(x + off);
    const float4 a1 = *(const device float4*)(x + off + 4u);
    const float4 s0 = float4(*(const device bfloat4*)(signs + blk_off));
    const float4 s1 = float4(*(const device bfloat4*)(signs + blk_off + 4u));

    float v[8] = {
        a0.x * s0.x, a0.y * s0.y, a0.z * s0.z, a0.w * s0.w,
        a1.x * s1.x, a1.y * s1.y, a1.z * s1.z, a1.w * s1.w
    };

    // Stages h = 1, 2, 4 (in-register butterfly)
    for (uint j = 0; j < 8u; j += 2u) {
        const float u = v[j], w = v[j + 1u];
        v[j] = u + w; v[j + 1u] = u - w;
    }
    for (uint b = 0; b < 8u; b += 4u) {
        for (uint j = 0; j < 2u; ++j) {
            const float u = v[b + j], w = v[b + j + 2u];
            v[b + j] = u + w; v[b + j + 2u] = u - w;
        }
    }
    for (uint j = 0; j < 4u; ++j) {
        const float u = v[j], w = v[j + 4u];
        v[j] = u + w; v[j + 4u] = u - w;
    }

    // Stages h = 8, 16, 32, 64, 128 (warp shuffle butterfly, zero barriers)
    for (uint j = 0; j < 8u; ++j) {
        float xj = v[j];
        float peer;
        peer = simd_shuffle_xor(xj,  1u); xj = ((lane &  1u) == 0u) ? (xj + peer) : (peer - xj);
        peer = simd_shuffle_xor(xj,  2u); xj = ((lane &  2u) == 0u) ? (xj + peer) : (peer - xj);
        peer = simd_shuffle_xor(xj,  4u); xj = ((lane &  4u) == 0u) ? (xj + peer) : (peer - xj);
        peer = simd_shuffle_xor(xj,  8u); xj = ((lane &  8u) == 0u) ? (xj + peer) : (peer - xj);
        peer = simd_shuffle_xor(xj, 16u); xj = ((lane & 16u) == 0u) ? (xj + peer) : (peer - xj);
        v[j] = xj * 0.0625f;  // 1 / sqrt(256)
    }

    *(device float4*)(out + off)      = float4(v[0], v[1], v[2], v[3]);
    *(device float4*)(out + off + 4u) = float4(v[4], v[5], v[6], v[7]);
}

// FP16-I/O in-place safe signed block-256 Walsh-Hadamard transform (exact FP32 butterfly, half4 load/store).
// Halves moeH R/W bandwidth under fastHalfMath; |H_256(y)/16| <= 4096 << 65504 for clamped-ReLU2 y in [0, 256].
kernel void oqh_hadamard_256_h(device const half* x [[buffer(0)]],
                               device const bfloat* signs [[buffer(1)]],
                               device half* out [[buffer(2)]],
                               constant OqhHadamardParams& p [[buffer(3)]],
                               device const float* scores [[buffer(4)]],
                               device const int* indices [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint row = tgp.y;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint blk = tgp.x * 4u + sg;
    const uint n_blk = p.dim >> 8;
    if (row >= p.rows || blk >= n_blk) return;
    if ((p.has_scores & 1u) != 0u && scores[row] == 0.0f) return;
    if ((p.has_scores & 2u) != 0u && indices[row] < 0) return;

    const uint blk_off = blk * 256u + lane * 8u;
    const ulong off = ulong(row) * p.dim + blk_off;
    const float4 a0 = float4(*(const device half4*)(x + off));
    const float4 a1 = float4(*(const device half4*)(x + off + 4u));
    const float4 s0 = float4(*(const device bfloat4*)(signs + blk_off));
    const float4 s1 = float4(*(const device bfloat4*)(signs + blk_off + 4u));

    float v[8] = {
        a0.x * s0.x, a0.y * s0.y, a0.z * s0.z, a0.w * s0.w,
        a1.x * s1.x, a1.y * s1.y, a1.z * s1.z, a1.w * s1.w
    };

    for (uint j = 0; j < 8u; j += 2u) {
        const float u = v[j], w = v[j + 1u];
        v[j] = u + w; v[j + 1u] = u - w;
    }
    for (uint b = 0; b < 8u; b += 4u) {
        for (uint j = 0; j < 2u; ++j) {
            const float u = v[b + j], w = v[b + j + 2u];
            v[b + j] = u + w; v[b + j + 2u] = u - w;
        }
    }
    for (uint j = 0; j < 4u; ++j) {
        const float u = v[j], w = v[j + 4u];
        v[j] = u + w; v[j + 4u] = u - w;
    }

    for (uint j = 0; j < 8u; ++j) {
        float xj = v[j];
        float peer;
        peer = simd_shuffle_xor(xj,  1u); xj = ((lane &  1u) == 0u) ? (xj + peer) : (peer - xj);
        peer = simd_shuffle_xor(xj,  2u); xj = ((lane &  2u) == 0u) ? (xj + peer) : (peer - xj);
        peer = simd_shuffle_xor(xj,  4u); xj = ((lane &  4u) == 0u) ? (xj + peer) : (peer - xj);
        peer = simd_shuffle_xor(xj,  8u); xj = ((lane &  8u) == 0u) ? (xj + peer) : (peer - xj);
        peer = simd_shuffle_xor(xj, 16u); xj = ((lane & 16u) == 0u) ? (xj + peer) : (peer - xj);
        v[j] = xj * 0.0625f;
    }

    *(device half4*)(out + off)      = half4(v[0], v[1], v[2], v[3]);
    *(device half4*)(out + off + 4u) = half4(v[4], v[5], v[6], v[7]);
}

// Fast in-encoder zero-fill for pruned-W1 MoE hidden buffer.
kernel void zero_f32(device float* out [[buffer(0)]],
                     constant EltwiseParams& p [[buffer(1)]],
                     uint idx [[thread_position_in_grid]]) {
    const uint base = idx * 4u;
    if (base + 4u <= p.count) {
        *(device float4*)(out + base) = float4(0.0f);
    } else {
        for (uint i = base; i < p.count; ++i) out[i] = 0.0f;
    }
}

struct OqhMoEParams {
    uint in_dim;          // W1: L=1536; W2: I=7168 (multiple of 256)
    uint out_dim;         // W1: full I=7168 (output stride); W2: L=1536
    uint packed_rows;     // W1: M_alive_max when pruned else out_dim; W2: out_dim
    uint top_k;
    uint n_slots;         // n_tok * top_k
    float limit;          // clamp scale (W1 only)
    uint w_stride;        // per-expert stride of `weight` in uint32 elements (hot slab)
    uint rs_stride;       // per-expert stride of `rscale` in bfloat elements (hot slab)
    uint idx_stride;      // per-expert stride of `row_idx` in ushort elements (0 when unpruned)
    uint n_tok;
    uint grouped;         // 1 -> moe_expert_group; 0 -> one unit per slot
    uint pruned;          // 1 -> scatter W1 via row_idx (0xFFFF = padding); 0 -> dense rows
    uint hot_slots;       // slot >= hot_slots addresses the shared cold slab at (slot - hot_slots)
    uint cold_w_stride;   // per-slot stride in shared cold slab (uint32)
    uint cold_rs_stride;  // per-slot stride in shared cold slab (bfloat)
    uint cold_idx_stride; // per-slot stride in shared cold slab (ushort)
    uint half_h;          // 1 -> moeH stored as FP16 (halfMath only, 0 extra RAM); 0 -> FP32
};

inline uint mf_oqh_unit(uint u, constant OqhMoEParams& p, device const int* indices,
                        device const float* scores, device const int* g_hdr, device const int* g_expert,
                        device const int* g_count, thread ulong& e) {
    if (p.grouped != 0u) {
        if (int(u) >= g_hdr[0]) return 0u;
        e = ulong(g_expert[u]);
        return uint(g_count[u]);
    }
    if (u >= p.n_slots || scores[u] == 0.0f) return 0u;
    const int raw_e = indices[u];
    if (raw_e < 0) return 0u;
    e = ulong(raw_e);
    return 1u;
}

inline uint mf_oqh_member(uint u, uint j, constant OqhMoEParams& p, device const int* g_members) {
    return p.grouped != 0u ? uint(g_members[u * p.n_tok + j]) : u;
}

// Half-precision 2-bit dot for oQh2 (2x ALU throughput on Apple M4; activations scaled by 1/64 in half to prevent
// overflow on clamped-ReLU2 values up to 256 -> Hadamard <= 4096, rescaled cleanly in FP32 epilogue).
struct MfX2H { half4 t0, t1, t2, t3; float xsum; };
inline MfX2H mf_x2h_prep(half4 a0, half4 a1, half4 a2, half4 a3) {
    MfX2H r;
    r.t0 = half4(a0.x, a1.x, a2.x, a3.x);
    r.t1 = half4(a0.y, a1.y, a2.y, a3.y) * half(0.25h);
    r.t2 = half4(a0.z, a1.z, a2.z, a3.z) * half(0.0625h);
    r.t3 = half4(a0.w, a1.w, a2.w, a3.w) * half(0.015625h);
    const float4 as = (float4(a0) + float4(a1)) + (float4(a2) + float4(a3));
    r.xsum = (as.x + as.y) + (as.z + as.w);
    return r;
}
inline float mf_dot2_fast_h(uint w, thread const MfX2H& x) {
    half4 d = x.t0 * half4(as_type<uchar4>(w & 0x03030303u));
    d = fma(x.t1, half4(as_type<uchar4>(w & 0x0c0c0c0cu)), d);
    d = fma(x.t2, half4(as_type<uchar4>(w & 0x30303030u)), d);
    d = fma(x.t3, half4(as_type<uchar4>(w & 0xc0c0c0c0u)), d);
    return float((d.x + d.y) + (d.z + d.w));
}

inline float mf_dot2_f32_t4(uint w, float4 t0, float4 t1, float4 t2, float4 t3) {
    float4 d = t0 * float4(as_type<uchar4>(w & 0x03030303u));
    d = fma(t1, float4(as_type<uchar4>(w & 0x0c0c0c0cu)), d);
    d = fma(t2, float4(as_type<uchar4>(w & 0x30303030u)), d);
    d = fma(t3, float4(as_type<uchar4>(w & 0xc0c0c0c0u)), d);
    return (d.x + d.y) + (d.z + d.w);
}

// Fast oQh2 W1 (+ clamped ReLU2): 100% exact FP32, 4 SIMD groups (128 threads), 64 rows/TG (4 passes x 4 rows/SG),
// pre-transposed TG tiles (`float4 x_t[2][32][4]` = 4 KB -> full occupancy, zero precision loss, skips tanh when v <= 0),
// dead-neuron rscale skip (|rscale| < 2^-15), optional pruned scatter via row_idx, and dual-slab addressing.
// Grid: threadgroups (ceil(packed_rows / 64), n_units, 1); 128 threads.
template <uint MC, uint PASSES = 4>
inline void oqh2_w1_chunk(device const float* x, device const uint* we, device const bfloat* rse,
                          device const ushort* ridx, device float* out, constant OqhMoEParams& p,
                          thread const uint* slot, uint tid, uint sg, uint lane, uint tg_row0,
                          threadgroup float4 (*x_t)[32][4], threadgroup float (*x_s)[32]) {
    constexpr uint R = 4;
    constexpr float DEAD_EPS = 3.0517578125e-5f;

    const uint n_u32 = p.in_dim >> 4;
    const device float4* xr4[MC];
    for (uint m = 0; m < MC; ++m) xr4[m] = (const device float4*)(x + ulong(slot[m] / p.top_k) * p.in_dim);

    uint act_mask[PASSES];
    for (uint pass = 0; pass < PASSES; ++pass) {
        const uint row0 = tg_row0 + (pass * 4u + sg) * R;
        uint active = 0u;
        for (uint r = 0; r < R; ++r) {
            const uint row = row0 + r;
            if (row < p.packed_rows) {
                const ushort dr = (p.pruned != 0u) ? ridx[row] : ushort(row);
                const float rv = float(rse[row]);
                if (dr != 0xFFFFu && fabs(rv) >= DEAD_EPS) active |= (1u << r);
            }
        }
        act_mask[pass] = active;
    }

    float acc[PASSES][MC][R];
    float xtot[MC];
    for (uint m = 0; m < MC; ++m) {
        xtot[m] = 0.0f;
        for (uint pass = 0; pass < PASSES; ++pass)
            for (uint r = 0; r < R; ++r) acc[pass][m][r] = 0.0f;
    }

    for (uint pk0 = 0; pk0 < n_u32; pk0 += 32u) {
        const uint tile = min(32u, n_u32 - pk0);
        for (uint idx = tid; idx < MC * tile; idx += 128u) {
            const uint m = idx / tile;
            const uint u = idx % tile;
            const uint pk = pk0 + u;
            const float4 a0 = xr4[m][pk * 4u + 0u];
            const float4 a1 = xr4[m][pk * 4u + 1u];
            const float4 a2 = xr4[m][pk * 4u + 2u];
            const float4 a3 = xr4[m][pk * 4u + 3u];
            x_t[m][u][0] = float4(a0.x, a1.x, a2.x, a3.x);
            x_t[m][u][1] = float4(a0.y, a1.y, a2.y, a3.y) * 0.25f;
            x_t[m][u][2] = float4(a0.z, a1.z, a2.z, a3.z) * 0.0625f;
            x_t[m][u][3] = float4(a0.w, a1.w, a2.w, a3.w) * 0.015625f;
            const float4 s = (a0 + a1) + (a2 + a3);
            x_s[m][u] = (s.x + s.y) + (s.z + s.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < tile) {
            const uint pk = pk0 + lane;
            for (uint m = 0; m < MC; ++m) xtot[m] += x_s[m][lane];
            for (uint pass = 0; pass < PASSES; ++pass) {
                const uint active = act_mask[pass];
                if (active == 0u) continue;
                const uint row0 = tg_row0 + (pass * 4u + sg) * R;
                uint w[R];
                for (uint r = 0; r < R; ++r) {
                    w[r] = ((active & (1u << r)) != 0u) ? we[ulong(row0 + r) * n_u32 + pk] : 0u;
                }
                for (uint m = 0; m < MC; ++m) {
                    const float4 t0 = x_t[m][lane][0], t1 = x_t[m][lane][1], t2 = x_t[m][lane][2], t3 = x_t[m][lane][3];
                    for (uint r = 0; r < R; ++r) {
                        if ((active & (1u << r)) != 0u) acc[pass][m][r] += mf_dot2_f32_t4(w[r], t0, t1, t2, t3);
                    }
                }
            }
        }
        if (pk0 + 32u < n_u32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float lim = p.limit;
    const float inv_lim = 1.0f / p.limit;
    float xs[MC];
    for (uint m = 0; m < MC; ++m) xs[m] = simd_sum(xtot[m]);
    for (uint pass = 0; pass < PASSES; ++pass) {
        const uint row0 = tg_row0 + (pass * 4u + sg) * R;
        const uint active = act_mask[pass];
        if (active == 0u) {
            if (p.pruned == 0u && lane == 0u) {
                for (uint m = 0; m < MC; ++m)
                    for (uint r = 0; r < R; ++r)
                        if (row0 + r < p.out_dim) out[ulong(slot[m]) * p.out_dim + row0 + r] = 0.0f;
            }
            continue;
        }
        for (uint m = 0; m < MC; ++m) {
            for (uint r = 0; r < R; ++r) {
                if ((active & (1u << r)) == 0u) {
                    if (p.pruned == 0u && lane == 0u && row0 + r < p.out_dim) {
                        out[ulong(slot[m]) * p.out_dim + row0 + r] = 0.0f;
                    }
                    continue;
                }
                const float d = simd_sum(acc[pass][m][r]);
                if (lane == 0u) {
                    const uint row = row0 + r;
                    const ushort dr = (p.pruned != 0u) ? ridx[row] : ushort(row);
                    const float v = float(rse[row]) * fma(-1.5f, xs[m], d);
                    float y = 0.0f;
                    if (v > 0.0f) {
                        const float z = lim * tanh(v * inv_lim);
                        y = z * z;
                    }
                    out[ulong(slot[m]) * p.out_dim + dr] = y;
                }
            }
        }
    }
}

kernel void oqh2_w1_fast(device const float* x [[buffer(0)]],
                         device const uint* weight [[buffer(1)]],
                         device const bfloat* rscale [[buffer(2)]],
                         device const ushort* row_idx [[buffer(3)]],
                         device const int* indices [[buffer(4)]],
                         device const float* scores [[buffer(5)]],
                         device float* out [[buffer(6)]],
                         constant OqhMoEParams& p [[buffer(7)]],
                         device const int* g_hdr [[buffer(8)]],
                         device const int* g_expert [[buffer(9)]],
                         device const int* g_count [[buffer(10)]],
                         device const int* g_members [[buffer(11)]],
                         device const uint* cold_weight [[buffer(12)]],
                         device const bfloat* cold_rscale [[buffer(13)]],
                         device const ushort* cold_row_idx [[buffer(14)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_oqh_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    const uint tg_row0 = tgp.x * 64u;
    if (tg_row0 >= p.packed_rows) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const bool is_cold = (e >= ulong(p.hot_slots));
    const ulong slot_e = is_cold ? (e - ulong(p.hot_slots)) : e;
    const device uint* we = (is_cold ? cold_weight : weight) + slot_e * ulong(is_cold ? p.cold_w_stride : p.w_stride);
    const device bfloat* rse = (is_cold ? cold_rscale : rscale) + slot_e * ulong(is_cold ? p.cold_rs_stride : p.rs_stride);
    const device ushort* ridx = (is_cold ? cold_row_idx : row_idx) + slot_e * ulong(is_cold ? p.cold_idx_stride : p.idx_stride);
    threadgroup float4 x_t[2][32][4];   // 4 KB exact FP32 TG scratch -> max occupancy!
    threadgroup float x_s[2][32];       // 256 B
    uint m0 = 0;
    for (; m0 + 2u <= nm; m0 += 2u) {
        const uint slot[2] = {mf_oqh_member(u, m0, p, g_members), mf_oqh_member(u, m0 + 1u, p, g_members)};
        oqh2_w1_chunk<2>(x, we, rse, ridx, out, p, slot, tid, sg, lane, tg_row0, x_t, x_s);
        if (m0 + 2u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 < nm) {
        const uint slot[1] = {mf_oqh_member(u, m0, p, g_members)};
        oqh2_w1_chunk<1>(x, we, rse, ridx, out, p, slot, tid, sg, lane, tg_row0, x_t, x_s);
    }
}

// Fast oQh2 W2: 100% exact FP32, 4 SIMD groups (128 threads), 16 rows/TG, pre-transposed float4 h_t tiles (4 KB).
// Grid: threadgroups (ceil(OUT / 16), n_units, 1); 128 threads.
template <uint MC>
inline void oqh2_w2_chunk(device const float* h, device const uint* we, device const bfloat* rse,
                          device float* part, constant OqhMoEParams& p,
                          thread const uint* slot, uint tid, uint lane, uint row0,
                          threadgroup float4 (*h_t)[32][4], threadgroup float (*h_s)[32]) {
    constexpr uint R = 4;
    const uint n_u32 = p.in_dim >> 4;
    const device float4* hr4[MC];
    for (uint m = 0; m < MC; ++m) hr4[m] = (const device float4*)(h + ulong(slot[m]) * p.in_dim);

    float acc[MC][R];
    float xtot[MC];
    for (uint m = 0; m < MC; ++m) {
        xtot[m] = 0.0f;
        for (uint r = 0; r < R; ++r) acc[m][r] = 0.0f;
    }

    const bool valid_sg = row0 < p.out_dim;
    for (uint pk0 = 0; pk0 < n_u32; pk0 += 32u) {
        const uint tile = min(32u, n_u32 - pk0);
        for (uint idx = tid; idx < MC * tile; idx += 128u) {
            const uint m = idx / tile;
            const uint u = idx % tile;
            const uint pk = pk0 + u;
            const float4 a0 = hr4[m][pk * 4u + 0u];
            const float4 a1 = hr4[m][pk * 4u + 1u];
            const float4 a2 = hr4[m][pk * 4u + 2u];
            const float4 a3 = hr4[m][pk * 4u + 3u];
            h_t[m][u][0] = float4(a0.x, a1.x, a2.x, a3.x);
            h_t[m][u][1] = float4(a0.y, a1.y, a2.y, a3.y) * 0.25f;
            h_t[m][u][2] = float4(a0.z, a1.z, a2.z, a3.z) * 0.0625f;
            h_t[m][u][3] = float4(a0.w, a1.w, a2.w, a3.w) * 0.015625f;
            const float4 s = (a0 + a1) + (a2 + a3);
            h_s[m][u] = (s.x + s.y) + (s.z + s.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_sg && lane < tile) {
            const uint pk = pk0 + lane;
            uint w[R];
            for (uint r = 0; r < R; ++r) {
                const uint row = min(row0 + r, p.out_dim - 1u);
                w[r] = we[ulong(row) * n_u32 + pk];
            }
            for (uint m = 0; m < MC; ++m) {
                const float4 t0 = h_t[m][lane][0], t1 = h_t[m][lane][1], t2 = h_t[m][lane][2], t3 = h_t[m][lane][3];
                xtot[m] += h_s[m][lane];
                for (uint r = 0; r < R; ++r) acc[m][r] += mf_dot2_f32_t4(w[r], t0, t1, t2, t3);
            }
        }
        if (pk0 + 32u < n_u32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!valid_sg) return;
    for (uint m = 0; m < MC; ++m) {
        const float xs = simd_sum(xtot[m]);
        for (uint r = 0; r < R; ++r) {
            const float d = simd_sum(acc[m][r]);
            if (lane == 0u && row0 + r < p.out_dim) {
                part[ulong(slot[m]) * p.out_dim + row0 + r] = float(rse[row0 + r]) * fma(-1.5f, xs, d);
            }
        }
    }
}

kernel void oqh2_w2_fast(device const float* h [[buffer(0)]],
                         device const uint* weight [[buffer(1)]],
                         device const bfloat* rscale [[buffer(2)]],
                         device const int* indices [[buffer(3)]],
                         device const float* scores [[buffer(4)]],
                         device float* part [[buffer(5)]],
                         constant OqhMoEParams& p [[buffer(6)]],
                         device const int* g_hdr [[buffer(7)]],
                         device const int* g_expert [[buffer(8)]],
                         device const int* g_count [[buffer(9)]],
                         device const int* g_members [[buffer(10)]],
                         device const uint* cold_weight [[buffer(11)]],
                         device const bfloat* cold_rscale [[buffer(12)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_oqh_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    if (tgp.x * 16u >= p.out_dim) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint row0 = (tgp.x * 4u + sg) * 4u;
    const bool is_cold = (e >= ulong(p.hot_slots));
    const ulong slot_e = is_cold ? (e - ulong(p.hot_slots)) : e;
    const device uint* we = (is_cold ? cold_weight : weight) + slot_e * ulong(is_cold ? p.cold_w_stride : p.w_stride);
    const device bfloat* rse = (is_cold ? cold_rscale : rscale) + slot_e * ulong(is_cold ? p.cold_rs_stride : p.rs_stride);
    threadgroup float4 h_t[2][32][4];   // 4 KB exact FP32 TG scratch
    threadgroup float h_s[2][32];       // 256 B
    uint m0 = 0;
    for (; m0 + 2u <= nm; m0 += 2u) {
        const uint slot[2] = {mf_oqh_member(u, m0, p, g_members), mf_oqh_member(u, m0 + 1u, p, g_members)};
        oqh2_w2_chunk<2>(h, we, rse, part, p, slot, tid, lane, row0, h_t, h_s);
        if (m0 + 2u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 < nm) {
        const uint slot[1] = {mf_oqh_member(u, m0, p, g_members)};
        oqh2_w2_chunk<1>(h, we, rse, part, p, slot, tid, lane, row0, h_t, h_s);
    }
}

// Hoisted-bias FP16-dot single-pass (R=4, 16 rows/TG) oQh2 W1 vector path for nm <= 2:
// Hoists -1.5f * xsum (accumulated in exact FP32) out of the pk loop -> ZERO fp16 subs inside the inner loop,
// with NO /64 activation scaling (zero FP16 subnormal flush) and ~2.25 KB TG memory.
template <uint MC>
inline void oqh2_w1_chunk_h(device const float* x, device const uint* we, device const bfloat* rse,
                            device const ushort* ridx, device float* out, constant OqhMoEParams& p,
                            thread const uint* slot, uint count, uint tid, uint lane, uint row0,
                            threadgroup half4 (*x_t)[32][4], threadgroup float (*x_s)[32]) {
    constexpr uint R = 4;
    constexpr float DEAD_EPS = 3.0517578125e-5f;
    const uint n_u32 = p.in_dim >> 4;
    const device float4* xr4[MC];
    for (uint m = 0; m < MC; ++m) xr4[m] = (const device float4*)(x + ulong(slot[m] / p.top_k) * p.in_dim);

    uint active = 0u;
    for (uint r = 0; r < R; ++r) {
        const uint row = row0 + r;
        if (row < p.packed_rows) {
            const ushort dr = (p.pruned != 0u) ? ridx[row] : ushort(row);
            const float rv = float(rse[row]);
            if (dr != 0xFFFFu && fabs(rv) >= DEAD_EPS) active |= (1u << r);
        }
    }

    float acc[MC][R];
    float xtot[MC];
    for (uint m = 0; m < MC; ++m) {
        xtot[m] = 0.0f;
        for (uint r = 0; r < R; ++r) acc[m][r] = 0.0f;
    }

    for (uint pk0 = 0; pk0 < n_u32; pk0 += 32u) {
        const uint tile = min(32u, n_u32 - pk0);
        for (uint idx = tid; idx < MC * tile; idx += 128u) {
            const uint m = idx / tile;
            const uint uu = idx % tile;
            const uint pk = pk0 + uu;
            const float4 a0 = xr4[m][pk * 4u + 0u];
            const float4 a1 = xr4[m][pk * 4u + 1u];
            const float4 a2 = xr4[m][pk * 4u + 2u];
            const float4 a3 = xr4[m][pk * 4u + 3u];
            x_t[m][uu][0] = half4(a0.x, a1.x, a2.x, a3.x);
            x_t[m][uu][1] = half4(a0.y, a1.y, a2.y, a3.y);
            x_t[m][uu][2] = half4(a0.z, a1.z, a2.z, a3.z);
            x_t[m][uu][3] = half4(a0.w, a1.w, a2.w, a3.w);
            const float4 s = (a0 + a1) + (a2 + a3);
            x_s[m][uu] = (s.x + s.y) + (s.z + s.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active != 0u && lane < tile) {
            const uint pk = pk0 + lane;
            for (uint m = 0; m < MC; ++m) xtot[m] += x_s[m][lane];
            for (uint r = 0; r < R; ++r) {
                if ((active & (1u << r)) == 0u) continue;
                const uint wv = we[ulong(row0 + r) * n_u32 + pk];
                const half4 q0 = half4(as_type<uchar4>(wv & 0x03030303u));
                const half4 q1 = half4(as_type<uchar4>((wv >> 2u) & 0x03030303u));
                const half4 q2 = half4(as_type<uchar4>((wv >> 4u) & 0x03030303u));
                const half4 q3 = half4(as_type<uchar4>((wv >> 6u) & 0x03030303u));
                for (uint m = 0; m < MC; ++m) {
                    half4 d = q0 * x_t[m][lane][0];
                    d = fma(q1, x_t[m][lane][1], d);
                    d = fma(q2, x_t[m][lane][2], d);
                    d = fma(q3, x_t[m][lane][3], d);
                    acc[m][r] += float((d.x + d.y) + (d.z + d.w));
                }
            }
        }
        if (pk0 + 32u < n_u32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float lim = p.limit, inv_lim = 1.0f / p.limit;
    if (active == 0u) {
        if (p.pruned == 0u && lane == 0u) {
            if (p.half_h != 0u) {
                device half* hout = (device half*)out;
                for (uint m = 0; m < count; ++m)
                    for (uint r = 0; r < R; ++r)
                        if (row0 + r < p.out_dim) hout[ulong(slot[m]) * p.out_dim + row0 + r] = half(0.0h);
            } else {
                for (uint m = 0; m < count; ++m)
                    for (uint r = 0; r < R; ++r)
                        if (row0 + r < p.out_dim) out[ulong(slot[m]) * p.out_dim + row0 + r] = 0.0f;
            }
        }
        return;
    }
    for (uint m = 0; m < count; ++m) {
        const float xs = simd_sum(xtot[m]);
        for (uint r = 0; r < R; ++r) {
            if ((active & (1u << r)) == 0u) {
                if (p.pruned == 0u && lane == 0u && row0 + r < p.out_dim) {
                    if (p.half_h != 0u) ((device half*)out)[ulong(slot[m]) * p.out_dim + row0 + r] = half(0.0h);
                    else out[ulong(slot[m]) * p.out_dim + row0 + r] = 0.0f;
                }
                continue;
            }
            const float d = simd_sum(acc[m][r]);
            if (lane == 0u) {
                const uint row = row0 + r;
                const ushort dr = (p.pruned != 0u) ? ridx[row] : ushort(row);
                const float v = float(rse[row]) * fma(-1.5f, xs, d);
                float y = 0.0f;
                if (v > 0.0f) { const float z = lim * tanh(v * inv_lim); y = z * z; }
                if (p.half_h != 0u) ((device half*)out)[ulong(slot[m]) * p.out_dim + dr] = half(y);
                else out[ulong(slot[m]) * p.out_dim + dr] = y;
            }
        }
    }
}

kernel void oqh2_w1_fast_h(device const float* x [[buffer(0)]],
                           device const uint* weight [[buffer(1)]],
                           device const bfloat* rscale [[buffer(2)]],
                           device const ushort* row_idx [[buffer(3)]],
                           device const int* indices [[buffer(4)]],
                           device const float* scores [[buffer(5)]],
                           device float* out [[buffer(6)]],
                           constant OqhMoEParams& p [[buffer(7)]],
                           device const int* g_hdr [[buffer(8)]],
                           device const int* g_expert [[buffer(9)]],
                           device const int* g_count [[buffer(10)]],
                           device const int* g_members [[buffer(11)]],
                           device const uint* cold_weight [[buffer(12)]],
                           device const bfloat* cold_rscale [[buffer(13)]],
                           device const ushort* cold_row_idx [[buffer(14)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_oqh_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    if (tgp.x * 16u >= p.packed_rows) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint row0 = (tgp.x * 4u + sg) * 4u;
    const bool is_cold = (e >= ulong(p.hot_slots));
    const ulong slot_e = is_cold ? (e - ulong(p.hot_slots)) : e;
    const device uint* we = (is_cold ? cold_weight : weight) + slot_e * ulong(is_cold ? p.cold_w_stride : p.w_stride);
    const device bfloat* rse = (is_cold ? cold_rscale : rscale) + slot_e * ulong(is_cold ? p.cold_rs_stride : p.rs_stride);
    const device ushort* ridx = (is_cold ? cold_row_idx : row_idx) + slot_e * ulong(is_cold ? p.cold_idx_stride : p.idx_stride);
    threadgroup half4 x_t[2][32][4];  // 2 KB half4 TG scratch
    threadgroup float x_s[2][32];     // 256 B FP32 tile sum
    uint m0 = 0;
    for (; m0 + 2u <= nm; m0 += 2u) {
        const uint slot[2] = {mf_oqh_member(u, m0, p, g_members), mf_oqh_member(u, m0 + 1u, p, g_members)};
        oqh2_w1_chunk_h<2>(x, we, rse, ridx, out, p, slot, 2u, tid, lane, row0, x_t, x_s);
        if (m0 + 2u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 < nm) {
        const uint slot[1] = {mf_oqh_member(u, m0, p, g_members)};
        oqh2_w1_chunk_h<1>(x, we, rse, ridx, out, p, slot, 1u, tid, lane, row0, x_t, x_s);
    }
}

// Metal 3 transposed-fragment qmv_mma FP16->FP32 AMX 2-bit oQh2 W1 (BN=16, BK=128, WK=4, hoisted -513.5*xsum -> ZERO fp16 subs inside loop!).
kernel void oqh2_w1_fast_h_mc4(device const float* x [[buffer(0)]],
                               device const uint* weight [[buffer(1)]],
                               device const bfloat* rscale [[buffer(2)]],
                               device const ushort* row_idx [[buffer(3)]],
                               device const int* indices [[buffer(4)]],
                               device const float* scores [[buffer(5)]],
                               device float* out [[buffer(6)]],
                               constant OqhMoEParams& p [[buffer(7)]],
                               device const int* g_hdr [[buffer(8)]],
                               device const int* g_expert [[buffer(9)]],
                               device const int* g_count [[buffer(10)]],
                               device const int* g_members [[buffer(11)]],
                               device const uint* cold_weight [[buffer(12)]],
                               device const bfloat* cold_rscale [[buffer(13)]],
                               device const ushort* cold_row_idx [[buffer(14)]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    constexpr float DEAD_EPS = 3.0517578125e-5f;
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_oqh_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    const uint y_col = tgp.x * 16u;
    if (y_col >= p.packed_rows) return;

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));

    const bool is_cold = (e >= ulong(p.hot_slots));
    const ulong slot_e = is_cold ? (e - ulong(p.hot_slots)) : e;
    const device uint* we = (is_cold ? cold_weight : weight) + slot_e * ulong(is_cold ? p.cold_w_stride : p.w_stride);
    const device bfloat* rse = (is_cold ? cold_rscale : rscale) + slot_e * ulong(is_cold ? p.cold_rs_stride : p.rs_stride);
    const device ushort* ridx = (is_cold ? cold_row_idx : row_idx) + slot_e * ulong(is_cold ? p.cold_idx_stride : p.idx_stride);

    // Hybrid uniform-nm dispatch: nm <= 2 uses centered half4 vector path (no /64 subnormal flush, matches AMX!),
    // while nm >= 3 uses 1-pass BM=8 AMX qmv_mma! Both share the same 16 rows/TG, 128-thread grid & 2 KB TG scratch.
    threadgroup union {
        struct {
            half4 x_t[2][32][4];
            float x_s[2][32];
        } vec;
        float Ps[(WK - 1u) * TN * 2u * 32u];
    } sh;
    if (nm <= 2u) {
        const uint tid = sg * 32u + lane;
        const uint row0 = (tgp.x * 4u + sg) * 4u;
        if (nm == 2u) {
            const uint slot[2] = {mf_oqh_member(u, 0u, p, g_members), mf_oqh_member(u, 1u, p, g_members)};
            oqh2_w1_chunk_h<2>(x, we, rse, ridx, out, p, slot, 2u, tid, lane, row0, sh.vec.x_t, sh.vec.x_s);
        } else {
            const uint slot[1] = {mf_oqh_member(u, 0u, p, g_members)};
            oqh2_w1_chunk_h<1>(x, we, rse, ridx, out, p, slot, 1u, tid, lane, row0, sh.vec.x_t, sh.vec.x_s);
        }
        return;
    }

    const uint n_u32 = p.in_dim >> 4;

    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    bool active[2];
    float rs[2];
    ushort dr[2];
    #pragma unroll
    for (uint t = 0; t < TN; ++t) {
        if (rn[t] < p.packed_rows) {
            dr[t] = (p.pruned != 0u) ? ridx[rn[t]] : ushort(rn[t]);
            rs[t] = float(rse[rn[t]]);
            active[t] = (dr[t] != 0xFFFFu && fabs(rs[t]) >= DEAD_EPS);
        } else {
            dr[t] = 0xFFFFu; rs[t] = 0.0f; active[t] = false;
        }
    }
    const bool any_act = simd_any(active[0] || active[1]);
    const float lim = p.limit, inv_lim = 1.0f / p.limit;

    for (uint m0 = 0; m0 < nm; m0 += 8u) {
        const uint cnt = min(8u, nm - m0);
        const bool m_ok[2] = { fn < cnt, (fn + 1u) < cnt };
        const uint sl[2] = {
            m_ok[0] ? mf_oqh_member(u, m0 + fn, p, g_members) : 0u,
            m_ok[1] ? mf_oqh_member(u, m0 + fn + 1u, p, g_members) : 0u
        };
        if (!any_act) {
            if (sg == 0u && p.pruned == 0u) {
                #pragma unroll
                for (uint j = 0; j < 2u; ++j) if (m_ok[j]) {
                    if (p.half_h != 0u) {
                        device half* horow = ((device half*)out) + ulong(sl[j]) * p.out_dim;
                        #pragma unroll
                        for (uint t = 0; t < TN; ++t) if (rn[t] < p.out_dim) horow[rn[t]] = half(0.0h);
                    } else {
                        device float* orow = out + ulong(sl[j]) * p.out_dim;
                        #pragma unroll
                        for (uint t = 0; t < TN; ++t) if (rn[t] < p.out_dim) orow[rn[t]] = 0.0f;
                    }
                }
            }
            continue;
        }
        const uint tk[2] = { sl[0] / p.top_k, sl[1] / p.top_k };

        simdgroup_matrix<float, 8, 8> C[TN];
        #pragma unroll
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            half4 xs[2][4];
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j] && k_x_ok) {
                    const device float4* xp = (const device float4*)(x + ulong(tk[j]) * p.in_dim + k + 16u * fm);
                    xs[j][0] = half4(xp[0]); xs[j][1] = half4(xp[1]); xs[j][2] = half4(xp[2]); xs[j][3] = half4(xp[3]);
                } else {
                    xs[j][0] = half4(0.0h); xs[j][1] = half4(0.0h); xs[j][2] = half4(0.0h); xs[j][3] = half4(0.0h);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 4;
            uint wlo[TN], whi[TN];
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                if (active[t] && k_w_ok) {
                    const device uint* wp = we + ulong(rn[t]) * n_u32 + w_off;
                    wlo[t] = wp[0]; whi[t] = wp[1];
                } else {
                    wlo[t] = 0u; whi[t] = 0u;
                }
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                const half4 x0v = xs[0][g], x1v = xs[1][g];
                const half2 bv0 = half2(x0v.x, x1v.x), bv1 = half2(x0v.y, x1v.y),
                            bv2 = half2(x0v.z, x1v.z), bv3 = half2(x0v.w, x1v.w);
                const uint q0 = ((wlo[0] >> (8u * g)) & 0xffu) | (((whi[0] >> (8u * g)) & 0xffu) << 16);
                const uint q1 = ((wlo[1] >> (8u * g)) & 0xffu) | (((whi[1] >> (8u * g)) & 0xffu) << 16);
                mf_mma_h_f32(C[0], as_type<half2>(((q0 << 1u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv0);
                mf_mma_h_f32(C[1], as_type<half2>(((q1 << 1u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv0);
                mf_mma_h_f32(C[0], as_type<half2>(((q0 >> 1u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv1);
                mf_mma_h_f32(C[1], as_type<half2>(((q1 >> 1u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv1);
                mf_mma_h_f32(C[0], as_type<half2>(((q0 >> 3u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv2);
                mf_mma_h_f32(C[1], as_type<half2>(((q1 >> 3u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv2);
                mf_mma_h_f32(C[0], as_type<half2>(((q0 >> 5u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv3);
                mf_mma_h_f32(C[1], as_type<half2>(((q1 >> 5u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv3);
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = sh.Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma unroll
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = sh.Ps + s * (TN * 2u * 32u) + lane;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j]) {
                    if (p.half_h != 0u) {
                        device half* horow = ((device half*)out) + ulong(sl[j]) * p.out_dim;
                        #pragma unroll
                        for (uint t = 0; t < TN; ++t) {
                            if (active[t]) {
                                const float v = rs[t] * C[t].thread_elements()[j];
                                float y = 0.0f;
                                if (v > 0.0f) { const float z = lim * tanh(v * inv_lim); y = z * z; }
                                horow[dr[t]] = half(y);
                            } else if (p.pruned == 0u && rn[t] < p.out_dim) {
                                horow[rn[t]] = half(0.0h);
                            }
                        }
                    } else {
                        device float* orow = out + ulong(sl[j]) * p.out_dim;
                        #pragma unroll
                        for (uint t = 0; t < TN; ++t) {
                            if (active[t]) {
                                const float v = rs[t] * C[t].thread_elements()[j];
                                float y = 0.0f;
                                if (v > 0.0f) { const float z = lim * tanh(v * inv_lim); y = z * z; }
                                orow[dr[t]] = y;
                            } else if (p.pruned == 0u && rn[t] < p.out_dim) {
                                orow[rn[t]] = 0.0f;
                            }
                        }
                    }
                }
            }
        }
        if (m0 + 8u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint MC>
inline void oqh2_w2_chunk_h(device const float* h, device const uint* we, device const bfloat* rse,
                            device float* part, constant OqhMoEParams& p,
                            thread const uint* slot, uint count, uint tid, uint lane, uint row0,
                            threadgroup half4 (*h_t)[32][4]) {
    constexpr uint R = 4;
    constexpr float PRE_SCALE = 0.25f;
    constexpr float INV_SCALE = 4.0f;
    const uint n_u32 = p.in_dim >> 4;
    const bool use_half_h = (p.half_h != 0u);
    const device float4* hr4[MC];
    const device half4* hh4[MC];
    for (uint m = 0; m < MC; ++m) {
        hr4[m] = (const device float4*)(h + ulong(slot[m]) * p.in_dim);
        hh4[m] = (const device half4*)(((const device half*)h) + ulong(slot[m]) * p.in_dim);
    }
    float acc[MC][R];
    for (uint m = 0; m < MC; ++m) for (uint r = 0; r < R; ++r) acc[m][r] = 0.0f;
    const bool valid_sg = row0 < p.out_dim;
    for (uint pk0 = 0; pk0 < n_u32; pk0 += 32u) {
        const uint tile = min(32u, n_u32 - pk0);
        for (uint idx = tid; idx < MC * tile; idx += 128u) {
            const uint m = idx / tile;
            const uint uu = idx % tile;
            const uint pk = pk0 + uu;
            if (use_half_h) {
                const half4 a0 = hh4[m][pk * 4u + 0u] * half(0.25h);
                const half4 a1 = hh4[m][pk * 4u + 1u] * half(0.25h);
                const half4 a2 = hh4[m][pk * 4u + 2u] * half(0.25h);
                const half4 a3 = hh4[m][pk * 4u + 3u] * half(0.25h);
                h_t[m][uu][0] = half4(a0.x, a1.x, a2.x, a3.x);
                h_t[m][uu][1] = half4(a0.y, a1.y, a2.y, a3.y);
                h_t[m][uu][2] = half4(a0.z, a1.z, a2.z, a3.z);
                h_t[m][uu][3] = half4(a0.w, a1.w, a2.w, a3.w);
            } else {
                const float4 a0 = hr4[m][pk * 4u + 0u] * PRE_SCALE;
                const float4 a1 = hr4[m][pk * 4u + 1u] * PRE_SCALE;
                const float4 a2 = hr4[m][pk * 4u + 2u] * PRE_SCALE;
                const float4 a3 = hr4[m][pk * 4u + 3u] * PRE_SCALE;
                h_t[m][uu][0] = half4(a0.x, a1.x, a2.x, a3.x);
                h_t[m][uu][1] = half4(a0.y, a1.y, a2.y, a3.y);
                h_t[m][uu][2] = half4(a0.z, a1.z, a2.z, a3.z);
                h_t[m][uu][3] = half4(a0.w, a1.w, a2.w, a3.w);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_sg && lane < tile) {
            const uint pk = pk0 + lane;
            for (uint r = 0; r < R; ++r) {
                const uint wv = we[ulong(min(row0 + r, p.out_dim - 1u)) * n_u32 + pk];
                const half4 q0 = half4(as_type<uchar4>(wv & 0x03030303u)) - half4(1.5h);
                const half4 q1 = half4(as_type<uchar4>((wv >> 2u) & 0x03030303u)) - half4(1.5h);
                const half4 q2 = half4(as_type<uchar4>((wv >> 4u) & 0x03030303u)) - half4(1.5h);
                const half4 q3 = half4(as_type<uchar4>((wv >> 6u) & 0x03030303u)) - half4(1.5h);
                for (uint m = 0; m < MC; ++m) {
                    half4 d = q0 * h_t[m][lane][0];
                    d = fma(q1, h_t[m][lane][1], d);
                    d = fma(q2, h_t[m][lane][2], d);
                    d = fma(q3, h_t[m][lane][3], d);
                    acc[m][r] += float((d.x + d.y) + (d.z + d.w));
                }
            }
        }
        if (pk0 + 32u < n_u32) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!valid_sg) return;
    for (uint m = 0; m < count; ++m) {
        for (uint r = 0; r < R; ++r) {
            const float d = simd_sum(acc[m][r]);
            if (lane == 0u && row0 + r < p.out_dim) {
                part[ulong(slot[m]) * p.out_dim + row0 + r] = (float(rse[row0 + r]) * INV_SCALE) * d;
            }
        }
    }
}

kernel void oqh2_w2_fast_h(device const float* h [[buffer(0)]],
                           device const uint* weight [[buffer(1)]],
                           device const bfloat* rscale [[buffer(2)]],
                           device const int* indices [[buffer(3)]],
                           device const float* scores [[buffer(4)]],
                           device float* part [[buffer(5)]],
                           constant OqhMoEParams& p [[buffer(6)]],
                           device const int* g_hdr [[buffer(7)]],
                           device const int* g_expert [[buffer(8)]],
                           device const int* g_count [[buffer(9)]],
                           device const int* g_members [[buffer(10)]],
                           device const uint* cold_weight [[buffer(11)]],
                           device const bfloat* cold_rscale [[buffer(12)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_oqh_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    if (tgp.x * 16u >= p.out_dim) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint row0 = (tgp.x * 4u + sg) * 4u;
    const bool is_cold = (e >= ulong(p.hot_slots));
    const ulong slot_e = is_cold ? (e - ulong(p.hot_slots)) : e;
    const device uint* we = (is_cold ? cold_weight : weight) + slot_e * ulong(is_cold ? p.cold_w_stride : p.w_stride);
    const device bfloat* rse = (is_cold ? cold_rscale : rscale) + slot_e * ulong(is_cold ? p.cold_rs_stride : p.rs_stride);
    threadgroup half4 h_t[2][32][4];  // 2 KB centered half4 TG scratch
    uint m0 = 0;
    for (; m0 + 2u <= nm; m0 += 2u) {
        const uint slot[2] = {mf_oqh_member(u, m0, p, g_members), mf_oqh_member(u, m0 + 1u, p, g_members)};
        oqh2_w2_chunk_h<2>(h, we, rse, part, p, slot, 2u, tid, lane, row0, h_t);
        if (m0 + 2u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m0 < nm) {
        const uint slot[1] = {mf_oqh_member(u, m0, p, g_members)};
        oqh2_w2_chunk_h<1>(h, we, rse, part, p, slot, 1u, tid, lane, row0, h_t);
    }
}

kernel void oqh2_w2_fast_h_mc4(device const float* h [[buffer(0)]],
                               device const uint* weight [[buffer(1)]],
                               device const bfloat* rscale [[buffer(2)]],
                               device const int* indices [[buffer(3)]],
                               device const float* scores [[buffer(4)]],
                               device float* part [[buffer(5)]],
                               constant OqhMoEParams& p [[buffer(6)]],
                               device const int* g_hdr [[buffer(7)]],
                               device const int* g_expert [[buffer(8)]],
                               device const int* g_count [[buffer(9)]],
                               device const int* g_members [[buffer(10)]],
                               device const uint* cold_weight [[buffer(11)]],
                               device const bfloat* cold_rscale [[buffer(12)]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_oqh_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    const uint y_col = tgp.x * 16u;
    if (y_col >= p.out_dim) return;

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));

    const bool is_cold = (e >= ulong(p.hot_slots));
    const ulong slot_e = is_cold ? (e - ulong(p.hot_slots)) : e;
    const device uint* we = (is_cold ? cold_weight : weight) + slot_e * ulong(is_cold ? p.cold_w_stride : p.w_stride);
    const device bfloat* rse = (is_cold ? cold_rscale : rscale) + slot_e * ulong(is_cold ? p.cold_rs_stride : p.rs_stride);

    threadgroup union {
        half4 h_t[2][32][4];
        float Ps[(WK - 1u) * TN * 2u * 32u];
    } sh;
    if (nm <= 2u) {
        const uint tid = sg * 32u + lane;
        const uint row0 = (tgp.x * 4u + sg) * 4u;
        if (nm == 2u) {
            const uint slot[2] = {mf_oqh_member(u, 0u, p, g_members), mf_oqh_member(u, 1u, p, g_members)};
            oqh2_w2_chunk_h<2>(h, we, rse, part, p, slot, 2u, tid, lane, row0, sh.h_t);
        } else {
            const uint slot[1] = {mf_oqh_member(u, 0u, p, g_members)};
            oqh2_w2_chunk_h<1>(h, we, rse, part, p, slot, 1u, tid, lane, row0, sh.h_t);
        }
        return;
    }

    const uint n_u32 = p.in_dim >> 4;

    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    const bool w_ok[2] = { rn[0] < p.out_dim, rn[1] < p.out_dim };
    const float rs[2] = {
        w_ok[0] ? (float(rse[rn[0]]) * 4.0f) : 0.0f, w_ok[1] ? (float(rse[rn[1]]) * 4.0f) : 0.0f
    };

    for (uint m0 = 0; m0 < nm; m0 += 8u) {
        const uint cnt = min(8u, nm - m0);
        const bool m_ok[2] = { fn < cnt, (fn + 1u) < cnt };
        const uint sl[2] = {
            m_ok[0] ? mf_oqh_member(u, m0 + fn, p, g_members) : 0u,
            m_ok[1] ? mf_oqh_member(u, m0 + fn + 1u, p, g_members) : 0u
        };

        simdgroup_matrix<float, 8, 8> C[TN];
        #pragma unroll
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            half4 xs[2][4];
            const bool use_half_h = (p.half_h != 0u);
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j] && k_x_ok) {
                    if (use_half_h) {
                        const device half4* hp = (const device half4*)(((const device half*)h) + ulong(sl[j]) * p.in_dim + k + 16u * fm);
                        xs[j][0] = hp[0] * half(0.25h); xs[j][1] = hp[1] * half(0.25h);
                        xs[j][2] = hp[2] * half(0.25h); xs[j][3] = hp[3] * half(0.25h);
                    } else {
                        const device float4* hp = (const device float4*)(h + ulong(sl[j]) * p.in_dim + k + 16u * fm);
                        xs[j][0] = half4(hp[0] * 0.25f); xs[j][1] = half4(hp[1] * 0.25f);
                        xs[j][2] = half4(hp[2] * 0.25f); xs[j][3] = half4(hp[3] * 0.25f);
                    }
                } else {
                    xs[j][0] = half4(0.0h); xs[j][1] = half4(0.0h); xs[j][2] = half4(0.0h); xs[j][3] = half4(0.0h);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 4;
            uint wlo[TN], whi[TN];
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                if (w_ok[t] && k_w_ok) {
                    const device uint* wp = we + ulong(rn[t]) * n_u32 + w_off;
                    wlo[t] = wp[0]; whi[t] = wp[1];
                } else {
                    wlo[t] = 0u; whi[t] = 0u;
                }
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                const half4 x0v = xs[0][g], x1v = xs[1][g];
                const half2 bv0 = half2(x0v.x, x1v.x), bv1 = half2(x0v.y, x1v.y),
                            bv2 = half2(x0v.z, x1v.z), bv3 = half2(x0v.w, x1v.w);
                const uint q0 = ((wlo[0] >> (8u * g)) & 0xffu) | (((whi[0] >> (8u * g)) & 0xffu) << 16);
                const uint q1 = ((wlo[1] >> (8u * g)) & 0xffu) | (((whi[1] >> (8u * g)) & 0xffu) << 16);
                mf_mma_h_f32(C[0], as_type<half2>(((q0 << 1u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv0);
                mf_mma_h_f32(C[1], as_type<half2>(((q1 << 1u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv0);
                mf_mma_h_f32(C[0], as_type<half2>(((q0 >> 1u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv1);
                mf_mma_h_f32(C[1], as_type<half2>(((q1 >> 1u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv1);
                mf_mma_h_f32(C[0], as_type<half2>(((q0 >> 3u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv2);
                mf_mma_h_f32(C[1], as_type<half2>(((q1 >> 3u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv2);
                mf_mma_h_f32(C[0], as_type<half2>(((q0 >> 5u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv3);
                mf_mma_h_f32(C[1], as_type<half2>(((q1 >> 5u) & 0x00060006u) | 0x60006000u) - half2(513.5h), bv3);
            }
        }

        if (sg > 0u) {
            threadgroup float* p_dst = sh.Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma unroll
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = sh.Ps + s * (TN * 2u * 32u) + lane;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j]) {
                    device float* prow = part + ulong(sl[j]) * p.out_dim;
                    #pragma unroll
                    for (uint t = 0; t < TN; ++t) {
                        if (w_ok[t]) prow[rn[t]] = rs[t] * C[t].thread_elements()[j];
                    }
                }
            }
        }
        if (m0 + 8u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pure IEEE FP32 AMX oQh2 W1 (nm >= 3 uses 8x8x8 FP32 simdgroup_matrix reading shared expert ONCE per 8 tokens;
// nm <= 2 falls back to pure FP32 oqh2_w1_chunk<MC, 1>). Grid: ((packed_rows + 15) / 16, n_units, 1), threads 128.
kernel void oqh2_w1_fast_f32_sg(device const float* x [[buffer(0)]],
                                device const uint* weight [[buffer(1)]],
                                device const bfloat* rscale [[buffer(2)]],
                                device const ushort* row_idx [[buffer(3)]],
                                device const int* indices [[buffer(4)]],
                                device const float* scores [[buffer(5)]],
                                device float* out [[buffer(6)]],
                                constant OqhMoEParams& p [[buffer(7)]],
                                device const int* g_hdr [[buffer(8)]],
                                device const int* g_expert [[buffer(9)]],
                                device const int* g_count [[buffer(10)]],
                                device const int* g_members [[buffer(11)]],
                                device const uint* cold_weight [[buffer(12)]],
                                device const bfloat* cold_rscale [[buffer(13)]],
                                device const ushort* cold_row_idx [[buffer(14)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    constexpr float DEAD_EPS = 3.0517578125e-5f;
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_oqh_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    const uint y_col = tgp.x * 16u;
    if (y_col >= p.packed_rows) return;
    const bool is_cold = (e >= ulong(p.hot_slots));
    const ulong slot_e = is_cold ? (e - ulong(p.hot_slots)) : e;
    const device uint* we = (is_cold ? cold_weight : weight) + slot_e * ulong(is_cold ? p.cold_w_stride : p.w_stride);
    const device bfloat* rse = (is_cold ? cold_rscale : rscale) + slot_e * ulong(is_cold ? p.cold_rs_stride : p.rs_stride);
    const device ushort* ridx = (is_cold ? cold_row_idx : row_idx) + slot_e * ulong(is_cold ? p.cold_idx_stride : p.idx_stride);

    threadgroup union {
        struct {
            float4 x_t[2][32][4];
            float x_s[2][32];
        } vec;
        float Ps[(WK - 1u) * TN * 2u * 32u];
    } sh;
    if (nm <= 2u) {
        const uint tid = sg * 32u + lane;
        if (nm == 2u) {
            const uint slot[2] = {mf_oqh_member(u, 0u, p, g_members), mf_oqh_member(u, 1u, p, g_members)};
            oqh2_w1_chunk<2, 1>(x, we, rse, ridx, out, p, slot, tid, sg, lane, y_col, sh.vec.x_t, sh.vec.x_s);
        } else {
            const uint slot[1] = {mf_oqh_member(u, 0u, p, g_members)};
            oqh2_w1_chunk<1, 1>(x, we, rse, ridx, out, p, slot, tid, sg, lane, y_col, sh.vec.x_t, sh.vec.x_s);
        }
        return;
    }

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));
    const uint n_u32 = p.in_dim >> 4;
    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    bool active[2];
    float rs[2];
    ushort dr[2];
    #pragma unroll
    for (uint t = 0; t < TN; ++t) {
        if (rn[t] < p.packed_rows) {
            dr[t] = (p.pruned != 0u) ? ridx[rn[t]] : ushort(rn[t]);
            rs[t] = float(rse[rn[t]]);
            active[t] = (dr[t] != 0xFFFFu && fabs(rs[t]) >= DEAD_EPS);
        } else {
            dr[t] = 0xFFFFu; rs[t] = 0.0f; active[t] = false;
        }
    }
    const bool any_act = simd_any(active[0] || active[1]);
    const float lim = p.limit, inv_lim = 1.0f / p.limit;

    for (uint m0 = 0; m0 < nm; m0 += 8u) {
        const uint cnt = min(8u, nm - m0);
        const bool m_ok[2] = { fn < cnt, (fn + 1u) < cnt };
        const uint sl[2] = {
            m_ok[0] ? mf_oqh_member(u, m0 + fn, p, g_members) : 0u,
            m_ok[1] ? mf_oqh_member(u, m0 + fn + 1u, p, g_members) : 0u
        };
        if (!any_act) {
            if (sg == 0u && p.pruned == 0u) {
                #pragma unroll
                for (uint j = 0; j < 2u; ++j) if (m_ok[j]) {
                    device float* orow = out + ulong(sl[j]) * p.out_dim;
                    #pragma unroll
                    for (uint t = 0; t < TN; ++t) if (rn[t] < p.out_dim) orow[rn[t]] = 0.0f;
                }
            }
            continue;
        }
        const uint tk[2] = { sl[0] / p.top_k, sl[1] / p.top_k };

        simdgroup_matrix<float, 8, 8> C[TN];
        #pragma unroll
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            float4 xs[2][4];
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j] && k_x_ok) {
                    const device float4* xp = (const device float4*)(x + ulong(tk[j]) * p.in_dim + k + 16u * fm);
                    xs[j][0] = xp[0]; xs[j][1] = xp[1]; xs[j][2] = xp[2]; xs[j][3] = xp[3];
                } else {
                    xs[j][0] = float4(0.0f); xs[j][1] = float4(0.0f); xs[j][2] = float4(0.0f); xs[j][3] = float4(0.0f);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 4;
            uint wlo[TN], whi[TN];
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                if (active[t] && k_w_ok) {
                    const device uint* wp = we + ulong(rn[t]) * n_u32 + w_off;
                    wlo[t] = wp[0]; whi[t] = wp[1];
                } else {
                    wlo[t] = 0u; whi[t] = 0u;
                }
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                const float4 x0v = xs[0][g], x1v = xs[1][g];
                const float2 bv0 = float2(x0v.x, x1v.x), bv1 = float2(x0v.y, x1v.y),
                             bv2 = float2(x0v.z, x1v.z), bv3 = float2(x0v.w, x1v.w);
                const uint q0 = ((wlo[0] >> (8u * g)) & 0xffu) | (((whi[0] >> (8u * g)) & 0xffu) << 16);
                const uint q1 = ((wlo[1] >> (8u * g)) & 0xffu) | (((whi[1] >> (8u * g)) & 0xffu) << 16);
                mf_mma_f32(C[0], float2(float(q0 & 3u) - 1.5f, float((q0 >> 16u) & 3u) - 1.5f), bv0);
                mf_mma_f32(C[1], float2(float(q1 & 3u) - 1.5f, float((q1 >> 16u) & 3u) - 1.5f), bv0);
                mf_mma_f32(C[0], float2(float((q0 >> 2u) & 3u) - 1.5f, float((q0 >> 18u) & 3u) - 1.5f), bv1);
                mf_mma_f32(C[1], float2(float((q1 >> 2u) & 3u) - 1.5f, float((q1 >> 18u) & 3u) - 1.5f), bv1);
                mf_mma_f32(C[0], float2(float((q0 >> 4u) & 3u) - 1.5f, float((q0 >> 20u) & 3u) - 1.5f), bv2);
                mf_mma_f32(C[1], float2(float((q1 >> 4u) & 3u) - 1.5f, float((q1 >> 20u) & 3u) - 1.5f), bv2);
                mf_mma_f32(C[0], float2(float((q0 >> 6u) & 3u) - 1.5f, float((q0 >> 22u) & 3u) - 1.5f), bv3);
                mf_mma_f32(C[1], float2(float((q1 >> 6u) & 3u) - 1.5f, float((q1 >> 22u) & 3u) - 1.5f), bv3);
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = sh.Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma unroll
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = sh.Ps + s * (TN * 2u * 32u) + lane;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j]) {
                    device float* orow = out + ulong(sl[j]) * p.out_dim;
                    #pragma unroll
                    for (uint t = 0; t < TN; ++t) {
                        if (active[t]) {
                            const float v = rs[t] * C[t].thread_elements()[j];
                            float y = 0.0f;
                            if (v > 0.0f) { const float z = lim * tanh(v * inv_lim); y = z * z; }
                            orow[dr[t]] = y;
                        } else if (p.pruned == 0u && rn[t] < p.out_dim) {
                            orow[rn[t]] = 0.0f;
                        }
                    }
                }
            }
        }
        if (m0 + 8u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Pure IEEE FP32 AMX oQh2 W2 (nm >= 3 uses 8x8x8 FP32 simdgroup_matrix; nm <= 2 uses pure FP32 oqh2_w2_chunk).
kernel void oqh2_w2_fast_f32_sg(device const float* h [[buffer(0)]],
                                device const uint* weight [[buffer(1)]],
                                device const bfloat* rscale [[buffer(2)]],
                                device const int* indices [[buffer(3)]],
                                device const float* scores [[buffer(4)]],
                                device float* part [[buffer(5)]],
                                constant OqhMoEParams& p [[buffer(6)]],
                                device const int* g_hdr [[buffer(7)]],
                                device const int* g_expert [[buffer(8)]],
                                device const int* g_count [[buffer(9)]],
                                device const int* g_members [[buffer(10)]],
                                device const uint* cold_weight [[buffer(11)]],
                                device const bfloat* cold_rscale [[buffer(12)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const uint u = tgp.y;
    ulong e = 0;
    const uint nm = mf_oqh_unit(u, p, indices, scores, g_hdr, g_expert, g_count, e);
    if (nm == 0u) return;
    const uint y_col = tgp.x * 16u;
    if (y_col >= p.out_dim) return;
    const bool is_cold = (e >= ulong(p.hot_slots));
    const ulong slot_e = is_cold ? (e - ulong(p.hot_slots)) : e;
    const device uint* we = (is_cold ? cold_weight : weight) + slot_e * ulong(is_cold ? p.cold_w_stride : p.w_stride);
    const device bfloat* rse = (is_cold ? cold_rscale : rscale) + slot_e * ulong(is_cold ? p.cold_rs_stride : p.rs_stride);

    threadgroup union {
        struct {
            float4 h_t[2][32][4];
            float h_s[2][32];
        } vec;
        float Ps[(WK - 1u) * TN * 2u * 32u];
    } sh;
    if (nm <= 2u) {
        const uint tid = sg * 32u + lane;
        const uint row0 = (tgp.x * 4u + sg) * 4u;
        if (nm == 2u) {
            const uint slot[2] = {mf_oqh_member(u, 0u, p, g_members), mf_oqh_member(u, 1u, p, g_members)};
            oqh2_w2_chunk<2>(h, we, rse, part, p, slot, tid, lane, row0, sh.vec.h_t, sh.vec.h_s);
        } else {
            const uint slot[1] = {mf_oqh_member(u, 0u, p, g_members)};
            oqh2_w2_chunk<1>(h, we, rse, part, p, slot, tid, lane, row0, sh.vec.h_t, sh.vec.h_s);
        }
        return;
    }

    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));
    const uint n_u32 = p.in_dim >> 4;
    const uint rn[2] = { y_col + fm, y_col + 8u + fm };
    const bool w_ok[2] = { rn[0] < p.out_dim, rn[1] < p.out_dim };
    const float rs[2] = { w_ok[0] ? float(rse[rn[0]]) : 0.0f, w_ok[1] ? float(rse[rn[1]]) : 0.0f };

    for (uint m0 = 0; m0 < nm; m0 += 8u) {
        const uint cnt = min(8u, nm - m0);
        const bool m_ok[2] = { fn < cnt, (fn + 1u) < cnt };
        const uint sl[2] = {
            m_ok[0] ? mf_oqh_member(u, m0 + fn, p, g_members) : 0u,
            m_ok[1] ? mf_oqh_member(u, m0 + fn + 1u, p, g_members) : 0u
        };

        simdgroup_matrix<float, 8, 8> C[TN];
        #pragma unroll
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            float4 xs[2][4];
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j] && k_x_ok) {
                    const device float4* hp = (const device float4*)(h + ulong(sl[j]) * p.in_dim + k + 16u * fm);
                    xs[j][0] = hp[0]; xs[j][1] = hp[1]; xs[j][2] = hp[2]; xs[j][3] = hp[3];
                } else {
                    xs[j][0] = float4(0.0f); xs[j][1] = float4(0.0f); xs[j][2] = float4(0.0f); xs[j][3] = float4(0.0f);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 4;
            uint wlo[TN], whi[TN];
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                if (w_ok[t] && k_w_ok) {
                    const device uint* wp = we + ulong(rn[t]) * n_u32 + w_off;
                    wlo[t] = wp[0]; whi[t] = wp[1];
                } else {
                    wlo[t] = 0u; whi[t] = 0u;
                }
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                const float4 x0v = xs[0][g], x1v = xs[1][g];
                const float2 bv0 = float2(x0v.x, x1v.x), bv1 = float2(x0v.y, x1v.y),
                             bv2 = float2(x0v.z, x1v.z), bv3 = float2(x0v.w, x1v.w);
                const uint q0 = ((wlo[0] >> (8u * g)) & 0xffu) | (((whi[0] >> (8u * g)) & 0xffu) << 16);
                const uint q1 = ((wlo[1] >> (8u * g)) & 0xffu) | (((whi[1] >> (8u * g)) & 0xffu) << 16);
                mf_mma_f32(C[0], float2(float(q0 & 3u) - 1.5f, float((q0 >> 16u) & 3u) - 1.5f), bv0);
                mf_mma_f32(C[1], float2(float(q1 & 3u) - 1.5f, float((q1 >> 16u) & 3u) - 1.5f), bv0);
                mf_mma_f32(C[0], float2(float((q0 >> 2u) & 3u) - 1.5f, float((q0 >> 18u) & 3u) - 1.5f), bv1);
                mf_mma_f32(C[1], float2(float((q1 >> 2u) & 3u) - 1.5f, float((q1 >> 18u) & 3u) - 1.5f), bv1);
                mf_mma_f32(C[0], float2(float((q0 >> 4u) & 3u) - 1.5f, float((q0 >> 20u) & 3u) - 1.5f), bv2);
                mf_mma_f32(C[1], float2(float((q1 >> 4u) & 3u) - 1.5f, float((q1 >> 20u) & 3u) - 1.5f), bv2);
                mf_mma_f32(C[0], float2(float((q0 >> 6u) & 3u) - 1.5f, float((q0 >> 22u) & 3u) - 1.5f), bv3);
                mf_mma_f32(C[1], float2(float((q1 >> 6u) & 3u) - 1.5f, float((q1 >> 22u) & 3u) - 1.5f), bv3);
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = sh.Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            #pragma unroll
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            #pragma unroll
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = sh.Ps + s * (TN * 2u * 32u) + lane;
                #pragma unroll
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                if (m_ok[j]) {
                    device float* prow = part + ulong(sl[j]) * p.out_dim;
                    #pragma unroll
                    for (uint t = 0; t < TN; ++t) {
                        if (w_ok[t]) prow[rn[t]] = rs[t] * C[t].thread_elements()[j];
                    }
                }
            }
        }
        if (m0 + 8u < nm) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---- 12b. oQh2 experts for prompt chunks: the tiles of `moe_expert_tiles`, for 2-bit rotated weights.
//      Like `affine2_tile_mma`, it adds in one order for every tile size, so a slot's result doesn't depend on how many
//      other tokens of the chunk use its expert. Streamed experts are numbered by slab slot, cold ones after the hot ones.

// 16 output rows x up to 8 * MT slots in one SIMD group. See `affine2_tile_mma` for the lane layout.
// W1 with `pruned` writes only the rows an expert still has, so the caller clears `out` first.
template <bool W1, uint MT>
inline void oqh2_tile_mma(device const float* x, device const uint* we, device const bfloat* rse, device const ushort* ridx,
                          device const uint* slots, uint count, device float* out, constant OqhMoEParams& p,
                          uint lane, uint row0) {
    constexpr float DEAD_EPS = 3.0517578125e-5f;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    const uint n_u32 = p.in_dim >> 4;
    const uint row[2] = { row0 + fm, row0 + 8u + fm };
    bool row_ok[2], live[2];
    uint dst[2];
    float rs[2];
    #pragma unroll
    for (uint t = 0; t < 2u; ++t) {
        row_ok[t] = row[t] < p.packed_rows;
        dst[t] = (W1 && row_ok[t] && p.pruned != 0u) ? uint(ridx[row[t]]) : row[t];
        rs[t] = row_ok[t] ? float(rse[row[t]]) : 0.0f;
        row_ok[t] = row_ok[t] && dst[t] < p.out_dim;   // 0xFFFF pads the rows of pruned experts
        live[t] = row_ok[t] && (!W1 || fabs(rs[t]) >= DEAD_EPS);
    }

    uint slot[MT][2];
    uint src[MT][2];
    bool ok[MT][2];
    simdgroup_matrix<float, 8, 8> C[MT][2];
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            ok[m][j] = m * 8u + fn + j < count;
            slot[m][j] = slots[ok[m][j] ? m * 8u + fn + j : 0u];
            src[m][j] = (W1 ? slot[m][j] / p.top_k : slot[m][j]) * p.in_dim + 16u * fm;
            C[m][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    if (simd_any(live[0] || live[1])) {
        for (uint k = 0; k < p.in_dim; k += 128u) {
            uint lo[2], hi[2];
            #pragma unroll
            for (uint t = 0; t < 2u; ++t) {
                const device uint* wp = we + ulong(live[t] ? row[t] : 0u) * n_u32 + ((k + 16u * fn) >> 4);
                lo[t] = wp[0]; hi[t] = wp[1];
            }
            #pragma unroll
            for (uint g = 0; g < 4u; ++g) {
                float4 xv[MT][2];
                #pragma unroll
                for (uint m = 0; m < MT; ++m) {
                    #pragma unroll
                    for (uint j = 0; j < 2u; ++j)
                        xv[m][j] = ok[m][j] ? *(const device float4*)(x + src[m][j] + k + 4u * g) : float4(0.0f);
                }
                #pragma unroll
                for (uint i = 0; i < 4u; ++i) {
                    const uint sh = 8u * g + 2u * i;
                    #pragma unroll
                    for (uint t = 0; t < 2u; ++t) {
                        const float2 w = float2(float((lo[t] >> sh) & 3u), float((hi[t] >> sh) & 3u)) - 1.5f;
                        #pragma unroll
                        for (uint m = 0; m < MT; ++m) mf_mma_f32(C[m][t], w, float2(xv[m][0][i], xv[m][1][i]));
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < MT; ++m) {
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            if (!ok[m][j]) continue;
            device float* o = out + ulong(slot[m][j]) * p.out_dim;
            #pragma unroll
            for (uint t = 0; t < 2u; ++t) {
                if (!row_ok[t]) continue;
                float v = live[t] ? rs[t] * C[m][t].thread_elements()[j] : 0.0f;
                if (W1) v = mf_clamped_relu2(v, p.limit);
                o[dst[t]] = v;
            }
        }
    }
}

// Indirect grid: (packed_rows + 15) / 16 x tiles, 32 threads. Requires in_dim % 128 == 0.
#define MF_OQH2_TILE_KERNEL(NAME, W1)                                                                          \
    kernel void NAME(device const float* x [[buffer(0)]],                                                      \
                     device const uint* weight [[buffer(1)]],                                                  \
                     device const bfloat* rscale [[buffer(2)]],                                                \
                     device const ushort* row_idx [[buffer(3)]],                                               \
                     device const uint4* tiles [[buffer(4)]],                                                  \
                     device const uint* slots [[buffer(5)]],                                                   \
                     device float* out [[buffer(6)]],                                                          \
                     constant OqhMoEParams& p [[buffer(7)]],                                                   \
                     device const uint* cold_weight [[buffer(8)]],                                             \
                     device const bfloat* cold_rscale [[buffer(9)]],                                           \
                     device const ushort* cold_row_idx [[buffer(10)]],                                         \
                     uint lane [[thread_index_in_simdgroup]],                                                  \
                     uint2 tgp [[threadgroup_position_in_grid]]) {                                             \
        const uint4 tile = tiles[tgp.y];                                                                       \
        const uint row0 = tgp.x * 16u, count = tile.z;                                                         \
        const bool cold = tile.x >= p.hot_slots;                                                               \
        const ulong e = cold ? tile.x - p.hot_slots : tile.x;                                                  \
        const device uint* we = cold ? cold_weight + e * p.cold_w_stride : weight + e * p.w_stride;            \
        const device bfloat* rse = cold ? cold_rscale + e * p.cold_rs_stride : rscale + e * p.rs_stride;       \
        const device ushort* ri = cold ? cold_row_idx + e * p.cold_idx_stride : row_idx + e * p.idx_stride;    \
        const device uint* s = slots + tile.y;                                                                 \
        if (count <= 8u) oqh2_tile_mma<W1, 1>(x, we, rse, ri, s, count, out, p, lane, row0);                   \
        else if (count <= 16u) oqh2_tile_mma<W1, 2>(x, we, rse, ri, s, count, out, p, lane, row0);             \
        else oqh2_tile_mma<W1, 3>(x, we, rse, ri, s, count, out, p, lane, row0);                               \
    }

MF_OQH2_TILE_KERNEL(oqh2_w1_tiles, true)
MF_OQH2_TILE_KERNEL(oqh2_w2_tiles, false)

// ---------------------------------------------------------------------------------------------
// 14. Mathematically Certified Exact Verify lm_head (100% Provably Bit-Exact Greedy Argmax)
//     - 8-bit Nano: 4-bit MSE-refit of mean-centered (w_v - mu) + per-row rounded-up L2 err_eff
//     - 4-bit Flash: 0-extra-weight-RAM certified FP16-AMX -> exact FP32 Q4 rescore
//     All 5 runtime passes execute in 1 command buffer with zero CPU sync and automatic overflow fallback.
// ---------------------------------------------------------------------------------------------

inline half mf_float_to_half_round_up(float f) {
    if (!(f > 0.0f)) return half(0.0h);
    if (f >= 65504.0f) return half(INFINITY);
    half h = half(f);
    if (float(h) < f) {
        h = as_type<half>(ushort(as_type<ushort>(h) + 1u));
    }
    return h;
}

inline half mf_ub_to_half_round_up(float f) {
    if (isnan(f) || f >= 65504.0f) return half(INFINITY);
    if (f <= -65504.0f) return half(-65504.0h);
    half h = half(f);
    if (float(h) < f) {
        ushort bits = as_type<ushort>(h);
        bits = (bits & 0x8000u) ? ushort(bits - 1u) : ushort(bits + 1u);
        h = as_type<half>(bits);
    }
    return h;
}

struct CertBuildParams { uint rows; uint in_dim; uint iters; uint _pad; };
struct CertNormParams { uint in_dim; uint rows; uint has_mean; float mu_norm; };
struct CertPass1Params { uint in_dim; uint vocab; uint rows; uint passes; uint n_tg; float slack_scale; float slack_abs; };
struct CertPass1bParams { uint in_dim; uint n_tg; };
struct CertFilterParams { uint vocab; uint max_cands; float margin; };
struct CertRescoreParams { uint in_dim; uint vocab; uint max_cands; uint n_tg; };

// Build 1: Column mean mu[0..<in_dim] of official 8-bit lm_head (2-level accumulation for precision).
// Grid: groups(in_dim / 64, threads: 64).
kernel void lm_head_col_mean_q8(device const uchar* src_w [[buffer(0)]],
                                device const bfloat* src_s [[buffer(1)]],
                                device const bfloat* src_b [[buffer(2)]],
                                device float* mu_out [[buffer(3)]],
                                constant CertBuildParams& p [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint g [[threadgroup_position_in_grid]]) {
    const uint d = g * 64u + tid;
    if (d >= p.in_dim || p.rows == 0u) return;
    const uint n_grp = p.in_dim >> 6;
    float total = 0.0f;
    for (uint r0 = 0; r0 < p.rows; r0 += 256u) {
        const uint r1 = min(r0 + 256u, p.rows);
        float blk = 0.0f;
        for (uint r = r0; r < r1; ++r) {
            const ulong goff = ulong(r) * n_grp + g;
            blk += fma(float(src_w[ulong(r) * p.in_dim + d]), float(src_s[goff]), float(src_b[goff]));
        }
        total += blk;
    }
    mu_out[d] = total / float(p.rows);
}

// Build 2: Requantize mean-centered official 8-bit lm_head to 4-bit MSE-refit + rounded-up FP16 err_eff[row].
// Grid: groups((rows + 1) / 2, threads: 64) (2 vocab rows / TG, 1 SG = 32 lanes per row).
kernel void lm_head_requant_q8_cert_q4(device const uchar* src_w [[buffer(0)]],
                                       device const bfloat* src_s [[buffer(1)]],
                                       device const bfloat* src_b [[buffer(2)]],
                                       device const float* mu [[buffer(3)]],
                                       device uint* dst_w [[buffer(4)]],
                                       device bfloat* dst_s [[buffer(5)]],
                                       device bfloat* dst_b [[buffer(6)]],
                                       device half* err_eff [[buffer(7)]],
                                       constant CertBuildParams& p [[buffer(8)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint tg_id [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = tg_id * 2u + sg;
    if (row >= p.rows) return;
    const uint n_grp = p.in_dim >> 6;
    const uint dst_row_u32 = p.in_dim >> 3;
    float err_sq = 0.0f, w_sq = 0.0f, wa_sq = 0.0f;
    for (uint g = lane; g < n_grp; g += 32u) {
        const ulong gid = ulong(row) * n_grp + g;
        const float s8 = float(src_s[gid]);
        const float b8 = float(src_b[gid]);
        const device uchar* q = src_w + ulong(row) * p.in_dim + g * 64u;
        float w[64];
        float lo = INFINITY, hi = -INFINITY;
        for (uint i = 0; i < 64u; ++i) {
            const float wo = fma(float(q[i]), s8, b8);
            w_sq = fma(wo, wo, w_sq);
            const float wc = wo - mu[g * 64u + i];
            w[i] = wc;
            lo = min(lo, wc);
            hi = max(hi, wc);
        }
        const float qmax = 15.0f;
        float sc = (hi - lo) / qmax;
        float bi = lo;
        if (sc <= 0.0f) sc = 1e-8f;
        float best_s = sc, best_b = bi, best_err = INFINITY;
        for (uint it = 0; it <= p.iters; ++it) {
            const float s_r = float(bfloat(sc));
            const float b_r = float(bfloat(bi));
            const float inv = s_r > 0.0f ? 1.0f / s_r : 0.0f;
            float n = 64.0f, sc_ = 0.0f, scc = 0.0f, sw = 0.0f, scw = 0.0f, err = 0.0f;
            for (uint i = 0; i < 64u; ++i) {
                const float c = clamp(rint((w[i] - b_r) * inv), 0.0f, qmax);
                const float d = w[i] - fma(c, s_r, b_r);
                err = fma(d, d, err);
                sc_ += c; scc = fma(c, c, scc); sw += w[i]; scw = fma(c, w[i], scw);
            }
            if (err < best_err) { best_err = err; best_s = s_r; best_b = b_r; }
            const float den = n * scc - sc_ * sc_;
            if (den <= 0.0f) break;
            sc = (n * scw - sc_ * sw) / den;
            bi = (sw - sc * sc_) / n;
            if (!(sc > 0.0f)) break;
        }
        const bfloat bs_bf = bfloat(best_s);
        const bfloat bb_bf = bfloat(best_b);
        dst_s[gid] = bs_bf;
        dst_b[gid] = bb_bf;
        const half hs = half(bs_bf);
        const half hb = half(bb_bf);
        const float inv = best_s > 0.0f ? 1.0f / best_s : 0.0f;
        device uint* dw = dst_w + ulong(row) * dst_row_u32 + g * 8u;
        for (uint k = 0; k < 8u; ++k) {
            uint word = 0u;
            for (uint j = 0; j < 8u; ++j) {
                const uint idx = k * 8u + j;
                const uint c = uint(clamp(rint((w[idx] - best_b) * inv), 0.0f, qmax));
                word |= c << (j * 4u);
                const float wa = float(fma(half(c), hs, hb));
                const float d = w[idx] - wa;
                err_sq = fma(d, d, err_sq);
                wa_sq = fma(wa, wa, wa_sq);
            }
            dw[k] = word;
        }
    }
    err_sq = simd_sum(err_sq);
    w_sq = simd_sum(w_sq);
    wa_sq = simd_sum(wa_sq);
    if (lane == 0u) {
        const float ee = 1.001f * sqrt(err_sq) + 0.002f * (sqrt(w_sq) + sqrt(wa_sq)) + 0.0006f * sqrt(wa_sq);
        err_eff[row] = mf_float_to_half_round_up(ee);
    }
}

// Build 3: 0-extra-weight-RAM certified error bound err_eff[row] for official 4-bit lm_head (AMX FP16 vs exact FP32 Q4).
// Grid: groups((rows + 1) / 2, threads: 64).
kernel void lm_head_norms_q4_cert(device const uint* src_w [[buffer(0)]],
                                  device const bfloat* src_s [[buffer(1)]],
                                  device const bfloat* src_b [[buffer(2)]],
                                  device half* err_eff [[buffer(3)]],
                                  constant CertBuildParams& p [[buffer(4)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint tg_id [[threadgroup_position_in_grid]]) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint row = tg_id * 2u + sg;
    if (row >= p.rows) return;
    const uint n_grp = p.in_dim >> 6;
    const uint row_u32 = p.in_dim >> 3;
    float err_sq = 0.0f, w_sq = 0.0f, wa_sq = 0.0f;
    for (uint g = lane; g < n_grp; g += 32u) {
        const ulong gid = ulong(row) * n_grp + g;
        const bfloat sbf = src_s[gid], bbf = src_b[gid];
        const float s4 = float(sbf), b4 = float(bbf);
        const half hs = half(sbf), hb = half(bbf);
        const device uint* q = src_w + ulong(row) * row_u32 + g * 8u;
        for (uint k = 0; k < 8u; ++k) {
            const uint word = q[k];
            for (uint j = 0; j < 8u; ++j) {
                const uint c = (word >> (j * 4u)) & 15u;
                const float w_ex = fma(float(c), s4, b4);
                const float w_amx = float(fma(half(c), hs, hb));
                const float d = w_ex - w_amx;
                err_sq = fma(d, d, err_sq);
                w_sq = fma(w_ex, w_ex, w_sq);
                wa_sq = fma(w_amx, w_amx, wa_sq);
            }
        }
    }
    err_sq = simd_sum(err_sq);
    w_sq = simd_sum(w_sq);
    wa_sq = simd_sum(wa_sq);
    if (lane == 0u) {
        const float ee = 1.001f * sqrt(err_sq) + 0.0015f * (sqrt(w_sq) + sqrt(wa_sq)) + 0.0006f * sqrt(wa_sq);
        err_eff[row] = mf_float_to_half_round_up(ee);
    }
}

// Pass 0: Compute ||x[r]||_2, x[r] . mu, clear cand_count[r], and flag overflow on non-finite or |x| > 65000.
// Grid: groups(rows, threads: 256).
kernel void lm_head_cert_norms(device const float* x [[buffer(0)]],
                               device const float* mu [[buffer(1)]],
                               device float* x_norm [[buffer(2)]],
                               device float* mu_dot [[buffer(3)]],
                               device atomic_uint* cand_count [[buffer(4)]],
                               device uint* overflow [[buffer(5)]],
                               constant CertNormParams& p [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint r [[threadgroup_position_in_grid]]) {
    if (r >= p.rows) return;
    const device float* xr = x + ulong(r) * p.in_dim;
    float ss = 0.0f, md = 0.0f;
    uint bad = 0u;
    for (uint d = tid; d < p.in_dim; d += 256u) {
        const float xv = xr[d];
        if (!isfinite(xv) || fabs(xv) > 65000.0f) bad = 1u;
        ss = fma(xv, xv, ss);
        if (p.has_mean != 0u) md = fma(xv, mu[d], md);
    }
    threadgroup float sh[8];
    threadgroup uint sh_bad[8];
    const float tot_ss = mf_block_sum_256(ss, sh, tid);
    const float tot_md = (p.has_mean != 0u) ? mf_block_sum_256(md, sh, tid) : 0.0f;
    const uint sg_bad = simd_any(bad != 0u) ? 1u : 0u;
    if ((tid & 31u) == 0u) sh_bad[tid >> 5] = sg_bad;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint any_bad = 0u;
        for (uint s = 0; s < 8u; ++s) any_bad |= sh_bad[s];
        if (!isfinite(tot_ss) || (p.has_mean != 0u && !isfinite(tot_md))) any_bad = 1u;
        x_norm[r] = (any_bad != 0u) ? INFINITY : sqrt(tot_ss);
        mu_dot[r] = (p.has_mean != 0u && any_bad == 0u) ? tot_md : 0.0f;
        atomic_store_explicit(&cand_count[r], 0u, memory_order_relaxed);
        overflow[r] = any_bad;
    }
}

// Pass 1: AMX 4-bit screening (BM=8, BN=16, BK=128, WK=4) emitting FP16 rounded-up ub[m, v] and per-TG
// (max_lb, best_low, best_idx) in a single pass over the 4-bit weights.
// Grid: groups(nTg, threads: 128).
kernel void lm_head_cert_pass1_q4_sg(device const float* x [[buffer(0)]],
                                     device const uint* weight [[buffer(1)]],
                                     device const bfloat* scales [[buffer(2)]],
                                     device const bfloat* biases [[buffer(3)]],
                                     device const half* err_eff [[buffer(4)]],
                                     device const float* x_norm [[buffer(5)]],
                                     device half* ub_out [[buffer(6)]],
                                     device float* tg_max_lb [[buffer(7)]],
                                     device float* tg_best_low [[buffer(8)]],
                                     device int* tg_best_idx [[buffer(9)]],
                                     constant CertPass1Params& p [[buffer(10)]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint tg_id [[threadgroup_position_in_grid]]) {
    constexpr uint BK = 128u;
    constexpr uint WK = 4u;
    constexpr uint TN = 2u;
    const short qid = short(lane >> 2);
    const uint fm = uint((qid & 4) + ((short(lane) >> 1) & 3));
    const uint fn = uint(((qid & 2) << 1) + ((short(lane) & 1) << 1));

    const uint n_grp = p.in_dim >> 6;
    const uint row_u32 = p.in_dim >> 3;
    const bool x_ok[2] = { fn < p.rows, (fn + 1u) < p.rows };
    const float xn[2] = { x_ok[0] ? x_norm[fn] : 0.0f, x_ok[1] ? x_norm[fn + 1u] : 0.0f };

    float best_lb[2] = { -INFINITY, -INFINITY };
    float best_low_v[2] = { -INFINITY, -INFINITY };
    uint best_low_i[2] = { MF_AM_NONE, MF_AM_NONE };
    threadgroup float Ps[(WK - 1u) * TN * 2u * 32u];

    const uint base_tg = tg_id * p.passes * 16u;
    for (uint pass = 0; pass < p.passes; ++pass) {
        const uint y_col = base_tg + pass * 16u;
        if (y_col >= p.vocab) break;
        const uint rn[2] = { y_col + fm, y_col + 8u + fm };
        const bool w_ok[2] = { rn[0] < p.vocab, rn[1] < p.vocab };

        simdgroup_matrix<float, 8, 8> C[TN];
        for (uint t = 0; t < TN; ++t) C[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = sg * BK; k < p.in_dim; k += WK * BK) {
            const bool k_x_ok = (k + 16u * fm) < p.in_dim;
            half4 xs[2][4];
            for (uint j = 0; j < 2u; ++j) {
                if (x_ok[j] && k_x_ok) {
                    const device float4* xp = (const device float4*)(x + ulong(fn + j) * p.in_dim + k + 16u * fm);
                    xs[j][0] = half4(xp[0]); xs[j][1] = half4(xp[1]); xs[j][2] = half4(xp[2]); xs[j][3] = half4(xp[3]);
                } else {
                    xs[j][0] = half4(0.0h); xs[j][1] = half4(0.0h); xs[j][2] = half4(0.0h); xs[j][3] = half4(0.0h);
                }
            }
            const uint k_w = k + 16u * fn;
            const bool k_w_ok = k_w < p.in_dim;
            const uint w_off = k_w >> 3;
            const uint g_idx = k_w >> 6;
            uint ws[TN][4];
            half sc[TN], bs[TN];
            for (uint t = 0; t < TN; ++t) {
                if (w_ok[t] && k_w_ok) {
                    const device uint* wp = weight + ulong(rn[t]) * row_u32 + w_off;
                    ws[t][0] = wp[0]; ws[t][1] = wp[1]; ws[t][2] = wp[2]; ws[t][3] = wp[3];
                    const ulong si = ulong(rn[t]) * n_grp + g_idx;
                    sc[t] = half(scales[si]);
                    bs[t] = half(biases[si]);
                } else {
                    ws[t][0] = 0u; ws[t][1] = 0u; ws[t][2] = 0u; ws[t][3] = 0u;
                    sc[t] = half(0.0h); bs[t] = half(0.0h);
                }
            }
            for (uint g = 0; g < 4u; ++g) {
                const half4 x0v = xs[0][g];
                const half4 x1v = xs[1][g];
                const half2 bv[4] = {
                    half2(x0v.x, x1v.x), half2(x0v.y, x1v.y),
                    half2(x0v.z, x1v.z), half2(x0v.w, x1v.w)
                };
                for (uint t = 0; t < TN; ++t) {
                    const uint lo = ws[t][g >> 1];
                    const uint hi = ws[t][2u + (g >> 1)];
                    const uint q = ((g & 1u) == 0u) ? ((lo & 0xffffu) | (hi << 16))
                                                    : ((lo >> 16) | (hi & 0xffff0000u));
                    for (uint i = 0; i < 4u; ++i) {
                        const uint pk = (q >> (4u * i)) & 0x000f000fu;
                        const half2 v = as_type<half2>(pk | 0x64006400u) - half2(1024.0h);
                        mf_mma_h_f32(C[t], fma(v, sc[t], bs[t]), bv[i]);
                    }
                }
            }
        }
        if (sg > 0u) {
            threadgroup float* p_dst = Ps + (sg - 1u) * (TN * 2u * 32u) + lane;
            for (uint t = 0; t < TN; ++t) {
                p_dst[(t * 2u + 0u) * 32u] = C[t].thread_elements()[0];
                p_dst[(t * 2u + 1u) * 32u] = C[t].thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint s = 0; s < WK - 1u; ++s) {
                const threadgroup float* p_src = Ps + s * (TN * 2u * 32u) + lane;
                for (uint t = 0; t < TN; ++t) {
                    C[t].thread_elements()[0] += p_src[(t * 2u + 0u) * 32u];
                    C[t].thread_elements()[1] += p_src[(t * 2u + 1u) * 32u];
                }
            }
            for (uint t = 0; t < TN; ++t) {
                if (!w_ok[t]) continue;
                const uint idx = rn[t];
                const float er = float(err_eff[idx]);
                for (uint j = 0; j < 2u; ++j) {
                    if (!x_ok[j]) continue;
                    const float sc_low = C[t].thread_elements()[j];
                    const float rad = fma(er, xn[j], fma(p.slack_scale, xn[j], p.slack_abs)) * 1.0005f;
                    const float lb = sc_low - rad;
                    const float ub = sc_low + rad;
                    ub_out[ulong(fn + j) * p.vocab + idx] = mf_ub_to_half_round_up(ub);
                    if (lb > best_lb[j]) best_lb[j] = lb;
                    if (sc_low > best_low_v[j] || (sc_low == best_low_v[j] && idx < best_low_i[j])) {
                        best_low_v[j] = sc_low;
                        best_low_i[j] = idx;
                    }
                }
            }
        }
        if (pass + 1u < p.passes) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        threadgroup float sh_lb[8][8];
        threadgroup float sh_v[8][8];
        threadgroup uint sh_i[8][8];
        for (uint j = 0; j < 2u; ++j) {
            sh_lb[fn + j][fm] = best_lb[j];
            sh_v[fn + j][fm] = best_low_v[j];
            sh_i[fn + j][fm] = best_low_i[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < p.rows) {
            float blb = -INFINITY;
            float bv = -INFINITY;
            uint bi = MF_AM_NONE;
            for (uint r = 0; r < 8u; ++r) {
                const float lb = sh_lb[lane][r];
                if (lb > blb) blb = lb;
                const float v = sh_v[lane][r];
                const uint idx = sh_i[lane][r];
                if (idx != MF_AM_NONE && (v > bv || (v == bv && idx < bi))) { bv = v; bi = idx; }
            }
            tg_max_lb[lane * p.n_tg + tg_id] = blb;
            tg_best_low[lane * p.n_tg + tg_id] = bv;
            tg_best_idx[lane * p.n_tg + tg_id] = int(bi);
        }
    }
}

// Helper for Pass 1b: reduce per-TG max_lb and top-2 distinct (best_low, best_idx) across 256 threads.
inline void mf_cert_pass1b_reduce(device const float* tg_max_lb, device const float* tg_best_low,
                                  device const int* tg_best_idx, uint n_tg, uint m, uint tid,
                                  threadgroup float* sh_lb, threadgroup float* sh_v0, threadgroup uint* sh_i0,
                                  threadgroup float* sh_v1, threadgroup uint* sh_i1,
                                  threadgroup uint* sh_cand, threadgroup float* sh_max_lb) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint base = m * n_tg;
    float local_lb = -INFINITY;
    float v0 = -INFINITY, v1 = -INFINITY;
    uint i0 = MF_AM_NONE, i1 = MF_AM_NONE;
    for (uint i = tid; i < n_tg; i += 256u) {
        const float lb = tg_max_lb[base + i];
        if (lb > local_lb) local_lb = lb;
        const float v = tg_best_low[base + i];
        const uint idx = uint(tg_best_idx[base + i]);
        if (idx == MF_AM_NONE) continue;
        if (idx == i0) { if (v > v0) v0 = v; }
        else if (v > v0 || (v == v0 && idx < i0)) { v1 = v0; i1 = i0; v0 = v; i0 = idx; }
        else if (idx == i1) { if (v > v1) v1 = v; }
        else if (v > v1 || (v == v1 && idx < i1)) { v1 = v; i1 = idx; }
    }
    const float sg_lb = simd_max(local_lb);
    if (lane == 0u) sh_lb[sg] = sg_lb;
    sh_v0[tid] = v0; sh_i0[tid] = i0;
    sh_v1[tid] = v1; sh_i1[tid] = i1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        float bv0 = -INFINITY, bv1 = -INFINITY;
        uint bi0 = MF_AM_NONE, bi1 = MF_AM_NONE;
        const uint b = sg * 32u;
        for (uint k = 0; k < 32u; ++k) {
            const float a0 = sh_v0[b + k], a1 = sh_v1[b + k];
            const uint j0 = sh_i0[b + k], j1 = sh_i1[b + k];
            if (j0 != MF_AM_NONE) {
                if (j0 == bi0) { if (a0 > bv0) bv0 = a0; }
                else if (a0 > bv0 || (a0 == bv0 && j0 < bi0)) { bv1 = bv0; bi1 = bi0; bv0 = a0; bi0 = j0; }
                else if (j0 != bi1 && (a0 > bv1 || (a0 == bv1 && j0 < bi1))) { bv1 = a0; bi1 = j0; }
            }
            if (j1 != MF_AM_NONE) {
                if (j1 == bi0) { if (a1 > bv0) bv0 = a1; }
                else if (a1 > bv0 || (a1 == bv0 && j1 < bi0)) { bv1 = bv0; bi1 = bi0; bv0 = a1; bi0 = j1; }
                else if (j1 != bi1 && (a1 > bv1 || (a1 == bv1 && j1 < bi1))) { bv1 = a1; bi1 = j1; }
            }
        }
        sh_v0[sg] = bv0; sh_i0[sg] = bi0;
        sh_v1[sg] = bv1; sh_i1[sg] = bi1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float glb = -INFINITY;
        float fv0 = -INFINITY, fv1 = -INFINITY;
        uint fi0 = MF_AM_NONE, fi1 = MF_AM_NONE;
        for (uint s = 0; s < 8u; ++s) {
            if (sh_lb[s] > glb) glb = sh_lb[s];
            const float a0 = sh_v0[s], a1 = sh_v1[s];
            const uint j0 = sh_i0[s], j1 = sh_i1[s];
            if (j0 != MF_AM_NONE) {
                if (j0 == fi0) { if (a0 > fv0) fv0 = a0; }
                else if (a0 > fv0 || (a0 == fv0 && j0 < fi0)) { fv1 = fv0; fi1 = fi0; fv0 = a0; fi0 = j0; }
                else if (j0 != fi1 && (a0 > fv1 || (a0 == fv1 && j0 < fi1))) { fv1 = a0; fi1 = j0; }
            }
            if (j1 != MF_AM_NONE) {
                if (j1 == fi0) { if (a1 > fv0) fv0 = a1; }
                else if (a1 > fv0 || (a1 == fv0 && j1 < fi0)) { fv1 = fv0; fi1 = fi0; fv0 = a1; fi0 = j1; }
                else if (j1 != fi1 && (a1 > fv1 || (a1 == fv1 && j1 < fi1))) { fv1 = a1; fi1 = j1; }
            }
        }
        sh_cand[0] = fi0;
        sh_cand[1] = fi1;
        sh_max_lb[0] = glb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Pass 1b (Q8): Reduce global max_lb + top-2 distinct low-bit winners and tighten threshold with exact Q8 logits.
// Grid: groups(rows, threads: 256).
kernel void lm_head_cert_pass1b_q8(device const float* x [[buffer(0)]],
                                   device const uint* weight [[buffer(1)]],
                                   device const bfloat* scales [[buffer(2)]],
                                   device const bfloat* biases [[buffer(3)]],
                                   device const float* tg_max_lb [[buffer(4)]],
                                   device const float* tg_best_low [[buffer(5)]],
                                   device const int* tg_best_idx [[buffer(6)]],
                                   device const float* mu_dot [[buffer(7)]],
                                   device const uint* overflow [[buffer(8)]],
                                   device float* threshold_out [[buffer(9)]],
                                   constant CertPass1bParams& p [[buffer(10)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint m [[threadgroup_position_in_grid]]) {
    if (overflow[m] != 0u) {
        if (tid == 0u) threshold_out[m] = -INFINITY;
        return;
    }
    threadgroup float sh_lb[8];
    threadgroup float sh_v0[256], sh_v1[256];
    threadgroup uint sh_i0[256], sh_i1[256];
    threadgroup uint sh_cand[2];
    threadgroup float sh_max_lb[1];
    threadgroup float sh_ex[2];
    mf_cert_pass1b_reduce(tg_max_lb, tg_best_low, tg_best_idx, p.n_tg, m, tid,
                          sh_lb, sh_v0, sh_i0, sh_v1, sh_i1, sh_cand, sh_max_lb);
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (sg < 2u) {
        const uint row = sh_cand[sg];
        float val = -INFINITY;
        if (row != MF_AM_NONE) {
            const uint n_grp = p.in_dim >> 6;
            const uint n_u2 = p.in_dim >> 3;
            const device uchar4* wb = (const device uchar4*)weight;
            const device float4* x4 = (const device float4*)(x + ulong(m) * p.in_dim);
            float acc = 0.0f;
            for (uint pk = lane; pk < n_u2; pk += 32u) {
                const float4 a0 = x4[pk * 2u];
                const float4 a1 = x4[pk * 2u + 1u];
                const float4 s = a0 + a1;
                const float xsum = (s.x + s.y) + (s.z + s.w);
                const uint g = pk >> 3;
                const ulong woff = ulong(row) * (n_u2 * 2u) + pk * 2u;
                const ulong g_off = ulong(row) * n_grp + g;
                float4 d = a0 * float4(wb[woff]);
                d = fma(a1, float4(wb[woff + 1u]), d);
                acc = fma(float(scales[g_off]), (d.x + d.y) + (d.z + d.w), fma(float(biases[g_off]), xsum, acc));
            }
            val = simd_sum(acc);
        }
        if (lane == 0u) sh_ex[sg] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float best_ex = max(sh_ex[0], sh_ex[1]);
        float thr = sh_max_lb[0];
        if (isfinite(best_ex)) {
            const float shifted = best_ex - mu_dot[m];
            if (isfinite(shifted)) thr = max(thr, shifted - 2e-4f);
        }
        threshold_out[m] = thr;
    }
}

// Pass 1b (Q4): Reduce global max_lb + top-2 distinct low-bit winners and tighten threshold with exact Q4 logits.
// Grid: groups(rows, threads: 256).
kernel void lm_head_cert_pass1b_q4(device const float* x [[buffer(0)]],
                                   device const uint* weight [[buffer(1)]],
                                   device const bfloat* scales [[buffer(2)]],
                                   device const bfloat* biases [[buffer(3)]],
                                   device const float* tg_max_lb [[buffer(4)]],
                                   device const float* tg_best_low [[buffer(5)]],
                                   device const int* tg_best_idx [[buffer(6)]],
                                   device const float* mu_dot [[buffer(7)]],
                                   device const uint* overflow [[buffer(8)]],
                                   device float* threshold_out [[buffer(9)]],
                                   constant CertPass1bParams& p [[buffer(10)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint m [[threadgroup_position_in_grid]]) {
    if (overflow[m] != 0u) {
        if (tid == 0u) threshold_out[m] = -INFINITY;
        return;
    }
    threadgroup float sh_lb[8];
    threadgroup float sh_v0[256], sh_v1[256];
    threadgroup uint sh_i0[256], sh_i1[256];
    threadgroup uint sh_cand[2];
    threadgroup float sh_max_lb[1];
    threadgroup float sh_ex[2];
    mf_cert_pass1b_reduce(tg_max_lb, tg_best_low, tg_best_idx, p.n_tg, m, tid,
                          sh_lb, sh_v0, sh_i0, sh_v1, sh_i1, sh_cand, sh_max_lb);
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    if (sg < 2u) {
        const uint row = sh_cand[sg];
        float val = -INFINITY;
        if (row != MF_AM_NONE) {
            const uint n_grp = p.in_dim >> 6;
            const uint n_u32 = p.in_dim >> 3;
            const device float4* x4 = (const device float4*)(x + ulong(m) * p.in_dim);
            float acc = 0.0f;
            for (uint pk = lane; pk < n_u32; pk += 32u) {
                const MfX4 xt = mf_x4_prep(x4[pk * 2u], x4[pk * 2u + 1u]);
                const uint g = pk >> 3;
                const ulong goff = ulong(row) * n_grp + g;
                acc = fma(float(scales[goff]), mf_dot4_fast(weight[ulong(row) * n_u32 + pk], xt),
                          fma(float(biases[goff]), xt.xsum, acc));
            }
            val = simd_sum(acc);
        }
        if (lane == 0u) sh_ex[sg] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float best_ex = max(sh_ex[0], sh_ex[1]);
        float thr = sh_max_lb[0];
        if (isfinite(best_ex)) {
            const float shifted = best_ex - mu_dot[m];
            if (isfinite(shifted)) thr = max(thr, shifted - 2e-4f);
        }
        threshold_out[m] = thr;
    }
}

// Pass 2: Scan FP16 ub[m, 0..<vocab] and collect all surviving vocab indices with !(float(ub) < threshold[m] - margin).
// A margin of 0 keeps every possible argmax, a larger one every token whose logit may be that close to the largest.
// Grid: groups((vocab + 2047) / 2048, rows, threads: 256).
kernel void lm_head_cert_filter(device const half* ub_out [[buffer(0)]],
                                device const float* threshold [[buffer(1)]],
                                device int* cand [[buffer(2)]],
                                device atomic_uint* cand_count [[buffer(3)]],
                                device uint* overflow [[buffer(4)]],
                                constant CertFilterParams& p [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint m = tgp.y;
    if (overflow[m] != 0u) return;
    const float thr = threshold[m] - p.margin;
    const ulong row_off = ulong(m) * p.vocab;
    const uint lane = tid & 31u;
    for (uint k = 0; k < 8u; ++k) {
        const uint v = tgp.x * 2048u + k * 256u + tid;
        const bool pass = (v < p.vocab) && !(float(ub_out[row_off + v]) < thr);
        const uint lc = pass ? 1u : 0u;
        const uint pref = simd_prefix_exclusive_sum(lc);
        const uint tot = simd_sum(lc);
        if (tot > 0u) {
            uint base = 0u;
            if (lane == 0u) base = atomic_fetch_add_explicit(&cand_count[m], tot, memory_order_relaxed);
            base = simd_broadcast_first(base);
            if (base + tot > p.max_cands) {
                if (lane == 0u) overflow[m] = 1u;
            } else if (pass) {
                cand[ulong(m) * p.max_cands + base + pref] = int(v);
            }
        }
    }
}

// Pass 3 (Q8): Exact official 8-bit rescoring of certified survivors (or automatic full-vocab fallback on overflow).
// Feeds unchanged lm_head_stage2_reduce with exact lowest-index tie breaking!
// Grid: groups(nParts, rows, threads: 64).
kernel void lm_head_cert_rescore_q8(device const float* x [[buffer(0)]],
                                    device const uint* weight [[buffer(1)]],
                                    device const bfloat* scales [[buffer(2)]],
                                    device const bfloat* biases [[buffer(3)]],
                                    device const int* cand [[buffer(4)]],
                                    device const uint* cand_count [[buffer(5)]],
                                    device const uint* overflow [[buffer(6)]],
                                    device float* part_max [[buffer(7)]],
                                    device int* part_idx [[buffer(8)]],
                                    device float* part_sum [[buffer(9)]],
                                    constant CertRescoreParams& p [[buffer(10)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint m = tgp.y;
    const uint tg_id = tgp.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint cnt = cand_count[m];
    const bool full_fb = (overflow[m] != 0u) || (cnt == 0u) || (cnt > p.max_cands);
    const uint total = full_fb ? p.vocab : cnt;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u2 = p.in_dim >> 3;
    const device uchar4* wb = (const device uchar4*)weight;
    const device float4* x4 = (const device float4*)(x + ulong(m) * p.in_dim);
    float best_v = -INFINITY, dummy_s = 0.0f;
    uint best_i = MF_AM_NONE;
    for (uint ci = tg_id * 2u + sg; ci < total; ci += p.n_tg * 2u) {
        const uint row = full_fb ? ci : uint(cand[ulong(m) * p.max_cands + ci]);
        float acc = 0.0f;
        for (uint pk = lane; pk < n_u2; pk += 32u) {
            const float4 a0 = x4[pk * 2u];
            const float4 a1 = x4[pk * 2u + 1u];
            const float4 s = a0 + a1;
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const uint g = pk >> 3;
            const ulong woff = ulong(row) * (n_u2 * 2u) + pk * 2u;
            const ulong g_off = ulong(row) * n_grp + g;
            float4 d = a0 * float4(wb[woff]);
            d = fma(a1, float4(wb[woff + 1u]), d);
            acc = fma(float(scales[g_off]), (d.x + d.y) + (d.z + d.w), fma(float(biases[g_off]), xsum, acc));
        }
        const float val = simd_sum(acc);
        if (lane == 0u) mf_am_push(best_v, best_i, dummy_s, val, row, false);
    }
    threadgroup float tg_max[2];
    threadgroup uint tg_idx[2];
    if (lane == 0u) { tg_max[sg] = best_v; tg_idx[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fm = tg_max[0], fs = 0.0f;
        uint fi = tg_idx[0];
        mf_am_merge(fm, fi, fs, tg_max[1], tg_idx[1], 0.0f, false);
        const uint out_off = m * p.n_tg + tg_id;
        part_max[out_off] = fm;
        part_idx[out_off] = int(fi);
        part_sum[out_off] = 0.0f;
    }
}

// Pass 3 (Q4): Exact official 4-bit rescoring of certified survivors (or automatic full-vocab fallback on overflow).
// Grid: groups(nParts, rows, threads: 64).
kernel void lm_head_cert_rescore_q4(device const float* x [[buffer(0)]],
                                    device const uint* weight [[buffer(1)]],
                                    device const bfloat* scales [[buffer(2)]],
                                    device const bfloat* biases [[buffer(3)]],
                                    device const int* cand [[buffer(4)]],
                                    device const uint* cand_count [[buffer(5)]],
                                    device const uint* overflow [[buffer(6)]],
                                    device float* part_max [[buffer(7)]],
                                    device int* part_idx [[buffer(8)]],
                                    device float* part_sum [[buffer(9)]],
                                    constant CertRescoreParams& p [[buffer(10)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint m = tgp.y;
    const uint tg_id = tgp.x;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint cnt = cand_count[m];
    const bool full_fb = (overflow[m] != 0u) || (cnt == 0u) || (cnt > p.max_cands);
    const uint total = full_fb ? p.vocab : cnt;
    const uint n_grp = p.in_dim >> 6;
    const uint n_u32 = p.in_dim >> 3;
    const device float4* x4 = (const device float4*)(x + ulong(m) * p.in_dim);
    float best_v = -INFINITY, dummy_s = 0.0f;
    uint best_i = MF_AM_NONE;
    for (uint ci = tg_id * 2u + sg; ci < total; ci += p.n_tg * 2u) {
        const uint row = full_fb ? ci : uint(cand[ulong(m) * p.max_cands + ci]);
        float acc = 0.0f;
        for (uint pk = lane; pk < n_u32; pk += 32u) {
            const MfX4 xt = mf_x4_prep(x4[pk * 2u], x4[pk * 2u + 1u]);
            const uint g = pk >> 3;
            const ulong goff = ulong(row) * n_grp + g;
            acc = fma(float(scales[goff]), mf_dot4_fast(weight[ulong(row) * n_u32 + pk], xt),
                      fma(float(biases[goff]), xt.xsum, acc));
        }
        const float val = simd_sum(acc);
        if (lane == 0u) mf_am_push(best_v, best_i, dummy_s, val, row, false);
    }
    threadgroup float tg_max[2];
    threadgroup uint tg_idx[2];
    if (lane == 0u) { tg_max[sg] = best_v; tg_idx[sg] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fm = tg_max[0], fs = 0.0f;
        uint fi = tg_idx[0];
        mf_am_merge(fm, fi, fs, tg_max[1], tg_idx[1], 0.0f, false);
        const uint out_off = m * p.n_tg + tg_id;
        part_max[out_off] = fm;
        part_idx[out_off] = int(fi);
        part_sum[out_off] = 0.0f;
    }
}

// Pass 3 for sampling: exact official logits of the survivors, in the order of `cand`. Rows that overflowed are left
// to the caller. Grid: groups(nParts, rows, threads: 64).
kernel void lm_head_cert_score_q8(device const float* x [[buffer(0)]],
                                  device const uint* weight [[buffer(1)]],
                                  device const bfloat* scales [[buffer(2)]],
                                  device const bfloat* biases [[buffer(3)]],
                                  device const int* cand [[buffer(4)]],
                                  device const uint* cand_count [[buffer(5)]],
                                  device const uint* overflow [[buffer(6)]],
                                  device float* logits [[buffer(7)]],
                                  constant CertRescoreParams& p [[buffer(8)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint m = tgp.y;
    const uint lane = tid & 31u;
    const uint cnt = cand_count[m];
    if (overflow[m] != 0u || cnt > p.max_cands) return;
    const uint n_grp = p.in_dim >> 6;
    const uint n_pk = p.in_dim >> 3;
    const device float4* x4 = (const device float4*)(x + ulong(m) * p.in_dim);
    for (uint ci = tgp.x * 2u + (tid >> 5); ci < cnt; ci += p.n_tg * 2u) {
        const uint row = uint(cand[ulong(m) * p.max_cands + ci]);
        float acc = 0.0f;
        for (uint pk = lane; pk < n_pk; pk += 32u) {
            const ulong g_off = ulong(row) * n_grp + (pk >> 3);
            const float4 a0 = x4[pk * 2u];
            const float4 a1 = x4[pk * 2u + 1u];
            const float4 s = a0 + a1;
            const float xsum = (s.x + s.y) + (s.z + s.w);
            const device uchar4* wb = (const device uchar4*)weight + ulong(row) * (n_pk * 2u) + pk * 2u;
            float4 d = a0 * float4(wb[0]);
            d = fma(a1, float4(wb[1]), d);
            acc = fma(float(scales[g_off]), (d.x + d.y) + (d.z + d.w), fma(float(biases[g_off]), xsum, acc));
        }
        const float val = simd_sum(acc);
        if (lane == 0u) logits[ulong(m) * p.max_cands + ci] = val;
    }
}

kernel void lm_head_cert_score_q4(device const float* x [[buffer(0)]],
                                  device const uint* weight [[buffer(1)]],
                                  device const bfloat* scales [[buffer(2)]],
                                  device const bfloat* biases [[buffer(3)]],
                                  device const int* cand [[buffer(4)]],
                                  device const uint* cand_count [[buffer(5)]],
                                  device const uint* overflow [[buffer(6)]],
                                  device float* logits [[buffer(7)]],
                                  constant CertRescoreParams& p [[buffer(8)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint m = tgp.y;
    const uint lane = tid & 31u;
    const uint cnt = cand_count[m];
    if (overflow[m] != 0u || cnt > p.max_cands) return;
    const uint n_grp = p.in_dim >> 6;
    const uint n_pk = p.in_dim >> 3;
    const device float4* x4 = (const device float4*)(x + ulong(m) * p.in_dim);
    for (uint ci = tgp.x * 2u + (tid >> 5); ci < cnt; ci += p.n_tg * 2u) {
        const uint row = uint(cand[ulong(m) * p.max_cands + ci]);
        float acc = 0.0f;
        for (uint pk = lane; pk < n_pk; pk += 32u) {
            const ulong g_off = ulong(row) * n_grp + (pk >> 3);
            const MfX4 xt = mf_x4_prep(x4[pk * 2u], x4[pk * 2u + 1u]);
            acc = fma(float(scales[g_off]), mf_dot4_fast(weight[ulong(row) * n_pk + pk], xt),
                      fma(float(biases[g_off]), xt.xsum, acc));
        }
        const float val = simd_sum(acc);
        if (lane == 0u) logits[ulong(m) * p.max_cands + ci] = val;
    }
}

// ---------------------------------------------------------------------------------------------
// 13. Pixtral Vision Encoder & Multimodal Projector kernels
// ---------------------------------------------------------------------------------------------

struct VisionRoPEParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
};

// In-place 2D axial split-half RoPE on Q and K ([seq_len, n_heads * head_dim]).
// cos_tab / sin_tab: [seq_len, head_dim / 2] (row-major FP32).
// Grid: threads (half_dim, n_heads, seq_len).
kernel void vision_rope_2d(device float* q [[buffer(0)]],
                           device float* k [[buffer(1)]],
                           device const float* cos_tab [[buffer(2)]],
                           device const float* sin_tab [[buffer(3)]],
                           constant VisionRoPEParams& p [[buffer(4)]],
                           uint3 gid [[thread_position_in_grid]]) {
    const uint half_dim = p.head_dim >> 1;
    const uint j = gid.x;
    const uint h = gid.y;
    const uint row = gid.z;
    if (j >= half_dim || h >= p.n_heads || row >= p.seq_len) return;
    const float c = cos_tab[ulong(row) * half_dim + j];
    const float s = sin_tab[ulong(row) * half_dim + j];
    const ulong base = ulong(row) * (p.n_heads * p.head_dim) + ulong(h) * p.head_dim;
    const float q0 = q[base + j];
    const float q1 = q[base + j + half_dim];
    q[base + j]            = q0 * c - q1 * s;
    q[base + j + half_dim] = q1 * c + q0 * s;
    const float k0 = k[base + j];
    const float k1 = k[base + j + half_dim];
    k[base + j]            = k0 * c - k1 * s;
    k[base + j + half_dim] = k1 * c + k0 * s;
}

struct VisionSDPAParams {
    uint seq_len;
    uint n_heads;
    uint head_dim;
    float scale;
};

// Bidirectional multi-head attention with an online softmax: every query row against all keys, 32 keys at a time, O(1) extra
// memory. Q, K, V, Out: [seq_len, n_heads * D] FP32, D a multiple of 32.
// D is a template parameter and the tile loops are unrolled on purpose. Each SIMD group keeps 8 query rows and their output
// in registers. With loop bounds known only at run time those arrays go to stack memory, which made this 5x slower.
// The order of additions is fixed: keys in blocks of 32, columns in tiles of 8. Changing it changes the last bits of embeddings.
// Grid: threadgroups (n_heads, rows of 64 queries, 1), threads (256, 1, 1).
#define MF_UNROLL _Pragma("clang loop unroll(full)")

inline void vision_stage_32x32(device const float* src, threadgroup float* dst, uint row, uint rows, uint stride, uint tid) {
    const uint r = tid >> 3, c = (tid & 7u) * 4u;
    *(threadgroup float4*)(dst + r * 36u + c) =
        row + r < rows ? *(device const float4*)(src + ulong(row + r) * stride + c) : float4(0.0f);
}

template <uint D>
[[max_total_threads_per_threadgroup(256)]]
kernel void vision_sdpa_bidirectional(device const float* Q [[buffer(0)]],
                                      device const float* K [[buffer(1)]],
                                      device const float* V [[buffer(2)]],
                                      device float* Out [[buffer(3)]],
                                      constant VisionSDPAParams& p [[buffer(4)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr uint STRIDE = 36u, SLICES = D / 32u, TILES = D / 8u;
    const uint h = tgp.x;
    if (h >= p.n_heads) return;
    const uint stride = p.n_heads * D, sg = tid >> 5, lane = tid & 31u;
    const uint q0 = (tgp.y * 8u + sg) * 8u;
    // This thread's two elements of an 8x8 tile: row fm, columns fn and fn + 1.
    const uint fm = ((lane >> 2) & 4u) + ((lane >> 1) & 3u);
    const uint fn = ((lane >> 1) & 4u) + ((lane & 1u) << 1);
    const uint q_row = q0 + fm;
    Q += h * D; K += h * D; V += h * D; Out += h * D;

    threadgroup float kv_sh[32 * STRIDE];       // a 32x32 slice of K or V, shared by the 64 query rows
    threadgroup float s_sh[64 * STRIDE];        // 8 rows of scores per SIMD group
    threadgroup float* sg_s = s_sh + sg * 8u * STRIDE;

    simdgroup_matrix<float, 8, 8> q_reg[TILES], o_reg[TILES];
    MF_UNROLL for (uint d = 0; d < TILES; ++d) {
        float2 v = 0.0f;
        if (q_row < p.seq_len) v = *(device const float2*)(Q + ulong(q_row) * stride + d * 8u + fn);
        q_reg[d].thread_elements()[0] = v.x;
        q_reg[d].thread_elements()[1] = v.y;
        o_reg[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_row[8], l_row[8];
    for (uint r = 0; r < 8u; ++r) { m_row[r] = -INFINITY; l_row[r] = 0.0f; }

    for (uint k0 = 0; k0 < p.seq_len; k0 += 32u) {
        // 1. S = Q @ K^T (8 x 32)
        simdgroup_matrix<float, 8, 8> s_tiles[4];
        MF_UNROLL for (uint j = 0; j < 4u; ++j) s_tiles[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        MF_UNROLL for (uint s = 0; s < SLICES; ++s) {
            vision_stage_32x32(K + s * 32u, kv_sh, k0, p.seq_len, stride, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MF_UNROLL for (uint d = 0; d < 4u; ++d) MF_UNROLL for (uint j = 0; j < 4u; ++j) {
                simdgroup_matrix<float, 8, 8> k_mat;
                simdgroup_load(k_mat, kv_sh + j * 8u * STRIDE + d * 8u, STRIDE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_tiles[j], q_reg[s * 4u + d], k_mat, s_tiles[j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        MF_UNROLL for (uint j = 0; j < 4u; ++j) simdgroup_store(s_tiles[j], sg_s + j * 8u, STRIDE);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Online softmax over the 8 query rows, one key per lane
        float alpha_row[8];
        const bool valid_k = (k0 + lane) < p.seq_len;
        for (uint r = 0; r < 8u; ++r) {
            const float score = valid_k ? (sg_s[r * STRIDE + lane] * p.scale) : -INFINITY;
            const float rmax = simd_max(score);
            const float m_new = max(m_row[r], rmax);
            const float alpha = (m_row[r] == -INFINITY) ? 0.0f : exp(m_row[r] - m_new);
            const float pv = valid_k ? exp(score - m_new) : 0.0f;
            const float rsum = simd_sum(pv);
            l_row[r] = fma(l_row[r], alpha, rsum);
            m_row[r] = m_new;
            alpha_row[r] = alpha;
            sg_s[r * STRIDE + lane] = pv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 > 0u) {
            const float a_fm = alpha_row[fm];
            MF_UNROLL for (uint d = 0; d < TILES; ++d) {
                o_reg[d].thread_elements()[0] *= a_fm;
                o_reg[d].thread_elements()[1] *= a_fm;
            }
        }

        // 3. O += P @ V
        simdgroup_matrix<float, 8, 8> p_mat[4];
        MF_UNROLL for (uint j = 0; j < 4u; ++j) simdgroup_load(p_mat[j], sg_s + j * 8u, STRIDE);
        MF_UNROLL for (uint s = 0; s < SLICES; ++s) {
            vision_stage_32x32(V + s * 32u, kv_sh, k0, p.seq_len, stride, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            MF_UNROLL for (uint j = 0; j < 4u; ++j) MF_UNROLL for (uint d = 0; d < 4u; ++d) {
                simdgroup_matrix<float, 8, 8> v_mat;
                simdgroup_load(v_mat, kv_sh + j * 8u * STRIDE + d * 8u, STRIDE);
                simdgroup_multiply_accumulate(o_reg[s * 4u + d], p_mat[j], v_mat, o_reg[s * 4u + d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Final normalization & store
    if (q_row < p.seq_len) {
        const float inv_l = (l_row[fm] > 0.0f) ? (1.0f / l_row[fm]) : 0.0f;
        device float* orow = Out + ulong(q_row) * stride;
        MF_UNROLL for (uint d = 0; d < TILES; ++d) {
            orow[d * 8u + fn]      = o_reg[d].thread_elements()[0] * inv_l;
            orow[d * 8u + fn + 1u] = o_reg[d].thread_elements()[1] * inv_l;
        }
    }
}

template [[host_name("vision_sdpa_d32")]] kernel decltype(vision_sdpa_bidirectional<32>) vision_sdpa_bidirectional<32>;
template [[host_name("vision_sdpa_d64")]] kernel decltype(vision_sdpa_bidirectional<64>) vision_sdpa_bidirectional<64>;
template [[host_name("vision_sdpa_d96")]] kernel decltype(vision_sdpa_bidirectional<96>) vision_sdpa_bidirectional<96>;
template [[host_name("vision_sdpa_d128")]] kernel decltype(vision_sdpa_bidirectional<128>) vision_sdpa_bidirectional<128>;

// out[i] = silu(gate[i]) * up[i]  (in-place allowed when out == gate or out == up)
kernel void silu_mul_f32(device const float* gate [[buffer(0)]],
                         device const float* up [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant EltwiseParams& p [[buffer(3)]],
                         uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    const float g = gate[idx];
    out[idx] = (g / (1.0f + exp(-g))) * up[idx];
}

// GELU activation (in-place allowed). p.scalar != 0 -> PyTorch tanh approximation; 0 -> exact erf approximation.
kernel void gelu_f32(device const float* x [[buffer(0)]],
                     device float* out [[buffer(1)]],
                     constant EltwiseParams& p [[buffer(2)]],
                     uint idx [[thread_position_in_grid]]) {
    if (idx >= p.count) return;
    const float v = x[idx];
    if (p.scalar != 0.0f) {
        const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        out[idx] = 0.5f * v * (1.0f + tanh(inner));
    } else {
        // High-accuracy Abramowitz & Stegun 7.1.26 erf(|x|/sqrt(2)) approximation (< 1.5e-7 max error)
        const float z = fabs(v) * 0.7071067811865475f;
        const float t = 1.0f / (1.0f + 0.3275911f * z);
        const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
        const float erf_abs = 1.0f - poly * exp(-z * z);
        const float erf_val = v >= 0.0f ? erf_abs : -erf_abs;
        out[idx] = 0.5f * v * (1.0f + erf_val);
    }
}

struct PatchMergeParams {
    uint patch_h;
    uint patch_w;
    uint dim;
    uint merge_size;
};

// Mistral3PatchMerger unfold in exact (c, dy, dx) order matching PyTorch F.unfold on (1, D, H, W).
// src: [patch_h * patch_w, D] -> dst: [(patch_h/s) * (patch_w/s), D * s * s].
// Grid: threads (dim, merged_w, merged_h).
kernel void vision_patch_merge_unfold(device const float* src [[buffer(0)]],
                                      device float* dst [[buffer(1)]],
                                      constant PatchMergeParams& p [[buffer(2)]],
                                      uint3 gid [[thread_position_in_grid]]) {
    const uint s = p.merge_size;
    const uint mh = p.patch_h / s;
    const uint mw = p.patch_w / s;
    const uint c = gid.x;
    const uint x = gid.y;
    const uint y = gid.z;
    if (c >= p.dim || x >= mw || y >= mh) return;
    const uint s2 = s * s;
    const ulong dst_base = ulong(y * mw + x) * (p.dim * s2) + ulong(c) * s2;
    for (uint dy = 0; dy < s; ++dy) {
        for (uint dx = 0; dx < s; ++dx) {
            const uint sy = y * s + dy;
            const uint sx = x * s + dx;
            dst[dst_base + dy * s + dx] = src[ulong(sy * p.patch_w + sx) * p.dim + c];
        }
    }
}

struct ScatterVisionParams {
    uint rows;
    uint dim;
};

// Overwrite h[r, :] with vision_embeds[row_map[r], :] wherever row_map[r] >= 0.
// Grid: threads (dim, rows, 1).
kernel void scatter_vision_embeds(device float* h [[buffer(0)]],
                                  device const float* vision_embeds [[buffer(1)]],
                                  device const int* row_map [[buffer(2)]],
                                  constant ScatterVisionParams& p [[buffer(3)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.dim || r >= p.rows) return;
    const int src_row = row_map[r];
    if (src_row < 0) return;
    h[ulong(r) * p.dim + c] = vision_embeds[ulong(src_row) * p.dim + c];
}

// MARK: - Runtime PEFT LoRA (BF16 weights, FP32 accumulation, arbitrary rank >= 1)

struct LoRAParams {
    uint in_dim;
    uint rank;
    uint out_dim;
    uint rows;
    uint x_stride;
    uint out_stride;
    uint out_offset;
    float scale;
};

// mid[m, r] = sum_k x[m, k] * A[r, k]
// Grid: threadgroups (rank, rows, 1), 32 threads per threadgroup (1 simdgroup).
kernel void lora_down_bf16(device const float* x [[buffer(0)]],
                           device const bfloat* a [[buffer(1)]],
                           device float* mid [[buffer(2)]],
                           constant LoRAParams& p [[buffer(3)]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint2 tg [[threadgroup_position_in_grid]]) {
    const uint r = tg.x;
    const uint m = tg.y;
    if (r >= p.rank || m >= p.rows) return;
    const device float* xr = x + ulong(m) * p.x_stride;
    const device bfloat* ar = a + ulong(r) * p.in_dim;
    float acc = 0.0f;
    for (uint k = lane; k < p.in_dim; k += 32u) {
        acc += xr[k] * float(ar[k]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        mid[ulong(m) * p.rank + r] = acc;
    }
}

// out[m, out_offset + o] += scale * sum_r mid[m, r] * B[o, r]
// Grid: threads (out_dim, rows, 1).
kernel void lora_up_add_bf16(device const float* mid [[buffer(0)]],
                             device const bfloat* b [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant LoRAParams& p [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const uint o = gid.x;
    const uint m = gid.y;
    if (o >= p.out_dim || m >= p.rows) return;
    const device float* mr = mid + ulong(m) * p.rank;
    const device bfloat* br = b + ulong(o) * p.rank;
    float acc = 0.0f;
    for (uint r = 0; r < p.rank; ++r) {
        acc += mr[r] * float(br[r]);
    }
    out[ulong(m) * p.out_stride + p.out_offset + o] += p.scale * acc;
}
