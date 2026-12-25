// FP8 (OCP E4M3) attention cache for the 256-dim NoPE MQA layers and their 128-dim DSA indexer.
// Compiled into the same library as MistralShaders.metal and appended after it, so SDPAParams,
// SDPASplitParams, IndexerParams and mf_block_sum_256 come from there.
//
// The attention and indexer kernels are adapted from oMLX (https://github.com/jundot/omlx), Copyright 2025 oMLX contributors,
// licensed under the Apache License, Version 2.0. Modified for Chatporteur, which adds the FP8 rows. See NOTICE.
//
// Row format, as in Mistral's reference code (github.com/mistral/Mistral5-NemoChonk-Preview, Apache-2.0:
// mistral_large5/nvidia/sparse_mqa_fp8_cache.py and indexer.py):
//   K/V row      528 bytes = K e4m3 (256) | V e4m3 (256) | 4 FP32 scales (K0, K1, V0, V1)
//   indexer row  132 bytes = key e4m3 (128) | 1 FP32 scale
// One scale per 128 values: the smallest power of two >= max|x| / 448, so value = code * scale is exact.
//
// This library is compiled in fast-math mode and the GPU flushes FP32 subnormals, so encoding works on
// integer bits only. A group holding a NaN or Inf gets a NaN scale and reads back as NaN.

constant uint MF_FP8_KV_WORDS = 132u;     // 528 bytes
constant uint MF_FP8_INDEX_WORDS = 33u;   // 132 bytes

// ---- encode

// Biased FP32 exponent of the group scale for the largest |x| in the group (as bits):
// 0 = all zero (or FP32-subnormal), 255 = not finite. 448 = 1.75 * 2^8, so the scale's exponent is that of
// max|x| minus 8, plus one if its mantissa is above 1.75. Capped at 2^119 so that 256 * scale stays finite.
inline uint mf_fp8_scale_exp(uint amax) {
    if (amax >= 0x7F800000u) return 255u;
    if (amax < 0x00800000u) return 0u;
    return uint(clamp(int((amax + 0x1FFFFFu) >> 23) - 8, 1, 246));
}

inline uint mf_fp8_scale_bits(uint scale_exp) {
    return scale_exp == 255u ? 0x7FC00000u : (scale_exp << 23);
}

// x / scale as an E4M3 code: round to nearest, ties to even, saturating at +-448 (never the NaN code 0x7F).
inline uint mf_fp8_encode(uint bits, uint scale_exp) {
    const uint sign = (bits >> 24) & 0x80u;
    const uint a = bits & 0x7FFFFFFFu;
    if (a < 0x00800000u || scale_exp == 0u || scale_exp == 255u) return sign;
    const uint frac = a & 0x7FFFFFu;
    const int e = int(a >> 23) - int(scale_exp) + 127;   // biased FP32 exponent of x / scale
    if (e >= 121) {                                      // |x / scale| >= 2^-6: normal code
        const uint r = (uint(e) << 23) | frac;
        const uint code = ((r + 0x7FFFFu + ((r >> 20) & 1u)) >> 20) - 960u;
        return sign | min(code, 0x7Eu);
    }
    const int s = 141 - e;                               // subnormal code: multiples of 2^-9
    if (s > 24) return sign;
    const uint m = frac | 0x800000u;
    const uint q = m >> s;
    const uint rem = m & ((1u << s) - 1u);
    const uint half_way = 1u << (s - 1);
    return sign | (q + ((rem > half_way || (rem == half_way && (q & 1u) != 0u)) ? 1u : 0u));
}

// ---- decode

// Four codes * scale. A code's low 7 bits placed at bit 7 of a half are value / 256 (subnormals included),
// so scale256 = 256 * scale. Code 0x7F (NaN in E4M3) is never written and would read as 480.
inline float4 mf_fp8_decode4(uint w, float scale256) {
    const ushort4 c = ushort4(as_type<uchar4>(w));
    return float4(as_type<half4>(ushort4(((c & 0x80) << 8) | ((c & 0x7F) << 7)))) * scale256;
}

inline float mf_fp8_scale256(device const uint* p) { return as_type<float>(*p) * 256.0f; }

// ---- writing rows

struct FP8WriteParams {
    uint rows;
    uint src_stride;   // floats between source rows
    uint has_norm;     // indexer keys only: apply LayerNorm(weight, bias, eps) first
    float eps;
};

// K and V [rows, 256] FP32 -> 528-byte rows. Grid: threadgroups (rows), threads 256.
kernel void fp8_kv_write(device const uint* k [[buffer(0)]],
                         device const uint* v [[buffer(1)]],
                         device uchar* cache [[buffer(2)]],
                         constant FP8WriteParams& p [[buffer(3)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint row [[threadgroup_position_in_grid]]) {
    if (row >= p.rows) return;
    const uint kb = k[ulong(row) * p.src_stride + tid];
    const uint vb = v[ulong(row) * p.src_stride + tid];
    const uint sg = tid >> 5;
    threadgroup uint2 sh[8];
    const uint2 m = simd_max(uint2(kb, vb) & 0x7FFFFFFFu);
    if ((tid & 31u) == 0u) sh[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint g = tid >> 7;
    const uint2 amax = max(max(sh[g * 4u], sh[g * 4u + 1u]), max(sh[g * 4u + 2u], sh[g * 4u + 3u]));
    const uint ks = mf_fp8_scale_exp(amax.x), vs = mf_fp8_scale_exp(amax.y);
    device uchar* r = cache + ulong(row) * (MF_FP8_KV_WORDS * 4u);
    r[tid] = uchar(mf_fp8_encode(kb, ks));
    r[256u + tid] = uchar(mf_fp8_encode(vb, vs));
    if ((tid & 127u) == 0u) {
        device uint* scales = (device uint*)(r + 512u);
        scales[g] = mf_fp8_scale_bits(ks);
        scales[2u + g] = mf_fp8_scale_bits(vs);
    }
}

// Indexer keys [rows, 128] FP32, optionally through the same LayerNorm as `layer_norm`, -> 132-byte rows.
// Grid: threadgroups (rows), threads 256.
kernel void fp8_indexer_key_write(device const uint* x [[buffer(0)]],
                                  device const float* weight [[buffer(1)]],
                                  device const float* bias [[buffer(2)]],
                                  device uchar* cache [[buffer(3)]],
                                  constant FP8WriteParams& p [[buffer(4)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint row [[threadgroup_position_in_grid]]) {
    if (row >= p.rows) return;
    const bool active = tid < 128u;
    uint b = active ? x[ulong(row) * p.src_stride + tid] : 0u;
    if (p.has_norm != 0u) {
        threadgroup float sum[8];
        const float xv = as_type<float>(b);
        const float mean = mf_block_sum_256(xv, sum, tid) / 128.0f;
        const float d = active ? xv - mean : 0.0f;
        const float inv = rsqrt(mf_block_sum_256(d * d, sum, tid) / 128.0f + p.eps);
        b = active ? as_type<uint>((xv - mean) * inv * weight[tid] + bias[tid]) : 0u;
    }
    threadgroup uint sh[8];
    const uint m = simd_max(b & 0x7FFFFFFFu);
    if ((tid & 31u) == 0u) sh[tid >> 5] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;
    const uint se = mf_fp8_scale_exp(max(max(sh[0], sh[1]), max(sh[2], sh[3])));
    device uchar* r = cache + ulong(row) * (MF_FP8_INDEX_WORDS * 4u);
    r[tid] = uchar(mf_fp8_encode(b, se));
    if (tid == 0u) *(device uint*)(r + 128u) = mf_fp8_scale_bits(se);
}

// Round FP32 groups of 128 values to FP8 and back, in place. `fp8_indexer` also covers the indexer's queries:
// Mistral encodes each head's query this way and folds its scale into the head's weight, which gives the same score.
// Grid: threadgroups (groups), threads 128.
kernel void fp8_round_groups(device uint* x [[buffer(0)]],
                             constant uint& groups [[buffer(1)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint g [[threadgroup_position_in_grid]]) {
    if (g >= groups) return;
    const ulong i = ulong(g) * 128u + tid;
    const uint b = x[i];
    threadgroup uint sh[4];
    const uint m = simd_max(b & 0x7FFFFFFFu);
    if ((tid & 31u) == 0u) sh[tid >> 5] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint se = mf_fp8_scale_exp(max(max(sh[0], sh[1]), max(sh[2], sh[3])));
    x[i] = as_type<uint>(mf_fp8_decode4(mf_fp8_encode(b, se), as_type<float>(mf_fp8_scale_bits(se)) * 256.0f).x);
}

struct FP8DecodeParams {
    uint rows;
    uint row_words;
    uint groups;      // groups of 128 codes per row, followed by one scale each
};

// FP8 rows (either format) -> FP32 [rows, groups * 128]. Grid: threads (groups * 32, rows).
kernel void fp8_decode_rows(device const uint* cache [[buffer(0)]],
                            device float4* out [[buffer(1)]],
                            constant FP8DecodeParams& p [[buffer(2)]],
                            uint2 gid [[thread_position_in_grid]]) {
    device const uint* r = cache + ulong(gid.y) * p.row_words;
    out[ulong(gid.y) * p.groups * 32u + gid.x] =
        mf_fp8_decode4(r[gid.x], mf_fp8_scale256(r + p.groups * 32u + (gid.x >> 5)));
}

struct FP8CopyParams {
    uint rows;
    uint row_words;
};

// Copy whole rows as integers (`copy_rows_f32` may flush codes that look like FP32 subnormals; see copy_u32).
// Source and destination rows must not overlap. Grid: threads (row_words, rows).
kernel void fp8_copy_rows(device const uint* src [[buffer(0)]],
                          device uint* dst [[buffer(1)]],
                          constant FP8CopyParams& p [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    const ulong i = ulong(gid.y) * p.row_words + gid.x;
    dst[i] = src[i];
}

// ---- indexer scores: same arithmetic as indexer_scores, indexer_scores_small_t and indexer_scores_tiled

// Grid: threads (kv_len, q_len).
kernel void fp8_indexer_scores(device const float* q [[buffer(0)]],
                               device const uint* kc [[buffer(1)]],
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
    device const uint* kr = kc + ulong(j) * MF_FP8_INDEX_WORDS;
    const float s = mf_fp8_scale256(kr + 32);
    float score = 0.0f;
    for (uint hh = 0; hh < p.n_heads; ++hh) {
        device const float* qr = q + ulong(t) * p.q_stride + hh * 128u;
        float d = 0.0f;
        for (uint i = 0; i < 32u; ++i) {
            const float4 k4 = mf_fp8_decode4(kr[i], s);
            for (uint c = 0; c < 4u; ++c) d = fma(qr[i * 4u + c], k4[c], d);
        }
        score = fma(max(d, 0.0f), w[ulong(t) * p.w_stride + hh] * p.w_scale, score);
    }
    out[ulong(t) * p.kv_len + j] = score;
}

// 1...7 query rows. Grid: threadgroups ((kv_len + 31) / 32), threads 128.
kernel void fp8_indexer_scores_small_t(device const float* q [[buffer(0)]],
                                       device const uint* kc [[buffer(1)]],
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

    // Each SIMD group decodes 8 whole keys, 4 codes per lane.
    const uint d4 = lane * 4u;
    for (uint r = 0u; r < 8u; ++r) {
        const uint k = sg + r * 4u;
        const uint j = j_base + k;
        if (j < p.kv_len) {
            device const uint* kr = kc + ulong(j) * MF_FP8_INDEX_WORDS;
            const float4 kv = mf_fp8_decode4(kr[lane], mf_fp8_scale256(kr + 32));
            for (uint c = 0u; c < 4u; ++c) sh_k[d4 + c][k] = kv[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_len = p.q_len;
    const uint n_heads = p.n_heads;
    float scores[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};   // SIMD group 0 only

    for (uint h0 = 0u; h0 < n_heads; h0 += 4u) {
        const uint h = h0 + sg;
        if (h < n_heads) {
            device const float* qh = q + h * 128u;
            // Rows are read in groups of 1, 4 or 7; rows past q_len repeat row 0 and are never used.
            if (q_len == 1u) {
                float a = 0.0f;
                for (uint d = 0u; d < 128u; ++d) a = fma(sh_k[d][lane], qh[d], a);
                sh_dot[sg][0][lane] = a;
            } else if (q_len <= 4u) {
                float4 a = 0.0f;
                device const float* q1 = qh + p.q_stride;
                device const float* q2 = qh + ulong(q_len > 2u ? 2u : 0u) * p.q_stride;
                device const float* q3 = qh + ulong(q_len > 3u ? 3u : 0u) * p.q_stride;
                for (uint d = 0u; d < 128u; ++d) a = fma(float4(sh_k[d][lane]), float4(qh[d], q1[d], q2[d], q3[d]), a);
                for (uint t = 0u; t < 4u; ++t) sh_dot[sg][t][lane] = a[t];
            } else {
                float4 a = 0.0f;
                float3 b = 0.0f;
                device const float* q1 = qh + p.q_stride;
                device const float* q2 = qh + ulong(2u) * p.q_stride;
                device const float* q3 = qh + ulong(3u) * p.q_stride;
                device const float* q4 = qh + ulong(4u) * p.q_stride;
                device const float* q5 = qh + ulong(q_len > 5u ? 5u : 0u) * p.q_stride;
                device const float* q6 = qh + ulong(q_len > 6u ? 6u : 0u) * p.q_stride;
                for (uint d = 0u; d < 128u; ++d) {
                    const float kv = sh_k[d][lane];
                    a = fma(float4(kv), float4(qh[d], q1[d], q2[d], q3[d]), a);
                    b = fma(float3(kv), float3(q4[d], q5[d], q6[d]), b);
                }
                for (uint t = 0u; t < 4u; ++t) sh_dot[sg][t][lane] = a[t];
                for (uint t = 0u; t < 3u; ++t) sh_dot[sg][4u + t][lane] = b[t];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Head terms are added in head order, as in fp8_indexer_scores (see indexer_scores_small_t).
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

    if (sg == 0u) {
        const uint j = j_base + lane;
        if (j < p.kv_len) {
            const int b0 = int(p.kv_len) - int(q_len);
            for (uint t = 0u; t < q_len; ++t) {
                const bool masked = (int(j) > b0 + int(t)) ||
                    (p.tree_split > 0u && t >= p.tree_split && int(j) > b0 && int(j) < b0 + int(p.tree_split));
                out[ulong(t) * p.kv_len + j] = masked ? -INFINITY : scores[t];
            }
        }
    }
}

// 32 x 32 tiles. Grid: threadgroups ((kv_len + 31) / 32, (q_len + 31) / 32), threads 128.
kernel void fp8_indexer_scores_tiled(device const float* q [[buffer(0)]],
                                     device const uint* kc [[buffer(1)]],
                                     device const float* w [[buffer(2)]],
                                     device float* out [[buffer(3)]],
                                     constant IndexerParams& p [[buffer(4)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint2 tgp [[threadgroup_position_in_grid]]) {
    constexpr int D = 128, B = 32, NT = 128;
    constexpr int STRIDE = 40;   // B + 8 avoids threadgroup-memory bank conflicts
    const int M = int(p.q_len);
    const int N = int(p.kv_len);
    const int q_offset = N - M;
    const int c_col = int(tgp.x) * B;
    const int c_row = int(tgp.y) * B;
    if (c_row >= M || c_col >= N) return;

    // The whole tile is above the causal diagonal.
    if (c_col > q_offset + min(c_row + B - 1, M - 1)) {
        for (int i = int(tid); i < B * B; i += NT) {
            const int r = c_row + i / B;
            const int c = c_col + i % B;
            if (r < M && c < N) out[ulong(r) * ulong(N) + ulong(c)] = -INFINITY;
        }
        return;
    }

    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(lane) & 1) << 1);
    const int sm = 8 * int(sg / 2) + int(fm);
    const int sn = 8 * int(sg % 2) + int(fn);

    // Decode 32 keys once, transposed.
    threadgroup float kt[D * STRIDE];
    for (int c = int(tid); c < B * (D / 4); c += NT) {
        const int n = c >> 5;
        const int k4 = (c & 31) * 4;
        device const uint* kr = kc + ulong(min(c_col + n, N - 1)) * MF_FP8_INDEX_WORDS;
        const float4 kv = mf_fp8_decode4(kr[c & 31], mf_fp8_scale256(kr + 32));
        for (int i = 0; i < 4; ++i) kt[(k4 + i) * STRIDE + n] = kv[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    simdgroup_matrix<float, 8, 8> tiles[4];
    for (int h = 0; h < int(p.n_heads); ++h) {
        for (int kk = 0; kk < D / 8; ++kk) {
            simdgroup_matrix<float, 8, 8> a[2], b[2];
            for (int ti = 0; ti < 2; ++ti) {
                const int ar = min(c_row + sm + ti * 16, M - 1);
                device const float* ap = q + ulong(ar) * p.q_stride + uint(h * D + kk * 8 + int(fn));
                a[ti].thread_elements()[0] = ap[0];
                a[ti].thread_elements()[1] = ap[1];
            }
            const threadgroup float* brow = kt + (kk * 8 + int(fm)) * STRIDE;
            for (int tj = 0; tj < 2; ++tj) {
                b[tj].thread_elements()[0] = brow[sn + tj * 16];
                b[tj].thread_elements()[1] = brow[sn + tj * 16 + 1];
            }
            for (int ti = 0; ti < 2; ++ti) {
                for (int tj = 0; tj < 2; ++tj) {
                    if (kk == 0) simdgroup_multiply(tiles[ti * 2 + tj], a[ti], b[tj]);
                    else simdgroup_multiply_accumulate(tiles[ti * 2 + tj], a[ti], b[tj], tiles[ti * 2 + tj]);
                }
            }
        }
        for (int ti = 0; ti < 2; ++ti) {
            const int row = c_row + sm + ti * 16;
            const float wv = (row < M) ? (w[ulong(row) * p.w_stride + uint(h)] * p.w_scale) : 0.0f;
            for (int tj = 0; tj < 2; ++tj) {
                const int s = ti * 2 + tj;
                accum[s * 2] = fma(max(tiles[s].thread_elements()[0], 0.0f), wv, accum[s * 2]);
                accum[s * 2 + 1] = fma(max(tiles[s].thread_elements()[1], 0.0f), wv, accum[s * 2 + 1]);
            }
        }
    }

    for (int ti = 0; ti < 2; ++ti) {
        const int row = c_row + sm + ti * 16;
        if (row >= M) continue;
        const int q_pos = q_offset + row;
        const bool in_b = (p.tree_split > 0u) && (row >= int(p.tree_split));
        device float* orow = out + ulong(row) * ulong(N);
        for (int tj = 0; tj < 2; ++tj) {
            for (int e = 0; e < 2; ++e) {
                const int col = c_col + sn + tj * 16 + e;
                if (col >= N) continue;
                const bool ok = (col <= q_pos) && (!in_b || col <= q_offset || col >= q_offset + int(p.tree_split));
                orow[col] = ok ? accum[(ti * 2 + tj) * 2 + e] : -INFINITY;
            }
        }
    }
}

// ---- attention: same arithmetic as mqa_sparse_sdpa, mqa_sparse_sdpa_sg and mqa_sparse_sdpa_sg_splitk

// Any head count, head_dim 256. Grid: threadgroups (n_heads, q_len), threads 256.
kernel void fp8_mqa_sdpa(device const float* q [[buffer(0)]],
                         device const uint* cache [[buffer(1)]],
                         device const int* sel [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant SDPAParams& p [[buffer(4)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint2 tgp [[threadgroup_position_in_grid]]) {
    const uint h = tgp.x;
    const uint t = tgp.y;
    if (h >= p.n_heads || t >= p.q_len) return;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint g = lane >> 4;             // each lane holds 8 dims: lanes 0..15 are group 0
    const int q_pos = int(p.kv_len) - int(p.q_len) + int(t);
    device const float4* qr = (device const float4*)(q + ulong(t) * p.q_stride + h * 256u) + lane * 2u;
    const float4 q0 = qr[0], q1 = qr[1];
    float4 a0 = 0.0f, a1 = 0.0f;
    const uint n = (p.n_sel > 0u) ? p.n_sel : uint(q_pos + 1);
    float mrun = -INFINITY;
    float lrun = 0.0f;
    const int b0 = int(p.kv_len) - int(p.q_len);
    const bool in_b = (p.tree_split > 0u) && (t >= p.tree_split);
    for (uint j = sg; j < n; j += 8u) {
        const int key = (p.n_sel > 0u) ? sel[ulong(t) * p.n_sel + j] : int(j);
        if (key < 0 || key > q_pos) continue;
        if (in_b && key > b0 && key < b0 + int(p.tree_split)) continue;
        device const uint* r = cache + ulong(key) * MF_FP8_KV_WORDS;
        const float ks = mf_fp8_scale256(r + 128u + g);
        const float4 k0 = mf_fp8_decode4(r[lane * 2u], ks), k1 = mf_fp8_decode4(r[lane * 2u + 1u], ks);
        float d = 0.0f;
        for (uint i = 0; i < 4u; ++i) d = fma(q0[i], k0[i], d);
        for (uint i = 0; i < 4u; ++i) d = fma(q1[i], k1[i], d);
        d = simd_sum(d) * p.scale;
        const float mnew = max(mrun, d);
        const float corr = exp(mrun - mnew);
        const float pe = exp(d - mnew);
        lrun = lrun * corr + pe;
        const float vs = mf_fp8_scale256(r + 130u + g);
        a0 = fma(float4(pe), mf_fp8_decode4(r[64u + lane * 2u], vs), a0 * corr);
        a1 = fma(float4(pe), mf_fp8_decode4(r[64u + lane * 2u + 1u], vs), a1 * corr);
        mrun = mnew;
    }
    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float4 sh_acc[8][64];
    if (lane == 0u) {
        sh_m[sg] = mrun;
        sh_l[sg] = lrun;
    }
    sh_acc[sg][lane * 2u] = a0;
    sh_acc[sg][lane * 2u + 1u] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float M = -INFINITY;
    for (uint s = 0; s < 8u; ++s) M = max(M, sh_m[s]);
    float L = 0.0f;
    float o = 0.0f;
    if (M != -INFINITY) {
        for (uint s = 0; s < 8u; ++s) {
            if (sh_m[s] == -INFINITY) continue;
            const float f = exp(sh_m[s] - M);
            L = fma(sh_l[s], f, L);
            o = fma(sh_acc[s][tid >> 2][tid & 3u], f, o);
        }
    }
    out[ulong(t) * p.out_stride + h * 256u + tid] = (L > 0.0f) ? (o / L) : 0.0f;
}

// Shared by the two simdgroup kernels: attends one query row's keys [s_start, s_end) for 16 heads.
// 4 SIMD groups = 2 groups of 8 heads x 2 halves of the 256 dims; 16 cache rows at a time.
struct FP8MQARow {
    device const float* q;      // this query row
    device const uint* cache;
    device const int* sel;      // this row's selected keys; unused when !sparse
    bool sparse;
    int s_start, s_end;
    int kv_len, q_pos;
    int hide_lo, hide_hi;       // keys strictly between these belong to the other tree branch
    float scale2;               // scale * log2(e)

    int key(int s) const { return sparse ? sel[s] : s; }
};

constant int MF_FP8_BK = 16;
constant int MF_FP8_LDK = 24;    // K tile stride: BK + 8
constant int MF_FP8_LDV = 260;   // V tile stride: 256 + 4

inline void mf_fp8_mqa_run(thread const FP8MQARow& a, uint tid, int head_base,
                           threadgroup float* tile, threadgroup float* xchg,
                           thread simdgroup_matrix<float, 8, 8>* Of, thread float& m, thread float& l) {
    constexpr int BK = MF_FP8_BK, LDK = MF_FP8_LDK, LDV = MF_FP8_LDV;
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint sg_h = sg >> 1;
    const uint sg_d = sg & 1u;
    const int d_off = int(sg_d) * 128;
    const short qid = short(lane >> 2);
    const short fm = (qid & 4) + ((short(lane) >> 1) & 3);
    const short fn = ((qid & 2) << 1) + ((short(lane) & 1) << 1);

    simdgroup_matrix<float, 8, 8> Qf[16];
    device const float* q_row = a.q + (head_base + int(sg_h) * 8 + int(fm)) * 256 + d_off;
    for (int db = 0; db < 16; ++db) {
        Qf[db].thread_elements()[0] = q_row[db * 8 + int(fn)];
        Qf[db].thread_elements()[1] = q_row[db * 8 + int(fn) + 1];
        Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    m = -INFINITY;
    l = 0.0f;

    // Each thread decodes 16 codes of two rows: the row, its 16-code block, and that block's scale.
    const uint blk = tid & 15u;
    for (int s0 = a.s_start; s0 < a.s_end; s0 += BK) {
        // 1. K rows, transposed [256, LDK].
        device const uint* rows[2];
        for (int i = 0; i < 2; ++i) {
            const int r = int(tid >> 4) + i * 8;
            const int s = s0 + r;
            rows[i] = a.cache + ulong(clamp(s < a.s_end ? a.key(s) : 0, 0, a.kv_len - 1)) * MF_FP8_KV_WORDS;
            const float ks = mf_fp8_scale256(rows[i] + 128u + (blk >> 3));
            const uint4 w = *(device const uint4*)(rows[i] + blk * 4u);
            for (uint j = 0; j < 4u; ++j) {
                const float4 kv = mf_fp8_decode4(w[j], ks);
                threadgroup float* dst = tile + (blk * 16u + j * 4u) * uint(LDK) + uint(r);
                dst[0] = kv.x;
                dst[LDK] = kv.y;
                dst[2 * LDK] = kv.z;
                dst[3 * LDK] = kv.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Scores over this half of the dims, then exchanged with the other half.
        simdgroup_matrix<float, 8, 8> Sf[2];
        for (int kb = 0; kb < 2; ++kb) Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int db = 0; db < 16; ++db) {
            for (int kb = 0; kb < 2; ++kb) {
                simdgroup_matrix<float, 8, 8> Kt;
                simdgroup_load(Kt, tile + (d_off + db * 8) * LDK + kb * 8, LDK);
                simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
            }
        }
        threadgroup float* mine = xchg + (sg_h * 2u + sg_d) * 128u + lane * 4u;
        threadgroup const float* peer = xchg + (sg_h * 2u + 1u - sg_d) * 128u + lane * 4u;
        for (int kb = 0; kb < 2; ++kb) {
            mine[kb * 2] = Sf[kb].thread_elements()[0];
            mine[kb * 2 + 1] = Sf[kb].thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kb = 0; kb < 2; ++kb) {
            Sf[kb].thread_elements()[0] += peer[kb * 2];
            Sf[kb].thread_elements()[1] += peer[kb * 2 + 1];
        }

        // 3. V rows over the same memory [16, LDV], and the running softmax.
        for (int i = 0; i < 2; ++i) {
            const int r = int(tid >> 4) + i * 8;
            const float vs = mf_fp8_scale256(rows[i] + 130u + (blk >> 3));
            const uint4 w = *(device const uint4*)(rows[i] + 64u + blk * 4u);
            threadgroup float4* dst = (threadgroup float4*)(tile + r * LDV) + blk * 4u;
            for (uint j = 0; j < 4u; ++j) dst[j] = mf_fp8_decode4(w[j], vs);
        }
        float rmax = -INFINITY;
        for (int kb = 0; kb < 2; ++kb) {
            for (int e = 0; e < 2; ++e) {
                const int s = s0 + kb * 8 + int(fn) + e;
                const int key = (s < a.s_end) ? a.key(s) : -1;
                const bool ok = key >= 0 && key <= a.q_pos && key < a.kv_len && (key <= a.hide_lo || key >= a.hide_hi);
                const float sv = ok ? (Sf[kb].thread_elements()[e] * a.scale2) : -INFINITY;
                Sf[kb].thread_elements()[e] = sv;
                rmax = max(rmax, sv);
            }
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        const float m_new = max(m, rmax);
        const float factor = (m_new > -INFINITY && m > -INFINITY) ? fast::exp2(m - m_new) : (m_new > -INFINITY ? 0.0f : 1.0f);
        float rsum = 0.0f;
        simdgroup_matrix<float, 8, 8> Pf[2];
        for (int kb = 0; kb < 2; ++kb) {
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

        // 4. Weighted sum of the V rows.
        const bool need_rescale = simd_any(factor != 1.0f);
        for (int db = 0; db < 16; ++db) {
            if (need_rescale) {
                Of[db].thread_elements()[0] *= factor;
                Of[db].thread_elements()[1] *= factor;
            }
            for (int kb = 0; kb < 2; ++kb) {
                simdgroup_matrix<float, 8, 8> Vm;
                simdgroup_load(Vm, tile + kb * 8 * LDV + d_off + db * 8, LDV);
                simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void mf_fp8_mqa_store(device float* out, uint tid, thread const simdgroup_matrix<float, 8, 8>* Of, float l) {
    const uint lane = tid & 31u;
    const int fn = int((((lane >> 2) & 2u) << 1) + ((lane & 1u) << 1));
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int db = 0; db < 16; ++db) {
        out[db * 8 + fn] = Of[db].thread_elements()[0] * inv;
        out[db * 8 + fn + 1] = Of[db].thread_elements()[1] * inv;
    }
}

template <typename P>
inline FP8MQARow mf_fp8_mqa_row(device const float* q, device const uint* cache, device const int* sel,
                                constant P& p, int tq) {
    const int b0 = int(p.kv_len) - int(p.q_len);
    const bool in_b = (p.tree_split > 0u) && (tq >= int(p.tree_split));
    FP8MQARow a;
    a.q = q + ulong(tq) * p.q_stride;
    a.cache = cache;
    a.sparse = p.n_sel > 0u;
    a.sel = sel + (a.sparse ? ulong(tq) * p.n_sel : 0ul);
    a.kv_len = int(p.kv_len);
    a.q_pos = b0 + tq;
    a.s_start = 0;
    a.s_end = a.sparse ? int(p.n_sel) : (a.q_pos + 1);
    a.hide_lo = in_b ? b0 : a.kv_len;
    a.hide_hi = in_b ? b0 + int(p.tree_split) : a.kv_len;
    a.scale2 = p.scale * 1.4426950408889634f;
    return a;
}

// Head of the output fragment row held by this thread.
inline int mf_fp8_mqa_head(uint tid, int head_base) {
    const uint lane = tid & 31u;
    return head_base + int(tid >> 6) * 8 + int(((lane >> 2) & 4u) + ((lane >> 1) & 3u));
}

// Grid: threadgroups (q_len, n_heads / 16), threads 128.
kernel void fp8_mqa_sdpa_sg(device const float* q [[buffer(0)]],
                            device const uint* cache [[buffer(1)]],
                            device const int* sel [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant SDPAParams& p [[buffer(4)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 tgp [[threadgroup_position_in_grid]]) {
    threadgroup float tile[256 * MF_FP8_LDK];   // 24 KB
    threadgroup float xchg[4 * 128];
    const int tq = int(tgp.x);
    const int head_base = int(tgp.y) * 16;
    if (tq >= int(p.q_len) || head_base >= int(p.n_heads)) return;
    const FP8MQARow a = mf_fp8_mqa_row(q, cache, sel, p, tq);
    simdgroup_matrix<float, 8, 8> Of[16];
    float m, l;
    mf_fp8_mqa_run(a, tid, head_base, tile, xchg, Of, m, l);
    const int h = mf_fp8_mqa_head(tid, head_base);
    mf_fp8_mqa_store(out + ulong(tq) * p.out_stride + h * 256 + int((tid >> 5) & 1u) * 128, tid, Of, l);
}

// Splits one row's keys over several threadgroups; `mqa_sdpa_splitk_reduce` merges the parts.
// Grid: threadgroups (q_len, n_heads / 16, n_splits), threads 128.
kernel void fp8_mqa_sdpa_sg_splitk(device const float* q [[buffer(0)]],
                                   device const uint* cache [[buffer(1)]],
                                   device const int* sel [[buffer(2)]],
                                   device float* part_o [[buffer(3)]],
                                   device float* part_m [[buffer(4)]],
                                   device float* part_l [[buffer(5)]],
                                   constant SDPASplitParams& p [[buffer(6)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint3 tgp [[threadgroup_position_in_grid]]) {
    threadgroup float tile[256 * MF_FP8_LDK];
    threadgroup float xchg[4 * 128];
    const int tq = int(tgp.x);
    const int head_base = int(tgp.y) * 16;
    const int split = int(tgp.z);
    const int n_splits = int(p.n_splits);
    if (tq >= int(p.q_len) || head_base >= int(p.n_heads) || split >= n_splits) return;
    FP8MQARow a = mf_fp8_mqa_row(q, cache, sel, p, tq);
    const int n_total = a.s_end;
    const int chunk = ((n_total + n_splits - 1) / n_splits + MF_FP8_BK - 1) / MF_FP8_BK * MF_FP8_BK;
    a.s_start = split * chunk;
    a.s_end = min(n_total, a.s_start + chunk);
    simdgroup_matrix<float, 8, 8> Of[16];
    float m, l;
    mf_fp8_mqa_run(a, tid, head_base, tile, xchg, Of, m, l);
    const ulong slot = (ulong(tq) * p.n_heads + ulong(mf_fp8_mqa_head(tid, head_base))) * ulong(n_splits) + ulong(split);
    mf_fp8_mqa_store(part_o + slot * 256u + ((tid >> 5) & 1u) * 128u, tid, Of, l);
    const uint lane = tid & 31u;
    if (((tid >> 5) & 1u) == 0u && (((lane >> 2) & 2u) << 1) + ((lane & 1u) << 1) == 0u) {
        part_m[slot] = m;
        part_l[slot] = l;
    }
}
