// VoxtralShaders.metal: kernels that Voxtral's audio encoder and text decoder need on top of MistralShaders.metal.
// Activations are FP32. The attention cache is FP16, laid out [kv_heads, capacity, head_dim], and wraps around.
#include <metal_stdlib>
using namespace metal;

struct VoxUnfoldParams { uint rows, channels, stride; };

// Rows of a kernel-3 convolution as plain matrix rows: out[r, c * 3 + k] = in[r * stride + k, c].
// `in` starts with the 3 - stride rows of context that come before the first new row.
kernel void vox_unfold3(device const float* in [[buffer(0)]],
                        device float* out [[buffer(1)]],
                        constant VoxUnfoldParams& p [[buffer(2)]],
                        uint3 g [[thread_position_in_grid]]) {
    out[(g.z * p.channels + g.y) * 3u + g.x] = in[(g.z * p.stride + g.x) * p.channels + g.y];
}

struct VoxRowParams { uint rows, dim; };

kernel void vox_add_bias(device float* x [[buffer(0)]],
                         device const float* bias [[buffer(1)]],
                         constant VoxRowParams& p [[buffer(2)]],
                         uint2 g [[thread_position_in_grid]]) {
    x[g.y * p.dim + g.x] += bias[g.x];
}

// x *= 1 + scale, the delay conditioning of the decoder's feed-forward input.
kernel void vox_scale_rows(device float* x [[buffer(0)]],
                           device const float* scale [[buffer(1)]],
                           constant VoxRowParams& p [[buffer(2)]],
                           uint2 g [[thread_position_in_grid]]) {
    x[g.y * p.dim + g.x] *= 1.0f + scale[g.x];
}

struct VoxHeadParams { uint heads, head_dim; };

// Rotary embedding on neighbouring pairs (Mistral's own weight order). table: [rows, head_dim / 2] (cos, sin).
kernel void vox_rope(device float2* x [[buffer(0)]],
                     device const float2* table [[buffer(1)]],
                     constant VoxHeadParams& p [[buffer(2)]],
                     uint3 g [[thread_position_in_grid]]) {   // (pair, head, row)
    const uint half_dim = p.head_dim / 2u;
    const uint i = (g.z * p.heads + g.y) * half_dim + g.x;
    const float2 v = x[i], t = table[g.z * half_dim + g.x];
    x[i] = float2(v.x * t.x - v.y * t.y, v.x * t.y + v.y * t.x);
}

struct VoxAttentionParams { uint heads, kv_heads, head_dim, capacity, base, window; float scale; };

kernel void vox_cache_store(device const float* src [[buffer(0)]],
                            device half* cache [[buffer(1)]],
                            constant VoxAttentionParams& p [[buffer(2)]],
                            uint3 g [[thread_position_in_grid]]) {   // (dim, kv head, row)
    const uint slot = (p.base + g.z) % p.capacity;
    cache[(ulong(g.y) * p.capacity + slot) * p.head_dim + g.x] = half(src[(g.z * p.kv_heads + g.y) * p.head_dim + g.x]);
}

// Causal attention over the last `window` positions, including the row itself. One threadgroup per head and row.
// Each SIMD group takes every n-th key with a running softmax, and the groups are merged at the end.
kernel void vox_attention(device const float* q [[buffer(0)]],
                          device const half* k [[buffer(1)]],
                          device const half* v [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant VoxAttentionParams& p [[buffer(4)]],
                          uint2 tg [[threadgroup_position_in_grid]],   // (head, row)
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint n_sg [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint MAX_SG = 16u;
    threadgroup float t_max[MAX_SG];
    threadgroup float t_sum[MAX_SG];
    threadgroup float t_out[MAX_SG * 128u];

    const uint per = p.head_dim >> 5;   // values per lane: 2 (encoder) or 4 (decoder)
    const uint at = lane * per;
    const uint q0 = (tg.y * p.heads + tg.x) * p.head_dim + at;
    const ulong head = ulong(tg.x / (p.heads / p.kv_heads)) * p.capacity;
    const uint pos = p.base + tg.y;
    const uint first = pos + 1u > p.window ? pos + 1u - p.window : 0u;

    float ql[4] = {0, 0, 0, 0}, acc[4] = {0, 0, 0, 0};
    for (uint j = 0; j < per; ++j) ql[j] = q[q0 + j] * p.scale;
    float m = -1e30f, sum = 0.0f;
    uint slot = (first + sg) % p.capacity;
    for (uint i = first + sg; i <= pos; i += n_sg) {
        const ulong at_key = (head + slot) * p.head_dim + at;
        float s = 0.0f;
        for (uint j = 0; j < per; ++j) s = fma(ql[j], float(k[at_key + j]), s);
        s = simd_sum(s);
        const float nm = max(m, s);
        const float decay = exp(m - nm), e = exp(s - nm);
        m = nm;
        sum = sum * decay + e;
        for (uint j = 0; j < per; ++j) acc[j] = acc[j] * decay + e * float(v[at_key + j]);
        slot += n_sg;
        if (slot >= p.capacity) slot -= p.capacity;
    }
    if (lane == 0u) { t_max[sg] = m; t_sum[sg] = sum; }
    for (uint j = 0; j < per; ++j) t_out[sg * p.head_dim + at + j] = acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;

    float top = t_max[0];
    for (uint g = 1; g < n_sg; ++g) top = max(top, t_max[g]);
    float total = 0.0f, r[4] = {0, 0, 0, 0};
    for (uint g = 0; g < n_sg; ++g) {
        if (t_sum[g] == 0.0f) continue;   // fewer keys than SIMD groups
        const float w = exp(t_max[g] - top);
        total += t_sum[g] * w;
        for (uint j = 0; j < per; ++j) r[j] += t_out[g * p.head_dim + at + j] * w;
    }
    for (uint j = 0; j < per; ++j) out[q0 + j] = r[j] / total;
}
