// Metal GPU kernels for DFlash2 parallel block-diffusion speculative decoding:
// - `dflash2_dyn_conv`: exact 2-tap dynamic grouped depthwise conv (pre- and post-sublayer)
// - `dflash2_add_bias`, `dflash2_scale`, `dflash2_logit_post`
// - `dflash2_topk_rows`: parallel GPU Top-K extraction per block row (transfers 896 B instead of 4.65 MB!)
// - `dflash2_gemv_multi_bf16`, `dflash2_gemv_multi_f32`: single-sweep multi-position (M <= 8) projections
//   for BF16 and F32 DFlash2 checkpoints, complementing `SkinnyGEMV.metal` (Q4_K, Q6_K, Q8_0, F16).
#include <metal_stdlib>
using namespace metal;

struct DFlash2ConvParams {
    uint dim;
    uint tokens;
    uint kernelSize;
    uint groupSize;
    uint side;
};

kernel void dflash2_dyn_conv(
    device const float *hidden [[buffer(0)]],
    device const float *dynamicW [[buffer(1)]],
    device const float *baseW [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant DFlash2ConvParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.dim * p.tokens;
    if (gid >= total) { return; }
    const uint t = gid / p.dim;
    const uint c = gid % p.dim;
    const uint nGroups = p.dim / p.groupSize;
    const uint g = c / p.groupSize;
    const uint nTaps = min(p.kernelSize, p.tokens);
    const uint dynTok = t * (2u * p.kernelSize * nGroups) + p.side * p.kernelSize * nGroups;
    const uint baseSide = p.side * p.kernelSize * p.dim;

    float acc = 0.0f;
    for (uint tap = 0u; tap < nTaps; ++tap) {
        if (t >= tap) {
            float w = baseW[baseSide + tap * p.dim + c] + dynamicW[dynTok + tap * nGroups + g];
            acc = fma(w, hidden[(t - tap) * p.dim + c], acc);
        }
    }
    out[gid] = acc;
}

struct DFlash2BiasParams {
    uint cols;
    uint count;
};

kernel void dflash2_add_bias(
    device float *data [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant DFlash2BiasParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    data[gid] += bias[gid % p.cols];
}

struct DFlash2ScaleParams {
    uint count;
    float scale;
    float softcap;
};

kernel void dflash2_post_scale(
    device float *data [[buffer(0)]],
    constant DFlash2ScaleParams &p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) { return; }
    float v = data[gid];
    if (p.scale != 0.0f) { v *= p.scale; }
    if (p.softcap > 0.0f) { v = p.softcap * tanh(v / p.softcap); }
    data[gid] = v;
}

struct DFlash2TopKParams {
    uint vocab;
    uint rows;
    uint topK;
};

// One 256-thread (8 SIMD-group) threadgroup per row: extracts exact top-K (K <= 32) `(token, logit)`
// pairs from `[vocab, rows]` logits in one memory sweep using iterative argmax over cached thread locals.
kernel void dflash2_topk_rows(
    device const float *logits [[buffer(0)]],
    device uint *outIndices [[buffer(1)]],
    device float *outValues [[buffer(2)]],
    constant DFlash2TopKParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.rows) { return; }
    const uint K = min(p.topK, 32u);
    device const float *src = logits + (ulong)row * p.vocab;

    // Fast zero-spill path for greedy argmax (`K == 1`): 2 scalar registers per thread, 0 thread-local spills!
    if (K == 1u) {
        float bestVal = -INFINITY;
        uint bestIdx = 0u;
        for (uint v = tid; v < p.vocab; v += 256u) {
            float val = src[v];
            if (val > bestVal || (val == bestVal && v < bestIdx)) {
                bestVal = val;
                bestIdx = v;
            }
        }
        threadgroup float tgVal[256];
        threadgroup uint tgIdx[256];
        tgVal[tid] = bestVal;
        tgIdx[tid] = bestIdx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float a = tgVal[tid], b = tgVal[tid + stride];
                uint ia = tgIdx[tid], ib = tgIdx[tid + stride];
                if (b > a || (b == a && ib < ia)) {
                    tgVal[tid] = b;
                    tgIdx[tid] = ib;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            outIndices[row] = tgIdx[0];
            outValues[row] = tgVal[0];
        }
        return;
    }

    // Each of the 256 threads keeps its own sorted top-K (small K=16 fits cleanly in registers).
    float localVal[32];
    uint localIdx[32];
    for (uint i = 0u; i < K; ++i) {
        localVal[i] = -INFINITY;
        localIdx[i] = 0u;
    }
    float thresh = -INFINITY;
    for (uint v = tid; v < p.vocab; v += 256u) {
        float val = src[v];
        if (val > thresh) {
            uint pos = K - 1u;
            while (pos > 0u && (val > localVal[pos - 1u] || (val == localVal[pos - 1u] && v < localIdx[pos - 1u]))) {
                localVal[pos] = localVal[pos - 1u];
                localIdx[pos] = localIdx[pos - 1u];
                pos -= 1u;
            }
            localVal[pos] = val;
            localIdx[pos] = v;
            thresh = localVal[K - 1u];
        }
    }

    // Merge 256 per-thread top-K lists in threadgroup memory via K rounds of parallel max-reduction.
    threadgroup float tgVal[256];
    threadgroup uint tgIdx[256];
    uint cursor = 0u;
    for (uint step = 0u; step < K; ++step) {
        tgVal[tid] = (cursor < K) ? localVal[cursor] : -INFINITY;
        tgIdx[tid] = (cursor < K) ? localIdx[cursor] : 0xFFFFFFFFu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float a = tgVal[tid], b = tgVal[tid + stride];
                uint ia = tgIdx[tid], ib = tgIdx[tid + stride];
                if (b > a || (b == a && ib < ia)) {
                    tgVal[tid] = b;
                    tgIdx[tid] = ib;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint winner = tgIdx[0];
        if (tid == 0u) {
            outIndices[row * K + step] = winner;
            outValues[row * K + step] = tgVal[0];
        }
        if (cursor < K && localIdx[cursor] == winner) {
            cursor += 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Single-sweep multi-position (batch in [1..8]) projection for BF16 & F32 weights.
// Uses identical `SkinnyGEMVParams` layout: (columns, rowCount, rowStride, weightOffset, batch).
struct DFlash2MultiGEMVParams {
    uint columns;
    uint rowCount;
    uint rowStride;
    uint weightOffset;
    uint batch;
};

kernel void dflash2_gemv_multi_bf16(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DFlash2MultiGEMVParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.rowCount) { return; }
    device const ushort *wRow = (device const ushort *)(weights + p.weightOffset + (ulong)row * p.rowStride);
    const uint B = min(p.batch, 8u);
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (uint k = tid; k < p.columns; k += 128u) {
        float w = as_type<float>(uint(wRow[k]) << 16);
        for (uint b = 0u; b < B; ++b) {
            acc[b] = fma(w, input[(ulong)b * p.columns + k], acc[b]);
        }
    }
    threadgroup float reduce[4 * 8];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    for (uint b = 0u; b < B; ++b) {
        float s = simd_sum(acc[b]);
        if (lane == 0u) { reduce[sg * 8u + b] = s; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < B) {
        float tot = reduce[tid] + reduce[8u + tid] + reduce[16u + tid] + reduce[24u + tid];
        output[(ulong)tid * p.rowCount + row] = tot;
    }
}

kernel void dflash2_gemv_multi_f32(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DFlash2MultiGEMVParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (row >= p.rowCount) { return; }
    device const float *wRow = (device const float *)(weights + p.weightOffset + (ulong)row * p.rowStride);
    const uint B = min(p.batch, 8u);
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (uint k = tid; k < p.columns; k += 128u) {
        float w = wRow[k];
        for (uint b = 0u; b < B; ++b) {
            acc[b] = fma(w, input[(ulong)b * p.columns + k], acc[b]);
        }
    }
    threadgroup float reduce[4 * 8];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    for (uint b = 0u; b < B; ++b) {
        float s = simd_sum(acc[b]);
        if (lane == 0u) { reduce[sg * 8u + b] = s; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < B) {
        float tot = reduce[tid] + reduce[8u + tid] + reduce[16u + tid] + reduce[24u + tid];
        output[(ulong)tid * p.rowCount + row] = tot;
    }
}
