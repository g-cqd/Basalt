/// **Compiled Metal MoE (`gather_mm` + `moe_route_topk` + `moe_combine`)** — executes sparse
/// Mixture-of-Experts routing, stacked-expert gather projections (`[K, N, E]`), and weighted
/// reduction directly inside one compiled Metal command buffer with zero CPU round-trips.
///
/// Supports FP32, FP16, Q4_0, Q8_0, Q4_K, Q5_K, and Q6_K stacked expert weights for Qwen3-MoE,
/// Qwen3.5/3.8-MoE, Mixtral, DeepSeek-MoE, and Gemma 4 MoE (`per_expert_scale`).
#include <metal_stdlib>
#include "QuantisedDecoders.h"
using namespace metal;

struct GatherMMParams {
    uint tokens;
    uint topK;
    uint outRows;       // N (per expert)
    uint innerCols;     // K
    ulong expertStride; // bytes between consecutive experts in `weights`
    ulong rowStride;    // bytes between consecutive output rows inside one expert
    uint inputStride;   // 1 if input is [K, tokens] (gate/up), or topK if [K, tokens * topK] (down)
    uint weightOffset;  // in-page byte offset into mapped `weights` buffer
    uint routeStride;   // stride (in uint/float elements) per token in `expertIndices` (topK standalone, 2*topK in compiled graph)
};

struct MoERouterParams {
    uint expertCount;
    uint topK;
    uint tokens;
    uint hasScale;
};

struct MoECombineParams {
    uint hidden;
    uint topK;
    uint tokens;
};

inline half loadHalfLE(device const uchar *p) {
    return as_type<half>((ushort)((ushort)p[0] | ((ushort)p[1] << 8)));
}

inline uint loadRouteExpert(device const uint *route, uint pairIdx, uint topK, uint routeStride) {
    const uint tok = pairIdx / topK;
    const uint slot = pairIdx - tok * topK;
    return route[(ulong)tok * routeStride + slot];
}

// MARK: - Top-K Softmax Router (`moe_route_topk`)

/// Computes single-precision softmax over all `expertCount` logits per token, selects `topK`
/// highest-probability experts (lowest index breaks ties, matching `QwenMoERouting`), renormalizes
/// their weights to sum to 1 (multiplying by optional `perExpertScale`), and writes into `route`:
/// `[tok * 2 * topK + 0 ..< topK]` = expert IDs as `uint`, `[tok * 2 * topK + topK ..< 2*topK]` = weights as `float`.
/// `grid = (tokens, 1, 1)`, `tg = (32, 1, 1)`.
kernel void moe_route_topk(
    device const float *logits [[buffer(0)]],
    device const float *perExpertScale [[buffer(1)]],
    device uint *routeOut [[buffer(2)]],
    constant MoERouterParams &p [[buffer(3)]],
    uint tok [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (tok >= p.tokens || lane != 0u) { return; }

    device const float *row = logits + (ulong)tok * p.expertCount;
    device uint *outIds = routeOut + (ulong)tok * (2u * p.topK);
    device float *outWeights = (device float *)(outIds + p.topK);

    float maxVal = -INFINITY;
    for (uint e = 0u; e < p.expertCount; ++e) {
        maxVal = max(maxVal, row[e]);
    }
    float sumExp = 0.0f;
    for (uint e = 0u; e < p.expertCount; ++e) {
        sumExp += exp(row[e] - maxVal);
    }
    const float invSum = sumExp > 0.0f ? (1.0f / sumExp) : 0.0f;

    // Selection of topK experts (small K <= 16, exact lowest-index tie break)
    uint chosenIds[16];
    float chosenProbs[16];
    const uint k = min(p.topK, 16u);
    for (uint s = 0u; s < k; ++s) {
        float bestProb = -1.0f;
        uint bestIdx = 0u;
        for (uint e = 0u; e < p.expertCount; ++e) {
            bool used = false;
            for (uint prev = 0u; prev < s; ++prev) {
                if (chosenIds[prev] == e) { used = true; break; }
            }
            if (used) { continue; }
            const float prob = exp(row[e] - maxVal) * invSum;
            if (prob > bestProb) {
                bestProb = prob;
                bestIdx = e;
            }
        }
        chosenIds[s] = bestIdx;
        chosenProbs[s] = bestProb;
    }

    float selSum = 0.0f;
    for (uint s = 0u; s < k; ++s) { selSum += chosenProbs[s]; }
    const float invSel = selSum > 0.0f ? (1.0f / selSum) : 0.0f;

    for (uint s = 0u; s < k; ++s) {
        const uint eid = chosenIds[s];
        const float sc = p.hasScale != 0u ? perExpertScale[eid] : 1.0f;
        outIds[s] = eid;
        outWeights[s] = chosenProbs[s] * invSel * sc;
    }
}

// MARK: - Weighted Expert Reduction (`moe_combine`)

/// Reduces `output[tok, d] = sum_{s=0..<topK} routeWeight[tok, s] * expertOut[tok * topK + s, d]`.
/// `grid = ((hidden + 255) / 256, tokens, 1)`, `tg = (256, 1, 1)`.
kernel void moe_combine(
    device const float *expertOut [[buffer(0)]],
    device const uint *route [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant MoECombineParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint tok = gid.y;
    if (d >= p.hidden || tok >= p.tokens) { return; }

    device const float *weights = (device const float *)(route + (ulong)tok * (2u * p.topK) + p.topK);
    float acc = 0.0f;
    for (uint s = 0u; s < p.topK; ++s) {
        const ulong pairIdx = (ulong)tok * p.topK + s;
        acc = fma(weights[s], expertOut[pairIdx * p.hidden + d], acc);
    }
    output[(ulong)tok * p.hidden + d] = acc;
}

// MARK: - Stacked-Expert Gather Matrix Multiply (`gather_mm_*`)

/// FP32 stacked expert gather GEMV/batched-GEMV: `grid = ((outRows + 3)/4, tokens * topK, 1)`, `tg = (128, 1, 1)`.
kernel void gather_mm_f32(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device const uint *expertIndices [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant GatherMMParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x * 4u + sg;
    const uint pairIdx = tg.y;
    if (row >= p.outRows || pairIdx >= p.tokens * p.topK) { return; }

    const uint expert = loadRouteExpert(expertIndices, pairIdx, p.topK, p.routeStride);
    const uint inRow = p.inputStride == 1u ? (pairIdx / p.topK) : pairIdx;
    device const float *x = input + (ulong)inRow * p.innerCols;
    device const float *w = (device const float *)(weights + p.weightOffset
                                                   + (ulong)expert * p.expertStride
                                                   + (ulong)row * p.rowStride);
    float total = 0.0f;
    const uint vecs = p.innerCols / 4u;
    for (uint v = lane; v < vecs; v += 32u) {
        const float4 wv = *(device const float4 *)(w + v * 4u);
        const float4 xv = *(device const float4 *)(x + v * 4u);
        total = fma(wv.x, xv.x, total);
        total = fma(wv.y, xv.y, total);
        total = fma(wv.z, xv.z, total);
        total = fma(wv.w, xv.w, total);
    }
    for (uint c = vecs * 4u + lane; c < p.innerCols; c += 32u) {
        total = fma(w[c], x[c], total);
    }
    total = simd_sum(total);
    if (lane == 0u) { output[(ulong)pairIdx * p.outRows + row] = total; }
}

/// FP16 stacked expert gather GEMV/batched-GEMV: `grid = ((outRows + 3)/4, tokens * topK, 1)`, `tg = (128, 1, 1)`.
kernel void gather_mm_f16(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device const uint *expertIndices [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant GatherMMParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x * 4u + sg;
    const uint pairIdx = tg.y;
    if (row >= p.outRows || pairIdx >= p.tokens * p.topK) { return; }

    const uint expert = loadRouteExpert(expertIndices, pairIdx, p.topK, p.routeStride);
    const uint inRow = p.inputStride == 1u ? (pairIdx / p.topK) : pairIdx;
    device const float *x = input + (ulong)inRow * p.innerCols;
    device const half *w = (device const half *)(weights + p.weightOffset
                                                 + (ulong)expert * p.expertStride
                                                 + (ulong)row * p.rowStride);

    float total = 0.0f;
    const uint vecs = p.innerCols / 4u;
    for (uint v = lane; v < vecs; v += 32u) {
        const half4 wv = *(device const half4 *)(w + v * 4u);
        const float4 xv = *(device const float4 *)(x + v * 4u);
        total = fma(float(wv.x), xv.x, total);
        total = fma(float(wv.y), xv.y, total);
        total = fma(float(wv.z), xv.z, total);
        total = fma(float(wv.w), xv.w, total);
    }
    for (uint c = vecs * 4u + lane; c < p.innerCols; c += 32u) {
        total = fma(float(w[c]), x[c], total);
    }
    total = simd_sum(total);
    if (lane == 0u) { output[(ulong)pairIdx * p.outRows + row] = total; }
}

/// Q4_0 stacked expert gather GEMV/batched-GEMV: `grid = ((outRows + 3)/4, tokens * topK, 1)`, `tg = (128, 1, 1)`.
kernel void gather_mm_q4_0(
    device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device const uint *expertIndices [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant GatherMMParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = tg.x * 4u + sg;
    const uint pairIdx = tg.y;
    if (row >= p.outRows || pairIdx >= p.tokens * p.topK) { return; }

    const uint expert = loadRouteExpert(expertIndices, pairIdx, p.topK, p.routeStride);
    const uint inRow = p.inputStride == 1u ? (pairIdx / p.topK) : pairIdx;
    device const float *x = input + (ulong)inRow * p.innerCols;
    device const uchar *rowPtr = weights + p.weightOffset
        + (ulong)expert * p.expertStride + (ulong)row * p.rowStride;

    const uint blocks = p.innerCols / 32u;
    float total = 0.0f;
    for (uint blk = lane; blk < blocks; blk += 32u) {
        device const uchar *b = rowPtr + (ulong)blk * 18ul;
        const float d = float(loadHalfLE(b));
        device const uchar *qs = b + 2u;
        device const float *xb = x + blk * 32u;
        float acc = 0.0f;
        for (uint i = 0u; i < 16u; ++i) {
            const uchar byte = qs[i];
            acc = fma(float(int(byte & 0x0Fu) - 8), xb[i], acc);
            acc = fma(float(int(byte >> 4u) - 8), xb[i + 16u], acc);
        }
        total = fma(acc, d, total);
    }
    total = simd_sum(total);
    if (lane == 0u) { output[(ulong)pairIdx * p.outRows + row] = total; }
}

/// Generic quantised stacked-expert gather macro using `QuantisedDecoders.h`'s `DotSink` decoders.
#define DEFINE_GATHER_MM_QUANT(NAME, DECODER, UNITS_PER_COL_DIV)                                  \
kernel void NAME(                                                                                  \
    device const uchar *weights [[buffer(0)]],                                                     \
    device const float *input [[buffer(1)]],                                                       \
    device const uint *expertIndices [[buffer(2)]],                                                \
    device float *output [[buffer(3)]],                                                            \
    constant GatherMMParams &p [[buffer(4)]],                                                      \
    uint2 tg [[threadgroup_position_in_grid]],                                                     \
    uint sg [[simdgroup_index_in_threadgroup]],                                                    \
    uint lane [[thread_index_in_simdgroup]]) {                                                     \
    const uint row = tg.x * 4u + sg;                                                               \
    const uint pairIdx = tg.y;                                                                     \
    if (row >= p.outRows || pairIdx >= p.tokens * p.topK) { return; }                              \
    const uint expert = loadRouteExpert(expertIndices, pairIdx, p.topK, p.routeStride);            \
    const uint inRow = p.inputStride == 1u ? (pairIdx / p.topK) : pairIdx;                         \
    device const float *x = input + (ulong)inRow * p.innerCols;                                    \
    device const uchar *rowPtr = weights + p.weightOffset                                          \
        + (ulong)expert * p.expertStride + (ulong)row * p.rowStride;                               \
    const uint units = p.innerCols / (UNITS_PER_COL_DIV);                                          \
    DotSink sink = { x, 0.0f };                                                                    \
    for (uint u = lane; u < units; u += 32u) {                                                     \
        DECODER(rowPtr, u, sink);                                                                  \
    }                                                                                              \
    const float total = simd_sum(sink.total);                                                      \
    if (lane == 0u) { output[(ulong)pairIdx * p.outRows + row] = total; }                          \
}

DEFINE_GATHER_MM_QUANT(gather_mm_q8_0, decodeQ8_0, 4u)
DEFINE_GATHER_MM_QUANT(gather_mm_q4_K, decodeQ4_K, 8u)
DEFINE_GATHER_MM_QUANT(gather_mm_q5_K, decodeQ5_K, 8u)
DEFINE_GATHER_MM_QUANT(gather_mm_q6_K, decodeQ6_K, 4u)
