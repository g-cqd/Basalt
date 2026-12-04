/// **Compiled Metal MoE (`gather_mm`)** — executes sparse Mixture-of-Experts projections directly on
/// Apple GPU over 3D stacked expert tensors (`[K, N, E]`), eliminating per-expert CPU host loops and
/// per-expert dispatch overhead for Qwen3-MoE, Qwen3.5-MoE, Mixtral, DeepSeek-MoE, and Gemma 4 MoE.
///
/// For each `(token, activeExpertIdx)` pair selected by Top-K routing:
/// - `gather_mm_f16` / `gather_mm_q4_0` reads `expertId = expertIndices[token * topK + slot]` directly
///   from a GPU buffer and multiplies `input[token]` against expert slab `weights[expertId]` in one
///   batched GPU kernel launch!
#include <metal_stdlib>
using namespace metal;

struct GatherMMParams {
    uint tokens;
    uint topK;
    uint outRows;       // N (per expert)
    uint innerCols;     // K
    ulong expertStride; // bytes between consecutive experts in `weights`
    ulong rowStride;    // bytes between consecutive output rows inside one expert
    uint inputStride;   // 1 if input is [tokens, K] (gate/up), or topK if [tokens * topK, K] (down)
};

inline half loadHalfLE(device const uchar *p) {
    return as_type<half>((ushort)((ushort)p[0] | ((ushort)p[1] << 8)));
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

    const uint expert = expertIndices[pairIdx];
    const uint inRow = p.inputStride == 1u ? (pairIdx / p.topK) : pairIdx;
    device const float *x = input + (ulong)inRow * p.innerCols;
    device const half *w = (device const half *)(weights + (ulong)expert * p.expertStride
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
    if (lane == 0u) {
        output[(ulong)pairIdx * p.outRows + row] = total;
    }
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

    const uint expert = expertIndices[pairIdx];
    const uint inRow = p.inputStride == 1u ? (pairIdx / p.topK) : pairIdx;
    device const float *x = input + (ulong)inRow * p.innerCols;
    device const uchar *rowPtr = weights + (ulong)expert * p.expertStride + (ulong)row * p.rowStride;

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
    if (lane == 0u) {
        output[(ulong)pairIdx * p.outRows + row] = total;
    }
}
