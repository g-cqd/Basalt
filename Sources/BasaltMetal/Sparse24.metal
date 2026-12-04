// 2:4 Structured Sparse GEMV (`metalSPARSE`, arXiv:2611.14545, Oct 2026).
//
// `sparse24_gemv_f16`: streams 2 non-zero FP16 values + 4-bit position nibble per 4-element group
// (4.5 B vs 8 B FP16 -> 1.78x effective DRAM bandwidth!), expanding indices in registers via shift-mask.
// Vectorized uint4/half4 loads (4 bytes metadata = 8 groups = 16 halfs = 4x half4 per iteration)
// saturate Apple Silicon's 128-bit coalesced load pipes.
#include <metal_stdlib>
using namespace metal;

struct Sparse24Params {
    uint rowCount;
    uint columns;         // logical K (multiple of 4)
    uint groupsPerRow;    // columns / 4
    uint metaBytesPerRow; // (groupsPerRow + 1) / 2
};

kernel void sparse24_gemv_f16(
    device const half *values [[buffer(0)]],
    device const uchar *metadata [[buffer(1)]],
    device const float *x [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant Sparse24Params &p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 4u + sg;
    if (row >= p.rowCount) { return; }

    device const half2 *rowVals =
        (device const half2 *)(values + (ulong)row * (ulong)(p.groupsPerRow * 2u));
    device const uchar *rowMeta = metadata + (ulong)row * (ulong)p.metaBytesPerRow;

    float acc = 0.0f;
    // Fast coalesced path: 4 metadata bytes (8 groups = 32 logical K = 16 halfs = 4x half4) per lane!
    const uint quads = p.groupsPerRow / 8u;
    for (uint q = lane; q < quads; q += 32u) {
        const uint mOff = q * 4u;
        const uchar4 mb = uchar4(rowMeta[mOff], rowMeta[mOff + 1u], rowMeta[mOff + 2u], rowMeta[mOff + 3u]);
        const uint g0 = q * 8u;
        const half4 v01 = *(device const half4 *)(rowVals + g0);
        const half4 v23 = *(device const half4 *)(rowVals + g0 + 2u);
        const half4 v45 = *(device const half4 *)(rowVals + g0 + 4u);
        const half4 v67 = *(device const half4 *)(rowVals + g0 + 6u);
        const uint x0 = g0 * 4u;

        acc = fma(float(v01.x), x[x0 + (mb.x & 3u)], acc);
        acc = fma(float(v01.y), x[x0 + ((mb.x >> 2u) & 3u)], acc);
        acc = fma(float(v01.z), x[x0 + 4u + ((mb.x >> 4u) & 3u)], acc);
        acc = fma(float(v01.w), x[x0 + 4u + (mb.x >> 6u)], acc);

        acc = fma(float(v23.x), x[x0 + 8u + (mb.y & 3u)], acc);
        acc = fma(float(v23.y), x[x0 + 8u + ((mb.y >> 2u) & 3u)], acc);
        acc = fma(float(v23.z), x[x0 + 12u + ((mb.y >> 4u) & 3u)], acc);
        acc = fma(float(v23.w), x[x0 + 12u + (mb.y >> 6u)], acc);

        acc = fma(float(v45.x), x[x0 + 16u + (mb.z & 3u)], acc);
        acc = fma(float(v45.y), x[x0 + 16u + ((mb.z >> 2u) & 3u)], acc);
        acc = fma(float(v45.z), x[x0 + 20u + ((mb.z >> 4u) & 3u)], acc);
        acc = fma(float(v45.w), x[x0 + 20u + (mb.z >> 6u)], acc);

        acc = fma(float(v67.x), x[x0 + 24u + (mb.w & 3u)], acc);
        acc = fma(float(v67.y), x[x0 + 24u + ((mb.w >> 2u) & 3u)], acc);
        acc = fma(float(v67.z), x[x0 + 28u + ((mb.w >> 4u) & 3u)], acc);
        acc = fma(float(v67.w), x[x0 + 28u + (mb.w >> 6u)], acc);
    }
    // Tail groups not divisible by 8
    const uint tailStart = quads * 8u;
    for (uint g = tailStart + lane; g < p.groupsPerRow; g += 32u) {
        const uchar mb = rowMeta[g >> 1u];
        const uint nib = (g & 1u) == 0u ? (mb & 0x0Fu) : (mb >> 4u);
        const half2 v = rowVals[g];
        const uint xb = g * 4u;
        acc = fma(float(v.x), x[xb + (nib & 3u)], acc);
        acc = fma(float(v.y), x[xb + ((nib >> 2u) & 3u)], acc);
    }

    const float total = simd_sum(acc);
    if (lane == 0u) { y[row] = total; }
}
