// 2-stage zero-calibration `FastLmHead` kernels:
// Stage 1 (`fast_lmhead_screen`): evaluates a compact 1-byte/element top-energy subspace INT8 sketch
//   across the full vocabulary and computes a mathematically sound Cauchy-Schwarz upper bound per row.
// Stage 2 (`fast_lmhead_verify_*`): evaluates exact FP32 dot products ONLY on the surviving candidate
//   vocab rows (reusing `QuantisedDecoders.h` `DotSink` for zero-drift parity with `Quantised.metal`).
#include <metal_stdlib>
using namespace metal;

#include "QuantisedDecoders.h"

struct FastLmHeadScreenParams {
    uint vocabSize;
    uint sketchDim;
    float xSubNorm;
    float xRemNorm;
};

struct FastLmHeadVerifyParams {
    uint columns;
    uint candidateCount;
    uint rowStride;
    uint weightOffset;
    uint unitsPerRow;
};

kernel void fast_lmhead_screen(
    device const char *sketch [[buffer(0)]],
    device const float *rowScales [[buffer(1)]],
    device const float *subErrNorms [[buffer(2)]],
    device const float *remNorms [[buffer(3)]],
    device const float *xSub [[buffer(4)]],
    device float *approxOut [[buffer(5)]],
    device float *upperOut [[buffer(6)]],
    constant FastLmHeadScreenParams &p [[buffer(7)]],
    uint row [[thread_position_in_grid]]) {
    if (row >= p.vocabSize) { return; }
    device const char *q = sketch + (ulong)row * p.sketchDim;
    float acc = 0.0f;
    const uint vecEnd = p.sketchDim & ~3u;
    for (uint j = 0u; j < vecEnd; j += 4u) {
        const char4 q4 = *(device const packed_char4 *)(q + j);
        const float4 x4 = *(device const float4 *)(xSub + j);
        acc += dot(float4(q4), x4);
    }
    for (uint j = vecEnd; j < p.sketchDim; ++j) {
        acc = fma((float)q[j], xSub[j], acc);
    }
    const float approx = acc * rowScales[row];
    const float bound = fma(p.xSubNorm, subErrNorms[row], p.xRemNorm * remNorms[row]);
    approxOut[row] = approx;
    upperOut[row] = approx + bound;
}

#define FAST_LMHEAD_ROWS_PER_TG 8u

kernel void fast_lmhead_verify_f32(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *candidateIDs [[buffer(2)]],
    device float *logitsOut [[buffer(3)]],
    constant FastLmHeadVerifyParams &p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint idx = group * FAST_LMHEAD_ROWS_PER_TG + simdgroup;
    if (idx >= p.candidateCount) { return; }
    const uint row = candidateIDs[idx];
    device const float *w =
        (device const float *)(weightBytes + p.weightOffset + (ulong)row * p.rowStride);
    float acc = 0.0f;
    const uint vecCount = p.columns / 4u;
    for (uint v = lane; v < vecCount; v += 32u) {
        const uint col = v * 4u;
        acc += dot(*(device const float4 *)(w + col), *(device const float4 *)(x + col));
    }
    const uint tailStart = vecCount * 4u;
    for (uint c = tailStart + lane; c < p.columns; c += 32u) {
        acc = fma(w[c], x[c], acc);
    }
    const float total = simd_sum(acc);
    if (lane == 0u) { logitsOut[idx] = total; }
}

kernel void fast_lmhead_verify_f16(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device const uint *candidateIDs [[buffer(2)]],
    device float *logitsOut [[buffer(3)]],
    constant FastLmHeadVerifyParams &p [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint idx = group * FAST_LMHEAD_ROWS_PER_TG + simdgroup;
    if (idx >= p.candidateCount) { return; }
    const uint row = candidateIDs[idx];
    device const half *w =
        (device const half *)(weightBytes + p.weightOffset + (ulong)row * p.rowStride);
    float acc = 0.0f;
    const uint vecCount = p.columns / 4u;
    for (uint v = lane; v < vecCount; v += 32u) {
        const uint col = v * 4u;
        acc += dot(float4(*(device const half4 *)(w + col)), *(device const float4 *)(x + col));
    }
    const uint tailStart = vecCount * 4u;
    for (uint c = tailStart + lane; c < p.columns; c += 32u) {
        acc = fma((float)w[c], x[c], acc);
    }
    const float total = simd_sum(acc);
    if (lane == 0u) { logitsOut[idx] = total; }
}

#define FAST_LMHEAD_VERIFY_QUANT_KERNEL(name, decoder)                              \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device const uint *candidateIDs [[buffer(2)]],                              \
        device float *logitsOut [[buffer(3)]],                                      \
        constant FastLmHeadVerifyParams &p [[buffer(4)]],                           \
        uint group [[threadgroup_position_in_grid]],                                \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        const uint idx = group * FAST_LMHEAD_ROWS_PER_TG + simdgroup;               \
        if (idx >= p.candidateCount) { return; }                                    \
        const uint row = candidateIDs[idx];                                         \
        device const uchar *w =                                                     \
            weightBytes + p.weightOffset + (ulong)row * p.rowStride;                \
        DotSink sink{x, 0.0f};                                                      \
        for (uint u = lane; u < p.unitsPerRow; u += 32u) { decoder(w, u, sink); }   \
        const float total = simd_sum(sink.total);                                   \
        if (lane == 0u) { logitsOut[idx] = total; }                                 \
    }

FAST_LMHEAD_VERIFY_QUANT_KERNEL(fast_lmhead_verify_q4_0, decodeQ4_0)
FAST_LMHEAD_VERIFY_QUANT_KERNEL(fast_lmhead_verify_q8_0, decodeQ8_0)
FAST_LMHEAD_VERIFY_QUANT_KERNEL(fast_lmhead_verify_q4_K, decodeQ4_K)
FAST_LMHEAD_VERIFY_QUANT_KERNEL(fast_lmhead_verify_q6_K, decodeQ6_K)
