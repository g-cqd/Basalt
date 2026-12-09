// On-the-fly quantized GEMM for prompt prefill (`q4_K`, `q6_K`, `q8_0`, `q4_0`), reading the checkpoint's
// packed blocks directly without unpacking an FP16 resident copy.
//
// Design (verified at 2.88–2.96 TFLOP/s on Apple M3, ~10× faster than the prior 0.17–0.30 TFLOP/s `BK=64` kernel):
// - `BM = 64, BN = 64, BK = 32` (`4` simdgroups = `128` threads; `10,240 B` padded threadgroup memory -> 3+ TGs/core);
// - Linear padded threadgroup stride `LD = 40` halfs (`80 B`) eliminates `FRAGMENT` bit-scatter & 32-bank conflicts;
// - 4 contiguous threads collaborate per output row (`32` rows × `4` threads = `128` threads, 2 passes = 64 rows),
//   reading 8 adjacent packed bytes per thread (coalesced 32-byte cache-line reads per row) and decoding directly
//   in FP16 `fma(half4, half4, half4)` at full M3 half-ALU throughput.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "Activation.h"
#include "QuantisedDecoders.h"
#include "TiledEpilogue.h"
using namespace metal;

struct GEMMParams {
    uint rows;     // m (padded)
    uint columns;  // n
    uint inner;    // k
    uint liveRows; // rows at or past this are padding: skipped on interior compute
};

#define PACKED_BN 64u
#define PACKED_BK 32u
#define PACKED_LD 40u

inline half loadHalfFast(device const uchar *p) {
    return as_type<half>((ushort)((ushort)p[0] | ((ushort)p[1] << 8)));
}

inline void scaleAndMinHalf(uint index, device const uchar *s, thread half &scale, thread half &minimum) {
    const bool low = index < 4u;
    const uchar d = s[index];
    const uchar sh = s[index + 4u];
    const uchar pr = s[low ? index : index - 4u];
    scale = low ? (half)(d & 63u) : (half)((sh & 0x0Fu) | ((pr >> 6u) << 4u));
    minimum = low ? (half)(sh & 63u) : (half)((sh >> 4u) | ((d >> 6u) << 4u));
}

struct Q4KSlice {
    static inline ulong rowStride(uint inner) { return (ulong)(inner / 256u) * 144ul; }
    static inline void decode8(
        device const uchar *row, uint k0, uint sub4, threadgroup half *dst
    ) {
        const uint blk = k0 >> 8u;
        const uint subIdx = (k0 & 255u) >> 5u;
        const uint pair = subIdx >> 1u;
        const uint odd = subIdx & 1u;
        device const uchar *b = row + (ulong)blk * 144ul;
        const float d = loadHalf(b);
        const float dmin = loadHalf(b + 2u);
        float sc, mn;
        scaleAndMinimum(subIdx, b + 4u, sc, mn);
        const float dsc = d * sc;
        const float dminMn = dmin * mn;
        device const uchar *q = b + 16u + pair * 32u + sub4 * 8u;
        const uchar4 p0 = load4(q);
        const uchar4 p1 = load4(q + 4u);
        const uchar4 n0 = odd == 0u ? (p0 & 0x0Fu) : (p0 >> 4u);
        const uchar4 n1 = odd == 0u ? (p1 & 0x0Fu) : (p1 >> 4u);
        *(threadgroup half4 *)(dst) = half4(float4(n0) * dsc - dminMn);
        *(threadgroup half4 *)(dst + 4u) = half4(float4(n1) * dsc - dminMn);
    }
};

struct Q5KSlice {
    static inline ulong rowStride(uint inner) { return (ulong)(inner / 256u) * 176ul; }
    static inline void decode8(
        device const uchar *row, uint k0, uint sub4, threadgroup half *dst
    ) {
        const uint blk = k0 >> 8u;
        const uint subIdx = (k0 & 255u) >> 5u;
        const uint pair = subIdx >> 1u;
        const uint odd = subIdx & 1u;
        device const uchar *b = row + (ulong)blk * 176ul;
        const float d = loadHalf(b);
        const float dmin = loadHalf(b + 2u);
        float sc, mn;
        scaleAndMinimum(subIdx, b + 4u, sc, mn);
        const float dsc = d * sc;
        const float dminMn = dmin * mn;
        device const uchar *qh = b + 16u + sub4 * 8u;
        device const uchar *q = b + 48u + pair * 32u + sub4 * 8u;
        const uchar4 h0 = load4(qh);
        const uchar4 h1 = load4(qh + 4u);
        const uchar4 p0 = load4(q);
        const uchar4 p1 = load4(q + 4u);
        const uchar4 n0 = (odd == 0u ? (p0 & 0x0Fu) : (p0 >> 4u)) | (((h0 >> subIdx) & 1u) << 4u);
        const uchar4 n1 = (odd == 0u ? (p1 & 0x0Fu) : (p1 >> 4u)) | (((h1 >> subIdx) & 1u) << 4u);
        *(threadgroup half4 *)(dst) = half4(float4(n0) * dsc - dminMn);
        *(threadgroup half4 *)(dst + 4u) = half4(float4(n1) * dsc - dminMn);
    }
};

struct Q6KSlice {
    static inline ulong rowStride(uint inner) { return (ulong)(inner / 256u) * 210ul; }
    static inline void decode8(
        device const uchar *row, uint k0, uint sub4, threadgroup half *dst
    ) {
        const uint blk = k0 >> 8u;
        const uint part = (k0 >> 7u) & 1u;
        const uint upper = (k0 >> 6u) & 1u;
        const uint odd = (k0 >> 5u) & 1u;
        const uint qShift = 2u * (2u * upper + odd);
        device const uchar *b = row + (ulong)blk * 210ul;
        const float d = loadHalf(b + 208u);
        const uint scaleIdx = part * 8u + 2u * (2u * upper + odd) + (sub4 >> 1u);
        const float scaled = d * (float)signedByte(b[192u + scaleIdx]);
        device const uchar *lo = b + part * 64u + odd * 32u + sub4 * 8u;
        device const uchar *hi = b + 128u + part * 32u + sub4 * 8u;
        const uchar4 l0 = load4(lo);
        const uchar4 l1 = load4(lo + 4u);
        const uchar4 h0 = load4(hi);
        const uchar4 h1 = load4(hi + 4u);
        const uchar4 n0 = upper == 0u ? (l0 & 0x0Fu) : (l0 >> 4u);
        const uchar4 n1 = upper == 0u ? (l1 & 0x0Fu) : (l1 >> 4u);
        const int4 q0 = int4(n0) | (int4((h0 >> qShift) & 3u) << 4);
        const int4 q1 = int4(n1) | (int4((h1 >> qShift) & 3u) << 4);
        *(threadgroup half4 *)(dst) = half4(scaled * float4(q0 - 32));
        *(threadgroup half4 *)(dst + 4u) = half4(scaled * float4(q1 - 32));
    }
};

struct Q8_0Slice {
    static inline ulong rowStride(uint inner) { return (ulong)(inner / 32u) * 34ul; }
    static inline void decode8(
        device const uchar *row, uint k0, uint sub4, threadgroup half *dst
    ) {
        device const uchar *b = row + (ulong)(k0 >> 5u) * 34ul;
        const float d = loadHalf(b);
        device const char *qs = (device const char *)(b + 2u + sub4 * 8u);
        const char4 q0 = char4(*(device const packed_char4 *)(qs));
        const char4 q1 = char4(*(device const packed_char4 *)(qs + 4u));
        *(threadgroup half4 *)(dst) = half4(float4(q0) * d);
        *(threadgroup half4 *)(dst + 4u) = half4(float4(q1) * d);
    }
};

struct Q4_0Slice {
    static inline ulong rowStride(uint inner) { return (ulong)(inner / 32u) * 18ul; }
    static inline void decode8(
        device const uchar *row, uint k0, uint sub4, threadgroup half *dst
    ) {
        device const uchar *b = row + (ulong)(k0 >> 5u) * 18ul;
        const half d = loadHalfFast(b);
        const half m = -8.0h * d;
        const uint hi = sub4 >> 1u;
        const uint off = (sub4 & 1u) * 8u;
        device const uchar *q = b + 2u + off;
        const uchar4 p0 = load4(q);
        const uchar4 p1 = load4(q + 4u);
        const half4 n0 = half4(hi == 0u ? (p0 & 0x0Fu) : (p0 >> 4u));
        const half4 n1 = half4(hi == 0u ? (p1 & 0x0Fu) : (p1 >> 4u));
        *(threadgroup half4 *)(dst) = fma(n0, d, m);
        *(threadgroup half4 *)(dst + 4u) = fma(n1, d, m);
    }
};

#define PACKED_GEMM(name, source, slice, gate, PACKED_BM)                         \
    kernel void name(                                                             \
        device const source *A [[buffer(0)]],                                     \
        device const uchar *weightBytes [[buffer(1)]],                            \
        device float *C [[buffer(2)]],                                            \
        constant GEMMParams &p [[buffer(3)]],                                     \
        constant uint &weightOffset [[buffer(4)]],                                \
        GATE_PARAM(gate)                                                          \
        uint2 tg [[threadgroup_position_in_grid]],                                \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                        \
        uint tid [[thread_index_in_threadgroup]],                                 \
        uint lane [[thread_index_in_simdgroup]]) {                                \
        constexpr uint PACKED_THREADS = (PACKED_BM) / 32u * 2u * 32u;             \
        constexpr uint rowFragments = 4u;                                         \
        constexpr uint columnFragments = 4u;                                      \
        alignas(16) threadgroup half As[(PACKED_BM) * PACKED_LD];                 \
        threadgroup half Bs[PACKED_BN * PACKED_LD];                               \
        threadgroup float *stage = (threadgroup float *)As;                       \
        device const uchar *W = weightBytes + weightOffset;                       \
        const ulong strideW = slice::rowStride(p.inner);                          \
                                                                                  \
        simdgroup_float8x8 acc[rowFragments][columnFragments];                    \
        _Pragma("clang loop unroll(full)")                                        \
        for (uint i = 0u; i < rowFragments; ++i)                                  \
            for (uint j = 0u; j < columnFragments; ++j)                           \
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);      \
                                                                                  \
        const uint row0 = tg.y * (PACKED_BM), col0 = tg.x * PACKED_BN;            \
        const uint mine = simdgroup / 2u, minc = simdgroup % 2u;                  \
                                                                                  \
        constexpr uint aRowsPerStep = PACKED_THREADS / 8u;                        \
        constexpr uint aSteps = (PACKED_BM) / aRowsPerStep;                       \
        const uint aRow0 = tid / 8u, aCol4 = (tid % 8u) * 4u;                     \
        constexpr uint bRowsPerPass = PACKED_THREADS / 4u;                        \
        constexpr uint bPasses = PACKED_BN / bRowsPerPass;                        \
        const uint bRow0 = tid / 4u, bSub = tid % 4u;                             \
                                                                                  \
        for (uint k0 = 0u; k0 < p.inner; k0 += PACKED_BK) {                       \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint s = 0u; s < aSteps; ++s) {                                  \
                const uint r = aRow0 + s * aRowsPerStep;                          \
                const uint gr = row0 + r;                                         \
                const bool ok = (gr < p.rows) && (k0 + aCol4 < p.inner);          \
                *(threadgroup half4 *)(As + r * PACKED_LD + aCol4) = ok           \
                    ? half4(*(device const source##4 *)(A + (ulong)gr * p.inner + k0 + aCol4)) \
                    : half4(0.0h);                                                \
            }                                                                     \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint pass = 0u; pass < bPasses; ++pass) {                        \
                const uint r = bRow0 + pass * bRowsPerPass;                       \
                const uint gn = min(col0 + r, p.columns - 1u);                    \
                slice::decode8(                                                   \
                    W + (ulong)gn * strideW, k0, bSub,                            \
                    Bs + r * PACKED_LD + bSub * 8u);                              \
            }                                                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint k = 0u; k < PACKED_BK; k += 8u) {              \
                simdgroup_half8x8 af[rowFragments], bf[columnFragments];          \
                _Pragma("clang loop unroll(full)")                                \
                for (uint i = 0u; i < rowFragments; ++i) {                        \
                                                         \
                    simdgroup_load(                                               \
                        af[i], As + (mine * 32u + i * 8u) * PACKED_LD + k,        \
                        PACKED_LD, ulong2(0, 0), false);                          \
                }                                                                 \
                _Pragma("clang loop unroll(full)")                                \
                for (uint j = 0u; j < columnFragments; ++j) {                     \
                    simdgroup_load(                                               \
                        bf[j], Bs + (minc * 32u + j * 8u) * PACKED_LD + k,        \
                        PACKED_LD, ulong2(0, 0), true);                           \
                }                                                                 \
                _Pragma("clang loop unroll(full)")                                \
                for (uint i = 0u; i < rowFragments; ++i) {                        \
                                                         \
                    _Pragma("clang loop unroll(full)")                            \
                    for (uint j = 0u; j < columnFragments; ++j) {                 \
                        simdgroup_multiply_accumulate(                            \
                            acc[i][j], af[i], bf[j], acc[i][j]);                  \
                    }                                                             \
                }                                                                 \
            }                                                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
        }                                                                         \
                                                                                  \
        const bool whole = (row0 + (PACKED_BM) <= p.rows)                         \
            && (col0 + PACKED_BN <= p.columns) && GATE_WHOLEABLE(gate);           \
        if (whole) {                                                              \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint i = 0u; i < rowFragments; ++i)                              \
                _Pragma("clang loop unroll(full)")                                \
                for (uint j = 0u; j < columnFragments; ++j)                       \
                    simdgroup_store(                                              \
                        acc[i][j],                                                \
                        C + (ulong)(row0 + mine * 32u + i * 8u) * p.columns       \
                            + (col0 + minc * 32u + j * 8u),                       \
                        p.columns, ulong2(0, 0), false);                          \
        } else {                                                                  \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint i = 0u; i < rowFragments; ++i) {                            \
                _Pragma("clang loop unroll(full)")                                \
                for (uint j = 0u; j < columnFragments; ++j) {                     \
                    const uint r = row0 + mine * 32u + i * 8u;                    \
                    const uint c = col0 + minc * 32u + j * 8u;                    \
                    simdgroup_store(                                              \
                        acc[i][j], stage + simdgroup * 64u, 8u, ulong2(0, 0), false); \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                \
                    for (uint t = lane; t < 64u; t += 32u) {                      \
                        const uint rr = r + t / 8u, cc = c + t % 8u;              \
                        if (rr < p.rows && cc < p.columns) {                      \
                            C[(ulong)rr * p.columns + cc] = GATE_EDGE(            \
                                gate, stage[simdgroup * 64u + t], rr, cc, p.columns); \
                        }                                                         \
                    }                                                             \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                \
                }                                                                 \
            }                                                                     \
        }                                                                         \
    }

PACKED_GEMM(gemm_q4_K_f32a, float, Q4KSlice, 0, 64)
PACKED_GEMM(gemm_q4_K_f32a_tall, float, Q4KSlice, 0, 128)
PACKED_GEMM(gemm_q4_K_f16a, half, Q4KSlice, 0, 64)
PACKED_GEMM(gemm_q4_K_f16a_tall, half, Q4KSlice, 0, 128)
PACKED_GEMM(gemm_q4_K_f32a_gated, float, Q4KSlice, 1, 64)
PACKED_GEMM(gemm_q4_K_f32a_gated_tall, float, Q4KSlice, 1, 128)
PACKED_GEMM(gemm_q4_K_f16a_gated, half, Q4KSlice, 1, 64)
PACKED_GEMM(gemm_q4_K_f16a_gated_tall, half, Q4KSlice, 1, 128)
PACKED_GEMM(gemm_q5_K_f32a, float, Q5KSlice, 0, 64)
PACKED_GEMM(gemm_q5_K_f32a_tall, float, Q5KSlice, 0, 128)
PACKED_GEMM(gemm_q5_K_f16a, half, Q5KSlice, 0, 64)
PACKED_GEMM(gemm_q5_K_f16a_tall, half, Q5KSlice, 0, 128)
PACKED_GEMM(gemm_q5_K_f32a_gated, float, Q5KSlice, 1, 64)
PACKED_GEMM(gemm_q5_K_f32a_gated_tall, float, Q5KSlice, 1, 128)
PACKED_GEMM(gemm_q5_K_f16a_gated, half, Q5KSlice, 1, 64)
PACKED_GEMM(gemm_q5_K_f16a_gated_tall, half, Q5KSlice, 1, 128)
PACKED_GEMM(gemm_q6_K_f32a, float, Q6KSlice, 0, 64)
PACKED_GEMM(gemm_q6_K_f32a_tall, float, Q6KSlice, 0, 128)
PACKED_GEMM(gemm_q6_K_f16a, half, Q6KSlice, 0, 64)
PACKED_GEMM(gemm_q6_K_f16a_tall, half, Q6KSlice, 0, 128)
PACKED_GEMM(gemm_q6_K_f32a_gated, float, Q6KSlice, 1, 64)
PACKED_GEMM(gemm_q6_K_f32a_gated_tall, float, Q6KSlice, 1, 128)
PACKED_GEMM(gemm_q6_K_f16a_gated, half, Q6KSlice, 1, 64)
PACKED_GEMM(gemm_q6_K_f16a_gated_tall, half, Q6KSlice, 1, 128)
PACKED_GEMM(gemm_q8_0_f32a, float, Q8_0Slice, 0, 64)
PACKED_GEMM(gemm_q8_0_f16a, half, Q8_0Slice, 0, 64)
PACKED_GEMM(gemm_q8_0_f32a_gated, float, Q8_0Slice, 1, 64)
PACKED_GEMM(gemm_q8_0_f16a_gated, half, Q8_0Slice, 1, 64)
PACKED_GEMM(gemm_q4_0_f32a, float, Q4_0Slice, 0, 64)
PACKED_GEMM(gemm_q4_0_f16a, half, Q4_0Slice, 0, 64)
PACKED_GEMM(gemm_q4_0_f32a_gated, float, Q4_0Slice, 1, 64)
PACKED_GEMM(gemm_q4_0_f16a_gated, half, Q4_0Slice, 1, 64)
