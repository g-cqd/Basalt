// A prompt chunk's projection that reads the checkpoint's own quantised blocks, instead of an fp16 copy of every weight.
//
// The tiled GEMM in `Tiled.metal` multiplies against a resident fp16 copy of each quantised matrix, unpacked once when the
// region is compiled. That costs twice the parameter count in device memory per compiled width, which a 9-billion-parameter
// model cannot have (18 GB). This family stages its weight tile by running the format's own decoder (`QuantisedDecoders.h`)
// into threadgroup memory, converting to `half` exactly as `HalfStoreSink` does for the unpacked copy: the tile it multiplies
// is the tile the other kernel would have loaded, bit for bit, and so is everything after it.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "Activation.h"
#include "QuantisedDecoders.h"
#include "TiledEpilogue.h"
#include "TiledStaging.h"
using namespace metal;

struct GEMMParams {
    uint rows;    // m
    uint columns; // n
    uint inner;   // k
};

#define PACKED_BM 64
#define PACKED_BN 64
/// One `q4_K` pair of 32-weight sub-blocks, and half of a `q6_K` half-block: the k-slice a whole number of decode units
/// fills (eight `q4_K` units a row; thirty-two `q6_K` units, each writing two of its four weights into the slice).
#define PACKED_BK 64
#define PACKED_THREADS 128

/// Writes the weights a decoder emits for one output row into the fragment-major tile, dropping any outside the slice.
struct TileSink {
    threadgroup half *tile;
    uint row;
    uint first;
    inline void emit(uint index, float weight) {
        const uint c = index - first;
        if (c < PACKED_BK) { tile[FRAGMENT(row, c, PACKED_BK) + (row % 8) * 8 + (c % 8)] = (half)weight; }
    }
    inline void emit4(uint index, float4 weights) {
        const uint c = index - first;
        if (c < PACKED_BK) {
            *(threadgroup half4 *)(tile + FRAGMENT(row, c, PACKED_BK) + (row % 8) * 8 + (c % 8)) =
                half4(weights);
        }
    }
};

/// Units of a row that cover the slice starting at weight `k0`, and the bytes a block occupies.
struct Q4KSlice {
    static constant constexpr uint blockBytes = 144;
    static constant constexpr uint unitsPerSlice = 8;
    static inline uint firstUnit(uint k0) { return k0 / 64 * 8; }
};
struct Q6KSlice {
    static constant constexpr uint blockBytes = 210;
    static constant constexpr uint unitsPerSlice = 32;
    static inline uint firstUnit(uint k0) { return k0 / 128 * 32; }
};

/// `inner` must be a whole number of 256-weight super-blocks; the host guarantees it.
#define PACKED_GEMM(name, source, slice, decoder, gate)                             \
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
        constexpr uint rowFragments = PACKED_BM / 2 / 8;                          \
        constexpr uint columnFragments = PACKED_BN / 2 / 8;                       \
        alignas(16) threadgroup half As[PACKED_BM * PACKED_BK];                   \
        threadgroup half Bs[PACKED_BN * PACKED_BK];                               \
        threadgroup float *stage = (threadgroup float *)As;                       \
        device const uchar *W = weightBytes + weightOffset;                       \
        const ulong rowStride = (ulong)(p.inner / 256) * slice::blockBytes;       \
                                                                                  \
        simdgroup_float8x8 acc[rowFragments][columnFragments];                    \
        for (uint i = 0; i < rowFragments; ++i) {                                 \
            for (uint j = 0; j < columnFragments; ++j) {                          \
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);      \
            }                                                                     \
        }                                                                         \
        const uint row0 = tg.y * PACKED_BM, col0 = tg.x * PACKED_BN;              \
        const uint mine = simdgroup / 2, minc = simdgroup % 2;                    \
        half4 aReg[STEPS4(PACKED_BM, PACKED_BK, PACKED_THREADS)];                 \
                                                                                  \
        for (uint k0 = 0; k0 < p.inner; k0 += PACKED_BK) {                        \
            PREFETCH4(aReg, A, row0, p.rows, k0, p.inner, half, source,           \
                PACKED_BM, PACKED_BK, PACKED_THREADS)                             \
            const uint unit0 = slice::firstUnit(k0);                              \
            for (uint u = tid; u < PACKED_BN * slice::unitsPerSlice;              \
                 u += PACKED_THREADS) {                                           \
                const uint r = u / slice::unitsPerSlice;                          \
                /* A row past the matrix rereads its last real row: its outputs are discarded, and reading past the tensor would fault. */ \
                const uint n = min(col0 + r, p.columns - 1);                      \
                TileSink sink{Bs, r, k0};                                         \
                decoder(W + (ulong)n * rowStride, unit0 + u % slice::unitsPerSlice, sink); \
            }                                                                     \
            DEPOSIT4(As, aReg, half, PACKED_BM, PACKED_BK, PACKED_THREADS)        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint k = 0; k < PACKED_BK; k += 8) {                             \
                simdgroup_matrix<half, 8, 8> af[rowFragments], bf[columnFragments]; \
                _Pragma("clang loop unroll(full)")                                \
                for (uint i = 0; i < rowFragments; ++i) {                         \
                    simdgroup_load(af[i],                                         \
                        As + FRAGMENT(mine * (PACKED_BM / 2) + i * 8, k, PACKED_BK), \
                        8, ulong2(0, 0), false);                                  \
                }                                                                 \
                _Pragma("clang loop unroll(full)")                                \
                for (uint j = 0; j < columnFragments; ++j) {                      \
                    simdgroup_load(bf[j],                                         \
                        Bs + FRAGMENT(minc * (PACKED_BN / 2) + j * 8, k, PACKED_BK), \
                        8, ulong2(0, 0), true);                                   \
                }                                                                 \
                _Pragma("clang loop unroll(full)")                                \
                for (uint i = 0; i < rowFragments; ++i) {                         \
                    _Pragma("clang loop unroll(full)")                            \
                    for (uint j = 0; j < columnFragments; ++j) {                  \
                        simdgroup_multiply_accumulate(                            \
                            acc[i][j], af[i], bf[j], acc[i][j]);                  \
                    }                                                             \
                }                                                                 \
            }                                                                     \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
        }                                                                         \
                                                                                  \
        const bool whole = WHOLE4(PACKED_BM, PACKED_BN) && GATE_WHOLEABLE(gate);  \
        for (uint i = 0; i < rowFragments; ++i) {                                 \
            for (uint j = 0; j < columnFragments; ++j) {                          \
                const uint r = row0 + mine * (PACKED_BM / 2) + i * 8;             \
                const uint c = col0 + minc * (PACKED_BN / 2) + j * 8;             \
                if (whole) {                                                      \
                    simdgroup_store(                                              \
                        acc[i][j], C + (ulong)r * p.columns + c, p.columns,       \
                        ulong2(0, 0), false);                                     \
                    continue;                                                     \
                }                                                                 \
                simdgroup_store(                                                  \
                    acc[i][j], stage + simdgroup * 64, 8, ulong2(0, 0), false);   \
                simdgroup_barrier(mem_flags::mem_threadgroup);                    \
                for (uint t = lane; t < 64; t += 32) {                            \
                    const uint rr = r + t / 8, cc = c + t % 8;                    \
                    if (rr < p.rows && cc < p.columns) {                          \
                        C[(ulong)rr * p.columns + cc] = GATE_EDGE(                \
                            gate, stage[simdgroup * 64 + t], rr, cc, p.columns);  \
                    }                                                             \
                }                                                                 \
                simdgroup_barrier(mem_flags::mem_threadgroup);                    \
            }                                                                     \
        }                                                                         \
    }

PACKED_GEMM(gemm_q4_K_f32a, float, Q4KSlice, decodeQ4_K, 0)
PACKED_GEMM(gemm_q4_K_f16a, half, Q4KSlice, decodeQ4_K, 0)
PACKED_GEMM(gemm_q4_K_f32a_gated, float, Q4KSlice, decodeQ4_K, 1)
PACKED_GEMM(gemm_q4_K_f16a_gated, half, Q4KSlice, decodeQ4_K, 1)
PACKED_GEMM(gemm_q6_K_f32a, float, Q6KSlice, decodeQ6_K, 0)
PACKED_GEMM(gemm_q6_K_f16a, half, Q6KSlice, decodeQ6_K, 0)
PACKED_GEMM(gemm_q6_K_f32a_gated, float, Q6KSlice, decodeQ6_K, 1)
PACKED_GEMM(gemm_q6_K_f16a_gated, half, Q6KSlice, decodeQ6_K, 1)
