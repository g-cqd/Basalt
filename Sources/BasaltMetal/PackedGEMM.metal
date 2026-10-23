// A prompt chunk's projection that reads the checkpoint's own quantised blocks, instead of an fp16 copy of every weight.
//
// The tiled GEMM in `Tiled.metal` multiplies against a resident fp16 copy of each quantised matrix, unpacked once when the
// region is compiled. That costs twice the parameter count in device memory per compiled width, which a 9-billion-parameter
// model cannot have (18 GB). This family stages its weight tile by running the format's own decoder (`QuantisedDecoders.h`)
// into threadgroup memory, converting to `half` exactly as `HalfStoreSink` does for the unpacked copy: the tile it multiplies
// is the tile the other kernel would have loaded, bit for bit, and so is everything after it. Each staging thread takes a whole
// 32-weight sub-block: the block's scales once for 32 weights, where a decoder unit at a time read them once for 8 (measured on
// the 2B, the per-unit staging cost the packed GEMM 1.36x the unpacked one's time at both 143 and 512 positions, INVALID).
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
    uint liveRows; // rows at or past this are padding: stored, never multiplied
};

#define PACKED_BN 64
/// One `q4_K` pair of 32-weight sub-blocks, and half of a `q6_K` half-block: the k-slice a whole number of decode units
/// fills (eight `q4_K` units a row; thirty-two `q6_K` units, each writing two of its four weights into the slice).
#define PACKED_BK 64

/// One output row's 32-weight half of a 64-wide slice, staged whole: `decodeQ4_K`'s expression for every weight (`float4(q) *
/// (d * scale) - dmin * minimum`), but the block's `d`, `dmin` and 6-bit scale read once for the 32 weights instead of once per
/// 8, and the 16 nibble bytes read contiguously. `odd` 0 is the slice's even sub-block (low nibbles), 1 its odd one (high).
inline void stageQ4KHalf(
    device const uchar *row, uint k0, uint odd, uint tileRow, threadgroup half *tile) {
    device const uchar *b = row + (ulong)(k0 / 256) * 144;
    const uint pair = (k0 % 256) / 64;
    const float d = loadHalf(b), dmin = loadHalf(b + 2);
    float scale, minimum;
    scaleAndMinimum(pair * 2 + odd, b + 4, scale, minimum);
    device const uchar *q = b + 16 + pair * 32;
    for (uint i = 0; i < 8; ++i) {
        const uchar4 packed = load4(q + 4 * i);
        const uchar4 nibbles = odd == 0 ? (packed & 0x0F) : (packed >> 4);
        const uint c = odd * 32 + 4 * i;
        *(threadgroup half4 *)(tile + FRAGMENT(tileRow, c, PACKED_BK) + (tileRow % 8) * 8 + (c % 8)) =
            half4(float4(nibbles) * (d * scale) - dmin * minimum);
    }
}

/// One output row's 32-weight half of a 64-wide `q6_K` slice: `decodeQ6_K`'s expression (`d * scale * (q - 32)`, associated
/// the same way) for each weight, the 32 low-nibble bytes and the 32 high-bit bytes read contiguously.
inline void stageQ6KHalf(
    device const uchar *row, uint k0, uint odd, uint tileRow, threadgroup half *tile) {
    const uint part = (k0 / 128) & 1, upper = (k0 / 64) & 1;
    device const uchar *b = row + (ulong)(k0 / 256) * 210;
    const float d = loadHalf(b + 208);
    device const uchar *low = b + part * 64 + odd * 32;
    device const uchar *high = b + 128 + part * 32;
    device const uchar *scales = b + 192 + part * 8 + 2 * (2 * upper + odd);
    const uint shift = 2 * (2 * upper + odd);
    for (uint i = 0; i < 8; ++i) {
        const uchar4 lows = load4(low + 4 * i);
        const uchar4 highs = load4(high + 4 * i);
        const uchar4 nibbles = upper == 0 ? (lows & 0x0F) : (lows >> 4);
        const int4 q = int4(nibbles) | (int4((highs >> shift) & 3) << 4);
        const float scaled = d * (float)signedByte(scales[(4 * i) >> 4]);
        const uint c = odd * 32 + 4 * i;
        *(threadgroup half4 *)(tile + FRAGMENT(tileRow, c, PACKED_BK) + (tileRow % 8) * 8 + (c % 8)) =
            half4(scaled * float4(q - 32));
    }
}

/// Units of a row that cover the slice starting at weight `k0`, and the bytes a block occupies.
struct Q4KSlice {
    static constant constexpr uint blockBytes = 144;
    static inline void stage(device const uchar *row, uint k0, uint odd, uint tileRow, threadgroup half *tile) {
        stageQ4KHalf(row, k0, odd, tileRow, tile);
    }
};
struct Q6KSlice {
    static constant constexpr uint blockBytes = 210;
    static inline void stage(device const uchar *row, uint k0, uint odd, uint tileRow, threadgroup half *tile) {
        stageQ6KHalf(row, k0, odd, tileRow, tile);
    }
};

/// `inner` must be a whole number of 256-weight super-blocks; the host guarantees it.
#define PACKED_GEMM(name, source, slice, gate, PACKED_BM)                           \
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
        /* A simdgroup owns 32 rows by 32 columns: two across, `PACKED_BM / 32` down. */ \
        constexpr uint PACKED_THREADS = PACKED_BM / 32 * 2 * 32;                  \
        constexpr uint rowFragments = 32 / 8;                                     \
        constexpr uint columnFragments = 32 / 8;                                  \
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
        /* A fragment wholly past the last live row multiplies padding: skipped (uniformly across the simdgroup), its zero accumulator still stored. */ \
        const uint firstRow = row0 + mine * 32;                                   \
        const uint live = firstRow < p.liveRows ? min(rowFragments, (p.liveRows - firstRow + 7) / 8) : 0; \
        half4 aReg[STEPS4(PACKED_BM, PACKED_BK, PACKED_THREADS)];                 \
                                                                                  \
        for (uint k0 = 0; k0 < p.inner; k0 += PACKED_BK) {                        \
            PREFETCH4(aReg, A, row0, p.rows, k0, p.inner, half, source,           \
                PACKED_BM, PACKED_BK, PACKED_THREADS)                             \
            for (uint u = tid; u < PACKED_BN * 2; u += PACKED_THREADS) {          \
                /* A row past the matrix rereads its last real row: its outputs are discarded, and reading past the tensor would fault. */ \
                const uint n = min(col0 + u / 2, p.columns - 1);                  \
                slice::stage(W + (ulong)n * rowStride, k0, u % 2, u / 2, Bs);    \
            }                                                                     \
            DEPOSIT4(As, aReg, half, PACKED_BM, PACKED_BK, PACKED_THREADS)        \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint k = 0; live > 0 && k < PACKED_BK; k += 8) {                 \
                simdgroup_matrix<half, 8, 8> af[rowFragments], bf[columnFragments]; \
                _Pragma("clang loop unroll(full)")                                \
                for (uint i = 0; i < rowFragments; ++i) {                         \
                    if (i >= live) { break; }                                     \
                    simdgroup_load(af[i],                                         \
                        As + FRAGMENT(mine * 32 + i * 8, k, PACKED_BK),                 \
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
                    if (i >= live) { break; }                                     \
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
                const uint r = row0 + mine * 32 + i * 8;                          \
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

PACKED_GEMM(gemm_q4_K_f32a, float, Q4KSlice, 0, 64)
PACKED_GEMM(gemm_q4_K_f32a_tall, float, Q4KSlice, 0, 128)
PACKED_GEMM(gemm_q4_K_f16a, half, Q4KSlice, 0, 64)
PACKED_GEMM(gemm_q4_K_f16a_tall, half, Q4KSlice, 0, 128)
PACKED_GEMM(gemm_q4_K_f32a_gated, float, Q4KSlice, 1, 64)
PACKED_GEMM(gemm_q4_K_f32a_gated_tall, float, Q4KSlice, 1, 128)
PACKED_GEMM(gemm_q4_K_f16a_gated, half, Q4KSlice, 1, 64)
PACKED_GEMM(gemm_q4_K_f16a_gated_tall, half, Q4KSlice, 1, 128)
PACKED_GEMM(gemm_q6_K_f32a, float, Q6KSlice, 0, 64)
PACKED_GEMM(gemm_q6_K_f32a_tall, float, Q6KSlice, 0, 128)
PACKED_GEMM(gemm_q6_K_f16a, half, Q6KSlice, 0, 64)
PACKED_GEMM(gemm_q6_K_f16a_tall, half, Q6KSlice, 0, 128)
PACKED_GEMM(gemm_q6_K_f32a_gated, float, Q6KSlice, 1, 64)
PACKED_GEMM(gemm_q6_K_f32a_gated_tall, float, Q6KSlice, 1, 128)
PACKED_GEMM(gemm_q6_K_f16a_gated, half, Q6KSlice, 1, 64)
PACKED_GEMM(gemm_q6_K_f16a_gated_tall, half, Q6KSlice, 1, 128)
