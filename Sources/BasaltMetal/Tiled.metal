#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "Activation.h"
#include "TiledEpilogue.h"
#include "TiledStaging.h"
using namespace metal;

// Field order must match the host Swift struct exactly: rows=m, columns=n, inner=k.
struct GEMMParams {
    uint rows;    // m
    uint columns; // n
    uint inner;   // k
    uint liveRows; // read by the packed family only (PackedGEMM.metal)
};

// gate is a compile-time kernel property, not a runtime flag: Metal's validation layer rejects a kernel whose declared buffer(5) argument has no bound dispatch.
#define TILED_GEMM(name, source, weight, tile, bm, bn, bk, sgr, sgc, per, gate)   \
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
        constexpr uint threads = (sgr) * (sgc) * 32;                              \
        constexpr uint rowFragments = (bm) / (sgr) / 8;                           \
        constexpr uint columnFragments = (bn) / (sgc) / 8;                        \
        /* Aligned because the epilogue reads this same storage as `float`. */    \
        alignas(16) threadgroup tile As[(bm) * (bk)];                             \
        threadgroup tile Bs[(bn) * (bk)];                                         \
        threadgroup float *stage = (threadgroup float *)As;                       \
        device const weight *W =                                                  \
            (device const weight *)(weightBytes + weightOffset);                  \
                                                                                   \
        simdgroup_float8x8 acc[rowFragments][columnFragments];                    \
        for (uint i = 0; i < rowFragments; ++i) {                                 \
            for (uint j = 0; j < columnFragments; ++j) {                          \
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);      \
            }                                                                     \
        }                                                                         \
        const uint row0 = tg.y * (bm), col0 = tg.x * (bn);                        \
        const uint mine = simdgroup / (sgc), minc = simdgroup % (sgc);            \
        REG(per, tile) aReg[STEPS(per, bm, bk, threads)];                         \
        REG(per, tile) bReg[STEPS(per, bn, bk, threads)];                         \
                                                                                   \
        for (uint k0 = 0; k0 < p.inner; k0 += (bk)) {                             \
            PREFETCH(per, aReg, A, row0, p.rows, k0, p.inner, tile, source, bm, bk, threads) \
            PREFETCH(per, bReg, W, col0, p.columns, k0, p.inner, tile, weight, bn, bk, threads) \
            DEPOSIT(per, As, aReg, tile, bm, bk, threads)                         \
            DEPOSIT(per, Bs, bReg, tile, bn, bk, threads)                         \
            threadgroup_barrier(mem_flags::mem_threadgroup);                      \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint k = 0; k < (bk); k += 8) {                                  \
                simdgroup_matrix<tile, 8, 8> af[rowFragments], bf[columnFragments]; \
                _Pragma("clang loop unroll(full)")                                \
                for (uint i = 0; i < rowFragments; ++i) {                         \
                    simdgroup_load(                                               \
                        af[i],                                                    \
                        As + FRAGMENT(mine * ((bm) / (sgr)) + i * 8, k, bk), 8,   \
                        ulong2(0, 0), false);                                     \
                }                                                                 \
                _Pragma("clang loop unroll(full)")                                \
                for (uint j = 0; j < columnFragments; ++j) {                      \
                    simdgroup_load(                                               \
                        bf[j],                                                    \
                        Bs + FRAGMENT(minc * ((bn) / (sgc)) + j * 8, k, bk), 8,   \
                        ulong2(0, 0), true);                                      \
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
        /* Nothing reads As after this barrier, so the edge path below reuses it as scratch. */ \
        const bool whole = WHOLE(per, bm, bn) && GATE_WHOLEABLE(gate);            \
        if (whole) {                                                              \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint i = 0; i < rowFragments; ++i) {                             \
                _Pragma("clang loop unroll(full)")                                \
                for (uint j = 0; j < columnFragments; ++j) {                      \
                    const uint r = row0 + mine * ((bm) / (sgr)) + i * 8;          \
                    const uint c = col0 + minc * ((bn) / (sgc)) + j * 8;          \
                    simdgroup_store(                                              \
                        acc[i][j], C + (ulong)r * p.columns + c, p.columns,       \
                        ulong2(0, 0), false);                                     \
                }                                                                 \
            }                                                                     \
        } else {                                                                  \
            _Pragma("clang loop unroll(full)")                                    \
            for (uint i = 0; i < rowFragments; ++i) {                             \
                _Pragma("clang loop unroll(full)")                                \
                for (uint j = 0; j < columnFragments; ++j) {                      \
                    const uint r = row0 + mine * ((bm) / (sgr)) + i * 8;          \
                    const uint c = col0 + minc * ((bn) / (sgc)) + j * 8;          \
                    simdgroup_store(                                              \
                        acc[i][j], stage + simdgroup * 64, 8, ulong2(0, 0), false); \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                \
                    for (uint t = lane; t < 64; t += 32) {                        \
                        const uint rr = r + t / 8, cc = c + t % 8;                \
                        if (rr < p.rows && cc < p.columns) {                      \
                            C[(ulong)rr * p.columns + cc] = GATE_EDGE(            \
                                gate, stage[simdgroup * 64 + t], rr, cc, p.columns); \
                        }                                                         \
                    }                                                             \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                \
                }                                                                 \
            }                                                                     \
        }                                                                         \
    }

// bk=16 here (unmeasured); only the mixed-precision family below was profiled at bk=32 after the geometry sweep.
TILED_GEMM(gemm_f16, half, half, half, 64, 64, 16, 2, 2, 4, 0)
TILED_GEMM(gemm_f16_narrow, half, half, half, 64, 64, 16, 2, 2, 1, 0)

TILED_GEMM(gemm_f32, float, float, float, 64, 64, 16, 2, 2, 4, 0)
TILED_GEMM(gemm_f32_narrow, float, float, float, 64, 64, 16, 2, 2, 1, 0)

// fp16 weights against fp32 activations with an fp32 staging tile: the per-operation matrix multiply's family. Unlike `gemm_f16w_f32a` below, which stages
// both operands as half (the compiled regions' existing lower-precision choice), nothing here rounds an activation: a half weight widens
// to float exactly, so the product is the fp32 product of the caller's own operands.
TILED_GEMM(gemm_f16w_f32s, float, half, float, 64, 64, 16, 2, 2, 4, 0)
TILED_GEMM(gemm_f16w_f32s_narrow, float, half, float, 64, 64, 16, 2, 2, 1, 0)

// A gated fp32 twin is required even though unused directly: without it, MetalGraphFusion would silently plan an ungated fold instead of failing.
TILED_GEMM(gemm_f32_gated, float, float, float, 64, 64, 16, 2, 2, 4, 1)
TILED_GEMM(gemm_f32_narrow_gated, float, float, float, 64, 64, 16, 2, 2, 1, 1)

TILED_GEMM(gemm_f16w_f32a, float, half, half, 64, 64, 32, 2, 2, 4, 0)
TILED_GEMM(gemm_f16w_f32a_narrow, float, half, half, 64, 64, 32, 2, 2, 1, 0)

TILED_GEMM(gemm_f16w_f16a, half, half, half, 64, 64, 32, 2, 2, 4, 0)
TILED_GEMM(gemm_f16w_f16a_narrow, half, half, half, 64, 64, 32, 2, 2, 1, 0)

// Unchecked: host guarantees every extent is 64-aligned (padded), so bounds tests are omitted entirely; a checked variant measured ~11% slower guarding the same loads.
TILED_GEMM(gemm_f16w_f32a_exact, float, half, half, 64, 64, 32, 2, 2, 4X, 0)

TILED_GEMM(gemm_f16w_f16a_exact, half, half, half, 64, 64, 32, 2, 2, 4X, 0)

TILED_GEMM(gemm_f16w_f32a_gated, float, half, half, 64, 64, 32, 2, 2, 4, 1)
TILED_GEMM(gemm_f16w_f32a_narrow_gated, float, half, half, 64, 64, 32, 2, 2, 1, 1)
TILED_GEMM(gemm_f16w_f32a_exact_gated, float, half, half, 64, 64, 32, 2, 2, 4X, 1)
TILED_GEMM(gemm_f16w_f16a_gated, half, half, half, 64, 64, 32, 2, 2, 4, 1)
TILED_GEMM(gemm_f16w_f16a_narrow_gated, half, half, half, 64, 64, 32, 2, 2, 1, 1)
TILED_GEMM(gemm_f16w_f16a_exact_gated, half, half, half, 64, 64, 32, 2, 2, 4X, 1)

// Native zero-copy bfloat16 weights (Metal 3.1+ hardware `bfloat` loads -> fp32 or fp16 tiles).
TILED_GEMM(gemm_bf16w_f32s, float, bfloat, float, 64, 64, 16, 2, 2, 4, 0)
TILED_GEMM(gemm_bf16w_f32s_narrow, float, bfloat, float, 64, 64, 16, 2, 2, 1, 0)

TILED_GEMM(gemm_bf16w_f32a, float, bfloat, half, 64, 64, 32, 2, 2, 4, 0)
TILED_GEMM(gemm_bf16w_f32a_narrow, float, bfloat, half, 64, 64, 32, 2, 2, 1, 0)
TILED_GEMM(gemm_bf16w_f32a_exact, float, bfloat, half, 64, 64, 32, 2, 2, 4X, 0)

TILED_GEMM(gemm_bf16w_f16a, half, bfloat, half, 64, 64, 32, 2, 2, 4, 0)
TILED_GEMM(gemm_bf16w_f16a_narrow, half, bfloat, half, 64, 64, 32, 2, 2, 1, 0)
TILED_GEMM(gemm_bf16w_f16a_exact, half, bfloat, half, 64, 64, 32, 2, 2, 4X, 0)

TILED_GEMM(gemm_bf16w_f32a_gated, float, bfloat, half, 64, 64, 32, 2, 2, 4, 1)
TILED_GEMM(gemm_bf16w_f32a_narrow_gated, float, bfloat, half, 64, 64, 32, 2, 2, 1, 1)
TILED_GEMM(gemm_bf16w_f32a_exact_gated, float, bfloat, half, 64, 64, 32, 2, 2, 4X, 1)
TILED_GEMM(gemm_bf16w_f16a_gated, half, bfloat, half, 64, 64, 32, 2, 2, 4, 1)
TILED_GEMM(gemm_bf16w_f16a_narrow_gated, half, bfloat, half, 64, 64, 32, 2, 2, 1, 1)
TILED_GEMM(gemm_bf16w_f16a_exact_gated, half, bfloat, half, 64, 64, 32, 2, 2, 4X, 1)

// Metal 3.1+ native `simdgroup_bfloat8x8` MMA tiles (Apple9 M3/M4 & Apple10+ M5/M6):
// stages both operands as `bfloat` (preserving full 8-bit exponent range without fp16 narrowing)
// and accumulates in `float`. On Metal < 3.1 toolchains, falls back cleanly to exact `float` tiles.
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310
TILED_GEMM(gemm_bf16_native_f32a, float, bfloat, bfloat, 64, 64, 32, 2, 2, 4, 0)
TILED_GEMM(gemm_bf16_native_f32a_narrow, float, bfloat, bfloat, 64, 64, 32, 2, 2, 1, 0)
TILED_GEMM(gemm_bf16_native_f32a_exact, float, bfloat, bfloat, 64, 64, 32, 2, 2, 4X, 0)
TILED_GEMM(gemm_bf16_native_f32a_gated, float, bfloat, bfloat, 64, 64, 32, 2, 2, 4, 1)
TILED_GEMM(gemm_bf16_native_f32a_narrow_gated, float, bfloat, bfloat, 64, 64, 32, 2, 2, 1, 1)
TILED_GEMM(gemm_bf16_native_f32a_exact_gated, float, bfloat, bfloat, 64, 64, 32, 2, 2, 4X, 1)
#else
TILED_GEMM(gemm_bf16_native_f32a, float, bfloat, float, 64, 64, 16, 2, 2, 4, 0)
TILED_GEMM(gemm_bf16_native_f32a_narrow, float, bfloat, float, 64, 64, 16, 2, 2, 1, 0)
TILED_GEMM(gemm_bf16_native_f32a_exact, float, bfloat, float, 64, 64, 16, 2, 2, 4, 0)
TILED_GEMM(gemm_bf16_native_f32a_gated, float, bfloat, float, 64, 64, 16, 2, 2, 4, 1)
TILED_GEMM(gemm_bf16_native_f32a_narrow_gated, float, bfloat, float, 64, 64, 16, 2, 2, 1, 1)
TILED_GEMM(gemm_bf16_native_f32a_exact_gated, float, bfloat, float, 64, 64, 16, 2, 2, 4, 1)
#endif
