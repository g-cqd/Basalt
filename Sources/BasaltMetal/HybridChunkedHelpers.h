#pragma once
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#define WY_CHUNK 32u
#define WY_SIMDGROUPS 4u
#define WY_THREADS (WY_SIMDGROUPS * 32u)
#define WY_SG_ROWS 8u
#define WY_GROUP_ROWS (WY_SIMDGROUPS * WY_SG_ROWS)
#define WY_KEY_FRAGS 16u

inline void wy_gemm_32x32(
    uint sg, threadgroup const float *A, uint lda, threadgroup const float *B, uint ldb,
    threadgroup float *C, uint ldc
) {
    const uint tileR = (sg / 2u) * 16u, tileC = (sg % 2u) * 16u;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    _Pragma("clang loop unroll(full)")
    for (uint kk = 0u; kk < WY_CHUNK; kk += 8u) {
        simdgroup_float8x8 aFrag[2], bFrag[2];
        for (uint i = 0u; i < 2u; ++i) {
            simdgroup_load(aFrag[i], A + (tileR + i * 8u) * lda + kk, lda, ulong2(0, 0), false);
            simdgroup_load(bFrag[i], B + kk * ldb + (tileC + i * 8u), ldb, ulong2(0, 0), false);
        }
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_multiply_accumulate(acc[i][j], aFrag[i], bFrag[j], acc[i][j]);
    }
    for (uint i = 0u; i < 2u; ++i)
        for (uint j = 0u; j < 2u; ++j)
            simdgroup_store(
                acc[i][j], C + (tileR + i * 8u) * ldc + (tileC + j * 8u), ldc, ulong2(0, 0), false);
}

/// Neumann block-doubling inversion for `(I + L)^{-1}` (`matTbeta`) and `(I + L)^{-1} diag(exp(gCum))` (`matTdec`),
/// where `L[r, c] = beta[r] * exp(gCum[r] - gCum[c]) * KKT[r, c]` for `r > c` (`r < count`).
/// All `exp` arguments are `<= 0`, preventing underflow-reciprocal `NaN` across extreme decay steps.
inline void wy_invert_chunk(
    uint tid, uint lane, uint sg, uint count,
    threadgroup const float *betaVec, threadgroup const float *gCum,
    threadgroup float *matTbeta, threadgroup float *matTdec,
    threadgroup float *subA, threadgroup float *subB
) {
    for (uint idx = tid; idx < WY_CHUNK * WY_CHUNK; idx += WY_THREADS) {
        const uint r = idx / WY_CHUNK, c = idx % WY_CHUNK;
        subA[idx] = (r < count && c < r)
            ? betaVec[r] * precise::exp(gCum[r] - gCum[c]) * matTbeta[idx]
            : 0.0f;
        matTbeta[idx] = (r == c) ? 1.0f : 0.0f;
        matTdec[idx] = (r == c && c < count) ? precise::exp(gCum[c]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Four simdgroups invert their respective `8 × 8` diagonal blocks in parallel.
    {
        const uint b0 = sg * 8u, col = b0 + (lane % 8u);
        for (uint i = 1u; i < 8u; ++i) {
            const uint row = b0 + i;
            if (lane < 8u && row < count && col < row) {
                float sp = 0.0f, sr = 0.0f;
                for (uint m = col; m < row; ++m) {
                    const float l_rm = subA[row * WY_CHUNK + m];
                    sp += l_rm * matTbeta[m * WY_CHUNK + col];
                    sr += l_rm * matTdec[m * WY_CHUNK + col];
                }
                matTbeta[row * WY_CHUNK + col] = -sp;
                matTdec[row * WY_CHUNK + col] = -sr;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Block-doubling `8 -> 16` (`X_21 = - T_22 * (L_21 * X_11)`).
    {
        const uint blk = (sg / 2u) * 16u;
        threadgroup float *X = ((sg % 2u) == 0u) ? matTbeta : matTdec;
        simdgroup_float8x8 l21, x11, t22, prod, res;
        simdgroup_load(l21, subA + (blk + 8u) * WY_CHUNK + blk, WY_CHUNK, ulong2(0, 0), false);
        simdgroup_load(x11, X + blk * WY_CHUNK + blk, WY_CHUNK, ulong2(0, 0), false);
        simdgroup_load(t22, matTbeta + (blk + 8u) * WY_CHUNK + (blk + 8u), WY_CHUNK, ulong2(0, 0), false);
        simdgroup_multiply(prod, l21, x11);
        simdgroup_multiply(res, t22, prod);
        simdgroup_store(res, subB + sg * 64u, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < 64u; k += 32u)
            X[(blk + 8u + k / 8u) * WY_CHUNK + (blk + k % 8u)] = -subB[sg * 64u + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Block-doubling `16 -> 32` across `matTbeta` (`sg 0,1`) and `matTdec` (`sg 2,3`).
    {
        threadgroup float *X = (sg < 2u) ? matTbeta : matTdec;
        const uint halfCol = (sg % 2u) * 8u;
        simdgroup_float8x8 lFrag[2][2], xFrag[2], pFrag[2], tFrag[2][2], rFrag[2];
        for (uint i = 0u; i < 2u; ++i) {
            simdgroup_load(xFrag[i], X + (i * 8u) * WY_CHUNK + halfCol, WY_CHUNK, ulong2(0, 0), false);
            pFrag[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            rFrag[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint j = 0u; j < 2u; ++j) {
                simdgroup_load(lFrag[i][j], subA + (16u + i * 8u) * WY_CHUNK + j * 8u, WY_CHUNK, ulong2(0, 0), false);
                simdgroup_load(tFrag[i][j], matTbeta + (16u + i * 8u) * WY_CHUNK + (16u + j * 8u), WY_CHUNK, ulong2(0, 0), false);
            }
        }
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_multiply_accumulate(pFrag[i], lFrag[i][j], xFrag[j], pFrag[i]);
        for (uint i = 0u; i < 2u; ++i)
            for (uint j = 0u; j < 2u; ++j)
                simdgroup_multiply_accumulate(rFrag[i], tFrag[i][j], pFrag[j], rFrag[i]);
        for (uint i = 0u; i < 2u; ++i)
            simdgroup_store(rFrag[i], subB + sg * 128u + i * 64u, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < 128u; k += 32u)
            X[(16u + k / 8u) * WY_CHUNK + (halfCol + k % 8u)] = -subB[sg * 128u + k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
