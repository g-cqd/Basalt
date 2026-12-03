// Chunkwise WY Gated DeltaNet prefill (Yang, Kautz & Hatamizadeh, ICLR 2025, §3.2):
// Factorises a `C = 32` chunk of rank-1 gated delta updates in log-decay space, driving `S`
// (`32 × 128` per 4-simdgroup threadgroup) on `simdgroup_float8x8` tiles in 20.7 KB of threadgroup
// memory (3 threadgroups/core on Apple Silicon's 64 KB core pool; 64 threadgroups on 16×128×128).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "HybridChunkedHelpers.h"
using namespace metal;

struct DeltaChunkParams {
    uint keyHeadCount, valueHeadCount, keyHeadDimension, valueHeadDimension;
    uint tokens, grouped, stateOffset, valueStride, saveAfter;
};

/// Evaluates `tokens` positions of Gated DeltaNet for `WY_GROUP_ROWS = 32` value rows (`4 × 8`) of one head.
/// Requires `keyHeadDimension <= 128`, `keyHeadDimension % 8 == 0`, and `saveAfter == UINT_MAX`.
kernel void delta_rule_chunked(
    device const float *qk [[buffer(0)]], device const float *conv [[buffer(1)]],
    device const float *beta [[buffer(2)]], device const float *alpha [[buffer(3)]],
    device const float *timeStepBias [[buffer(4)]], device const float *decayRate [[buffer(5)]],
    device float *state [[buffer(6)]], device float *out [[buffer(7)]],
    constant DeltaChunkParams &p [[buffer(8)]], device float *saved [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    (void)saved;
    threadgroup float stage64[WY_CHUNK * 64u];
    threadgroup float matTbeta[WY_CHUNK * WY_CHUNK];
    threadgroup float matTdec[WY_CHUNK * WY_CHUNK];
    threadgroup float matAQ[WY_CHUNK * WY_CHUNK];
    threadgroup float betaVec[WY_CHUNK], gCum[WY_CHUNK], gammaEndScalar;

    const uint head = group.y, rowBase = group.x * WY_GROUP_ROWS;
    const uint keyDim = p.keyHeadDimension, activeQuarters = (keyDim + 31u) / 32u;
    const uint activeHalves = (keyDim + 63u) / 64u;
    const uint keyWidth = p.keyHeadCount * keyDim;
    const uint valueWidth = p.valueHeadCount * p.valueHeadDimension;
    const uint ratio = p.valueHeadCount / p.keyHeadCount;
    const uint keyHead = p.grouped != 0u ? head / ratio : head % p.keyHeadCount;
    const bool headActive = head < p.valueHeadCount;
    const float bias = headActive ? timeStepBias[head] : 0.0f;
    const float rate = headActive ? decayRate[head] : 0.0f;

    simdgroup_float8x8 sTile[WY_KEY_FRAGS];
    for (uint hIdx = 0u; hIdx < 2u; ++hIdx) {
        for (uint idx = tid; idx < WY_GROUP_ROWS * 64u; idx += WY_THREADS) {
            const uint rGlobal = rowBase + idx / 64u, cLocal = hIdx * 64u + idx % 64u;
            stage64[idx] = (headActive && rGlobal < p.valueHeadDimension && cLocal < keyDim)
                ? state[p.stateOffset + ((ulong)head * p.valueHeadDimension + rGlobal) * keyDim + cLocal]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("clang loop unroll(full)")
        for (uint sub = 0u; sub < 8u; ++sub) {
            simdgroup_load(
                sTile[hIdx * 8u + sub], stage64 + (sg * WY_SG_ROWS) * 64u + sub * 8u, 64u, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *subA = stage64;
    threadgroup float *subB = stage64 + WY_CHUNK * WY_CHUNK;

    for (uint first = 0u; first < p.tokens; first += WY_CHUNK) {
        const uint count = min(WY_CHUNK, p.tokens - first);

        // 1. Gates (`betaVec`, `gCum`), then single pass over `qk` for `KK^T`, `QK^T`, `KS_0^T`, and `Q_decay S_0^T`.
        if (tid < WY_CHUNK) {
            if (headActive && tid < count) {
                const uint at = (first + tid) * p.valueHeadCount + head;
                betaVec[tid] = 1.0f / (1.0f + precise::exp(-beta[at]));
                const float biased = alpha[at] + bias;
                const float softplus = biased > 20.0f ? biased : precise::log(1.0f + precise::exp(biased));
                gCum[tid] = softplus * rate;
            } else {
                betaVec[tid] = 0.0f;
                gCum[tid] = 0.0f;
            }
        }
        if (sg == 0u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const float val = simd_prefix_inclusive_sum(gCum[lane]);
            gCum[lane] = val;
            if (lane == count - 1u) { gammaEndScalar = precise::exp(val); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ksT[4], qsT[4];
        {
            const uint tileR = (sg / 2u) * 16u, tileC = (sg % 2u) * 16u;
            simdgroup_float8x8 kkAcc[2][2], qkAcc[2][2];
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j) {
                    kkAcc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    qkAcc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            for (uint tTile = 0u; tTile < 4u; ++tTile) {
                ksT[tTile] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                qsT[tTile] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            for (uint qIdx = 0u; qIdx < activeQuarters; ++qIdx) {
                const uint c0 = qIdx * 32u;
                for (uint idx = tid; idx < WY_CHUNK * 32u; idx += WY_THREADS) {
                    const uint t = idx / 32u, c = c0 + idx % 32u;
                    const bool ok = headActive && t < count && c < keyDim;
                    const ulong base = (ulong)(first + t) * 2u * keyWidth + keyHead * keyDim + c;
                    subA[idx] = ok ? qk[base] : 0.0f;
                    subB[idx] = ok ? qk[base + keyWidth] : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("clang loop unroll(full)")
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const uint f = qIdx * 4u + sub;
                    simdgroup_float8x8 kRow[2], qRow[2], kCol[2];
                    for (uint i = 0u; i < 2u; ++i) {
                        simdgroup_load(kRow[i], subB + (tileR + i * 8u) * 32u + sub * 8u, 32u, ulong2(0, 0), false);
                        simdgroup_load(qRow[i], subA + (tileR + i * 8u) * 32u + sub * 8u, 32u, ulong2(0, 0), false);
                        simdgroup_load(kCol[i], subB + (tileC + i * 8u) * 32u + sub * 8u, 32u, ulong2(0, 0), true);
                    }
                    for (uint i = 0u; i < 2u; ++i)
                        for (uint j = 0u; j < 2u; ++j) {
                            simdgroup_multiply_accumulate(kkAcc[i][j], kRow[i], kCol[j], kkAcc[i][j]);
                            simdgroup_multiply_accumulate(qkAcc[i][j], qRow[i], kCol[j], qkAcc[i][j]);
                        }
                    for (uint tTile = 0u; tTile < 4u; ++tTile) {
                        simdgroup_float8x8 ktFrag;
                        simdgroup_load(ktFrag, subB + (tTile * 8u) * 32u + sub * 8u, 32u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(ksT[tTile], sTile[f], ktFrag, ksT[tTile]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint idx = tid; idx < WY_CHUNK * 32u; idx += WY_THREADS) {
                    const uint t = idx / 32u;
                    subA[idx] *= (t < count) ? precise::exp(gCum[t]) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                _Pragma("clang loop unroll(full)")
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const uint f = qIdx * 4u + sub;
                    for (uint tTile = 0u; tTile < 4u; ++tTile) {
                        simdgroup_float8x8 qtFrag;
                        simdgroup_load(qtFrag, subA + (tTile * 8u) * 32u + sub * 8u, 32u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(qsT[tTile], sTile[f], qtFrag, qsT[tTile]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint i = 0u; i < 2u; ++i)
                for (uint j = 0u; j < 2u; ++j) {
                    simdgroup_store(kkAcc[i][j], matTbeta + (tileR + i * 8u) * WY_CHUNK + (tileC + j * 8u), WY_CHUNK, ulong2(0, 0), false);
                    simdgroup_store(qkAcc[i][j], matAQ + (tileR + i * 8u) * WY_CHUNK + (tileC + j * 8u), WY_CHUNK, ulong2(0, 0), false);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Block-doubling WY solve (`matTbeta`, `matTdec`) and causal `matAQ`.
        wy_invert_chunk(tid, lane, sg, count, betaVec, gCum, matTbeta, matTdec, subA, subB);
        for (uint idx = tid; idx < WY_CHUNK * WY_CHUNK; idx += WY_THREADS) {
            const uint r = idx / WY_CHUNK, c = idx % WY_CHUNK;
            const bool causal = (r < count && c <= r);
            matAQ[idx] = causal ? precise::exp(gCum[r] - gCum[c]) * matAQ[idx] : 0.0f;
            matTbeta[idx] = causal ? matTbeta[idx] * betaVec[c] : 0.0f;
            matTdec[idx] = causal ? matTdec[idx] * betaVec[c] : 0.0f;
        }
        for (uint tTile = 0u; tTile < 4u; ++tTile)
            simdgroup_store(ksT[tTile], subA + (tTile * 8u) * WY_GROUP_ROWS + sg * 8u, WY_GROUP_ROWS, ulong2(0, 0), true);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. `D = U - W S_0^T`, `O = Q_decay S_0^T + A_Q D`, write global `out`.
        wy_gemm_32x32(sg, matTdec, WY_CHUNK, subA, WY_GROUP_ROWS, subB, WY_GROUP_ROWS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < WY_CHUNK * WY_GROUP_ROWS; idx += WY_THREADS) {
            const uint t = idx / WY_GROUP_ROWS, rGlobal = rowBase + idx % WY_GROUP_ROWS;
            subA[idx] = (headActive && t < count && rGlobal < p.valueHeadDimension)
                ? conv[(ulong)(first + t) * p.valueStride + 2u * keyWidth + head * p.valueHeadDimension + rGlobal]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wy_gemm_32x32(sg, matTbeta, WY_CHUNK, subA, WY_GROUP_ROWS, matTdec, WY_GROUP_ROWS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < WY_CHUNK * WY_GROUP_ROWS; idx += WY_THREADS) {
            const uint t = idx / WY_GROUP_ROWS;
            subA[idx] = (t < count) ? (matTdec[idx] - subB[idx]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        wy_gemm_32x32(sg, matAQ, WY_CHUNK, subA, WY_GROUP_ROWS, subB, WY_GROUP_ROWS);
        simdgroup_float8x8 dtReg[4];
        for (uint tTile = 0u; tTile < 4u; ++tTile)
            simdgroup_load(dtReg[tTile], subA + (tTile * 8u) * WY_GROUP_ROWS + sg * 8u, WY_GROUP_ROWS, ulong2(0, 0), true);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint tTile = 0u; tTile < 4u; ++tTile)
            simdgroup_store(qsT[tTile], subA + (tTile * 8u) * WY_GROUP_ROWS + sg * 8u, WY_GROUP_ROWS, ulong2(0, 0), true);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < count * WY_GROUP_ROWS; idx += WY_THREADS) {
            const uint t = idx / WY_GROUP_ROWS, r = idx % WY_GROUP_ROWS;
            const uint rGlobal = rowBase + r;
            if (headActive && rGlobal < p.valueHeadDimension) {
                out[(ulong)(first + t) * valueWidth + head * p.valueHeadDimension + rGlobal] = subB[idx] + subA[idx];
            }
        }
        if (tid < 64u) { matTbeta[tid] = ((tid / 8u) == (tid % 8u)) ? gammaEndScalar : 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Update `sTile`: `S <- gamma_end * S + D^T * K_decay`.
        simdgroup_float8x8 scaleDiag;
        simdgroup_load(scaleDiag, matTbeta, 8u, ulong2(0, 0), false);
        const float gLast = gCum[count - 1u];
        for (uint hIdx = 0u; hIdx < activeHalves; ++hIdx) {
            for (uint idx = tid; idx < WY_CHUNK * 64u; idx += WY_THREADS) {
                const uint s = idx / 64u, c = hIdx * 64u + idx % 64u;
                stage64[idx] = (headActive && s < count && c < keyDim)
                    ? qk[(ulong)(first + s) * 2u * keyWidth + keyWidth + keyHead * keyDim + c] * precise::exp(gLast - gCum[s])
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            _Pragma("clang loop unroll(full)")
            for (uint sub = 0u; sub < 8u; ++sub) {
                const uint f = hIdx * 8u + sub;
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, scaleDiag, sTile[f]);
                _Pragma("clang loop unroll(full)")
                for (uint tTile = 0u; tTile < 4u; ++tTile) {
                    simdgroup_float8x8 kdFrag;
                    simdgroup_load(kdFrag, stage64 + (tTile * 8u) * 64u + sub * 8u, 64u, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(scaled, dtReg[tTile], kdFrag, scaled);
                }
                sTile[f] = scaled;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint hIdx = 0u; hIdx < 2u; ++hIdx) {
        _Pragma("clang loop unroll(full)")
        for (uint sub = 0u; sub < 8u; ++sub) {
            simdgroup_store(
                sTile[hIdx * 8u + sub], stage64 + (sg * WY_SG_ROWS) * 64u + sub * 8u, 64u, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < WY_GROUP_ROWS * 64u; idx += WY_THREADS) {
            const uint rGlobal = rowBase + idx / 64u, cLocal = hIdx * 64u + idx % 64u;
            if (headActive && rGlobal < p.valueHeadDimension && cLocal < keyDim) {
                state[p.stateOffset + ((ulong)head * p.valueHeadDimension + rGlobal) * keyDim + cLocal] = stage64[idx];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
