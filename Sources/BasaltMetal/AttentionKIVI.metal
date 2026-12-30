// Asymmetric KIVI 4-bit / 2-bit KV-cache kernels (`QuantisationScheme.kivi4` and `.kivi2`,
// Liu et al., ICML 2024): per-channel 32-slot key blocks + exact 32-slot FP16 residual ring,
// and per-token 32-element value groups.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "AttentionParams.h"
#include "KIVIArena.h"
#include "Rotary.h"
using namespace metal;

#define KIVI_SPLIT_SIMDGROUPS 8u
#define KIVI_SPLIT_THREADS 256u
#define KIVI_SPLIT_POSITIONS 4u
#define KIVI_MAX_TRIPS 4u

constant uint KIVI_HEAD [[function_constant(2)]];

#define KIVI_APPEND_KERNEL(name, BITS)                                                      \
    kernel void name(                                                                       \
        device const float *keys [[buffer(0)]],                                             \
        device const float *values [[buffer(1)]],                                           \
        device uchar *keyArena [[buffer(2)]],                                               \
        device uchar *valArena [[buffer(3)]],                                               \
        constant CacheParams &p [[buffer(4)]],                                              \
        device const float *cosine [[buffer(5)]],                                           \
        device const float *sine [[buffer(6)]],                                             \
        uint tg [[threadgroup_position_in_grid]],                                           \
        uint tid [[thread_index_in_threadgroup]]) {                                         \
        if (tg != 0u) { return; }                                                           \
        constexpr uint vpb = 8u / (BITS);                                                   \
        constexpr float maxCode = (float)((1u << (BITS)) - 1u);                             \
        const uint dim = p.headDimension, cap = p.capacity, width = p.headCount * dim;      \
        const uint headGroups = dim / KIVI_GROUP, slotBlocks = (cap + KIVI_GROUP - 1u) / KIVI_GROUP; \
        const uint totalPlanes = max(p.layerCount, p.layer + 1u) * p.headCount;             \
        const uint bytesPerChan = KIVI_GROUP / vpb, bytesPerValHead = dim / vpb;            \
                                                                                            \
        const KIVIKeyArena ka = KIVIKeyArena::resolve(keyArena, totalPlanes, slotBlocks, dim, bytesPerChan); \
        const KIVIValArena va = KIVIValArena::resolve(valArena, totalPlanes, cap, bytesPerValHead); \
        device uchar *vPacked = va.packed; device half2 *vParams = va.params;               \
                                                                                            \
        for (uint head = 0u; head < p.headCount; ++head) {                                  \
            const uint plane = p.layer * p.headCount + head;                                \
            for (uint tok = 0u; tok < p.tokenCount; ++tok) {                                \
                const uint slot = (p.slot + tok) % cap;                                     \
                const uint blk = slot / KIVI_GROUP, inBlk = slot % KIVI_GROUP;              \
                const uint blkLen = min(KIVI_GROUP, cap - blk * KIVI_GROUP);                \
                const uint rowBase = tok * width + head * dim;                              \
                                                                                            \
                for (uint c = tid; c < dim; c += 256u) {                                    \
                    float kVal = keys[rowBase + c];                                         \
                    if (p.hasRope != 0u) {                                                  \
                        const uint table = p.tableOffset + rowBase;                         \
                        const RotaryPair pr = rotary_pair(c, dim, p.interleaved != 0u);     \
                        const float2 turned = rotate_pair(                                  \
                            keys[rowBase + pr.first], keys[rowBase + pr.second],            \
                            cosine[table + pr.angle], sine[table + pr.angle]);              \
                        kVal = (c == pr.first) ? turned.x : turned.y;                       \
                    }                                                                       \
                    ka.residual[((ulong)plane * KIVI_GROUP + inBlk) * dim + c] = (half)kVal;\
                }                                                                           \
                if (tid == 0u) { ka.owners[plane * KIVI_GROUP + inBlk] = (int)slot; }       \
                                                                                            \
                for (uint g = tid; g < headGroups; g += 256u) {                             \
                    const uint gStart = rowBase + g * KIVI_GROUP;                           \
                    float sum = 0.0f;                                                       \
                    for (uint i = 0u; i < KIVI_GROUP; ++i) sum += values[gStart + i];       \
                    const float mu = sum * (1.0f / (float)KIVI_GROUP);                      \
                    float lo = INFINITY, hi = -INFINITY;                                    \
                    for (uint i = 0u; i < KIVI_GROUP; ++i) {                                \
                        const float d = values[gStart + i] - mu; lo = min(lo, d); hi = max(hi, d); \
                    }                                                                       \
                    const half minH = (half)(mu + lo); const float minF = (float)minH;      \
                    const float exactHi = (float)(half)(mu + hi);                           \
                    const half scaleH = (half)(precise::divide(max(exactHi - minF, max(hi - lo, 0.0f)), maxCode)); \
                    const float scaleF = (float)scaleH, inv = scaleF > 0.0f ? precise::divide(1.0f, scaleF) : 0.0f; \
                    vParams[((ulong)plane * cap + slot) * headGroups + g] = half2(scaleH, minH); \
                    device uchar *dst = vPacked + ((ulong)plane * cap + slot) * bytesPerValHead + g * bytesPerChan; \
                    for (uint b = 0u; b < bytesPerChan; ++b) {                              \
                        uchar byteVal = 0u;                                                 \
                        for (uint s = 0u; s < vpb; ++s) {                                   \
                            const float q = floor(max((values[gStart + b * vpb + s] - minF) * inv, 0.0f) + 0.5f); \
                        const uint code = (uint)clamp(q, 0.0f, maxCode);                    \
                            byteVal |= (uchar)(code << (s * (BITS)));                       \
                        }                                                                   \
                        dst[b] = byteVal;                                                   \
                    }                                                                       \
                }                                                                           \
                threadgroup_barrier(mem_flags::mem_device);                                 \
                                                                                            \
                if (inBlk + 1u == blkLen) {                                                 \
                    for (uint c = tid; c < dim; c += 256u) {                                \
                        float sum = 0.0f;                                                   \
                        for (uint s = 0u; s < blkLen; ++s)                                  \
                            sum += (float)ka.residual[((ulong)plane * KIVI_GROUP + s) * dim + c]; \
                        const float mu = sum / (float)blkLen;                               \
                        float lo = INFINITY, hi = -INFINITY;                                \
                        for (uint s = 0u; s < blkLen; ++s) {                                \
                            const float d = (float)ka.residual[((ulong)plane * KIVI_GROUP + s) * dim + c] - mu; \
                            lo = min(lo, d); hi = max(hi, d);                               \
                        }                                                                   \
                        const half minH = (half)(mu + lo); const float minF = (float)minH;  \
                        const float exactHi = (float)(half)(mu + hi);                       \
                        const half scaleH = (half)(precise::divide(max(exactHi - minF, max(hi - lo, 0.0f)), maxCode)); \
                        const float scaleF = (float)scaleH, inv = scaleF > 0.0f ? precise::divide(1.0f, scaleF) : 0.0f; \
                        ka.params[((ulong)plane * slotBlocks + blk) * dim + c] = half2(scaleH, minH); \
                        device uchar *dst = ka.packed + (((ulong)plane * slotBlocks + blk) * dim + c) * bytesPerChan; \
                        for (uint b = 0u; b < bytesPerChan; ++b) {                          \
                            uchar byteVal = 0u;                                             \
                            for (uint sub = 0u; sub < vpb; ++sub) {                         \
                                const uint s = b * vpb + sub;                               \
                                uint code = 0u;                                             \
                                if (s < blkLen) {                                           \
                                    const float v = (float)ka.residual[((ulong)plane * KIVI_GROUP + s) * dim + c]; \
                                    code = (uint)clamp(floor(max((v - minF) * inv, 0.0f) + 0.5f), 0.0f, maxCode); \
                                }                                                           \
                                byteVal |= (uchar)(code << (sub * (BITS)));                 \
                            }                                                               \
                            dst[b] = byteVal;                                               \
                        }                                                                   \
                    }                                                                       \
                    threadgroup_barrier(mem_flags::mem_device);                             \
                    for (uint s = tid; s < blkLen; s += 256u) ka.owners[plane * KIVI_GROUP + s] = -1; \
                    threadgroup_barrier(mem_flags::mem_device);                             \
                }                                                                           \
            }                                                                               \
        }                                                                                   \
    }

KIVI_APPEND_KERNEL(kv_append_kivi4, 4u)
KIVI_APPEND_KERNEL(kv_append_kivi2, 2u)

#define ATTENTION_SPLIT_KIVI_KERNEL(name, BITS)                                             \
    kernel void name(                                                                       \
        device const float *queries [[buffer(0)]],                                          \
        device const uchar *keyArena [[buffer(1)]],                                         \
        device const uchar *valArena [[buffer(2)]],                                         \
        device float *out [[buffer(3)]],                                                    \
        constant AttentionParams &p [[buffer(4)]],                                          \
        threadgroup float *scratch [[threadgroup(0)]],                                      \
        uint3 tg [[threadgroup_position_in_grid]],                                          \
        uint tid [[thread_index_in_threadgroup]],                                           \
        uint lane [[thread_index_in_simdgroup]],                                            \
        uint sg [[simdgroup_index_in_threadgroup]]) {                                       \
        constexpr uint vpb = 8u / (BITS), mask = (1u << (BITS)) - 1u;                       \
        const uint head = tg.x, token = tg.y, cap = p.capacity;                             \
        const uint hd = KIVI_HEAD > 0u ? KIVI_HEAD : p.headDimension;                       \
        const uint pairs = hd / 2u, trips = (pairs + 31u) / 32u;                            \
        const uint kvHead = head / (p.headCount / p.keyValueHeadCount);                     \
        const uint headGroups = hd / KIVI_GROUP, slotBlocks = (cap + KIVI_GROUP - 1u) / KIVI_GROUP; \
        const uint totalPlanes = max(p.layerCount, p.layer + 1u) * p.keyValueHeadCount;     \
        const uint plane = p.layer * p.keyValueHeadCount + kvHead;                          \
        const uint bytesPerChan = KIVI_GROUP / vpb, bytesPerValHead = hd / vpb;             \
                                                                                            \
        const KIVIKeyPlaneConst kp = KIVIKeyPlaneConst::resolve(keyArena, totalPlanes, slotBlocks, hd, bytesPerChan, plane); \
        device const uchar *kPacked = kp.packed; device const half2 *kParams = kp.params;   \
        device const half2 *kRes2 = kp.res2; device const int *kOwn = kp.owners;            \
        const KIVIValPlaneConst vp0 = KIVIValPlaneConst::resolve(valArena, totalPlanes, cap, bytesPerValHead, headGroups, plane); \
        device const uchar *vPacked = vp0.packed; device const half2 *vParams = vp0.params; \
                                                                                            \
        threadgroup float *accumulators = scratch;                                          \
        threadgroup float *maxima = accumulators + KIVI_SPLIT_SIMDGROUPS * hd;              \
        threadgroup float *sums = maxima + KIVI_SPLIT_SIMDGROUPS;                           \
                                                                                            \
        device const float2 *query2 = (device const float2 *)(queries + (token * p.headCount + head) * hd); \
        float2 q[KIVI_MAX_TRIPS], acc[KIVI_MAX_TRIPS];                                      \
        for (uint k = 0u; k < trips; ++k) {                                                 \
            const uint pair = lane + 32u * k;                                               \
            q[k] = pair < pairs ? query2[pair] : float2(0.0f); acc[k] = float2(0.0f);       \
        }                                                                                   \
                                                                                            \
        const uint visible = p.bidirectional != 0u                                          \
            ? p.length : min(p.length, token + (p.length - p.tokenCount) + 1u);             \
        float runningMax = -INFINITY, runningSum = 0.0f;                                    \
        for (uint at0 = sg * KIVI_SPLIT_POSITIONS; at0 < visible;                           \
             at0 += KIVI_SPLIT_SIMDGROUPS * KIVI_SPLIT_POSITIONS) {                         \
            uint slots[KIVI_SPLIT_POSITIONS]; float s[KIVI_SPLIT_POSITIONS];                \
            for (uint b = 0u; b < KIVI_SPLIT_POSITIONS; ++b) {                              \
                const uint at = min(at0 + b, visible - 1u);                                 \
                uint slot = p.start + at; if (slot >= cap) { slot -= cap; }                 \
                slots[b] = slot;                                                            \
            }                                                                               \
            for (uint b = 0u; b < KIVI_SPLIT_POSITIONS; ++b) {                              \
                const uint slot = slots[b], inBlk = slot % KIVI_GROUP;                      \
                float partial = 0.0f;                                                       \
                if (kOwn[inBlk] == (int)slot) {                                             \
                    device const half2 *resRow = kRes2 + (ulong)inBlk * pairs;              \
                    for (uint k = 0u; k < trips; ++k) {                                     \
                        const uint pair = lane + 32u * k;                                   \
                        if (pair < pairs) {                                                 \
                            const float2 kv = float2(resRow[pair]);                         \
                            partial = fma(q[k].x, kv.x, fma(q[k].y, kv.y, partial));        \
                        }                                                                   \
                    }                                                                       \
                } else {                                                                    \
                    const uint blk = slot / KIVI_GROUP;                                     \
                    const uint byteIdx = inBlk / vpb, shift = (inBlk % vpb) * (BITS);       \
                    device const uchar *blkBytes = kPacked + (ulong)blk * hd * bytesPerChan + byteIdx; \
                    device const half2 *blkP = kParams + (ulong)blk * hd;                   \
                    for (uint k = 0u; k < trips; ++k) {                                     \
                        const uint pair = lane + 32u * k;                                   \
                        if (pair < pairs) {                                                 \
                            const uint c0 = 2u * pair, c1 = c0 + 1u;                        \
                            const float2 pm0 = float2(blkP[c0]), pm1 = float2(blkP[c1]);    \
                            const float k0 = (float)((blkBytes[c0 * bytesPerChan] >> shift) & mask) * pm0.x + pm0.y; \
                            const float k1 = (float)((blkBytes[c1 * bytesPerChan] >> shift) & mask) * pm1.x + pm1.y; \
                            partial = fma(q[k].x, k0, fma(q[k].y, k1, partial));            \
                        }                                                                   \
                    }                                                                       \
                }                                                                           \
                s[b] = (at0 + b < visible) ? (simd_sum(partial) * p.scale) : -INFINITY;     \
            }                                                                               \
            const float blockMax = max(max(s[0], s[1]), max(s[2], s[3]));                   \
            const float newMax = max(runningMax, blockMax);                                 \
            const float rescale = runningMax == newMax ? 1.0f                               \
                : (runningMax == -INFINITY ? 0.0f : exp(runningMax - newMax));              \
            float added = 0.0f, w[KIVI_SPLIT_POSITIONS];                                    \
            for (uint b = 0u; b < KIVI_SPLIT_POSITIONS; ++b) {                              \
                w[b] = exp(s[b] - newMax); added += w[b];                                   \
            }                                                                               \
            runningSum = fma(runningSum, rescale, added);                                   \
            for (uint k = 0u; k < trips; ++k) {                                             \
                const uint pair = lane + 32u * k;                                           \
                if (pair < pairs) {                                                         \
                    const uint g = (2u * pair) / KIVI_GROUP;                                \
                    float2 total = acc[k] * rescale;                                        \
                    for (uint b = 0u; b < KIVI_SPLIT_POSITIONS; ++b) {                      \
                        const uint slot = slots[b];                                         \
                        const float2 pm = float2(vParams[(ulong)slot * headGroups + g]);    \
                        device const uchar *vp = vPacked + (ulong)slot * bytesPerValHead;   \
                        float v0, v1;                                                       \
                        if ((BITS) == 4u) {                                                 \
                            const uchar bv = vp[pair];                                      \
                            v0 = (float)(bv & 0x0Fu) * pm.x + pm.y;                         \
                            v1 = (float)((bv >> 4u) & 0x0Fu) * pm.x + pm.y;                 \
                        } else {                                                            \
                            const uchar bv = vp[pair / 2u];                                 \
                            const uint sh = (pair % 2u) * 4u;                               \
                            v0 = (float)((bv >> sh) & 0x03u) * pm.x + pm.y;                 \
                            v1 = (float)((bv >> (sh + 2u)) & 0x03u) * pm.x + pm.y;          \
                        }                                                                   \
                        total = fma(float2(w[b]), float2(v0, v1), total);                   \
                    }                                                                       \
                    acc[k] = total;                                                         \
                }                                                                           \
            }                                                                               \
            runningMax = newMax;                                                            \
        }                                                                                   \
        for (uint k = 0u; k < trips; ++k) {                                                 \
            const uint pair = lane + 32u * k;                                               \
            if (pair < pairs) {                                                             \
                accumulators[sg * hd + 2u * pair] = acc[k].x;                               \
                accumulators[sg * hd + 2u * pair + 1u] = acc[k].y;                          \
            }                                                                               \
        }                                                                                   \
        if (lane == 0u) { maxima[sg] = runningMax; sums[sg] = runningSum; }                 \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
                                                                                            \
        float peak = -INFINITY;                                                             \
        for (uint s = 0u; s < KIVI_SPLIT_SIMDGROUPS; ++s) peak = max(peak, maxima[s]);      \
        float denom = 0.0f;                                                                 \
        for (uint s = 0u; s < KIVI_SPLIT_SIMDGROUPS; ++s)                                   \
            denom += (maxima[s] == -INFINITY) ? 0.0f : sums[s] * exp(maxima[s] - peak);     \
        const float norm = denom > 0.0f ? (1.0f / denom) : 0.0f;                            \
        device float *o = out + (ulong)(token * p.headCount + head) * hd;                   \
        for (uint i = tid; i < hd; i += KIVI_SPLIT_THREADS) {                               \
            float total = 0.0f;                                                             \
            for (uint s = 0u; s < KIVI_SPLIT_SIMDGROUPS; ++s) {                             \
                if (maxima[s] == -INFINITY) { continue; }                                   \
                total = fma(accumulators[s * hd + i], exp(maxima[s] - peak), total);        \
            }                                                                               \
            o[i] = total * norm;                                                            \
        }                                                                                   \
    }

ATTENTION_SPLIT_KIVI_KERNEL(attention_split_kivi4, 4u)
ATTENTION_SPLIT_KIVI_KERNEL(attention_split_kivi2, 2u)

// MARK: - Hardware simdgroup_float8x8 MMA FlashAttention for KIVI prefill (`attention_flash_kivi4`, `attention_flash_kivi2`)
//
// Each 256-thread threadgroup (8 simdgroups, `sg = 0..7`) computes 8 query rows (`qBase = tg.y * 8 ..< qBase + 8`)
// for one head in 26.3 KiB of threadgroup SRAM with zero FP16 narrowing on Q/K/V/P:
//   1. Cooperative KIVI4/KIVI2 dequantisation of `tileKV` (32 for hd<=64, 16 for hd<=128, 8 for hd<=256) into `kTile`/`vTile` (`float`).
//   2. `Q * K^T` on Apple Silicon hardware `simdgroup_float8x8` MMA units (`sg < tileKV / 8`).
//   3. Warp-parallel online softmax (`sg = 0..7`, 1 simdgroup/row: 1 `simd_max` + 1 `simd_sum`, zero inner loop).
//   4. `P * V` on `simdgroup_float8x8` MMA units directly into register-resident `simdgroup_float8x8 oAcc[4]`,
//      with diagonal-matrix MMA rescaling skipped whenever `minAlpha == 1.0f`.

#define ATTENTION_FLASH_KIVI_KERNEL(name, BITS)                                             \
    kernel void name(                                                                       \
        device const float *queries [[buffer(0)]],                                          \
        device const uchar *keyArena [[buffer(1)]],                                         \
        device const uchar *valArena [[buffer(2)]],                                         \
        device float *out [[buffer(3)]],                                                    \
        constant AttentionParams &p [[buffer(4)]],                                          \
        uint3 tg [[threadgroup_position_in_grid]],                                          \
        uint tid [[thread_index_in_threadgroup]],                                           \
        uint lane [[thread_index_in_simdgroup]],                                            \
        uint sg [[simdgroup_index_in_threadgroup]]) {                                       \
        constexpr uint vpb = 8u / (BITS), mask = (1u << (BITS)) - 1u;                       \
        const uint head = tg.x, qBase = tg.y * 8u, cap = p.capacity;                        \
        const uint hd = KIVI_HEAD > 0u ? KIVI_HEAD : p.headDimension;                       \
        const uint kvHead = head / max(p.headCount / p.keyValueHeadCount, 1u);              \
        const uint headGroups = hd / KIVI_GROUP, slotBlocks = (cap + KIVI_GROUP - 1u) / KIVI_GROUP; \
        const uint totalPlanes = max(p.layerCount, p.layer + 1u) * p.keyValueHeadCount;     \
        const uint plane = p.layer * p.keyValueHeadCount + kvHead;                          \
        const uint bytesPerChan = KIVI_GROUP / vpb, bytesPerValHead = hd / vpb;             \
                                                                                            \
        const KIVIKeyPlaneConst kp = KIVIKeyPlaneConst::resolve(keyArena, totalPlanes, slotBlocks, hd, bytesPerChan, plane); \
        device const uchar *kPacked = kp.packed; device const half2 *kParams = kp.params;   \
        device const half *kRes = (device const half *)kp.res2; device const int *kOwn = kp.owners; \
        const KIVIValPlaneConst vp0 = KIVIValPlaneConst::resolve(valArena, totalPlanes, cap, bytesPerValHead, headGroups, plane); \
        device const uchar *vPacked = vp0.packed; device const half2 *vParams = vp0.params; \
                                                                                            \
        alignas(16) threadgroup float qTile[8u * 256u];                                     \
        alignas(16) threadgroup float kTile[2048];                                          \
        alignas(16) threadgroup float vTile[2048];                                          \
        alignas(16) threadgroup float scores[8u * 32u];                                     \
        alignas(16) threadgroup float weights[8u * 32u];                                    \
        alignas(16) threadgroup float diagMat[64];                                          \
        threadgroup float rowAlpha[8];                                                      \
                                                                                            \
        /* Cooperatively stage 8 query rows into `qTile[8 x hd]` as exact `float` once per TG. */ \
        const uint qElems = 8u * hd;                                                        \
        for (uint idx = tid; idx < qElems; idx += 256u) {                                   \
            const uint r = idx / hd, c = idx - r * hd;                                      \
            const uint tok = qBase + r;                                                     \
            qTile[idx] = tok < p.tokenCount                                                 \
                ? queries[((ulong)tok * p.headCount + head) * hd + c] : 0.0f;               \
        }                                                                                   \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
                                                                                            \
        const uint numColBlocks = hd / 8u;                                                  \
        simdgroup_float8x8 oAcc[4];                                                         \
        _Pragma("clang loop unroll(full)")                                                  \
        for (uint c = 0u; c < 4u; ++c) {                                                    \
            oAcc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);                      \
        }                                                                                   \
                                                                                            \
        const uint basePast = p.length - p.tokenCount;                                      \
        const uint firstVisible = p.bidirectional != 0u                                     \
            ? p.length : min(p.length, qBase + basePast + 1u);                              \
        const uint lastTok = min(p.tokenCount - 1u, qBase + 7u);                            \
        const uint maxVisible = p.bidirectional != 0u                                       \
            ? p.length : min(p.length, lastTok + basePast + 1u);                            \
        const uint rowTok = qBase + sg;                                                     \
        const bool rowValid = rowTok < p.tokenCount;                                        \
        const uint rowVisible = p.bidirectional != 0u                                       \
            ? p.length : min(p.length, rowTok + basePast + 1u);                             \
        const uint minStart = (p.slidingWindow > 0u && firstVisible > p.slidingWindow)      \
            ? (firstVisible - p.slidingWindow) : 0u;                                        \
        const uint rowWinStart = (p.slidingWindow > 0u && rowVisible > p.slidingWindow)     \
            ? (rowVisible - p.slidingWindow) : 0u;                                          \
        const uint tileKV = min(32u, (2048u / hd) & ~7u);                                   \
                                                                                            \
        float m = -INFINITY, l = 0.0f;                                                      \
        for (uint kvBase = minStart; kvBase < maxVisible; kvBase += tileKV) {               \
            const uint tileLen = min(tileKV, maxVisible - kvBase);                          \
            const uint padLen = (tileLen + 7u) & ~7u;                                       \
            const uint keyBlocks = padLen / 8u;                                             \
            const uint totalElems = padLen * hd;                                            \
            for (uint idx = tid; idx < totalElems; idx += 256u) {                           \
                const uint j = idx / hd;                                                    \
                const uint c = idx - j * hd;                                                \
                if (j >= tileLen) {                                                         \
                    kTile[idx] = 0.0f;                                                      \
                    vTile[idx] = 0.0f;                                                      \
                    continue;                                                               \
                }                                                                           \
                uint slot = p.start + kvBase + j; if (slot >= cap) { slot -= cap; }         \
                const uint inBlk = slot % KIVI_GROUP;                                       \
                float kVal;                                                                 \
                if (kOwn[inBlk] == (int)slot) {                                             \
                    kVal = (float)kRes[(ulong)inBlk * hd + c];                              \
                } else {                                                                    \
                    const uint blk = slot / KIVI_GROUP;                                     \
                    const uint byteIdx = inBlk / vpb, shift = (inBlk % vpb) * (BITS);       \
                    const half2 pm = kParams[(ulong)blk * hd + c];                          \
                    const uchar qb = kPacked[((ulong)blk * hd + c) * bytesPerChan + byteIdx]; \
                    kVal = (float)((qb >> shift) & mask) * (float)pm.x + (float)pm.y;       \
                }                                                                           \
                kTile[idx] = kVal;                                                          \
                const uint g = c / KIVI_GROUP;                                              \
                const half2 vpm = vParams[(ulong)slot * headGroups + g];                    \
                const uint vByte = c / vpb, vShift = (c % vpb) * (BITS);                    \
                const uchar vqb = vPacked[(ulong)slot * bytesPerValHead + vByte];           \
                vTile[idx] = (float)((vqb >> vShift) & mask) * (float)vpm.x + (float)vpm.y; \
            }                                                                               \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                \
                                                                                            \
            /* Stage 1: Q * K^T via hardware simdgroup_float8x8 MMA. */                     \
            if (sg < keyBlocks) {                                                           \
                simdgroup_float8x8 sAcc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);  \
                const uint kRowOff = sg * 8u * hd;                                          \
                for (uint e = 0u; e < hd; e += 8u) {                                        \
                    simdgroup_float8x8 qFrag, kFrag;                                        \
                    simdgroup_load(qFrag, qTile + e, hd);                                   \
                    simdgroup_load(kFrag, kTile + kRowOff + e, hd, ulong2(0, 0), true);     \
                    simdgroup_multiply_accumulate(sAcc, qFrag, kFrag, sAcc);                \
                }                                                                           \
                simdgroup_store(sAcc, scores + sg * 8u, 32u);                               \
            }                                                                               \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                \
                                                                                            \
            /* Stage 2: Warp-parallel online softmax (1 simdgroup per query row `sg`). */   \
            const uint pos = kvBase + lane;                                                 \
            const bool activeKey = rowValid && (lane < tileLen)                             \
                && (pos >= rowWinStart) && (pos < rowVisible);                              \
            const float sVal = activeKey ? (scores[sg * 32u + lane] * p.scale) : -INFINITY; \
            const float peak = simd_max(sVal);                                              \
            const float mNew = max(m, peak);                                                \
            const float anchor = (mNew == -INFINITY) ? 0.0f : mNew;                         \
            const float alpha = (m == -INFINITY) ? 1.0f : exp(m - anchor);                  \
            const float wVal = activeKey ? exp(sVal - anchor) : 0.0f;                       \
            const float rowSum = simd_sum(wVal);                                            \
            l = fma(l, alpha, rowSum);                                                      \
            m = mNew;                                                                       \
            weights[sg * 32u + lane] = wVal;                                                \
            if (lane == 0u) { rowAlpha[sg] = alpha; }                                       \
            if (lane < 8u) { diagMat[sg * 8u + lane] = (lane == sg) ? alpha : 0.0f; }       \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                \
                                                                                            \
            /* Stage 3: P * V via hardware simdgroup_float8x8 MMA into `oAcc` registers. */ \
            const float minAlpha = min(                                                     \
                min(min(rowAlpha[0], rowAlpha[1]), min(rowAlpha[2], rowAlpha[3])),          \
                min(min(rowAlpha[4], rowAlpha[5]), min(rowAlpha[6], rowAlpha[7])));         \
            const bool needScale = (minAlpha < 1.0f);                                       \
            simdgroup_float8x8 dMat;                                                        \
            if (needScale) { simdgroup_load(dMat, diagMat, 8u); }                           \
            simdgroup_float8x8 pFrag[4];                                                    \
            for (uint jb = 0u; jb < keyBlocks; ++jb) {                                      \
                simdgroup_load(pFrag[jb], weights + jb * 8u, 32u);                          \
            }                                                                               \
            for (uint c = 0u; c < 4u; ++c) {                                                \
                const uint colBlock = sg + c * 8u;                                          \
                if (colBlock >= numColBlocks) { break; }                                    \
                if (needScale) {                                                            \
                    simdgroup_float8x8 rescaled;                                            \
                    simdgroup_multiply(rescaled, dMat, oAcc[c]);                            \
                    oAcc[c] = rescaled;                                                     \
                }                                                                           \
                const uint col = colBlock * 8u;                                             \
                for (uint jb = 0u; jb < keyBlocks; ++jb) {                                  \
                    simdgroup_float8x8 vFrag;                                               \
                    simdgroup_load(vFrag, vTile + jb * 8u * hd + col, hd);                  \
                    simdgroup_multiply_accumulate(oAcc[c], pFrag[jb], vFrag, oAcc[c]);      \
                }                                                                           \
            }                                                                               \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                \
        }                                                                                   \
                                                                                            \
        /* Final normalisation via diagonal MMA + store out (reuse `kTile` as float stage). */ \
        const float invL = l > 0.0f ? (1.0f / l) : 0.0f;                                    \
        if (lane < 8u) { diagMat[sg * 8u + lane] = (lane == sg) ? invL : 0.0f; }            \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
        simdgroup_float8x8 dNorm;                                                           \
        simdgroup_load(dNorm, diagMat, 8u);                                                 \
        for (uint c = 0u; c < 4u; ++c) {                                                    \
            const uint colBlock = sg + c * 8u;                                              \
            if (colBlock >= numColBlocks) { break; }                                        \
            simdgroup_float8x8 normFrag;                                                    \
            simdgroup_multiply(normFrag, dNorm, oAcc[c]);                                   \
            simdgroup_store(normFrag, kTile + colBlock * 8u, hd);                           \
        }                                                                                   \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
        for (uint idx = tid; idx < qElems; idx += 256u) {                                   \
            const uint r = idx / hd, c = idx - r * hd;                                      \
            const uint tok = qBase + r;                                                     \
            if (tok < p.tokenCount) {                                                       \
                out[((ulong)tok * p.headCount + head) * hd + c] = kTile[idx];               \
            }                                                                               \
        }                                                                                   \
    }

ATTENTION_FLASH_KIVI_KERNEL(attention_flash_kivi4, 4u)
ATTENTION_FLASH_KIVI_KERNEL(attention_flash_kivi2, 2u)
