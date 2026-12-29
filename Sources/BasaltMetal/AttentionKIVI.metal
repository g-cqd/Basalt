// Asymmetric KIVI 4-bit / 2-bit KV-cache kernels (`QuantisationScheme.kivi4` and `.kivi2`,
// Liu et al., ICML 2024): per-channel 32-slot key blocks + exact 32-slot FP16 residual ring,
// and per-token 32-element value groups.
#include <metal_stdlib>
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
                    const half scaleH = (half)(max(exactHi - minF, max(hi - lo, 0.0f)) / maxCode); \
                    const float scaleF = (float)scaleH, inv = scaleF > 0.0f ? (1.0f / scaleF) : 0.0f; \
                    vParams[((ulong)plane * cap + slot) * headGroups + g] = half2(scaleH, minH); \
                    device uchar *dst = vPacked + ((ulong)plane * cap + slot) * bytesPerValHead + g * bytesPerChan; \
                    for (uint b = 0u; b < bytesPerChan; ++b) {                              \
                        uchar byteVal = 0u;                                                 \
                        for (uint s = 0u; s < vpb; ++s) {                                   \
                            const float q = round((values[gStart + b * vpb + s] - minF) * inv); \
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
                        const half scaleH = (half)(max(exactHi - minF, max(hi - lo, 0.0f)) / maxCode); \
                        const float scaleF = (float)scaleH, inv = scaleF > 0.0f ? (1.0f / scaleF) : 0.0f; \
                        ka.params[((ulong)plane * slotBlocks + blk) * dim + c] = half2(scaleH, minH); \
                        device uchar *dst = ka.packed + (((ulong)plane * slotBlocks + blk) * dim + c) * bytesPerChan; \
                        for (uint b = 0u; b < bytesPerChan; ++b) {                          \
                            uchar byteVal = 0u;                                             \
                            for (uint sub = 0u; sub < vpb; ++sub) {                         \
                                const uint s = b * vpb + sub;                               \
                                uint code = 0u;                                             \
                                if (s < blkLen) {                                           \
                                    const float v = (float)ka.residual[((ulong)plane * KIVI_GROUP + s) * dim + c]; \
                                    code = (uint)clamp(round((v - minF) * inv), 0.0f, maxCode); \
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

// MARK: - Tiled 8-query-per-TG FlashAttention for KIVI prefill (`attention_flash_kivi4`, `attention_flash_kivi2`)
//
// Each of the 8 simdgroups (`sg = 0..7`, 256 threads total) owns one query row `token = tg.y * 8 + sg` while
// all 256 threads cooperatively dequantise `tileKV` (32 for hd<=128, 16 for hd=256) K/V slots into 16 KiB of
// threadgroup SRAM — cutting KIVI4/KIVI2 DRAM reads by 8x during prefill with zero cross-simdgroup barriers.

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
        const uint head = tg.x, qBase = tg.y * 8u, token = qBase + sg, cap = p.capacity;    \
        const bool validQ = token < p.tokenCount;                                           \
        const uint hd = KIVI_HEAD > 0u ? KIVI_HEAD : p.headDimension;                       \
        const uint pairs = hd / 2u, trips = (pairs + 31u) / 32u;                            \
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
        threadgroup half kTile[4096];                                                       \
        threadgroup half vTile[4096];                                                       \
                                                                                            \
        float2 q[KIVI_MAX_TRIPS], acc[KIVI_MAX_TRIPS];                                      \
        if (validQ) {                                                                       \
            device const float2 *query2 = (device const float2 *)(queries + (ulong)(token * p.headCount + head) * hd); \
            for (uint k = 0u; k < trips; ++k) {                                             \
                const uint pair = lane + 32u * k;                                           \
                q[k] = pair < pairs ? query2[pair] : float2(0.0f);                          \
                acc[k] = float2(0.0f);                                                      \
            }                                                                               \
        }                                                                                   \
                                                                                            \
        const uint basePast = p.length - p.tokenCount;                                      \
        const uint firstVisible = p.bidirectional != 0u                                     \
            ? p.length : min(p.length, qBase + basePast + 1u);                              \
        const uint lastTok = min(p.tokenCount - 1u, qBase + 7u);                            \
        const uint maxVisible = p.bidirectional != 0u                                       \
            ? p.length : min(p.length, lastTok + basePast + 1u);                            \
        const uint visible = p.bidirectional != 0u                                          \
            ? p.length : min(p.length, token + basePast + 1u);                              \
        const uint minStart = (p.slidingWindow > 0u && firstVisible > p.slidingWindow)      \
            ? (firstVisible - p.slidingWindow) : 0u;                                        \
        const uint winStart = (p.slidingWindow > 0u && visible > p.slidingWindow)           \
            ? (visible - p.slidingWindow) : 0u;                                             \
        const uint tileKV = min(32u, 4096u / hd);                                           \
                                                                                            \
        float m = -INFINITY, l = 0.0f;                                                      \
        for (uint kvBase = minStart; kvBase < maxVisible; kvBase += tileKV) {               \
            const uint tileLen = min(tileKV, maxVisible - kvBase);                          \
            const uint totalElems = tileLen * hd;                                           \
            for (uint idx = tid; idx < totalElems; idx += 256u) {                           \
                const uint j = idx / hd;                                                    \
                const uint c = idx - j * hd;                                                \
                uint slot = p.start + kvBase + j; if (slot >= cap) { slot -= cap; }         \
                const uint inBlk = slot % KIVI_GROUP;                                       \
                half kVal;                                                                  \
                if (kOwn[inBlk] == (int)slot) {                                             \
                    kVal = kRes[(ulong)inBlk * hd + c];                                     \
                } else {                                                                    \
                    const uint blk = slot / KIVI_GROUP;                                     \
                    const uint byteIdx = inBlk / vpb, shift = (inBlk % vpb) * (BITS);       \
                    const half2 pm = kParams[(ulong)blk * hd + c];                          \
                    const uchar qb = kPacked[((ulong)blk * hd + c) * bytesPerChan + byteIdx]; \
                    kVal = (half)((float)((qb >> shift) & mask) * (float)pm.x + (float)pm.y); \
                }                                                                           \
                kTile[idx] = kVal;                                                          \
                const uint g = c / KIVI_GROUP;                                              \
                const half2 vpm = vParams[(ulong)slot * headGroups + g];                    \
                const uint vByte = c / vpb, vShift = (c % vpb) * (BITS);                    \
                const uchar vqb = vPacked[(ulong)slot * bytesPerValHead + vByte];           \
                vTile[idx] = (half)((float)((vqb >> vShift) & mask) * (float)vpm.x + (float)vpm.y); \
            }                                                                               \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                \
            if (validQ) {                                                                   \
                const uint jStart = (winStart > kvBase) ? min(tileLen, winStart - kvBase) : 0u; \
                const uint jEnd = (visible > kvBase) ? min(tileLen, visible - kvBase) : 0u; \
                for (uint j = jStart; j < jEnd; ++j) {                                      \
                    threadgroup const half2 *kRow = (threadgroup const half2 *)(kTile + j * hd); \
                    float partial = 0.0f;                                                   \
                    _Pragma("unroll")                                                       \
                    for (uint k = 0u; k < trips; ++k) {                                     \
                        const uint pair = lane + 32u * k;                                   \
                        if (pair < pairs) {                                                 \
                            const float2 kv = float2(kRow[pair]);                           \
                            partial = fma(q[k].x, kv.x, fma(q[k].y, kv.y, partial));        \
                        }                                                                   \
                    }                                                                       \
                    const float score = simd_sum(partial) * p.scale;                        \
                    const float mNew = max(m, score);                                       \
                    const float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);            \
                    const float beta = exp(score - mNew);                                   \
                    l = fma(l, alpha, beta);                                                \
                    m = mNew;                                                               \
                    threadgroup const half2 *vRow = (threadgroup const half2 *)(vTile + j * hd); \
                    _Pragma("unroll")                                                       \
                    for (uint k = 0u; k < trips; ++k) {                                     \
                        const uint pair = lane + 32u * k;                                   \
                        if (pair < pairs) {                                                 \
                            acc[k] = fma(acc[k], alpha, float2(beta) * float2(vRow[pair])); \
                        }                                                                   \
                    }                                                                       \
                }                                                                           \
            }                                                                               \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                \
        }                                                                                   \
        if (validQ) {                                                                       \
            const float invL = l > 0.0f ? (1.0f / l) : 0.0f;                                \
            device float2 *oPtr = (device float2 *)(out + (ulong)(token * p.headCount + head) * hd); \
            for (uint k = 0u; k < trips; ++k) {                                             \
                const uint pair = lane + 32u * k;                                           \
                if (pair < pairs) { oPtr[pair] = acc[k] * invL; }                           \
            }                                                                               \
        }                                                                                   \
    }

ATTENTION_FLASH_KIVI_KERNEL(attention_flash_kivi4, 4u)
ATTENTION_FLASH_KIVI_KERNEL(attention_flash_kivi2, 2u)
