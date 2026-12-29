// Flash-Decoding split-K attention (`flash_decode_f16`, `flash_decode_f32`, `flash_decode_combine`,
// Dao et al., 2023): partitions the visible KV ring across `splitCount` (`tg.z`) threadgroups per
// `(head, token)` so few-head GQA/MQA models at 2K–32K context saturate all GPU cores instead of
// leaving 6–12 of 16 M3 Pro/Max cores idle.
#include <metal_stdlib>
#include "AttentionParams.h"
#include "Rotary.h"
using namespace metal;

#define FD_THREADS 256u
#define FD_SIMDGROUPS 8u
#define FD_POSITIONS 4u
#define FD_MAX_TRIPS 8u

constant uint FD_HEAD [[function_constant(3)]];

/// Stage 1: threadgroup `(head = tg.x, token = tg.y, split = tg.z)` reduces slice
/// `[sliceStart ..< sliceEnd)` of the visible KV ring and writes `(max, sum, unnormalised output[hd])`
/// to `partials[(((token * headCount + head) * splitCount) + split) * (hd + 2)]`.
#define FLASH_DECODE_SPLIT_KERNEL(name, type, type2)                                \
    kernel void name(                                                               \
        device const float *queries [[buffer(0)]],                                  \
        device const type *keyStore [[buffer(1)]],                                  \
        device const type *valueStore [[buffer(2)]],                                \
        device float *partials [[buffer(3)]],                                       \
        constant AttentionParams &p [[buffer(4)]],                                  \
        threadgroup float *scratch [[threadgroup(0)]],                              \
        uint3 tg [[threadgroup_position_in_grid]],                                  \
        uint tid [[thread_index_in_threadgroup]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                    \
        uint sg [[simdgroup_index_in_threadgroup]]) {                               \
        const uint head = tg.x, token = tg.y, split = tg.z;                         \
        const uint splits = max(p.splitCount, 1u);                                  \
        const uint hd = FD_HEAD > 0u ? FD_HEAD : p.headDimension;                   \
        if (head >= p.headCount || token >= p.tokenCount || split >= splits) return;\
        const uint pairs = hd / 2u, trips = (pairs + 31u) / 32u;                    \
        const uint kvHead = head / (p.headCount / p.keyValueHeadCount);             \
        const uint visible = p.bidirectional != 0u                                  \
            ? p.length : min(p.length, token + (p.length - p.tokenCount) + 1u);     \
        const uint windowStart = (p.bidirectional == 0u && p.slidingWindow > 0u     \
            && visible > p.slidingWindow) ? (visible - p.slidingWindow) : 0u;       \
        const uint activeLen = visible - windowStart;                               \
        const uint chunk = ((activeLen + splits - 1u) / splits + 3u) & ~3u;         \
        const uint sliceStart = min(windowStart + split * chunk, visible);          \
        const uint sliceEnd = min(sliceStart + chunk, visible);                     \
                                                                                    \
        device float *dst = partials                                                \
            + (((ulong)(token * p.headCount + head) * splits + split) * (hd + 2u)); \
        if (sliceStart >= sliceEnd) {                                               \
            if (tid == 0u) { dst[0] = -INFINITY; dst[1] = 0.0f; }                   \
            for (uint i = tid; i < hd; i += FD_THREADS) { dst[2u + i] = 0.0f; }     \
            return;                                                                 \
        }                                                                           \
                                                                                    \
        threadgroup float *accumulators = scratch;                                  \
        threadgroup float *maxima = accumulators + FD_SIMDGROUPS * hd;              \
        threadgroup float *sums = maxima + FD_SIMDGROUPS;                           \
                                                                                    \
        device const float2 *query2 =                                               \
            (device const float2 *)(queries + (token * p.headCount + head) * hd);   \
        float2 q[FD_MAX_TRIPS], acc[FD_MAX_TRIPS];                                  \
        for (uint k = 0u; k < trips; ++k) {                                         \
            const uint pair = lane + 32u * k;                                       \
            q[k] = pair < pairs ? query2[pair] : float2(0.0f);                      \
            acc[k] = float2(0.0f);                                                  \
        }                                                                           \
                                                                                    \
        const uint stridePairs =                                                    \
            (p.cacheHeadStride != 0u ? p.cacheHeadStride : hd) / 2u;                \
        const ulong layerBase =                                                     \
            p.layerSlotOffset != 0u ? (ulong)p.layerSlotOffset                      \
                                    : (ulong)p.layer * p.capacity;                  \
        const ulong plane =                                                         \
            (layerBase * p.keyValueHeadCount + (ulong)kvHead * p.capacity)          \
                * stridePairs;                                                      \
        device const type2 *keys2 = (device const type2 *)keyStore + plane;         \
        device const type2 *values2 = (device const type2 *)valueStore + plane;     \
        float runningMax = -INFINITY, runningSum = 0.0f;                            \
        for (uint at0 = sliceStart + sg * FD_POSITIONS; at0 < sliceEnd;             \
             at0 += FD_SIMDGROUPS * FD_POSITIONS) {                                 \
            uint slots[FD_POSITIONS];                                               \
            float s[FD_POSITIONS];                                                  \
            for (uint b = 0u; b < FD_POSITIONS; ++b) {                              \
                const uint at = min(at0 + b, sliceEnd - 1u);                        \
                uint slot = p.start + at;                                           \
                if (slot >= p.capacity) { slot -= p.capacity; }                     \
                slots[b] = slot;                                                    \
            }                                                                       \
            for (uint b = 0u; b < FD_POSITIONS; ++b) {                              \
                device const type2 *key = keys2 + (ulong)slots[b] * stridePairs;    \
                float partial = 0.0f;                                               \
                for (uint k = 0u; k < trips; ++k) {                                 \
                    const uint pair = lane + 32u * k;                               \
                    if (pair < pairs) {                                             \
                        const float2 kv = float2(key[pair]);                        \
                        partial = fma(q[k].x, kv.x, fma(q[k].y, kv.y, partial));    \
                    }                                                               \
                }                                                                   \
                const float scored = simd_sum(partial) * p.scale;                   \
                s[b] = (at0 + b < sliceEnd) ? scored : -INFINITY;                   \
            }                                                                       \
            const float blockMax = max(max(s[0], s[1]), max(s[2], s[3]));           \
            const float newMax = max(runningMax, blockMax);                         \
            const float rescale = runningMax == newMax ? 1.0f                       \
                : (runningMax == -INFINITY ? 0.0f : exp(runningMax - newMax));      \
            float added = 0.0f, w[FD_POSITIONS];                                    \
            for (uint b = 0u; b < FD_POSITIONS; ++b) {                              \
                w[b] = exp(s[b] - newMax); added += w[b];                           \
            }                                                                       \
            runningSum = fma(runningSum, rescale, added);                           \
            for (uint k = 0u; k < trips; ++k) {                                     \
                const uint pair = lane + 32u * k;                                   \
                if (pair < pairs) {                                                 \
                    float2 total = acc[k] * rescale;                                \
                    for (uint b = 0u; b < FD_POSITIONS; ++b) {                      \
                        const float2 vv = float2(values2[(ulong)slots[b] * stridePairs + pair]); \
                        total = fma(float2(w[b]), vv, total);                       \
                    }                                                               \
                    acc[k] = total;                                                 \
                }                                                                   \
            }                                                                       \
            runningMax = newMax;                                                    \
        }                                                                           \
        for (uint k = 0u; k < trips; ++k) {                                         \
            const uint pair = lane + 32u * k;                                       \
            if (pair < pairs) {                                                     \
                accumulators[sg * hd + 2u * pair] = acc[k].x;                       \
                accumulators[sg * hd + 2u * pair + 1u] = acc[k].y;                  \
            }                                                                       \
        }                                                                           \
        if (lane == 0u) { maxima[sg] = runningMax; sums[sg] = runningSum; }         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                            \
                                                                                    \
        float peak = -INFINITY;                                                     \
        for (uint s = 0u; s < FD_SIMDGROUPS; ++s) peak = max(peak, maxima[s]);      \
        float denom = 0.0f;                                                         \
        for (uint s = 0u; s < FD_SIMDGROUPS; ++s)                                   \
            denom += (maxima[s] == -INFINITY) ? 0.0f : sums[s] * exp(maxima[s] - peak); \
        if (tid == 0u) { dst[0] = peak; dst[1] = denom; }                           \
        for (uint i = tid; i < hd; i += FD_THREADS) {                               \
            float total = 0.0f;                                                     \
            for (uint s = 0u; s < FD_SIMDGROUPS; ++s) {                             \
                if (maxima[s] == -INFINITY) { continue; }                           \
                total = fma(accumulators[s * hd + i], exp(maxima[s] - peak), total);\
            }                                                                       \
            dst[2u + i] = total;                                                    \
        }                                                                           \
    }

FLASH_DECODE_SPLIT_KERNEL(flash_decode_f16, half, half2)
FLASH_DECODE_SPLIT_KERNEL(flash_decode_f32, float, float2)

/// Fused split-K Stage 1: absorbs Q RoPE + K RoPE + KV cache append + parallel split-K KV ring
/// reduction into ONE launch (eliminating standalone rope_apply and kv_append dispatches even when
/// flashDecodeSplits > 1). Race-free GQA: split == 0 writes K/V once per KV head and scores the
/// current token directly from registers while all splits read committed past slots [windowStart ..< pastEnd).
#define ATTENTION_FUSED_DECODE_SPLIT_KERNEL(name, type, type2)                      \
    kernel void name(                                                               \
        device const float *queries [[buffer(0)]],                                  \
        device const float *keys [[buffer(1)]],                                     \
        device const float *values [[buffer(2)]],                                   \
        device type *keyStore [[buffer(3)]],                                        \
        device type *valueStore [[buffer(4)]],                                      \
        device float *partials [[buffer(5)]],                                       \
        constant FusedDecodeAttentionParams &p [[buffer(6)]],                       \
        device const float *queryCos [[buffer(7)]],                                 \
        device const float *querySin [[buffer(8)]],                                 \
        device const float *keyCos [[buffer(9)]],                                   \
        device const float *keySin [[buffer(10)]],                                  \
        threadgroup float *scratch [[threadgroup(0)]],                              \
        uint3 tg [[threadgroup_position_in_grid]],                                  \
        uint tid [[thread_index_in_threadgroup]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                    \
        uint sg [[simdgroup_index_in_threadgroup]]) {                               \
        const uint head = tg.x, split = tg.z;                                       \
        const uint splits = max(p.splitCount, 1u);                                  \
        const uint hd = FD_HEAD > 0u ? FD_HEAD : p.headDimension;                   \
        if (head >= p.headCount || split >= splits) { return; }                     \
        const uint pairs = hd / 2u, trips = (pairs + 31u) / 32u;                    \
        const uint groupSize = p.headCount / p.keyValueHeadCount;                   \
        const uint kvHead = head / groupSize;                                       \
        const bool isKVWriter = (split == 0u && head == kvHead * groupSize);        \
        const bool interleaved = p.interleaved != 0u;                               \
                                                                                    \
        const uint visible = p.length;                                              \
        const uint pastEnd = visible > 0u ? (visible - 1u) : 0u;                    \
        const uint windowStart = (p.slidingWindow > 0u && visible > p.slidingWindow)\
            ? (visible - p.slidingWindow) : 0u;                                     \
        const uint pastLen = pastEnd > windowStart ? (pastEnd - windowStart) : 0u;  \
        const uint chunk = ((pastLen + splits - 1u) / splits + 3u) & ~3u;           \
        const uint sliceStart = min(windowStart + split * chunk, pastEnd);          \
        const uint sliceEnd = min(sliceStart + chunk, pastEnd);                     \
                                                                                    \
        device float *dst = partials + ((ulong)head * splits + split) * (hd + 2u);  \
        if (split > 0u && sliceStart >= sliceEnd) {                                 \
            if (tid == 0u) { dst[0] = -INFINITY; dst[1] = 0.0f; }                   \
            for (uint i = tid; i < hd; i += FD_THREADS) { dst[2u + i] = 0.0f; }     \
            return;                                                                 \
        }                                                                           \
                                                                                    \
        threadgroup float *accumulators = scratch;                                  \
        threadgroup float *maxima = accumulators + FD_SIMDGROUPS * hd;              \
        threadgroup float *sums = maxima + FD_SIMDGROUPS;                           \
                                                                                    \
        const uint qBase = head * hd;                                               \
        const uint qTab = p.queryTableOffset + qBase;                               \
        float2 q[FD_MAX_TRIPS], acc[FD_MAX_TRIPS];                                  \
        for (uint k = 0u; k < trips; ++k) {                                         \
            const uint pair = lane + 32u * k;                                       \
            acc[k] = float2(0.0f);                                                  \
            if (pair < pairs) {                                                     \
                const uint e0 = 2u * pair, e1 = e0 + 1u;                            \
                if (p.hasQueryRope != 0u) {                                         \
                    const RotaryPair r0 = rotary_pair(e0, hd, interleaved);         \
                    const float2 t0 = rotate_pair(                                  \
                        queries[qBase + r0.first], queries[qBase + r0.second],      \
                        queryCos[qTab + r0.angle], querySin[qTab + r0.angle]);      \
                    const float q0 = (e0 == r0.first) ? t0.x : t0.y;                \
                    const RotaryPair r1 = rotary_pair(e1, hd, interleaved);         \
                    const float2 t1 = rotate_pair(                                  \
                        queries[qBase + r1.first], queries[qBase + r1.second],      \
                        queryCos[qTab + r1.angle], querySin[qTab + r1.angle]);      \
                    const float q1 = (e1 == r1.first) ? t1.x : t1.y;                \
                    q[k] = float2(q0, q1);                                          \
                } else {                                                            \
                    q[k] = *(device const float2 *)(queries + qBase + e0);          \
                }                                                                   \
            } else {                                                                \
                q[k] = float2(0.0f);                                                \
            }                                                                       \
        }                                                                           \
                                                                                    \
        const uint stridePairs =                                                    \
            (p.cacheHeadStride != 0u ? p.cacheHeadStride : hd) / 2u;                \
        const ulong layerBase =                                                     \
            p.layerSlotOffset != 0u ? (ulong)p.layerSlotOffset                      \
                                    : (ulong)p.layer * p.capacity;                  \
        const ulong plane =                                                         \
            (layerBase * p.keyValueHeadCount + (ulong)kvHead * p.capacity)          \
                * stridePairs;                                                      \
        device type2 *keys2 = (device type2 *)keyStore + plane;                     \
        device type2 *values2 = (device type2 *)valueStore + plane;                 \
                                                                                    \
        float runningMax = -INFINITY, runningSum = 0.0f;                            \
        if (split == 0u && sg == 0u) {                                              \
            const uint kBase = kvHead * hd;                                         \
            const uint kTab = p.keyTableOffset + kBase;                             \
            float partialCur = 0.0f;                                                \
            float2 vCur[FD_MAX_TRIPS];                                              \
            for (uint k = 0u; k < trips; ++k) {                                     \
                const uint pair = lane + 32u * k;                                   \
                if (pair < pairs) {                                                 \
                    const uint e0 = 2u * pair, e1 = e0 + 1u;                        \
                    float2 kVal;                                                    \
                    if (p.hasKeyRope != 0u) {                                       \
                        const RotaryPair r0 = rotary_pair(e0, hd, interleaved);     \
                        const float2 t0 = rotate_pair(                              \
                            keys[kBase + r0.first], keys[kBase + r0.second],        \
                            keyCos[kTab + r0.angle], keySin[kTab + r0.angle]);      \
                        const float k0 = (e0 == r0.first) ? t0.x : t0.y;            \
                        const RotaryPair r1 = rotary_pair(e1, hd, interleaved);     \
                        const float2 t1 = rotate_pair(                              \
                            keys[kBase + r1.first], keys[kBase + r1.second],        \
                            keyCos[kTab + r1.angle], keySin[kTab + r1.angle]);      \
                        const float k1 = (e1 == r1.first) ? t1.x : t1.y;            \
                        kVal = float2(k0, k1);                                      \
                    } else {                                                        \
                        kVal = *(device const float2 *)(keys + kBase + e0);         \
                    }                                                               \
                    const float2 vRaw = *(device const float2 *)(values + kBase + e0); \
                    const type2 kStored = type2(kVal);                              \
                    const type2 vStored = type2(vRaw);                              \
                    if (isKVWriter) {                                               \
                        keys2[(ulong)p.appendSlot * stridePairs + pair] = kStored;  \
                        values2[(ulong)p.appendSlot * stridePairs + pair] = vStored;\
                    }                                                               \
                    const float2 kf = float2(kStored);                              \
                    vCur[k] = float2(vStored);                                      \
                    partialCur = fma(q[k].x, kf.x, fma(q[k].y, kf.y, partialCur));  \
                } else {                                                            \
                    vCur[k] = float2(0.0f);                                         \
                }                                                                   \
            }                                                                       \
            runningMax = simd_sum(partialCur) * p.scale;                            \
            runningSum = 1.0f;                                                      \
            for (uint k = 0u; k < trips; ++k) { acc[k] = vCur[k]; }                 \
        }                                                                           \
                                                                                    \
        for (uint at0 = sliceStart + sg * FD_POSITIONS; at0 < sliceEnd;             \
             at0 += FD_SIMDGROUPS * FD_POSITIONS) {                                 \
            uint slots[FD_POSITIONS];                                               \
            float s[FD_POSITIONS];                                                  \
            for (uint b = 0u; b < FD_POSITIONS; ++b) {                              \
                const uint at = min(at0 + b, sliceEnd - 1u);                        \
                uint slot = p.start + at;                                           \
                if (slot >= p.capacity) { slot -= p.capacity; }                     \
                slots[b] = slot;                                                    \
            }                                                                       \
            for (uint b = 0u; b < FD_POSITIONS; ++b) {                              \
                device const type2 *key = keys2 + (ulong)slots[b] * stridePairs;    \
                float partial = 0.0f;                                               \
                for (uint k = 0u; k < trips; ++k) {                                 \
                    const uint pair = lane + 32u * k;                               \
                    if (pair < pairs) {                                             \
                        const float2 kv = float2(key[pair]);                        \
                        partial = fma(q[k].x, kv.x, fma(q[k].y, kv.y, partial));    \
                    }                                                               \
                }                                                                   \
                const float scored = simd_sum(partial) * p.scale;                   \
                s[b] = (at0 + b < sliceEnd) ? scored : -INFINITY;                   \
            }                                                                       \
            const float blockMax = max(max(s[0], s[1]), max(s[2], s[3]));           \
            const float newMax = max(runningMax, blockMax);                         \
            const float rescale = runningMax == newMax ? 1.0f                       \
                : (runningMax == -INFINITY ? 0.0f : exp(runningMax - newMax));      \
            float added = 0.0f, w[FD_POSITIONS];                                    \
            for (uint b = 0u; b < FD_POSITIONS; ++b) {                              \
                w[b] = exp(s[b] - newMax); added += w[b];                           \
            }                                                                       \
            runningSum = fma(runningSum, rescale, added);                           \
            for (uint k = 0u; k < trips; ++k) {                                     \
                const uint pair = lane + 32u * k;                                   \
                if (pair < pairs) {                                                 \
                    float2 total = acc[k] * rescale;                                \
                    for (uint b = 0u; b < FD_POSITIONS; ++b) {                      \
                        const float2 vv = float2(values2[(ulong)slots[b] * stridePairs + pair]); \
                        total = fma(float2(w[b]), vv, total);                       \
                    }                                                               \
                    acc[k] = total;                                                 \
                }                                                                   \
            }                                                                       \
            runningMax = newMax;                                                    \
        }                                                                           \
        for (uint k = 0u; k < trips; ++k) {                                         \
            const uint pair = lane + 32u * k;                                       \
            if (pair < pairs) {                                                     \
                accumulators[sg * hd + 2u * pair] = acc[k].x;                       \
                accumulators[sg * hd + 2u * pair + 1u] = acc[k].y;                  \
            }                                                                       \
        }                                                                           \
        if (lane == 0u) { maxima[sg] = runningMax; sums[sg] = runningSum; }         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                            \
                                                                                    \
        const float laneMax = lane < FD_SIMDGROUPS ? maxima[lane] : -INFINITY;      \
        const float peak = simd_max(laneMax);                                       \
        const float laneWeight = (lane < FD_SIMDGROUPS && laneMax != -INFINITY)     \
            ? exp(laneMax - peak) : 0.0f;                                           \
        const float denom = simd_sum(                                               \
            lane < FD_SIMDGROUPS ? sums[lane] * laneWeight : 0.0f);                 \
        if (tid == 0u) { dst[0] = peak; dst[1] = denom; }                           \
        for (uint i = sg; i < hd; i += FD_SIMDGROUPS) {                             \
            const float contrib = lane < FD_SIMDGROUPS                              \
                ? accumulators[lane * hd + i] * laneWeight : 0.0f;                  \
            const float merged = simd_sum(contrib);                                 \
            if (lane == 0u) { dst[2u + i] = merged; }                               \
        }                                                                           \
    }

ATTENTION_FUSED_DECODE_SPLIT_KERNEL(attention_fused_decode_split_f16, half, half2)
ATTENTION_FUSED_DECODE_SPLIT_KERNEL(attention_fused_decode_split_f32, float, float2)

/// Stage 2: log-sum-exp combine across `0 ..< splitCount` per `(head = tg.x, token = tg.y)`.
kernel void flash_decode_combine(
    device const float *partials [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant AttentionParams &p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint head = tg.x, token = tg.y;
    const uint splits = max(p.splitCount, 1u), hd = p.headDimension;
    if (head >= p.headCount || token >= p.tokenCount) { return; }
    const uint stride = hd + 2u;
    device const float *base = partials + (ulong)(token * p.headCount + head) * splits * stride;

    float peak = -INFINITY;
    for (uint s = 0u; s < splits; ++s) { peak = max(peak, base[s * stride]); }
    float denom = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        const float m = base[s * stride];
        if (m != -INFINITY) { denom += base[s * stride + 1u] * exp(m - peak); }
    }
    const float norm = denom > 0.0f ? (1.0f / denom) : 0.0f;
    device float *dst = out + (ulong)(token * p.headCount + head) * hd;
    for (uint i = tid; i < hd; i += 64u) {
        float total = 0.0f;
        for (uint s = 0u; s < splits; ++s) {
            const float m = base[s * stride];
            if (m != -INFINITY) {
                total = fma(base[s * stride + 2u + i], exp(m - peak), total);
            }
        }
        dst[i] = total * norm;
    }
}
