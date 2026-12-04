// Flash-Decoding split-K attention (`flash_decode_f16`, `flash_decode_f32`, `flash_decode_combine`,
// Dao et al., 2023): partitions the visible KV ring across `splitCount` (`tg.z`) threadgroups per
// `(head, token)` so few-head GQA/MQA models at 2K–32K context saturate all GPU cores instead of
// leaving 6–12 of 16 M3 Pro/Max cores idle.
#include <metal_stdlib>
#include "AttentionParams.h"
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
        const ulong plane =                                                         \
            (ulong)(p.layer * p.keyValueHeadCount + kvHead) * p.capacity * stridePairs; \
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
