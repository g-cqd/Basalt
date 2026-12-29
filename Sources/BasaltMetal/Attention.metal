// Append and reduction are separate dispatches because a dispatch has no global barrier: the boundary between them is what orders the plane write against its readers. A prompt chunk contracts on the matrix units instead (`Flash.metal`).
#include <metal_stdlib>
#include "AttentionParams.h"
#include "Rotary.h"
using namespace metal;

#define FUSED_THREADS 256
#define FUSED_SIMDGROUPS 8

/// Turns keys on the way in via the same `rotate_pair` `rope_apply` evaluates (same fp32 inputs, so the fold is exact). Planes are position-major: element-major would put warp-neighbour reads `capacity` elements apart.
#define APPEND_KERNEL(name, type)                                                   \
    kernel void name(                                                               \
        device const float *keys [[buffer(0)]],                                     \
        device const float *values [[buffer(1)]],                                   \
        device type *keyStore [[buffer(2)]],                                        \
        device type *valueStore [[buffer(3)]],                                      \
        constant CacheParams &p [[buffer(4)]],                                      \
        device const float *cosine [[buffer(5)]],                                   \
        device const float *sine [[buffer(6)]],                                     \
        uint gid [[thread_position_in_grid]]) {                                     \
        const uint width = p.headCount * p.headDimension;                           \
        if (gid >= p.tokenCount * width) { return; }                                \
        const uint token = gid / width;                                             \
        const uint rest = gid - token * width;                                      \
        const uint head = rest / p.headDimension;                                   \
        const uint element = rest - head * p.headDimension;                         \
        const uint slot = (p.slot + token) % p.capacity;                            \
        const uint stride = p.cacheHeadStride != 0u ? p.cacheHeadStride : p.headDimension; \
        const ulong layerBase =                                                     \
            p.layerSlotOffset != 0u ? (ulong)p.layerSlotOffset                      \
                                    : (ulong)p.layer * p.capacity;                  \
        const ulong offset =                                                        \
            (layerBase * p.headCount + (ulong)head * p.capacity + slot)             \
                * stride + element;                                                 \
        float key = keys[gid];                                                      \
        if (p.hasRope != 0) {                                                       \
            const uint base = gid - element;                                        \
            const uint table = p.tableOffset + base;                                \
            const RotaryPair pairing =                                              \
                rotary_pair(element, p.headDimension, p.interleaved != 0);          \
            const float2 turned = rotate_pair(                                      \
                keys[base + pairing.first], keys[base + pairing.second],            \
                cosine[table + pairing.angle], sine[table + pairing.angle]);        \
            key = element == pairing.first ? turned.x : turned.y;                   \
        }                                                                           \
        keyStore[offset] = (type)key;                                               \
        valueStore[offset] = (type)values[gid];                                     \
    }

APPEND_KERNEL(kv_append_f16, half)
APPEND_KERNEL(kv_append_f32, float)

/// Index 1, not 0: `Flash.metal` already holds `function_constant(0)`, and the index namespace is per library, not per file.
constant uint SPLIT_HEAD [[function_constant(1)]];

/// Compile-time, never a runtime knob: a runtime trip count leaves the unrolled loops with runtime exits and spills the register arrays to stack -- measured 2.9x slower.
#ifndef SPLIT_POSITIONS
#define SPLIT_POSITIONS 4
#endif
/// A lane owns element pairs `lane + 32k`, so eight slots reach a head dimension of 512 (Gemma 4 global layers).
#define SPLIT_MAX_TRIPS 8

/// One threadgroup per (token, query head), accumulator in registers, walking the whole visible ring itself: chunked splits feeding a combine launch measured 1.01-1.13x slower at every width once the accumulator was in registers.
/// `SPLIT_POSITIONS` positions scored per pass so the rescale and its `exp` are paid per pass, not per position. Causality is a bound on the walk (row `r` sees indices at or before `length - tokens + r`), not a mask.
#define ATTENTION_SPLIT2_KERNEL(name, type, type2)                                  \
    kernel void name(                                                               \
        device const float *queries [[buffer(0)]],                                  \
        device const type *keyStore [[buffer(1)]],                                  \
        device const type *valueStore [[buffer(2)]],                                \
        device float *out [[buffer(3)]],                                            \
        constant AttentionParams &p [[buffer(4)]],                                  \
        threadgroup float *scratch [[threadgroup(0)]],                              \
        uint3 tg [[threadgroup_position_in_grid]],                                  \
        uint tid [[thread_index_in_threadgroup]],                                   \
        uint lane [[thread_index_in_simdgroup]],                                    \
        uint sg [[simdgroup_index_in_threadgroup]]) {                               \
        const uint head = tg.x, token = tg.y;                                       \
        const uint hd = SPLIT_HEAD;                                                 \
        const uint pairs = hd / 2u;                                                 \
        const uint trips = (pairs + 31u) / 32u;                                     \
        const uint kvHead = head / (p.headCount / p.keyValueHeadCount);             \
        threadgroup float *accumulators = scratch;                                  \
        threadgroup float *maxima = accumulators + FUSED_SIMDGROUPS * hd;           \
        threadgroup float *sums = maxima + FUSED_SIMDGROUPS;                        \
                                                                                    \
        const uint queryBase = (token * p.headCount + head) * hd;                   \
        device const float2 *query2 = (device const float2 *)(queries + queryBase); \
        float2 q[SPLIT_MAX_TRIPS];                                                  \
        float2 acc[SPLIT_MAX_TRIPS];                                                \
        for (uint k = 0; k < trips; ++k) {                                          \
            const uint pair = lane + 32u * k;                                       \
            q[k] = pair < pairs ? query2[pair] : float2(0.0f);                      \
            acc[k] = float2(0.0f);                                                  \
        }                                                                           \
                                                                                    \
        const uint visible = p.bidirectional != 0u                                  \
            ? p.length : min(p.length, token + (p.length - p.tokenCount) + 1);      \
        const uint windowStart = (p.bidirectional == 0u && p.slidingWindow > 0u     \
            && visible > p.slidingWindow) ? (visible - p.slidingWindow) : 0u;       \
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
        float runningMax = -INFINITY;                                               \
        float runningSum = 0.0f;                                                    \
        for (uint at0 = windowStart + sg * SPLIT_POSITIONS; at0 < visible;          \
             at0 += FUSED_SIMDGROUPS * SPLIT_POSITIONS) {                           \
            uint slots[SPLIT_POSITIONS];                                            \
            float s[SPLIT_POSITIONS];                                               \
            for (uint b = 0; b < SPLIT_POSITIONS; ++b) {                            \
                const uint at = min(at0 + b, visible - 1u);                         \
                uint slot = p.start + at;                                           \
                if (slot >= p.capacity) { slot -= p.capacity; }                     \
                slots[b] = slot;                                                    \
            }                                                                       \
            for (uint b = 0; b < SPLIT_POSITIONS; ++b) {                            \
                device const type2 *key = keys2 + (ulong)slots[b] * stridePairs;    \
                float partial = 0.0f;                                               \
                for (uint k = 0; k < trips; ++k) {                                  \
                    const uint pair = lane + 32u * k;                               \
                    if (pair < pairs) {                                             \
                        const float2 loaded = float2(key[pair]);                    \
                        partial = fma(                                              \
                            q[k].x, loaded.x, fma(q[k].y, loaded.y, partial));      \
                    }                                                               \
                }                                                                   \
                /* Unconditional: simd_sum wants uniform control flow. */           \
                const float scored = simd_sum(partial) * p.scale;                   \
                s[b] = at0 + b < visible ? scored : -INFINITY;                      \
            }                                                                       \
            float blockMax = s[0];                                                  \
            for (uint b = 1; b < SPLIT_POSITIONS; ++b) {                            \
                blockMax = max(blockMax, s[b]);                                     \
            }                                                                       \
            const float newMax = max(runningMax, blockMax);                         \
            const float rescale = runningMax == newMax                              \
                ? 1.0f                                                              \
                : (runningMax == -INFINITY ? 0.0f : exp(runningMax - newMax));      \
            float added = 0.0f;                                                     \
            float w[SPLIT_POSITIONS];                                               \
            for (uint b = 0; b < SPLIT_POSITIONS; ++b) {                            \
                w[b] = exp(s[b] - newMax);                                          \
                added += w[b];                                                      \
            }                                                                       \
            runningSum = fma(runningSum, rescale, added);                           \
            for (uint k = 0; k < trips; ++k) {                                      \
                const uint pair = lane + 32u * k;                                   \
                if (pair < pairs) {                                                 \
                    float2 total = acc[k] * rescale;                                \
                    for (uint b = 0; b < SPLIT_POSITIONS; ++b) {                    \
                        const float2 loaded =                                       \
                            float2(values2[(ulong)slots[b] * stridePairs + pair]);  \
                        total = fma(float2(w[b]), loaded, total);                   \
                    }                                                               \
                    acc[k] = total;                                                 \
                }                                                                   \
            }                                                                       \
            runningMax = newMax;                                                    \
        }                                                                           \
        for (uint k = 0; k < trips; ++k) {                                          \
            const uint pair = lane + 32u * k;                                       \
            if (pair < pairs) {                                                     \
                accumulators[sg * hd + 2u * pair] = acc[k].x;                       \
                accumulators[sg * hd + 2u * pair + 1u] = acc[k].y;                  \
            }                                                                       \
        }                                                                           \
        if (lane == 0) { maxima[sg] = runningMax; sums[sg] = runningSum; }          \
        threadgroup_barrier(mem_flags::mem_threadgroup);                            \
                                                                                    \
        /* An empty simdgroup (visible < its first position) leaves -INFINITY and a zero accumulator; weight zero drops it from both sums. */ \
        float peak = -INFINITY;                                                     \
        for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) { peak = max(peak, maxima[s]); }\
        float denominator = 0.0f;                                                   \
        for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) {                               \
            denominator += maxima[s] == -INFINITY                                   \
                ? 0.0f : sums[s] * exp(maxima[s] - peak);                           \
        }                                                                           \
        const float normaliser =                                                    \
            denominator > 0.0f ? 1.0f / denominator : 0.0f;                         \
        device float *o = out + (ulong)(token * p.headCount + head) * hd;           \
        for (uint i = tid; i < hd; i += FUSED_THREADS) {                            \
            float total = 0.0f;                                                     \
            for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) {                           \
                if (maxima[s] == -INFINITY) { continue; }                           \
                total = fma(accumulators[s * hd + i], exp(maxima[s] - peak), total);\
            }                                                                       \
            o[i] = total * normaliser;                                              \
        }                                                                           \
    }

ATTENTION_SPLIT2_KERNEL(attention_split2_f16, half, half2)
ATTENTION_SPLIT2_KERNEL(attention_split2_f32, float, float2)

/// Function constant index 4: Flash=0, Attention=1, KIVI=2, FlashDecode=3, FusedDecode=4.
constant uint FUSED_DECODE_HEAD [[function_constant(4)]];

/// Single-dispatch decode attention fusing Q RoPE + K RoPE + KV cache append + split-K online softmax
/// + butterfly reduction into ONE compute dispatch (zero cross-threadgroup hazards: past positions
/// [windowStart ..< visible - 1] read the already-committed KV cache, while the current position is
/// scored directly from each threadgroup's own rotated K/V registers and written once per KV head).
#define ATTENTION_FUSED_DECODE_KERNEL(name, type, type2)                                kernel void name(                                                                       device const float *queries [[buffer(0)]],                                          device const float *keys [[buffer(1)]],                                             device const float *values [[buffer(2)]],                                           device type *keyStore [[buffer(3)]],                                                device type *valueStore [[buffer(4)]],                                              device float *out [[buffer(5)]],                                                    constant FusedDecodeAttentionParams &p [[buffer(6)]],                               device const float *queryCos [[buffer(7)]],                                         device const float *querySin [[buffer(8)]],                                         device const float *keyCos [[buffer(9)]],                                           device const float *keySin [[buffer(10)]],                                          threadgroup float *scratch [[threadgroup(0)]],                                      uint3 tg [[threadgroup_position_in_grid]],                                          uint tid [[thread_index_in_threadgroup]],                                           uint lane [[thread_index_in_simdgroup]],                                            uint sg [[simdgroup_index_in_threadgroup]]) {                                       const uint head = tg.x;                                                             if (head >= p.headCount) { return; }                                                const uint hd = FUSED_DECODE_HEAD;                                                  const uint pairs = hd / 2u;                                                         const uint trips = (pairs + 31u) / 32u;                                             const uint groupSize = p.headCount / p.keyValueHeadCount;                           const uint kvHead = head / groupSize;                                               const bool isKVWriter = (head == kvHead * groupSize);                               const bool interleaved = p.interleaved != 0u;                                                                                                                           threadgroup float *accumulators = scratch;                                          threadgroup float *maxima = accumulators + FUSED_SIMDGROUPS * hd;                   threadgroup float *sums = maxima + FUSED_SIMDGROUPS;                                                                                                                    /* 1. Load + optionally rotate Q into registers (exact rotary_pair/rotate_pair). */         const uint qBase = head * hd;                                                       const uint qTab = p.queryTableOffset + qBase;                                       float2 q[SPLIT_MAX_TRIPS];                                                          float2 acc[SPLIT_MAX_TRIPS];                                                        for (uint k = 0u; k < trips; ++k) {                                                     const uint pair = lane + 32u * k;                                                   acc[k] = float2(0.0f);                                                              if (pair < pairs) {                                                                     const uint e0 = 2u * pair;                                                          const uint e1 = e0 + 1u;                                                            if (p.hasQueryRope != 0u) {                                                             const RotaryPair r0 = rotary_pair(e0, hd, interleaved);                             const float2 t0 = rotate_pair(                                                          queries[qBase + r0.first], queries[qBase + r0.second],                              queryCos[qTab + r0.angle], querySin[qTab + r0.angle]);                          const float q0 = (e0 == r0.first) ? t0.x : t0.y;                                    const RotaryPair r1 = rotary_pair(e1, hd, interleaved);                             const float2 t1 = rotate_pair(                                                          queries[qBase + r1.first], queries[qBase + r1.second],                              queryCos[qTab + r1.angle], querySin[qTab + r1.angle]);                          const float q1 = (e1 == r1.first) ? t1.x : t1.y;                                    q[k] = float2(q0, q1);                                                          } else {                                                                                q[k] = *(device const float2 *)(queries + qBase + e0);                          }                                                                               } else {                                                                                q[k] = float2(0.0f);                                                            }                                                                               }                                                                                                                                                                       /* 2. Rotate K & load V for current token; write KV plane once per KV head. */         const uint stride = p.cacheHeadStride != 0u ? p.cacheHeadStride : hd;               const uint stridePairs = stride / 2u;                                               const ulong plane =                                                                     ((p.layerSlotOffset != 0u ? (ulong)p.layerSlotOffset : (ulong)p.layer * p.capacity) * p.keyValueHeadCount + (ulong)kvHead * p.capacity) * stridePairs;         device type2 *keys2 = (device type2 *)keyStore + plane;                             device type2 *values2 = (device type2 *)valueStore + plane;                                                                                                             const uint kBase = kvHead * hd;                                                     const uint kTab = p.keyTableOffset + kBase;                                         float runningMax = -INFINITY;                                                       float runningSum = 0.0f;                                                            if (sg == 0u) {                                                                         float partialCur = 0.0f;                                                            float2 vCur[SPLIT_MAX_TRIPS];                                                       for (uint k = 0u; k < trips; ++k) {                                                     const uint pair = lane + 32u * k;                                                   if (pair < pairs) {                                                                     const uint e0 = 2u * pair;                                                          const uint e1 = e0 + 1u;                                                            float2 kVal;                                                                        if (p.hasKeyRope != 0u) {                                                               const RotaryPair r0 = rotary_pair(e0, hd, interleaved);                             const float2 t0 = rotate_pair(                                                          keys[kBase + r0.first], keys[kBase + r0.second],                                    keyCos[kTab + r0.angle], keySin[kTab + r0.angle]);                              const float k0 = (e0 == r0.first) ? t0.x : t0.y;                                    const RotaryPair r1 = rotary_pair(e1, hd, interleaved);                             const float2 t1 = rotate_pair(                                                          keys[kBase + r1.first], keys[kBase + r1.second],                                    keyCos[kTab + r1.angle], keySin[kTab + r1.angle]);                              const float k1 = (e1 == r1.first) ? t1.x : t1.y;                                    kVal = float2(k0, k1);                                                          } else {                                                                                kVal = *(device const float2 *)(keys + kBase + e0);                             }                                                                                   const float2 vRaw = *(device const float2 *)(values + kBase + e0);                     const type2 kStored = type2(kVal);                                                  const type2 vStored = type2(vRaw);                                                  if (isKVWriter) {                                                                       keys2[(ulong)p.appendSlot * stridePairs + pair] = kStored;                          values2[(ulong)p.appendSlot * stridePairs + pair] = vStored;                    }                                                                                   const float2 kf = float2(kStored);                                                  vCur[k] = float2(vStored);                                                          partialCur = fma(q[k].x, kf.x, fma(q[k].y, kf.y, partialCur));                  } else {                                                                                vCur[k] = float2(0.0f);                                                         }                                                                               }                                                                                   runningMax = simd_sum(partialCur) * p.scale;                                        runningSum = 1.0f;                                                                  for (uint k = 0u; k < trips; ++k) { acc[k] = vCur[k]; }                         }                                                                                                                                                                       /* 3. Walk all prior visible positions [windowStart ..< visible - 1] across 8 simdgroups. */         const uint visible = p.length;                                                      const uint pastEnd = visible > 0u ? (visible - 1u) : 0u;                            const uint windowStart = (p.slidingWindow > 0u && visible > p.slidingWindow)            ? (visible - p.slidingWindow) : 0u;                                             for (uint at0 = windowStart + sg * SPLIT_POSITIONS; at0 < pastEnd;                       at0 += FUSED_SIMDGROUPS * SPLIT_POSITIONS) {                                       uint slots[SPLIT_POSITIONS];                                                        float s[SPLIT_POSITIONS];                                                           for (uint b = 0u; b < SPLIT_POSITIONS; ++b) {                                           const uint at = min(at0 + b, pastEnd - 1u);                                         uint slot = p.start + at;                                                           if (slot >= p.capacity) { slot -= p.capacity; }                                     slots[b] = slot;                                                                }                                                                                   for (uint b = 0u; b < SPLIT_POSITIONS; ++b) {                                           device const type2 *key = keys2 + (ulong)slots[b] * stridePairs;                    float partial = 0.0f;                                                               for (uint k = 0u; k < trips; ++k) {                                                     const uint pair = lane + 32u * k;                                                   if (pair < pairs) {                                                                     const float2 loaded = float2(key[pair]);                                            partial = fma(                                                                          q[k].x, loaded.x, fma(q[k].y, loaded.y, partial));                          }                                                                               }                                                                                   const float scored = simd_sum(partial) * p.scale;                                   s[b] = at0 + b < pastEnd ? scored : -INFINITY;                                  }                                                                                   float blockMax = max(max(s[0], s[1]), max(s[2], s[3]));                             const float newMax = max(runningMax, blockMax);                                     const float rescale = runningMax == newMax                                              ? 1.0f                                                                              : (runningMax == -INFINITY ? 0.0f : exp(runningMax - newMax));                  float added = 0.0f;                                                                 float w[SPLIT_POSITIONS];                                                           for (uint b = 0u; b < SPLIT_POSITIONS; ++b) {                                           w[b] = exp(s[b] - newMax);                                                          added += w[b];                                                                  }                                                                                   runningSum = fma(runningSum, rescale, added);                                       for (uint k = 0u; k < trips; ++k) {                                                     const uint pair = lane + 32u * k;                                                   if (pair < pairs) {                                                                     float2 total = acc[k] * rescale;                                                    for (uint b = 0u; b < SPLIT_POSITIONS; ++b) {                                           const float2 loaded =                                                                   float2(values2[(ulong)slots[b] * stridePairs + pair]);                          total = fma(float2(w[b]), loaded, total);                                       }                                                                                   acc[k] = total;                                                                 }                                                                               }                                                                                   runningMax = newMax;                                                            }                                                                                                                                                                       /* 4. Merge the 8 simdgroup slices via threadgroup scratch + simd butterfly. */         for (uint k = 0u; k < trips; ++k) {                                                     const uint pair = lane + 32u * k;                                                   if (pair < pairs) {                                                                     accumulators[sg * hd + 2u * pair] = acc[k].x;                                       accumulators[sg * hd + 2u * pair + 1u] = acc[k].y;                              }                                                                               }                                                                                   if (lane == 0u) { maxima[sg] = runningMax; sums[sg] = runningSum; }                 threadgroup_barrier(mem_flags::mem_threadgroup);                                                                                                                        const float laneMax = lane < FUSED_SIMDGROUPS ? maxima[lane] : -INFINITY;           const float peak = simd_max(laneMax);                                               const float laneWeight = (lane < FUSED_SIMDGROUPS && laneMax != -INFINITY)              ? exp(laneMax - peak) : 0.0f;                                                   const float denom = simd_sum(                                                           lane < FUSED_SIMDGROUPS ? sums[lane] * laneWeight : 0.0f);                      const float normaliser = denom > 0.0f ? (1.0f / denom) : 0.0f;                      device float *o = out + (ulong)head * hd;                                           for (uint i = sg; i < hd; i += FUSED_SIMDGROUPS) {                                      const float contrib = lane < FUSED_SIMDGROUPS                                           ? accumulators[lane * hd + i] * laneWeight : 0.0f;                              const float merged = simd_sum(contrib) * normaliser;                                if (lane == 0u) { o[i] = merged; }                                              }                                                                               }

ATTENTION_FUSED_DECODE_KERNEL(attention_fused_decode_f16, half, half2)
ATTENTION_FUSED_DECODE_KERNEL(attention_fused_decode_f32, float, float2)
