// The key/value cache, and the reduction over it.
//
// Split from `Fused.metal`, which keeps the normalisation, the rotation and the
// pointwise kernels, because these three are the only ones that touch *state*.
// Everything there is a pure function of its operands; everything here addresses
// a ring buffer that outlives the submission, and the ordering between the
// append and the reduction is a hardware fact rather than a data dependency an
// SSA list could express.
//
// They are three dispatches and not one for the same reason. A dispatch has no
// global barrier; only the boundary between two dispatches on the same encoder
// does. The append has to be complete before any threadgroup of the reduction
// reads the plane it wrote, and the reduction's chunks have to be complete
// before they are combined.
#include <metal_stdlib>
using namespace metal;

/// 256 threads, eight simdgroups of 32 — the same geometry `Fused.metal` uses,
/// repeated rather than shared through a header because it is load-bearing in
/// both files for different reasons: there it carves a normalisation's partial
/// sums, here it carves the reduction's per-simdgroup accumulators.
#define FUSED_THREADS 256
#define FUSED_SIMDGROUPS 8

struct CacheParams {
    uint headCount;     // key/value heads
    uint headDimension;
    uint capacity;
    uint slot;          // ring slot this step's first position goes into
    uint layer;
    uint tokenCount;
};

struct AttentionParams {
    uint headCount;
    uint keyValueHeadCount;
    uint headDimension;
    uint length;     // positions resident after this step's append
    uint tokenCount;
    uint capacity;
    uint start;      // ring slot of the oldest resident position
    uint layer;
    uint chunkCount; // threadgroups the cached positions are split across
    float scale;
};

// --------------------------------------------------------------- attention

/// Writes one step's keys and values into the ring, at `slot`.
///
/// Both planes are position-major — `[layer][head][position][element]` — unlike
/// the host cache, which stores values element-major so that its weighted sum
/// walks positions contiguously. On the GPU the contraction is distributed the
/// other way round: a simdgroup owns a *position* and its lanes own the
/// elements, so element-major values would make every lane of a warp-wide read
/// `capacity` elements apart. See ``MetalKeyValueCache``.
#define APPEND_KERNEL(name, type)                                                   \
    kernel void name(                                                               \
        device const float *keys [[buffer(0)]],                                     \
        device const float *values [[buffer(1)]],                                   \
        device type *keyStore [[buffer(2)]],                                        \
        device type *valueStore [[buffer(3)]],                                      \
        constant CacheParams &p [[buffer(4)]],                                      \
        uint gid [[thread_position_in_grid]]) {                                     \
        const uint width = p.headCount * p.headDimension;                           \
        if (gid >= p.tokenCount * width) { return; }                                \
        const uint token = gid / width;                                             \
        const uint rest = gid - token * width;                                      \
        const uint head = rest / p.headDimension;                                   \
        const uint element = rest - head * p.headDimension;                         \
        const uint slot = (p.slot + token) % p.capacity;                            \
        const ulong offset =                                                        \
            ((ulong)(p.layer * p.headCount + head) * p.capacity + slot)             \
                * p.headDimension + element;                                        \
        keyStore[offset] = (type)keys[gid];                                         \
        valueStore[offset] = (type)values[gid];                                     \
    }

APPEND_KERNEL(kv_append_f16, half)
APPEND_KERNEL(kv_append_f32, float)

/// One chunk of the cached positions, reduced against one query head.
///
/// **The online form, and why.** Each simdgroup keeps a running maximum, a
/// running denominator and a running weighted sum, rescaling the accumulator
/// whenever a larger score arrives. The two-pass alternative needs the whole
/// score row in memory, and at 32K context that row is 128 KB per head — far
/// past threadgroup memory, so it would become a device scratch and another
/// dispatch anyway.
///
/// **The split, and why.** A decode step has one token, so a threadgroup per
/// (token, query head) is `headCount` threadgroups — nine for this model, on a
/// GPU with tens of cores. Measured that way the reduction moved 27 MB in
/// 3.3 ms, about 8 GB/s against a 68 GB/s roof: latency-bound, not
/// bandwidth-bound. Splitting the positions `chunkCount` ways multiplies the
/// threadgroups by that factor and costs one combining dispatch, which inside a
/// shared command buffer is free. An empty chunk — every chunk but the first at
/// cache length one — leaves `-INFINITY` behind and the combine skips it.
///
/// Causal masking is a bound on the loop, not a mask tensor: row `r` of this
/// step sits at cache index `length - tokens + r`, so everything at or before
/// that index is visible and the rest is never read. A single-token step
/// therefore masks nothing, which is correct — a cache holds only the past.
///
/// **Grouped queries read a plane once per query head rather than once per
/// group.** The host reduction iterates key/value heads outside and query heads
/// inside precisely to avoid that; here the threadgroups are independent, so a
/// group of `heads/kvHeads` query heads reads the same plane that many times and
/// relies on the last-level cache to absorb it. At the shapes this engine runs a
/// plane is 100 KB at 795 positions, so it does.
///
/// Each threadgroup writes one record of `headDimension + 2` floats: the
/// weighted sum, then its own maximum and denominator.
#define ATTENTION_SPLIT_KERNEL(name, type)                                          \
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
        const uint head = tg.x, token = tg.y, chunk = tg.z;                         \
        if (head >= p.headCount || token >= p.tokenCount || chunk >= p.chunkCount) {\
            return;                                                                 \
        }                                                                           \
        const uint hd = p.headDimension;                                            \
        const uint kvHead = head / (p.headCount / p.keyValueHeadCount);             \
        threadgroup float *query = scratch;                                         \
        threadgroup float *accumulators = scratch + hd;                             \
        threadgroup float *maxima = accumulators + FUSED_SIMDGROUPS * hd;           \
        threadgroup float *sums = maxima + FUSED_SIMDGROUPS;                        \
        threadgroup float *mine = accumulators + sg * hd;                           \
                                                                                    \
        const uint queryBase = (token * p.headCount + head) * hd;                   \
        for (uint i = tid; i < hd; i += FUSED_THREADS) {                            \
            query[i] = queries[queryBase + i];                                      \
        }                                                                           \
        for (uint i = lane; i < hd; i += 32) { mine[i] = 0.0f; }                    \
        threadgroup_barrier(mem_flags::mem_threadgroup);                            \
                                                                                    \
        const uint visible = min(p.length, token + (p.length - p.tokenCount) + 1);  \
        const uint perChunk = (visible + p.chunkCount - 1) / p.chunkCount;          \
        const uint from = chunk * perChunk;                                         \
        const uint upto = min(visible, from + perChunk);                            \
        const ulong plane =                                                         \
            (ulong)(p.layer * p.keyValueHeadCount + kvHead) * p.capacity * hd;      \
        float runningMax = -INFINITY;                                               \
        float runningSum = 0.0f;                                                    \
        for (uint at = from + sg; at < upto; at += FUSED_SIMDGROUPS) {              \
            const ulong slot = plane + (ulong)((p.start + at) % p.capacity) * hd;   \
            device const type *key = keyStore + slot;                               \
            float partial = 0.0f;                                                   \
            for (uint i = lane; i < hd; i += 32) {                                  \
                partial = fma(query[i], (float)key[i], partial);                    \
            }                                                                       \
            const float score = simd_sum(partial) * p.scale;                        \
            const float newMax = max(runningMax, score);                            \
            const float rescale = runningMax == -INFINITY ? 0.0f                    \
                                                          : exp(runningMax - newMax);\
            const float weight = exp(score - newMax);                               \
            runningSum = fma(runningSum, rescale, weight);                          \
            device const type *value = valueStore + slot;                           \
            for (uint i = lane; i < hd; i += 32) {                                  \
                mine[i] = fma(mine[i], rescale, weight * (float)value[i]);          \
            }                                                                       \
            runningMax = newMax;                                                    \
        }                                                                           \
        if (lane == 0) { maxima[sg] = runningMax; sums[sg] = runningSum; }          \
        threadgroup_barrier(mem_flags::mem_threadgroup);                            \
                                                                                    \
        float peak = -INFINITY;                                                     \
        for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) { peak = max(peak, maxima[s]); }\
        float denominator = 0.0f;                                                   \
        for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) {                               \
            denominator += maxima[s] == -INFINITY                                   \
                ? 0.0f : sums[s] * exp(maxima[s] - peak);                           \
        }                                                                           \
        device float *record = partials                                             \
            + (ulong)((token * p.headCount + head) * p.chunkCount + chunk) * (hd + 2);\
        for (uint i = tid; i < hd; i += FUSED_THREADS) {                            \
            float total = 0.0f;                                                     \
            for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) {                           \
                if (maxima[s] == -INFINITY) { continue; }                           \
                total = fma(accumulators[s * hd + i], exp(maxima[s] - peak), total);\
            }                                                                       \
            record[i] = total;                                                       \
        }                                                                           \
        if (tid == 0) { record[hd] = peak; record[hd + 1] = denominator; }          \
    }

ATTENTION_SPLIT_KERNEL(attention_split_f16, half)
ATTENTION_SPLIT_KERNEL(attention_split_f32, float)

/// Combines the chunks of one (token, query head) into its attention output.
///
/// The same rescaling the split kernel does across its simdgroups, one level up:
/// take the largest maximum, weight each chunk's denominator and weighted sum by
/// `exp(itsMax - peak)`, and divide. A chunk that saw no position left
/// `-INFINITY` behind and is skipped, which is what makes a fixed chunk count
/// safe at a cache length of one.
kernel void attention_combine(
    device const float *partials [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant AttentionParams &p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint head = tg.x, token = tg.y;
    if (head >= p.headCount || token >= p.tokenCount) { return; }
    const uint hd = p.headDimension;
    const uint stride = hd + 2;
    device const float *base = partials
        + (ulong)((token * p.headCount + head) * p.chunkCount) * stride;

    float peak = -INFINITY;
    for (uint c = 0; c < p.chunkCount; ++c) {
        peak = max(peak, base[(ulong)c * stride + hd]);
    }
    float denominator = 0.0f;
    for (uint c = 0; c < p.chunkCount; ++c) {
        const float maximum = base[(ulong)c * stride + hd];
        if (maximum == -INFINITY) { continue; }
        denominator = fma(base[(ulong)c * stride + hd + 1], exp(maximum - peak), denominator);
    }
    const float normaliser = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    const uint queryBase = (token * p.headCount + head) * hd;
    for (uint i = tid; i < hd; i += FUSED_THREADS) {
        float total = 0.0f;
        for (uint c = 0; c < p.chunkCount; ++c) {
            const float maximum = base[(ulong)c * stride + hd];
            if (maximum == -INFINITY) { continue; }
            total = fma(base[(ulong)c * stride + i], exp(maximum - peak), total);
        }
        out[queryBase + i] = total * normaliser;
    }
}
