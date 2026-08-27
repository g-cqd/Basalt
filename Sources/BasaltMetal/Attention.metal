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
//
// The reduction here is the *decode* one: one simdgroup per cached position,
// its 32 lanes on the elements of one dot product, which is the right shape when
// there is a single query row and the whole thing is a bandwidth problem. A
// prompt chunk runs `Flash.metal` instead, which contracts the same thing on the
// matrix units and needs neither the split nor the combine.
#include <metal_stdlib>
#include "AttentionParams.h"
#include "Rotary.h"
using namespace metal;

/// 256 threads, eight simdgroups of 32 — the same geometry `Fused.metal` uses,
/// repeated rather than shared through a header because it is load-bearing in
/// both files for different reasons: there it carves a normalisation's partial
/// sums, here it carves the reduction's per-simdgroup accumulators.
#define FUSED_THREADS 256
#define FUSED_SIMDGROUPS 8

// --------------------------------------------------------------- attention

/// Writes one step's keys and values into the ring, at `slot` — turning the keys
/// on the way in when the rotation that fed it was folded into this launch.
///
/// Both planes are position-major — `[layer][head][position][element]` — unlike
/// the host cache, which stores values element-major so that its weighted sum
/// walks positions contiguously. On the GPU the contraction is distributed the
/// other way round: a simdgroup owns a *position* and its lanes own the
/// elements, so element-major values would make every lane of a warp-wide read
/// `capacity` elements apart. See ``MetalKeyValueCache``.
///
/// ### The rotation, and why it is here rather than in front
///
/// **This is the fold that removes a barrier, and it is the only one of the two
/// rotations that does.** A block's two rotations are independent and are
/// co-dispatched, so folding the *query* one into the reduction leaves the key
/// one standing alone in the group it shared — a launch saved and not a barrier.
/// Folding the key one into this kernel empties that group instead: what is left
/// of it joins the append, and a decode step's groups fall from eleven per block
/// to ten. See ``MetalGraphFusion/Fold/Kind/rotatedAppend``.
///
/// **Exact.** `keys` arrives unrotated and this evaluates `Rotary.h`'s own
/// `rotate_pair` — the expression `rope_apply` evaluates, from one definition
/// rather than two — on the same fp32 inputs, and stores the result through the
/// same conversion to the plane's element type. A thread reads both halves of
/// its pair and keeps the half it owns, which costs one extra load and no
/// communication: the pair is inside one head, and a head is inside one thread's
/// own reach.
///
/// Values are never rotated, so `valueStore` is written from `values` whatever
/// `hasRope` says.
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
        const ulong offset =                                                        \
            ((ulong)(p.layer * p.headCount + head) * p.capacity + slot)             \
                * p.headDimension + element;                                        \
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

/// The head dimension `attention_split2_*` is specialised on, at pipeline
/// build. Index 1 because `Flash.metal` holds 0, and a function constant's
/// index is one namespace per library, not per file.
constant uint SPLIT_HEAD [[function_constant(1)]];

/// Cached positions one simdgroup scores per pass of the specialised kernel.
///
/// A macro rather than a function constant on purpose: the two reverted
/// attempts made it a runtime knob, and the knob was the defect (see below).
/// Overridable at compile time so a sweep needs no edit, which is a different
/// thing entirely — the shipping library bakes one value and the loops below
/// keep their register arrays either way. Four, from the sweep in
/// ``MetalAttentionKernelCostTests``.
#ifndef SPLIT_POSITIONS
#define SPLIT_POSITIONS 4
#endif
/// Register slots per lane: a lane owns element *pairs* `lane + 32k`, so four
/// slots reach a head dimension of 256 — the widest this engine has met.
#define SPLIT_MAX_TRIPS 4

/// The split reduction again, with everything the measured kernel spent its
/// time on moved out of the loop.
///
/// **Why a second kernel exists.** The kernel above is at 82% of roof on the
/// bytes it *requests* and 21% on the bytes it *moves* — the last-level cache
/// absorbs the grouped-query re-read, so it is not a bandwidth problem. What it
/// spends per cached position is a serial chain: a threadgroup-memory
/// read-modify-write of the accumulator, two `exp`s, a 32-lane `simd_sum`, and
/// an integer modulo, every link waiting on the one before. This kernel keeps
/// the accumulator in registers, scores `SPLIT_POSITIONS` positions per pass so
/// the rescale and its `exp` are paid once per pass rather than once per
/// position, replaces the ring modulo with a compare-and-subtract, and reads
/// the planes as element pairs.
///
/// **Why it is specialised on the head dimension, and why the position count
/// is a macro.** Both were tried as runtime knobs and reverted: a runtime trip
/// count leaves unrolled loops with runtime exits, and their `slot`, `score`
/// and `weight` arrays stop being registers — the "off" setting measured 2.9x
/// slower than the kernel above, and every arm of that A/B was poisoned by it.
/// With `SPLIT_HEAD` a function constant and `SPLIT_POSITIONS` a literal, every
/// loop bound below is a compile-time integer, so the arrays are registers by
/// construction. The price is a pipeline per head dimension, which
/// ``FlashPipelineCache`` already pays for the flash kernel and memoises.
///
/// **The arithmetic is the online form, blocked.** A pass takes the block's
/// maximum first, then rescales the running state once and folds four weights
/// in — the same rescaling the per-position form does, associated differently.
/// The result differs from the kernel above only in floating-point order,
/// which is the difference between any two chunk counts already. A tail
/// position past `upto` scores `-INFINITY`, so its weight is exactly zero and
/// its (clamped, in-bounds) value row is multiplied away.
///
/// The record it writes, the scratch it carves for the cross-simdgroup merge
/// and the `-INFINITY` empty-chunk contract are the kernel above's, verbatim —
/// the combine cannot tell which of the two produced its input. The staged
/// query and its barrier are gone: each lane holds its own pair slice in
/// registers, so the only barrier left is the one before the merge.
///
/// Falls back to the kernel above (through ``FlashPipelineCache/splitPair``
/// declining) for an odd head dimension or one past 256.
#define ATTENTION_SPLIT2_KERNEL(name, type, type2)                                  \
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
        const uint hd = SPLIT_HEAD;                                                 \
        const uint pairs = hd / 2u;                                                 \
        const uint trips = (pairs + 31u) / 32u;                                     \
        const uint kvHead = head / (p.headCount / p.keyValueHeadCount);             \
        /* The kernel above's carve, minus its staged query — same offsets, so  */ \
        /* the host's scratch size serves both. */                                  \
        threadgroup float *accumulators = scratch + hd;                             \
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
        const uint visible = min(p.length, token + (p.length - p.tokenCount) + 1); \
        const uint perChunk = (visible + p.chunkCount - 1) / p.chunkCount;          \
        const uint from = chunk * perChunk;                                         \
        const uint upto = min(visible, from + perChunk);                            \
        const ulong plane =                                                         \
            (ulong)(p.layer * p.keyValueHeadCount + kvHead) * p.capacity * pairs;   \
        device const type2 *keys2 = (device const type2 *)keyStore + plane;         \
        device const type2 *values2 = (device const type2 *)valueStore + plane;     \
        float runningMax = -INFINITY;                                               \
        float runningSum = 0.0f;                                                    \
        for (uint at0 = from + sg * SPLIT_POSITIONS; at0 < upto;                    \
             at0 += FUSED_SIMDGROUPS * SPLIT_POSITIONS) {                           \
            uint slots[SPLIT_POSITIONS];                                            \
            float s[SPLIT_POSITIONS];                                               \
            for (uint b = 0; b < SPLIT_POSITIONS; ++b) {                            \
                const uint at = min(at0 + b, upto - 1u);                            \
                uint slot = p.start + at;                                           \
                if (slot >= p.capacity) { slot -= p.capacity; }                     \
                slots[b] = slot;                                                    \
            }                                                                       \
            for (uint b = 0; b < SPLIT_POSITIONS; ++b) {                            \
                device const type2 *key = keys2 + (ulong)slots[b] * pairs;          \
                float partial = 0.0f;                                               \
                for (uint k = 0; k < trips; ++k) {                                  \
                    const uint pair = lane + 32u * k;                               \
                    if (pair < pairs) {                                             \
                        const float2 loaded = float2(key[pair]);                    \
                        partial = fma(                                              \
                            q[k].x, loaded.x, fma(q[k].y, loaded.y, partial));      \
                    }                                                               \
                }                                                                   \
                /* Reduced unconditionally and discarded after, rather than */ \
                /* under the bound: `simd_sum` is a simdgroup-wide barrier and */ \
                /* wants uniform control flow, and uniform-by-construction is */ \
                /* worth more here than uniform-by-argument. */ \
                const float scored = simd_sum(partial) * p.scale;                   \
                s[b] = at0 + b < upto ? scored : -INFINITY;                         \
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
                            float2(values2[(ulong)slots[b] * pairs + pair]);        \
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
        float peak = -INFINITY;                                                     \
        for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) { peak = max(peak, maxima[s]); }\
        float denominator = 0.0f;                                                   \
        for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) {                               \
            denominator += maxima[s] == -INFINITY                                   \
                ? 0.0f : sums[s] * exp(maxima[s] - peak);                           \
        }                                                                           \
        /* At one chunk this threadgroup holds the whole reduction, so there   */ \
        /* is nothing left for a combine to combine: buffer 3 is the attention */ \
        /* *output* — the emitter binds it so — and the merge normalises as it */ \
        /* writes. The same arithmetic to the bit: the combine at one chunk    */ \
        /* weighted the record by exp(peak - peak) and divided by this same    */ \
        /* denominator; the store it read back was already fp32. What the fold */ \
        /* buys is a launch and a whole level per block — the barrier between  */ \
        /* the split and a combine that no longer exists.                      */ \
        if (p.chunkCount == 1) {                                                    \
            const float normaliser =                                                \
                denominator > 0.0f ? 1.0f / denominator : 0.0f;                     \
            device float *out = partials + (ulong)(token * p.headCount + head) * hd;\
            for (uint i = tid; i < hd; i += FUSED_THREADS) {                        \
                float total = 0.0f;                                                 \
                for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) {                       \
                    if (maxima[s] == -INFINITY) { continue; }                       \
                    total = fma(                                                    \
                        accumulators[s * hd + i], exp(maxima[s] - peak), total);    \
                }                                                                   \
                out[i] = total * normaliser;                                        \
            }                                                                       \
            return;                                                                 \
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

ATTENTION_SPLIT2_KERNEL(attention_split2_f16, half, half2)
ATTENTION_SPLIT2_KERNEL(attention_split2_f32, float, float2)

/// Combines the chunks of one (token, query head) into its attention output.
///
/// The same rescaling the split kernel does across its simdgroups, one level up:
/// take the largest maximum, weight each chunk's denominator and weighted sum by
/// `exp(itsMax - peak)`, and divide. A chunk that saw no position left
/// `-INFINITY` behind and is skipped, which is what makes a fixed chunk count
/// safe at a cache length of one.
/// A chunk count past this reduces in threadgroup memory rather than in the
/// weight table below. Sixteen is what ``AttentionParams/chunks(forQueryHeads:)``
/// stops doubling at, and the forced-count knob is clamped to it.
#define COMBINE_MAX_CHUNKS 16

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
    const uint chunks = min(p.chunkCount, (uint)COMBINE_MAX_CHUNKS);
    device const float *base = partials
        + (ulong)((token * p.headCount + head) * p.chunkCount) * stride;

    // Each chunk's weight is `exp(itsMax - peak)`, and it does not depend on the
    // element — so it is computed once per chunk here rather than once per
    // (element, chunk) in the loop below, which at 64 elements and 4 chunks is
    // 256 transcendentals a thread traded for 4. An empty chunk left
    // `-INFINITY` behind and takes weight zero, which is what `exp` would have
    // returned for it anyway: the skip is gone and the arithmetic is unchanged.
    threadgroup float weights[COMBINE_MAX_CHUNKS];
    if (tid == 0) {
        float peak = -INFINITY;
        for (uint c = 0; c < chunks; ++c) {
            peak = max(peak, base[(ulong)c * stride + hd]);
        }
        for (uint c = 0; c < chunks; ++c) {
            const float maximum = base[(ulong)c * stride + hd];
            weights[c] = maximum == -INFINITY ? 0.0f : exp(maximum - peak);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Summed per thread from the shared weights rather than published beside
    // them: it is `chunks` fused multiplies over addresses every thread reads
    // alike, against a second threadgroup scalar whose write the compiler
    // cannot see this barrier orders.
    float denominator = 0.0f;
    for (uint c = 0; c < chunks; ++c) {
        denominator = fma(base[(ulong)c * stride + hd + 1], weights[c], denominator);
    }
    const float scale = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    const uint queryBase = (token * p.headCount + head) * hd;
    for (uint i = tid; i < hd; i += FUSED_THREADS) {
        float total = 0.0f;
        for (uint c = 0; c < chunks; ++c) {
            total = fma(base[(ulong)c * stride + i], weights[c], total);
        }
        out[queryBase + i] = total * scale;
    }
}
