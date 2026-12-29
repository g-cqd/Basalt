#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "AttentionParams.h"
using namespace metal;

// 2 not 4 simdgroups: threadgroup memory is the residency limit (4 would halve it -- a 64-wide head fits 5 threadgroups/core at 2 simdgroups, only 3 at 4).
#define FLASH_SIMDGROUPS 2
#define FLASH_ROWS 8
#define FLASH_TILE (FLASH_SIMDGROUPS * FLASH_ROWS)

// FLASH_KEYS=32 is compile-time so the fragment arrays below stay in registers; a runtime bound would spill them to the stack.
#define FLASH_KEYS 32
#define FLASH_KEY_FRAGMENTS (FLASH_KEYS / 8)

#define FLASH_LANE_KEYS (FLASH_KEYS / 4)

// +4, not the bare FLASH_KEYS: stride 32 would put every row on bank 0 (8-way collision); at 36 the 32 lanes land on 32 distinct banks.
#define FLASH_BLOCK_STRIDE (FLASH_KEYS + 4)

// 16: maxTotalThreadsPerThreadgroup falls as fragments rise (1024@4, 832@8, 576@12, 448@16) then plateaus at 384 -- the plateau means the compiler is spilling, not allocating, past 16.
#define FLASH_MAX_FRAGMENTS 16

// FLASH_HEAD specialises the accumulator: MSL won't size an array by a function constant directly, only fold a loop bound derived from one, so the array is declared at FLASH_MAX_FRAGMENTS and looped only up to FLASH_FRAGMENTS.
// 0 means unspecialised: an unread/undefined function constant makes pipeline build fail outright, so MetalContext always passes 0 for the eagerly-built pipeline.
constant uint FLASH_HEAD [[function_constant(0)]];
constant bool FLASH_SPECIALISED = FLASH_HEAD != 0;
constant uint FLASH_WIDTH = ((FLASH_SPECIALISED ? FLASH_HEAD : 8u) + 7) & ~7u;
constant uint FLASH_FRAGMENTS = FLASH_WIDTH / 8;
constant bool FLASH_IN_REGISTERS =
    FLASH_SPECIALISED && FLASH_FRAGMENTS <= FLASH_MAX_FRAGMENTS;

#define FLASH_ATTENTION_KERNEL(name, type)                                          \
    kernel void name(                                                               \
        device const float *queries [[buffer(0)]],                                  \
        device const type *keyStore [[buffer(1)]],                                  \
        device const type *valueStore [[buffer(2)]],                                \
        device float *out [[buffer(3)]],                                            \
        constant AttentionParams &p [[buffer(4)]],                                  \
        threadgroup float *scratch [[threadgroup(0)]],                              \
        uint2 tg [[threadgroup_position_in_grid]],                                  \
        uint lane [[thread_index_in_simdgroup]],                                    \
        uint sg [[simdgroup_index_in_threadgroup]]) {                               \
        const uint head = tg.y;                                                     \
        const uint hd = FLASH_SPECIALISED ? FLASH_HEAD : p.headDimension;           \
        const uint width = (hd + 7) & ~7u;                                          \
        const uint outStride = width + 4;                                           \
        const uint queryStride = width + 8;                                         \
        const uint row0 = tg.x * FLASH_TILE + sg * FLASH_ROWS;                      \
        if (head >= p.headCount || row0 >= p.tokenCount) { return; }                \
                                                                                    \
        const uint outputSlots =                                                    \
            FLASH_IN_REGISTERS ? 0u : FLASH_SIMDGROUPS * FLASH_ROWS * outStride;    \
        threadgroup float *outputs =                                                \
            scratch + (ulong)sg * FLASH_ROWS * outStride;                           \
        threadgroup float *scores =                                                 \
            scratch + outputSlots                                                   \
            + (ulong)sg * FLASH_ROWS * FLASH_BLOCK_STRIDE;                          \
        threadgroup type *staged = (threadgroup type *)(scratch + outputSlots       \
            + (ulong)FLASH_SIMDGROUPS * FLASH_ROWS * FLASH_BLOCK_STRIDE);           \
        threadgroup type *stagedQuery =                                             \
            staged + (ulong)sg * FLASH_ROWS * queryStride;                          \
        threadgroup type *blockWeights =                                            \
            staged + (ulong)FLASH_SIMDGROUPS * FLASH_ROWS * queryStride             \
            + (ulong)sg * FLASH_ROWS * FLASH_BLOCK_STRIDE;                          \
                                                                                    \
        /* Four lanes per row (l/4, l%4): row peak/sum need only 2 simd_shuffle_xor steps (offsets 1, 2), not a full 32-lane reduction. */ \
        const uint row = lane / 4;                                                  \
        const uint segment = lane % 4;                                              \
        const uint query = row0 + row;                                              \
                                                                                    \
        simdgroup_float8x8 accumulators[FLASH_MAX_FRAGMENTS];                       \
        if (FLASH_IN_REGISTERS) {                                                   \
            _Pragma("clang loop unroll(full)")                                      \
            for (uint i = 0; i < FLASH_FRAGMENTS; ++i) {                            \
                accumulators[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);  \
            }                                                                       \
        }                                                                           \
        for (uint i = lane; i < FLASH_ROWS * width; i += 32) {                      \
            const uint r = i / width, e = i - r * width;                            \
            const uint source = row0 + r;                                           \
            stagedQuery[r * queryStride + e] =                                      \
                (e < hd && source < p.tokenCount)                                   \
                ? (type)queries[((ulong)source * p.headCount + head) * hd + e]      \
                : (type)0;                                                          \
            if (!FLASH_IN_REGISTERS) { outputs[r * outStride + e] = 0.0f; }         \
        }                                                                           \
        simdgroup_barrier(mem_flags::mem_threadgroup);                              \
                                                                                    \
        const uint kvHead = head / (p.headCount / p.keyValueHeadCount);             \
        const uint kvStride = p.cacheHeadStride != 0u ? p.cacheHeadStride : hd;     \
        const ulong layerBase =                                                     \
            p.layerSlotOffset != 0u ? (ulong)p.layerSlotOffset                      \
                                    : (ulong)p.layer * p.capacity;                  \
        const ulong plane =                                                         \
            (layerBase * p.keyValueHeadCount + (ulong)kvHead * p.capacity)          \
                * kvStride;                                                         \
        const uint base = p.length - p.tokenCount;                                  \
        const uint upto = p.bidirectional != 0u                                     \
            ? p.length : min(p.length, base + row0 + FLASH_ROWS);                   \
        const uint visible = p.bidirectional != 0u ? p.length : (base + query + 1); \
        const uint rowWinStart = (p.bidirectional == 0u && p.slidingWindow > 0u     \
            && visible > p.slidingWindow) ? (visible - p.slidingWindow) : 0u;       \
        const uint tileFirstVis = base + row0 + 1u;                                 \
        const uint tileWinStart = (p.bidirectional == 0u && p.slidingWindow > 0u    \
            && tileFirstVis > p.slidingWindow) ? (tileFirstVis - p.slidingWindow) : 0u; \
                                                                                    \
        float runningMax = -INFINITY;                                               \
        float runningSum = 0.0f;                                                    \
        uint at = tileWinStart;                                                     \
        while (at < upto) {                                                         \
            /* Always reads a full FLASH_KEYS block past `count`; MetalKeyValueCache zeroes that slack, and a zero weight on finite garbage is safe (0*NaN would not be). */ \
            const uint slot = (p.start + at) % p.capacity;                          \
            const uint count =                                                      \
                min(min((uint)FLASH_KEYS, upto - at), p.capacity - slot);           \
            device const type *keys = keyStore + plane + (ulong)slot * kvStride;    \
            device const type *values = valueStore + plane + (ulong)slot * kvStride;\
                                                                                    \
            simdgroup_float8x8 tile[FLASH_KEY_FRAGMENTS];                           \
            for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                        \
                tile[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);          \
            }                                                                       \
            for (uint e = 0; e < width; e += 8) {                                   \
                simdgroup_matrix<type, 8, 8> q;                                     \
                simdgroup_load(q, stagedQuery + e, queryStride);                    \
                for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                    \
                    simdgroup_matrix<type, 8, 8> k;                                 \
                    simdgroup_load(                                                 \
                        k, keys + (ulong)(j * 8) * kvStride + e, kvStride,          \
                        ulong2(0, 0), true);                                        \
                    simdgroup_multiply_accumulate(tile[j], q, k, tile[j]);          \
                }                                                                   \
            }                                                                       \
            for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                        \
                simdgroup_store(tile[j], scores + j * 8, FLASH_BLOCK_STRIDE);       \
            }                                                                       \
            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
                                                                                    \
            float kept[FLASH_LANE_KEYS];                                            \
            float peak = -INFINITY;                                                 \
            for (uint i = 0; i < FLASH_LANE_KEYS; ++i) {                            \
                const uint column = segment + 4 * i;                                \
                const float value = scores[row * FLASH_BLOCK_STRIDE + column];      \
                const uint pos = at + column;                                       \
                kept[i] = (column < count && pos >= rowWinStart && pos < visible)   \
                    ? value * p.scale : -INFINITY;                                  \
                peak = max(peak, kept[i]);                                          \
            }                                                                       \
            peak = max(peak, simd_shuffle_xor(peak, 1));                            \
            peak = max(peak, simd_shuffle_xor(peak, 2));                            \
            const float newMax = max(runningMax, peak);                             \
            /* newMax==-INFINITY guards `-inf - -inf`, which is NaN, not the zero weight a row with nothing seen yet should get. */ \
            const float anchor = newMax == -INFINITY ? 0.0f : newMax;               \
            const float rescale =                                                   \
                runningMax == -INFINITY ? 1.0f : exp(runningMax - anchor);          \
            float total = 0.0f;                                                     \
            for (uint i = 0; i < FLASH_LANE_KEYS; ++i) {                            \
                const float weight = exp(kept[i] - anchor);                         \
                total += weight;                                                    \
                blockWeights[row * FLASH_BLOCK_STRIDE + segment + 4 * i] =          \
                    (type)weight;                                                   \
            }                                                                       \
            total += simd_shuffle_xor(total, 1);                                    \
            total += simd_shuffle_xor(total, 2);                                    \
            runningSum = fma(runningSum, rescale, total);                           \
            runningMax = newMax;                                                    \
                                                                                    \
            /* Skipped when simd_min(rescale)==1: after the first few blocks the max usually stops moving, and rescaling costs more than a two-pass softmax would. */ \
            if (simd_min(rescale) < 1.0f) {                                         \
                if (FLASH_IN_REGISTERS) {                                           \
                    /* A fragment's lane mapping is undocumented, so per-row rescale can't index elements directly; diag(rescale) * accumulator does the same scaling through the matrix units. */ \
                    for (uint t = lane; t < 64; t += 32) {                          \
                        const uint r = t / 8, c = t - r * 8;                        \
                        scores[r * FLASH_BLOCK_STRIDE + c] =                        \
                            r == c ? simd_shuffle(rescale, 4 * r) : 0.0f;           \
                    }                                                               \
                    simdgroup_barrier(mem_flags::mem_threadgroup);                  \
                    simdgroup_float8x8 diagonal;                                    \
                    simdgroup_load(diagonal, scores, FLASH_BLOCK_STRIDE);           \
                    _Pragma("clang loop unroll(full)")                              \
                    for (uint i = 0; i < FLASH_FRAGMENTS; ++i) {                    \
                        simdgroup_float8x8 scaled;                                  \
                        simdgroup_multiply(scaled, diagonal, accumulators[i]);      \
                        accumulators[i] = scaled;                                   \
                    }                                                               \
                } else {                                                            \
                    for (uint e = segment; e < width; e += 4) {                     \
                        outputs[row * outStride + e] *= rescale;                    \
                    }                                                               \
                }                                                                   \
            }                                                                       \
            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
                                                                                    \
            simdgroup_matrix<type, 8, 8> weights[FLASH_KEY_FRAGMENTS];              \
            for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                        \
                simdgroup_load(                                                     \
                    weights[j], blockWeights + j * 8, FLASH_BLOCK_STRIDE);          \
            }                                                                       \
            if (FLASH_IN_REGISTERS) {                                               \
                _Pragma("clang loop unroll(full)")                                  \
                for (uint i = 0; i < FLASH_FRAGMENTS; ++i) {                        \
                    for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                \
                        simdgroup_matrix<type, 8, 8> value;                         \
                        simdgroup_load(                                             \
                            value, values + (ulong)(j * 8) * kvStride + i * 8,      \
                            kvStride);                                              \
                        simdgroup_multiply_accumulate(                              \
                            accumulators[i], weights[j], value, accumulators[i]);   \
                    }                                                               \
                }                                                                   \
            } else {                                                                \
                for (uint v = 0; v < width; v += 8) {                               \
                    simdgroup_float8x8 accumulator;                                 \
                    simdgroup_load(accumulator, outputs + v, outStride);            \
                    for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                \
                        simdgroup_matrix<type, 8, 8> value;                         \
                        simdgroup_load(                                             \
                            value, values + (ulong)(j * 8) * kvStride + v,          \
                            kvStride);                                              \
                        simdgroup_multiply_accumulate(                              \
                            accumulator, weights[j], value, accumulator);           \
                    }                                                               \
                    simdgroup_store(accumulator, outputs + v, outStride);           \
                }                                                                   \
            }                                                                       \
            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
            at += count;                                                            \
        }                                                                           \
                                                                                    \
        const float normaliser = runningSum > 0.0f ? 1.0f / runningSum : 0.0f;      \
        if (FLASH_IN_REGISTERS) {                                                   \
            /* Stored through the score block and copied out (same undocumented lane-mapping reason as the rescale above); a row past the chunk or a head not a fragment multiple writes nothing here rather than overflowing. */ \
            _Pragma("clang loop unroll(full)")                                      \
            for (uint i = 0; i < FLASH_FRAGMENTS; ++i) {                            \
                simdgroup_barrier(mem_flags::mem_threadgroup);                      \
                simdgroup_store(accumulators[i], scores, FLASH_BLOCK_STRIDE);       \
                simdgroup_barrier(mem_flags::mem_threadgroup);                      \
                for (uint t = lane; t < 64; t += 32) {                              \
                    const uint r = t / 8, c = t - r * 8;                            \
                    const uint destination = row0 + r, e = i * 8 + c;               \
                    const float scale = simd_shuffle(normaliser, 4 * r);            \
                    if (destination < p.tokenCount && e < hd) {                     \
                        out[((ulong)destination * p.headCount + head) * hd + e] =   \
                            scores[r * FLASH_BLOCK_STRIDE + c] * scale;             \
                    }                                                               \
                }                                                                   \
            }                                                                       \
            return;                                                                 \
        }                                                                           \
        if (query >= p.tokenCount) { return; }                                      \
        device float *destination =                                                 \
            out + ((ulong)query * p.headCount + head) * hd;                         \
        for (uint e = segment; e < hd; e += 4) {                                    \
            destination[e] = outputs[row * outStride + e] * normaliser;             \
        }                                                                           \
    }

FLASH_ATTENTION_KERNEL(attention_flash_f16, half)
FLASH_ATTENTION_KERNEL(attention_flash_f32, float)
