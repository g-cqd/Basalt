// Attention over a prompt chunk, on the matrix units, without a score matrix.
//
// **Why this is a different kernel from the reduction in `Attention.metal` and
// not a wider dispatch of it.** That one puts a simdgroup on one *cached
// position* and its 32 lanes on the elements of one dot product: 64 multiplies
// per lane per position, reduced with `simd_sum`. That arrangement is right for
// a decode step, where there is one query row and the whole thing is a
// bandwidth problem. Over a prompt it leaves the matrix units idle — and the
// probe in `Tiled.metal` measured those at 1244 GFLOP/s against 259 for a good
// register-tiled kernel, 4.8x. A 795-token prompt spends 355 ms of a 597 ms
// prefill in that reduction, which is the largest single thing left.
//
// So this kernel contracts `[tokens x cached]` on `simdgroup_matrix`, and never
// materialises the tile it computes: a block of 32 cached positions is scored,
// masked, folded into a running maximum and accumulated into the weighted sum,
// and then the registers holding it are reused by the next block. That is the
// flash-attention shape, and the reason it is worth the trouble here is not
// memory — the score row for a 795-token prompt would fit — it is that the
// alternative reads the whole key plane once per pass over it.
//
// **One dispatch, not three.** `Attention.metal` is split into append, split
// reduction and combine because a dispatch has no global barrier and a decode
// step has too few threadgroups to fill the machine without cutting the cached
// positions up. Neither reason survives here: a 512-position chunk is 144
// threadgroups before any splitting, and a threadgroup that owns a whole query
// row from first cached position to last needs no combining. The append still
// has to precede it, and still does.
//
// **The geometry.** 64 threads, two simdgroups, and the two share nothing — no
// `threadgroup_barrier` appears in this file. Each simdgroup owns eight query
// rows and carries them the whole way: it scores them against every cached
// block, runs their softmax, and accumulates their output. The only thing the
// threadgroup shares is the L1 lines the two of them read the same keys
// through, which is exactly the sharing that is free.
//
// Two simdgroups and not four, and the reason is what the scratch costs. A
// threadgroup's accumulators, staged query and score block are all proportional
// to the query rows it owns, so four simdgroups is twice the threadgroup memory
// for the same work — which both lowers how many threadgroups a core can hold
// resident and puts a 128-wide head over the 32 KiB a threadgroup may have.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "AttentionParams.h"
using namespace metal;

/// Two simdgroups of eight query rows: a 16-row query tile per threadgroup.
#define FLASH_SIMDGROUPS 2
#define FLASH_ROWS 8
#define FLASH_TILE (FLASH_SIMDGROUPS * FLASH_ROWS)

/// Cached positions scored per pass. Four `simdgroup_matrix` fragments, which
/// is what lets the fragment arrays below have compile-time extents and stay in
/// registers; a runtime bound would spill them to the stack and undo the point
/// of the exercise.
#define FLASH_KEYS 32
#define FLASH_KEY_FRAGMENTS (FLASH_KEYS / 8)

/// Elements one lane owns of its row's score block: 32 lanes over eight rows is
/// four lanes a row, so a quarter of the block each.
#define FLASH_LANE_KEYS (FLASH_KEYS / 4)

/// Row stride of the score and weight blocks in threadgroup memory, in
/// elements.
///
/// **36 and not 32, and the four elements are not padding for alignment.** A
/// lane reads its row at `segment + 4 * i`; with a stride of 32 every row would
/// begin on bank 0, so the eight rows of a block would collide eight ways on
/// every access. At 36 the row start advances four banks a row and the 32 lanes
/// land on 32 distinct banks. It also keeps each row 16-byte aligned in the
/// fp32 case, which the fragment loads want.
#define FLASH_BLOCK_STRIDE (FLASH_KEYS + 4)

/// One prompt chunk's attention, one query tile per threadgroup.
///
/// `type` is the cache's element type; the staged query and the softmax weights
/// are stored in it too, because `simdgroup_multiply_accumulate` takes both
/// operands at one type. The accumulators are fp32 in every variant: a 795-long
/// contraction in fp16 loses its low bits, and the whole point of this engine is
/// that its greedy output matches llama.cpp's.
///
/// Reads seven rows past the last cached position at a block that ends mid
/// fragment, and past the last plane at the end of the buffer — see
/// ``MetalKeyValueCache``, which allocates the slack and zeroes it. Those rows
/// are masked out of the score and multiplied by a zero weight, so what they
/// contain does not reach the output; that they are *finite* does matter, since
/// zero times a NaN is a NaN.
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
        const uint hd = p.headDimension;                                            \
        /* The head rounded up to a fragment. A head that is not a multiple of  */  \
        /* eight is scored over the round-up: the staged query is zero-filled   */  \
        /* past its own width, so the extra elements contribute nothing however */  \
        /* the key plane reads at that offset, and the extra output columns are */  \
        /* computed and never stored. */                                            \
        const uint width = (hd + 7) & ~7u;                                          \
        const uint outStride = width + 4;                                           \
        const uint queryStride = width + 8;                                         \
        const uint row0 = tg.x * FLASH_TILE + sg * FLASH_ROWS;                      \
        if (head >= p.headCount || row0 >= p.tokenCount) { return; }                \
                                                                                    \
        threadgroup float *outputs =                                                \
            scratch + (ulong)sg * FLASH_ROWS * outStride;                           \
        threadgroup float *scores =                                                 \
            scratch + (ulong)FLASH_SIMDGROUPS * FLASH_ROWS * outStride              \
            + (ulong)sg * FLASH_ROWS * FLASH_BLOCK_STRIDE;                          \
        threadgroup type *staged = (threadgroup type *)(scratch                     \
            + (ulong)FLASH_SIMDGROUPS * FLASH_ROWS                                  \
                * (outStride + FLASH_BLOCK_STRIDE));                                \
        threadgroup type *stagedQuery =                                             \
            staged + (ulong)sg * FLASH_ROWS * queryStride;                          \
        threadgroup type *blockWeights =                                            \
            staged + (ulong)FLASH_SIMDGROUPS * FLASH_ROWS * queryStride             \
            + (ulong)sg * FLASH_ROWS * FLASH_BLOCK_STRIDE;                          \
                                                                                    \
        /* Four lanes to a row: lane `l` owns row `l / 4` and every fourth    */    \
        /* column from `l % 4`. The row reductions below are therefore two    */    \
        /* shuffles rather than a full `simd_max`. */                               \
        const uint row = lane / 4;                                                  \
        const uint segment = lane % 4;                                              \
        const uint query = row0 + row;                                              \
                                                                                    \
        for (uint i = lane; i < FLASH_ROWS * width; i += 32) {                      \
            const uint r = i / width, e = i - r * width;                            \
            const uint source = row0 + r;                                           \
            stagedQuery[r * queryStride + e] =                                      \
                (e < hd && source < p.tokenCount)                                   \
                ? (type)queries[((ulong)source * p.headCount + head) * hd + e]      \
                : (type)0;                                                          \
            outputs[r * outStride + e] = 0.0f;                                      \
        }                                                                           \
        simdgroup_barrier(mem_flags::mem_threadgroup);                              \
                                                                                    \
        const uint kvHead = head / (p.headCount / p.keyValueHeadCount);             \
        const ulong plane =                                                         \
            (ulong)(p.layer * p.keyValueHeadCount + kvHead) * p.capacity * hd;      \
        /* Causal masking is a bound on the loop and a comparison inside it,   */   \
        /* never a mask tensor. Row `r` of this chunk sits at cached index     */   \
        /* `length - tokens + r`, so this simdgroup's last row fixes how far   */   \
        /* the whole simdgroup has to read, and every row past its own bound   */   \
        /* is masked. */                                                            \
        const uint base = p.length - p.tokenCount;                                  \
        const uint upto = min(p.length, base + row0 + FLASH_ROWS);                  \
        const uint visible = base + query + 1;                                      \
                                                                                    \
        float runningMax = -INFINITY;                                               \
        float runningSum = 0.0f;                                                    \
        uint at = 0;                                                                \
        while (at < upto) {                                                         \
            /* A block never straddles the ring's seam, so the fragment loads  */   \
            /* below address one contiguous run of positions. */                    \
            const uint slot = (p.start + at) % p.capacity;                          \
            const uint count =                                                      \
                min(min((uint)FLASH_KEYS, upto - at), p.capacity - slot);           \
            device const type *keys = keyStore + plane + (ulong)slot * hd;          \
            device const type *values = valueStore + plane + (ulong)slot * hd;      \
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
                        k, keys + (ulong)(j * 8) * hd + e, hd, ulong2(0, 0), true); \
                    simdgroup_multiply_accumulate(tile[j], q, k, tile[j]);          \
                }                                                                   \
            }                                                                       \
            for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                        \
                simdgroup_store(tile[j], scores + j * 8, FLASH_BLOCK_STRIDE);       \
            }                                                                       \
            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
                                                                                    \
            /* The online softmax, one row per four lanes. */                       \
            float kept[FLASH_LANE_KEYS];                                            \
            float peak = -INFINITY;                                                 \
            for (uint i = 0; i < FLASH_LANE_KEYS; ++i) {                            \
                const uint column = segment + 4 * i;                                \
                const float value = scores[row * FLASH_BLOCK_STRIDE + column];      \
                kept[i] = (column < count && at + column < visible)                 \
                    ? value * p.scale : -INFINITY;                                  \
                peak = max(peak, kept[i]);                                          \
            }                                                                       \
            peak = max(peak, simd_shuffle_xor(peak, 1));                            \
            peak = max(peak, simd_shuffle_xor(peak, 2));                            \
            const float newMax = max(runningMax, peak);                             \
            /* A row that has seen nothing yet has no maximum to subtract, and  */  \
            /* `-inf - -inf` is a NaN rather than the zero weight intended. */      \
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
            /* Rescaling the accumulator is the one thing an online softmax     */  \
            /* costs that a two-pass one does not, and after the first few      */  \
            /* blocks the maximum stops moving — so it is skipped when no row   */  \
            /* of this simdgroup moved it. */                                       \
            if (simd_min(rescale) < 1.0f) {                                         \
                for (uint e = segment; e < width; e += 4) {                         \
                    outputs[row * outStride + e] *= rescale;                        \
                }                                                                   \
            }                                                                       \
            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
                                                                                    \
            /* The weighted sum. Every fragment runs, including those past      */  \
            /* `count`: their weights are the exact zero the mask produced. */      \
            simdgroup_matrix<type, 8, 8> weights[FLASH_KEY_FRAGMENTS];              \
            for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                        \
                simdgroup_load(                                                     \
                    weights[j], blockWeights + j * 8, FLASH_BLOCK_STRIDE);          \
            }                                                                       \
            for (uint v = 0; v < width; v += 8) {                                   \
                simdgroup_float8x8 accumulator;                                     \
                simdgroup_load(accumulator, outputs + v, outStride);                \
                for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                    \
                    simdgroup_matrix<type, 8, 8> value;                             \
                    simdgroup_load(value, values + (ulong)(j * 8) * hd + v, hd);    \
                    simdgroup_multiply_accumulate(                                  \
                        accumulator, weights[j], value, accumulator);               \
                }                                                                   \
                simdgroup_store(accumulator, outputs + v, outStride);               \
            }                                                                       \
            simdgroup_barrier(mem_flags::mem_threadgroup);                          \
            at += count;                                                            \
        }                                                                           \
                                                                                    \
        if (query >= p.tokenCount) { return; }                                      \
        const float normaliser = runningSum > 0.0f ? 1.0f / runningSum : 0.0f;      \
        device float *destination =                                                 \
            out + ((ulong)query * p.headCount + head) * hd;                         \
        for (uint e = segment; e < hd; e += 4) {                                    \
            destination[e] = outputs[row * outStride + e] * normaliser;             \
        }                                                                           \
    }

FLASH_ATTENTION_KERNEL(attention_flash_f16, half)
FLASH_ATTENTION_KERNEL(attention_flash_f32, float)
