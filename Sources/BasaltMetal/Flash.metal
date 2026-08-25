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
// threadgroup's staged query and score block are proportional to the query rows
// it owns, so four simdgroups is twice the threadgroup memory for the same work
// — and threadgroup memory is what bounds residency here. On a 32 KiB core a
// 64-wide head leaves room for five of these threadgroups at two simdgroups, and
// only three at four; 5 x 64 threads beats 3 x 128.
//
// **The output accumulator is not in that scratch, and moving it out is the one
// thing this kernel's specialisation buys.** It was the largest of the four
// blocks — sixteen rows of `width + 4` floats, 4352 bytes at a 64-wide head
// against 10112 for the whole thing — and every key block spent sixteen fragment
// round trips through it, eight loads and eight stores, to do thirty-two
// multiplies. It now lives in registers: `FLASH_HEAD` is a function constant, so
// the fragment count is fixed when the pipeline is built, so the array of
// `simdgroup_float8x8` holding it can be indexed by constants and stay where it
// is put. The scratch falls to 5760 bytes, the round trips go, and the two
// things that a register accumulator genuinely cannot do element-wise — the
// online softmax's rescale and the final normalisation, both per row — are done
// as a diagonal matrix and through a staged copy respectively, because a
// fragment's lane mapping is not a documented thing to index by.
//
// Measured on a 795-token prefill of the 30-block model, on the device clock.
// This kernel's own share of it — total device time minus the same build with
// the kernel's body removed — fell from 33.2 ms to 23.5, which is 692 GFLOP/s to
// 978 over the 23.0 GFLOP of fragments it issues. Alternating the two whole
// builds in the same minutes puts the prefill at 191.1 ms of device time against
// 179.4, and the 2 ms between that 11.7 and this 9.7 is what a subtraction
// across two sessions costs; the direct comparison is the one to believe.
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

/// Output fragments one simdgroup may keep in registers.
///
/// **Sixteen, and the number is a measurement of the register file rather than a
/// preference.** A probe specialised this kernel's accumulator at every width and
/// read `maxTotalThreadsPerThreadgroup` back from the pipeline, which falls as
/// registers per thread rise. It falls monotonically — 1024 at four fragments,
/// 832 at eight, 576 at twelve, 448 at sixteen — and then stops: eighteen
/// fragments report the same 448 and twenty, twenty-four and thirty-two all
/// report 384. A cost that stops rising with the demand is the compiler
/// spilling rather than allocating, so sixteen is the last width where the
/// accumulator is genuinely in registers. A wider head keeps the threadgroup
/// form below, which is correct at every width and only slower.
#define FLASH_MAX_FRAGMENTS 16

/// The head dimension this pipeline was specialised for.
///
/// **Specialised because the accumulator cannot be a register array otherwise.**
/// A `simdgroup_matrix` array is only in registers if every index into it is a
/// compile-time constant, which needs a compile-time count, which needs the head
/// dimension. MSL will not let a function constant *size* an array — that is a
/// constant expression and a function constant is not one — but it will fold a
/// loop bound derived from one, and a fully unrolled loop over a fixed-size array
/// leaves the elements past the bound dead. So the array is declared at the
/// ceiling above and the loops stop at ``FLASH_FRAGMENTS``.
///
/// **Zero means "not specialised", and it is a value rather than an absence.**
/// A function constant that is merely left undefined cannot be read at all, not
/// even behind `is_function_constant_defined` in another constant's initialiser,
/// and a pipeline built without one is refused outright. So ``MetalContext``
/// passes zero for the pipeline it builds eagerly, which takes the head from its
/// parameters and keeps the threadgroup accumulator below — the arrangement this
/// kernel had before it was specialised at all.
constant uint FLASH_HEAD [[function_constant(0)]];
constant bool FLASH_SPECIALISED = FLASH_HEAD != 0;
constant uint FLASH_WIDTH = ((FLASH_SPECIALISED ? FLASH_HEAD : 8u) + 7) & ~7u;
constant uint FLASH_FRAGMENTS = FLASH_WIDTH / 8;
constant bool FLASH_IN_REGISTERS =
    FLASH_SPECIALISED && FLASH_FRAGMENTS <= FLASH_MAX_FRAGMENTS;

/// One prompt chunk's attention, one query tile per threadgroup.
///
/// `type` is the cache's element type; the staged query and the softmax weights
/// are stored in it too, because `simdgroup_multiply_accumulate` takes both
/// operands at one type. The accumulators are fp32 in every variant: a 795-long
/// contraction in fp16 loses its low bits, and the whole point of this engine is
/// that its greedy output matches llama.cpp's.
///
/// Reads a whole `FLASH_KEYS` block from every block's first slot, however few
/// of those positions `count` lets it score — the two fragment loops below have
/// compile-time extents and do not consult `count` — so it reads up to
/// `FLASH_KEYS - 1` positions past its last one, and past the last plane at the
/// end of the buffer. See ``MetalKeyValueCache``, which allocates that much
/// slack and zeroes it. Those rows are masked out of the score and multiplied by
/// a zero weight, so what they contain does not reach the output; that they are
/// *finite* does matter, since zero times a NaN is a NaN.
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
        /* Compile-time whenever the pipeline was specialised, which is what     */ \
        /* strength-reduces every plane address below as well as sizing the      */ \
        /* accumulator. */                                                          \
        const uint hd = FLASH_SPECIALISED ? FLASH_HEAD : p.headDimension;           \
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
        /* The output block is absent from the scratch when it lives in         */  \
        /* registers, which is the largest of the four and the reason the       */  \
        /* specialisation is worth its machinery: 16 rows of `width + 4` floats */  \
        /* against a 32 KiB ceiling decides how many threadgroups a core holds. */  \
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
        /* Four lanes to a row: lane `l` owns row `l / 4` and every fourth    */    \
        /* column from `l % 4`. The row reductions below are therefore two    */    \
        /* shuffles rather than a full `simd_max`. */                               \
        const uint row = lane / 4;                                                  \
        const uint segment = lane % 4;                                              \
        const uint query = row0 + row;                                              \
                                                                                    \
        /* The register accumulator, declared at the ceiling and used up to     */  \
        /* ``FLASH_FRAGMENTS``. Dead in the threadgroup form, where the loops   */  \
        /* below never run and the array never escapes. */                          \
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
            /* below address one contiguous run of positions -- but they read  */   \
            /* all FLASH_KEYS of it whatever `count` says, which is why the    */   \
            /* cache allocates a whole block of slack past its last plane. */       \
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
                if (FLASH_IN_REGISTERS) {                                           \
                    /* A fragment's lane mapping is not a documented thing to  */   \
                    /* index by, so a per-row scale cannot be applied element  */   \
                    /* by element the way a threadgroup array admits. It is    */   \
                    /* applied as a matrix instead: `diag(rescale) · O` scales */   \
                    /* row `r` by `rescale[r]`, which is the same arithmetic   */   \
                    /* through the units already multiplying. The score block  */   \
                    /* is the staging area, and it is free — the softmax above */   \
                    /* has read every score it will read. */                        \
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
            /* The weighted sum. Every fragment runs, including those past      */  \
            /* `count`: their weights are the exact zero the mask produced. */      \
            simdgroup_matrix<type, 8, 8> weights[FLASH_KEY_FRAGMENTS];              \
            for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                        \
                simdgroup_load(                                                     \
                    weights[j], blockWeights + j * 8, FLASH_BLOCK_STRIDE);          \
            }                                                                       \
            if (FLASH_IN_REGISTERS) {                                               \
                /* The whole reason for the specialisation: sixteen fragment   */   \
                /* round trips through threadgroup memory per key block become */   \
                /* nothing at all, and the multiplies read a register. */           \
                _Pragma("clang loop unroll(full)")                                  \
                for (uint i = 0; i < FLASH_FRAGMENTS; ++i) {                        \
                    for (uint j = 0; j < FLASH_KEY_FRAGMENTS; ++j) {                \
                        simdgroup_matrix<type, 8, 8> value;                         \
                        simdgroup_load(                                             \
                            value, values + (ulong)(j * 8) * hd + i * 8, hd);       \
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
                        simdgroup_load(value, values + (ulong)(j * 8) * hd + v, hd);\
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
            /* A fragment is stored through the score block and copied out from */  \
            /* there, for the same reason the rescale is a matrix: the lane      */ \
            /* mapping is not indexable. Once per threadgroup rather than once   */ \
            /* per key block, and it is what carries the bounds — a tile whose   */ \
            /* rows run past the chunk, and a head that is not a whole number of */ \
            /* fragments, both write nothing here rather than off the end. */       \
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
