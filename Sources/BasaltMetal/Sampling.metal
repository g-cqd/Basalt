// The two kernels that let one decode step feed the next without the host
// seeing either of them.
//
// **Why these exist.** A decode step's device time on this machine is already
// below the whole per-token budget of the engine it is measured against; what is
// left is host overhead, and the largest single term of it is not encoding —
// it is the round trip. Commit-to-GPU-start plus GPU-end-to-thread-wake was
// measured at ~460 us, paid once per token *because the host is in the loop*:
// submit, wait, read 196 KB of logits back, take an argmax, gather an embedding
// row, submit again. That term is irreducible per submission, so the only way to
// remove it is to submit less often — which needs the two things the host was
// doing between submissions to happen on the device instead.
//
//   * `argmax_f32` turns a logit row into a token identifier, in a device
//     buffer. It is not "a" argmax: it is *the* argmax
//     ``SamplingPolicy/argmax(_:)`` defines, tie rule included, because greedy
//     decoding has to produce the same identifiers it produced before or the
//     change is not a speed-up, it is a different model.
//   * `gather_*` reads that identifier and unpacks the embedding row it names,
//     so step k+1's input is produced by step k.
//
// **The tie rule is the whole correctness argument and it is stated twice.** The
// host takes the largest value and, among equal largest values, the lowest
// index. Two logits being bit-identical is not hypothetical at 49152 entries, so
// a reduction that took "some maximum" would agree with the host on most rows
// and disagree on the rows that matter. Here every thread keeps the earliest
// index attaining *its own* maximum (the update test is strictly greater), and
// the tree reduction prefers a strictly greater value and otherwise the smaller
// index. The global maximum is attained in at least one thread; each such thread
// reports its own earliest occurrence; the reduction takes the smallest index
// among the threads holding the largest value. That is the earliest occurrence
// overall, which is the host's answer index for index.
//
// A row with no maximum -- every entry NaN, or every entry -infinity -- updates
// nothing in any thread, so the sentinel survives the reduction and the answer
// is zero. That is also what the host does, and it is a row a diverged model
// really produces.

#include <metal_stdlib>

#include "QuantisedDecoders.h"

using namespace metal;

// ------------------------------------------------------------------- argmax

/// Threads one `argmax_f32` threadgroup runs, and the extent of its two
/// reduction arrays. A power of two, because the tree halves.
#define ARGMAX_THREADS 256

/// The sentinel for "this lane never saw anything above -infinity".
#define ARGMAX_NONE 0xFFFFFFFFu

struct ArgmaxParams {
    uint count;
    /// Which entry of the token buffer this step's answer is written to.
    uint slot;
    uint forbiddenCount;
};

/// Whether `index` is one of the identifiers this run suppresses.
///
/// Linear over a list that is one to three entries long in every real use — a
/// checkpoint's terminators under `--ignore-eos`. It is what the host's
/// `-infinity` mask amounts to, and doing it as a skip rather than as a mask
/// avoids writing to the logit row, which the next step is about to overwrite
/// anyway.
inline bool argmax_forbidden(uint index, device const uint *forbidden, uint count) {
    for (uint slot = 0; slot < count; ++slot) {
        if (forbidden[slot] == index) { return true; }
    }
    return false;
}

/// Writes the identifier of the largest logit into `tokens[p.slot]`.
///
/// One threadgroup, whatever the vocabulary: the row is 192 KB and the reduction
/// is memory-bound, so a second threadgroup would need a second dispatch to
/// combine the two and the barrier between them costs more than the arithmetic
/// it would overlap.
kernel void argmax_f32(
    device const float *logits [[buffer(0)]],
    device uint *tokens [[buffer(1)]],
    constant ArgmaxParams &p [[buffer(2)]],
    device const uint *forbidden [[buffer(3)]],
    uint lane [[thread_position_in_threadgroup]],
    uint width [[threads_per_threadgroup]]) {
    threadgroup float values[ARGMAX_THREADS];
    threadgroup uint indices[ARGMAX_THREADS];

    float best = -INFINITY;
    uint at = ARGMAX_NONE;
    for (uint index = lane; index < p.count; index += width) {
        if (argmax_forbidden(index, forbidden, p.forbiddenCount)) { continue; }
        const float value = logits[index];
        // Strictly greater, so a lane keeps the earliest index attaining its own
        // maximum. `>` is false against NaN, so a NaN never wins and a row of
        // them leaves the sentinel standing.
        if (value > best) {
            best = value;
            at = index;
        }
    }
    values[lane] = best;
    indices[lane] = at;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = width / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            const float other = values[lane + stride];
            const uint otherAt = indices[lane + stride];
            // Greater value wins; equal values go to the lower identifier. The
            // sentinel is `UINT_MAX`, so a lane that saw nothing loses every tie
            // to a lane that did.
            if (other > values[lane] || (other == values[lane] && otherAt < indices[lane])) {
                values[lane] = other;
                indices[lane] = otherAt;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0) {
        const uint chosen = indices[0];
        tokens[p.slot] = chosen == ARGMAX_NONE ? 0u : chosen;
    }
}

// ------------------------------------------------------------------- gather

struct GatherParams {
    /// Units of work one row decodes into: blocks-worth for a packed table,
    /// elements for a dense one.
    uint unitCount;
    /// Byte offset of the table inside its page-aligned buffer, exactly as every
    /// GEMV here takes it. `bytesNoCopy` rounds down to a page and a tensor
    /// starts wherever the file put it.
    uint weightOffset;
    /// Bytes between consecutive rows of the table.
    uint rowStride;
    /// Which entry of the token buffer names the row to read.
    uint slot;
    /// What the row is multiplied by on its way out — Gemma's `sqrt(d)`, and one
    /// everywhere else. Applied here rather than folded into the table for the
    /// reason ``LanguageModel/gather(token:from:width:scale:index:into:row:)``
    /// gives: the table is the model's largest tensor and is mapped.
    float scale;
    /// Byte offset of the scale plane inside its own page-aligned buffer. Zero
    /// for every packing that has no plane.
    uint scaleOffset;
    /// The same for the bias plane.
    uint biasOffset;
    /// Quantisation groups one row of the table spans. This is the whole of what
    /// indexing a sibling plane by a device-side token costs: the planes are
    /// row-major over the same rows as the weights, so group `g` of row `r` is
    /// entry `r * groupsPerRow + g`, which is arithmetic the thread already has.
    uint groupsPerRow;
    /// Weights sharing one scale and bias.
    uint groupSize;
};

/// Writes decoded weights out, scaled — the gather's consumer.
///
/// A third sink beside `StoreSink` and `HalfStoreSink` rather than a multiply
/// afterwards, because a second pass over the row would be a second dispatch and
/// a barrier for 576 floats.
struct ScaleSink {
    device float *out;
    float scale;
    inline void emit(uint index, float weight) { out[index] = weight * scale; }
    inline void emit4(uint index, float4 weights) {
        *(device float4 *)(out + index) = weights * scale;
    }
};

/// Unpacks the one row of a packed table that `tokens[p.slot]` names.
///
/// The same decoders the GEMV and the dequantise families call, so a row
/// gathered on the device is the row `BlockDequantiser` produces on the host —
/// which is what makes a chained decode step's input identical to an unchained
/// one's.
#define GATHER_KERNEL(name, decoder)                                                \
    kernel void name(                                                               \
        device const uchar *tableBytes [[buffer(0)]],                               \
        device float *out [[buffer(1)]],                                            \
        constant GatherParams &p [[buffer(2)]],                                     \
        device const uint *tokens [[buffer(3)]],                                    \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        device const uchar *row =                                                   \
            tableBytes + p.weightOffset + (ulong)tokens[p.slot] * p.rowStride;      \
        ScaleSink sink{out, p.scale};                                               \
        decoder(row, unit, sink);                                                   \
    }

GATHER_KERNEL(gather_q4_0, decodeQ4_0)
GATHER_KERNEL(gather_q4_1, decodeQ4_1)
GATHER_KERNEL(gather_q5_0, decodeQ5_0)
GATHER_KERNEL(gather_q5_1, decodeQ5_1)
GATHER_KERNEL(gather_q8_0, decodeQ8_0)
GATHER_KERNEL(gather_q4_K, decodeQ4_K)
GATHER_KERNEL(gather_q5_K, decodeQ5_K)
GATHER_KERNEL(gather_q6_K, decodeQ6_K)

/// The same for a table whose scale and bias live in sibling planes.
///
/// **The obstacle this was refused for does not survive being written down.**
/// The objection was that a gather would have to index two more tensors from a
/// token the host never sees. It does — and so does every GEMV in this file:
/// `GEMV_MLX_KERNEL` computes `groupBase = row * p.groupsPerRow` for a row it
/// learns from `threadgroup_position_in_grid`, which the host has not seen
/// either. The only difference here is where the row comes from, and a load
/// from `tokens[p.slot]` costs one dependent read that the weight pointer
/// already pays. Two extra buffers, one multiply, and the refusal is gone.
///
/// The planes get their own offsets rather than sharing `weightOffset`: they are
/// three separate tensors wrapped as three separate page-aligned buffers, and
/// each starts wherever the file put it.
#define GATHER_MLX_KERNEL(name, decoder)                                            \
    kernel void name(                                                               \
        device const uchar *tableBytes [[buffer(0)]],                               \
        device float *out [[buffer(1)]],                                            \
        constant GatherParams &p [[buffer(2)]],                                     \
        device const uint *tokens [[buffer(3)]],                                    \
        device const uchar *scales [[buffer(4)]],                                   \
        device const uchar *biases [[buffer(5)]],                                   \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        const uint row = tokens[p.slot];                                            \
        ScaleSink sink{out, p.scale};                                               \
        decoder(tableBytes + p.weightOffset + (ulong)row * p.rowStride,             \
                scales + p.scaleOffset, biases + p.biasOffset,                      \
                row * p.groupsPerRow, p.groupSize, unit, sink);                     \
    }

GATHER_MLX_KERNEL(gather_mlx4, decodeMLX4)
GATHER_MLX_KERNEL(gather_mlx8, decodeMLX8)

/// The same for a table stored as fp32.
///
/// `unitCount` is the row's element count here rather than a block count, and
/// the loads are scalar: the table's offset inside its page-aligned buffer is an
/// arbitrary multiple of four, so a `float4` load would need an alignment the
/// host cannot promise. A row is a few hundred elements once per token.
kernel void gather_f32(
    device const uchar *tableBytes [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant GatherParams &p [[buffer(2)]],
    device const uint *tokens [[buffer(3)]],
    uint element [[thread_position_in_grid]]) {
    if (element >= p.unitCount) { return; }
    device const uchar *row = tableBytes + p.weightOffset + (ulong)tokens[p.slot] * p.rowStride;
    const float value = *(device const float *)(row + (ulong)element * 4);
    out[element] = value * p.scale;
}

/// The same for a table stored as fp16.
///
/// The widening is exact — every fp16 is an fp32 — so this agrees with
/// `BlockDequantiser` bit for bit, which is the property the chained path rests
/// on.
kernel void gather_f16(
    device const uchar *tableBytes [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant GatherParams &p [[buffer(2)]],
    device const uint *tokens [[buffer(3)]],
    uint element [[thread_position_in_grid]]) {
    if (element >= p.unitCount) { return; }
    device const uchar *row = tableBytes + p.weightOffset + (ulong)tokens[p.slot] * p.rowStride;
    out[element] = loadHalf(row + (ulong)element * 2) * p.scale;
}
