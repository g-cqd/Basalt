// The kernels a gated delta-net block runs between its projections: a short causal convolution, the per-head L2 normalisation of queries and keys, the delta-rule recurrence, and the two reshapes a gated attention block needs. Every one reads and writes fp32 activations, and every recurrent one rewrites its state in place in a buffer the cache owns.
// One kernel serves a decode step and a prompt chunk: the token loop is inside the kernel, so a single token is the loop's one trip. State is read once before the loop and written once after it, which is what lets a chunk of tokens keep the matrix in registers.
#include <metal_stdlib>
#include "Activation.h"
using namespace metal;

/// Every struct here is the C twin of one in `KernelParameters.swift`, field for field.
struct ConvolutionParams {
    uint channels;
    uint tokens;
    uint width;         // taps, the newest input included
    uint stateOffset;   // floats into the history plane at which this block's history starts
    uint saveAfter;     // the token after which the history is also written to `saved`; none when past the chunk
};

struct L2NormParams {
    uint headDimension;
    uint headCount;     // query heads then key heads
    uint keyHeadCount;  // the first this many heads are queries
    uint tokens;
    uint inputStride;   // floats between one token's row and the next, in the input
    uint outputStride;
    float epsilon;
    float queryScale;
};

struct DeltaParams {
    uint keyHeadCount;
    uint valueHeadCount;
    uint keyHeadDimension;
    uint valueHeadDimension;
    uint tokens;
    uint grouped;       // value head h reads key head h / ratio, not h % keyHeads
    uint stateOffset;   // floats into the delta plane at which this block's matrices start
    uint valueStride;   // floats between one token's row and the next in the convolution output
    uint saveAfter;     // the token after which the matrices are also written to `saved`; none when past the chunk
};

struct SplitParams {
    uint headDimension;
    uint headCount;
    uint tokens;
    uint part;          // 0 ..< strideParts
    uint strideParts;   // 0 or 2 for standard [query | gate], or N for general N-way split
};

struct PartialRopeParams {
    uint headDimension;
    uint rotaryDimension;
    uint headCount;
    uint tokenCount;
    uint tableOffset;
};

#define CONV_MAX_TAPS 8

/// A thread owns one channel and walks every token, holding the last `width - 1` raw inputs in registers. Taps are channel-major (`[channel][tap]`), the layout the file stores. History is `[tap][channel]`, oldest tap first, so a thread's loads and stores are contiguous across the simdgroup.
/// The sum is the host oracle's, in its order: the newest tap first, then the older ones.
kernel void conv1d_silu(
    device const float *x [[buffer(0)]],
    device const float *taps [[buffer(1)]],
    device float *history [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant ConvolutionParams &p [[buffer(4)]],
    device float *saved [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.channels) { return; }
    const uint channel = gid;
    const uint older = p.width - 1;
    float tap[CONV_MAX_TAPS];
    float window[CONV_MAX_TAPS];
    for (uint k = 0; k < CONV_MAX_TAPS; ++k) {
        tap[k] = k < p.width ? taps[channel * p.width + k] : 0.0f;
        window[k] = k < older ? history[p.stateOffset + k * p.channels + channel] : 0.0f;
    }
    float newest = 0.0f;
    for (uint k = 0; k < CONV_MAX_TAPS; ++k) {
        if (k == older) { newest = tap[k]; }
    }
    for (uint t = 0; t < p.tokens; ++t) {
        const float input = x[t * p.channels + channel];
        float sum = newest * input;
        for (uint k = 0; k < CONV_MAX_TAPS; ++k) {
            if (k < older) { sum += tap[k] * window[k]; }
        }
        out[t * p.channels + channel] = silu_of(sum);
        // Slide the window one token: the oldest input leaves, this one enters.
        for (uint k = 0; k + 1 < CONV_MAX_TAPS; ++k) {
            if (k + 1 < older) { window[k] = window[k + 1]; }
            if (k + 1 == older) { window[k] = input; }
        }
        // The history as it stands after this token, for a speculative verify pass to return to.
        if (t == p.saveAfter) {
            for (uint k = 0; k < older; ++k) { saved[p.stateOffset + k * p.channels + channel] = window[k]; }
        }
    }
    for (uint k = 0; k < older; ++k) {
        history[p.stateOffset + k * p.channels + channel] = window[k];
    }
}

/// One simdgroup per (token, head), so no threadgroup memory and no barrier. `x / sqrt(sum(x^2) + epsilon)`, the query alone then scaled; the scale is formed first and applied after, as the oracle does.
kernel void l2norm_heads(
    device const float *in [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant L2NormParams &p [[buffer(2)]],
    uint item [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint unit = group * 8 + item;
    if (unit >= p.tokens * p.headCount) { return; }
    const uint token = unit / p.headCount;
    const uint head = unit - token * p.headCount;
    device const float *source = in + (ulong)token * p.inputStride + head * p.headDimension;
    device float *destination = out + (ulong)token * p.outputStride + head * p.headDimension;
    float sum = 0.0f;
    for (uint i = lane; i < p.headDimension; i += 32) { sum = fma(source[i], source[i], sum); }
    sum = simd_sum(sum);
    const float scale = (head < p.keyHeadCount ? p.queryScale : 1.0f) / sqrt(sum + p.epsilon);
    for (uint i = lane; i < p.headDimension; i += 32) { destination[i] = source[i] * scale; }
}

/// A key row is at most 128 wide: one float4 a lane. A wider one would be a second vector a lane, and the loops over vectors below would cost an unrolled, predicated copy of the arithmetic for a key width no checkpoint has; `HybridBlockLowering` refuses it instead.
#define DELTA_MAX_VECTORS 1

/// Rows of a head's matrix one simdgroup carries, and so rows a threadgroup of eight simdgroups covers.
#define DELTA_SIMDGROUP_ROWS 1
#define DELTA_GROUP_ROWS (8 * DELTA_SIMDGROUP_ROWS)

/// Tokens a threadgroup stages at once: their two scalars, and a slab of `DELTA_GROUP_ROWS` values (read) and results (written) each.
#define DELTA_SEGMENT 256

/// The threadgroup width the delta rule is dispatched at (`MetalKernel.threadsPerThreadgroup`): eight simdgroups, one a row.
#define DELTA_THREADS (32 * DELTA_GROUP_ROWS)

/// One simdgroup per `DELTA_SIMDGROUP_ROWS` rows of one value head's matrix. (One: with a key row in a single float4 a lane, two rows to a simdgroup measured 1.88 ms against 1.54 for one, on the chunk below.) The rows of a head's matrix never read one another (row `j` needs the head's key and query, its own `v[j]`, and two scalars), so a simdgroup keeps its rows of `S` in registers (four float4 a lane a row at a key width of 128) and walks every token of the chunk. The two dot products over the key axis are a lane's partial sum and one `simd_sum` each, per row.
/// `S <- S * exp(g); d = (v - S k) * beta; S <- S + d k^T; o = S q`, in the oracle's order. The query and key arrive already normalised.
///
/// **A chain exposes latency, so this is built to have little to expose.** Each token's turn used to begin with a global load of its value, a read of its two scalars (four transcendentals, recomputed by every row) and end with a one-float scattered store. Measured alone on a 512-token chunk of 16 heads of 128 by 128: 3.67 ms; with the value load removed 2.08, the scalar read 2.70, the store 2.31, the reductions 3.37. A threadgroup stages `DELTA_SEGMENT` tokens at a time through threadgroup memory: it loads their values (a row group's values for a token are contiguous in memory: one coalesced access), computes each token's two scalars once in parallel across its threads, runs the recurrence reading both from threadgroup memory, and writes the results back as the same slab. Together with a key row held in one float4 a lane (the loops over a second to fourth vector were an unrolled, predicated copy of the arithmetic for a width no checkpoint has: 3.1 ms to 1.9) and one row a simdgroup, the same chunk now takes 1.54 ms.
kernel void delta_rule(
    device const float *qk [[buffer(0)]],
    device const float *conv [[buffer(1)]],
    device const float *beta [[buffer(2)]],
    device const float *alpha [[buffer(3)]],
    device const float *timeStepBias [[buffer(4)]],
    device const float *decayRate [[buffer(5)]],
    device float *state [[buffer(6)]],
    device float *out [[buffer(7)]],
    constant DeltaParams &p [[buffer(8)]],
    device float *saved [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 gates[DELTA_SEGMENT];
    threadgroup float slab[DELTA_SEGMENT * DELTA_GROUP_ROWS];
    const uint head = group.y;
    const uint rowBase = group.x * DELTA_GROUP_ROWS;
    const uint keyDimension = p.keyHeadDimension;
    const uint vectors = keyDimension / 4;
    const uint keyWidth = p.keyHeadCount * keyDimension;
    const uint valueWidth = p.valueHeadCount * p.valueHeadDimension;
    const uint ratio = p.valueHeadCount / p.keyHeadCount;
    const uint keyHead = p.grouped != 0 ? head / ratio : head % p.keyHeadCount;
    const float bias = timeStepBias[head];
    const float rate = decayRate[head];
    // Not an early return: every thread must reach the barriers. A simdgroup's rows are active together or not at all, so the reductions stay uniform.
    const bool active = head < p.valueHeadCount;

    bool live[DELTA_SIMDGROUP_ROWS];
    float4 s[DELTA_SIMDGROUP_ROWS][DELTA_MAX_VECTORS];
    for (uint r = 0; r < DELTA_SIMDGROUP_ROWS; ++r) {
        const uint row = rowBase + sg * DELTA_SIMDGROUP_ROWS + r;
        live[r] = active && row < p.valueHeadDimension;
        device float4 *stored = (device float4 *)(state + p.stateOffset
            + ((ulong)head * p.valueHeadDimension + row) * keyDimension);
        for (uint m = 0; m < DELTA_MAX_VECTORS; ++m) {
            const uint index = lane + 32 * m;
            s[r][m] = live[r] && index < vectors ? stored[index] : float4(0.0f);
        }
    }

    for (uint first = 0; first < p.tokens; first += DELTA_SEGMENT) {
        const uint count = min((uint)DELTA_SEGMENT, p.tokens - first);
        for (uint i = tid; i < count * DELTA_GROUP_ROWS; i += DELTA_THREADS) {
            const uint token = i / DELTA_GROUP_ROWS;
            const uint row = rowBase + i % DELTA_GROUP_ROWS;
            slab[i] = active && row < p.valueHeadDimension
                ? conv[(ulong)(first + token) * p.valueStride + 2 * keyWidth
                    + head * p.valueHeadDimension + row]
                : 0.0f;
        }
        for (uint i = tid; i < count; i += DELTA_THREADS) {
            const uint at = (first + i) * p.valueHeadCount + head % p.valueHeadCount;
            const float strength = 1.0f / (1.0f + precise::exp(-beta[at]));
            const float biased = alpha[at] + bias;
            // The softplus saturates to the identity; the guard keeps `exp` finite.
            const float softplus =
                biased > 20.0f ? biased : precise::log(1.0f + precise::exp(biased));
            gates[i] = float2(strength, precise::exp(softplus * rate));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint i = 0; i < count; ++i) {
                device const float4 *query = (device const float4 *)(qk
                    + (ulong)(first + i) * 2 * keyWidth + keyHead * keyDimension);
                device const float4 *key = query + keyWidth / 4;
                const float2 gate = gates[i];
                float partial[DELTA_SIMDGROUP_ROWS];
                for (uint r = 0; r < DELTA_SIMDGROUP_ROWS; ++r) {
                    partial[r] = 0.0f;
                    for (uint m = 0; m < DELTA_MAX_VECTORS; ++m) {
                        const uint index = lane + 32 * m;
                        if (index < vectors) {
                            s[r][m] *= gate.y;
                            partial[r] += dot(s[r][m], key[index]);
                        }
                    }
                }
                // Each loop below runs over every row before the next begins, so that the rows' reductions are in flight together instead of one after another.
                float correction[DELTA_SIMDGROUP_ROWS];
                for (uint r = 0; r < DELTA_SIMDGROUP_ROWS; ++r) {
                    correction[r] = simd_sum(partial[r]);
                }
                for (uint r = 0; r < DELTA_SIMDGROUP_ROWS; ++r) {
                    correction[r] =
                        (slab[i * DELTA_GROUP_ROWS + sg * DELTA_SIMDGROUP_ROWS + r] - correction[r])
                        * gate.x;
                    partial[r] = 0.0f;
                }
                for (uint r = 0; r < DELTA_SIMDGROUP_ROWS; ++r) {
                    for (uint m = 0; m < DELTA_MAX_VECTORS; ++m) {
                        const uint index = lane + 32 * m;
                        if (index < vectors) {
                            s[r][m] += key[index] * correction[r];
                            partial[r] += dot(s[r][m], query[index]);
                        }
                    }
                }
                for (uint r = 0; r < DELTA_SIMDGROUP_ROWS; ++r) {
                    const float read = simd_sum(partial[r]);
                    if (lane == 0) {
                        slab[i * DELTA_GROUP_ROWS + sg * DELTA_SIMDGROUP_ROWS + r] = read;
                    }
                }
                // The matrices as they stand after this token, for a speculative verify pass to return to.
                if (first + i == p.saveAfter) {
                    for (uint r = 0; r < DELTA_SIMDGROUP_ROWS; ++r) {
                        const uint row = rowBase + sg * DELTA_SIMDGROUP_ROWS + r;
                        device float4 *copy = (device float4 *)(saved + p.stateOffset
                            + ((ulong)head * p.valueHeadDimension + row) * keyDimension);
                        for (uint m = 0; m < DELTA_MAX_VECTORS; ++m) {
                            const uint index = lane + 32 * m;
                            if (live[r] && index < vectors) { copy[index] = s[r][m]; }
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < count * DELTA_GROUP_ROWS; i += DELTA_THREADS) {
            const uint token = i / DELTA_GROUP_ROWS;
            const uint row = rowBase + i % DELTA_GROUP_ROWS;
            if (active && row < p.valueHeadDimension) {
                out[(ulong)(first + token) * valueWidth + head * p.valueHeadDimension + row] =
                    slab[i];
            }
        }
        // The next segment's loads overwrite the slab this one has just been read from.
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = 0; r < DELTA_SIMDGROUP_ROWS; ++r) {
        const uint row = rowBase + sg * DELTA_SIMDGROUP_ROWS + r;
        device float4 *stored = (device float4 *)(state + p.stateOffset
            + ((ulong)head * p.valueHeadDimension + row) * keyDimension);
        for (uint m = 0; m < DELTA_MAX_VECTORS; ++m) {
            const uint index = lane + 32 * m;
            if (live[r] && index < vectors) { stored[index] = s[r][m]; }
        }
    }
}

/// Splits `[tokens, headCount, strideParts, headDimension]` selecting `part` (`0 ..< strideParts`).
/// For standard query/gate split, `strideParts = 2` (or 0 for legacy default 2) and `part = 0 | 1`.
/// For Gemma 4 PLE slicing, `headCount = 1`, `strideParts = activeLayers`, `part = relLayer`.
kernel void split_query_gate(
    device const float *in [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant SplitParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.tokens * p.headCount * p.headDimension) { return; }
    const uint element = gid % p.headDimension;
    const uint slot = gid / p.headDimension;
    const uint parts = p.strideParts != 0u ? p.strideParts : 2u;
    out[gid] = in[(ulong)slot * parts * p.headDimension + p.part * p.headDimension + element];
}

/// Turns the first `rotaryDimension` elements of every head, element `i` against `i + rotaryDimension/2`, and copies the rest of the head through. The tables are the ordinary full-width ones; only the first `rotaryDimension/2` entries of a head's row are read. The pair is `rotate_pair`'s arithmetic, so a rotated element is what the host oracle computes to the bit.
kernel void rope_partial_apply(
    device const float *x [[buffer(0)]],
    device const float *cosine [[buffer(1)]],
    device const float *sine [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant PartialRopeParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.tokenCount * p.headCount * p.headDimension) { return; }
    const uint element = gid % p.headDimension;
    const uint base = gid - element;
    if (element >= p.rotaryDimension) {
        y[gid] = x[gid];
        return;
    }
    const uint halfWidth = p.rotaryDimension / 2;
    const bool first = element < halfWidth;
    const uint pair = first ? element : element - halfWidth;
    const uint table = p.tableOffset + base + pair;
    const float a = x[base + pair];
    const float b = x[base + pair + halfWidth];
    const float c = cosine[table];
    const float s = sine[table];
    y[gid] = first ? a * c - b * s : a * s + b * c;
}
