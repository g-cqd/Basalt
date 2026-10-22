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
};

struct SplitParams {
    uint headDimension;
    uint headCount;
    uint tokens;
    uint part;          // 0: the queries, 1: the gate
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

/// A key's width is at most four float4 per lane.
#define DELTA_MAX_VECTORS 4

constant uint DELTA_THREADGROUP_ROWS = 8;

/// One simdgroup per (value head, row `j`). The rows of a head's matrix never read one another: row `j` needs the head's key and query, its own value `v[j]`, and the scalars `beta` and the decay, so a simdgroup keeps its row of `S` in registers (four floats a lane at a key width of 128) and walks every token of the chunk. The two dot products over the key axis are a lane's partial sum and one `simd_sum` each.
/// `S <- S * exp(g); d = (v - S k) * beta; S <- S + d k^T; o = S q`, in the oracle's order. The query and key arrive already normalised.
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
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint head = group.y;
    const uint row = group.x * DELTA_THREADGROUP_ROWS + sg;
    // The whole simdgroup leaves together, so the reductions below stay uniform.
    if (row >= p.valueHeadDimension || head >= p.valueHeadCount) { return; }
    const uint keyDimension = p.keyHeadDimension;
    const uint vectors = keyDimension / 4;
    const uint keyWidth = p.keyHeadCount * keyDimension;
    const uint valueWidth = p.valueHeadCount * p.valueHeadDimension;
    const uint ratio = p.valueHeadCount / p.keyHeadCount;
    const uint keyHead = p.grouped != 0 ? head / ratio : head % p.keyHeadCount;

    device float4 *stored = (device float4 *)(state + p.stateOffset
        + ((ulong)head * p.valueHeadDimension + row) * keyDimension);
    float4 s[DELTA_MAX_VECTORS];
    for (uint m = 0; m < DELTA_MAX_VECTORS; ++m) {
        const uint index = lane + 32 * m;
        s[m] = index < vectors ? stored[index] : float4(0.0f);
    }
    const float bias = timeStepBias[head];
    const float rate = decayRate[head];

    for (uint t = 0; t < p.tokens; ++t) {
        device const float4 *query =
            (device const float4 *)(qk + (ulong)t * 2 * keyWidth + keyHead * keyDimension);
        device const float4 *key = query + keyWidth / 4;
        const float strength = 1.0f / (1.0f + precise::exp(-beta[t * p.valueHeadCount + head]));
        const float biased = alpha[t * p.valueHeadCount + head] + bias;
        // The softplus saturates to the identity; the guard keeps `exp` finite.
        const float softplus = biased > 20.0f ? biased : precise::log(1.0f + precise::exp(biased));
        const float retention = precise::exp(softplus * rate);
        const float value =
            conv[(ulong)t * p.valueStride + 2 * keyWidth + head * p.valueHeadDimension + row];

        float partial = 0.0f;
        for (uint m = 0; m < DELTA_MAX_VECTORS; ++m) {
            const uint index = lane + 32 * m;
            if (index < vectors) {
                s[m] *= retention;
                partial += dot(s[m], key[index]);
            }
        }
        const float projected = simd_sum(partial);
        const float correction = (value - projected) * strength;
        partial = 0.0f;
        for (uint m = 0; m < DELTA_MAX_VECTORS; ++m) {
            const uint index = lane + 32 * m;
            if (index < vectors) {
                s[m] += key[index] * correction;
                partial += dot(s[m], query[index]);
            }
        }
        const float read = simd_sum(partial);
        if (lane == 0) { out[(ulong)t * valueWidth + head * p.valueHeadDimension + row] = read; }
    }
    for (uint m = 0; m < DELTA_MAX_VECTORS; ++m) {
        const uint index = lane + 32 * m;
        if (index < vectors) { stored[index] = s[m]; }
    }
}

/// A gated attention block's query projection is `[query | gate]` per head, head after head; this copies one of the two halves out, so the queries and the gate are each an ordinary `[heads * dimension, tokens]` activation.
kernel void split_query_gate(
    device const float *in [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant SplitParams &p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.tokens * p.headCount * p.headDimension) { return; }
    const uint element = gid % p.headDimension;
    const uint slot = gid / p.headDimension;
    out[gid] = in[(ulong)slot * 2 * p.headDimension + p.part * p.headDimension + element];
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
