// The kernels a whole decode step needs beyond its matrix multiplies.
//
// **Why they exist now and did not before.** `MetalBackend` deliberately shipped
// no normalisation, softmax, rotation or activation, and the reason recorded
// there was correct: each is a cheap elementwise pass whose cost at decode is
// dominated by the submission floor, so shipping them individually would add
// four round trips per layer — at a measured 145-193 µs each — to save
// arithmetic that was never the bottleneck.
//
// That argument is about *separate dispatches*, and it does not survive contact
// with a shared command buffer. Encoded back to back into one buffer with one
// commit, 211 kernels measured 0.47 ms against 25.9 ms as 211 round trips. Inside
// that arrangement every kernel here is free, and the same reasoning makes the
// attention reduction — score, mask, softmax, weighted sum — worth fusing at
// last: it is one dispatch out of ~480 rather than 30 new round trips.
//
// Every kernel reads and writes fp32 activations, matching the GEMV kernels
// beside them, so a value passes between them with no conversion.
#include <metal_stdlib>
using namespace metal;

/// 256 threads, eight simdgroups of 32. The reduction kernels below carve
/// threadgroup memory by simdgroup, so this number is load-bearing rather than
/// an occupancy knob.
#define FUSED_THREADS 256
#define FUSED_SIMDGROUPS 8

struct NormParams {
    uint rowLength;
    uint rowCount;
    uint hasGain;
    float epsilon;
};

struct RopeParams {
    uint headDimension;
    uint headCount;
    uint tokenCount;
    uint interleaved;
};

struct ElementwiseParams {
    uint count;
    uint mode;
};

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

// ------------------------------------------------------------ normalisation

/// `x / sqrt(mean(x²) + ε) · gain`, one threadgroup per row.
///
/// The epsilon goes inside the square root, which is where every implementation
/// this engine must agree with puts it; outside, it would change the result by
/// about half a percent at typical magnitudes — small enough to look like
/// rounding and large enough to shift a logit ranking.
///
/// The sum is reassociated across 256 lanes rather than accumulated left to
/// right. That is the one deliberate numerical departure from the reference, it
/// moves a normalised value by a few units in the last place, and what checks it
/// is that greedy output over a whole model is unchanged.
kernel void rms_norm(
    device const float *x [[buffer(0)]],
    device const float *gain [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rowCount) { return; }
    threadgroup float partial[FUSED_SIMDGROUPS];
    device const float *source = x + (ulong)row * p.rowLength;
    device float *destination = y + (ulong)row * p.rowLength;

    float sum = 0.0f;
    for (uint i = tid; i < p.rowLength; i += FUSED_THREADS) {
        const float value = source[i];
        sum = fma(value, value, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) { partial[sg] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) { total += partial[s]; }

    const float scale = 1.0f / sqrt(total / (float)p.rowLength + p.epsilon);
    for (uint i = tid; i < p.rowLength; i += FUSED_THREADS) {
        destination[i] = source[i] * scale * (p.hasGain != 0 ? gain[i] : 1.0f);
    }
}

// ------------------------------------------------------------------- rotary

/// `x·cos + rotate_half(x)·sin`, one thread per rotated pair.
///
/// The tables carry the activation's own shape and hold the same angle at both
/// elements of a pair, which is the convention ``GraphOperation/rope`` documents.
/// So this kernel never evaluates a trigonometric function, never derives a
/// frequency series, and knows nothing about positions: the host computed the
/// angles with the same `cosf` and `sinf` the reference implementation uses, so
/// a rotation here is bit-for-bit the rotation the per-operation path produces.
kernel void rope_apply(
    device const float *x [[buffer(0)]],
    device const float *cosine [[buffer(1)]],
    device const float *sine [[buffer(2)]],
    device float *y [[buffer(3)]],
    constant RopeParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    const uint halfWidth = p.headDimension / 2;
    if (halfWidth == 0 || gid >= p.tokenCount * p.headCount * halfWidth) { return; }
    const uint pair = gid % halfWidth;
    const uint rest = gid / halfWidth;
    const uint head = rest % p.headCount;
    const uint token = rest / p.headCount;
    const uint base = (token * p.headCount + head) * p.headDimension;
    // Interleaved (i, i+1) is GGUF's `norm`; halved (i, i + headDim/2) is what
    // Hugging Face and MLX write. Both are in the wild at identical shapes and
    // choosing wrongly gives fluent text that ignores word order.
    const uint first = p.interleaved != 0 ? 2 * pair : pair;
    const uint second = p.interleaved != 0 ? 2 * pair + 1 : pair + halfWidth;
    const float c = cosine[base + first];
    const float s = sine[base + first];
    const float a = x[base + first];
    const float b = x[base + second];
    y[base + first] = a * c - b * s;
    y[base + second] = a * s + b * c;
}

// -------------------------------------------------------------- elementwise

/// The error function, which this Metal standard library does not provide.
///
/// Abramowitz & Stegun 7.1.26, whose stated worst absolute error is 1.5e-7 —
/// at the noise floor of fp32 for a function bounded by one, and therefore
/// invisible against the exact `erff` the reference implementation calls. The
/// alternative was to refuse ``ActivationFunction/gelu`` in a compiled region
/// and lose every checkpoint that uses the exact form; the alternative *within*
/// the kernel, Winitzki's closed form, is 1e-4 and would be a different model.
inline float error_function(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float a = abs(x);
    const float t = 1.0f / fma(0.3275911f, a, 1.0f);
    float polynomial = fma(1.061405429f, t, -1.453152027f);
    polynomial = fma(polynomial, t, 1.421413741f);
    polynomial = fma(polynomial, t, -0.284496736f);
    polynomial = fma(polynomial, t, 0.254829592f);
    return sign * (1.0f - polynomial * t * exp(-a * a));
}

/// Every pointwise node in one kernel, selected by `mode`.
///
/// One kernel rather than six because each is two loads and a store, so the
/// difference between them is a predicted branch and the difference between six
/// pipelines and one is six pipeline switches per layer on the encoder.
/// A unary mode is passed the same buffer twice.
kernel void elementwise(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant ElementwiseParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) { return; }
    const float x = a[gid];
    switch (p.mode) {
    case 0: y[gid] = x + b[gid]; break;
    case 1: y[gid] = x * b[gid]; break;
    case 2: y[gid] = x - b[gid]; break;
    // `x · sigmoid(x)`, written as the reference writes it.
    case 3: y[gid] = x / (1.0f + exp(-x)); break;
    // The exact error-function form. The tanh approximation some models were
    // trained against differs by up to 0.003 absolute and is a different
    // operation, refused by the lowering rather than substituted here.
    case 4: y[gid] = 0.5f * x * (1.0f + error_function(x * 0.70710678f)); break;
    default: y[gid] = x; break;
    }
}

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
