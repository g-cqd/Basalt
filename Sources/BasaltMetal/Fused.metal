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
    /// Element offset at which this step's cosine and sine tables begin. Zero
    /// for a region submitted on its own.
    uint tableOffset;
};

struct ElementwiseParams {
    uint count;
    uint mode;
    // Width of a right operand that is one row repeated across every row of the
    // left. Equal to `count` when there is nothing to broadcast, which is what a
    // decode step's every node has.
    uint rowLength;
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

/// `a + b`, written out, and then that sum normalised — one launch for what a
/// residual and the normalisation after it would otherwise take two.
///
/// **Both results are stored because both are read.** A block's residual stream
/// feeds the normalisation in front of the next sub-block *and* the addition at
/// the end of it, so the sum is a value the region genuinely needs and not an
/// intermediate this could keep in registers. What is saved is the launch and
/// the pass: the unfused pair reads `a` and `b`, writes the sum, then reads the
/// sum twice more and writes the normalised row — five passes over the row
/// against this kernel's three.
///
/// **The arithmetic is the unfused arithmetic, in the same order.** The sum is
/// one fp32 add per element, exactly what `elementwise` in add mode computes;
/// the reduction below is the same `fma` chain over the same values in the same
/// order as `rms_norm`; and the scaling reads the stored sum rather than a
/// re-added copy, so there is no second rounding of anything. This kernel is
/// bit-identical to the two it replaces, which is why it needs no tolerance
/// argument.
///
/// The second loop reads `sum_out` at exactly the indices the thread wrote in
/// the first, with the same `tid`-strided walk, so no barrier stands between
/// them: a thread reads only its own stores.
kernel void rms_norm_residual(
    device const float *a [[buffer(0)]],
    device const float *gain [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant NormParams &p [[buffer(3)]],
    device const float *b [[buffer(4)]],
    device float *sum_out [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rowCount) { return; }
    threadgroup float partial[FUSED_SIMDGROUPS];
    const ulong base = (ulong)row * p.rowLength;
    device const float *left = a + base;
    device const float *right = b + base;
    device float *added = sum_out + base;
    device float *destination = y + base;

    float sum = 0.0f;
    for (uint i = tid; i < p.rowLength; i += FUSED_THREADS) {
        const float value = left[i] + right[i];
        added[i] = value;
        sum = fma(value, value, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0) { partial[sg] = sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < FUSED_SIMDGROUPS; ++s) { total += partial[s]; }

    const float scale = 1.0f / sqrt(total / (float)p.rowLength + p.epsilon);
    for (uint i = tid; i < p.rowLength; i += FUSED_THREADS) {
        destination[i] = (left[i] + right[i]) * scale * (p.hasGain != 0 ? gain[i] : 1.0f);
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
    // Where this step's tables start. Zero for a region submitted on its own;
    // `k * width` for step k of a chained decode, whose N sets of tables are
    // staged end to end because the host cannot write between two dispatches of
    // a command buffer it has already committed.
    const uint table = p.tableOffset + base;
    // Interleaved (i, i+1) is GGUF's `norm`; halved (i, i + headDim/2) is what
    // Hugging Face and MLX write. Both are in the wild at identical shapes and
    // choosing wrongly gives fluent text that ignores word order.
    const uint first = p.interleaved != 0 ? 2 * pair : pair;
    const uint second = p.interleaved != 0 ? 2 * pair + 1 : pair + halfWidth;
    const float c = cosine[table + first];
    const float s = sine[table + first];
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

/// `x · sigmoid(x)`, written as the reference writes it.
inline float silu_of(float x) { return x / (1.0f + exp(-x)); }

/// The exact error-function form. The tanh approximation some models were
/// trained against differs by up to 0.003 absolute and is a different operation,
/// refused by the lowering rather than substituted here.
inline float gelu_of(float x) {
    return 0.5f * x * (1.0f + error_function(x * 0.70710678f));
}

/// Every pointwise node in one kernel, selected by `mode`.
///
/// One kernel rather than six because each is two loads and a store, so the
/// difference between them is a predicted branch and the difference between six
/// pipelines and one is six pipeline switches per layer on the encoder.
/// A unary mode is passed the same buffer twice.
///
/// **`rowLength` is a modulus, not a branch.** A projection bias is one row of
/// `n` applied to every position, and at a decode step `rowLength == count` so
/// the modulus is the identity — which is why it is unconditional here rather
/// than guarded: a branch that is never taken at one token and always taken at
/// five hundred is a branch the warp pays for either way, and an unconditional
/// `%` against a value that is usually `count` costs one ALU op.
///
/// Modes 6 and 7 are gated activations — `act(a) · b` — which exist because the
/// pair they replace is two dispatches over the feed-forward width where one
/// will do. See ``MetalGraphFusion``.
kernel void elementwise(
    device const float *a [[buffer(0)]],
    device const float *b [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant ElementwiseParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) { return; }
    const float x = a[gid];
    const uint j = gid % p.rowLength;
    switch (p.mode) {
    case 0: y[gid] = x + b[j]; break;
    case 1: y[gid] = x * b[j]; break;
    case 2: y[gid] = x - b[j]; break;
    case 3: y[gid] = silu_of(x); break;
    case 4: y[gid] = gelu_of(x); break;
    case 6: y[gid] = silu_of(x) * b[j]; break;
    case 7: y[gid] = gelu_of(x) * b[j]; break;
    default: y[gid] = x; break;
    }
}
