// One definition, included by both `Fused.metal`'s elementwise kernel and the tiled GEMM's gated epilogue: a second copy of silu/gelu is exactly how "the fold changes no bit" stops being true, silently.
#ifndef BASALT_ACTIVATION_H
#define BASALT_ACTIVATION_H

#include <metal_stdlib>

// Abramowitz & Stegun 7.1.26 (not Winitzki's 1e-4 closed form, a different model): error 1.5e-7, invisible against the exact `erff` the reference calls. gelu_of below uses this exact form, not the tanh approximation some checkpoints were trained against (differs up to 0.003 absolute, a different operation refused by the lowering rather than substituted here).
inline float basalt_erf(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float a = metal::abs(x);
    const float t = 1.0f / metal::fma(0.3275911f, a, 1.0f);
    float polynomial = metal::fma(1.061405429f, t, -1.453152027f);
    polynomial = metal::fma(polynomial, t, 1.421413741f);
    polynomial = metal::fma(polynomial, t, -0.284496736f);
    polynomial = metal::fma(polynomial, t, 0.254829592f);
    return sign * (1.0f - polynomial * t * metal::exp(-a * a));
}

inline float silu_of(float x) { return x / (1.0f + metal::exp(-x)); }

inline float sigmoid_of(float x) { return 1.0f / (1.0f + metal::exp(-x)); }

inline float gelu_of(float x) {
    return 0.5f * x * (1.0f + basalt_erf(x * 0.70710678f));
}

inline float gelu_tanh_of(float x) {
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    // Clamp before tanh: Apple Metal's fast-math tanh(u) evaluates (e^2u - 1)/(e^2u + 1) = inf/inf = NaN for |u| > ~44!
    const float clamped = metal::clamp(inner, -20.0f, 20.0f);
    return 0.5f * x * (1.0f + metal::tanh(clamped));
}

/// Store helper for gated-FFN GEMV twins (`0 = silu`, `1 = geluTanh`, `2 = gelu`): each switch arm writes directly
/// with `*_of(gate) * up`, matching `Fused.metal` cases 6/7/11 so Metal applies the exact same FP contraction.
#define STORE_GATED(dst, gate, up, kind)                                            \
    switch (kind) {                                                                 \
    case 1u: (dst) = gelu_tanh_of(gate) * (up); break;                              \
    case 2u: (dst) = gelu_of(gate) * (up); break;                                   \
    default: (dst) = silu_of(gate) * (up); break;                                   \
    }

#endif
