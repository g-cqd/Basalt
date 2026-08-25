// The pointwise non-linearities, in one place because two kernels must agree on
// them to the bit.
//
// **They used to live in `Fused.metal` alone, and that was right while the
// elementwise kernel was the only thing that evaluated them.** It is not any
// more: ``MetalGraphFusion/Fold/Kind/gatedProjection`` folds `silu(g) · (W · x)`
// into the projection's epilogue, so a tiled GEMM now evaluates the same
// activation the elementwise kernel would have. The fold's whole claim is that
// it changes no bit of the result, and a second copy of `silu` in another file
// is exactly how such a claim stops being true — silently, on a checkpoint
// nobody re-verified, months later. `MetalGatedGEMMTests` checks the claim
// against the elementwise kernel's own output rather than a host re-derivation,
// which is what caught the last-place difference that made this file necessary.
//
// So there is one definition and both include it.
#ifndef BASALT_ACTIVATION_H
#define BASALT_ACTIVATION_H

#include <metal_stdlib>

/// The error function, which this Metal standard library does not provide.
///
/// Abramowitz & Stegun 7.1.26, whose stated worst absolute error is 1.5e-7 — at
/// the noise floor of fp32 for a function bounded by one, and therefore
/// invisible against the exact `erff` the reference implementation calls. The
/// alternative was to refuse ``ActivationFunction/gelu`` in a compiled region and
/// lose every checkpoint that uses the exact form; the alternative *within* the
/// kernel, Winitzki's closed form, is 1e-4 and would be a different model.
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

/// `x · sigmoid(x)`, written as the reference writes it.
inline float silu_of(float x) { return x / (1.0f + metal::exp(-x)); }

/// The exact error-function form. The tanh approximation some models were
/// trained against differs by up to 0.003 absolute and is a different operation,
/// refused by the lowering rather than substituted here.
inline float gelu_of(float x) {
    return 0.5f * x * (1.0f + basalt_erf(x * 0.70710678f));
}

#endif
