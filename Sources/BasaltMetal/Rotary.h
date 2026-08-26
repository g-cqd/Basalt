// The rotation, in one place, because two copies of it is how "this fold changes
// no bit" quietly stops being true.
//
// `rope_apply` in `Fused.metal` turns a whole activation and the cache append in
// `Attention.metal` turns the keys it is storing, and the second exists only so
// that the first stops being a launch. That is a bit-exactness claim, and it
// holds because both evaluate the expressions below rather than each spelling
// `a * c - b * s` for itself: Metal compiles with fast math, so an expression
// written out twice is an expression the compiler is free to contract two
// different ways.
//
// The same argument `Activation.h` makes for `silu_of`, for the same reason.
#ifndef BASALT_ROTARY_H
#define BASALT_ROTARY_H

#include <metal_stdlib>
using namespace metal;

/// Which two channels of one head the rotation pairs, and where its angle sits.
struct RotaryPair {
    /// The lower channel of the pair.
    uint first;
    /// The upper channel of the pair.
    uint second;
    /// The channel the cosine and sine tables are read at.
    ///
    /// Always ``first``: the tables hold the same angle at both elements of a
    /// pair, which is the convention `GraphOperation.rope` documents, and
    /// reading it at one of the two rather than at each element's own index is
    /// what makes the two halves of a rotation agree.
    uint angle;
};

/// The pair that channel `channel` of a head belongs to.
///
/// Interleaved `(i, i+1)` is GGUF's `norm`; halved `(i, i + headDimension/2)` is
/// what Hugging Face and MLX write. Both are in the wild at identical shapes and
/// choosing wrongly gives fluent text that ignores word order.
inline RotaryPair rotary_pair(uint channel, uint headDimension, bool interleaved) {
    const uint halfWidth = headDimension / 2;
    if (interleaved) {
        const uint pair = channel / 2;
        return RotaryPair{2 * pair, 2 * pair + 1, 2 * pair};
    }
    const uint pair = channel < halfWidth ? channel : channel - halfWidth;
    return RotaryPair{pair, pair + halfWidth, pair};
}

/// `x·cos + rotate_half(x)·sin` for one pair: the rotated `first` in `x` and the
/// rotated `second` in `y`.
inline float2 rotate_pair(float a, float b, float c, float s) {
    return float2(a * c - b * s, a * s + b * c);
}

#endif
