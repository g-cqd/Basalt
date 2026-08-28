// One copy, called by both `rope_apply` (`Fused.metal`) and the cache append (`Attention.metal`): Metal's fast math would let an expression written out twice contract two different ways, breaking the exactness the fold claims.
#ifndef BASALT_ROTARY_H
#define BASALT_ROTARY_H

#include <metal_stdlib>
using namespace metal;

struct RotaryPair {
    uint first;
    uint second;
    uint angle;
};

// Interleaved (i, i+1) is GGUF's `norm`; halved (i, i + headDimension/2) is what Hugging Face and MLX write -- both appear in the wild at identical shapes, and choosing wrongly gives fluent text that silently ignores word order.
inline RotaryPair rotary_pair(uint channel, uint headDimension, bool interleaved) {
    const uint halfWidth = headDimension / 2;
    if (interleaved) {
        const uint pair = channel / 2;
        return RotaryPair{2 * pair, 2 * pair + 1, 2 * pair};
    }
    const uint pair = channel < halfWidth ? channel : channel - halfWidth;
    return RotaryPair{pair, pair + halfWidth, pair};
}

inline float2 rotate_pair(float a, float b, float c, float s) {
    return float2(a * c - b * s, a * s + b * c);
}

#endif
