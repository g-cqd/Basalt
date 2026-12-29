// Quoted #include (not <>): SwiftPM doesn't promise a search path, but a quoted include always resolves relative to the including file.
#ifndef BASALT_QUANTISED_DECODERS_H
#define BASALT_QUANTISED_DECODERS_H

#include <metal_stdlib>
#include "Normalisation.h"
using namespace metal;

/// Two byte loads, not a half load: a misaligned typed load is undefined behaviour (even where hardware forgives it), and these blocks put scales at odd byte offsets.
inline float loadHalf(device const uchar *p) {
    const ushort bits = (ushort)p[0] | ((ushort)p[1] << 8);
    return (float)as_type<half>(bits);
}

/// packed_uchar4 (alignment 1) is the only reason this load is legal: a mapped-file block lands on no particular boundary.
inline uchar4 load4(device const uchar *p) {
    return uchar4(*(device const packed_uchar4 *)p);
}

inline int signedByte(uchar v) { return (int)as_type<char>(v); }

/// Branchless (get_scale_min_k4 in ggml-quants.c): an `if` here would split the warp since lanes 0-15 and 16-31 take different cases; selecting an index instead costs one ALU op and was worth 15% of the Q4_K decode rate.
inline void scaleAndMinimum(uint index, device const uchar *s,
                            thread float &scale, thread float &minimum) {
    const bool packedLow = index < 4;
    const uchar direct = s[index];
    const uchar shifted = s[index + 4];
    // `index - 4` never underflows in practice: the ternary is scalar, so that arm is only evaluated when `packedLow` is false (index >= 4).
    const uchar prior = s[packedLow ? index : index - 4];
    scale = packedLow
        ? (float)(direct & 63)
        : (float)((shifted & 0x0F) | ((prior >> 6) << 4));
    minimum = packedLow
        ? (float)(shifted & 63)
        : (float)((shifted >> 4) | ((direct >> 6) << 4));
}

/// `emit4` exists so a decoder producing four consecutive weights can read four consecutive activations in one 16-byte load instead of four scalar ones.
struct DotSink {
    device const float *x;
    float total;
    inline void emit(uint index, float weight) { total = fma(weight, x[index], total); }
    inline void emit4(uint index, float4 weights) {
        const float4 values = *(device const float4 *)(x + index);
        total = fma(weights.x, values.x, total);
        total = fma(weights.y, values.y, total);
        total = fma(weights.z, values.z, total);
        total = fma(weights.w, values.w, total);
    }
};

/// `DotSink` over two positions at once: each weight the decoder produces is multiplied into both, so a two-position
/// projection reads its weights once. Position 0's arithmetic is `DotSink`'s, term for term, and so is position 1's over its
/// own row (`stride` floats on), so each total is the one a one-position GEMV over that row computes.
struct DotSink2 {
    device const float *x;
    uint stride;
    float total0;
    float total1;
    inline void emit(uint index, float weight) {
        total0 = fma(weight, x[index], total0);
        total1 = fma(weight, x[stride + index], total1);
    }
    inline void emit4(uint index, float4 weights) {
        const float4 first = *(device const float4 *)(x + index);
        const float4 second = *(device const float4 *)(x + stride + index);
        total0 = fma(weights.x, first.x, total0);
        total0 = fma(weights.y, first.y, total0);
        total0 = fma(weights.z, first.z, total0);
        total0 = fma(weights.w, first.w, total0);
        total1 = fma(weights.x, second.x, total1);
        total1 = fma(weights.y, second.y, total1);
        total1 = fma(weights.z, second.z, total1);
        total1 = fma(weights.w, second.w, total1);
    }
};

/// A distinct sink, not a flag on `DotSink`, so a non-normalising projection keeps its original loop; `rms_apply` here is exactly the expression `rms_norm` stores, so it changes no bit.
struct NormDotSink {
    device const float *x;
    device const float *gain;
    float scale;
    uint hasGain;
    float total;
    inline void emit(uint index, float weight) {
        total = fma(
            weight, rms_apply(x[index], scale, rms_gain(gain, index, hasGain)), total);
    }
    inline void emit4(uint index, float4 weights) {
        const float4 values = *(device const float4 *)(x + index);
        const float4 normalised = rms_apply4(
            values, scale, rms_gain4(gain, index, hasGain));
        total = fma(weights.x, normalised.x, total);
        total = fma(weights.y, normalised.y, total);
        total = fma(weights.z, normalised.z, total);
        total = fma(weights.w, normalised.w, total);
    }
};

/// Faster than `NormDotSink` at narrow widths (1.09x at 576/896 cols) but slower past ~1536 (0.85x at 3072, 0.76x at 4864) since `columns * 4` bytes of threadgroup memory caps threadgroups/core; used only below `MetalKernel/stagedNormalisingByteLimit`. Changes no bit: same `fma` order as the unstaged sink.
struct StagedDotSink {
    threadgroup const float *x;
    float total;
    inline void emit(uint index, float weight) {
        total = fma(weight, x[index], total);
    }
    inline void emit4(uint index, float4 weights) {
        const float4 values = *(threadgroup const float4 *)(x + index);
        total = fma(weights.x, values.x, total);
        total = fma(weights.y, values.y, total);
        total = fma(weights.z, values.z, total);
        total = fma(weights.w, values.w, total);
    }
};

/// The dequantise consumer: lets a decoder be checked element for element against the Swift reference before any reduction (GEMV) can hide an error.
struct StoreSink {
    device float *out;
    inline void emit(uint index, float weight) { out[index] = weight; }
    inline void emit4(uint index, float4 weights) {
        *(device float4 *)(out + index) = weights;
    }
};

/// Narrows here, not at the GEMM: 268 MB resident weights for this model vs 537 for fp32, losing nothing since `gemm_f16w_f32a` stages its tile as `half` anyway. Every `emit4` index is a multiple of four, so the `half4` store is eight-byte aligned.
struct HalfStoreSink {
    device half *out;
    inline void emit(uint index, float weight) { out[index] = (half)weight; }
    inline void emit4(uint index, float4 weights) {
        *(device half4 *)(out + index) = half4(weights);
    }
};

/// `block_q4_0` `{ half d; uint8 qs[16] }`, 18 bytes: one unit = 4 nibble bytes = 8 weights (4 low nibbles, 4 high nibbles 16 positions later -- not interleaved).
template <typename Sink>
inline void decodeQ4_0(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 2, part = unit & 3;
    device const uchar *b = row + (ulong)block * 18;
    const float d = loadHalf(b);
    const uchar4 packed = load4(b + 2 + part * 4);
    const uint out = block * 32 + part * 4;
    sink.emit4(out, (float4(packed & 0x0F) - 8.0f) * d);
    sink.emit4(out + 16, (float4(packed >> 4) - 8.0f) * d);
}

/// `block_q4_1`: `{ half d; half m; uint8 qs[16]; }`, 20 bytes.
template <typename Sink>
inline void decodeQ4_1(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 2, part = unit & 3;
    device const uchar *b = row + (ulong)block * 20;
    const float d = loadHalf(b), m = loadHalf(b + 2);
    const uchar4 packed = load4(b + 4 + part * 4);
    const uint out = block * 32 + part * 4;
    sink.emit4(out, float4(packed & 0x0F) * d + m);
    sink.emit4(out + 16, float4(packed >> 4) * d + m);
}

/// `block_q5_0` `{ half d; uint8 qh[4]; uint8 qs[16] }`, 22 bytes: weight `j`'s 5th bit is bit `j` of the plane for the first 16 weights, bit `j+16` for the second 16.
template <typename Sink>
inline void decodeQ5_0(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 2, part = unit & 3;
    device const uchar *b = row + (ulong)block * 22;
    const float d = loadHalf(b);
    const uchar4 plane = load4(b + 2);
    const uint bits = (uint)plane.x | ((uint)plane.y << 8) | ((uint)plane.z << 16)
        | ((uint)plane.w << 24);
    const uchar4 packed = load4(b + 6 + part * 4);
    const uint base = part * 4;
    const uint4 index = uint4(base, base + 1, base + 2, base + 3);
    const float4 low = float4((uint4(packed & 0x0F) | (((uint4(bits) >> index) & 1) << 4)));
    const float4 high = float4(
        (uint4(packed >> 4) | (((uint4(bits) >> (index + 16)) & 1) << 4)));
    const uint out = block * 32 + base;
    sink.emit4(out, (low - 16.0f) * d);
    sink.emit4(out + 16, (high - 16.0f) * d);
}

/// `block_q5_1`: `{ half d; half m; uint8 qh[4]; uint8 qs[16]; }`, 24 bytes.
template <typename Sink>
inline void decodeQ5_1(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 2, part = unit & 3;
    device const uchar *b = row + (ulong)block * 24;
    const float d = loadHalf(b), m = loadHalf(b + 2);
    const uchar4 plane = load4(b + 4);
    const uint bits = (uint)plane.x | ((uint)plane.y << 8) | ((uint)plane.z << 16)
        | ((uint)plane.w << 24);
    const uchar4 packed = load4(b + 8 + part * 4);
    const uint base = part * 4;
    const uint4 index = uint4(base, base + 1, base + 2, base + 3);
    const float4 low = float4((uint4(packed & 0x0F) | (((uint4(bits) >> index) & 1) << 4)));
    const float4 high = float4(
        (uint4(packed >> 4) | (((uint4(bits) >> (index + 16)) & 1) << 4)));
    const uint out = block * 32 + base;
    sink.emit4(out, low * d + m);
    sink.emit4(out + 16, high * d + m);
}

/// `block_q8_0`: `{ half d; int8 qs[32]; }`, 34 bytes. One unit is four values.
template <typename Sink>
inline void decodeQ8_0(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 3, part = unit & 7;
    device const uchar *b = row + (ulong)block * 34;
    const float d = loadHalf(b);
    const char4 packed = char4(*(device const packed_char4 *)(b + 2 + part * 4));
    sink.emit4(block * 32 + part * 4, float4(packed) * d);
}

/// `block_q4_K` `{ half d; half dmin; uint8 scales[12]; uint8 qs[128] }`, 144 bytes: byte `j` of the nibble plane is sub-block pair `j/32`; low/high nibbles are weights 32 apart within that pair's 64.
template <typename Sink>
inline void decodeQ4_K(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 5, slot = unit & 31;
    const uint pair = slot >> 3, offset = (slot & 7) * 4;
    device const uchar *b = row + (ulong)block * 144;
    const float d = loadHalf(b), dmin = loadHalf(b + 2);
    device const uchar *scales = b + 4;
    float s0, m0, s1, m1;
    scaleAndMinimum(pair * 2, scales, s0, m0);
    scaleAndMinimum(pair * 2 + 1, scales, s1, m1);
    const uchar4 packed = load4(b + 16 + pair * 32 + offset);
    const uint out = block * 256 + pair * 64 + offset;
    sink.emit4(out, float4(packed & 0x0F) * (d * s0) - dmin * m0);
    sink.emit4(out + 32, float4(packed >> 4) * (d * s1) - dmin * m1);
}

/// `block_q5_K` = `Q4_K` + a 32-byte 5th-bit plane, 176 bytes: the mask steps two bits per 64-weight pair, so one plane byte serves all four pairs.
template <typename Sink>
inline void decodeQ5_K(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 5, slot = unit & 31;
    const uint pair = slot >> 3, offset = (slot & 7) * 4;
    device const uchar *b = row + (ulong)block * 176;
    const float d = loadHalf(b), dmin = loadHalf(b + 2);
    device const uchar *scales = b + 4;
    float s0, m0, s1, m1;
    scaleAndMinimum(pair * 2, scales, s0, m0);
    scaleAndMinimum(pair * 2 + 1, scales, s1, m1);
    const uchar4 packed = load4(b + 48 + pair * 32 + offset);
    const uchar4 plane = load4(b + 16 + offset);
    const uchar maskLow = (uchar)(1u << (pair * 2));
    const uchar maskHigh = (uchar)(2u << (pair * 2));
    const float4 lowBit = select(float4(0), float4(16), (plane & maskLow) != 0);
    const float4 highBit = select(float4(0), float4(16), (plane & maskHigh) != 0);
    const uint out = block * 256 + pair * 64 + offset;
    sink.emit4(out, (float4(packed & 0x0F) + lowBit) * (d * s0) - dmin * m0);
    sink.emit4(out + 32, (float4(packed >> 4) + highBit) * (d * s1) - dmin * m1);
}

/// `block_q6_K` `{ uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d }`, 210 bytes: one unit = one interleave position, 4 outputs at strides of 32 -- not adjacent, so this decoder alone emits scalars (adjacent lanes still read adjacent plane bytes).
template <typename Sink>
inline void decodeQ6_K(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 6, part = (unit >> 5) & 1, i = unit & 31;
    device const uchar *b = row + (ulong)block * 210;
    const float d = loadHalf(b + 208);
    device const uchar *low = b + part * 64;
    device const uchar *high = b + 128 + part * 32;
    device const uchar *scales = b + 192 + part * 8;
    const uint group = i >> 4;
    const uchar low0 = low[i], low1 = low[32 + i], highByte = high[i];
    const int q1 = (int)(low0 & 0x0F) | (((int)(highByte >> 0) & 3) << 4);
    const int q2 = (int)(low1 & 0x0F) | (((int)(highByte >> 2) & 3) << 4);
    const int q3 = (int)(low0 >> 4) | (((int)(highByte >> 4) & 3) << 4);
    const int q4 = (int)(low1 >> 4) | (((int)(highByte >> 6) & 3) << 4);
    const uint out = block * 256 + part * 128 + i;
    sink.emit(out, d * (float)signedByte(scales[group]) * (float)(q1 - 32));
    sink.emit(out + 32, d * (float)signedByte(scales[group + 2]) * (float)(q2 - 32));
    sink.emit(out + 64, d * (float)signedByte(scales[group + 4]) * (float)(q3 - 32));
    sink.emit(out + 96, d * (float)signedByte(scales[group + 6]) * (float)(q4 - 32));
}

/// MLX4: `w = q*scale+bias`, packed low-order-first into 32-bit words -- byte `j` holds weights `2j` (low nibble) and `2j+1` (high), opposite adjacency to `Q4_0`. Little-endian means no 32-bit load is needed at all.
/// Address is `unit * 4`, not `group * (groupSize / 2) + part * 4` (same number): an MLX row is one dense packed run, so `unit` alone locates it. Spelling it the group-relative way cost a division+modulo per unit, measured at 1.15x of the whole MLX GEMV.
template <typename Sink>
inline void decodeMLX4(device const uchar *row, device const uchar *scales,
                       device const uchar *biases, uint groupBase, uint groupSize,
                       uint unit, thread Sink &sink) {
    // Shift, not division: MLX group sizes are powers of two (loader refuses others), but the divisor arrives at runtime so the compiler can't fold it -- this ran once per unit per row in the hot loop.
    const uint group = unit >> ctz(groupSize >> 3);
    // Typed half load, not `loadHalf`'s byte assembly: MLX sibling planes are dense fp16 tensors with loader-enforced alignment, unlike the GGUF blocks `loadHalf` exists for.
    const float scale = (float)((device const half *)scales)[groupBase + group];
    const float bias = (float)((device const half *)biases)[groupBase + group];
    const uchar4 packed = load4(row + (ulong)unit * 4);
    const uint out = unit * 8;
    const float4 low = float4(packed & 0x0F) * scale + bias;
    const float4 high = float4(packed >> 4) * scale + bias;
    sink.emit4(out, float4(low.x, high.x, low.y, high.y));
    sink.emit4(out + 4, float4(low.z, high.z, low.w, high.w));
}

template <typename Sink>
inline void decodeMLX8(device const uchar *row, device const uchar *scales,
                       device const uchar *biases, uint groupBase, uint groupSize,
                       uint unit, thread Sink &sink) {
    const uint group = unit >> ctz(groupSize >> 2);
    const float scale = (float)((device const half *)scales)[groupBase + group];
    const float bias = (float)((device const half *)biases)[groupBase + group];
    sink.emit4(unit * 4, float4(load4(row + (ulong)unit * 4)) * scale + bias);
}


/// `block_q2_K`: `{ uchar scales[16]; uchar qs[64]; half d; half dmin; }`, 84
/// bytes, 256 weights, so 64 units of four. A unit's four outputs share one
/// half, one two-bit shift and one run, so they share a scale byte and read
/// four consecutive quant bytes. Mirrors `BlockDequantiser.dequantiseQ2_K`,
/// whose walk order is pinned against the same weights read at Q4_K_M.
template <typename Sink>
inline void decodeQ2_K(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 6, offset = (unit & 63) * 4;
    device const uchar *b = row + (ulong)block * 84;
    const float d = loadHalf(b + 80);
    const float dmin = loadHalf(b + 82);
    const uint upper = offset >> 7;
    const uint shiftIndex = (offset >> 5) & 3;
    const uint run = (offset >> 4) & 1;
    const uint element = offset & 15;
    const uchar packed = b[upper * 8 + shiftIndex * 2 + run];
    const float dl = d * (float)(packed & 0x0F);
    const float ml = dmin * (float)(packed >> 4);
    device const uchar *q = b + 16 + upper * 32 + run * 16 + element;
    const uint shift = shiftIndex * 2;
    const uint out = block * 256 + offset;
    for (ushort t = 0; t < 4; ++t) {
        sink.emit(out + t, dl * (float)((q[t] >> shift) & 3) - ml);
    }
}


/// `block_q3_K`: `{ uchar hmask[32]; uchar qs[64]; uchar scales[12]; half d; }`,
/// 110 bytes. Two bits from `qs` and a third, subtractive bit from `hmask`
/// (set = add nothing, clear = subtract four). Mirrors
/// `BlockDequantiser.dequantiseQ3_K`, which is pinned against `ggml`.
///
/// The sixteen 6-bit scales are assembled a byte at a time rather than through
/// three `uint` loads: a block starts at a multiple of 110, so the scale plane
/// is not four-byte aligned and a `device const uint *` read of it is
/// undefined. The nibble arithmetic is the host decoder's, transposed to
/// per-byte form.
template <typename Sink>
inline void decodeQ3_K(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 6, offset = (unit & 63) * 4;
    device const uchar *b = row + (ulong)block * 110;
    const float d = loadHalf(b + 108);
    const uint upper = offset >> 7;
    const uint shiftIndex = (offset >> 5) & 3;
    const uint run = (offset >> 4) & 1;
    const uint element = offset & 15;

    const uint scaleIndex = upper * 8 + shiftIndex * 2 + run;
    device const uchar *sc = b + 96;
    const uint word = scaleIndex >> 2, lane = scaleIndex & 3;
    const uchar first = sc[lane], second = sc[4 + lane], third = sc[8 + lane];
    uchar packed;
    if (word == 0) {
        packed = (uchar)((first & 0x0F) | (((third >> 0) & 3) << 4));
    } else if (word == 1) {
        packed = (uchar)((second & 0x0F) | (((third >> 2) & 3) << 4));
    } else if (word == 2) {
        packed = (uchar)((first >> 4) | (((third >> 4) & 3) << 4));
    } else {
        packed = (uchar)((second >> 4) | (((third >> 6) & 3) << 4));
    }
    const float dl = d * (float)((int)packed - 32);

    device const uchar *q = b + 32 + upper * 32 + run * 16 + element;
    device const uchar *mask = b + run * 16 + element;
    const uint shift = shiftIndex * 2;
    const uchar maskBit = (uchar)(1u << (upper * 4 + shiftIndex));
    const uint out = block * 256 + offset;
    for (ushort t = 0; t < 4; ++t) {
        const int low = (int)((q[t] >> shift) & 3);
        const int high = (mask[t] & maskBit) != 0 ? 0 : 4;
        sink.emit(out + t, dl * (float)(low - high));
    }
}


/// Bell-fitted non-uniform 4-bit quantization levels (`kvalues_iq4nl` in `ggml-common.h`), shared by
/// `IQ4_NL` and `IQ4_XS`.
constant char kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

/// `block_iq4_nl`: `{ half d; uint8 qs[16]; }`, 18 bytes (32 weights). Identical nibble layout to
/// `block_q4_0` (low nibbles = weights 0..15, high nibbles = weights 16..31), looked up through
/// `kvalues_iq4nl` instead of `q - 8`.
template <typename Sink>
inline void decodeIQ4_NL(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 2, part = unit & 3;
    device const uchar *b = row + (ulong)block * 18;
    const float d = loadHalf(b);
    const uchar4 packed = load4(b + 2 + part * 4);
    const uint out = block * 32 + part * 4;
    const float4 lo = float4(
        (float)kvalues_iq4nl[packed.x & 0x0F], (float)kvalues_iq4nl[packed.y & 0x0F],
        (float)kvalues_iq4nl[packed.z & 0x0F], (float)kvalues_iq4nl[packed.w & 0x0F]);
    const float4 hi = float4(
        (float)kvalues_iq4nl[packed.x >> 4], (float)kvalues_iq4nl[packed.y >> 4],
        (float)kvalues_iq4nl[packed.z >> 4], (float)kvalues_iq4nl[packed.w >> 4]);
    sink.emit4(out, lo * d);
    sink.emit4(out + 16, hi * d);
}

/// `block_iq4_xs`: `{ half d; ushort scales_h; uchar scales_l[4]; uchar qs[128]; }`, 136 bytes
/// (256 weights = 8 sub-blocks of 32). 1 unit = 4 nibble bytes = 8 weights (4 low + 4 high 16 apart).
template <typename Sink>
inline void decodeIQ4_XS(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 5;
    const uint group = (unit >> 2) & 7;
    const uint part = unit & 3;
    device const uchar *b = row + (ulong)block * 136;
    const float d = loadHalf(b);
    const ushort highScales = (ushort)b[2] | ((ushort)b[3] << 8);
    const uchar packedSc = b[4 + (group >> 1)];
    const uint low = (uint)((packedSc >> (4u * (group & 1u))) & 0x0Fu);
    const int level = (int)(low | (((uint)(highScales >> (2u * group)) & 3u) << 4u));
    const float scale = d * (float)(level - 32);
    const uchar4 packed = load4(b + 8 + group * 16 + part * 4);
    const uint out = block * 256 + group * 32 + part * 4;
    const float4 lo = float4(
        (float)kvalues_iq4nl[packed.x & 0x0F], (float)kvalues_iq4nl[packed.y & 0x0F],
        (float)kvalues_iq4nl[packed.z & 0x0F], (float)kvalues_iq4nl[packed.w & 0x0F]);
    const float4 hi = float4(
        (float)kvalues_iq4nl[packed.x >> 4], (float)kvalues_iq4nl[packed.y >> 4],
        (float)kvalues_iq4nl[packed.z >> 4], (float)kvalues_iq4nl[packed.w >> 4]);
    sink.emit4(out, lo * scale);
    sink.emit4(out + 16, hi * scale);
}

/// E2M1 FP4 doubled magnitudes (`kvalues_fp4` in `ggml-common.h`), shared by `MXFP4` and `NVFP4`.
constant float kvalues_fp4[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

/// `ggml_e8m0_to_fp32_half`: returns `0.5 * 2^(x - 127)` matching `BlockDequantiser.e8m0ToFloatHalf`.
inline float e8m0ToFloatHalf(uchar x) {
    uint bits = (x < 2u) ? (0x00200000u << (uint)x) : ((uint)(x - 1u) << 23u);
    return as_type<float>(bits);
}

/// `ggml_ue4m3_to_fp32` scaled by 0.5, matching `BlockDequantiser.ue4m3ToFloatHalf`.
inline float ue4m3ToFloatHalf(uchar x) {
    if (x == 0u || x == 0x7Fu) { return 0.0f; }
    int exp = (int)((x >> 3u) & 0x0Fu);
    int man = (int)(x & 0x07u);
    float raw = (exp == 0) ? ldexp((float)man, -9) : ldexp(1.0f + (float)man * 0.125f, exp - 7);
    return raw * 0.5f;
}

/// `block_mxfp4`: `{ uchar e; uchar qs[16]; }`, 17 bytes (32 weights). 1 unit = 4 nibble bytes = 8 weights.
template <typename Sink>
inline void decodeMXFP4(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 2;
    const uint part = unit & 3;
    device const uchar *b = row + (ulong)block * 17;
    const float d = e8m0ToFloatHalf(b[0]);
    const uchar4 packed = load4(b + 1 + part * 4);
    const uint out = block * 32 + part * 4;
    const float4 lo = float4(
        kvalues_fp4[packed.x & 0x0F], kvalues_fp4[packed.y & 0x0F],
        kvalues_fp4[packed.z & 0x0F], kvalues_fp4[packed.w & 0x0F]);
    const float4 hi = float4(
        kvalues_fp4[packed.x >> 4], kvalues_fp4[packed.y >> 4],
        kvalues_fp4[packed.z >> 4], kvalues_fp4[packed.w >> 4]);
    sink.emit4(out, lo * d);
    sink.emit4(out + 16, hi * d);
}

/// `block_nvfp4`: `{ uchar d[4]; uchar qs[32]; }`, 36 bytes (64 weights = four 16-weight sub-blocks).
/// 1 unit = 4 nibble bytes = 8 weights (4 low + 4 high 8 apart within a 16-weight sub-block).
template <typename Sink>
inline void decodeNVFP4(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 3;
    const uint sub = (unit >> 1) & 3;
    const uint part = unit & 1;
    device const uchar *b = row + (ulong)block * 36;
    const float d = ue4m3ToFloatHalf(b[sub]);
    const uchar4 packed = load4(b + 4 + sub * 8 + part * 4);
    const uint out = block * 64 + sub * 16 + part * 4;
    const float4 lo = float4(
        kvalues_fp4[packed.x & 0x0F], kvalues_fp4[packed.y & 0x0F],
        kvalues_fp4[packed.z & 0x0F], kvalues_fp4[packed.w & 0x0F]);
    const float4 hi = float4(
        kvalues_fp4[packed.x >> 4], kvalues_fp4[packed.y >> 4],
        kvalues_fp4[packed.z >> 4], kvalues_fp4[packed.w >> 4]);
    sink.emit4(out, lo * d);
    sink.emit4(out + 8, hi * d);
}

constant uchar kpow3_tq1[5] = { 1, 3, 9, 27, 81 };

/// `block_tq1_0`: `{ uchar qs[48]; uchar qh[4]; half d; }`, 54 bytes (256 ternary weights).
/// 1 unit = 16 contiguous weights (16 units per 256-weight block), matching `BlockDequantiser.dequantiseTQ1_0`.
template <typename Sink>
inline void decodeTQ1_0(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 4;
    const uint u = unit & 15;
    device const uchar *b = row + (ulong)block * 54;
    const float d = loadHalf(b + 52);
    const uint outBase = block * 256 + u * 16;
    if (u < 10u) {
        const uchar mult = kpow3_tq1[u >> 1];
        const uint m0 = (u & 1u) * 16u;
        for (uint g = 0u; g < 4u; ++g) {
            const uchar4 qs = load4(b + m0 + g * 4u);
            const uchar4 p = qs * mult;
            const float4 v = float4(
                (float)((int)(((ushort)p.x * 3u) >> 8u) - 1),
                (float)((int)(((ushort)p.y * 3u) >> 8u) - 1),
                (float)((int)(((ushort)p.z * 3u) >> 8u) - 1),
                (float)((int)(((ushort)p.w * 3u) >> 8u) - 1));
            sink.emit4(outBase + g * 4u, v * d);
        }
    } else if (u < 15u) {
        const uchar mult = kpow3_tq1[u - 10u];
        for (uint g = 0u; g < 4u; ++g) {
            const uchar4 qs = load4(b + 32u + g * 4u);
            const uchar4 p = qs * mult;
            const float4 v = float4(
                (float)((int)(((ushort)p.x * 3u) >> 8u) - 1),
                (float)((int)(((ushort)p.y * 3u) >> 8u) - 1),
                (float)((int)(((ushort)p.z * 3u) >> 8u) - 1),
                (float)((int)(((ushort)p.w * 3u) >> 8u) - 1));
            sink.emit4(outBase + g * 4u, v * d);
        }
    } else {
        const uchar4 qh = load4(b + 48u);
        for (uint n = 0u; n < 4u; ++n) {
            const uchar mult = kpow3_tq1[n];
            const uchar4 p = qh * mult;
            const float4 v = float4(
                (float)((int)(((ushort)p.x * 3u) >> 8u) - 1),
                (float)((int)(((ushort)p.y * 3u) >> 8u) - 1),
                (float)((int)(((ushort)p.z * 3u) >> 8u) - 1),
                (float)((int)(((ushort)p.w * 3u) >> 8u) - 1));
            sink.emit4(outBase + n * 4u, v * d);
        }
    }
}

/// `block_tq2_0`: `{ uchar qs[64]; half d; }`, 66 bytes (256 ternary weights).
/// 1 unit = 4 contiguous weights (64 units per 256-weight block), matching `BlockDequantiser.dequantiseTQ2_0`.
template <typename Sink>
inline void decodeTQ2_0(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 6;
    const uint u = unit & 63;
    const uint chunk = (u >> 5) * 32u;
    const uint shift = ((u >> 3) & 3u) * 2u;
    const uint m0 = (u & 7u) * 4u;
    device const uchar *b = row + (ulong)block * 66;
    const float d = loadHalf(b + 64);
    const uchar4 qs = load4(b + chunk + m0);
    const float4 v = float4(
        (float)((int)((qs.x >> shift) & 3u) - 1),
        (float)((int)((qs.y >> shift) & 3u) - 1),
        (float)((int)((qs.z >> shift) & 3u) - 1),
        (float)((int)((qs.w >> shift) & 3u) - 1));
    sink.emit4(block * 256 + u * 4, v * d);
}

#endif  // BASALT_QUANTISED_DECODERS_H
