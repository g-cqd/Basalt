// Block-layout decoders for every packing this backend reads, as templates over
// a sink.
//
// Split from `Quantised.metal` only to keep either file readable; it is included
// by exactly one translation unit. A quoted include resolves relative to the
// including file's directory whatever flags the Metal driver is invoked with,
// which is why this is a plain header rather than something on a search path
// SwiftPM does not promise to set.
#ifndef BASALT_QUANTISED_DECODERS_H
#define BASALT_QUANTISED_DECODERS_H

#include <metal_stdlib>
#include "Normalisation.h"
using namespace metal;

// ------------------------------------------------------------------ primitives

/// Reads a little-endian fp16 from an arbitrary byte address.
///
/// Two byte loads rather than a `half` load because every one of these blocks
/// puts a scale at an offset that is not a multiple of two for some type, and a
/// misaligned typed load is undefined behaviour even where the hardware forgives
/// it. This is the shader's counterpart to `unsafeLoadUnaligned`.
inline float loadHalf(device const uchar *p) {
    const ushort bits = (ushort)p[0] | ((ushort)p[1] << 8);
    return (float)as_type<half>(bits);
}

/// Four packed bytes from an arbitrary address.
///
/// `packed_uchar4` has an alignment of one, which is the only reason a four-byte
/// load is legal here at all: a 144-byte block inside a mapped file lands on no
/// particular boundary.
inline uchar4 load4(device const uchar *p) {
    return uchar4(*(device const packed_uchar4 *)p);
}

/// Reinterprets a byte as a signed 8-bit value.
inline int signedByte(uchar v) { return (int)as_type<char>(v); }

/// Unpacks one of the eight 6-bit scale/minimum pairs from a K-quant's twelve
/// byte scale field — `get_scale_min_k4` in `ggml-quants.c`.
///
/// **Branchless on purpose.** The two cases divide the eight sub-blocks in half,
/// and a simdgroup here covers all four pairs at once: lanes 0-15 take the first
/// case and lanes 16-31 the second, so an `if` splits the warp and both halves
/// pay for both paths anyway. Selecting an *index* rather than branching on it
/// costs one ALU op and keeps the warp together. Worth 15% of the Q4_K decode
/// rate when measured.
inline void scaleAndMinimum(uint index, device const uchar *s,
                            thread float &scale, thread float &minimum) {
    const bool packedLow = index < 4;
    const uchar direct = s[index];
    const uchar shifted = s[index + 4];
    // `index - 4` underflows for the first four, which never read it; clamping
    // the address keeps the load in bounds without reintroducing a branch.
    const uchar prior = s[packedLow ? index : index - 4];
    scale = packedLow
        ? (float)(direct & 63)
        : (float)((shifted & 0x0F) | ((prior >> 6) << 4));
    minimum = packedLow
        ? (float)(shifted & 63)
        : (float)((shifted >> 4) | ((direct >> 6) << 4));
}

/// Accumulates `weight * x[index]` — the GEMV consumer.
///
/// `emit4` exists so a decoder that produces four consecutive weights can read
/// four consecutive activations in one load. It is the difference between one
/// 16-byte access per lane and four scalar ones.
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

/// The same, against an activation this launch normalises on the way past.
///
/// **The activation is normalised where it is read rather than where it was
/// written**, which is what lets `rms_norm` stop being a launch in front of the
/// projections that consume it. See
/// ``MetalGraphFusion/Fold/Kind/normalisedProjection``.
///
/// The scale is computed once per threadgroup — all eight simdgroups share the
/// row, and each has its own output row of the same matrix — so what this adds
/// to the hot loop is a gain load and the two multiplies in ``rms_apply``. It is
/// a distinct sink rather than a flag on ``DotSink`` so that a projection which
/// normalises nothing keeps the loop it had, and it changes no bit of the
/// arithmetic: `rms_apply` is the expression `rms_norm` stores.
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

/// The same again, against an operand the threadgroup has already normalised
/// into threadgroup memory.
///
/// **What this removes is a factor of eight.** ``NormDotSink`` normalises at the
/// point of use, and a threadgroup's eight simdgroups each walk the *whole*
/// operand — one output row of the same matrix each — so `x[i]` is loaded eight
/// times, `gain[i]` is loaded eight times and `value * scale * gain` is
/// evaluated eight times, for every element of every row. A head projection
/// dispatches 6144 threadgroups and each does its row eight ways.
///
/// Measured against the shipping twin, cold, on an M1: **1.09x** at 576 and 896
/// columns, 1.06x at 1536, and *slower* past that — 0.85x at 3072 and 0.76x at
/// 4864, because `columns * 4` bytes of threadgroup memory is what decides how
/// many threadgroups a core can hold and 32 KB is all there is. So this is not
/// the sink a projection uses; it is the sink a *narrow* projection uses, and
/// ``MetalKernel/stagedNormalisingByteLimit`` is where the width is decided.
///
/// It changes no bit. The value staged is `rms_apply`'s, computed by the same
/// call the shipping twin makes, and `fma(weight, operand, total)` is then the
/// same instruction on the same operands in the same order.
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

/// Writes decoded weights out — the dequantise consumer, and the one that lets a
/// decoder be checked element for element against the Swift reference before any
/// reduction can hide an error.
struct StoreSink {
    device float *out;
    inline void emit(uint index, float weight) { out[index] = weight; }
    inline void emit4(uint index, float4 weights) {
        *(device float4 *)(out + index) = weights;
    }
};

/// Writes decoded weights out as fp16 — the consumer a compiled prefill region
/// unpacks into.
///
/// Narrowing here rather than at the GEMM is what makes a batched projection
/// cost 268 MB of resident weights for this model instead of 537, and it loses
/// nothing the kernel that reads them would have kept: `gemm_f16w_f32a` stages
/// its weight tile as `half` whatever it was handed. Every `emit4` index is a
/// multiple of four, so the `half4` store is eight-byte aligned against a device
/// buffer whose base is aligned far past that.
struct HalfStoreSink {
    device half *out;
    inline void emit(uint index, float weight) { out[index] = (half)weight; }
    inline void emit4(uint index, float4 weights) {
        *(device half4 *)(out + index) = half4(weights);
    }
};

// ------------------------------------------------------------------ decoders

/// `block_q4_0`: `{ half d; uint8 qs[16]; }`, 18 bytes. One unit is four nibble
/// bytes, i.e. eight weights: four from the low nibbles and four from the high
/// ones sixteen positions later.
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

/// `block_q5_0`: `{ half d; uint8 qh[4]; uint8 qs[16]; }`, 22 bytes. The fifth
/// bit of weight `j` is bit `j` of the plane for the first sixteen weights and
/// bit `j + 16` for the second sixteen.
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

/// `block_q4_K`: `{ half d; half dmin; uint8 scales[12]; uint8 qs[128]; }`, 144
/// bytes.
///
/// One unit is four of the 128 nibble bytes, so a simdgroup covers a whole
/// super-block's nibble plane in one warp-wide contiguous read. Byte `j` of the
/// plane belongs to sub-block pair `j / 32`, and its low and high nibbles are
/// weights 32 apart within that pair's 64.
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

/// `block_q5_K`: `Q4_K` plus a 32-byte plane holding each weight's fifth bit,
/// 176 bytes. The mask steps two bits per 64-weight pair, so the same plane byte
/// serves all four pairs.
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

/// `block_q6_K`: `{ uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d; }`,
/// 210 bytes.
///
/// One unit is one interleave position: four outputs at strides of 32 inside a
/// 128-weight half-block. The strides are why this decoder alone emits scalars —
/// its four outputs are not adjacent, so there is no run of four activations to
/// read at once. Adjacent lanes still read adjacent bytes of all three planes,
/// which is the property that matters for the weights.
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

/// MLX affine at four bits: `w = q * scale + bias`, scale and bias from sibling
/// planes, weights packed low-order-first into 32-bit words.
///
/// Because the packing is low-order-first and the machine is little-endian, at
/// four bits byte `j` of a word holds weights `2j` and `2j+1` with the *even*
/// weight in the low nibble. So no 32-bit load is needed at all, and the
/// unaligned-word problem disappears. Note this is the opposite adjacency to
/// `Q4_0`, whose low nibbles are the first *sixteen* outputs.
///
/// **The address is `unit * 4` and not `group * (groupSize / 2) + part * 4`,
/// and the two are the same number.** An MLX row is one dense run of packed
/// bytes with the groups laid out in order, so `unit` alone locates the bytes
/// and `unit * 8` locates the weights; `group` survives only because the
/// sibling planes are indexed by it. Spelling it the long way cost an integer
/// division *and a modulo* per unit — measured at 1.15x of the whole MLX GEMV,
/// which is more than the sibling planes cost to read.
template <typename Sink>
inline void decodeMLX4(device const uchar *row, device const uchar *scales,
                       device const uchar *biases, uint groupBase, uint groupSize,
                       uint unit, thread Sink &sink) {
    // A shift, not a division: MLX group sizes are powers of two (32, 64, 128
    // in the wild, and the loader refuses others), so `unit / (groupSize >> 3)`
    // is `unit >> ctz`, exactly. The division was real — the divisor arrives at
    // runtime, so the compiler could not do this — and it ran once per unit per
    // row inside the hot loop.
    const uint group = unit >> ctz(groupSize >> 3);
    // Typed half loads, not `loadHalf`'s two-byte assembly: the sibling planes
    // are dense fp16 tensors whose even alignment the loader enforces, unlike
    // the GGUF blocks that primitive exists for. Four byte-loads and two
    // assemblies per unit per row become two loads — the difference `GPURoof`
    // measured mlx's own `qmv` taking over a byte-assembled form.
    const float scale = (float)((device const half *)scales)[groupBase + group];
    const float bias = (float)((device const half *)biases)[groupBase + group];
    const uchar4 packed = load4(row + (ulong)unit * 4);
    const uint out = unit * 8;
    // Even weights are the low nibbles, odd the high, so the two float4s
    // interleave rather than sitting 32 apart the way Q4_0's do.
    const float4 low = float4(packed & 0x0F) * scale + bias;
    const float4 high = float4(packed >> 4) * scale + bias;
    sink.emit4(out, float4(low.x, high.x, low.y, high.y));
    sink.emit4(out + 4, float4(low.z, high.z, low.w, high.w));
}

/// MLX affine at eight bits: one weight per byte, same sibling planes.
///
/// The same address identity as ``decodeMLX4``, with four weights to a unit
/// rather than eight.
template <typename Sink>
inline void decodeMLX8(device const uchar *row, device const uchar *scales,
                       device const uchar *biases, uint groupBase, uint groupSize,
                       uint unit, thread Sink &sink) {
    // The same shift-for-division and typed plane loads as ``decodeMLX4``, for
    // the same reasons.
    const uint group = unit >> ctz(groupSize >> 2);
    const float scale = (float)((device const half *)scales)[groupBase + group];
    const float bias = (float)((device const half *)biases)[groupBase + group];
    sink.emit4(unit * 4, float4(load4(row + (ulong)unit * 4)) * scale + bias);
}


#endif  // BASALT_QUANTISED_DECODERS_H
