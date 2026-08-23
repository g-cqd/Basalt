// Dequantise-in-register kernels: the packings a real backend must read
// without ever materialising an fp32 weight matrix.
//
// **Why this file exists.** The CPU oracle unpacks a weight row into scratch and
// then multiplies it, and the measured consequence is an inversion: the same
// 3072x3072 decode GEMV takes 15 ms in Q4_K against 11 ms in fp32, because
// unpacking costs more than the 3.6x fewer bytes it saves. Materialising the
// weights is the whole cause. Every kernel here decodes inside the loop that
// consumes the value, so a Q4_K row costs its 4.5 bits per weight of bandwidth
// and nothing else.
//
// **The layouts are `ggml`'s, byte for byte**, transcribed from
// `BasaltCore/Tensor/BlockDequantiser.swift` and its `+KQuant` half, which are
// the reference. Four traps are reproduced deliberately and are the reason a
// naive port produces fluent garbage rather than a crash:
//
//   - Q4_0 splits its nibbles across the block: low nibbles are outputs 0-15 and
//     high nibbles outputs 16-31. They are *not* interleaved.
//   - Q6_K interleaves output in strides of 32 across a 128-weight half-block,
//     with a signed int8 scale per sixteen weights and a -32 bias.
//   - Every fp16 in these blocks is unaligned. `block_q6_K`'s scale sits at byte
//     208 of 210 and `block_q4_K`'s `dmin` at byte 2, and a mapped tensor starts
//     wherever the file put it, so no load here may assume alignment.
//   - MLX packs low-order-first into 32-bit words with scales and biases in
//     *sibling tensors*, which is why an MLX 4-bit tensor and a GGUF one cannot
//     share a kernel even though both are 4-bit.
//
// **On the unit of work.** A decoder handles one *unit*, and the units are sized
// so that lane `l` of a simdgroup touches the bytes immediately after lane
// `l-1`. That is not a detail. The first version of this file gave each lane a
// whole block, which is the obvious decomposition and reads correctly — and ran
// the Q4_K decode GEMV at 10 GB/s against a 55 GB/s roof, because adjacent lanes
// were then 144 bytes apart and every warp-wide access touched thirty-two
// different cache lines. Sizing the unit at four packed bytes instead makes one
// warp-wide access one contiguous run, and lets the activation be read four at a
// time as well.
#include <metal_stdlib>
using namespace metal;

struct GEMVParams {
    uint columns;      // k — the reduction length
    uint rowCount;     // n — output features
    uint rowStride;    // bytes between weight rows
    uint weightOffset; // bytes from the buffer's start to weight element 0
    uint unitsPerRow;  // decode units one output row is made of
    uint groupSize;    // MLX only: weights sharing one scale and bias
    uint groupsPerRow; // MLX only: scale-plane groups per output row
};

struct DequantiseParams {
    uint unitCount;
    uint weightOffset;
    uint groupSize;
    uint groupsPerRow;
};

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
inline void scaleAndMinimum(uint index, device const uchar *s,
                            thread float &scale, thread float &minimum) {
    if (index < 4) {
        scale = (float)(s[index] & 63);
        minimum = (float)(s[index + 4] & 63);
        return;
    }
    const uchar low = s[index + 4];
    scale = (float)((low & 0x0F) | ((s[index - 4] >> 6) << 4));
    minimum = (float)((low >> 4) | ((s[index] >> 6) << 4));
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
template <typename Sink>
inline void decodeMLX4(device const uchar *row, device const uchar *scales,
                       device const uchar *biases, uint groupBase, uint groupSize,
                       uint unit, thread Sink &sink) {
    const uint unitsPerGroup = groupSize >> 3;
    const uint group = unit / unitsPerGroup, part = unit % unitsPerGroup;
    device const uchar *q = row + (ulong)group * (groupSize >> 1) + part * 4;
    const float scale = loadHalf(scales + (ulong)(groupBase + group) * 2);
    const float bias = loadHalf(biases + (ulong)(groupBase + group) * 2);
    const uchar4 packed = load4(q);
    const uint out = group * groupSize + part * 8;
    // Even weights are the low nibbles, odd the high, so the two float4s
    // interleave rather than sitting 32 apart the way Q4_0's do.
    const float4 low = float4(packed & 0x0F) * scale + bias;
    const float4 high = float4(packed >> 4) * scale + bias;
    sink.emit4(out, float4(low.x, high.x, low.y, high.y));
    sink.emit4(out + 4, float4(low.z, high.z, low.w, high.w));
}

/// MLX affine at eight bits: one weight per byte, same sibling planes.
template <typename Sink>
inline void decodeMLX8(device const uchar *row, device const uchar *scales,
                       device const uchar *biases, uint groupBase, uint groupSize,
                       uint unit, thread Sink &sink) {
    const uint unitsPerGroup = groupSize >> 2;
    const uint group = unit / unitsPerGroup, part = unit % unitsPerGroup;
    device const uchar *q = row + (ulong)group * groupSize + part * 4;
    const float scale = loadHalf(scales + (ulong)(groupBase + group) * 2);
    const float bias = loadHalf(biases + (ulong)(groupBase + group) * 2);
    sink.emit4(group * groupSize + part * 4, float4(load4(q)) * scale + bias);
}

// ------------------------------------------------------------------ kernels
//
// Ten packings times two consumers is twenty kernels that differ only in which
// decoder they name. They are generated rather than written out, so the dispatch
// skeleton — one simdgroup per output row, eight rows per threadgroup, `simd_sum`
// and no threadgroup memory — exists once and cannot drift between packings.
#define ROWS_PER_THREADGROUP 8

/// `y = W · x` for one ggml packing, decoding in registers.
#define GEMV_KERNEL(name, decoder)                                                  \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device float *y [[buffer(2)]],                                              \
        constant GEMVParams &p [[buffer(3)]],                                       \
        uint group [[threadgroup_position_in_grid]],                                \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        const uint row = group * ROWS_PER_THREADGROUP + simdgroup;                  \
        if (row >= p.rowCount) { return; }                                          \
        device const uchar *w =                                                     \
            weightBytes + p.weightOffset + (ulong)row * p.rowStride;                \
        DotSink sink{x, 0.0f};                                                      \
        for (uint u = lane; u < p.unitsPerRow; u += 32) { decoder(w, u, sink); }    \
        const float total = simd_sum(sink.total);                                   \
        if (lane == 0) { y[row] = total; }                                          \
    }

/// Unpacks one ggml packing into fp32, one thread per unit.
#define DEQUANTISE_KERNEL(name, decoder)                                            \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device float *out [[buffer(1)]],                                            \
        constant DequantiseParams &p [[buffer(2)]],                                 \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        StoreSink sink{out};                                                        \
        decoder(weightBytes + p.weightOffset, unit, sink);                          \
    }

GEMV_KERNEL(gemv_q4_0, decodeQ4_0)
GEMV_KERNEL(gemv_q4_1, decodeQ4_1)
GEMV_KERNEL(gemv_q5_0, decodeQ5_0)
GEMV_KERNEL(gemv_q5_1, decodeQ5_1)
GEMV_KERNEL(gemv_q8_0, decodeQ8_0)
GEMV_KERNEL(gemv_q4_K, decodeQ4_K)
GEMV_KERNEL(gemv_q5_K, decodeQ5_K)
GEMV_KERNEL(gemv_q6_K, decodeQ6_K)

DEQUANTISE_KERNEL(dequantise_q4_0, decodeQ4_0)
DEQUANTISE_KERNEL(dequantise_q4_1, decodeQ4_1)
DEQUANTISE_KERNEL(dequantise_q5_0, decodeQ5_0)
DEQUANTISE_KERNEL(dequantise_q5_1, decodeQ5_1)
DEQUANTISE_KERNEL(dequantise_q8_0, decodeQ8_0)
DEQUANTISE_KERNEL(dequantise_q4_K, decodeQ4_K)
DEQUANTISE_KERNEL(dequantise_q5_K, decodeQ5_K)
DEQUANTISE_KERNEL(dequantise_q6_K, decodeQ6_K)

/// MLX needs the two sibling planes as well, so its kernels take three buffers.
#define GEMV_MLX_KERNEL(name, decoder)                                              \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device float *y [[buffer(2)]],                                              \
        constant GEMVParams &p [[buffer(3)]],                                       \
        device const uchar *scales [[buffer(4)]],                                   \
        device const uchar *biases [[buffer(5)]],                                   \
        uint group [[threadgroup_position_in_grid]],                                \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        const uint row = group * ROWS_PER_THREADGROUP + simdgroup;                  \
        if (row >= p.rowCount) { return; }                                          \
        device const uchar *w =                                                     \
            weightBytes + p.weightOffset + (ulong)row * p.rowStride;                \
        DotSink sink{x, 0.0f};                                                      \
        const uint groupBase = row * p.groupsPerRow;                                \
        for (uint u = lane; u < p.unitsPerRow; u += 32) {                           \
            decoder(w, scales, biases, groupBase, p.groupSize, u, sink);            \
        }                                                                           \
        const float total = simd_sum(sink.total);                                   \
        if (lane == 0) { y[row] = total; }                                          \
    }

#define DEQUANTISE_MLX_KERNEL(name, decoder)                                        \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device float *out [[buffer(1)]],                                            \
        constant DequantiseParams &p [[buffer(2)]],                                 \
        device const uchar *scales [[buffer(3)]],                                   \
        device const uchar *biases [[buffer(4)]],                                   \
        uint unit [[thread_position_in_grid]]) {                                    \
        if (unit >= p.unitCount) { return; }                                        \
        StoreSink sink{out};                                                        \
        decoder(weightBytes + p.weightOffset, scales, biases, 0, p.groupSize, unit, \
                sink);                                                              \
    }

GEMV_MLX_KERNEL(gemv_mlx4, decodeMLX4)
GEMV_MLX_KERNEL(gemv_mlx8, decodeMLX8)
DEQUANTISE_MLX_KERNEL(dequantise_mlx4, decodeMLX4)
DEQUANTISE_MLX_KERNEL(dequantise_mlx8, decodeMLX8)
