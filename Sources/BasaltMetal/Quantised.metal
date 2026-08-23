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
#include <metal_stdlib>
using namespace metal;

struct GEMVParams {
    uint columns;      // k — the reduction length
    uint rowCount;     // n — output features
    uint rowStride;    // bytes between weight rows
    uint weightOffset; // bytes from the buffer's start to weight element 0
};

struct DequantiseParams {
    uint unitCount;
    uint weightOffset;
    uint groupSize;    // MLX only
    uint groupsPerRow; // MLX only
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
struct DotSink {
    device const float *x;
    float total;
    inline void emit(uint index, float weight) { total = fma(weight, x[index], total); }
};

/// Writes `weight` to `out[index]` — the dequantise consumer, and the one that
/// lets a decoder be checked element for element against the Swift reference
/// before any reduction can hide an error.
struct StoreSink {
    device float *out;
    inline void emit(uint index, float weight) { out[index] = weight; }
};

// ------------------------------------------------------------------ decoders
//
// Each decoder handles one *unit* of work, chosen so that adjacent lanes touch
// adjacent bytes: a whole block for the 32-weight packings, a 64-weight
// sub-block pair for Q4_K and Q5_K (whose two sub-blocks share one run of
// nibbles, so splitting them would read every byte twice), and one interleave
// position for Q6_K.

/// `block_q4_0`: `{ half d; uint8 qs[16]; }`, 18 bytes, one unit per block.
template <typename Sink>
inline void decodeQ4_0(device const uchar *row, uint unit, thread Sink &sink) {
    device const uchar *b = row + (ulong)unit * 18;
    const float d = loadHalf(b);
    const uint out = unit * 32;
    for (uint i = 0; i < 16; ++i) {
        const uchar packed = b[2 + i];
        sink.emit(out + i, ((float)(packed & 0x0F) - 8.0f) * d);
        sink.emit(out + 16 + i, ((float)(packed >> 4) - 8.0f) * d);
    }
}

/// `block_q4_1`: `{ half d; half m; uint8 qs[16]; }`, 20 bytes.
template <typename Sink>
inline void decodeQ4_1(device const uchar *row, uint unit, thread Sink &sink) {
    device const uchar *b = row + (ulong)unit * 20;
    const float d = loadHalf(b), m = loadHalf(b + 2);
    const uint out = unit * 32;
    for (uint i = 0; i < 16; ++i) {
        const uchar packed = b[4 + i];
        sink.emit(out + i, (float)(packed & 0x0F) * d + m);
        sink.emit(out + 16 + i, (float)(packed >> 4) * d + m);
    }
}

/// `block_q5_0`: `{ half d; uint8 qh[4]; uint8 qs[16]; }`, 22 bytes.
template <typename Sink>
inline void decodeQ5_0(device const uchar *row, uint unit, thread Sink &sink) {
    device const uchar *b = row + (ulong)unit * 22;
    const float d = loadHalf(b);
    const uint plane = (uint)b[2] | ((uint)b[3] << 8) | ((uint)b[4] << 16) | ((uint)b[5] << 24);
    const uint out = unit * 32;
    for (uint i = 0; i < 16; ++i) {
        const uchar packed = b[6 + i];
        const int lowBit = (int)((plane >> i) & 1) << 4;
        const int highBit = (int)((plane >> (i + 16)) & 1) << 4;
        sink.emit(out + i, ((float)((int)(packed & 0x0F) | lowBit) - 16.0f) * d);
        sink.emit(out + 16 + i, ((float)((int)(packed >> 4) | highBit) - 16.0f) * d);
    }
}

/// `block_q5_1`: `{ half d; half m; uint8 qh[4]; uint8 qs[16]; }`, 24 bytes.
template <typename Sink>
inline void decodeQ5_1(device const uchar *row, uint unit, thread Sink &sink) {
    device const uchar *b = row + (ulong)unit * 24;
    const float d = loadHalf(b), m = loadHalf(b + 2);
    const uint plane = (uint)b[4] | ((uint)b[5] << 8) | ((uint)b[6] << 16) | ((uint)b[7] << 24);
    const uint out = unit * 32;
    for (uint i = 0; i < 16; ++i) {
        const uchar packed = b[8 + i];
        const int lowBit = (int)((plane >> i) & 1) << 4;
        const int highBit = (int)((plane >> (i + 16)) & 1) << 4;
        sink.emit(out + i, (float)((int)(packed & 0x0F) | lowBit) * d + m);
        sink.emit(out + 16 + i, (float)((int)(packed >> 4) | highBit) * d + m);
    }
}

/// `block_q8_0`: `{ half d; int8 qs[32]; }`, 34 bytes.
template <typename Sink>
inline void decodeQ8_0(device const uchar *row, uint unit, thread Sink &sink) {
    device const uchar *b = row + (ulong)unit * 34;
    const float d = loadHalf(b);
    const uint out = unit * 32;
    for (uint i = 0; i < 32; ++i) {
        sink.emit(out + i, (float)signedByte(b[2 + i]) * d);
    }
}

/// `block_q4_K`: `{ half d; half dmin; uint8 scales[12]; uint8 qs[128]; }`, 144
/// bytes. One unit is a *pair* of 32-weight sub-blocks, because both halves of
/// the same 32 nibble-bytes belong to that pair.
template <typename Sink>
inline void decodeQ4_K(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 2, pair = unit & 3;
    device const uchar *b = row + (ulong)block * 144;
    const float d = loadHalf(b), dmin = loadHalf(b + 2);
    device const uchar *scales = b + 4;
    float s0, m0, s1, m1;
    scaleAndMinimum(pair * 2, scales, s0, m0);
    scaleAndMinimum(pair * 2 + 1, scales, s1, m1);
    const float d1 = d * s0, mm1 = dmin * m0;
    const float d2 = d * s1, mm2 = dmin * m1;
    device const uchar *q = b + 16 + pair * 32;
    const uint out = block * 256 + pair * 64;
    for (uint i = 0; i < 32; ++i) {
        const uchar packed = q[i];
        sink.emit(out + i, d1 * (float)(packed & 0x0F) - mm1);
        sink.emit(out + 32 + i, d2 * (float)(packed >> 4) - mm2);
    }
}

/// `block_q5_K`: `Q4_K` plus a 32-byte plane holding each weight's fifth bit,
/// 176 bytes. The mask steps two bits per 64-weight pair, so the same plane byte
/// serves all four pairs.
template <typename Sink>
inline void decodeQ5_K(device const uchar *row, uint unit, thread Sink &sink) {
    const uint block = unit >> 2, pair = unit & 3;
    device const uchar *b = row + (ulong)block * 176;
    const float d = loadHalf(b), dmin = loadHalf(b + 2);
    device const uchar *scales = b + 4;
    device const uchar *high = b + 16;
    float s0, m0, s1, m1;
    scaleAndMinimum(pair * 2, scales, s0, m0);
    scaleAndMinimum(pair * 2 + 1, scales, s1, m1);
    const float d1 = d * s0, mm1 = dmin * m0;
    const float d2 = d * s1, mm2 = dmin * m1;
    const uchar maskLow = (uchar)(1u << (pair * 2));
    const uchar maskHigh = (uchar)(2u << (pair * 2));
    device const uchar *q = b + 48 + pair * 32;
    const uint out = block * 256 + pair * 64;
    for (uint i = 0; i < 32; ++i) {
        const uchar packed = q[i];
        const uchar plane = high[i];
        const float lowBit = (plane & maskLow) != 0 ? 16.0f : 0.0f;
        const float highBit = (plane & maskHigh) != 0 ? 16.0f : 0.0f;
        sink.emit(out + i, d1 * ((float)(packed & 0x0F) + lowBit) - mm1);
        sink.emit(out + 32 + i, d2 * ((float)(packed >> 4) + highBit) - mm2);
    }
}

/// `block_q6_K`: `{ uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d; }`,
/// 210 bytes. One unit is one interleave position — four outputs at strides of
/// 32 within a 128-weight half-block — so that adjacent lanes read adjacent
/// bytes of all three planes.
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
    const uint bytes = groupSize >> 1;
    device const uchar *q = row + (ulong)unit * bytes;
    const float scale = loadHalf(scales + (ulong)(groupBase + unit) * 2);
    const float bias = loadHalf(biases + (ulong)(groupBase + unit) * 2);
    const uint out = unit * groupSize;
    for (uint j = 0; j < bytes; ++j) {
        const uchar packed = q[j];
        sink.emit(out + j * 2, (float)(packed & 0x0F) * scale + bias);
        sink.emit(out + j * 2 + 1, (float)(packed >> 4) * scale + bias);
    }
}

/// MLX affine at eight bits: one weight per byte, same sibling planes.
template <typename Sink>
inline void decodeMLX8(device const uchar *row, device const uchar *scales,
                       device const uchar *biases, uint groupBase, uint groupSize,
                       uint unit, thread Sink &sink) {
    device const uchar *q = row + (ulong)unit * groupSize;
    const float scale = loadHalf(scales + (ulong)(groupBase + unit) * 2);
    const float bias = loadHalf(biases + (ulong)(groupBase + unit) * 2);
    const uint out = unit * groupSize;
    for (uint j = 0; j < groupSize; ++j) {
        sink.emit(out + j, (float)q[j] * scale + bias);
    }
}

// ------------------------------------------------------------------ kernels
//
// Ten packings times two consumers is twenty kernels that differ only in which
// decoder they name. They are generated rather than written out, so the dispatch
// skeleton — one simdgroup per output row, eight rows per threadgroup, `simd_sum`
// and no threadgroup memory — exists once and cannot drift between packings.
#define ROWS_PER_THREADGROUP 8

/// `y = W · x` for one ggml packing, decoding in registers.
#define GEMV_KERNEL(name, decoder, unitsPerRow)                                     \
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
        const uint units = (unitsPerRow);                                           \
        for (uint u = lane; u < units; u += 32) { decoder(w, u, sink); }            \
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

GEMV_KERNEL(gemv_q4_0, decodeQ4_0, p.columns / 32)
GEMV_KERNEL(gemv_q4_1, decodeQ4_1, p.columns / 32)
GEMV_KERNEL(gemv_q5_0, decodeQ5_0, p.columns / 32)
GEMV_KERNEL(gemv_q5_1, decodeQ5_1, p.columns / 32)
GEMV_KERNEL(gemv_q8_0, decodeQ8_0, p.columns / 32)
GEMV_KERNEL(gemv_q4_K, decodeQ4_K, p.columns / 64)
GEMV_KERNEL(gemv_q5_K, decodeQ5_K, p.columns / 64)
GEMV_KERNEL(gemv_q6_K, decodeQ6_K, p.columns / 4)

DEQUANTISE_KERNEL(dequantise_q4_0, decodeQ4_0)
DEQUANTISE_KERNEL(dequantise_q4_1, decodeQ4_1)
DEQUANTISE_KERNEL(dequantise_q5_0, decodeQ5_0)
DEQUANTISE_KERNEL(dequantise_q5_1, decodeQ5_1)
DEQUANTISE_KERNEL(dequantise_q8_0, decodeQ8_0)
DEQUANTISE_KERNEL(dequantise_q4_K, decodeQ4_K)
DEQUANTISE_KERNEL(dequantise_q5_K, decodeQ5_K)
DEQUANTISE_KERNEL(dequantise_q6_K, decodeQ6_K)

/// MLX needs three buffers rather than one, so its kernels are spelled out.
#define GEMV_MLX_KERNEL(name, decoder)                                              \
    kernel void name(                                                               \
        device const uchar *weightBytes [[buffer(0)]],                              \
        device const float *x [[buffer(1)]],                                        \
        device float *y [[buffer(2)]],                                              \
        constant GEMVParams &p [[buffer(3)]],                                       \
        device const uchar *scales [[buffer(4)]],                                   \
        device const uchar *biases [[buffer(5)]],                                   \
        constant DequantiseParams &q [[buffer(6)]],                                 \
        uint group [[threadgroup_position_in_grid]],                                \
        uint simdgroup [[simdgroup_index_in_threadgroup]],                          \
        uint lane [[thread_index_in_simdgroup]]) {                                  \
        const uint row = group * ROWS_PER_THREADGROUP + simdgroup;                  \
        if (row >= p.rowCount) { return; }                                          \
        device const uchar *w =                                                     \
            weightBytes + p.weightOffset + (ulong)row * p.rowStride;                \
        DotSink sink{x, 0.0f};                                                      \
        const uint groupBase = row * q.groupsPerRow;                                \
        for (uint u = lane; u < q.groupsPerRow; u += 32) {                          \
            decoder(w, scales, biases, groupBase, q.groupSize, u, sink);            \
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
