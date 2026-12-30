// Ultra-low-bit GPU dequantization kernels matching `CAlBasalt` (`al/std/ml/`) bit-for-bit:
// - `dequantise_paired_vq16`: 16-entry paired codebook (`anemll` Ternary-to-VQ), 42 B -> 32 floats.
// - `dequantise_qtip_256st`: bitshift-trellis 2-bit block (`arXiv:2406.11235`), 68 B -> 256 floats
//   with O(1) parallel 16-bit shift-register window reconstruction per output weight.
#include <metal_stdlib>
using namespace metal;

struct UltraLowBitParams {
    uint blockCount;
};

inline float ulbLoadHalf(device const uchar *p) {
    return (float)as_type<half>((ushort)((ushort)p[0] | ((ushort)p[1] << 8u)));
}

inline int ulbSignedByte(uchar x) {
    return (int)(char)x;
}

/// Paired-VQ16 block layout (42 bytes -> 32 floats):
/// - `b[0..1]`: FP16 `d` (little-endian `half`)
/// - `b[2..33]`: `int8_t codebook[32]` (`16` pairs: entry `e` is `(codebook[2*e], codebook[2*e+1])`)
/// - `b[34..41]`: `uint8_t indices[8]` (`e0 = indices[p] & 0x0F`, `e1 = indices[p] >> 4`)
/// Dispatch: 1 thread per index byte (`blockCount * 8` threads total; 4 output floats per thread).
kernel void dequantise_paired_vq16(
    device const uchar *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant UltraLowBitParams &p [[buffer(2)]],
    uint unit [[thread_position_in_grid]]) {
    const uint block = unit >> 3u;
    if (block >= p.blockCount) { return; }
    const uint pairByte = unit & 7u;
    device const uchar *b = src + (ulong)block * 42ul;
    const float scale = ulbLoadHalf(b) * (1.0f / 127.0f);
    const uchar idx = b[34u + pairByte];
    const uint e0 = (uint)(idx & 0x0Fu);
    const uint e1 = (uint)(idx >> 4u);
    const ulong outBase = (ulong)block * 32ul + (ulong)pairByte * 4ul;
    dst[outBase + 0u] = (float)ulbSignedByte(b[2u + e0 * 2u]) * scale;
    dst[outBase + 1u] = (float)ulbSignedByte(b[2u + e0 * 2u + 1u]) * scale;
    dst[outBase + 2u] = (float)ulbSignedByte(b[2u + e1 * 2u]) * scale;
    dst[outBase + 3u] = (float)ulbSignedByte(b[2u + e1 * 2u + 1u]) * scale;
}

/// QTIP-256st bitshift-trellis block layout (68 bytes -> 256 floats):
/// - `b[0..1]`: FP16 `d` (little-endian `half`)
/// - `b[2..3]`: `uint16_t seed` (little-endian initial 16-bit shift-register state)
/// - `b[4..67]`: `uint8_t bits[64]` (`256` 2-bit codes packed 4 per byte, LSB-first)
/// Each output weight `i` reconstructs the exact 16-bit trellis state window ending at symbol `i`
/// in O(1) parallel (at most 8 symbols) with zero serial loop dependency.
/// Dispatch: 1 thread per output weight (`blockCount * 256` threads total).
kernel void dequantise_qtip_256st(
    device const uchar *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant UltraLowBitParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
    const uint block = tid >> 8u;
    if (block >= p.blockCount) { return; }
    const uint i = tid & 255u;
    device const uchar *b = src + (ulong)block * 68ul;
    const float scale = ulbLoadHalf(b) * (1.0f / 128.0f);
    const uint seed = (uint)b[2] | ((uint)b[3] << 8u);

    uint state = (i < 7u) ? (((seed << ((i + 1u) * 2u)) & 0xFFFFu)) : 0u;
    const uint firstSym = (i >= 7u) ? (i - 7u) : 0u;
    for (uint s = firstSym; s <= i; ++s) {
        const uint shift = (i - s) * 2u;
        const uint code = (uint)((b[4u + (s >> 2u)] >> ((s & 3u) * 2u)) & 3u);
        state |= (code << shift);
    }
    const uint h = state * 0x9E3779B1u;
    const int q = (int)((h >> 24u) & 0xFFu) - 128;
    dst[(ulong)block * 256ul + i] = (float)q * scale;
}
