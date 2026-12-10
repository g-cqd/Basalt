// Multi-token skinny-batch MMA (`M = 1..8`) kernels for speculative verification and small-batch forward.
//
// Design (`BM = 8, BN = 16, BK = 64`, 64 threads = 2 simdgroups, 3.4 KB threadgroup memory):
// - A 64×64 tiled GEMM pads `M = 2..8` to 64 rows (8×–32× wasted tile work).
// - Pure-register multi-row GEMV (`M = 4..8`) spills accumulators to thread-local stack on Apple M3.
// - Keeping zero local arrays and zero cross-iteration scale state in `BM = 8, BN = 16, BK = 64` lets each
//   simdgroup compute one `simdgroup_float8x8` tile with zero register spilling, reading each quantized weight
//   block ONCE from DRAM and executing all `M <= 8` rows in parallel via hardware MMA units at ~50–67 GB/s.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#include "QuantisedDecoders.h"

struct SkinnyGEMVParams {
    uint columns;       // k — reduction length
    uint rowCount;      // n — output features
    uint rowStride;     // bytes between weight rows
    uint weightOffset;  // bytes from buffer start to weight element 0
    uint batch;         // M in [1 .. 8]
};

#define SKINNY_BN 16u
#define SKINNY_BK 64u
#define SKINNY_LD 72u
#define SKINNY_THREADS 64u

inline half skinnyLoadHalf(device const uchar *p) {
    return as_type<half>((ushort)((ushort)p[0] | ((ushort)p[1] << 8)));
}

inline void skinnyLoadA64(
    device const float *x, uint columns, uint M, uint k0, uint tid, threadgroup half *sa
) {
    const uint aRow = tid >> 3u;        // 0..7
    const uint aCol = (tid & 7u) * 8u;  // 0, 8, 16, ..., 56
    threadgroup half *dst = sa + aRow * SKINNY_LD + aCol;
    if (aRow < M) {
        device const float *xp = x + (ulong)aRow * columns + k0 + aCol;
        *(threadgroup half4 *)(dst)      = half4(*(device const float4 *)(xp));
        *(threadgroup half4 *)(dst + 4u) = half4(*(device const float4 *)(xp + 4u));
    } else {
        *(threadgroup half4 *)(dst)      = half4(0.0h);
        *(threadgroup half4 *)(dst + 4u) = half4(0.0h);
    }
}

inline void skinnyLoadA32(
    device const float *x, uint columns, uint M, uint k0, uint tid, threadgroup half *sa
) {
    const uint aRow = tid >> 3u;        // 0..7
    const uint aCol = (tid & 7u) * 4u;  // 0, 4, 8, ..., 28
    threadgroup half *dst = sa + aRow * 40u + aCol;
    if (aRow < M) {
        *(threadgroup half4 *)(dst) = half4(*(device const float4 *)(x + (ulong)aRow * columns + k0 + aCol));
    } else {
        *(threadgroup half4 *)(dst) = half4(0.0h);
    }
}

inline void skinnyStoreOut16(
    simdgroup_float8x8 acc, threadgroup float *outTile,
    device float *y, uint n0, uint rowCount, uint M, uint tid, uint sg
) {
    simdgroup_store(acc, outTile + sg * 8u, 16u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < M * 16u; i += SKINNY_THREADS) {
        const uint m = i >> 4u;
        const uint col = i & 15u;
        if (n0 + col < rowCount) {
            y[(ulong)m * rowCount + n0 + col] = outTile[m * 16u + col];
        }
    }
}

inline void skinnyKBlockPairScales(
    device const uchar *sc, uint pair,
    thread uchar &scLb, thread uchar &mnLb, thread uchar &scHb, thread uchar &mnHb
) {
    if (pair < 2u) {
        const uint i = pair * 2u;
        scLb = sc[i] & 63u;      mnLb = sc[i + 4u] & 63u;
        scHb = sc[i + 1u] & 63u; mnHb = sc[i + 5u] & 63u;
    } else {
        const uint i = (pair - 2u) * 2u;
        scLb = (sc[i + 8u] & 0x0Fu) | ((sc[i] & 0xC0u) >> 2u);
        mnLb = (sc[i + 8u] >> 4u)   | ((sc[i + 4u] & 0xC0u) >> 2u);
        scHb = (sc[i + 9u] & 0x0Fu) | ((sc[i + 1u] & 0xC0u) >> 2u);
        mnHb = (sc[i + 9u] >> 4u)   | ((sc[i + 5u] & 0xC0u) >> 2u);
    }
}

/// Multi-position `q4_K` skinny MMA (`M = 1..8`, `inner % 256 == 0`).
/// Zero local arrays so every register stays live in the hardware register file (56+ GB/s on M3).
kernel void skinny_mma_q4_K(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant SkinnyGEMVParams &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = group * SKINNY_BN;
    if (n0 >= p.rowCount) { return; }
    const uint M = min(p.batch, 8u);
    threadgroup half sa[8u * SKINNY_LD];
    threadgroup half sb[SKINNY_BN * SKINNY_LD];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint bRow = tid >> 2u;   // 0..15
    const uint bSub = tid & 3u;    // 0..3 (8 packed bytes -> 16 nibbles)
    device const uchar *wRow =
        weightBytes + p.weightOffset + (ulong)min(n0 + bRow, p.rowCount - 1u) * p.rowStride;
    const uint sgN = sg * 8u;

    for (uint k0 = 0; k0 < p.columns; k0 += SKINNY_BK) {
        skinnyLoadA64(x, p.columns, M, k0, tid, sa);
        const uint blk = k0 >> 8u;
        const uint pair = (k0 & 255u) >> 6u;
        device const uchar *b = wRow + (ulong)blk * 144ul;
        const half d = skinnyLoadHalf(b);
        const half dmin = skinnyLoadHalf(b + 2u);
        uchar scLb, mnLb, scHb, mnHb;
        skinnyKBlockPairScales(b + 4u, pair, scLb, mnLb, scHb, mnHb);
        const half dscL = d * half(scLb), dmnL = -dmin * half(mnLb);
        const half dscH = d * half(scHb), dmnH = -dmin * half(mnHb);
        device const uchar *q = b + 16u + pair * 32u + bSub * 8u;
        const uchar4 p0 = *(device const packed_uchar4 *)(q);
        const uchar4 p1 = *(device const packed_uchar4 *)(q + 4u);
        threadgroup half *dst = sb + bRow * SKINNY_LD + bSub * 8u;
        *(threadgroup half4 *)(dst + 0u)  = fma(half4(p0 & 0x0Fu), dscL, dmnL);
        *(threadgroup half4 *)(dst + 4u)  = fma(half4(p1 & 0x0Fu), dscL, dmnL);
        *(threadgroup half4 *)(dst + 32u) = fma(half4(p0 >> 4u),   dscH, dmnH);
        *(threadgroup half4 *)(dst + 36u) = fma(half4(p1 >> 4u),   dscH, dmnH);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < SKINNY_BK; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sa + kk, SKINNY_LD);
            simdgroup_load(mb, sb + sgN * SKINNY_LD + kk, SKINNY_LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    skinnyStoreOut16(acc, (threadgroup float *)sb, y, n0, p.rowCount, M, tid, sg);
}

/// Multi-position `q5_K` skinny MMA (`M = 1..8`, `inner % 256 == 0`).
inline half4 skinnyFifthBitHalf(uchar4 plane, uchar mask) {
    return select(half4(0.0h), half4(16.0h), (plane & mask) != 0);
}

kernel void skinny_mma_q5_K(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant SkinnyGEMVParams &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = group * SKINNY_BN;
    if (n0 >= p.rowCount) { return; }
    const uint M = min(p.batch, 8u);
    threadgroup half sa[8u * SKINNY_LD];
    threadgroup half sb[SKINNY_BN * SKINNY_LD];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint bRow = tid >> 2u;
    const uint bSub = tid & 3u;
    device const uchar *wRow =
        weightBytes + p.weightOffset + (ulong)min(n0 + bRow, p.rowCount - 1u) * p.rowStride;
    const uint sgN = sg * 8u;

    for (uint k0 = 0; k0 < p.columns; k0 += SKINNY_BK) {
        skinnyLoadA64(x, p.columns, M, k0, tid, sa);
        const uint blk = k0 >> 8u;
        const uint pair = (k0 & 255u) >> 6u;
        device const uchar *b = wRow + (ulong)blk * 176ul;
        const half d = skinnyLoadHalf(b);
        const half dmin = skinnyLoadHalf(b + 2u);
        uchar scLb, mnLb, scHb, mnHb;
        skinnyKBlockPairScales(b + 4u, pair, scLb, mnLb, scHb, mnHb);
        const half dscL = d * half(scLb), dmnL = -dmin * half(mnLb);
        const half dscH = d * half(scHb), dmnH = -dmin * half(mnHb);
        const uchar maskL = (uchar)(1u << (pair * 2u));
        const uchar maskH = (uchar)(2u << (pair * 2u));
        const uchar4 h0 = *(device const packed_uchar4 *)(b + 16u + bSub * 8u);
        const uchar4 h1 = *(device const packed_uchar4 *)(b + 20u + bSub * 8u);
        device const uchar *q = b + 48u + pair * 32u + bSub * 8u;
        const uchar4 p0 = *(device const packed_uchar4 *)(q);
        const uchar4 p1 = *(device const packed_uchar4 *)(q + 4u);
        threadgroup half *dst = sb + bRow * SKINNY_LD + bSub * 8u;
        *(threadgroup half4 *)(dst + 0u)  = fma(half4(p0 & 0x0Fu) + skinnyFifthBitHalf(h0, maskL), dscL, dmnL);
        *(threadgroup half4 *)(dst + 4u)  = fma(half4(p1 & 0x0Fu) + skinnyFifthBitHalf(h1, maskL), dscL, dmnL);
        *(threadgroup half4 *)(dst + 32u) = fma(half4(p0 >> 4u)   + skinnyFifthBitHalf(h0, maskH), dscH, dmnH);
        *(threadgroup half4 *)(dst + 36u) = fma(half4(p1 >> 4u)   + skinnyFifthBitHalf(h1, maskH), dscH, dmnH);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < SKINNY_BK; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sa + kk, SKINNY_LD);
            simdgroup_load(mb, sb + sgN * SKINNY_LD + kk, SKINNY_LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    skinnyStoreOut16(acc, (threadgroup float *)sb, y, n0, p.rowCount, M, tid, sg);
}

/// Multi-position `q6_K` skinny MMA (`M = 1..8`, `inner % 256 == 0`).
kernel void skinny_mma_q6_K(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant SkinnyGEMVParams &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = group * SKINNY_BN;
    if (n0 >= p.rowCount) { return; }
    const uint M = min(p.batch, 8u);
    threadgroup half sa[8u * SKINNY_LD];
    threadgroup half sb[SKINNY_BN * SKINNY_LD];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint bRow = tid >> 2u;   // 0..15
    const uint bSub = tid & 3u;    // 0..3 -> 8 elements in each 32-elem sub-half
    device const uchar *wRow =
        weightBytes + p.weightOffset + (ulong)min(n0 + bRow, p.rowCount - 1u) * p.rowStride;
    const uint sgN = sg * 8u;
    const uint scHalf = bSub >> 1u;

    for (uint k0 = 0; k0 < p.columns; k0 += SKINNY_BK) {
        skinnyLoadA64(x, p.columns, M, k0, tid, sa);
        const uint blk = k0 >> 8u;
        const uint part = (k0 >> 7u) & 1u;
        const uint hiHalf = (k0 >> 6u) & 1u;
        device const uchar *b = wRow + (ulong)blk * 210ul;
        const half d = skinnyLoadHalf(b + 208u);
        device const uchar *sc = b + 192u + part * 8u + hiHalf * 4u + scHalf;
        device const uchar *qlBase = b + part * 64u + bSub * 8u;
        device const uchar *qhBase = b + 128u + part * 32u + bSub * 8u;
        const uchar4 l00 = *(device const packed_uchar4 *)(qlBase);
        const uchar4 l01 = *(device const packed_uchar4 *)(qlBase + 4u);
        const uchar4 l10 = *(device const packed_uchar4 *)(qlBase + 32u);
        const uchar4 l11 = *(device const packed_uchar4 *)(qlBase + 36u);
        const uchar4 h0  = *(device const packed_uchar4 *)(qhBase);
        const uchar4 h1  = *(device const packed_uchar4 *)(qhBase + 4u);
        const half sA = d * half(signedByte(sc[0]));
        const half sB = d * half(signedByte(sc[2]));
        threadgroup half *dst = sb + bRow * SKINNY_LD + bSub * 8u;
        if (hiHalf == 0u) {
            *(threadgroup half4 *)(dst + 0u)  = half4(short4((l00 & 0x0Fu) | ((h0 & 0x03u) << 4u)) - 32) * sA;
            *(threadgroup half4 *)(dst + 4u)  = half4(short4((l01 & 0x0Fu) | ((h1 & 0x03u) << 4u)) - 32) * sA;
            *(threadgroup half4 *)(dst + 32u) = half4(short4((l10 & 0x0Fu) | ((h0 & 0x0Cu) << 2u)) - 32) * sB;
            *(threadgroup half4 *)(dst + 36u) = half4(short4((l11 & 0x0Fu) | ((h1 & 0x0Cu) << 2u)) - 32) * sB;
        } else {
            *(threadgroup half4 *)(dst + 0u)  = half4(short4((l00 >> 4u) | (h0 & 0x30u)) - 32) * sA;
            *(threadgroup half4 *)(dst + 4u)  = half4(short4((l01 >> 4u) | (h1 & 0x30u)) - 32) * sA;
            *(threadgroup half4 *)(dst + 32u) = half4(short4((l10 >> 4u) | ((h0 & 0xC0u) >> 2u)) - 32) * sB;
            *(threadgroup half4 *)(dst + 36u) = half4(short4((l11 >> 4u) | ((h1 & 0xC0u) >> 2u)) - 32) * sB;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < SKINNY_BK; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sa + kk, SKINNY_LD);
            simdgroup_load(mb, sb + sgN * SKINNY_LD + kk, SKINNY_LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    skinnyStoreOut16(acc, (threadgroup float *)sb, y, n0, p.rowCount, M, tid, sg);
}

/// Multi-position `q8_0` skinny MMA (`M = 1..8`, `inner % 32 == 0`): `BM = 8, BN = 16, BK = 32`, 64 threads.
kernel void skinny_mma_q8_0(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant SkinnyGEMVParams &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = group * SKINNY_BN;
    if (n0 >= p.rowCount) { return; }
    const uint M = min(p.batch, 8u);
    const uint LD = 40u;
    threadgroup half sa[8u * 40u];
    threadgroup half sb[SKINNY_BN * 40u];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint bRow = tid >> 2u;   // 0..15
    const uint bSub = tid & 3u;    // 0..3 -> 8 int8 weights per thread
    device const uchar *wRow =
        weightBytes + p.weightOffset + (ulong)min(n0 + bRow, p.rowCount - 1u) * p.rowStride;
    const uint blocks = p.columns >> 5u;
    const uint sgN = sg * 8u;

    for (uint blk = 0; blk < blocks; ++blk) {
        const uint k0 = blk * 32u;
        skinnyLoadA32(x, p.columns, M, k0, tid, sa);
        device const uchar *b = wRow + (ulong)blk * 34ul;
        const half d = skinnyLoadHalf(b);
        const char4 w0 = char4(*(device const packed_char4 *)(b + 2u + bSub * 8u));
        const char4 w1 = char4(*(device const packed_char4 *)(b + 6u + bSub * 8u));
        threadgroup half *dst = sb + bRow * LD + bSub * 8u;
        *(threadgroup half4 *)(dst)      = half4(w0) * d;
        *(threadgroup half4 *)(dst + 4u) = half4(w1) * d;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sa + kk, LD);
            simdgroup_load(mb, sb + sgN * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    skinnyStoreOut16(acc, (threadgroup float *)sb, y, n0, p.rowCount, M, tid, sg);
}

/// Multi-position `q4_0` skinny MMA (`M = 1..8`, `inner % 32 == 0`): `BM = 8, BN = 16, BK = 32`, 64 threads.
kernel void skinny_mma_q4_0(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant SkinnyGEMVParams &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = group * SKINNY_BN;
    if (n0 >= p.rowCount) { return; }
    const uint M = min(p.batch, 8u);
    const uint LD = 40u;
    threadgroup half sa[8u * 40u];
    threadgroup half sb[SKINNY_BN * 40u];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint bRow = tid >> 2u;   // 0..15
    const uint bSub = tid & 3u;    // 0..3 -> 4 bytes = 4 low nibbles + 4 high nibbles
    device const uchar *wRow =
        weightBytes + p.weightOffset + (ulong)min(n0 + bRow, p.rowCount - 1u) * p.rowStride;
    const uint blocks = p.columns >> 5u;
    const uint sgN = sg * 8u;

    for (uint blk = 0; blk < blocks; ++blk) {
        const uint k0 = blk * 32u;
        skinnyLoadA32(x, p.columns, M, k0, tid, sa);
        device const uchar *b = wRow + (ulong)blk * 18ul;
        const half d = skinnyLoadHalf(b);
        const uchar4 q = *(device const packed_uchar4 *)(b + 2u + bSub * 4u);
        threadgroup half *dst = sb + bRow * LD + bSub * 4u;
        *(threadgroup half4 *)(dst)       = half4(short4(q & 0x0Fu) - 8) * d;
        *(threadgroup half4 *)(dst + 16u) = half4(short4(q >> 4u)   - 8) * d;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sa + kk, LD);
            simdgroup_load(mb, sb + sgN * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    skinnyStoreOut16(acc, (threadgroup float *)sb, y, n0, p.rowCount, M, tid, sg);
}

/// Multi-position `f16` skinny MMA (`M = 1..8`, `inner % 32 == 0` fast path + scalar tail): `BM = 8, BN = 16, BK = 32`.
kernel void skinny_mma_f16(
    device const uchar *weightBytes [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant SkinnyGEMVParams &p [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = group * SKINNY_BN;
    if (n0 >= p.rowCount) { return; }
    const uint M = min(p.batch, 8u);
    const uint LD = 40u;
    threadgroup half sa[8u * 40u];
    threadgroup half sb[SKINNY_BN * 40u];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint bRow = tid >> 2u;
    const uint bSub = tid & 3u;
    device const half *wRow =
        (device const half *)(weightBytes + p.weightOffset + (ulong)min(n0 + bRow, p.rowCount - 1u) * p.rowStride);
    const uint fullK = p.columns & ~31u;
    const uint sgN = sg * 8u;

    for (uint k0 = 0; k0 < fullK; k0 += 32u) {
        skinnyLoadA32(x, p.columns, M, k0, tid, sa);
        device const half *wp = wRow + k0 + bSub * 8u;
        threadgroup half *dst = sb + bRow * LD + bSub * 8u;
        *(threadgroup half4 *)(dst)      = *(device const half4 *)(wp);
        *(threadgroup half4 *)(dst + 4u) = *(device const half4 *)(wp + 4u);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sa + kk, LD);
            simdgroup_load(mb, sb + sgN * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Tail columns when `p.columns % 32 != 0`
    if (fullK < p.columns) {
        const uint aRow = tid >> 3u;
        const uint aCol = (tid & 7u) * 4u;
        for (uint i = 0; i < 4u; ++i) {
            const uint k = fullK + aCol + i;
            sa[aRow * LD + aCol + i] = (aRow < M && k < p.columns) ? half(x[(ulong)aRow * p.columns + k]) : 0.0h;
        }
        for (uint i = 0; i < 8u; ++i) {
            const uint k = fullK + bSub * 8u + i;
            sb[bRow * LD + bSub * 8u + i] = (k < p.columns) ? wRow[k] : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sa + kk, LD);
            simdgroup_load(mb, sb + sgN * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    skinnyStoreOut16(acc, (threadgroup float *)sb, y, n0, p.rowCount, M, tid, sg);
}

// =========================================================================
// BFloat16 zero-copy multi-position SkinnyGEMV (M in [1..8], simdgroup_half8x8)
// =========================================================================
kernel void skinny_mma_bf16(
    device const uchar *weights [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant SkinnyGEMVParams &p [[buffer(3)]],
    uint tgIdx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint n0 = tgIdx * SKINNY_BN;
    if (n0 >= p.rowCount) { return; }
    const uint M = min(p.batch, 8u);
    const uint LD = 40u;

    alignas(16) threadgroup half sa[8u * 40u];
    alignas(16) threadgroup half sb[SKINNY_BN * 40u];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint bRow = tid >> 2u;
    const uint bSub = tid & 3u;
    const uint globalRow = min(n0 + bRow, p.rowCount - 1u);
    device const bfloat *wRow = (device const bfloat *)(weights + p.weightOffset + (ulong)globalRow * p.rowStride);
    const uint fullK = p.columns & ~31u;
    const uint sgN = sg * 8u;

    for (uint k0 = 0; k0 < fullK; k0 += 32u) {
        skinnyLoadA32(x, p.columns, M, k0, tid, sa);
        device const bfloat *wp = wRow + k0 + bSub * 8u;
        threadgroup half *dst = sb + bRow * LD + bSub * 8u;
        *(threadgroup half4 *)(dst)      = half4(*(device const bfloat4 *)(wp));
        *(threadgroup half4 *)(dst + 4u) = half4(*(device const bfloat4 *)(wp + 4u));

        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sa + kk, LD);
            simdgroup_load(mb, sb + sgN * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (fullK < p.columns) {
        const uint aRow = tid >> 3u;
        const uint aCol = (tid & 7u) * 4u;
        for (uint i = 0; i < 4u; ++i) {
            const uint k = fullK + aCol + i;
            sa[aRow * LD + aCol + i] = (aRow < M && k < p.columns) ? half(x[(ulong)aRow * p.columns + k]) : 0.0h;
        }
        for (uint i = 0; i < 8u; ++i) {
            const uint k = fullK + bSub * 8u + i;
            sb[bRow * LD + bSub * 8u + i] = (k < p.columns) ? half(wRow[k]) : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, sa + kk, LD);
            simdgroup_load(mb, sb + sgN * LD + kk, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ma, mb, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    skinnyStoreOut16(acc, (threadgroup float *)sb, y, n0, p.rowCount, M, tid, sg);
}
