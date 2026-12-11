// TurboQuant + Extended RaBitQ 4-bit / 2-bit KV-cache append and FlashDecode attention kernels
// (Zandieh et al., ICLR 2026; Gao et al., SIGMOD 2025).
//
// Provides both:
// 1. Engine-integrated `kv_append_tq4` / `kv_append_tq2` and `attention_split_tq4` / `attention_split_tq2`
//    matching `AttentionKIVI.metal`'s exact `CacheParams` / `AttentionParams` ABI (`QuantisationScheme.tq4` / `.tq2`).
// 2. Standalone `tq_kv_append_*` / `tq_kv_attend_*` kernels for `MetalTurboQuantKV`.
#include <metal_stdlib>
#include "AttentionParams.h"
#include "Rotary.h"
using namespace metal;

constant uint TQ_HEAD [[function_constant(5)]];

// Exact finite-D Beta((D-1)/2, (D-1)/2) Lloyd-Max centroids & Voronoi boundaries (matching AemiVector.BetaLloydMaxCodebook).
constant float TQ_C4_64[16] = { -0.3308752f, -0.2530101f, -0.1989577f, -0.1550229f, -0.1165720f, -0.0813780f, -0.0481317f, -0.0159334f, 0.0159334f, 0.0481317f, 0.0813780f, 0.1165720f, 0.1550229f, 0.1989577f, 0.2530101f, 0.3308752f };
constant float TQ_B4_64[15] = { -0.2919427f, -0.2259839f, -0.1769903f, -0.1357974f, -0.0989750f, -0.0647548f, -0.0320326f, 0.0000000f, 0.0320326f, 0.0647548f, 0.0989750f, 0.1357974f, 0.1769903f, 0.2259839f, 0.2919427f };
constant float TQ_C4_128[16] = { -0.2377203f, -0.1809035f, -0.1418756f, -0.1103555f, -0.0828869f, -0.0578176f, -0.0341802f, -0.0113123f, 0.0113123f, 0.0341802f, 0.0578176f, 0.0828869f, 0.1103555f, 0.1418756f, 0.1809035f, 0.2377203f };
constant float TQ_B4_128[15] = { -0.2093119f, -0.1613895f, -0.1261155f, -0.0966212f, -0.0703522f, -0.0459989f, -0.0227462f, 0.0000000f, 0.0227462f, 0.0459989f, 0.0703522f, 0.0966212f, 0.1261155f, 0.1613895f, 0.2093119f };
constant float TQ_C4_256[16] = { -0.1694506f, -0.1286357f, -0.1007473f, -0.0782961f, -0.0587728f, -0.0409807f, -0.0242208f, -0.0080152f, 0.0080152f, 0.0242208f, 0.0409807f, 0.0587728f, 0.0782961f, 0.1007473f, 0.1286357f, 0.1694506f };
constant float TQ_B4_256[15] = { -0.1490432f, -0.1146915f, -0.0895217f, -0.0685344f, -0.0498767f, -0.0326007f, -0.0161180f, 0.0000000f, 0.0161180f, 0.0326007f, 0.0498767f, 0.0685344f, 0.0895217f, 0.1146915f, 0.1490432f };
constant float TQ_C2_64[4] = { -0.1874973f, -0.0565150f, 0.0565150f, 0.1874973f };
constant float TQ_B2_64[3] = { -0.1220061f, 0.0000000f, 0.1220061f };
constant float TQ_C2_128[4] = { -0.1330418f, -0.0399917f, 0.0399917f, 0.1330418f };
constant float TQ_B2_128[3] = { -0.0865168f, 0.0000000f, 0.0865168f };
constant float TQ_C2_256[4] = { -0.0942380f, -0.0282887f, 0.0282887f, 0.0942380f };
constant float TQ_B2_256[3] = { -0.0612633f, 0.0000000f, 0.0612633f };

inline constant float *tq_centroids_table(uint bits, uint D) {
    if (bits == 4u) { return D == 64u ? TQ_C4_64 : (D == 128u ? TQ_C4_128 : TQ_C4_256); }
    return D == 64u ? TQ_C2_64 : (D == 128u ? TQ_C2_128 : TQ_C2_256);
}

inline constant float *tq_bounds_table(uint bits, uint D) {
    if (bits == 4u) { return D == 64u ? TQ_B4_64 : (D == 128u ? TQ_B4_128 : TQ_B4_256); }
    return D == 64u ? TQ_B2_64 : (D == 128u ? TQ_B2_128 : TQ_B2_256);
}

inline ulong tq_align16(ulong n) { return (n + 15ul) & ~15ul; }

struct TQKVParams {
    uint headDim;
    uint kvHeads;
    uint queryHeads;
    uint capacity;
    uint slotStart;
    uint tokenCount;
    uint seqLen;
    float attnScale;
};

inline float tq_rademacher(uint i) {
    uint x = (i * 0x9E3779B9u) ^ 0x54514B56u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    x ^= (x >> 16);
    return (x & 1u) == 0u ? 1.0f : -1.0f;
}

// Uniform-barrier WHT safe when threadgroup has >= headDim threads (e.g. 256 threads with D=64/128/256).
inline float tq_wht(float val, uint tid, uint headDim, threadgroup float *shared) {
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float partner = simd_shuffle_xor(val, s);
        val = ((tid & s) == 0u) ? (val + partner) : (partner - val);
    }
    for (uint s = 32u; s < headDim; s <<= 1u) {
        if (tid < headDim) { shared[tid] = val; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < headDim) {
            float partner = shared[tid ^ s];
            val = ((tid & s) == 0u) ? (val + partner) : (partner - val);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return val * rsqrt(float(headDim));
}

inline float tq_tg_sum(float val, uint tid, uint headDim, threadgroup float *reduceBuf) {
    float sg = simd_sum(tid < headDim ? val : 0.0f);
    if ((tid & 31u) == 0u && (tid >> 5) < 8u) {
        reduceBuf[tid >> 5] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint groups = headDim >> 5;
    float total = 0.0f;
    for (uint g = 0u; g < groups; ++g) { total += reduceBuf[g]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline uint tq_encode_4bit(float x, threadgroup const float *bounds) {
    uint code = 0u;
    #pragma unroll
    for (uint b = 0u; b < 15u; ++b) { code += (x > bounds[b]) ? 1u : 0u; }
    return code;
}

inline uint tq_encode_2bit(float x, threadgroup const float *bounds) {
    return (x > bounds[0] ? 1u : 0u) + (x > bounds[1] ? 1u : 0u) + (x > bounds[2] ? 1u : 0u);
}

inline float4 tq_wht_128(float4 v, uint lane) {
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float4 partner = simd_shuffle_xor(v, s);
        v = ((lane & s) == 0u) ? (v + partner) : (partner - v);
    }
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    return float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3) * rsqrt(128.0f);
}

inline void tq_wht_simd32(thread float *x, uint lane, uint E, uint headDim) {
    for (uint e = 0u; e < E; ++e) {
        float v = x[e];
        #pragma unroll
        for (uint s = 1u; s < 32u; s <<= 1u) {
            float partner = simd_shuffle_xor(v, s);
            v = ((lane & s) == 0u) ? (v + partner) : (partner - v);
        }
        x[e] = v;
    }
    for (uint stride = 1u; stride < E; stride <<= 1u) {
        for (uint base = 0u; base < E; base += stride << 1u) {
            for (uint j = 0u; j < stride; ++j) {
                float a = x[base + j], b = x[base + j + stride];
                x[base + j] = a + b;
                x[base + j + stride] = a - b;
            }
        }
    }
    const float inv = rsqrt(float(headDim));
    for (uint e = 0u; e < E; ++e) { x[e] *= inv; }
}

// MARK: - Engine-integrated KV append (`kv_append_tq4`, `kv_append_tq2`)

#define TQ_ENGINE_APPEND_KERNEL(name, BITS)                                                         \
    kernel void name(                                                                               \
        device const float *keys [[buffer(0)]],                                                     \
        device const float *values [[buffer(1)]],                                                   \
        device uchar *keyArena [[buffer(2)]],                                                       \
        device uchar *valArena [[buffer(3)]],                                                       \
        constant CacheParams &p [[buffer(4)]],                                                      \
        device const float *cosine [[buffer(5)]],                                                   \
        device const float *sine [[buffer(6)]],                                                     \
        uint tg [[threadgroup_position_in_grid]],                                                   \
        uint numTGs [[threadgroups_per_grid]],                                                      \
        uint tid [[thread_index_in_threadgroup]]) {                                                 \
        constexpr uint vpb = 8u / (BITS);                                                           \
        const uint D = p.headDimension, cap = p.capacity, width = p.headCount * D;                  \
        const uint totalPlanes = max(p.layerCount, p.layer + 1u) * p.headCount;                     \
        const uint bytesPerSlot = D / vpb;                                                          \
        const ulong scalesOff = tq_align16((ulong)totalPlanes * cap * bytesPerSlot);                \
        device half *kScales = (device half *)(keyArena + scalesOff);                               \
        device half *vScales = (device half *)(valArena + scalesOff);                               \
                                                                                                    \
        threadgroup float shared[256];                                                              \
        threadgroup float reduceBuf[8];                                                             \
        threadgroup float tgCents[16];                                                              \
        threadgroup float tgBounds[15];                                                             \
        threadgroup uchar tgCode[256];                                                              \
                                                                                                    \
        constant float *cTbl = tq_centroids_table((BITS), D);                                       \
        constant float *bTbl = tq_bounds_table((BITS), D);                                          \
        constexpr uint nCents = 1u << (BITS);                                                       \
        if (tid < nCents) { tgCents[tid] = cTbl[tid]; }                                             \
        if (tid < nCents - 1u) { tgBounds[tid] = bTbl[tid]; }                                       \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
                                                                                                    \
        const float sgn = (tid < D) ? tq_rademacher(tid) : 1.0f;                                    \
        const uint totalPairs = p.headCount * p.tokenCount;                                         \
        for (uint pair = tg; pair < totalPairs; pair += numTGs) {                                   \
            const uint tok = pair / p.headCount;                                                    \
            const uint head = pair % p.headCount;                                                   \
            const uint plane = p.layer * p.headCount + head;                                        \
            const uint slot = (p.slot + tok) % cap;                                                 \
            const uint rowBase = tok * width + head * D;                                            \
            const ulong slotIndex = (ulong)plane * cap + slot;                                      \
            const ulong packedBase = slotIndex * bytesPerSlot;                                      \
                                                                                                    \
            float kRaw = 0.0f;                                                                      \
            if (tid < D) {                                                                          \
                kRaw = keys[rowBase + tid];                                                         \
                if (p.hasRope != 0u) {                                                              \
                    const uint table = p.tableOffset + rowBase;                                     \
                    const RotaryPair pr = rotary_pair(tid, D, p.interleaved != 0u);                 \
                    const float2 turned = rotate_pair(                                              \
                        keys[rowBase + pr.first], keys[rowBase + pr.second],                        \
                        cosine[table + pr.angle], sine[table + pr.angle]);                          \
                    kRaw = (tid == pr.first) ? turned.x : turned.y;                                 \
                }                                                                                   \
            }                                                                                       \
            const float kNorm = sqrt(tq_tg_sum(kRaw * kRaw, tid, D, reduceBuf));                    \
            float kRot = tq_wht((kNorm > 1e-12f && tid < D) ? ((kRaw / kNorm) * sgn) : 0.0f,        \
                tid, D, shared);                                                                    \
            uint kCode = 0u;                                                                        \
            if (tid < D && kNorm > 1e-12f) {                                                        \
                kCode = ((BITS) == 4u) ? tq_encode_4bit(kRot, tgBounds)                             \
                                       : tq_encode_2bit(kRot, tgBounds);                            \
            }                                                                                       \
            const float kAlign = tq_tg_sum(tid < D ? (kRot * tgCents[kCode]) : 0.0f,                \
                tid, D, reduceBuf);                                                                 \
            if (tid < D) { tgCode[tid] = uchar(kCode); }                                            \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
            if (tid < bytesPerSlot) {                                                               \
                if ((BITS) == 4u) {                                                                 \
                    keyArena[packedBase + tid] =                                                    \
                        (tgCode[tid * 2u] & 0x0Fu) | ((tgCode[tid * 2u + 1u] & 0x0Fu) << 4u);       \
                } else {                                                                            \
                    const uint base4 = tid * 4u;                                                    \
                    keyArena[packedBase + tid] =                                                    \
                        (tgCode[base4] & 3u) | ((tgCode[base4 + 1u] & 3u) << 2u)                    \
                        | ((tgCode[base4 + 2u] & 3u) << 4u) | ((tgCode[base4 + 3u] & 3u) << 6u);    \
                }                                                                                   \
            }                                                                                       \
            if (tid == 0u) {                                                                        \
                kScales[slotIndex] = half(kNorm > 1e-12f ? (kNorm / max(kAlign, 1e-6f)) : 0.0f);    \
            }                                                                                       \
                                                                                                    \
            const float vRaw = (tid < D) ? values[rowBase + tid] : 0.0f;                            \
            const float vNorm = sqrt(tq_tg_sum(vRaw * vRaw, tid, D, reduceBuf));                    \
            float vRot = tq_wht((vNorm > 1e-12f && tid < D) ? ((vRaw / vNorm) * sgn) : 0.0f,        \
                tid, D, shared);                                                                    \
            uint vCode = 0u;                                                                        \
            if (tid < D && vNorm > 1e-12f) {                                                        \
                vCode = ((BITS) == 4u) ? tq_encode_4bit(vRot, tgBounds)                             \
                                       : tq_encode_2bit(vRot, tgBounds);                            \
            }                                                                                       \
            const float vAlign = tq_tg_sum(tid < D ? (vRot * tgCents[vCode]) : 0.0f,                \
                tid, D, reduceBuf);                                                                 \
            if (tid < D) { tgCode[tid] = uchar(vCode); }                                            \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
            if (tid < bytesPerSlot) {                                                               \
                if ((BITS) == 4u) {                                                                 \
                    valArena[packedBase + tid] =                                                    \
                        (tgCode[tid * 2u] & 0x0Fu) | ((tgCode[tid * 2u + 1u] & 0x0Fu) << 4u);       \
                } else {                                                                            \
                    const uint base4 = tid * 4u;                                                    \
                    valArena[packedBase + tid] =                                                    \
                        (tgCode[base4] & 3u) | ((tgCode[base4 + 1u] & 3u) << 2u)                    \
                        | ((tgCode[base4 + 2u] & 3u) << 4u) | ((tgCode[base4 + 3u] & 3u) << 6u);    \
                }                                                                                   \
            }                                                                                       \
            if (tid == 0u) {                                                                        \
                vScales[slotIndex] = half(vNorm > 1e-12f ? (vNorm / max(vAlign, 1e-6f)) : 0.0f);    \
            }                                                                                       \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
        }                                                                                           \
    }

TQ_ENGINE_APPEND_KERNEL(kv_append_tq4, 4u)
TQ_ENGINE_APPEND_KERNEL(kv_append_tq2, 2u)

// MARK: - Engine-integrated 8-SIMD-group FlashDecode attention (`attention_split_tq4`, `attention_split_tq2`)

#define TQ_SPLIT_SIMDGROUPS 8u

#define TQ_ENGINE_ATTENTION_KERNEL(name, BITS)                                                      \
    kernel void name(                                                                               \
        device const float *queries [[buffer(0)]],                                                  \
        device const uchar *keyArena [[buffer(1)]],                                                 \
        device const uchar *valArena [[buffer(2)]],                                                 \
        device float *out [[buffer(3)]],                                                            \
        constant AttentionParams &p [[buffer(4)]],                                                  \
        threadgroup float *scratch [[threadgroup(0)]],                                              \
        uint3 tg [[threadgroup_position_in_grid]],                                                  \
        uint tid [[thread_index_in_threadgroup]],                                                   \
        uint lane [[thread_index_in_simdgroup]],                                                    \
        uint sg [[simdgroup_index_in_threadgroup]]) {                                               \
        constexpr uint vpb = 8u / (BITS), mask = (1u << (BITS)) - 1u;                               \
        const uint head = tg.x, token = tg.y, cap = p.capacity;                                     \
        const uint hd = TQ_HEAD > 0u ? TQ_HEAD : p.headDimension;                                   \
        const uint E = hd >> 5;                                                                     \
        const uint kvHead = head / max(p.headCount / p.keyValueHeadCount, 1u);                      \
        const uint totalPlanes = max(p.layerCount, p.layer + 1u) * p.keyValueHeadCount;             \
        const uint plane = p.layer * p.keyValueHeadCount + kvHead;                                  \
        const uint bytesPerSlot = hd / vpb;                                                         \
        const ulong scalesOff = tq_align16((ulong)totalPlanes * cap * bytesPerSlot);                \
                                                                                                    \
        device const uchar *kPlane = keyArena + (ulong)plane * cap * bytesPerSlot;                  \
        device const half *ksPlane = (device const half *)(keyArena + scalesOff) + (ulong)plane * cap; \
        device const uchar *vPlane = valArena + (ulong)plane * cap * bytesPerSlot;                  \
        device const half *vsPlane = (device const half *)(valArena + scalesOff) + (ulong)plane * cap; \
                                                                                                    \
        threadgroup float *accumulators = scratch;                                                  \
        threadgroup float *maxima = accumulators + TQ_SPLIT_SIMDGROUPS * hd;                        \
        threadgroup float *sums = maxima + TQ_SPLIT_SIMDGROUPS;                                     \
        threadgroup float tgCents[16];                                                              \
        constant float *cTbl = tq_centroids_table((BITS), hd);                                      \
        constexpr uint nCents = 1u << (BITS);                                                       \
        if (tid < nCents) { tgCents[tid] = cTbl[tid]; }                                             \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
                                                                                                    \
        device const float *qPtr = queries + (ulong)(token * p.headCount + head) * hd;              \
        float qR[8], vAcc[8], sgn[8];                                                               \
        const uint shift = ((BITS) == 4u) ? ((lane & 1u) << 2) : ((lane & 3u) << 1);                \
        for (uint e = 0u; e < E; ++e) {                                                             \
            const uint idx = lane + (e << 5);                                                       \
            sgn[e] = tq_rademacher(idx);                                                            \
            qR[e] = qPtr[idx] * sgn[e];                                                             \
            vAcc[e] = 0.0f;                                                                         \
        }                                                                                           \
        tq_wht_simd32(qR, lane, E, hd);                                                             \
                                                                                                    \
        const uint visible = p.bidirectional != 0u                                                  \
            ? p.length : min(p.length, token + (p.length - p.tokenCount) + 1u);                     \
        const uint laneByte = ((BITS) == 4u) ? (lane >> 1) : (lane >> 2);                           \
        constexpr uint byteStride = ((BITS) == 4u) ? 16u : 8u;                                      \
        float m = -INFINITY, l = 0.0f;                                                              \
        for (uint at = sg; at < visible; at += TQ_SPLIT_SIMDGROUPS) {                               \
            uint slot = p.start + at; if (slot >= cap) { slot -= cap; }                             \
            device const uchar *kr = kPlane + (ulong)slot * bytesPerSlot + laneByte;                \
            float partial = 0.0f;                                                                   \
            _Pragma("unroll")                                                                       \
            for (uint e = 0u; e < E; ++e) {                                                         \
                partial = fma(qR[e], tgCents[(kr[e * byteStride] >> shift) & mask], partial);       \
            }                                                                                       \
            const float score = simd_sum(partial) * float(ksPlane[slot]) * p.scale;                 \
            const float mNew = max(m, score);                                                       \
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);                            \
            const float beta = exp(score - mNew);                                                   \
            l = fma(l, alpha, beta);                                                                \
            m = mNew;                                                                               \
            const float bv = beta * float(vsPlane[slot]);                                           \
            device const uchar *vr = vPlane + (ulong)slot * bytesPerSlot + laneByte;                \
            _Pragma("unroll")                                                                       \
            for (uint e = 0u; e < E; ++e) {                                                         \
                vAcc[e] = fma(vAcc[e], alpha, bv * tgCents[(vr[e * byteStride] >> shift) & mask]);  \
            }                                                                                       \
        }                                                                                           \
        for (uint e = 0u; e < E; ++e) { accumulators[sg * hd + lane + (e << 5)] = vAcc[e]; }        \
        if (lane == 0u) { maxima[sg] = m; sums[sg] = l; }                                           \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
                                                                                                    \
        if (sg == 0u) {                                                                             \
            float peak = -INFINITY;                                                                 \
            for (uint s = 0u; s < TQ_SPLIT_SIMDGROUPS; ++s) { peak = max(peak, maxima[s]); }        \
            float denom = 0.0f;                                                                     \
            float merged[8];                                                                        \
            for (uint e = 0u; e < E; ++e) { merged[e] = 0.0f; }                                     \
            for (uint s = 0u; s < TQ_SPLIT_SIMDGROUPS; ++s) {                                       \
                if (maxima[s] != -INFINITY) {                                                       \
                    const float w = exp(maxima[s] - peak);                                          \
                    denom += sums[s] * w;                                                           \
                    for (uint e = 0u; e < E; ++e) {                                                 \
                        merged[e] = fma(accumulators[s * hd + lane + (e << 5)], w, merged[e]);      \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
            const float invL = denom > 0.0f ? (1.0f / denom) : 0.0f;                                \
            for (uint e = 0u; e < E; ++e) { merged[e] *= invL; }                                    \
            tq_wht_simd32(merged, lane, E, hd);                                                     \
            device float *oPtr = out + (ulong)(token * p.headCount + head) * hd;                    \
            for (uint e = 0u; e < E; ++e) { oPtr[lane + (e << 5)] = merged[e] * sgn[e]; }           \
        }                                                                                           \
    }

TQ_ENGINE_ATTENTION_KERNEL(attention_split_tq4, 4u)
TQ_ENGINE_ATTENTION_KERNEL(attention_split_tq2, 2u)

// MARK: - Tiled 8-query-per-TG FlashAttention for TurboQuant prefill (`attention_flash_tq4`, `attention_flash_tq2`)
//
// Each of the 8 simdgroups (`sg = 0..7`) owns one query row `token = tg.y * 8 + sg` while all 256 threads
// cooperatively stage `tileKV` (32 for hd<=128, 16 for hd=256) packed K/V slots + half scales into 4.2 KiB
// of threadgroup SRAM — cutting K/V DRAM reads by 8x during prefill and 16-token DFlash2 verify with zero
// cross-simdgroup reduction barriers.

#define TQ_ENGINE_FLASH_KERNEL(name, BITS)                                                          \
    kernel void name(                                                                               \
        device const float *queries [[buffer(0)]],                                                  \
        device const uchar *keyArena [[buffer(1)]],                                                 \
        device const uchar *valArena [[buffer(2)]],                                                 \
        device float *out [[buffer(3)]],                                                            \
        constant AttentionParams &p [[buffer(4)]],                                                  \
        uint3 tg [[threadgroup_position_in_grid]],                                                  \
        uint tid [[thread_index_in_threadgroup]],                                                   \
        uint lane [[thread_index_in_simdgroup]],                                                    \
        uint sg [[simdgroup_index_in_threadgroup]]) {                                               \
        constexpr uint vpb = 8u / (BITS), mask = (1u << (BITS)) - 1u;                               \
        const uint head = tg.x, qBase = tg.y * 8u, token = qBase + sg, cap = p.capacity;            \
        const bool validQ = token < p.tokenCount;                                                   \
        const uint hd = TQ_HEAD > 0u ? TQ_HEAD : p.headDimension;                                   \
        const uint E = hd >> 5;                                                                     \
        const uint kvHead = head / max(p.headCount / p.keyValueHeadCount, 1u);                      \
        const uint totalPlanes = max(p.layerCount, p.layer + 1u) * p.keyValueHeadCount;             \
        const uint plane = p.layer * p.keyValueHeadCount + kvHead;                                  \
        const uint bytesPerSlot = hd / vpb;                                                         \
        const ulong scalesOff = tq_align16((ulong)totalPlanes * cap * bytesPerSlot);                \
                                                                                                    \
        device const uchar *kPlane = keyArena + (ulong)plane * cap * bytesPerSlot;                  \
        device const half *ksPlane = (device const half *)(keyArena + scalesOff) + (ulong)plane * cap; \
        device const uchar *vPlane = valArena + (ulong)plane * cap * bytesPerSlot;                  \
        device const half *vsPlane = (device const half *)(valArena + scalesOff) + (ulong)plane * cap; \
                                                                                                    \
        threadgroup uchar kTile[2048];                                                              \
        threadgroup uchar vTile[2048];                                                              \
        threadgroup half ksTile[32];                                                                \
        threadgroup half vsTile[32];                                                                \
        threadgroup float tgCents[16];                                                              \
        constant float *cTbl = tq_centroids_table((BITS), hd);                                      \
        constexpr uint nCents = 1u << (BITS);                                                       \
        if (tid < nCents) { tgCents[tid] = cTbl[tid]; }                                             \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                            \
                                                                                                    \
        float qR[8], vAcc[8], sgn[8];                                                               \
        const uint shift = ((BITS) == 4u) ? ((lane & 1u) << 2) : ((lane & 3u) << 1);                \
        const uint laneByte = ((BITS) == 4u) ? (lane >> 1) : (lane >> 2);                           \
        constexpr uint byteStride = ((BITS) == 4u) ? 16u : 8u;                                      \
        if (validQ) {                                                                               \
            device const float *qPtr = queries + (ulong)(token * p.headCount + head) * hd;          \
            for (uint e = 0u; e < E; ++e) {                                                         \
                const uint idx = lane + (e << 5);                                                   \
                sgn[e] = tq_rademacher(idx);                                                        \
                qR[e] = qPtr[idx] * sgn[e];                                                         \
                vAcc[e] = 0.0f;                                                                     \
            }                                                                                       \
            tq_wht_simd32(qR, lane, E, hd);                                                         \
        }                                                                                           \
                                                                                                    \
        const uint lastTok = min(p.tokenCount - 1u, qBase + 7u);                                    \
        const uint maxVisible = p.bidirectional != 0u                                               \
            ? p.length : min(p.length, lastTok + (p.length - p.tokenCount) + 1u);                   \
        const uint visible = p.bidirectional != 0u                                                  \
            ? p.length : min(p.length, token + (p.length - p.tokenCount) + 1u);                     \
        const uint tileKV = min(32u, 2048u / bytesPerSlot);                                         \
        float m = -INFINITY, l = 0.0f;                                                              \
        for (uint kvBase = 0u; kvBase < maxVisible; kvBase += tileKV) {                             \
            const uint tileLen = min(tileKV, maxVisible - kvBase);                                  \
            const uint totalBytes = tileLen * bytesPerSlot;                                         \
            for (uint b = tid; b < totalBytes; b += 256u) {                                         \
                const uint j = b / bytesPerSlot;                                                    \
                const uint off = b - j * bytesPerSlot;                                              \
                uint slot = p.start + kvBase + j; if (slot >= cap) { slot -= cap; }                 \
                kTile[b] = kPlane[(ulong)slot * bytesPerSlot + off];                                \
                vTile[b] = vPlane[(ulong)slot * bytesPerSlot + off];                                \
            }                                                                                       \
            if (tid < tileLen) {                                                                    \
                uint slot = p.start + kvBase + tid; if (slot >= cap) { slot -= cap; }               \
                ksTile[tid] = ksPlane[slot];                                                        \
                vsTile[tid] = vsPlane[slot];                                                        \
            }                                                                                       \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
            if (validQ) {                                                                           \
                const uint limitJ = (kvBase < visible) ? min(tileLen, visible - kvBase) : 0u;       \
                for (uint j = 0u; j < limitJ; ++j) {                                                \
                    threadgroup const uchar *kr = kTile + j * bytesPerSlot + laneByte;              \
                    float partial = 0.0f;                                                           \
                    _Pragma("unroll")                                                               \
                    for (uint e = 0u; e < E; ++e) {                                                 \
                        partial = fma(qR[e], tgCents[(kr[e * byteStride] >> shift) & mask], partial); \
                    }                                                                               \
                    const float score = simd_sum(partial) * float(ksTile[j]) * p.scale;             \
                    const float mNew = max(m, score);                                               \
                    const float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);                    \
                    const float beta = exp(score - mNew);                                           \
                    l = fma(l, alpha, beta);                                                        \
                    m = mNew;                                                                       \
                    const float bv = beta * float(vsTile[j]);                                       \
                    threadgroup const uchar *vr = vTile + j * bytesPerSlot + laneByte;              \
                    _Pragma("unroll")                                                               \
                    for (uint e = 0u; e < E; ++e) {                                                 \
                        vAcc[e] = fma(vAcc[e], alpha, bv * tgCents[(vr[e * byteStride] >> shift) & mask]); \
                    }                                                                               \
                }                                                                                   \
            }                                                                                       \
            threadgroup_barrier(mem_flags::mem_threadgroup);                                        \
        }                                                                                           \
        if (validQ) {                                                                               \
            const float invL = l > 0.0f ? (1.0f / l) : 0.0f;                                        \
            for (uint e = 0u; e < E; ++e) { vAcc[e] *= invL; }                                      \
            tq_wht_simd32(vAcc, lane, E, hd);                                                       \
            device float *oPtr = out + (ulong)(token * p.headCount + head) * hd;                    \
            for (uint e = 0u; e < E; ++e) { oPtr[lane + (e << 5)] = vAcc[e] * sgn[e]; }             \
        }                                                                                           \
    }

TQ_ENGINE_FLASH_KERNEL(attention_flash_tq4, 4u)
TQ_ENGINE_FLASH_KERNEL(attention_flash_tq2, 2u)

// MARK: - Standalone MetalTurboQuantKV kernels (`tq_kv_append_*`, `tq_kv_attend_*`)

kernel void tq_kv_append_4bit(
    device const float *keys [[buffer(0)]],
    device const float *values [[buffer(1)]],
    device uchar *kCodes [[buffer(2)]],
    device half *kScales [[buffer(3)]],
    device uchar *vCodes [[buffer(4)]],
    device half *vScales [[buffer(5)]],
    device const float *centroids [[buffer(6)]],
    device const float *boundaries [[buffer(7)]],
    constant TQKVParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint head = tg.x, tok = tg.y, D = p.headDim;
    if (head >= p.kvHeads || tok >= p.tokenCount || tid >= D) { return; }

    threadgroup float shared[256];
    threadgroup float reduceBuf[8];
    threadgroup float tgCents[16];
    threadgroup float tgBounds[15];
    threadgroup uchar tgCode[256];
    if (tid < 16u) { tgCents[tid] = centroids[tid]; }
    if (tid < 15u) { tgBounds[tid] = boundaries[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = (p.slotStart + tok) % p.capacity;
    const uint inIdx = (tok * p.kvHeads + head) * D + tid;
    const uint scaleIdx = head * p.capacity + slot;
    const uint packedBase = (head * p.capacity + slot) * (D >> 1);
    const float sgn = tq_rademacher(tid);

    const float kRaw = keys[inIdx];
    const float kNorm = sqrt(tq_tg_sum(kRaw * kRaw, tid, D, reduceBuf));
    float kRot = (kNorm > 1e-12f) ? tq_wht((kRaw / kNorm) * sgn, tid, D, shared) : 0.0f;
    uint kCode = (kNorm > 1e-12f) ? tq_encode_4bit(kRot, tgBounds) : 0u;
    float kAlign = tq_tg_sum(kRot * tgCents[kCode], tid, D, reduceBuf);
    tgCode[tid] = uchar(kCode);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 1u) == 0u) {
        kCodes[packedBase + (tid >> 1)] = (tgCode[tid] & 0x0Fu) | ((tgCode[tid + 1u] & 0x0Fu) << 4u);
    }
    if (tid == 0u) { kScales[scaleIdx] = half((kNorm > 1e-12f) ? (kNorm / max(kAlign, 1e-6f)) : 0.0f); }

    const float vRaw = values[inIdx];
    const float vNorm = sqrt(tq_tg_sum(vRaw * vRaw, tid, D, reduceBuf));
    float vRot = (vNorm > 1e-12f) ? tq_wht((vRaw / vNorm) * sgn, tid, D, shared) : 0.0f;
    uint vCode = (vNorm > 1e-12f) ? tq_encode_4bit(vRot, tgBounds) : 0u;
    float vAlign = tq_tg_sum(vRot * tgCents[vCode], tid, D, reduceBuf);
    tgCode[tid] = uchar(vCode);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 1u) == 0u) {
        vCodes[packedBase + (tid >> 1)] = (tgCode[tid] & 0x0Fu) | ((tgCode[tid + 1u] & 0x0Fu) << 4u);
    }
    if (tid == 0u) { vScales[scaleIdx] = half((vNorm > 1e-12f) ? (vNorm / max(vAlign, 1e-6f)) : 0.0f); }
}

kernel void tq_kv_append_2bit(
    device const float *keys [[buffer(0)]],
    device const float *values [[buffer(1)]],
    device uchar *kCodes [[buffer(2)]],
    device half *kScales [[buffer(3)]],
    device uchar *vCodes [[buffer(4)]],
    device half *vScales [[buffer(5)]],
    device const float *centroids [[buffer(6)]],
    device const float *boundaries [[buffer(7)]],
    constant TQKVParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint head = tg.x, tok = tg.y, D = p.headDim;
    if (head >= p.kvHeads || tok >= p.tokenCount || tid >= D) { return; }

    threadgroup float shared[256];
    threadgroup float reduceBuf[8];
    threadgroup float tgCents[4];
    threadgroup float tgBounds[3];
    threadgroup uchar tgCode[256];
    if (tid < 4u) { tgCents[tid] = centroids[tid]; }
    if (tid < 3u) { tgBounds[tid] = boundaries[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot = (p.slotStart + tok) % p.capacity;
    const uint inIdx = (tok * p.kvHeads + head) * D + tid;
    const uint scaleIdx = head * p.capacity + slot;
    const uint packedBase = (head * p.capacity + slot) * (D >> 2);
    const float sgn = tq_rademacher(tid);

    const float kRaw = keys[inIdx];
    const float kNorm = sqrt(tq_tg_sum(kRaw * kRaw, tid, D, reduceBuf));
    float kRot = (kNorm > 1e-12f) ? tq_wht((kRaw / kNorm) * sgn, tid, D, shared) : 0.0f;
    uint kCode = (kNorm > 1e-12f) ? tq_encode_2bit(kRot, tgBounds) : 0u;
    float kAlign = tq_tg_sum(kRot * tgCents[kCode], tid, D, reduceBuf);
    tgCode[tid] = uchar(kCode);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 3u) == 0u) {
        kCodes[packedBase + (tid >> 2)] =
            (tgCode[tid] & 3u) | ((tgCode[tid + 1u] & 3u) << 2u)
            | ((tgCode[tid + 2u] & 3u) << 4u) | ((tgCode[tid + 3u] & 3u) << 6u);
    }
    if (tid == 0u) { kScales[scaleIdx] = half((kNorm > 1e-12f) ? (kNorm / max(kAlign, 1e-6f)) : 0.0f); }

    const float vRaw = values[inIdx];
    const float vNorm = sqrt(tq_tg_sum(vRaw * vRaw, tid, D, reduceBuf));
    float vRot = (vNorm > 1e-12f) ? tq_wht((vRaw / vNorm) * sgn, tid, D, shared) : 0.0f;
    uint vCode = (vNorm > 1e-12f) ? tq_encode_2bit(vRot, tgBounds) : 0u;
    float vAlign = tq_tg_sum(vRot * tgCents[vCode], tid, D, reduceBuf);
    tgCode[tid] = uchar(vCode);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 3u) == 0u) {
        vCodes[packedBase + (tid >> 2)] =
            (tgCode[tid] & 3u) | ((tgCode[tid + 1u] & 3u) << 2u)
            | ((tgCode[tid + 2u] & 3u) << 4u) | ((tgCode[tid + 3u] & 3u) << 6u);
    }
    if (tid == 0u) { vScales[scaleIdx] = half((vNorm > 1e-12f) ? (vNorm / max(vAlign, 1e-6f)) : 0.0f); }
}

kernel void tq_kv_attend_4bit(
    device const float *queries [[buffer(0)]],
    device const uchar *kCodes [[buffer(1)]],
    device const half *kScales [[buffer(2)]],
    device const uchar *vCodes [[buffer(3)]],
    device const half *vScales [[buffer(4)]],
    constant float *centroids [[buffer(5)]],
    device float *output [[buffer(6)]],
    constant TQKVParams &p [[buffer(7)]],
    uint qHead [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint D = p.headDim;
    if (qHead >= p.queryHeads || tid >= 128u) { return; }
    const uint sg = tid >> 5, lane = tid & 31u;
    const uint kvHead = qHead / max(p.queryHeads / p.kvHeads, 1u);
    const uint strideBytes = D >> 1;
    device const uchar *kBase = kCodes + kvHead * p.capacity * strideBytes;
    device const uchar *vBase = vCodes + kvHead * p.capacity * strideBytes;
    device const half *ksBase = kScales + kvHead * p.capacity;
    device const half *vsBase = vScales + kvHead * p.capacity;

    threadgroup float tgM[4], tgL[4], tgV[4 * 256], tgCents[16];
    if (tid < 16u) { tgCents[tid] = centroids[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (D == 128u) {
        const float4 sgn = float4(
            tq_rademacher(lane), tq_rademacher(lane + 32u),
            tq_rademacher(lane + 64u), tq_rademacher(lane + 96u));
        device const float *qPtr = queries + qHead * 128u;
        const float4 qR = tq_wht_128(
            float4(qPtr[lane], qPtr[lane + 32u], qPtr[lane + 64u], qPtr[lane + 96u]) * sgn, lane);
        const uint b0 = lane >> 1, shift = (lane & 1u) << 2;
        float m = -INFINITY, l = 0.0f;
        float4 vAcc = float4(0.0f);
        for (uint t = sg; t < p.seqLen; t += 4u) {
            device const uchar *kr = kBase + t * 64u;
            const float4 kh = float4(
                tgCents[(kr[b0] >> shift) & 15u], tgCents[(kr[b0 + 16u] >> shift) & 15u],
                tgCents[(kr[b0 + 32u] >> shift) & 15u], tgCents[(kr[b0 + 48u] >> shift) & 15u]);
            const float score = simd_sum(dot(qR, kh)) * float(ksBase[t]) * p.attnScale;
            const float mNew = max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);
            const float beta = exp(score - mNew);
            l = fma(l, alpha, beta); m = mNew;
            const float bv = beta * float(vsBase[t]);
            device const uchar *vr = vBase + t * 64u;
            const float4 vh = float4(
                tgCents[(vr[b0] >> shift) & 15u], tgCents[(vr[b0 + 16u] >> shift) & 15u],
                tgCents[(vr[b0 + 32u] >> shift) & 15u], tgCents[(vr[b0 + 48u] >> shift) & 15u]);
            vAcc = fma(vAcc, float4(alpha), vh * bv);
        }
        if (lane == 0u) { tgM[sg] = m; tgL[sg] = l; }
        tgV[sg * 128u + lane] = vAcc.x; tgV[sg * 128u + lane + 32u] = vAcc.y;
        tgV[sg * 128u + lane + 64u] = vAcc.z; tgV[sg * 128u + lane + 96u] = vAcc.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float mTot = max(max(tgM[0], tgM[1]), max(tgM[2], tgM[3]));
            float lTot = 0.0f; float4 merged = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {
                if (tgL[s] > 0.0f) {
                    float w = exp(tgM[s] - mTot); lTot += tgL[s] * w;
                    merged += float4(
                        tgV[s * 128u + lane], tgV[s * 128u + lane + 32u],
                        tgV[s * 128u + lane + 64u], tgV[s * 128u + lane + 96u]) * w;
                }
            }
            float4 out4 = tq_wht_128(merged * ((lTot > 0.0f) ? (1.0f / lTot) : 0.0f), lane) * sgn;
            device float *oPtr = output + qHead * 128u;
            oPtr[lane] = out4.x; oPtr[lane + 32u] = out4.y;
            oPtr[lane + 64u] = out4.z; oPtr[lane + 96u] = out4.w;
        }
        return;
    }

    const uint E = D >> 5, shift = (lane & 1u) << 2;
    float qR[8], vAcc[8], sgn[8];
    for (uint e = 0u; e < E; ++e) {
        const uint idx = lane + (e << 5);
        sgn[e] = tq_rademacher(idx); qR[e] = queries[qHead * D + idx] * sgn[e]; vAcc[e] = 0.0f;
    }
    tq_wht_simd32(qR, lane, E, D);
    float m = -INFINITY, l = 0.0f;
    for (uint t = sg; t < p.seqLen; t += 4u) {
        device const uchar *kr = kBase + t * strideBytes;
        float partial = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint idx = lane + (e << 5);
            partial = fma(qR[e], tgCents[(kr[idx >> 1] >> shift) & 15u], partial);
        }
        const float score = simd_sum(partial) * float(ksBase[t]) * p.attnScale;
        const float mNew = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);
        const float beta = exp(score - mNew);
        l = fma(l, alpha, beta); m = mNew;
        const float bv = beta * float(vsBase[t]);
        device const uchar *vr = vBase + t * strideBytes;
        for (uint e = 0u; e < E; ++e) {
            const uint idx = lane + (e << 5);
            vAcc[e] = fma(vAcc[e], alpha, bv * tgCents[(vr[idx >> 1] >> shift) & 15u]);
        }
    }
    if (lane == 0u) { tgM[sg] = m; tgL[sg] = l; }
    for (uint e = 0u; e < E; ++e) { tgV[sg * D + lane + (e << 5)] = vAcc[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float mTot = max(max(tgM[0], tgM[1]), max(tgM[2], tgM[3]));
        float lTot = 0.0f; float merged[8];
        for (uint e = 0u; e < E; ++e) { merged[e] = 0.0f; }
        for (uint s = 0u; s < 4u; ++s) {
            if (tgL[s] > 0.0f) {
                float w = exp(tgM[s] - mTot); lTot += tgL[s] * w;
                for (uint e = 0u; e < E; ++e) { merged[e] += tgV[s * D + lane + (e << 5)] * w; }
            }
        }
        const float invL = (lTot > 0.0f) ? (1.0f / lTot) : 0.0f;
        for (uint e = 0u; e < E; ++e) { merged[e] *= invL; }
        tq_wht_simd32(merged, lane, E, D);
        for (uint e = 0u; e < E; ++e) { output[qHead * D + lane + (e << 5)] = merged[e] * sgn[e]; }
    }
}

kernel void tq_kv_attend_2bit(
    device const float *queries [[buffer(0)]],
    device const uchar *kCodes [[buffer(1)]],
    device const half *kScales [[buffer(2)]],
    device const uchar *vCodes [[buffer(3)]],
    device const half *vScales [[buffer(4)]],
    constant float *centroids [[buffer(5)]],
    device float *output [[buffer(6)]],
    constant TQKVParams &p [[buffer(7)]],
    uint qHead [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint D = p.headDim;
    if (qHead >= p.queryHeads || tid >= 128u) { return; }
    const uint sg = tid >> 5, lane = tid & 31u;
    const uint kvHead = qHead / max(p.queryHeads / p.kvHeads, 1u);
    const uint strideBytes = D >> 2;
    device const uchar *kBase = kCodes + kvHead * p.capacity * strideBytes;
    device const uchar *vBase = vCodes + kvHead * p.capacity * strideBytes;
    device const half *ksBase = kScales + kvHead * p.capacity;
    device const half *vsBase = vScales + kvHead * p.capacity;

    threadgroup float tgM[4], tgL[4], tgV[4 * 256], tgCents[4];
    if (tid < 4u) { tgCents[tid] = centroids[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (D == 128u) {
        const float4 sgn = float4(
            tq_rademacher(lane), tq_rademacher(lane + 32u),
            tq_rademacher(lane + 64u), tq_rademacher(lane + 96u));
        device const float *qPtr = queries + qHead * 128u;
        const float4 qR = tq_wht_128(
            float4(qPtr[lane], qPtr[lane + 32u], qPtr[lane + 64u], qPtr[lane + 96u]) * sgn, lane);
        const uint b0 = lane >> 2, shift = (lane & 3u) << 1;
        float m = -INFINITY, l = 0.0f;
        float4 vAcc = float4(0.0f);
        for (uint t = sg; t < p.seqLen; t += 4u) {
            device const uchar *kr = kBase + t * 32u;
            const float4 kh = float4(
                tgCents[(kr[b0] >> shift) & 3u], tgCents[(kr[b0 + 8u] >> shift) & 3u],
                tgCents[(kr[b0 + 16u] >> shift) & 3u], tgCents[(kr[b0 + 24u] >> shift) & 3u]);
            const float score = simd_sum(dot(qR, kh)) * float(ksBase[t]) * p.attnScale;
            const float mNew = max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);
            const float beta = exp(score - mNew);
            l = fma(l, alpha, beta); m = mNew;
            const float bv = beta * float(vsBase[t]);
            device const uchar *vr = vBase + t * 32u;
            const float4 vh = float4(
                tgCents[(vr[b0] >> shift) & 3u], tgCents[(vr[b0 + 8u] >> shift) & 3u],
                tgCents[(vr[b0 + 16u] >> shift) & 3u], tgCents[(vr[b0 + 24u] >> shift) & 3u]);
            vAcc = fma(vAcc, float4(alpha), vh * bv);
        }
        if (lane == 0u) { tgM[sg] = m; tgL[sg] = l; }
        tgV[sg * 128u + lane] = vAcc.x; tgV[sg * 128u + lane + 32u] = vAcc.y;
        tgV[sg * 128u + lane + 64u] = vAcc.z; tgV[sg * 128u + lane + 96u] = vAcc.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float mTot = max(max(tgM[0], tgM[1]), max(tgM[2], tgM[3]));
            float lTot = 0.0f; float4 merged = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {
                if (tgL[s] > 0.0f) {
                    float w = exp(tgM[s] - mTot); lTot += tgL[s] * w;
                    merged += float4(
                        tgV[s * 128u + lane], tgV[s * 128u + lane + 32u],
                        tgV[s * 128u + lane + 64u], tgV[s * 128u + lane + 96u]) * w;
                }
            }
            float4 out4 = tq_wht_128(merged * ((lTot > 0.0f) ? (1.0f / lTot) : 0.0f), lane) * sgn;
            device float *oPtr = output + qHead * 128u;
            oPtr[lane] = out4.x; oPtr[lane + 32u] = out4.y;
            oPtr[lane + 64u] = out4.z; oPtr[lane + 96u] = out4.w;
        }
        return;
    }

    const uint E = D >> 5, shift = (lane & 3u) << 1;
    float qR[8], vAcc[8], sgn[8];
    for (uint e = 0u; e < E; ++e) {
        const uint idx = lane + (e << 5);
        sgn[e] = tq_rademacher(idx); qR[e] = queries[qHead * D + idx] * sgn[e]; vAcc[e] = 0.0f;
    }
    tq_wht_simd32(qR, lane, E, D);
    float m = -INFINITY, l = 0.0f;
    for (uint t = sg; t < p.seqLen; t += 4u) {
        device const uchar *kr = kBase + t * strideBytes;
        float partial = 0.0f;
        for (uint e = 0u; e < E; ++e) {
            const uint idx = lane + (e << 5);
            partial = fma(qR[e], tgCents[(kr[idx >> 2] >> shift) & 3u], partial);
        }
        const float score = simd_sum(partial) * float(ksBase[t]) * p.attnScale;
        const float mNew = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);
        const float beta = exp(score - mNew);
        l = fma(l, alpha, beta); m = mNew;
        const float bv = beta * float(vsBase[t]);
        device const uchar *vr = vBase + t * strideBytes;
        for (uint e = 0u; e < E; ++e) {
            const uint idx = lane + (e << 5);
            vAcc[e] = fma(vAcc[e], alpha, bv * tgCents[(vr[idx >> 2] >> shift) & 3u]);
        }
    }
    if (lane == 0u) { tgM[sg] = m; tgL[sg] = l; }
    for (uint e = 0u; e < E; ++e) { tgV[sg * D + lane + (e << 5)] = vAcc[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float mTot = max(max(tgM[0], tgM[1]), max(tgM[2], tgM[3]));
        float lTot = 0.0f; float merged[8];
        for (uint e = 0u; e < E; ++e) { merged[e] = 0.0f; }
        for (uint s = 0u; s < 4u; ++s) {
            if (tgL[s] > 0.0f) {
                float w = exp(tgM[s] - mTot); lTot += tgL[s] * w;
                for (uint e = 0u; e < E; ++e) { merged[e] += tgV[s * D + lane + (e << 5)] * w; }
            }
        }
        const float invL = (lTot > 0.0f) ? (1.0f / lTot) : 0.0f;
        for (uint e = 0u; e < E; ++e) { merged[e] *= invL; }
        tq_wht_simd32(merged, lane, E, D);
        for (uint e = 0u; e < E; ++e) { output[qHead * D + lane + (e << 5)] = merged[e] * sgn[e]; }
    }
}
