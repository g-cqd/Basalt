// TurboQuant + Extended RaBitQ 4-bit / 2-bit KV-cache append and single-query FlashAttention kernels
// (Zandieh et al., ICLR 2026; Gao et al., SIGMOD 2025).
//
// In-register SIMD-group Walsh-Hadamard transform (`simd_shuffle_xor` for stages 1..16 + threadgroup
// shared memory for stages 32..D/2) rotates keys and values into isotropic Beta((D-1)/2, (D-1)/2)
// coordinates. Keys & values are packed at 4 bits (D/2 + 2 B/slot) or 2 bits (D/4 + 2 B/slot) with
// one FP16 RaBitQ length-renormalization scalar `||x|| / <u, x_hat>` per head-slot.
// During decode attention, `q` is rotated ONCE, all `seqLen` scores & value accumulations run
// directly in rotated space, and a SINGLE inverse WHT transforms the final weighted sum back!
#include <metal_stdlib>
using namespace metal;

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

// Normalized in-place Walsh-Hadamard transform across `headDim` threads (`headDim` in {64, 128, 256}).
inline float tq_wht(float val, uint tid, uint headDim, threadgroup float *shared) {
    // Stages 1, 2, 4, 8, 16 purely in registers via simd_shuffle_xor (zero barriers!).
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float partner = simd_shuffle_xor(val, s);
        val = ((tid & s) == 0u) ? (val + partner) : (partner - val);
    }
    // Stages >= 32 via threadgroup shared memory (1..3 barriers for D = 64/128/256).
    for (uint s = 32u; s < headDim; s <<= 1u) {
        shared[tid] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float partner = shared[tid ^ s];
        val = ((tid & s) == 0u) ? (val + partner) : (partner - val);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return val * rsqrt(float(headDim));
}

inline float tq_tg_sum(float val, uint tid, uint headDim, threadgroup float *reduceBuf) {
    float sg = simd_sum(val);
    if ((tid & 31u) == 0u) {
        reduceBuf[tid >> 5] = sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint groups = headDim >> 5;
    float total = 0.0f;
    for (uint g = 0u; g < groups; ++g) {
        total += reduceBuf[g];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline uint tq_encode_4bit(float x, threadgroup const float *bounds) {
    uint code = 0u;
    #pragma unroll
    for (uint b = 0u; b < 15u; ++b) {
        code += (x > bounds[b]) ? 1u : 0u;
    }
    return code;
}

inline uint tq_encode_2bit(float x, threadgroup const float *bounds) {
    uint code = 0u;
    code += (x > bounds[0]) ? 1u : 0u;
    code += (x > bounds[1]) ? 1u : 0u;
    code += (x > bounds[2]) ? 1u : 0u;
    return code;
}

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
    const uint head = tg.x;
    const uint tok = tg.y;
    const uint D = p.headDim;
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

    // 1. Key: normalize -> sign flip -> WHT -> 4-bit Beta Lloyd-Max -> RaBitQ length renorm.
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
    if (tid == 0u) {
        kScales[scaleIdx] = half((kNorm > 1e-12f) ? (kNorm / max(kAlign, 1e-6f)) : 0.0f);
    }

    // 2. Value: same orthogonal transform -> 4-bit Beta Lloyd-Max -> norm scale for reconstruction.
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
    if (tid == 0u) {
        vScales[scaleIdx] = half((vNorm > 1e-12f) ? (vNorm / max(vAlign, 1e-6f)) : 0.0f);
    }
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
    const uint head = tg.x;
    const uint tok = tg.y;
    const uint D = p.headDim;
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
    if (tid == 0u) {
        kScales[scaleIdx] = half((kNorm > 1e-12f) ? (kNorm / max(kAlign, 1e-6f)) : 0.0f);
    }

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
    if (tid == 0u) {
        vScales[scaleIdx] = half((vNorm > 1e-12f) ? (vNorm / max(vAlign, 1e-6f)) : 0.0f);
    }
}

// Zero-barrier 1-SIMD-group (32-lane) normalized WHT specialized for D=128 (float4 per lane, zero register spills!)
// with general fallback for D=64 / D=256.
inline float4 tq_wht_128(float4 v, uint lane) {
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float4 partner = simd_shuffle_xor(v, s);
        v = ((lane & s) == 0u) ? (v + partner) : (partner - v);
    }
    // Stage 32: (0,1) and (2,3); Stage 64: (0,2) and (1,3) — purely in float4 registers!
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

// 4-SIMD-group (128-thread) split-sequence FlashDecode attention:
// each of the 4 SIMD-groups scans `t = sg, sg+4, ...` with ZERO barriers inside the loop,
// then performs ONE FlashDecode log-sum-exp merge + ONE inverse WHT at the end!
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
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint gqa = max(p.queryHeads / p.kvHeads, 1u);
    const uint kvHead = qHead / gqa;
    const uint strideBytes = D >> 1;
    device const uchar *kBase = kCodes + kvHead * p.capacity * strideBytes;
    device const uchar *vBase = vCodes + kvHead * p.capacity * strideBytes;
    device const half *ksBase = kScales + kvHead * p.capacity;
    device const half *vsBase = vScales + kvHead * p.capacity;

    threadgroup float tgM[4];
    threadgroup float tgL[4];
    threadgroup float tgV[4 * 256];
    threadgroup float tgCents[16];
    if (tid < 16u) { tgCents[tid] = centroids[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (D == 128u) {
        const float4 sgn = float4(
            tq_rademacher(lane), tq_rademacher(lane + 32u),
            tq_rademacher(lane + 64u), tq_rademacher(lane + 96u));
        device const float *qPtr = queries + qHead * 128u;
        const float4 qR = tq_wht_128(
            float4(qPtr[lane], qPtr[lane + 32u], qPtr[lane + 64u], qPtr[lane + 96u]) * sgn, lane);
        const uint b0 = lane >> 1;
        const uint shift = (lane & 1u) << 2;
        float m = -INFINITY, l = 0.0f;
        float4 vAcc = float4(0.0f);

        for (uint t = sg; t < p.seqLen; t += 4u) {
            device const uchar *kr = kBase + t * 64u;
            const float4 kh = float4(
                tgCents[(kr[b0] >> shift) & 15u],
                tgCents[(kr[b0 + 16u] >> shift) & 15u],
                tgCents[(kr[b0 + 32u] >> shift) & 15u],
                tgCents[(kr[b0 + 48u] >> shift) & 15u]);
            const float score = simd_sum(dot(qR, kh)) * float(ksBase[t]) * p.attnScale;
            const float mNew = max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);
            const float beta = exp(score - mNew);
            l = fma(l, alpha, beta);
            m = mNew;
            const float bv = beta * float(vsBase[t]);
            device const uchar *vr = vBase + t * 64u;
            const float4 vh = float4(
                tgCents[(vr[b0] >> shift) & 15u],
                tgCents[(vr[b0 + 16u] >> shift) & 15u],
                tgCents[(vr[b0 + 32u] >> shift) & 15u],
                tgCents[(vr[b0 + 48u] >> shift) & 15u]);
            vAcc = fma(vAcc, float4(alpha), vh * bv);
        }
        if (lane == 0u) { tgM[sg] = m; tgL[sg] = l; }
        tgV[sg * 128u + lane] = vAcc.x;
        tgV[sg * 128u + lane + 32u] = vAcc.y;
        tgV[sg * 128u + lane + 64u] = vAcc.z;
        tgV[sg * 128u + lane + 96u] = vAcc.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float mTot = max(max(tgM[0], tgM[1]), max(tgM[2], tgM[3]));
            float lTot = 0.0f;
            float4 merged = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {
                if (tgL[s] > 0.0f) {
                    float w = exp(tgM[s] - mTot);
                    lTot += tgL[s] * w;
                    merged += float4(
                        tgV[s * 128u + lane], tgV[s * 128u + lane + 32u],
                        tgV[s * 128u + lane + 64u], tgV[s * 128u + lane + 96u]) * w;
                }
            }
            float4 out4 = tq_wht_128(merged * ((lTot > 0.0f) ? (1.0f / lTot) : 0.0f), lane) * sgn;
            device float *oPtr = output + qHead * 128u;
            oPtr[lane] = out4.x;
            oPtr[lane + 32u] = out4.y;
            oPtr[lane + 64u] = out4.z;
            oPtr[lane + 96u] = out4.w;
        }
        return;
    }

    // Generic path for D = 64 or D = 256.
    const uint E = D >> 5;
    float qR[8], vAcc[8], sgn[8];
    const uint shift = (lane & 1u) << 2;
    for (uint e = 0u; e < E; ++e) {
        const uint idx = lane + (e << 5);
        sgn[e] = tq_rademacher(idx);
        qR[e] = queries[qHead * D + idx] * sgn[e];
        vAcc[e] = 0.0f;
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
        l = fma(l, alpha, beta);
        m = mNew;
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
        float lTot = 0.0f;
        float merged[8];
        for (uint e = 0u; e < E; ++e) { merged[e] = 0.0f; }
        for (uint s = 0u; s < 4u; ++s) {
            if (tgL[s] > 0.0f) {
                float w = exp(tgM[s] - mTot);
                lTot += tgL[s] * w;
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
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const uint gqa = max(p.queryHeads / p.kvHeads, 1u);
    const uint kvHead = qHead / gqa;
    const uint strideBytes = D >> 2;
    device const uchar *kBase = kCodes + kvHead * p.capacity * strideBytes;
    device const uchar *vBase = vCodes + kvHead * p.capacity * strideBytes;
    device const half *ksBase = kScales + kvHead * p.capacity;
    device const half *vsBase = vScales + kvHead * p.capacity;

    threadgroup float tgM[4];
    threadgroup float tgL[4];
    threadgroup float tgV[4 * 256];
    threadgroup float tgCents[4];
    if (tid < 4u) { tgCents[tid] = centroids[tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (D == 128u) {
        const float4 sgn = float4(
            tq_rademacher(lane), tq_rademacher(lane + 32u),
            tq_rademacher(lane + 64u), tq_rademacher(lane + 96u));
        device const float *qPtr = queries + qHead * 128u;
        const float4 qR = tq_wht_128(
            float4(qPtr[lane], qPtr[lane + 32u], qPtr[lane + 64u], qPtr[lane + 96u]) * sgn, lane);
        const uint b0 = lane >> 2;
        const uint shift = (lane & 3u) << 1;
        float m = -INFINITY, l = 0.0f;
        float4 vAcc = float4(0.0f);

        for (uint t = sg; t < p.seqLen; t += 4u) {
            device const uchar *kr = kBase + t * 32u;
            const float4 kh = float4(
                tgCents[(kr[b0] >> shift) & 3u],
                tgCents[(kr[b0 + 8u] >> shift) & 3u],
                tgCents[(kr[b0 + 16u] >> shift) & 3u],
                tgCents[(kr[b0 + 24u] >> shift) & 3u]);
            const float score = simd_sum(dot(qR, kh)) * float(ksBase[t]) * p.attnScale;
            const float mNew = max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - mNew);
            const float beta = exp(score - mNew);
            l = fma(l, alpha, beta);
            m = mNew;
            const float bv = beta * float(vsBase[t]);
            device const uchar *vr = vBase + t * 32u;
            const float4 vh = float4(
                tgCents[(vr[b0] >> shift) & 3u],
                tgCents[(vr[b0 + 8u] >> shift) & 3u],
                tgCents[(vr[b0 + 16u] >> shift) & 3u],
                tgCents[(vr[b0 + 24u] >> shift) & 3u]);
            vAcc = fma(vAcc, float4(alpha), vh * bv);
        }
        if (lane == 0u) { tgM[sg] = m; tgL[sg] = l; }
        tgV[sg * 128u + lane] = vAcc.x;
        tgV[sg * 128u + lane + 32u] = vAcc.y;
        tgV[sg * 128u + lane + 64u] = vAcc.z;
        tgV[sg * 128u + lane + 96u] = vAcc.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float mTot = max(max(tgM[0], tgM[1]), max(tgM[2], tgM[3]));
            float lTot = 0.0f;
            float4 merged = float4(0.0f);
            for (uint s = 0u; s < 4u; ++s) {
                if (tgL[s] > 0.0f) {
                    float w = exp(tgM[s] - mTot);
                    lTot += tgL[s] * w;
                    merged += float4(
                        tgV[s * 128u + lane], tgV[s * 128u + lane + 32u],
                        tgV[s * 128u + lane + 64u], tgV[s * 128u + lane + 96u]) * w;
                }
            }
            float4 out4 = tq_wht_128(merged * ((lTot > 0.0f) ? (1.0f / lTot) : 0.0f), lane) * sgn;
            device float *oPtr = output + qHead * 128u;
            oPtr[lane] = out4.x;
            oPtr[lane + 32u] = out4.y;
            oPtr[lane + 64u] = out4.z;
            oPtr[lane + 96u] = out4.w;
        }
        return;
    }

    const uint E = D >> 5;
    float qR[8], vAcc[8], sgn[8];
    const uint shift = (lane & 3u) << 1;
    for (uint e = 0u; e < E; ++e) {
        const uint idx = lane + (e << 5);
        sgn[e] = tq_rademacher(idx);
        qR[e] = queries[qHead * D + idx] * sgn[e];
        vAcc[e] = 0.0f;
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
        l = fma(l, alpha, beta);
        m = mNew;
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
        float lTot = 0.0f;
        float merged[8];
        for (uint e = 0u; e < E; ++e) { merged[e] = 0.0f; }
        for (uint s = 0u; s < 4u; ++s) {
            if (tgL[s] > 0.0f) {
                float w = exp(tgM[s] - mTot);
                lTot += tgL[s] * w;
                for (uint e = 0u; e < E; ++e) { merged[e] += tgV[s * D + lane + (e << 5)] * w; }
            }
        }
        const float invL = (lTot > 0.0f) ? (1.0f / lTot) : 0.0f;
        for (uint e = 0u; e < E; ++e) { merged[e] *= invL; }
        tq_wht_simd32(merged, lane, E, D);
        for (uint e = 0u; e < E; ++e) { output[qHead * D + lane + (e << 5)] = merged[e] * sgn[e]; }
    }
}
