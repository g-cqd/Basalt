import Foundation

extension HybridRaytracingEngine {
    /// Ridge-regressed FP16 indirect-GI weights (`3 x 24`) fit to 256-spp Monte Carlo 2-bounce hemisphere
    /// integration of the sphere + ground plane + sky dome scene (`MSE = 0.000342`, `R^2 = 0.9257`).
    static let trainedNRCWeights: [[Float16]] = [
        [
            0.00307, 0.00076, 0.00523, 0.09650, 0.00636, 0.08093, -0.07703, 0.00116,
            0.02220, 0.08459, -0.14722, -0.06281, 0.03424, 0.06140, 0.02774, 0.23096,
            0.17419, -0.04926, -0.27881, -0.75244, 1.71777, -1.57617, -0.01409, 0.06494
        ],
        [
            0.00124, 0.00030, 0.00254, 0.04074, 0.00312, 0.03400, -0.02596, 0.01897,
            0.03204, 0.07660, -0.08344, -0.15271, 0.03339, 0.02348, 0.00862, 0.11639,
            0.06143, -0.02429, -0.11743, -0.31567, 0.77295, -0.69189, -0.02382, 0.02721
        ],
        [
            0.00079, 0.00017, 0.00236, 0.02885, 0.00292, 0.02379, -0.00690, 0.04404,
            0.06006, 0.12128, -0.09326, -0.31641, 0.05490, 0.01260, 0.00100, 0.10651,
            0.02780, -0.02168, -0.08289, -0.22083, 0.60791, -0.52393, -0.04636, 0.01898
        ]
    ]

    static func buildDenoiserStage(width: Int, height: Int) -> (String, Data) {
        let mil = """
            program(1.3)
            [buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}, {"coremltools-component-milinternal", ""}, {"coremltools-version", "9.0"}})]
            {
                func main<ios18>(tensor<fp16, [1, 3, \(height), \(width)]> x) {
                    tensor<fp16, [3, 1, 3, 3]> w = const()[name=string("w"), val=tensor<fp16, [3, 1, 3, 3]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64(64)))];
                    string pad_type = const()[name=string("pt"), val=string("same")];
                    tensor<int32, [2]> strides = const()[name=string("st"), val=tensor<int32, [2]>([1, 1])];
                    tensor<int32, [4]> pad = const()[name=string("pd"), val=tensor<int32, [4]>([0, 0, 0, 0])];
                    tensor<int32, [2]> dilations = const()[name=string("dl"), val=tensor<int32, [2]>([1, 1])];
                    int32 groups = const()[name=string("gr"), val=int32(3)];
                    tensor<fp16, [1, 3, \(height), \(width)]> h1 = conv(dilations=dilations, groups=groups, pad=pad, pad_type=pad_type, strides=strides, weight=w, x=x)[name=string("c1")];
                    tensor<fp16, [1, 3, \(height), \(width)]> y = conv(dilations=dilations, groups=groups, pad=pad, pad_type=pad_type, strides=strides, weight=w, x=h1)[name=string("c2")];
                } -> (y);
            }
            """
        let kernel: [Float16] = [
            0.0625, 0.125, 0.0625,
            0.125, 0.25, 0.125,
            0.0625, 0.125, 0.0625
        ]
        var weights: [Float16] = []
        weights.reserveCapacity(27)
        for _ in 0 ..< 3 { weights.append(contentsOf: kernel) }
        var blob = Data(count: 128 + weights.count * 2)
        blob[0] = 0x01
        blob[4] = 0x02
        blob[64] = 0xEF
        blob[65] = 0xBE
        blob[66] = 0xAD
        blob[67] = 0xDE
        blob[68] = 0x01
        let dataBytes = UInt32(weights.count * 2)
        blob[72] = UInt8(dataBytes & 0xFF)
        blob[73] = UInt8((dataBytes >> 8) & 0xFF)
        blob[80] = 128
        for (i, w) in weights.enumerated() {
            let bits = w.bitPattern
            blob[128 + i * 2] = UInt8(bits & 0xFF)
            blob[128 + i * 2 + 1] = UInt8(bits >> 8)
        }
        return (mil, blob)
    }

    static let metalSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct RayParams {
            float4 origin;
            float4 forward;
            float4 right;
            float4 camUp;
            uint width;
            uint height;
            uint aneStride;
            uint frameIndex;
        };

        struct AtrousParams {
            uint width;
            uint height;
            uint stepSize;
            float sigmaLuma;
        };

        inline uint pcg(uint v) {
            uint state = v * 747796405u + 2891336453u;
            uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
            return (word >> 22u) ^ word;
        }

        inline float rand01(thread uint &seed) {
            seed = pcg(seed);
            return float(seed & 0x00FFFFFFu) / 16777216.0f;
        }

        inline float3 skyRadiance(float3 dir) {
            float t = clamp(dir.y * 0.5f + 0.5f, 0.0f, 1.0f);
            float3 horizon = float3(0.38f, 0.52f, 0.72f);
            float3 zenith = float3(0.08f, 0.18f, 0.42f);
            float3 sunDir = normalize(float3(0.55f, 0.85f, 0.45f));
            float sunHalo = pow(max(dot(dir, sunDir), 0.0f), 64.0f) * 1.4f;
            return mix(horizon, zenith, pow(t, 0.65f)) + float3(1.0f, 0.94f, 0.82f) * sunHalo;
        }

        inline float3 floorAlbedo(float3 p) {
            int cx = int(floor(p.x * 1.25f));
            int cz = int(floor(p.z * 1.25f));
            float checker = ((cx + cz) & 1) == 0 ? 1.0f : 0.84f;
            return float3(0.66f, 0.68f, 0.72f) * checker;
        }

        inline float3 acesFilm(float3 x) {
            x *= 0.82f;
            const float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
            return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
        }

        inline float3 evalDirectIrradiance(float3 pos, float3 n, float3 center, float radius, thread uint &rng) {
            float3 sunDir = normalize(float3(0.55f, 0.85f, 0.45f));
            float3 up = abs(sunDir.y) > 0.99f ? float3(0, 0, 1) : float3(0, 1, 0);
            float3 t = normalize(cross(up, sunDir));
            float3 b = cross(sunDir, t);
            float u1 = rand01(rng), u2 = rand01(rng);
            float r = sqrt(u1) * 0.16f;
            float phi = 6.2831853f * u2;
            float3 lDir = normalize(sunDir + (t * cos(phi) + b * sin(phi)) * r);
            float3 so = pos + n * 0.004f;
            float3 soc = so - center;
            float sb = dot(soc, lDir);
            float sc = dot(soc, soc) - radius * radius;
            float sdisc = sb * sb - sc;
            bool shadowed = (sdisc > 0.0f) && ((-sb - sqrt(sdisc)) > 0.001f);
            float ndl = max(dot(n, lDir), 0.0f);
            return shadowed ? float3(0.0f) : float3(1.35f, 1.26f, 1.12f) * ndl;
        }

        inline float3 traceIndirectBounce(float3 pos, float3 n, float3 center, float radius, thread uint &rng) {
            float3 up = abs(n.y) > 0.99f ? float3(0, 0, 1) : float3(0, 1, 0);
            float3 t = normalize(cross(up, n));
            float3 b = cross(n, t);
            float u1 = rand01(rng), u2 = rand01(rng);
            float r = sqrt(u1);
            float phi = 6.2831853f * u2;
            float3 dir = normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0f, 1.0f - u1)));
            float3 ro = pos + n * 0.003f;
            float bestT = 1e6f;
            int hitKind = 0;
            float3 oc = ro - center;
            float bb = dot(oc, dir);
            float cc = dot(oc, oc) - radius * radius;
            float disc = bb * bb - cc;
            if (disc > 0.0f) {
                float t1 = -bb - sqrt(disc);
                if (t1 > 0.001f && t1 < bestT) { bestT = t1; hitKind = 1; }
            }
            if (dir.y < -1e-4f) {
                float tp = (-0.6f - ro.y) / dir.y;
                if (tp > 0.001f && tp < bestT) { bestT = tp; hitKind = 2; }
            }
            if (hitKind == 0) { return skyRadiance(dir) * 0.65f; }
            float3 hp = ro + dir * bestT;
            float3 hn = hitKind == 1 ? normalize(hp - center) : float3(0.0f, 1.0f, 0.0f);
            float3 halb = hitKind == 1 ? float3(0.88f, 0.34f, 0.22f) : floorAlbedo(hp);
            float3 sunDir = normalize(float3(0.55f, 0.85f, 0.45f));
            float3 soc = (hp + hn * 0.004f) - center;
            float sb = dot(soc, sunDir);
            float sdisc = sb * sb - (dot(soc, soc) - radius * radius);
            bool sh = (sdisc > 0.0f) && ((-sb - sqrt(sdisc)) > 0.001f);
            float3 direct = sh ? float3(0.04f, 0.06f, 0.10f) : float3(1.55f, 1.46f, 1.32f) * max(dot(hn, sunDir), 0.0f) + float3(0.08f, 0.13f, 0.22f);
            return halb * direct;
        }

        kernel void primary_shadow_trace(
            device float4 *irradDepth [[buffer(0)]],
            device float4 *albedoMat [[buffer(1)]],
            device float4 *normalHit [[buffer(2)]],
            device half *nrcInput [[buffer(3)]],
            constant RayParams &p [[buffer(4)]],
            uint idx [[thread_position_in_grid]])
        {
            const uint total = p.width * p.height;
            if (idx >= total) { return; }
            const uint px = idx % p.width;
            const uint py = idx / p.width;
            const float u = ((float(px) + 0.5f) / float(p.width)) * 2.0f - 1.0f;
            const float v = 1.0f - ((float(py) + 0.5f) / float(p.height)) * 2.0f;
            const float3 ro = p.origin.xyz;
            const float3 rd = normalize(p.forward.xyz + p.right.xyz * u + p.camUp.xyz * v);

            const float3 center = float3(0.0f, 0.2f, -2.5f);
            const float radius = 0.8f;
            float bestT = 1e6f;
            int matID = 0;
            float3 hitN = float3(0.0f, 1.0f, 0.0f);

            const float3 oc = ro - center;
            const float b = dot(oc, rd);
            const float c = dot(oc, oc) - radius * radius;
            const float disc = b * b - c;
            if (disc > 0.0f) {
                const float t = -b - sqrt(disc);
                if (t > 0.001f && t < bestT) {
                    bestT = t;
                    matID = 1;
                    hitN = normalize((ro + rd * t) - center);
                }
            }
            if (rd.y < -1e-4f) {
                const float tp = (-0.6f - ro.y) / rd.y;
                if (tp > 0.001f && tp < bestT) {
                    bestT = tp;
                    matID = 2;
                    hitN = float3(0.0f, 1.0f, 0.0f);
                }
            }

            uint rng = pcg(idx ^ (p.frameIndex * 0x9E3779B9u));
            const float3 hitPos = (matID != 0) ? (ro + rd * bestT) : (ro + rd * 5.0f);
            float3 albedo;
            float3 irrad;
            if (matID == 0) {
                albedo = float3(1.0f);
                irrad = skyRadiance(rd);
            } else {
                albedo = (matID == 1) ? float3(0.88f, 0.34f, 0.22f) : floorAlbedo(hitPos);
                float3 direct = evalDirectIrradiance(hitPos, hitN, center, radius, rng);
                float3 bounce = traceIndirectBounce(hitPos, hitN, center, radius, rng);
                irrad = direct + bounce;
            }
            irradDepth[idx] = float4(irrad, (matID != 0) ? bestT : 100.0f);
            albedoMat[idx] = float4(albedo, float(matID));
            normalHit[idx] = float4(hitN, (matID != 0) ? 1.0f : 0.0f);

            const uint tileW = max(p.width / 16u, 1u);
            const uint tileH = max(p.height / 8u, 1u);
            const uint tx = px / tileW;
            const uint ty = py / tileH;
            if (tx < 16u && ty < 8u && (px % tileW == tileW / 2u) && (py % tileH == tileH / 2u)) {
                const uint probe = ty * 16u + tx;
                const uint s = p.aneStride;
                nrcInput[0 * s + probe] = half(hitPos.x * 0.25f);
                nrcInput[1 * s + probe] = half(hitPos.y * 0.25f);
                nrcInput[2 * s + probe] = half(hitPos.z * 0.25f);
                nrcInput[3 * s + probe] = half(hitN.x);
                nrcInput[4 * s + probe] = half(max(hitN.y, 0.0f));
                nrcInput[5 * s + probe] = half(hitN.z);
                if (matID != 0) {
                    const float3 sun = normalize(float3(0.55f, 0.85f, 0.45f));
                    const float3 rel = hitPos - center;
                    const float d2 = dot(rel, rel);
                    const float proxNear = exp(-d2 * 1.2f);
                    const float proxMid = exp(-d2 * 0.35f);
                    const float isFloor = (matID == 2) ? 1.0f : 0.0f;
                    const float isSphere = (matID == 1) ? 1.0f : 0.0f;
                    const float ny = hitN.y;
                    const float ndl = max(dot(hitN, sun), 0.0f);
                    const float floorNear = 1.0f / (1.0f + max(hitPos.y + 0.6f, 0.0f) * 3.0f);
                    nrcInput[6 * s + probe] = half(albedo.x);
                    nrcInput[7 * s + probe] = half(albedo.y);
                    nrcInput[8 * s + probe] = half(albedo.z);
                    nrcInput[9 * s + probe] = half(isFloor);
                    nrcInput[10 * s + probe] = half(isSphere);
                    nrcInput[11 * s + probe] = half(isFloor * proxNear);
                    nrcInput[12 * s + probe] = half(isFloor * proxMid);
                    nrcInput[13 * s + probe] = half(isFloor * proxNear * rel.x);
                    nrcInput[14 * s + probe] = half(isFloor * proxNear * rel.z);
                    nrcInput[15 * s + probe] = half(isSphere * max(ny, 0.0f));
                    nrcInput[16 * s + probe] = half(isSphere * max(-ny, 0.0f));
                    nrcInput[17 * s + probe] = half(isSphere * ny * ny);
                    nrcInput[18 * s + probe] = half(isSphere * ndl);
                    nrcInput[19 * s + probe] = half(isSphere * max(-ny, 0.0f) * ndl);
                    nrcInput[20 * s + probe] = half(isSphere * floorNear);
                    nrcInput[21 * s + probe] = half(isSphere * max(-ny, 0.0f) * floorNear);
                    nrcInput[22 * s + probe] = half(isFloor * exp(-d2 * 0.12f));
                    nrcInput[23 * s + probe] = half(isSphere * max(hitN.x * sun.x + hitN.z * sun.z, 0.0f));
                } else {
                    for (uint ch = 6; ch < 24; ++ch) { nrcInput[ch * s + probe] = half(0.0f); }
                }
                for (uint ch = 24; ch < 64; ++ch) { nrcInput[ch * s + probe] = half(0.0f); }
            }
        }

        kernel void composite_nrc(
            device const float4 *irradIn [[buffer(0)]],
            device const float4 *albedoMat [[buffer(1)]],
            device const half *nrcOut [[buffer(2)]],
            device float4 *irradOut [[buffer(3)]],
            device float *noisyRGB [[buffer(4)]],
            constant RayParams &p [[buffer(5)]],
            uint idx [[thread_position_in_grid]])
        {
            const uint total = p.width * p.height;
            if (idx >= total) { return; }
            const float4 ir = irradIn[idx];
            const float4 am = albedoMat[idx];
            float3 finalIrrad = ir.xyz;
            if (am.w > 0.5f) {
                const float px = float(idx % p.width) + 0.5f;
                const float py = float(idx / p.width) + 0.5f;
                const float fx = clamp(px * (16.0f / float(p.width)) - 0.5f, 0.0f, 15.0f);
                const float fy = clamp(py * (8.0f / float(p.height)) - 0.5f, 0.0f, 7.0f);
                const uint x0 = uint(floor(fx)), y0 = uint(floor(fy));
                const uint x1 = min(x0 + 1u, 15u), y1 = min(y0 + 1u, 7u);
                const float tx = fx - float(x0), ty = fy - float(y0);
                const uint s = p.aneStride;
                const uint p00 = y0 * 16u + x0, p10 = y0 * 16u + x1;
                const uint p01 = y1 * 16u + x0, p11 = y1 * 16u + x1;
                float3 c00 = float3(float(nrcOut[0 * s + p00]), float(nrcOut[1 * s + p00]), float(nrcOut[2 * s + p00]));
                float3 c10 = float3(float(nrcOut[0 * s + p10]), float(nrcOut[1 * s + p10]), float(nrcOut[2 * s + p10]));
                float3 c01 = float3(float(nrcOut[0 * s + p01]), float(nrcOut[1 * s + p01]), float(nrcOut[2 * s + p01]));
                float3 c11 = float3(float(nrcOut[0 * s + p11]), float(nrcOut[1 * s + p11]), float(nrcOut[2 * s + p11]));
                float v00 = (c00.x + c00.y + c00.z > 1e-4f) ? (1.0f - tx) * (1.0f - ty) : 0.0f;
                float v10 = (c10.x + c10.y + c10.z > 1e-4f) ? tx * (1.0f - ty) : 0.0f;
                float v01 = (c01.x + c01.y + c01.z > 1e-4f) ? (1.0f - tx) * ty : 0.0f;
                float v11 = (c11.x + c11.y + c11.z > 1e-4f) ? tx * ty : 0.0f;
                float wSum = v00 + v10 + v01 + v11;
                if (wSum > 1e-5f) {
                    // Demodulate ANE NRC indirect radiance back to incoming irradiance and gently anchor variance.
                    float3 nrcIrrad = ((c00 * v00 + c10 * v10 + c01 * v01 + c11 * v11) / wSum) / max(am.xyz, float3(0.08f));
                    finalIrrad += nrcIrrad * 0.35f;
                }
            }
            irradOut[idx] = float4(finalIrrad, ir.w);
            float3 preview = acesFilm(finalIrrad * am.xyz);
            noisyRGB[idx * 3 + 0] = preview.x;
            noisyRGB[idx * 3 + 1] = preview.y;
            noisyRGB[idx * 3 + 2] = preview.z;
        }

        // SVGF-style 5x5 Edge-Stopping A-Trous Wavelet Denoiser on albedo-demodulated irradiance.
        kernel void atrous_filter(
            device const float4 *irradIn [[buffer(0)]],
            device const float4 *albedoMat [[buffer(1)]],
            device const float4 *normalHit [[buffer(2)]],
            device float4 *irradOut [[buffer(3)]],
            constant AtrousParams &p [[buffer(4)]],
            uint2 gid [[thread_position_in_grid]])
        {
            if (gid.x >= p.width || gid.y >= p.height) { return; }
            const uint idx = gid.y * p.width + gid.x;
            const float4 centerI = irradIn[idx];
            const float matC = albedoMat[idx].w;
            if (matC < 0.5f) {
                irradOut[idx] = centerI;
                return;
            }
            const float3 nC = normalHit[idx].xyz;
            const float zC = centerI.w;
            const float lC = dot(centerI.xyz, float3(0.2126f, 0.7152f, 0.0722f));
            const float h[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };
            float3 sum = float3(0.0f);
            float wSum = 0.0f;
            const int step = int(p.stepSize);
            for (int dy = -2; dy <= 2; ++dy) {
                int y = clamp(int(gid.y) + dy * step, 0, int(p.height) - 1);
                for (int dx = -2; dx <= 2; ++dx) {
                    int x = clamp(int(gid.x) + dx * step, 0, int(p.width) - 1);
                    uint qIdx = uint(y) * p.width + uint(x);
                    if (abs(albedoMat[qIdx].w - matC) > 0.25f) { continue; }
                    float4 qI = irradIn[qIdx];
                    float3 nQ = normalHit[qIdx].xyz;
                    float wN = pow(max(0.0f, dot(nC, nQ)), 64.0f);
                    float wZ = exp(-abs(zC - qI.w) / (0.12f + 0.04f * zC));
                    float lQ = dot(qI.xyz, float3(0.2126f, 0.7152f, 0.0722f));
                    float wL = exp(-abs(lC - lQ) / max(p.sigmaLuma, 0.05f));
                    float w = h[dx + 2] * h[dy + 2] * wN * wZ * wL;
                    sum += qI.xyz * w;
                    wSum += w;
                }
            }
            irradOut[idx] = float4((wSum > 1e-5f) ? (sum / wSum) : centerI.xyz, zC);
        }

        // Albedo re-modulation + ACES filmic tone mapping.
        kernel void resolve_frame(
            device const float4 *irradIn [[buffer(0)]],
            device const float4 *albedoMat [[buffer(1)]],
            device float *outRGB [[buffer(2)]],
            constant RayParams &p [[buffer(3)]],
            uint idx [[thread_position_in_grid]])
        {
            const uint total = p.width * p.height;
            if (idx >= total) { return; }
            float3 mapped = acesFilm(irradIn[idx].xyz * albedoMat[idx].xyz);
            outRGB[idx * 3 + 0] = mapped.x;
            outRGB[idx * 3 + 1] = mapped.y;
            outRGB[idx * 3 + 2] = mapped.z;
        }
        """
}
