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
        // Depthwise 3x3 binomial/Gaussian smoothing kernel [3, 1, 3, 3] in FP16 (sums to 1.0 per channel)
        let k: [Float16] = [
            1 / 16, 2 / 16, 1 / 16,
            2 / 16, 4 / 16, 2 / 16,
            1 / 16, 2 / 16, 1 / 16
        ]
        let weights = k + k + k
        let weightBytes = weights.withUnsafeBytes { raw in unsafe Data(raw) }

        // Storage version 2 weight.bin (single FP16 blob at header offset 64, data at 4096)
        var blob = Data(count: 4096)
        func put32(_ v: UInt32, at off: Int) {
            var le = v.littleEndian
            unsafe blob.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                _ = unsafe memcpy(base.advanced(by: off), &le, 4)
            }
        }
        func put64(_ v: UInt64, at off: Int) {
            var le = v.littleEndian
            unsafe blob.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                _ = unsafe memcpy(base.advanced(by: off), &le, 8)
            }
        }
        put32(1, at: 0)
        put32(2, at: 4)
        put32(0xDEAD_BEEF, at: 64)
        put32(1, at: 68)  // fp16
        put64(UInt64(weightBytes.count), at: 72)
        put64(4096, at: 80)
        blob.append(weightBytes)
        let aligned = ((blob.count + 4095) / 4096) * 4096
        if blob.count < aligned { blob.append(Data(count: aligned - blob.count)) }

        let shape = "[1, 3, \(height), \(width)]"
        let mil = """
            program(1.3)
            [buildInfo = dict<string, string>({{"coremltools-version", "9.0"}})]
            {
              func main<ios18>(tensor<fp16, \(shape)> x) {
                tensor<fp16, [3, 1, 3, 3]> w = const()[name=string("w"), val=tensor<fp16, [3, 1, 3, 3]>(BLOBFILE(path=string("@model_path/weights/weight.bin"), offset=uint64(64)))];
                string pt = const()[name=string("pt"), val=string("same")];
                tensor<int32, [2]> st = const()[name=string("st"), val=tensor<int32, [2]>([1, 1])];
                tensor<int32, [4]> pd = const()[name=string("pd"), val=tensor<int32, [4]>([0, 0, 0, 0])];
                tensor<int32, [2]> dl = const()[name=string("dl"), val=tensor<int32, [2]>([1, 1])];
                int32 g3 = const()[name=string("g3"), val=int32(3)];
                tensor<fp16, \(shape)> h1 = conv(dilations=dl, groups=g3, pad=pd, pad_type=pt, strides=st, weight=w, x=x)[name=string("h1")];
                tensor<fp16, \(shape)> out = conv(dilations=dl, groups=g3, pad=pd, pad_type=pt, strides=st, weight=w, x=h1)[name=string("out")];
              } -> (out);
            }
            """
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

        static inline float hash01(uint n) {
            n = (n << 13u) ^ n;
            n = n * (n * n * 15731u + 789221u) + 1376312589u;
            return float(n & 0x7fffffffu) / float(0x7fffffffu);
        }

        kernel void primary_shadow_trace(
            device float4 *directRGBA [[buffer(0)]],
            device half *nrcInput [[buffer(1)]],
            constant RayParams &p [[buffer(2)]],
            uint2 gid [[thread_position_in_grid]])
        {
            if (gid.x >= p.width || gid.y >= p.height) { return; }
            const uint idx = gid.y * p.width + gid.x;
            const float u = ((float(gid.x) + 0.5f) / float(p.width)) * 2.0f - 1.0f;
            const float v = 1.0f - ((float(gid.y) + 0.5f) / float(p.height)) * 2.0f;
            const float3 ro = p.origin.xyz;
            const float3 rd = normalize(p.forward.xyz + p.right.xyz * u + p.camUp.xyz * v);

            // Scene: sphere at (0, 0.2, -2.5) radius 0.8 + ground plane at y = -0.6
            const float3 center = float3(0.0f, 0.2f, -2.5f);
            const float radius = 0.8f;
            float bestT = 1e6f;
            float3 hitN = float3(0.0f, 1.0f, 0.0f);
            float3 albedo = float3(0.08f, 0.14f, 0.26f);
            bool hit = false;

            const float3 oc = ro - center;
            const float b = dot(oc, rd);
            const float c = dot(oc, oc) - radius * radius;
            const float disc = b * b - c;
            if (disc > 0.0f) {
                const float t = -b - sqrt(disc);
                if (t > 0.001f && t < bestT) {
                    bestT = t;
                    hitN = normalize((ro + rd * t) - center);
                    albedo = float3(0.88f, 0.36f, 0.24f);
                    hit = true;
                }
            }
            if (rd.y < -1e-4f) {
                const float tPlane = (-0.6f - ro.y) / rd.y;
                if (tPlane > 0.001f && tPlane < bestT) {
                    bestT = tPlane;
                    hitN = float3(0.0f, 1.0f, 0.0f);
                    albedo = float3(0.62f, 0.64f, 0.68f);
                    hit = true;
                }
            }

            float3 direct = albedo;
            float3 hitPos = ro + rd * (hit ? bestT : 5.0f);
            if (hit) {
                // 1-spp stochastic soft-shadow light sample (intentionally noisy so ANE denoiser shines)
                const uint seed = idx * 747796405u + p.frameIndex * 2891336453u;
                const float jx = (hash01(seed + 1u) - 0.5f) * 0.65f;
                const float jz = (hash01(seed + 2u) - 0.5f) * 0.65f;
                const float3 lightDir = normalize(float3(0.55f + jx, 0.85f, 0.45f + jz));
                const float3 so = hitPos + hitN * 0.005f;
                const float3 soc = so - center;
                const float sb = dot(soc, lightDir);
                const float sc = dot(soc, soc) - radius * radius;
                const float sdisc = sb * sb - sc;
                const bool shadowed = (sdisc > 0.0f) && ((-sb - sqrt(sdisc)) > 0.001f);
                const float ndl = max(dot(hitN, lightDir), 0.0f);
                const float jitterNoise = 0.82f + 0.36f * hash01(seed + 3u);
                direct = albedo * ((shadowed ? 0.08f : (0.12f + 0.88f * ndl)) * jitterNoise);
            }

            directRGBA[idx] = float4(direct, hit ? 1.0f : 0.0f);

            // Pack 64-channel GI probe features into the 128-probe ANE NRC SharedIOSurfaceBuffer (zero copy).
            // Probe grid: 16 x 8 tiles over the framebuffer; tile center writes the probe feature vector.
            const uint tileW = max(p.width / 16u, 1u);
            const uint tileH = max(p.height / 8u, 1u);
            if ((gid.x % tileW) == (tileW / 2u) && (gid.y % tileH) == (tileH / 2u)) {
                const uint probe = min((gid.y / tileH) * 16u + (gid.x / tileW), 127u);
                const uint s = p.aneStride;
                nrcInput[0 * s + probe] = half(hitPos.x * 0.25f);
                nrcInput[1 * s + probe] = half(hitPos.y * 0.25f);
                nrcInput[2 * s + probe] = half(hitPos.z * 0.25f);
                nrcInput[3 * s + probe] = half(hitN.x);
                nrcInput[4 * s + probe] = half(max(hitN.y, 0.0f));
                nrcInput[5 * s + probe] = half(hitN.z);
                if (hit) {
                    const float3 sun = normalize(float3(0.55f, 0.85f, 0.45f));
                    const float3 rel = hitPos - center;
                    const float d2 = dot(rel, rel);
                    const float proxNear = exp(-d2 * 1.2f);
                    const float proxMid = exp(-d2 * 0.35f);
                    const float isFloor = (abs(hitPos.y + 0.6f) < 0.02f && hitN.y > 0.99f) ? 1.0f : 0.0f;
                    const float isSphere = 1.0f - isFloor;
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
                for (uint ch = 24; ch < 64; ++ch) {
                    nrcInput[ch * s + probe] = half(0.0f);
                }
            }
        }

        kernel void composite_nrc(
            device const float4 *directRGBA [[buffer(0)]],
            device const half *nrcOut [[buffer(1)]],
            device float *outRGB [[buffer(2)]],
            constant RayParams &p [[buffer(3)]],
            uint idx [[thread_position_in_grid]])
        {
            const uint total = p.width * p.height;
            if (idx >= total) { return; }
            const float4 d = directRGBA[idx];
            if (d.w < 0.5f) {
                // Sky pixel: never add surface indirect bounce.
                outRGB[idx * 3 + 0] = clamp(d.x, 0.0f, 1.0f);
                outRGB[idx * 3 + 1] = clamp(d.y, 0.0f, 1.0f);
                outRGB[idx * 3 + 2] = clamp(d.z, 0.0f, 1.0f);
                return;
            }
            const float px = float(idx % p.width) + 0.5f;
            const float py = float(idx / p.width) + 0.5f;
            const float fx = clamp(px * (16.0f / float(p.width)) - 0.5f, 0.0f, 15.0f);
            const float fy = clamp(py * (8.0f / float(p.height)) - 0.5f, 0.0f, 7.0f);
            const uint x0 = uint(floor(fx));
            const uint y0 = uint(floor(fy));
            const uint x1 = min(x0 + 1u, 15u);
            const uint y1 = min(y0 + 1u, 7u);
            const float tx = fx - float(x0);
            const float ty = fy - float(y0);
            const uint s = p.aneStride;
            const uint p00 = y0 * 16u + x0, p10 = y0 * 16u + x1;
            const uint p01 = y1 * 16u + x0, p11 = y1 * 16u + x1;
            const float w00 = (1.0f - tx) * (1.0f - ty);
            const float w10 = tx * (1.0f - ty);
            const float w01 = (1.0f - tx) * ty;
            const float w11 = tx * ty;
            // Weight-normalized bilinear interpolation over non-sky probes (avoids dark sky bleeding at silhouettes).
            float3 c00 = float3(float(nrcOut[0 * s + p00]), float(nrcOut[1 * s + p00]), float(nrcOut[2 * s + p00]));
            float3 c10 = float3(float(nrcOut[0 * s + p10]), float(nrcOut[1 * s + p10]), float(nrcOut[2 * s + p10]));
            float3 c01 = float3(float(nrcOut[0 * s + p01]), float(nrcOut[1 * s + p01]), float(nrcOut[2 * s + p01]));
            float3 c11 = float3(float(nrcOut[0 * s + p11]), float(nrcOut[1 * s + p11]), float(nrcOut[2 * s + p11]));
            float v00 = (c00.x + c00.y + c00.z > 1e-4f) ? w00 : 0.0f;
            float v10 = (c10.x + c10.y + c10.z > 1e-4f) ? w10 : 0.0f;
            float v01 = (c01.x + c01.y + c01.z > 1e-4f) ? w01 : 0.0f;
            float v11 = (c11.x + c11.y + c11.z > 1e-4f) ? w11 : 0.0f;
            const float wSum = v00 + v10 + v01 + v11;
            const float3 gi = (wSum > 1e-5f) ? ((c00 * v00 + c10 * v10 + c01 * v01 + c11 * v11) / wSum) : float3(0.0f);
            outRGB[idx * 3 + 0] = clamp(d.x + gi.x, 0.0f, 1.0f);
            outRGB[idx * 3 + 1] = clamp(d.y + gi.y, 0.0f, 1.0f);
            outRGB[idx * 3 + 2] = clamp(d.z + gi.z, 0.0f, 1.0f);
        }
        """
}
