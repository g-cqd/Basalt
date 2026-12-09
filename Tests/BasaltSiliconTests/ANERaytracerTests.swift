import BasaltSilicon
import Foundation
import Metal
import Testing
import simd

@Suite("ANE Raytracing Engine: Pure-ANE Sphere Tracer & Hybrid Metal+ANE Path Tracer", .serialized)
struct ANERaytracerTests {
    @Test("Pure-ANE analytic sphere-tracing raymarcher renders a 3D lit sphere matching CPU ray-sphere oracle")
    func pureANESphereTracerMatchesCPUOracle() throws {
        guard ANERaymarcher.isAvailable else { return }

        let scene = ANERaymarcher.Scene(
            sphereCenter: SIMD3<Float>(0, 0, -2.5),
            sphereRadius: 1.0,
            lightDirection: simd_normalize(SIMD3<Float>(0.5, 0.7, 0.5)),
            ambient: 0.12)
        let marcher = try ANERaymarcher(width: 64, height: 64, steps: 16, scene: scene)
        #expect(marcher.width == 64)
        #expect(marcher.height == 64)
        #expect(marcher.steps == 16)

        let camera = ANERaymarcher.Camera(
            origin: SIMD3<Float>(0, 0, 0),
            forward: SIMD3<Float>(0, 0, -1),
            up: SIMD3<Float>(0, 1, 0),
            verticalFOVRadians: .pi / 3.0)
        let frame = try marcher.render(camera: camera)
        #expect(frame.rgb.count == 64 * 64 * 3)
        #expect(frame.depth.count == 64 * 64)

        // Compare center pixel (direct hit at z = -1.5, t = 1.5, normal = (0,0,1)) against exact CPU oracle!
        let cx = 32
        let cy = 32
        let centerIdx = cy * 64 + cx
        let expectedCenterDepth: Float = 1.5
        #expect(
            abs(frame.depth[centerIdx] - expectedCenterDepth) < 0.08,
            "center depth=\(frame.depth[centerIdx]) expected ~1.5")

        // Corner pixel (0, 0) misses the sphere completely (background sky, depth > 8)
        #expect(frame.depth[0] > 8.0, "corner ray should miss sphere, got depth=\(frame.depth[0])")

        // Verify lit shading on the hit hemisphere: top-right lit quadrant brighter than bottom-left shadow quadrant
        let litIdx = (24 * 64 + 40) * 3
        let darkIdx = (40 * 64 + 24) * 3
        let litLum = frame.rgb[litIdx] + frame.rgb[litIdx + 1] + frame.rgb[litIdx + 2]
        let darkLum = frame.rgb[darkIdx] + frame.rgb[darkIdx + 1] + frame.rgb[darkIdx + 2]
        #expect(litLum > darkLum + 0.15, "lit=\(litLum) should exceed shadow=\(darkLum)")

        // Verify full-frame agreement against exact CPU ray-sphere depth on interior hits
        var interiorHits = 0
        var maxInteriorDepthErr: Float = 0
        for py in 0 ..< 64 {
            for px in 0 ..< 64 {
                let dir = camera.rayDirection(px: px, py: py, width: 64, height: 64)
                let oc = camera.origin - scene.sphereCenter
                let b = simd_dot(oc, dir)
                let c = simd_dot(oc, oc) - scene.sphereRadius * scene.sphereRadius
                let disc = b * b - c
                if disc > 0.15 {
                    let exactT = -b - disc.squareRoot()
                    let gotT = frame.depth[py * 64 + px]
                    maxInteriorDepthErr = Swift.max(maxInteriorDepthErr, abs(gotT - exactT))
                    interiorHits += 1
                }
            }
        }
        #expect(interiorHits > 200)
        #expect(maxInteriorDepthErr < 0.12, "maxInteriorDepthErr=\(maxInteriorDepthErr)")

        var totalMs = 0.0
        for _ in 0 ..< 10 { totalMs += try marcher.render(camera: camera).milliseconds }
        let microsPerFrame = Int((totalMs / 10.0 * 1000.0).rounded())
        print(
            "[raytrace] Pure-ANE sphere tracer 64x64, 16 steps: \(microsPerFrame) µs/frame "
                + "(\(4096 * 1_000_000 / Swift.max(microsPerFrame, 1)) rays/s)")
    }

    @Test(
        "Hybrid Metal + ANE Path-Tracing Engine traces primary+shadow rays on GPU and runs zero-copy ANE NRC + 3x3 Conv Denoiser"
    )
    func hybridMetalANERaytracingPipeline() throws {
        let caps = SiliconCapabilities.probe()
        guard caps.supportsPrecompiledHWX,
            let device = MTLCreateSystemDefaultDevice(),
            let queue = device.makeCommandQueue()
        else { return }

        let engine = try HybridRaytracingEngine(device: device, width: 128, height: 128)
        let camera = ANERaymarcher.Camera(
            origin: SIMD3<Float>(0, 0.25, 0),
            forward: SIMD3<Float>(0, -0.05, -1),
            up: SIMD3<Float>(0, 1, 0),
            verticalFOVRadians: .pi / 3.0)

        let result = try engine.renderFrame(queue: queue, camera: camera)
        #expect(result.width == 128)
        #expect(result.height == 128)
        #expect(result.denoisedRGB.count == 128 * 128 * 3)
        #expect(result.noisyRGB.count == 128 * 128 * 3)
        #expect(result.denoisedRGB.allSatisfy { $0.isFinite })
        #expect(result.totalMilliseconds > 0)

        // Denoised output must have strictly lower spatial noise variance on the uniform ground plane
        // than the noisy 1-spp input!
        // Trained NRC captures cool blue sky bounce on the open floor (blue > red on the neutral grey plane).
        let openFloorIdx = (115 * 128 + 16) * 3
        #expect(
            result.denoisedRGB[openFloorIdx + 2] > result.denoisedRGB[openFloorIdx + 0],
            "open floor should pick up cool blue sky bounce from trained NRC")

        let noisyVar = patchVariance(result.noisyRGB, width: 128, x0: 44, y0: 96, w: 40, h: 20)
        let cleanVar = patchVariance(result.denoisedRGB, width: 128, x0: 44, y0: 96, w: 40, h: 20)
        #expect(
            cleanVar < noisyVar,
            "SVGF À-Trous + ANE denoiser must reduce spatial variance: clean=\(cleanVar) vs noisy=\(noisyVar)")

        // Sphere center remains strongly warm red (R > B) while sky above it stays cool blue (B > R),
        // confirming albedo-demodulated edge-stopping denoising preserves material silhouettes.
        let sphereCenter = (64 * 128 + 64) * 3
        let skyAbove = (12 * 128 + 64) * 3
        #expect(result.denoisedRGB[sphereCenter + 0] > result.denoisedRGB[sphereCenter + 2] * 1.5)
        #expect(result.denoisedRGB[skyAbove + 2] > result.denoisedRGB[skyAbove + 0] * 1.2)

        if let dumpDir = ProcessInfo.processInfo.environment["BASALT_RT_DUMP_DIR"], !dumpDir.isEmpty {
            let hires = try HybridRaytracingEngine(device: device, width: 256, height: 256)
            let frame = try hires.renderFrame(queue: queue, camera: camera)
            try FileManager.default.createDirectory(atPath: dumpDir, withIntermediateDirectories: true)
            try writePPM(frame.noisyRGB, width: 256, height: 256, to: "\(dumpDir)/hybrid-noisy.ppm")
            try writePPM(frame.denoisedRGB, width: 256, height: 256, to: "\(dumpDir)/hybrid-denoised.ppm")
        }

        // Measure 10-frame throughput on live M3 hardware
        var totalMs = 0.0
        for frameIdx in 0 ..< 10 {
            let r = try engine.renderFrame(queue: queue, camera: camera, frameIndex: UInt32(frameIdx + 1))
            totalMs += r.totalMilliseconds
        }
        let avgMs = totalMs / 10.0
        let fps = 1000.0 / avgMs
        let msRounded = Int((avgMs * 100.0).rounded())
        let fpsRounded = Int(fps.rounded())
        print(
            "[raytrace] Hybrid Metal+ANE 128x128 (GPU primary+shadow + ANE NRC + ANE 3x3 denoiser): "
                + "\(msRounded / 100).\(msRounded % 100 < 10 ? "0" : "")\(msRounded % 100) ms/frame "
                + "(\(fpsRounded) FPS)")
        #expect(avgMs < 100.0)
    }

    private func patchVariance(_ rgb: [Float], width: Int, x0: Int, y0: Int, w: Int, h: Int) -> Float {
        var values: [Float] = []
        values.reserveCapacity(w * h)
        for y in y0 ..< (y0 + h) {
            for x in x0 ..< (x0 + w) {
                let idx = (y * width + x) * 3
                values.append((rgb[idx] + rgb[idx + 1] + rgb[idx + 2]) / 3.0)
            }
        }
        let mean = values.reduce(0, +) / Float(values.count)
        return values.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Float(values.count)
    }

    private func writePPM(_ rgb: [Float], width: Int, height: Int, to path: String) throws {
        var bytes = Data("P6\n\(width) \(height)\n255\n".utf8)
        bytes.reserveCapacity(bytes.count + width * height * 3)
        for v in rgb {
            let clamped = Swift.min(Swift.max(v, 0), 1)
            let srgb = powf(clamped, 1.0 / 2.2)
            bytes.append(UInt8((srgb * 255.0).rounded()))
        }
        try bytes.write(to: URL(fileURLWithPath: path))
    }
}
