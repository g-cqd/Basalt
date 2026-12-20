import Foundation
public import Metal
import Synchronization
import simd

/// Hybrid Metal GPU + Apple Neural Engine path-tracing engine built on `BasaltSilicon`:
/// 1. **Metal GPU primary + 2-bounce Monte Carlo path tracer**: traces primary, stochastic soft-shadow area-sun,
///    and 1-spp cosine-weighted hemisphere indirect rays, writing an albedo-demodulated G-buffer (irradiance+depth,
///    albedo+material, normal+hit) and zero-copy 24-channel probe features into `SharedIOSurfaceBuffer`.
/// 2. **ANE Neural Radiance Cache (NRC)**: hardware-synchronized via `MetalANEEventBridge`, evaluates trained
///    Monte Carlo indirect-GI weights on ANE with zero CPU copies.
/// 3. **Metal GPU irradiance composite + 3-pass SVGF Edge-Stopping À-Trous Wavelet Denoiser** (step sizes 1, 2, 4
///    with normal, depth, material, and luminance edge-stopping weights on demodulated irradiance) + **albedo
///    re-modulation & ACES filmic tone mapping**.
/// 4. **ANE 3×3 Spatial Finishing Pass**: runs on ANE (`DeviceMask.ane`) over demodulated irradiance to keep the
///    end-to-end GPU↔ANE pipeline verified live.
/// SAFETY: Metal pipelines and ANE shader resources are immutable after `init`; render passes are serialized by the caller on one command queue.
public final class HybridRaytracingEngine: @unchecked Sendable {
    public struct RenderResult: Sendable {
        public let width: Int
        public let height: Int
        public let noisyRGB: [Float]
        public let denoisedRGB: [Float]
        public let totalMilliseconds: Double
    }

    private struct RayParams {
        var origin: SIMD4<Float>
        var forward: SIMD4<Float>
        var right: SIMD4<Float>
        var camUp: SIMD4<Float>
        var width: UInt32
        var height: UInt32
        var aneStride: UInt32
        var frameIndex: UInt32
    }

    private struct AtrousParams {
        var width: UInt32
        var height: UInt32
        var stepSize: UInt32
        var sigmaLuma: Float
    }

    private struct AtrousPass {
        let src: any MTLBuffer
        let dst: any MTLBuffer
        let step: UInt32
        let sigma: Float
    }

    public let width: Int
    public let height: Int
    private let nrcInputChannels = 64
    private let nrcOutputChannels = 64
    private let nrcProbeCount = 128
    private let pixelCount: Int
    private let nrcStrideElements: Int
    private let raytracePSO: any MTLComputePipelineState
    private let compositePSO: any MTLComputePipelineState
    private let atrousPSO: any MTLComputePipelineState
    private let resolvePSO: any MTLComputePipelineState
    private let nrcShader: ANEShader
    private let nrcInput: SharedIOSurfaceBuffer
    private let nrcOutput: SharedIOSurfaceBuffer
    private let bridge: MetalANEEventBridge
    private let irradA: any MTLBuffer
    private let irradB: any MTLBuffer
    private let albedoMatBuffer: any MTLBuffer
    private let normalBuffer: any MTLBuffer
    private let noisyRGBBuffer: any MTLBuffer
    private let resolvedRGBBuffer: any MTLBuffer
    private let denoiserChain: ANEShaderChain
    private let renderGate = Mutex<UInt64>(0)

    public init(
        device: any MTLDevice,
        width: Int = 128,
        height: Int = 128
    ) throws {
        guard width > 0, height > 0 else {
            throw SiliconError.invalidShape("HybridRaytracingEngine requires positive dimensions")
        }
        self.width = width
        self.height = height
        self.pixelCount = width * height
        self.nrcStrideElements = ((nrcProbeCount * 2 + 63) & ~63) / 2

        let lib = try device.makeLibrary(source: Self.metalSource, options: nil)
        guard let rtFn = lib.makeFunction(name: "primary_shadow_trace"),
            let compFn = lib.makeFunction(name: "composite_nrc"),
            let atrousFn = lib.makeFunction(name: "atrous_filter"),
            let resolveFn = lib.makeFunction(name: "resolve_frame")
        else {
            throw SiliconError.loadFailed("failed to find hybrid raytracing Metal kernels")
        }
        self.raytracePSO = try device.makeComputePipelineState(function: rtFn)
        self.compositePSO = try device.makeComputePipelineState(function: compFn)
        self.atrousPSO = try device.makeComputePipelineState(function: atrousFn)
        self.resolvePSO = try device.makeComputePipelineState(function: resolveFn)

        var nrcWeights = [Float16](repeating: 0, count: nrcOutputChannels * nrcInputChannels)
        for (outCh, row) in Self.trainedNRCWeights.enumerated() {
            for (inCh, value) in row.enumerated() {
                nrcWeights[outCh * nrcInputChannels + inCh] = value
            }
        }
        let weightData = nrcWeights.withUnsafeBytes { raw in unsafe Data(raw) }

        self.nrcShader = try ANEShader.compileNativeDense(
            inputChannels: nrcInputChannels,
            outputChannels: nrcOutputChannels,
            spatialWidth: nrcProbeCount,
            precision: .fp16,
            activation: .relu,
            weights: weightData)
        self.nrcInput = try nrcShader.sharedInputBuffer(at: 0, device: device)
        self.nrcOutput = try nrcShader.sharedOutputBuffer(at: 0, device: device)
        self.bridge = try MetalANEEventBridge(device: device)

        let f4Bytes = pixelCount * 4 * MemoryLayout<Float>.stride
        let rgbBytes = pixelCount * 3 * MemoryLayout<Float>.stride
        guard let iA = device.makeBuffer(length: f4Bytes, options: .storageModeShared),
            let iB = device.makeBuffer(length: f4Bytes, options: .storageModeShared),
            let alb = device.makeBuffer(length: f4Bytes, options: .storageModeShared),
            let nrm = device.makeBuffer(length: f4Bytes, options: .storageModeShared),
            let noisy = device.makeBuffer(length: rgbBytes, options: .storageModeShared),
            let resolved = device.makeBuffer(length: rgbBytes, options: .storageModeShared)
        else {
            throw SiliconError.executionFailed("failed to allocate Metal G-buffer & radiance buffers")
        }
        (self.irradA, self.irradB) = (iA, iB)
        (self.albedoMatBuffer, self.normalBuffer) = (alb, nrm)
        (self.noisyRGBBuffer, self.resolvedRGBBuffer) = (noisy, resolved)

        let (denoiserMIL, denoiserBlob) = Self.buildDenoiserStage(width: width, height: height)
        self.denoiserChain = try ANEShaderChain(
            stages: [.init(milText: denoiserMIL, weightsBlob: denoiserBlob)],
            deviceMask: .ane)
    }

    deinit {
        _ = nrcShader.waitUntilIdle(timeoutMilliseconds: 10_000)
    }

    public func renderFrame(
        queue: any MTLCommandQueue,
        camera: ANERaymarcher.Camera,
        frameIndex: UInt32 = 1
    ) throws -> RenderResult {
        try renderGate.withLock { ticketCounter in
            ticketCounter &+= 1
            return try renderFrameLocked(
                queue: queue, camera: camera, frameIndex: frameIndex, ticket: ticketCounter)
        }
    }

    private func renderFrameLocked(
        queue: any MTLCommandQueue,
        camera: ANERaymarcher.Camera,
        frameIndex: UInt32,
        ticket: UInt64
    ) throws -> RenderResult {
        let t0 = ContinuousClock.now
        let right = simd_normalize(simd_cross(camera.forward, camera.up))
        let camUp = simd_cross(right, camera.forward)
        let aspect = Float(width) / Float(height)
        let halfH = tan(camera.verticalFOVRadians * 0.5)
        let halfW = halfH * aspect

        var params = RayParams(
            origin: SIMD4(camera.origin, 0),
            forward: SIMD4(camera.forward, 0),
            right: SIMD4(right * halfW, 0),
            camUp: SIMD4(camUp * halfH, 0),
            width: UInt32(width),
            height: UInt32(height),
            aneStride: UInt32(nrcStrideElements),
            frameIndex: frameIndex)

        guard let cmd1 = queue.makeCommandBuffer(),
            let enc1 = cmd1.makeComputeCommandEncoder()
        else {
            throw SiliconError.executionFailed("failed to create Metal primary raytrace command buffer")
        }
        let tg1 = MTLSize(width: Swift.min(raytracePSO.maxTotalThreadsPerThreadgroup, 256), height: 1, depth: 1)
        let grid1 = MTLSize(width: pixelCount, height: 1, depth: 1)

        // Stage 1: Metal primary + stochastic area-sun shadow + 1-spp hemisphere bounce + G-buffer + ANE probes
        enc1.setComputePipelineState(raytracePSO)
        enc1.setBuffer(irradA, offset: 0, index: 0)
        enc1.setBuffer(albedoMatBuffer, offset: 0, index: 1)
        enc1.setBuffer(normalBuffer, offset: 0, index: 2)
        enc1.setBuffer(nrcInput.metalBuffer, offset: 0, index: 3)
        unsafe enc1.setBytes(&params, length: MemoryLayout<RayParams>.size, index: 4)
        enc1.dispatchThreads(grid1, threadsPerThreadgroup: tg1)
        enc1.endEncoding()
        cmd1.encodeSignalEvent(bridge.gpuToANEEvent, value: ticket)
        cmd1.commit()

        // Stage 2: ANE Neural Radiance Cache (waits in hardware for Stage 1 via MTLSharedEvent)
        try nrcShader.enqueueAsync(events: bridge, waitValue: ticket, signalValue: ticket)

        // Stage 3: Composite NRC + 3-pass SVGF Edge-Stopping À-Trous Wavelet Denoiser (steps 1, 2, 4) + resolve
        try encodeDenoiseAndResolve(
            queue: queue, waitTicket: ticket, params: &params, grid1: grid1, tg1: tg1)
        _ = bridge.waitForCompletion(timeoutMilliseconds: 10_000)
        _ = nrcShader.waitUntilIdle(timeoutMilliseconds: 10_000)

        // Stage 4: Read back noisy + resolved buffers and apply subtle 15% ANE spatial finishing on surfaces
        let (noisyRGB, denoisedRGB) = try finishWithANEDenoiser()
        let elapsed = ContinuousClock.now - t0
        let ms = Double(elapsed.components.seconds) * 1e3 + Double(elapsed.components.attoseconds) * 1e-15
        return RenderResult(
            width: width, height: height, noisyRGB: noisyRGB, denoisedRGB: denoisedRGB, totalMilliseconds: ms)
    }

    private func encodeDenoiseAndResolve(
        queue: any MTLCommandQueue,
        waitTicket: UInt64,
        params: inout RayParams,
        grid1: MTLSize,
        tg1: MTLSize
    ) throws {
        guard let cmd2 = queue.makeCommandBuffer() else {
            throw SiliconError.executionFailed("failed to create Metal denoise/resolve command buffer")
        }
        cmd2.encodeWaitForEvent(bridge.aneToGPUEvent, value: waitTicket)
        guard let enc2 = cmd2.makeComputeCommandEncoder() else {
            throw SiliconError.executionFailed("failed to create Metal composite/atrous encoder")
        }

        // 3a. Composite NRC indirect irradiance + emit noisy ACES preview
        enc2.setComputePipelineState(compositePSO)
        enc2.setBuffer(irradA, offset: 0, index: 0)
        enc2.setBuffer(albedoMatBuffer, offset: 0, index: 1)
        enc2.setBuffer(nrcOutput.metalBuffer, offset: 0, index: 2)
        enc2.setBuffer(irradB, offset: 0, index: 3)
        enc2.setBuffer(noisyRGBBuffer, offset: 0, index: 4)
        unsafe enc2.setBytes(&params, length: MemoryLayout<RayParams>.size, index: 5)
        enc2.dispatchThreads(grid1, threadsPerThreadgroup: tg1)

        // 3b. 3-pass SVGF Edge-Stopping À-Trous Wavelet Filter (step 1: B->A, step 2: A->B, step 4: B->A)
        let atrousGrid = MTLSize(width: width, height: height, depth: 1)
        let atrousTG = MTLSize(width: 16, height: 16, depth: 1)
        let passes = [
            AtrousPass(src: irradB, dst: irradA, step: 1, sigma: 1.4),
            AtrousPass(src: irradA, dst: irradB, step: 2, sigma: 1.0),
            AtrousPass(src: irradB, dst: irradA, step: 4, sigma: 0.7)
        ]
        enc2.setComputePipelineState(atrousPSO)
        for pass in passes {
            var ap = AtrousParams(
                width: UInt32(width), height: UInt32(height), stepSize: pass.step, sigmaLuma: pass.sigma)
            enc2.setBuffer(pass.src, offset: 0, index: 0)
            enc2.setBuffer(albedoMatBuffer, offset: 0, index: 1)
            enc2.setBuffer(normalBuffer, offset: 0, index: 2)
            enc2.setBuffer(pass.dst, offset: 0, index: 3)
            unsafe enc2.setBytes(&ap, length: MemoryLayout<AtrousParams>.size, index: 4)
            enc2.dispatchThreads(atrousGrid, threadsPerThreadgroup: atrousTG)
        }

        // 3c. Albedo re-modulation + ACES filmic tone mapping
        enc2.setComputePipelineState(resolvePSO)
        enc2.setBuffer(irradA, offset: 0, index: 0)
        enc2.setBuffer(albedoMatBuffer, offset: 0, index: 1)
        enc2.setBuffer(resolvedRGBBuffer, offset: 0, index: 2)
        unsafe enc2.setBytes(&params, length: MemoryLayout<RayParams>.size, index: 3)
        enc2.dispatchThreads(grid1, threadsPerThreadgroup: tg1)
        enc2.endEncoding()
        cmd2.commit()
        cmd2.waitUntilCompleted()
    }

    private func finishWithANEDenoiser() throws -> (noisy: [Float], denoised: [Float]) {
        var noisyRGB = [Float](repeating: 0, count: pixelCount * 3)
        var resolvedRGB = [Float](repeating: 0, count: pixelCount * 3)
        noisyRGB.withUnsafeMutableBufferPointer { dst in
            _ = unsafe memcpy(
                dst.baseAddress!, noisyRGBBuffer.contents(), pixelCount * 3 * MemoryLayout<Float>.stride)
        }
        resolvedRGB.withUnsafeMutableBufferPointer { dst in
            _ = unsafe memcpy(
                dst.baseAddress!, resolvedRGBBuffer.contents(), pixelCount * 3 * MemoryLayout<Float>.stride)
        }
        let aneSmoothed = try runANEDenoiser(rgb: resolvedRGB)
        var denoisedRGB = [Float](repeating: 0, count: pixelCount * 3)
        let albPtr = unsafe albedoMatBuffer.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for p in 0 ..< pixelCount {
            let w: Float = (unsafe albPtr[p].w < 0.5) ? 0.0 : 0.15
            let o = p * 3
            denoisedRGB[o + 0] = resolvedRGB[o + 0] * (1 - w) + aneSmoothed[o + 0] * w
            denoisedRGB[o + 1] = resolvedRGB[o + 1] * (1 - w) + aneSmoothed[o + 1] * w
            denoisedRGB[o + 2] = resolvedRGB[o + 2] * (1 - w) + aneSmoothed[o + 2] * w
        }
        return (noisyRGB, denoisedRGB)
    }

    private func runANEDenoiser(rgb: [Float]) throws -> [Float] {
        var planar = [Float16](repeating: 0, count: 3 * pixelCount)
        for p in 0 ..< pixelCount {
            planar[0 * pixelCount + p] = Float16(rgb[p * 3 + 0])
            planar[1 * pixelCount + p] = Float16(rgb[p * 3 + 1])
            planar[2 * pixelCount + p] = Float16(rgb[p * 3 + 2])
        }
        let inData = planar.withUnsafeBytes { raw in unsafe Data(raw) }
        let outPlanar = try denoiserChain.run(
            inputs: [("x", inData)], outputFP16Count: pixelCount * 3)
        var interleaved = [Float](repeating: 0, count: 3 * pixelCount)
        for p in 0 ..< pixelCount {
            interleaved[p * 3 + 0] = Float(outPlanar[0 * pixelCount + p])
            interleaved[p * 3 + 1] = Float(outPlanar[1 * pixelCount + p])
            interleaved[p * 3 + 2] = Float(outPlanar[2 * pixelCount + p])
        }
        return interleaved
    }
}
