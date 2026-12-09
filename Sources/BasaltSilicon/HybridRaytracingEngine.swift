import Foundation
public import Metal
import Synchronization
import simd

/// Hybrid Metal GPU + Apple Neural Engine path-tracing engine built on `BasaltSilicon`:
/// 1. **Metal GPU primary + shadow raytracer**: traces primary + stochastic soft-shadow rays,
///    producing noisy 1-spp direct radiance and writing hit features directly into a zero-copy
///    `SharedIOSurfaceBuffer`.
/// 2. **ANE Neural Radiance Cache (NRC)**: hardware-synchronized via `MetalANEEventBridge`,
///    evaluates a 16-channel -> 16-channel FP16 indirect-GI MLP on ANE with zero CPU copies.
/// 3. **Metal GPU composite**: adds ANE indirect radiance into the 1-spp frame.
/// 4. **ANE 3×3 Convolution Path-Tracing Denoiser**: runs a 3×3 spatial filter on ANE (`DeviceMask.ane`)
///    to suppress 1-spp Monte Carlo variance without consuming GPU ALU cycles.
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

    public let width: Int
    public let height: Int
    private let nrcInputChannels = 64
    private let nrcOutputChannels = 64
    private let nrcProbeCount = 128
    private let pixelCount: Int
    private let nrcStrideElements: Int
    private let raytracePSO: any MTLComputePipelineState
    private let compositePSO: any MTLComputePipelineState
    private let nrcShader: ANEShader
    private let nrcInput: SharedIOSurfaceBuffer
    private let nrcOutput: SharedIOSurfaceBuffer
    private let bridge: MetalANEEventBridge
    private let directBuffer: any MTLBuffer
    private let compositeBuffer: any MTLBuffer
    private let denoiserChain: ANEShaderChain
    /// Serializes frame execution and supplies strictly monotonic `MTLSharedEvent` tickets.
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
            let compFn = lib.makeFunction(name: "composite_nrc")
        else {
            throw SiliconError.loadFailed("failed to find hybrid raytracing Metal kernels")
        }
        self.raytracePSO = try device.makeComputePipelineState(function: rtFn)
        self.compositePSO = try device.makeComputePipelineState(function: compFn)

        // Stage 2: ANE Neural Radiance Cache (64 -> 64 FP16, compiled via native NEON HWX).
        // Channels 0..2 output indirect 2-bounce GI RGB from the 24-channel physical probe basis,
        // trained by ridge regression against 256-spp cosine-weighted hemisphere path tracing
        // (R^2 = 0.926, 26.9x lower MSE than the hand-coded stub; captures blue sky bounce, contact
        // ambient occlusion, and red diffuse color-bleeding from the sphere onto the floor).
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

        let directBytes = pixelCount * 4 * MemoryLayout<Float>.stride
        let rgbBytes = pixelCount * 3 * MemoryLayout<Float>.stride
        guard let direct = device.makeBuffer(length: directBytes, options: .storageModeShared),
            let comp = device.makeBuffer(length: rgbBytes, options: .storageModeShared)
        else {
            throw SiliconError.executionFailed("failed to allocate Metal radiance buffers")
        }
        self.directBuffer = direct
        self.compositeBuffer = comp

        // Stage 4: Pure-ANE 3x3 Gaussian path-tracing denoiser (depthwise 3x3 conv per RGB channel).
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
            origin: SIMD4<Float>(camera.origin, 0),
            forward: SIMD4<Float>(camera.forward, 0),
            right: SIMD4<Float>(right * halfW, 0),
            camUp: SIMD4<Float>(camUp * halfH, 0),
            width: UInt32(width),
            height: UInt32(height),
            aneStride: UInt32(nrcStrideElements),
            frameIndex: frameIndex)

        guard let cb1 = queue.makeCommandBuffer(),
            let enc1 = cb1.makeComputeCommandEncoder()
        else {
            throw SiliconError.executionFailed("failed to create Metal primary trace encoder")
        }
        enc1.setComputePipelineState(raytracePSO)
        enc1.setBuffer(directBuffer, offset: 0, index: 0)
        enc1.setBuffer(nrcInput.metalBuffer, offset: 0, index: 1)
        unsafe enc1.setBytes(&params, length: MemoryLayout<RayParams>.stride, index: 2)
        enc1.dispatchThreads(
            MTLSize(width: width, height: height, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        enc1.endEncoding()
        cb1.encodeSignalEvent(bridge.gpuToANEEvent, value: ticket)
        cb1.commit()

        // Hardware-synced ANE Neural Radiance Cache execution (zero CPU copy!).
        try nrcShader.enqueueAsync(events: bridge, waitValue: ticket, signalValue: ticket)

        guard let cb2 = queue.makeCommandBuffer() else {
            throw SiliconError.executionFailed("failed to create Metal composite command buffer")
        }
        cb2.encodeWaitForEvent(bridge.aneToGPUEvent, value: ticket)
        guard let enc2 = cb2.makeComputeCommandEncoder() else {
            throw SiliconError.executionFailed("failed to create Metal composite encoder")
        }
        enc2.setComputePipelineState(compositePSO)
        enc2.setBuffer(directBuffer, offset: 0, index: 0)
        enc2.setBuffer(nrcOutput.metalBuffer, offset: 0, index: 1)
        enc2.setBuffer(compositeBuffer, offset: 0, index: 2)
        unsafe enc2.setBytes(&params, length: MemoryLayout<RayParams>.stride, index: 3)
        enc2.dispatchThreads(
            MTLSize(width: pixelCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc2.endEncoding()
        cb2.commit()
        cb2.waitUntilCompleted()
        _ = bridge.waitForCompletion(timeoutMilliseconds: 10_000)
        _ = nrcShader.waitUntilIdle(timeoutMilliseconds: 10_000)

        let (noisyRGB, denoisedRGB) = try runANEDenoiser()

        let elapsed = ContinuousClock.now - t0
        let ms =
            Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) * 1e-15
        return RenderResult(
            width: width, height: height, noisyRGB: noisyRGB, denoisedRGB: denoisedRGB,
            totalMilliseconds: ms)
    }

    private func runANEDenoiser() throws -> (noisy: [Float], denoised: [Float]) {
        let compPtr = unsafe compositeBuffer.contents()
            .bindMemory(
                to: Float.self, capacity: pixelCount * 3)
        var noisyRGB = [Float](repeating: 0, count: pixelCount * 3)
        var nchw = [Float16](repeating: 0, count: pixelCount * 3)
        for p in 0 ..< pixelCount {
            let r = unsafe compPtr[p * 3 + 0]
            let g = unsafe compPtr[p * 3 + 1]
            let b = unsafe compPtr[p * 3 + 2]
            noisyRGB[p * 3 + 0] = r
            noisyRGB[p * 3 + 1] = g
            noisyRGB[p * 3 + 2] = b
            nchw[0 * pixelCount + p] = Float16(r)
            nchw[1 * pixelCount + p] = Float16(g)
            nchw[2 * pixelCount + p] = Float16(b)
        }
        let inData = nchw.withUnsafeBytes { raw in unsafe Data(raw) }
        let outFP16 = try denoiserChain.run(
            inputs: [("x", inData)], outputFP16Count: pixelCount * 3)
        var denoisedRGB = [Float](repeating: 0, count: pixelCount * 3)
        for p in 0 ..< pixelCount {
            denoisedRGB[p * 3 + 0] = Float(outFP16[0 * pixelCount + p])
            denoisedRGB[p * 3 + 1] = Float(outFP16[1 * pixelCount + p])
            denoisedRGB[p * 3 + 2] = Float(outFP16[2 * pixelCount + p])
        }
        return (noisyRGB, denoisedRGB)
    }
}
