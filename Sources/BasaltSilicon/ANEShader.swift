import CBasaltANE
public import Foundation
public import Metal

/// Precision format for weights packed directly into ANE's 16-bank `__KERN_0` memory layout.
public enum ANEWeightPrecision: Int32, Sendable, Equatable {
    case fp16 = 0
    case int8 = 1
    case int4 = 2
}

/// Hardware-fused activation executed inside the ANE dense linear task descriptor (zero extra pass).
public enum ANEDenseActivation: Int32, Sendable, Equatable {
    case none = 0
    case relu = 1
    case sigmoid = 2
    case tanh = 3
    case silu = 4
    case customLUT = 5
    case geluTanh = 6
    case gelu = 7
}

/// A compiled, resident Apple Neural Engine kernel with zero-copy Metal `MTLBuffer` aliases over
/// its input and output `IOSurface`s, direct hardware dispatch (`doEvaluateDirectWithModel:`), and
/// hardware-ordered asynchronous execution via `MetalANEEventBridge`.
///
/// Designed for game shaders, real-time path-tracing denoisers, neural radiance caches (NRC),
/// neural materials, and custom compute pipelines that need direct ANE + Metal interoperability
/// without importing LLM inference or tokenizer code.
/// SAFETY: `handle` and byte-count metadata are immutable after `init` and released only in `deinit`; callers synchronize surface access via `MetalANEEventBridge` or a lock.
@safe public final class ANEShader: @unchecked Sendable {
    private let handle: OpaquePointer
    private let inputByteCounts: [Int]
    private let outputByteCounts: [Int]

    /// Whether this shader mapped its `IOSurface`s for direct driver evaluation (`doEvaluateDirectWithModel:`).
    public var usesDirectEvaluation: Bool {
        unsafe basalt_ane_model_uses_direct_evaluate(handle) != 0
    }

    /// Number of input `IOSurface` bindings.
    public var inputCount: Int { inputByteCounts.count }

    /// Number of output `IOSurface` bindings.
    public var outputCount: Int { outputByteCounts.count }

    /// Compiles and loads a dense linear shader `Y = act(W @ X)` directly via Basalt's ARM64 NEON
    /// native HWX compiler (`h14g`/`h14s` M2 family & `h15g` M3 family) — bypassing Apple MIL text
    /// emission and `ANECCompile` (~0.1–1 ms compile, ~4–14 ms load).
    ///
    /// - Parameters:
    ///   - inputChannels: Input feature dimension `cin` (multiple of 64, >= 64).
    ///   - outputChannels: Output feature dimension `cout` (multiple of 64, >= 64, != 128).
    ///   - spatialWidth: Spatial batch / pixel / ray count `S` (multiple of 16, `16...128`).
    ///   - precision: `.fp16`, `.int8`, or `.int4`.
    ///   - activation: Hardware-fused post-linear activation (`.none`, `.relu`, `.sigmoid`, `.tanh`, `.silu`).
    ///   - weights: Row-major `[outputChannels, inputChannels]` weights (FP16, INT8, or packed INT4).
    ///   - scalesFP16: `outputChannels` FP16 per-channel scales (required for `.int8` / `.int4`).
    /// - Returns: A resident `ANEShader` mapped for direct hardware dispatch.
    /// - Throws: `SiliconError` if ANE is unavailable, the host architecture does not support
    ///   precompiled HWX loading, dimensions are invalid, or compilation/loading fails.
    // @dl:accept -- standalone BasaltSilicon target intentionally has zero dependency on BasaltANE; both bridge CBasaltANE directly
    public static func compileNativeDense(
        inputChannels: Int,
        outputChannels: Int,
        spatialWidth: Int,
        precision: ANEWeightPrecision = .fp16,
        activation: ANEDenseActivation = .none,
        weights: Data,
        scalesFP16: [UInt16]? = nil,
        customLUT128: Data? = nil
    ) throws(SiliconError) -> ANEShader {
        let caps = SiliconCapabilities.probe()
        guard caps.hasANE else { throw .aneUnavailable }
        guard caps.supportsPrecompiledHWX, let arch = caps.aneArchitecture, arch.supportsNativeDenseNEONEmit else {
            throw .unsupportedANEArchitecture
        }
        guard inputChannels >= 64, inputChannels.isMultiple(of: 64),
            outputChannels >= 64, outputChannels.isMultiple(of: 64), outputChannels != 128,
            spatialWidth >= 16, spatialWidth <= 128, spatialWidth.isMultiple(of: 16)
        else {
            throw .invalidShape(
                "cin=\(inputChannels) cout=\(outputChannels) S=\(spatialWidth) outside dense HWX domain")
        }
        if activation == .customLUT {
            guard let lut = customLUT128, lut.count == 128 else {
                throw .invalidShape("customLUT activation requires a 128-byte LUT")
            }
        }

        let capacity = basalt_ane_hwx_estimate_bytes(
            Int32(inputChannels), Int32(outputChannels), Int32(spatialWidth),
            precision.rawValue, activation.rawValue)
        var hwx = Data(count: capacity)
        var written = 0
        let status: Int32 = unsafe weights.withUnsafeBytes { wBuf in
            unsafe hwx.withUnsafeMutableBytes { oBuf in
                guard let wPtr = wBuf.baseAddress,
                    let oPtr = unsafe oBuf.baseAddress?.assumingMemoryBound(to: UInt8.self)
                else { return 1 }
                func invoke(_ sPtr: UnsafePointer<UInt16>?, _ lPtr: UnsafePointer<UInt8>?) -> Int32 {
                    unsafe basalt_ane_hwx_compile_dense(
                        arch.rawValue, Int32(inputChannels), Int32(outputChannels),
                        Int32(spatialWidth), precision.rawValue, activation.rawValue,
                        wPtr, sPtr, lPtr, oPtr, capacity, &written)
                }
                func withLUT(_ sPtr: UnsafePointer<UInt16>?) -> Int32 {
                    if let lut = customLUT128 {
                        return unsafe lut.withUnsafeBytes { lBuf in
                            unsafe invoke(sPtr, lBuf.baseAddress?.assumingMemoryBound(to: UInt8.self))
                        }
                    }
                    return unsafe invoke(sPtr, nil)
                }
                if let scales = scalesFP16 {
                    return scales.withUnsafeBufferPointer { sBuf in unsafe withLUT(sBuf.baseAddress) }
                }
                return withLUT(nil)
            }
        }
        guard status == 0 else { throw .compilerFailed(status: status) }
        hwx.count = written

        let stride64 = (spatialWidth * 2 + 63) & ~63
        return try loadPrecompiledHWX(
            hwx,
            inputByteCounts: [inputChannels * stride64],
            outputByteCounts: [outputChannels * stride64])
    }

    /// Compiles any multi-layer MIL program (e.g., 2D `3×3` conv path-tracing denoiser, 4-layer
    /// Neural Radiance Cache MLP, upscaler) to ANE executable state. On verified `h14g`/`h15g` hosts
    /// where precompiled HWX loading is supported, compiles via `ANECCompile` and loads directly;
    /// falls back cleanly to `_ANEInMemoryModel` on M1 (`h13g`).
    // @dl:accept -- standalone BasaltSilicon target intentionally has zero dependency on BasaltANE; both bridge CBasaltANE directly
    public static func compileMIL(
        milText: String,
        weightsBlob: Data = Data(),
        inputByteCounts: [Int],
        outputByteCounts: [Int]
    ) throws(SiliconError) -> ANEShader {
        guard basalt_ane_probe() == 0 else { throw .aneUnavailable }
        guard !inputByteCounts.isEmpty, !outputByteCounts.isEmpty else {
            throw .invalidShape("inputByteCounts and outputByteCounts must be non-empty")
        }
        var err = [CChar](repeating: 0, count: 512)
        if basalt_ane_hwx_precompiled_supported() != 0 {
            var rawPtr: UnsafeMutablePointer<UInt8>?
            var rawLen = 0
            let rc: Int32 = milText.withCString { cStr in
                unsafe weightsBlob.withUnsafeBytes { wBuf in
                    unsafe basalt_ane_compile_mil_to_hwx(
                        cStr, unsafe strlen(cStr), wBuf.baseAddress, wBuf.count,
                        &rawPtr, &rawLen, &err, err.count)
                }
            }
            if rc == 0, let ptr = unsafe rawPtr, rawLen >= 0xc000 {
                let hwx = unsafe Data(bytes: ptr, count: rawLen)
                unsafe free(ptr)
                if let shader = try? loadPrecompiledHWX(
                    hwx, inputByteCounts: inputByteCounts, outputByteCounts: outputByteCounts)
                {
                    return shader
                }
            } else if let ptr = unsafe rawPtr {
                unsafe free(ptr)
            }
        }

        let created: OpaquePointer? = milText.withCString { cStr in
            unsafe weightsBlob.withUnsafeBytes { wBuf in
                inputByteCounts.withUnsafeBufferPointer { inBuf in
                    outputByteCounts.withUnsafeBufferPointer { outBuf in
                        unsafe basalt_ane_model_create(
                            cStr, unsafe strlen(cStr), wBuf.baseAddress, wBuf.count,
                            inBuf.baseAddress, Int32(inBuf.count),
                            outBuf.baseAddress, Int32(outBuf.count),
                            &err, err.count)
                    }
                }
            }
        }
        guard let created = unsafe created else {
            throw .loadFailed(Self.errorString(err))
        }
        return unsafe ANEShader(
            handle: created, inputByteCounts: inputByteCounts, outputByteCounts: outputByteCounts)
    }

    /// Loads a precompiled `0xBEEFFACE` HWX binary directly into `aned` (`kANEFModelPreCompiled` +
    /// `kANEFPerformanceStatsMask = 0x7f`) with zero Apple MIL compilation.
    // @dl:accept -- standalone BasaltSilicon target intentionally has zero dependency on BasaltANE; both bridge CBasaltANE directly
    public static func loadPrecompiledHWX(
        _ hwx: Data,
        inputByteCounts: [Int],
        outputByteCounts: [Int]
    ) throws(SiliconError) -> ANEShader {
        guard basalt_ane_hwx_precompiled_supported() != 0 else {
            throw .unsupportedANEArchitecture
        }
        var err = [CChar](repeating: 0, count: 512)
        let created: OpaquePointer? = unsafe hwx.withUnsafeBytes { hwxBuf in
            inputByteCounts.withUnsafeBufferPointer { inBuf in
                outputByteCounts.withUnsafeBufferPointer { outBuf in
                    unsafe basalt_ane_model_create_hwx(
                        hwxBuf.baseAddress?.assumingMemoryBound(to: UInt8.self), hwx.count,
                        inBuf.baseAddress, Int32(inBuf.count),
                        outBuf.baseAddress, Int32(outBuf.count),
                        &err, err.count)
                }
            }
        }
        guard let created = unsafe created else {
            throw .loadFailed(Self.errorString(err))
        }
        return unsafe ANEShader(
            handle: created, inputByteCounts: inputByteCounts, outputByteCounts: outputByteCounts)
    }

    private init(handle: OpaquePointer, inputByteCounts: [Int], outputByteCounts: [Int]) {
        unsafe self.handle = handle
        self.inputByteCounts = inputByteCounts
        self.outputByteCounts = outputByteCounts
    }

    deinit {
        unsafe basalt_ane_model_destroy(handle)
    }

    /// Creates a zero-copy `MTLBuffer` directly aliasing input `IOSurface` at `index`.
    /// Metal compute/render shaders write straight into this buffer; ANE reads the same pages.
    public func sharedInputBuffer(
        at index: Int, device: any MTLDevice
    ) throws(SiliconError) -> SharedIOSurfaceBuffer {
        try makeSharedBuffer(isOutput: false, index: index, device: device)
    }

    /// Creates a zero-copy `MTLBuffer` directly aliasing output `IOSurface` at `index`.
    /// ANE writes straight into these pages; Metal shaders read them after `aneToGPUEvent`.
    public func sharedOutputBuffer(
        at index: Int, device: any MTLDevice
    ) throws(SiliconError) -> SharedIOSurfaceBuffer {
        try makeSharedBuffer(isOutput: true, index: index, device: device)
    }

    private func makeSharedBuffer(
        isOutput: Bool, index: Int, device: any MTLDevice
    ) throws(SiliconError) -> SharedIOSurfaceBuffer {
        var allocSize = 0
        let flag: Int32 = isOutput ? 1 : 0
        guard
            let base = unsafe basalt_ane_model_surface_base(
                handle, flag, Int32(index), &allocSize),
            allocSize > 0,
            let retainedSurface = unsafe basalt_ane_model_surface_retain_use(
                handle, flag, Int32(index))
        else {
            throw .sharedBufferUnavailable
        }
        // A raw pointer is not Sendable; its address is, and the deallocator runs exactly once.
        let surfaceAddress = UInt(bitPattern: retainedSurface)
        guard
            let mtlBuf = unsafe device.makeBuffer(
                bytesNoCopy: base, length: allocSize, options: .storageModeShared,
                deallocator: { [self] _, _ in
                    // Keeps both the kernel IOSurface use count and this ANEShader alive until
                    // Metal / IOGPUFamily finishes destroying its resource mapping.
                    if let surface = unsafe UnsafeMutableRawPointer(bitPattern: surfaceAddress) {
                        unsafe basalt_ane_surface_release_use(surface)
                    }
                    _ = self
                })
        else {
            unsafe basalt_ane_surface_release_use(retainedSurface)
            throw .sharedBufferUnavailable
        }
        return unsafe SharedIOSurfaceBuffer(
            metalBuffer: mtlBuf, owner: self, baseAddress: base, byteCount: allocSize)
    }

    /// Blocks up to `timeoutMilliseconds` until all in-flight asynchronous ANE executions on this
    /// shader have finished their firmware completion callbacks.
    @discardableResult
    public func waitUntilIdle(timeoutMilliseconds: UInt64 = 5_000) -> Bool {
        unsafe basalt_ane_model_wait_idle(handle, timeoutMilliseconds) == 0
    }

    /// Copies row-strided input data into input `IOSurface` at `index`.
    // @dl:accept -- row-strided input write vs output read call distinct CBasaltANE entry points with opposite buffer mutability
    public func writeInput(
        _ data: Data, at index: Int, rowBytes: Int, rowStride: Int, rowCount: Int
    ) throws(SiliconError) {
        // @dl:accept -- input write vs output read call opposite CBasaltANE buffer entry points
        let rc: Int32 = unsafe data.withUnsafeBytes { raw in
            unsafe basalt_ane_model_write_input(
                handle, Int32(index), raw.baseAddress, rowBytes, rowStride, rowCount)
        }
        guard rc == 0 else {
            throw .executionFailed("writeInput(\(index)) failed with status \(rc)")
        }
    }

    /// Reads row-strided output data from output `IOSurface` at `index`.
    public func readOutput(
        at index: Int, rowBytes: Int, rowStride: Int, rowCount: Int
    ) throws(SiliconError) -> Data {
        var out = Data(count: rowBytes * rowCount)
        let rc: Int32 = unsafe out.withUnsafeMutableBytes { raw in
            unsafe basalt_ane_model_read_output(
                handle, Int32(index), raw.baseAddress, rowBytes, rowStride, rowCount)
        }
        guard rc == 0 else {
            throw .executionFailed("readOutput(\(index)) failed with status \(rc)")
        }
        return out
    }

    /// Executes the ANE kernel synchronously via direct mapped evaluation (`doEvaluateDirectWithModel:`).
    public func evaluate() throws(SiliconError) {
        var err = [CChar](repeating: 0, count: 512)
        let rc = unsafe basalt_ane_model_evaluate(handle, &err, err.count)
        guard rc == 0 else {
            throw .executionFailed(Self.errorString(err))
        }
    }

    /// Enqueues an asynchronous, firmware-ordered ANE execution synchronized with Metal via `bridge`.
    /// ANE waits in hardware for `bridge.gpuToANEEvent >= waitValue`, runs on its mapped `IOSurface`s,
    /// and signals `bridge.aneToGPUEvent = signalValue` in hardware upon completion (zero CPU stall).
    // @dl:accept -- standalone BasaltSilicon target bridges basalt_ane_model_evaluate_async_events without depending on BasaltANE
    public func enqueueAsync(
        events bridge: MetalANEEventBridge,
        waitValue: UInt64,
        signalValue: UInt64
    ) throws(SiliconError) {
        var err = [CChar](repeating: 0, count: 512)
        let rc = unsafe basalt_ane_model_evaluate_async_events(
            handle, bridge.handle, waitValue, signalValue, &err, err.count)
        guard rc == 0 else {
            throw .executionFailed(Self.errorString(err))
        }
    }

    /// NEON-accelerated FP32 row-major `[tokens, width]` -> FP16 channel-first `[width, tokens]`.
    // @dl:accept -- standalone BasaltSilicon NEON transpose entry point bridging CBasaltANE directly
    public static func neonTransposeF32ToF16(
        _ source: [Float], width: Int, tokens: Int
    ) -> [UInt16] {
        // @dl:accept -- standalone BasaltSilicon NEON FP32->FP16 transpose wrapper
        var out = [UInt16](repeating: 0, count: width * tokens)
        source.withUnsafeBufferPointer { sBuf in
            out.withUnsafeMutableBufferPointer { dBuf in
                unsafe basalt_ane_neon_f32_to_f16_transpose(
                    sBuf.baseAddress, dBuf.baseAddress, Int32(width), Int32(tokens))
            }
        }
        return out
    }

    /// NEON-accelerated FP16 channel-first `[width, tokens]` -> FP32 row-major `[tokens, width]`.
    // @dl:accept -- standalone BasaltSilicon NEON transpose entry point bridging CBasaltANE directly
    public static func neonTransposeF16ToF32(
        _ source: [UInt16], width: Int, tokens: Int
    ) -> [Float] {
        // @dl:accept -- standalone BasaltSilicon NEON FP16->FP32 transpose wrapper
        var out = [Float](repeating: 0, count: width * tokens)
        source.withUnsafeBufferPointer { sBuf in
            out.withUnsafeMutableBufferPointer { dBuf in
                unsafe basalt_ane_neon_f16_to_f32_transpose(
                    sBuf.baseAddress, dBuf.baseAddress, Int32(width), Int32(tokens))
            }
        }
        return out
    }

    private static func errorString(_ buffer: [CChar]) -> String {
        buffer.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return "unknown ANE error" }
            return unsafe String(cString: base)
        }
    }
}
