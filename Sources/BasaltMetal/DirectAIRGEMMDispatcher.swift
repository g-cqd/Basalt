#if canImport(Metal) && ANE && os(macOS)
    public import BasaltSilicon
    import Foundation
    public import Metal
    import Synchronization

    /// Compiles, caches, and dispatches zero-MSL direct textual Apple AIR (`air64_v29`)
    /// `simdgroup_matrix` GEMM, in-register bias-add, Group-wise Asymmetric W4A16, and fused
    /// online-softmax FlashAttention kernels directly inside `BasaltMetal`.
    public final class DirectAIRGEMMDispatcher: Sendable {
        public struct MatrixShape: Sendable, Equatable, Hashable {
            public let m: Int
            public let n: Int
            public let k: Int

            public init(m: Int, n: Int, k: Int) {
                self.m = m
                self.n = n
                self.k = k
            }
        }

        /// SAFETY: holds read-only weight `MTLBuffer` handles created before dispatch; callers never mutate them concurrently.
        public struct W4A16Weights: @unchecked Sendable {
            public let packedQ4: any MTLBuffer
            public let scales: any MTLBuffer
            public let zeros: any MTLBuffer
            public let groupSize: Int

            public init(
                packedQ4: any MTLBuffer,
                scales: any MTLBuffer,
                zeros: any MTLBuffer,
                groupSize: Int = 32
            ) {
                self.packedQ4 = packedQ4
                self.scales = scales
                self.zeros = zeros
                self.groupSize = groupSize
            }
        }

        public struct FlashAttentionSpec: Sendable, Equatable, Hashable {
            public let seqLen: Int
            public let scale: Float
            public let causal: Bool

            public init(seqLen: Int, scale: Float, causal: Bool = true) {
                self.seqLen = seqLen
                self.scale = scale
                self.causal = causal
            }
        }

        public enum DispatchError: Error, Sendable, CustomStringConvertible {
            case toolchainFailed(String)
            case missingFunction(String)
            case invalidDimensions(String)

            public var description: String {
                switch self {
                    case .toolchainFailed(let msg): "direct AIR toolchain failed: \(msg)"
                    case .missingFunction(let name): "missing compiled AIR function '\(name)'"
                    case .invalidDimensions(let msg): "invalid direct AIR dispatch dimensions: \(msg)"
                }
            }
        }

        private let device: any MTLDevice
        private let cache: Mutex<[String: any MTLComputePipelineState]> = Mutex([:])

        public init(device: any MTLDevice) {
            self.device = device
        }

        /// Compiles (once per key) and returns a cached `MTLComputePipelineState` for textual Apple AIR.
        public func pipeline(
            cacheKey: String,
            functionName: String,
            airIR: () -> String
        ) throws -> any MTLComputePipelineState {
            if let existing = cache.withLock({ $0[cacheKey] }) {
                return existing
            }
            let libData = try Self.assembleAIRToMetallib(ir: airIR())
            let dispatchData: DispatchData = unsafe libData.withUnsafeBytes { raw in
                unsafe DispatchData(bytes: raw)
            }
            let library = try device.makeLibrary(data: dispatchData)
            guard let function = library.makeFunction(name: functionName) else {
                throw DispatchError.missingFunction(functionName)
            }
            let pso = try device.makeComputePipelineState(function: function)
            cache.withLock { $0[cacheKey] = pso }
            return pso
        }

        /// Encodes a zero-MSL `64x64` FP16->FP32 GEMM (`C = act(A * B)`) with in-register `<64 x float>` activation.
        public func encodeBlocked64x64(
            into encoder: any MTLComputeCommandEncoder,
            a: any MTLBuffer,
            b: any MTLBuffer,
            c: any MTLBuffer,
            shape: MatrixShape,
            epilogue: AGXDirectAIRGEMM.Epilogue = .none
        ) throws {
            try validateBlocked64x64(shape)
            let fnName = "basalt_air_gemm_64x64_\(epilogue.rawValue)"
            let pso = try pipeline(cacheKey: fnName, functionName: fnName) {
                AGXDirectAIRGEMM.emitBlocked64x64(name: fnName, epilogue: epilogue)
            }
            var dims = SIMD4<UInt32>(UInt32(shape.m), UInt32(shape.n), UInt32(shape.k), 0)
            encoder.setComputePipelineState(pso)
            encoder.setBuffer(a, offset: 0, index: 0)
            encoder.setBuffer(b, offset: 0, index: 1)
            encoder.setBuffer(c, offset: 0, index: 2)
            unsafe encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: shape.n / 64, height: shape.m / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        /// SAFETY: carries caller-owned `MTLBuffer` references for a single synchronous command-buffer encoding; no concurrent mutation occurs during encode.
        public struct BiasGEMMBuffers: @unchecked Sendable {
            public let a: any MTLBuffer
            public let b: any MTLBuffer
            public let bias: any MTLBuffer
            public let c: any MTLBuffer

            public init(a: any MTLBuffer, b: any MTLBuffer, bias: any MTLBuffer, c: any MTLBuffer) {
                self.a = a
                self.b = b
                self.bias = bias
                self.c = c
            }
        }

        /// Encodes a zero-MSL `64x64` FP16->FP32 GEMM with **in-register column bias-add**
        /// (`C = act(A * B + bias)`) using the hardware-verified AGX3 `simdgroup_float8x8` lane map.
        public func encodeBlocked64x64WithBias(
            into encoder: any MTLComputeCommandEncoder,
            buffers: BiasGEMMBuffers,
            shape: MatrixShape,
            epilogue: AGXDirectAIRGEMM.Epilogue = .none
        ) throws {
            try validateBlocked64x64(shape)
            let fnName = "basalt_air_gemm_64x64_bias_\(epilogue.rawValue)"
            let pso = try pipeline(cacheKey: fnName, functionName: fnName) {
                AGXDirectAIRGEMM.emitBlocked64x64WithBias(name: fnName, epilogue: epilogue)
            }
            var dims = SIMD4<UInt32>(UInt32(shape.m), UInt32(shape.n), UInt32(shape.k), 0)
            encoder.setComputePipelineState(pso)
            encoder.setBuffer(buffers.a, offset: 0, index: 0)
            encoder.setBuffer(buffers.b, offset: 0, index: 1)
            encoder.setBuffer(buffers.bias, offset: 0, index: 2)
            encoder.setBuffer(buffers.c, offset: 0, index: 3)
            unsafe encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: shape.n / 64, height: shape.m / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        /// Encodes a zero-MSL **Group-wise Asymmetric W4A16** (`G = 32/64/128` + zero-points) `64x64` GEMM.
        public func encodeGroupwiseW4A16_64x64(
            into encoder: any MTLComputeCommandEncoder,
            a: any MTLBuffer,
            weights: W4A16Weights,
            c: any MTLBuffer,
            shape: MatrixShape,
            epilogue: AGXDirectAIRGEMM.Epilogue = .none
        ) throws {
            try validateBlocked64x64(shape)
            let fnName = "basalt_air_w4a16_g\(weights.groupSize)_\(epilogue.rawValue)"
            let pso = try pipeline(cacheKey: fnName, functionName: fnName) {
                AGXDirectAIRGEMM.emitGroupwiseW4A16_64x64(
                    name: fnName,
                    groupSize: weights.groupSize,
                    epilogue: epilogue
                )
            }
            var dims = SIMD4<UInt32>(UInt32(shape.m), UInt32(shape.n), UInt32(shape.k), 0)
            encoder.setComputePipelineState(pso)
            encoder.setBuffer(a, offset: 0, index: 0)
            encoder.setBuffer(weights.packedQ4, offset: 0, index: 1)
            encoder.setBuffer(weights.scales, offset: 0, index: 2)
            encoder.setBuffer(weights.zeros, offset: 0, index: 3)
            encoder.setBuffer(c, offset: 0, index: 4)
            unsafe encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: shape.n / 64, height: shape.m / 64, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        /// Encodes a zero-MSL Direct Apple AIR fused online-softmax FlashAttention (`headDim = 32`).
        public func encodeFlashAttention(
            into encoder: any MTLComputeCommandEncoder,
            q: any MTLBuffer,
            k: any MTLBuffer,
            v: any MTLBuffer,
            o: any MTLBuffer,
            spec: FlashAttentionSpec
        ) throws {
            guard spec.seqLen > 0 else {
                throw DispatchError.invalidDimensions("seqLen must be positive")
            }
            let fnName = spec.causal ? "basalt_air_flash_attn_causal" : "basalt_air_flash_attn_full"
            let pso = try pipeline(cacheKey: fnName, functionName: fnName) {
                AGXDirectAIRGEMM.emitFlashAttention(name: fnName, causal: spec.causal)
            }
            var dims = SIMD4<UInt32>(UInt32(spec.seqLen), 32, spec.causal ? 1 : 0, 0)
            var sc = spec.scale
            encoder.setComputePipelineState(pso)
            encoder.setBuffer(q, offset: 0, index: 0)
            encoder.setBuffer(k, offset: 0, index: 1)
            encoder.setBuffer(v, offset: 0, index: 2)
            encoder.setBuffer(o, offset: 0, index: 3)
            unsafe encoder.setBytes(&dims, length: MemoryLayout<SIMD4<UInt32>>.size, index: 4)
            unsafe encoder.setBytes(&sc, length: MemoryLayout<Float>.size, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: spec.seqLen, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        }

        private func validateBlocked64x64(_ shape: MatrixShape) throws {
            guard shape.m > 0, shape.n > 0, shape.k > 0,
                shape.m % 64 == 0, shape.n % 64 == 0, shape.k % 32 == 0
            else {
                throw DispatchError.invalidDimensions(
                    "expected M%64==0, N%64==0, K%32==0; got (\(shape.m), \(shape.n), \(shape.k))"
                )
            }
        }

        private static func assembleAIRToMetallib(ir: String) throws -> Data {
            let fm = FileManager.default
            let workDir = fm.temporaryDirectory.appendingPathComponent("basalt-air-\(UUID().uuidString)")
            defer { try? fm.removeItem(at: workDir) }
            try fm.createDirectory(at: workDir, withIntermediateDirectories: true)
            let llFile = workDir.appendingPathComponent("kernel.ll")
            let airFile = workDir.appendingPathComponent("kernel.air")
            let libFile = workDir.appendingPathComponent("kernel.metallib")
            try ir.write(to: llFile, atomically: true, encoding: .utf8)
            try runXcrun(["--sdk", "macosx", "metal", "-c", llFile.path, "-o", airFile.path])
            try runXcrun(["--sdk", "macosx", "metallib", airFile.path, "-o", libFile.path])
            return try Data(contentsOf: libFile)
        }

        private static func runXcrun(_ args: [String]) throws {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
            proc.arguments = args
            let errPipe = Pipe()
            proc.standardError = errPipe
            try proc.run()
            let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            guard proc.terminationStatus == 0 else {
                let msg = String(decoding: errData, as: UTF8.self)
                throw DispatchError.toolchainFailed("xcrun \(args.joined(separator: " ")) failed: \(msg)")
            }
        }
    }
#endif
