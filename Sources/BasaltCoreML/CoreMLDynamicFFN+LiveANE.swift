#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    public import Foundation
    public import Metal

    extension CoreMLDynamicFFN {
        /// Packed FP16 (ANE) + FP32 (canary oracle) weight bundle for one 3-projection SwiGLU FFN layer.
        public struct SwiGLUWeights: Sendable {
            public let gateFP16: [UInt16]
            public let upFP16: [UInt16]
            public let downFP16: [UInt16]
            public let gateFP32: [Float]
            public let upFP32: [Float]
            public let downFP32: [Float]

            public init(
                gateFP16: [UInt16],
                upFP16: [UInt16],
                downFP16: [UInt16],
                gateFP32: [Float],
                upFP32: [Float],
                downFP32: [Float]
            ) {
                self.gateFP16 = gateFP16
                self.upFP16 = upFP16
                self.downFP16 = downFP16
                self.gateFP32 = gateFP32
                self.upFP32 = upFP32
                self.downFP32 = downFP32
            }

            /// Convenience initializer converting row-major FP32 weights to FP16 bit patterns automatically.
            public init(gateFP32: [Float], upFP32: [Float], downFP32: [Float]) {
                self.gateFP16 = gateFP32.map { Float16($0).bitPattern }
                self.upFP16 = upFP32.map { Float16($0).bitPattern }
                self.downFP16 = downFP32.map { Float16($0).bitPattern }
                self.gateFP32 = gateFP32
                self.upFP32 = upFP32
                self.downFP32 = downFP32
            }
        }

        /// Admitted, compiled, and cached live Core ML ANE SwiGLU FFN stage ready for zero-copy execution.
        public struct PreparedLiveSwiGLU: Sendable, Equatable {
            public let compiledModelURL: URL
            public let cacheKey: String
            public let spec: CoreMLProgramBuilder.SwiGLUSpec
            public let admissionReport: CoreMLProgramBuilder.AdmissionReport
            public let wasCacheHit: Bool

            public var planReport: CoreMLComputePlanGate.PlanReport { admissionReport.planReport }
            public var canaryReport: CoreMLComputePlanGate.CanaryReport { admissionReport.canaryReport }
            public var aneSupportedForAllWeightedOps: Bool { admissionReport.aneSupportedForAllWeightedOps }
        }

        /// Single-call SIP-safe live ANE SwiGLU FFN preparation pipeline:
        /// 1. Computes deterministic SHA-256 `cacheKey(modelDigest:layerIndex:)` and `S_pad >= 4` spec.
        /// 2. Generates a deterministic non-zero canary input and FP32 oracle via `evaluateReferenceSwiGLU`.
        /// 3. On cache miss, emits a temporary CoreML Spec v7 `.mlpackage` (`MILBlob v2`) and cleans it up.
        /// 4. Compiles via public `MLModel.compileModel(at:)`, stores atomically in `cache`, verifies
        ///    `MLComputePlan` reports 3 weighted convolutions, and validates the live canary within
        ///    `config.maximumCanaryL2`.
        public func prepareLiveSwiGLU(
            modelDigest: String,
            layerIndex: Int,
            weights: SwiGLUWeights,
            cache: CoreMLModelCache,
            device: any MTLDevice
        ) async throws(CoreMLANEError) -> PreparedLiveSwiGLU {
            let aneC = config.aneChannels
            guard aneC > 0 else {
                throw .invalidShape(channels: aneC, sequence: config.sequenceLength)
            }
            let key = cacheKey(modelDigest: modelDigest, layerIndex: layerIndex)
            let spec = CoreMLProgramBuilder.SwiGLUSpec(
                hiddenDimension: config.hiddenDimension,
                intermediateDimension: aneC,
                sequenceLength: config.sequenceLength)

            let canaryInput = CoreMLComputePlanGate.deterministicDenseCanaryInput(
                count: config.sequenceLength * config.hiddenDimension)
            let canaryReference = try evaluateReferenceSwiGLU(
                input: canaryInput,
                gateWeights: weights.gateFP32,
                upWeights: weights.upFP32,
                downWeights: weights.downFP32)

            let wasCacheHit = cache.lookup(key: key) != nil
            let tempRoot = FileManager.default.temporaryDirectory
                .appendingPathComponent("basalt-live-swiglu-\(UUID().uuidString)", isDirectory: true)
            let pkgURL = tempRoot.appendingPathComponent("swiglu_L\(layerIndex).mlpackage", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: tempRoot) }

            if !wasCacheHit {
                try CoreMLProgramBuilder.writeSwiGLUFFNPackage(
                    at: pkgURL,
                    spec: spec,
                    gateWeightsFP16: weights.gateFP16,
                    upWeightsFP16: weights.upFP16,
                    downWeightsFP16: weights.downFP16)
            }

            let (compiledURL, report) = try await CoreMLProgramBuilder.compileAndCacheSwiGLU(
                packageURL: pkgURL,
                spec: spec,
                cacheKey: key,
                cache: cache,
                device: device,
                canary: (
                    rowMajorInput: canaryInput,
                    rowMajorReference: canaryReference,
                    maxRelativeL2: Double(config.maximumCanaryL2)
                ))

            guard report.planReport.weightedOperations == 3 else {
                throw .computePlanRejected(
                    aneCoverage: report.planReport.weightedANECoverage,
                    reason:
                        "expected 3 weighted SwiGLU convolutions, found \(report.planReport.weightedOperations)"
                )
            }

            return PreparedLiveSwiGLU(
                compiledModelURL: compiledURL,
                cacheKey: key,
                spec: spec,
                admissionReport: report,
                wasCacheHit: wasCacheHit)
        }

        /// Executes an already-prepared live Core ML ANE SwiGLU stage over a zero-copy
        /// `CoreMLZeroCopySurface` (`CVPixelBuffer ↔ MLMultiArray ↔ MTLBuffer`), returning valid
        /// row-major `[config.sequenceLength * config.hiddenDimension]` FP32 output.
        public func executeLiveSwiGLU(
            prepared: PreparedLiveSwiGLU,
            rowMajorInputFP32: [Float],
            device: any MTLDevice
        ) async throws(CoreMLANEError) -> [Float] {
            let expectedCount = config.sequenceLength * config.hiddenDimension
            guard prepared.spec.hiddenDimension == config.hiddenDimension,
                prepared.spec.sequenceLength == config.sequenceLength,
                rowMajorInputFP32.count == expectedCount
            else {
                throw .invalidShape(channels: config.hiddenDimension, sequence: config.sequenceLength)
            }
            return try await CoreMLProgramBuilder.runZeroCopySwiGLU(
                compiledModelURL: prepared.compiledModelURL,
                spec: prepared.spec,
                device: device,
                rowMajorInputFP32: rowMajorInputFP32)
        }
    }
#endif
