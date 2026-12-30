#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    internal import CoreML
    public import Foundation
    public import Metal

    extension CoreMLProgramBuilder {
        /// Shape specification for compiling & executing a full 3-projection FP16 SwiGLU FFN `.mlpackage`:
        /// `y = conv(mul(mul(gate, sigmoid(gate)), up), W_down)` on `[1, hidden, 1, S_pad]`.
        public struct SwiGLUSpec: Sendable, Equatable {
            public let hiddenDimension: Int
            public let intermediateDimension: Int
            public let sequenceLength: Int

            /// Spatial width padded to `>= 4` and a multiple of `4` (avoids M5 / macOS 27 IOKit `0xe00002c2`).
            public var paddedSequence: Int {
                let floored = Swift.max(CoreMLZeroCopySurface.minimumDecodeWidth, sequenceLength)
                return ((floored + 3) / 4) * 4
            }

            public init(hiddenDimension: Int, intermediateDimension: Int, sequenceLength: Int) {
                self.hiddenDimension = hiddenDimension
                self.intermediateDimension = intermediateDimension
                self.sequenceLength = sequenceLength
            }
        }

        /// Writes a valid CoreML Spec v7 3-projection SwiGLU FFN `.mlpackage` at `packageURL`, packing
        /// `W_gate`, `W_up`, and `W_down` into a single multi-chunk `MILBlob v2` (`weight.bin`) with
        /// 64-byte aligned chunk headers and exact per-tensor offsets.
        public static func writeSwiGLUFFNPackage(
            at packageURL: URL,
            spec: SwiGLUSpec,
            gateWeightsFP16: [UInt16],
            upWeightsFP16: [UInt16],
            downWeightsFP16: [UInt16]
        ) throws(CoreMLANEError) {
            let (hidden, inter) = (spec.hiddenDimension, spec.intermediateDimension)
            guard hidden >= 1, inter >= 1,
                gateWeightsFP16.count == inter * hidden,
                upWeightsFP16.count == inter * hidden,
                downWeightsFP16.count == hidden * inter
            else {
                throw .invalidShape(channels: inter, sequence: spec.sequenceLength)
            }

            let (blobBytes, offsets) = CoreMLSpecV7Encoder.packMultiMILBlobV2(
                fp16Tensors: [gateWeightsFP16, upWeightsFP16, downWeightsFP16])
            let modelData = CoreMLSpecV7Encoder.encodeSwiGLUFFNModel(
                hidden: hidden,
                intermediate: inter,
                sequence: spec.paddedSequence,
                weightOffsets: (gate: offsets[0], up: offsets[1], down: offsets[2]))

            let fm = FileManager.default
            let dataDir =
                packageURL
                .appendingPathComponent("Data", isDirectory: true)
                .appendingPathComponent("com.apple.CoreML", isDirectory: true)
            let weightsDir = dataDir.appendingPathComponent("weights", isDirectory: true)
            do {
                if fm.fileExists(atPath: packageURL.path) { try fm.removeItem(at: packageURL) }
                try fm.createDirectory(at: weightsDir, withIntermediateDirectories: true)
                try modelData.write(to: dataDir.appendingPathComponent("model.mlmodel"), options: .atomic)
                try blobBytes.write(to: weightsDir.appendingPathComponent("weight.bin"), options: .atomic)
                try Data(CoreMLSpecV7Encoder.manifestJSON().utf8)
                    .write(
                        to: packageURL.appendingPathComponent("Manifest.json"), options: .atomic)
            } catch {
                throw .cacheDirectoryUnavailable("failed writing SwiGLU .mlpackage: \(error.localizedDescription)")
            }
        }

        /// Compiles a 3-projection SwiGLU FFN `.mlpackage` via public `MLModel.compileModel(at:)`
        /// (reusing `cache.lookup(key:)` when cached), verifies `MLComputePlan` ANE op support across all
        /// 3 weighted convolutions, and validates a live zero-copy `CoreMLZeroCopySurface` canary against
        /// `canary.reference` (row-major `[S, hidden]` FP32 matching `CoreMLDynamicFFN.evaluateReferenceSwiGLU`).
        public static func compileAndCacheSwiGLU(
            packageURL: URL,
            spec: SwiGLUSpec,
            cacheKey: String,
            cache: CoreMLModelCache,
            device: any MTLDevice,
            canary: (rowMajorInput: [Float], rowMajorReference: [Float], maxRelativeL2: Double)
        ) async throws(CoreMLANEError) -> (compiledURL: URL, report: AdmissionReport) {
            let compiledURL = try await cache.loadOrCompile(key: cacheKey, mlpackageURL: packageURL)
            let cfg = CoreMLComputePlanGate.aneConfiguration()
            let (planReport, aneSupportedAll) = try await inspectPlanWithANESupport(
                compiledModelURL: compiledURL, configuration: cfg)

            let observedRowMajor = try await runZeroCopySwiGLU(
                compiledModelURL: compiledURL,
                spec: spec,
                device: device,
                rowMajorInputFP32: canary.rowMajorInput)
            let canaryReport = try CoreMLComputePlanGate.verifyCanary(
                observed: observedRowMajor,
                reference: canary.rowMajorReference,
                tolerance: canary.maxRelativeL2)
            return (
                compiledURL,
                AdmissionReport(
                    planReport: planReport,
                    canaryReport: canaryReport,
                    aneSupportedForAllWeightedOps: aneSupportedAll)
            )
        }

        /// Executes a compiled SwiGLU FFN `.mlmodelc` on a live zero-copy `CoreMLZeroCopySurface`
        /// (`CVPixelBuffer ↔ MLMultiArray ↔ MTLBuffer`), accepting and returning row-major `[S, hidden]` FP32.
        public static func runZeroCopySwiGLU(
            compiledModelURL: URL,
            spec: SwiGLUSpec,
            device: any MTLDevice,
            rowMajorInputFP32: [Float]
        ) async throws(CoreMLANEError) -> [Float] {
            let (hidden, seq) = (spec.hiddenDimension, spec.sequenceLength)
            guard rowMajorInputFP32.count == seq * hidden else {
                throw .invalidShape(channels: hidden, sequence: seq)
            }
            // Transpose row-major [S, hidden] -> channel-major [hidden, S] for width-axis `[1, hidden, 1, S_pad]`.
            var cmInput = [Float](repeating: 0, count: hidden * seq)
            for s in 0 ..< seq {
                for h in 0 ..< hidden { cmInput[h * seq + s] = rowMajorInputFP32[s * hidden + h] }
            }
            let cmOut = try await runZeroCopyPrediction(
                compiledModelURL: compiledModelURL,
                spec: ConvSpec(inChannels: hidden, outChannels: hidden, sequenceLength: seq),
                device: device,
                inputChannelMajorFP32: cmInput)
            var rowMajorOut = [Float](repeating: 0, count: seq * hidden)
            for s in 0 ..< seq {
                for h in 0 ..< hidden { rowMajorOut[s * hidden + h] = cmOut[h * seq + s] }
            }
            return rowMajorOut
        }
    }
#endif
