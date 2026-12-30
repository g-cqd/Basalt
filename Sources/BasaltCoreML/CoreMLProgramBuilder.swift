#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    internal import CoreML
    public import Foundation
    public import Metal

    /// 100% public, zero-private-API CoreML Specification v7 `MILSpec.Program` (`.mlpackage`) writer,
    /// compiler, and live zero-copy executor.
    ///
    /// Emits a valid CoreML `.mlpackage` (`Manifest.json` + `Data/com.apple.CoreML/model.mlmodel` +
    /// `Data/com.apple.CoreML/weights/weight.bin`) via `CoreMLSpecV7Encoder`, compiles via public
    /// `MLModel.compileModel(at:)`, caches atomically in `CoreMLModelCache`, inspects hardware placement
    /// via `MLComputePlan` (`macOS 14.4+`), and runs live predictions over `CoreMLZeroCopySurface`
    /// (`CVPixelBuffer ↔ MLMultiArray ↔ MTLBuffer`).
    public enum CoreMLProgramBuilder {
        /// Shape specification for compiling & running a 1×1 FP16 width-axis CoreML program.
        public struct ConvSpec: Sendable, Equatable {
            public let inChannels: Int
            public let outChannels: Int
            public let sequenceLength: Int
            /// Spatial width padded to `>= 4` and multiple of `4`.
            public var paddedSequence: Int {
                let floored = Swift.max(CoreMLZeroCopySurface.minimumDecodeWidth, sequenceLength)
                return ((floored + 3) / 4) * 4
            }

            public init(inChannels: Int, outChannels: Int, sequenceLength: Int) {
                self.inChannels = inChannels
                self.outChannels = outChannels
                self.sequenceLength = sequenceLength
            }
        }

        /// Combined hardware compute-plan + 1-token numerical canary admission report.
        public struct AdmissionReport: Sendable, Equatable {
            public let planReport: CoreMLComputePlanGate.PlanReport
            public let canaryReport: CoreMLComputePlanGate.CanaryReport
            /// True when every weighted op supports `MLNeuralEngineComputeDevice`.
            public let aneSupportedForAllWeightedOps: Bool
        }

        /// Writes a valid CoreML Specification v7 `MLProgram` `.mlpackage` at `packageURL` implementing
        /// a 1×1 FP16 width-axis convolution `y = conv1x1(x, weight)` over `[1, inChannels, 1, S_pad]`
        /// -> `[1, outChannels, 1, S_pad]`.
        public static func writeConv1x1Package(
            at packageURL: URL,
            spec: ConvSpec,
            weightsFP16: [UInt16]
        ) throws(CoreMLANEError) {
            guard spec.inChannels >= 1, spec.outChannels >= 1,
                weightsFP16.count == spec.outChannels * spec.inChannels
            else {
                throw .invalidShape(channels: spec.outChannels, sequence: spec.sequenceLength)
            }
            let weightBytes = CoreMLSpecV7Encoder.packMILBlobV2(fp16: weightsFP16)
            let modelData = CoreMLSpecV7Encoder.encodeConv1x1Model(
                inChannels: spec.inChannels,
                outChannels: spec.outChannels,
                sequence: spec.paddedSequence)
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
                try weightBytes.write(to: weightsDir.appendingPathComponent("weight.bin"), options: .atomic)
                try Data(CoreMLSpecV7Encoder.manifestJSON().utf8)
                    .write(
                        to: packageURL.appendingPathComponent("Manifest.json"), options: .atomic)
            } catch {
                throw .cacheDirectoryUnavailable("failed writing .mlpackage: \(error.localizedDescription)")
            }
        }

        /// Compiles `packageURL` via public `MLModel.compileModel(at:)` (reusing `cache.lookup(key:)` if
        /// already cached), stores atomically in `cache`, inspects live `MLComputePlan` (`macOS 14.4+`),
        /// and validates a 1-token numerical canary against `referenceOutput`.
        public static func compileAndCache(
            packageURL: URL,
            spec: ConvSpec,
            cacheKey: String,
            cache: CoreMLModelCache,
            device: any MTLDevice,
            canary: (input: [Float], reference: [Float], maxRelativeL2: Double)
        ) async throws(CoreMLANEError) -> (compiledURL: URL, report: AdmissionReport) {
            let compiledURL = try await cache.loadOrCompile(key: cacheKey, mlpackageURL: packageURL)
            let cfg = CoreMLComputePlanGate.aneConfiguration()
            let (planReport, aneSupportedAll) = try await inspectPlanWithANESupport(
                compiledModelURL: compiledURL, configuration: cfg)
            let observed = try await runZeroCopyPrediction(
                compiledModelURL: compiledURL,
                spec: spec,
                device: device,
                inputChannelMajorFP32: canary.input)
            let canaryReport = try CoreMLComputePlanGate.verifyCanary(
                observed: observed, reference: canary.reference, tolerance: canary.maxRelativeL2)
            return (
                compiledURL,
                AdmissionReport(
                    planReport: planReport,
                    canaryReport: canaryReport,
                    aneSupportedForAllWeightedOps: aneSupportedAll)
            )
        }

        /// Runs a live `MLModel.prediction` directly on a zero-copy `CoreMLZeroCopySurface`
        /// (`CVPixelBuffer ↔ MLMultiArray ↔ MTLBuffer`) and returns channel-major `[outChannels, S]` FP32.
        public static func runZeroCopyPrediction(
            compiledModelURL: URL,
            spec: ConvSpec,
            device: any MTLDevice,
            inputChannelMajorFP32: [Float]
        ) async throws(CoreMLANEError) -> [Float] {
            let (inC, outC, seq, sPad) = (spec.inChannels, spec.outChannels, spec.sequenceLength, spec.paddedSequence)
            guard inputChannelMajorFP32.count == inC * seq else {
                throw .invalidShape(channels: inC, sequence: seq)
            }
            let inSurface = try CoreMLZeroCopySurface(channels: inC, sequence: sPad, device: device)
            var packedIn = [UInt16](repeating: 0, count: inC * sPad)
            for c in 0 ..< inC {
                for s in 0 ..< seq {
                    packedIn[c * sPad + s] = Float16(inputChannelMajorFP32[c * seq + s]).bitPattern
                }
            }
            try inSurface.writeChannelMajorFP16(packedIn)

            let outArray: MLMultiArray
            do {
                let model = try MLModel(
                    contentsOf: compiledModelURL, configuration: CoreMLComputePlanGate.aneConfiguration())
                let provider = try MLDictionaryFeatureProvider(dictionary: [
                    "x": MLFeatureValue(multiArray: inSurface.multiArray)
                ])
                let result = try await model.prediction(from: provider)
                guard let y = result.featureValue(for: "y")?.multiArrayValue else {
                    throw CoreMLANEError.compilationFailed("missing output feature 'y'")
                }
                outArray = y
            } catch let err as CoreMLANEError {
                throw err
            } catch {
                throw .compilationFailed("MLModel prediction failed: \(error.localizedDescription)")
            }

            var out = [Float](repeating: 0, count: outC * seq)
            for c in 0 ..< outC {
                for s in 0 ..< seq {
                    let idx: [NSNumber] = [
                        NSNumber(value: 0), NSNumber(value: c), NSNumber(value: 0), NSNumber(value: s)
                    ]
                    out[c * seq + s] = outArray[idx].floatValue
                }
            }
            return out
        }

        private static func inspectPlanWithANESupport(
            compiledModelURL: URL,
            configuration: MLModelConfiguration
        ) async throws(CoreMLANEError) -> (CoreMLComputePlanGate.PlanReport, Bool) {
            let plan: MLComputePlan
            do {
                plan = try await MLComputePlan.load(contentsOf: compiledModelURL, configuration: configuration)
            } catch {
                throw .compilationFailed("MLComputePlan.load failed: \(error.localizedDescription)")
            }
            guard case .program(let program) = plan.modelStructure else {
                throw .computePlanRejected(aneCoverage: 0, reason: "compiled artifact is not an MLProgram")
            }
            var total = 0
            var anePref = 0
            var weighted = 0
            var aneWeighted = 0
            var aneSupportedWeighted = 0
            var cpuOps: [String] = []
            var gpuOps: [String] = []
            for (_, fn) in program.functions {
                for op in fn.block.operations {
                    total += 1
                    let name = op.operatorName
                    let isWeighted = name.hasSuffix("conv") || name.hasSuffix("matmul") || name.hasSuffix("linear")
                    if isWeighted { weighted += 1 }
                    guard let usage = plan.deviceUsage(for: op) else { continue }
                    if isWeighted
                        && usage.supported.contains(where: {
                            if case .neuralEngine = $0 { return true }
                            return false
                        })
                    {
                        aneSupportedWeighted += 1
                    }
                    switch usage.preferred {
                        case .neuralEngine:
                            anePref += 1
                            if isWeighted { aneWeighted += 1 }
                        case .cpu:
                            if isWeighted { cpuOps.append(name) }
                        case .gpu:
                            if isWeighted { gpuOps.append(name) }
                        @unknown default:
                            if isWeighted { cpuOps.append(name) }
                    }
                }
            }
            let report = CoreMLComputePlanGate.PlanReport(
                totalOperations: total, anePreferredOperations: anePref,
                weightedOperations: weighted, anePreferredWeightedOperations: aneWeighted,
                cpuFallbackOperations: cpuOps, gpuFallbackOperations: gpuOps)
            return (report, weighted > 0 && aneSupportedWeighted == weighted)
        }
    }
#endif
