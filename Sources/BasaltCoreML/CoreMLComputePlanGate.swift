#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    public import CoreML
    public import Foundation

    /// Public `MLComputePlan` (`macOS 14.4+`) placement gate and 1-token dense numerical canary verifier
    /// for SIP-safe Core ML Apple Neural Engine execution.
    ///
    /// Prevents two critical silent failure modes observed on macOS 15–27:
    /// 1. **Silent CPU/GPU fallback:** Core ML can accept `computeUnits = .cpuAndNeuralEngine` yet still
    ///    schedule grouped-scale convolutions or unsupported ops onto `MLCPUComputeDevice` with zero error.
    /// 2. **Silent numerical corruption:** Compiler bugs (such as unequal-scale QDQ multiply or flattened
    ///    scales) return `rc == 0` while producing `> 300%` L2 error or NaNs.
    public enum CoreMLComputePlanGate {
        /// Preferred compute unit configuration for parallel GPU || ANE execution: strictly forbids Core ML
        /// from seizing the AGX GPU while Basalt's Metal kernels run concurrently.
        public static func aneConfiguration() -> MLModelConfiguration {
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndNeuralEngine
            return config
        }

        /// Summary of an `MLComputePlan` inspection over a compiled `.mlmodelc` program.
        public struct PlanReport: Sendable, Equatable {
            public let totalOperations: Int
            public let anePreferredOperations: Int
            public let weightedOperations: Int
            public let anePreferredWeightedOperations: Int
            public let cpuFallbackOperations: [String]
            public let gpuFallbackOperations: [String]

            /// Fraction of heavy weighted operations (`conv`, `matmul`, `linear`) preferring ANE (`0.0 ... 1.0`).
            public var weightedANECoverage: Double {
                guard weightedOperations > 0 else {
                    return totalOperations > 0
                        ? Double(anePreferredOperations) / Double(totalOperations) : 0.0
                }
                return Double(anePreferredWeightedOperations) / Double(weightedOperations)
            }

            public init(
                totalOperations: Int,
                anePreferredOperations: Int,
                weightedOperations: Int,
                anePreferredWeightedOperations: Int,
                cpuFallbackOperations: [String],
                gpuFallbackOperations: [String]
            ) {
                self.totalOperations = totalOperations
                self.anePreferredOperations = anePreferredOperations
                self.weightedOperations = weightedOperations
                self.anePreferredWeightedOperations = anePreferredWeightedOperations
                self.cpuFallbackOperations = cpuFallbackOperations
                self.gpuFallbackOperations = gpuFallbackOperations
            }
        }

        /// Result of running the 1-token dense numerical canary against a CPU/Metal reference oracle.
        public struct CanaryReport: Sendable, Equatable {
            public let relativeL2Error: Double
            public let maxAbsoluteError: Double
            public let nonFiniteCount: Int
            public let tolerance: Double
            public var passed: Bool { nonFiniteCount == 0 && relativeL2Error <= tolerance }
        }

        /// Operator names whose ANE residency determines real throughput (if these fall back to CPU/GPU,
        /// ANE offload provides negative value).
        private static let weightedOpNames: Set<String> = [
            "conv", "conv_transpose", "matmul", "linear", "scaled_dot_product_attention"
        ]

        /// Evaluates a `PlanReport` against `minimumWeightedCoverage` (default `0.95`), throwing
        /// `.computePlanRejected` if Core ML fell back weighted ops to CPU or GPU.
        public static func validate(
            report: PlanReport,
            minimumWeightedCoverage: Double = 0.95
        ) throws(CoreMLANEError) {
            guard report.totalOperations > 0 else {
                throw .computePlanRejected(aneCoverage: 0.0, reason: "empty MLProgram has zero operations")
            }
            let coverage = report.weightedANECoverage
            guard coverage >= minimumWeightedCoverage else {
                let cpuSample = report.cpuFallbackOperations.prefix(4).joined(separator: ", ")
                let gpuSample = report.gpuFallbackOperations.prefix(4).joined(separator: ", ")
                let covScaled = (coverage * 100).rounded()
                let covPct = covScaled.isFinite ? Int(Swift.max(0.0, Swift.min(100.0, covScaled))) : 0
                let minScaled = (minimumWeightedCoverage * 100).rounded()
                let minPct = minScaled.isFinite ? Int(Swift.max(0.0, Swift.min(100.0, minScaled))) : 0
                let detail =
                    "ANE weighted op coverage \(covPct)% < "
                    + "\(minPct)% "
                    + "(cpu=[\(cpuSample)], gpu=[\(gpuSample)])"
                throw .computePlanRejected(aneCoverage: coverage, reason: detail)
            }
        }

        /// Inspects a compiled `.mlmodelc` on disk via Apple's public `MLComputePlan.load` API (`macOS 14.4+`),
        /// verifies ANE op coverage >= `minimumWeightedCoverage`, and returns the full `PlanReport`.
        public static func inspectAndVerify(
            compiledModelURL: URL,
            configuration: MLModelConfiguration = aneConfiguration(),
            minimumWeightedCoverage: Double = 0.95
        ) async throws(CoreMLANEError) -> PlanReport {
            let plan: MLComputePlan
            do {
                plan = try await MLComputePlan.load(
                    contentsOf: compiledModelURL, configuration: configuration)
            } catch {
                throw .compilationFailed("MLComputePlan.load failed: \(error.localizedDescription)")
            }
            guard case .program(let program) = plan.modelStructure else {
                throw .computePlanRejected(
                    aneCoverage: 0.0, reason: "model is not an MLProgram (legacy NeuralNetwork unsupported)")
            }

            var totalOps = 0
            var aneOps = 0
            var weightedOps = 0
            var aneWeightedOps = 0
            var cpuFallbacks: [String] = []
            var gpuFallbacks: [String] = []

            for (_, function) in program.functions {
                for op in function.block.operations {
                    totalOps += 1
                    let opName = op.operatorName
                    let isWeighted = weightedOpNames.contains(opName)
                    if isWeighted { weightedOps += 1 }
                    guard let usage = plan.deviceUsage(for: op) else { continue }
                    switch usage.preferred {
                        case .neuralEngine:
                            aneOps += 1
                            if isWeighted { aneWeightedOps += 1 }
                        case .cpu:
                            if isWeighted { cpuFallbacks.append(opName) }
                        case .gpu:
                            if isWeighted { gpuFallbacks.append(opName) }
                        @unknown default:
                            if isWeighted { cpuFallbacks.append(opName) }
                    }
                }
            }

            let report = PlanReport(
                totalOperations: totalOps,
                anePreferredOperations: aneOps,
                weightedOperations: weightedOps,
                anePreferredWeightedOperations: aneWeightedOps,
                cpuFallbackOperations: cpuFallbacks,
                gpuFallbackOperations: gpuFallbacks)
            try validate(report: report, minimumWeightedCoverage: minimumWeightedCoverage)
            return report
        }

        /// Generates a deterministic, **strictly non-zero dense** FP32 canary vector of length `count`
        /// (avoiding exact zeros that trigger ANE's 1.88× zero-skipping benchmark illusion).
        public static func deterministicDenseCanaryInput(count: Int, seed: UInt64 = 0xB5A1_7A4E_0001) -> [Float] {
            guard count > 0 else { return [] }
            var state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed
            var out = [Float](repeating: 0, count: count)
            for i in 0 ..< count {
                // SplitMix64 step -> [-0.5, -0.05] U [0.05, +0.5] (guaranteed non-zero & finite).
                state &+= 0x9E37_79B9_7F4A_7C15
                var z = state
                z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
                z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
                z = z ^ (z >> 31)
                let unit = Double(z & 0x00FF_FFFF) / Double(0x0100_0000)  // [0, 1)
                let mag = Float(0.05 + 0.45 * unit)
                out[i] = ((z >> 24) & 1) == 0 ? mag : -mag
            }
            return out
        }

        /// Validates ANE canary outputs against the CPU/Metal reference oracle.
        /// Rejects any non-finite value or relative L2 drift exceeding `tolerance` (default `1e-2` = 1%).
        public static func verifyCanary(
            observed: [Float],
            reference: [Float],
            tolerance: Double = 1e-2
        ) throws(CoreMLANEError) -> CanaryReport {
            guard observed.count == reference.count, !observed.isEmpty else {
                throw .canaryFailed(relativeL2: .infinity, nonFiniteCount: 0, tolerance: tolerance)
            }
            var diffSq: Double = 0
            var refSq: Double = 0
            var maxAbs: Double = 0
            var nonFinite = 0
            for i in observed.indices {
                let a = observed[i]
                let b = reference[i]
                guard a.isFinite && b.isFinite else {
                    nonFinite += 1
                    continue
                }
                let d = Double(a) - Double(b)
                diffSq += d * d
                refSq += Double(b) * Double(b)
                let absD = Swift.abs(d)
                if absD > maxAbs { maxAbs = absD }
            }
            let relL2 = diffSq.squareRoot() / (refSq.squareRoot() + 1e-6)
            let report = CanaryReport(
                relativeL2Error: relL2,
                maxAbsoluteError: maxAbs,
                nonFiniteCount: nonFinite,
                tolerance: tolerance)
            guard report.passed else {
                throw .canaryFailed(
                    relativeL2: relL2, nonFiniteCount: nonFinite, tolerance: tolerance)
            }
            return report
        }
    }
#endif
