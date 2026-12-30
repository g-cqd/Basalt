#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    import CoreML
    public import Foundation
    public import Metal

    /// 100% public, SIP-safe, App-Store-safe Apple Neural Engine coprocessor orchestrator uniting
    /// `CoreMLZeroCopySurface`, `CoreMLComputePlanGate`, and `CoreMLModelCache` (zero private APIs,
    /// works cleanly under `traits: []` in Hardened Runtime / `Ask`).
    public final class CoreMLANECoProcessor: Sendable {
        /// Parallel / specialized workload classes eligible for public Core ML ANE offload.
        public enum WorkloadRole: String, Sendable, Equatable, CaseIterable {
            case channelSplitFFN
            case moeSharedExpert
            case visionEncoder
            case neuralConductor
            case lowPowerShortPrompt
        }

        /// Apple Silicon SKU tier for roofline routing.
        public enum SiliconTier: String, Sendable, Equatable, CaseIterable {
            case base
            case pro
            case max
            case ultra
        }

        /// Deterministic hardware placement decision returned by `route(...)`.
        public enum RooflineDecision: Sendable, Equatable {
            case offloadToANE(share: Double)
            case keepOnGPU(reason: String)
        }

        /// Inputs to the M1–M6 hardware roofline router.
        public struct RooflineContext: Sendable, Equatable {
            public let role: WorkloadRole
            public let chipGeneration: Int
            public let tier: SiliconTier
            public let sequenceLength: Int
            public let contextLength: Int
            public let weightBytes: Int64
            public let lowPowerMode: Bool

            public init(
                role: WorkloadRole,
                chipGeneration: Int,
                tier: SiliconTier,
                sequenceLength: Int,
                contextLength: Int = 0,
                weightBytes: Int64 = 0,
                lowPowerMode: Bool = false
            ) {
                self.role = role
                self.chipGeneration = chipGeneration
                self.tier = tier
                self.sequenceLength = sequenceLength
                self.contextLength = contextLength
                self.weightBytes = weightBytes
                self.lowPowerMode = lowPowerMode
            }
        }

        /// A verified, admitted `.mlmodelc` artifact ready for zero-copy ANE execution.
        public struct PreparedWorkload: Sendable {
            public let key: String
            public let role: WorkloadRole
            public let compiledModelURL: URL
            public let planReport: CoreMLComputePlanGate.PlanReport
            public let canaryReport: CoreMLComputePlanGate.CanaryReport
        }

        /// Outcome of `admitAndCache(...)`: either an admitted ANE workload or a fail-closed GPU fallback.
        public enum AdmissionOutcome: Sendable {
            case admitted(PreparedWorkload)
            case fallbackToGPU(reason: String)
        }

        /// Maximum single-stage ANE weight budget (176 MiB, well below macOS 512 MiB cliff).
        public static let maxStageWeightBytes: Int64 = 176 << 20

        public let cache: CoreMLModelCache
        public let chipIdentifier: String
        public let minimumWeightedANECoverage: Double
        public let defaultCanaryTolerance: Double

        public init(
            cache: CoreMLModelCache = CoreMLModelCache(),
            chipIdentifier: String = CoreMLANECoProcessor.detectChipIdentifier(),
            minimumWeightedANECoverage: Double = 0.95,
            defaultCanaryTolerance: Double = 1e-2
        ) {
            self.cache = cache
            self.chipIdentifier = chipIdentifier
            self.minimumWeightedANECoverage = minimumWeightedANECoverage
            self.defaultCanaryTolerance = defaultCanaryTolerance
        }

        /// Infers a stable chip identifier string from the default Metal device name (public API only).
        public static func detectChipIdentifier() -> String {
            MTLCreateSystemDefaultDevice()?.name ?? "apple-silicon"
        }

        /// Pure M1–M6 GPU || ANE roofline placement policy:
        /// - Rejects `S < 4` for transformer FFN / MoE / short-prompt roles (IOKit `0xe00002c2` & DRAM-bound).
        /// - Rejects stages exceeding `maxStageWeightBytes` (176 MiB).
        /// - Always offloads SRAM-resident `neuralConductor` (`256×256`) and spatial `visionEncoder`.
        /// - Scales `channelSplitFFN` share from `0.625` (M1/M2 Base/Pro) down to `0.18–0.25` (M5/M6).
        /// - Offloads `lowPowerShortPrompt` only in low-power mode for `256 ... 2048` tokens (68–81% GPU energy).
        public static func route(_ ctx: RooflineContext) -> RooflineDecision {
            if ctx.weightBytes > maxStageWeightBytes {
                return .keepOnGPU(reason: "weight stage \(ctx.weightBytes)B exceeds 176 MiB ANE ceiling")
            }
            switch ctx.role {
                case .neuralConductor:
                    return .offloadToANE(share: 1.0)
                case .visionEncoder:
                    return ctx.sequenceLength >= 1
                        ? .offloadToANE(share: 1.0)
                        : .keepOnGPU(reason: "empty vision input")
                case .moeSharedExpert:
                    guard ctx.sequenceLength >= CoreMLZeroCopySurface.minimumDecodeWidth else {
                        return .keepOnGPU(reason: "decode S < 4 stays on AGX GPU to avoid 0xe00002c2")
                    }
                    return .offloadToANE(share: 1.0)
                case .lowPowerShortPrompt:
                    guard ctx.lowPowerMode else {
                        return .keepOnGPU(reason: "high-power mode prefers AGX GPU for dense prefill")
                    }
                    guard ctx.sequenceLength >= 256, ctx.sequenceLength <= 2_048,
                        ctx.contextLength <= 2_048
                    else {
                        return .keepOnGPU(reason: "prompt outside 256..2048 ANE energy sweet spot")
                    }
                    return .offloadToANE(share: 1.0)
                case .channelSplitFFN:
                    guard ctx.sequenceLength >= CoreMLZeroCopySurface.minimumDecodeWidth else {
                        return .keepOnGPU(reason: "decode S < 4 stays on AGX GPU")
                    }
                    let share = channelSplitShare(
                        chipGeneration: ctx.chipGeneration, tier: ctx.tier)
                    guard share >= 0.10 else {
                        return .keepOnGPU(reason: "ANE roofline share below 10% threshold")
                    }
                    return .offloadToANE(share: share)
            }
        }

        private static func channelSplitShare(chipGeneration: Int, tier: SiliconTier) -> Double {
            switch chipGeneration {
                case ...2:
                    switch tier {
                        case .base, .pro: return 0.625
                        case .max, .ultra: return 0.45
                    }
                case 3, 4:
                    switch tier {
                        case .base, .pro: return 0.50
                        case .max: return 0.35
                        case .ultra: return 0.25
                    }
                default:
                    switch tier {
                        case .base, .pro: return 0.25
                        case .max, .ultra: return 0.18
                    }
            }
        }

        /// Allocates a paired `(input, output)` zero-copy `CoreMLZeroCopySurface` sharing physical
        /// `IOSurface` pages between Metal and Core ML ANE, enforcing `S >= 4` padding when requested.
        public func makeZeroCopyPair(
            inputChannels: Int,
            outputChannels: Int,
            sequence: Int,
            device: any MTLDevice,
            padDecodeFloor: Bool = true
        ) throws(CoreMLANEError) -> (input: CoreMLZeroCopySurface, output: CoreMLZeroCopySurface) {
            let effectiveS =
                padDecodeFloor
                ? Swift.max(CoreMLZeroCopySurface.minimumDecodeWidth, (sequence + 3) & ~3)
                : sequence
            let input = try CoreMLZeroCopySurface(
                channels: inputChannels, sequence: effectiveS, device: device)
            let output = try CoreMLZeroCopySurface(
                channels: outputChannels, sequence: effectiveS, device: device)
            return (input, output)
        }

        /// Compiles (or looks up) an `.mlmodelc` in `cache`, verifies its `MLComputePlan` ANE weighted-op
        /// coverage, and runs a 1-token dense numerical canary against a CPU/Metal reference oracle.
        /// Any failure (silent CPU fallback, QDQ corruption, disk pressure, compile failure) fails closed
        /// and returns `.fallbackToGPU(reason:)` without crashing or corrupting inference.
        public func admitAndCache(
            role: WorkloadRole,
            modelDigest: String,
            graphTag: String,
            mlpackageURL: URL,
            estimatedModelBytes: Int64 = 0,
            canaryTolerance: Double? = nil,
            runCanary: @Sendable (URL) async throws -> (observed: [Float], reference: [Float])
        ) async -> AdmissionOutcome {
            let key = CoreMLModelCache.cacheKey(
                modelDigest: modelDigest,
                graphTag: "\(role.rawValue)-\(graphTag)",
                chipIdentifier: chipIdentifier)
            let compiledURL: URL
            do {
                compiledURL = try await cache.loadOrCompile(
                    key: key, mlpackageURL: mlpackageURL, estimatedModelBytes: estimatedModelBytes)
            } catch {
                return .fallbackToGPU(reason: "CoreML compile/cache failed: \(error)")
            }
            return await verifyCompiledBundle(
                key: key,
                role: role,
                compiledURL: compiledURL,
                canaryTolerance: canaryTolerance,
                inspectPlan: { url throws(CoreMLANEError) in
                    try await CoreMLComputePlanGate.inspectAndVerify(
                        compiledModelURL: url,
                        configuration: CoreMLComputePlanGate.aneConfiguration(),
                        minimumWeightedCoverage: self.minimumWeightedANECoverage)
                },
                runCanary: runCanary)
        }

        /// Deterministic admission gate accepting injectable plan/canary evaluators for unit testing
        /// and offline verification without requiring a live `.mlpackage` compile.
        public func verifyCompiledBundle(
            key: String,
            role: WorkloadRole,
            compiledURL: URL,
            canaryTolerance: Double? = nil,
            inspectPlan: @Sendable (URL) async throws(CoreMLANEError) -> CoreMLComputePlanGate.PlanReport,
            runCanary: @Sendable (URL) async throws -> (observed: [Float], reference: [Float])
        ) async -> AdmissionOutcome {
            let planReport: CoreMLComputePlanGate.PlanReport
            do {
                planReport = try await inspectPlan(compiledURL)
                try CoreMLComputePlanGate.validate(
                    report: planReport, minimumWeightedCoverage: minimumWeightedANECoverage)
            } catch {
                return .fallbackToGPU(reason: "MLComputePlan rejected: \(error)")
            }
            let tol = canaryTolerance ?? defaultCanaryTolerance
            let canaryReport: CoreMLComputePlanGate.CanaryReport
            do {
                let (observed, reference) = try await runCanary(compiledURL)
                canaryReport = try CoreMLComputePlanGate.verifyCanary(
                    observed: observed, reference: reference, tolerance: tol)
            } catch {
                return .fallbackToGPU(reason: "1-token numerical canary failed: \(error)")
            }
            return .admitted(
                PreparedWorkload(
                    key: key,
                    role: role,
                    compiledModelURL: compiledURL,
                    planReport: planReport,
                    canaryReport: canaryReport))
        }
    }
#endif
