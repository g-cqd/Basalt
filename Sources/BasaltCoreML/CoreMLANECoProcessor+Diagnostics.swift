#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    internal import CoreML

    extension CoreMLANECoProcessor {
        /// Deterministic canonical ordering of all five `WorkloadRole`s used by diagnostic tables.
        private static let canonicalWorkloadRoles: [WorkloadRole] = [
            .channelSplitFFN,
            .moeSharedExpert,
            .visionEncoder,
            .neuralConductor,
            .lowPowerShortPrompt
        ]

        /// Evaluates the roofline placement decision for every `WorkloadRole` in canonical order on this
        /// co-processor's Apple Silicon chip for `sequenceLength` and `lowPowerMode`.
        public func workloadDecisionTable(
            sequenceLength: Int,
            lowPowerMode: Bool = false
        ) -> [(role: WorkloadRole, decision: RooflineDecision)] {
            let (gen, tier) = Self.parseHostChip(from: chipIdentifier)
            return Self.canonicalWorkloadRoles.map { role in
                let ctx = RooflineContext(
                    role: role,
                    chipGeneration: gen,
                    tier: tier,
                    sequenceLength: sequenceLength,
                    contextLength: sequenceLength,
                    lowPowerMode: lowPowerMode)
                return (role: role, decision: Self.route(ctx))
            }
        }

        /// Formats a single `RooflineDecision` as a concise diagnostic token:
        /// `"ane(62%)"`, `"ane(100%)"`, or `"gpu(<reason>)"`.
        public static func formatDecision(_ decision: RooflineDecision) -> String {
            switch decision {
                case .offloadToANE(let share):
                    let scaled = (share * 100.0).rounded(.down)
                    let pct = scaled.isFinite ? Int(Swift.max(0.0, Swift.min(100.0, scaled))) : 0
                    return "ane(\(pct)%)"
                case .keepOnGPU(let reason):
                    return "gpu(\(reason))"
            }
        }
    }
#endif
