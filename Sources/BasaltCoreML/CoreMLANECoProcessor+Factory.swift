#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    import CoreML
    public import Foundation
    internal import Metal

    extension CoreMLModelCache {
        /// Canonical persistent directory URL (`~/.cache/basalt/coreml/` with `Library/Caches` fallback).
        public static func defaultDirectoryURL() -> URL {
            defaultCacheDirectory()
        }
    }

    extension CoreMLANECoProcessor {
        /// Parses `(chipGeneration, SiliconTier)` from a public Metal device name (e.g. `"Apple M2 Pro"`,
        /// `"Apple M5 Max"`, `"Apple M4 Ultra"`). Falls back to `(3, .base)` for unrecognized names.
        public static func parseHostChip(from deviceName: String) -> (generation: Int, tier: SiliconTier) {
            let lower = deviceName.lowercased()
            let tier: SiliconTier =
                if lower.contains("ultra") {
                    .ultra
                } else if lower.contains("max") {
                    .max
                } else if lower.contains("pro") {
                    .pro
                } else {
                    .base
                }
            let generation: Int =
                if lower.contains("m6") {
                    6
                } else if lower.contains("m5") {
                    5
                } else if lower.contains("m4") {
                    4
                } else if lower.contains("m3") {
                    3
                } else if lower.contains("m2") {
                    2
                } else if lower.contains("m1") {
                    1
                } else {
                    3
                }
            return (generation, tier)
        }

        /// Returns a concise, single-line summary of the live Apple Silicon host and default CoreML ANE cache.
        public static func hostSummary() -> String {
            let chip = detectChipIdentifier()
            let (gen, tier) = parseHostChip(from: chip)
            let cachePath = CoreMLModelCache.defaultDirectoryURL().path
            return "coreml-ane(chip=\(chip),gen=M\(gen),tier=\(tier.rawValue),cache=\(cachePath))"
        }

        /// Creates a default, SIP-safe `CoreMLANECoProcessor` backed by `CoreMLModelCache.defaultDirectoryURL()`
        /// and `detectChipIdentifier()`, ensuring the `0700` persistent cache directory exists on disk.
        public static func defaultCoProcessor() throws(CoreMLANEError) -> CoreMLANECoProcessor {
            let cache = CoreMLModelCache(cacheDirectory: CoreMLModelCache.defaultDirectoryURL())
            try cache.ensureDirectory()
            return CoreMLANECoProcessor(cache: cache, chipIdentifier: detectChipIdentifier())
        }

        /// Formats the roofline placement decisions across all five `WorkloadRole`s on this co-processor's
        /// Apple Silicon chip for `sequenceLength` and `lowPowerMode`.
        public func planSummary(for sequenceLength: Int, lowPowerMode: Bool = false) -> String {
            let (gen, tier) = Self.parseHostChip(from: chipIdentifier)
            let roles: [WorkloadRole] = [
                .channelSplitFFN, .moeSharedExpert, .visionEncoder, .neuralConductor, .lowPowerShortPrompt
            ]
            let entries = roles.map { role -> String in
                let ctx = RooflineContext(
                    role: role,
                    chipGeneration: gen,
                    tier: tier,
                    sequenceLength: sequenceLength,
                    contextLength: sequenceLength,
                    lowPowerMode: lowPowerMode)
                switch Self.route(ctx) {
                    case .offloadToANE(let share):
                        let scaled = (share * 100.0).rounded()
                        let pct = scaled.isFinite ? Int(Swift.max(0.0, Swift.min(100.0, scaled))) : 0
                        return "\(role.rawValue)=ane(\(pct)%)"
                    case .keepOnGPU:
                        return "\(role.rawValue)=gpu"
                }
            }
            return
                "coreml-plan(chip=\(chipIdentifier),S=\(sequenceLength),lowPower=\(lowPowerMode)): "
                + entries.joined(separator: ", ")
        }
    }
#endif
