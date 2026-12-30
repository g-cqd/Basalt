import Foundation
import Testing

#if canImport(BasaltCoreML)
    @testable import BasaltCoreML
#endif
#if canImport(BasaltEngine)
    @testable import BasaltEngine
#endif

/// Regression tests for Wave P3-2 (`t104`):
/// - `AcceleratorMode.coreML` description & SIP-safe backend discovery (`coreml-ane`)
/// - `CoreMLANECoProcessor.defaultCoProcessor()`, `hostSummary()`, and `planSummary(for: 512)`
@Suite("Wave P3-2 Public CoreML Engine Accelerator Mode & CoProcessor Factory")
struct WaveP3CoreMLEngineTests {
    #if canImport(BasaltEngine)
        @Test("AcceleratorMode.coreML reports canonical coreml description")
        func acceleratorModeCoreMLDescription() {
            #expect(AcceleratorMode.coreML.description == "coreml")
            #expect(AcceleratorMode.metal.description == "metal")
            #expect(AcceleratorMode.cpu.description == "cpu")
        }

        @Test("BasaltEngineSession.discoverBackends wires coreml-ane without failing when mode is .coreML")
        func engineDiscoverBackendsCoreMLMode() throws {
            let discovered = try BasaltEngineSession.discoverBackends(mode: .coreML)
            #expect(discovered.summary.contains("reference"))
            #if canImport(BasaltCoreML)
                #expect(discovered.coreMLCoProcessor != nil)
                #expect(discovered.summary.contains("coreml-ane"))
            #endif
        }
    #endif

    #if canImport(BasaltCoreML)
        @Test("CoreMLANECoProcessor factory builds default co-processor, host summary, and S=512 plan summary")
        func coreMLFactoryAndPlanSummary() throws {
            let summary = CoreMLANECoProcessor.hostSummary()
            #expect(summary.hasPrefix("coreml-ane(chip="))
            #expect(summary.contains("gen=M"))
            #expect(summary.contains("cache="))

            let coProc = try CoreMLANECoProcessor.defaultCoProcessor()
            #expect(FileManager.default.fileExists(atPath: coProc.cache.cacheDirectory.path))

            let plan512 = coProc.planSummary(for: 512)
            #expect(plan512.contains("S=512"))
            #expect(plan512.contains("channelSplitFFN=ane("))
            #expect(plan512.contains("moeSharedExpert=ane(100%)"))
            #expect(plan512.contains("visionEncoder=ane(100%)"))
            #expect(plan512.contains("neuralConductor=ane(100%)"))
            #expect(plan512.contains("lowPowerShortPrompt=gpu"))

            let plan512LowPower = coProc.planSummary(for: 512, lowPowerMode: true)
            #expect(plan512LowPower.contains("lowPowerShortPrompt=ane(100%)"))

            let plan1 = coProc.planSummary(for: 1)
            #expect(plan1.contains("channelSplitFFN=gpu"))
            #expect(plan1.contains("moeSharedExpert=gpu"))
            #expect(plan1.contains("neuralConductor=ane(100%)"))

            // Verify explicit chip-name parsing across M1-M6 SKUs.
            let m2Pro = CoreMLANECoProcessor.parseHostChip(from: "Apple M2 Pro")
            #expect(m2Pro.generation == 2 && m2Pro.tier == .pro)
            let m5Max = CoreMLANECoProcessor.parseHostChip(from: "Apple M5 Max")
            #expect(m5Max.generation == 5 && m5Max.tier == .max)
            let m6Ultra = CoreMLANECoProcessor.parseHostChip(from: "Apple M6 Ultra")
            #expect(m6Ultra.generation == 6 && m6Ultra.tier == .ultra)
        }
    #endif
}
