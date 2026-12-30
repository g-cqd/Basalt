import Testing

@testable import BasaltEngine

#if canImport(BasaltCoreML)
    @testable import BasaltCoreML
#endif

/// Regression tests for Wave P5-2 (`t114`):
/// - `BasaltEngineSession.coreMLSummary(for:)` zero-cost host diagnostic for `.coreML` vs `.metal`/`.cpu`
/// - `CoreMLANECoProcessor.workloadDecisionTable(sequenceLength:lowPowerMode:)` canonical 5-role table
/// - `CoreMLANECoProcessor.formatDecision(_:)` canonical string formatting
@Suite("Wave P5-2 CoreML ANE Diagnostics & Engine Summary")
struct WaveP5CoreMLDiagnosticsTests {
    @Test("BasaltEngineSession.coreMLSummary returns coreml-ane summary for .coreML and nil for .metal/.cpu")
    func engineCoreMLSummary() {
        #expect(BasaltEngineSession.coreMLSummary(for: .metal) == nil)
        #expect(BasaltEngineSession.coreMLSummary(for: .cpu) == nil)
        #if canImport(BasaltCoreML)
            let summary = BasaltEngineSession.coreMLSummary(for: .coreML)
            #expect(summary?.hasPrefix("coreml-ane(") == true)
        #endif
    }

    #if canImport(BasaltCoreML)
        @Test("workloadDecisionTable returns all 5 roles in canonical order and formatDecision formats concisely")
        func decisionTableAndFormatting() {
            let coProc = CoreMLANECoProcessor(chipIdentifier: "Apple M2 Pro")

            let normal = coProc.workloadDecisionTable(sequenceLength: 512, lowPowerMode: false)
            #expect(
                normal.map(\.role) == [
                    .channelSplitFFN,
                    .moeSharedExpert,
                    .visionEncoder,
                    .neuralConductor,
                    .lowPowerShortPrompt
                ])
            #expect(normal[0].decision == .offloadToANE(share: 0.625))
            #expect(CoreMLANECoProcessor.formatDecision(normal[0].decision) == "ane(62%)")
            #expect(normal[1].decision == .offloadToANE(share: 1.0))
            #expect(CoreMLANECoProcessor.formatDecision(normal[1].decision) == "ane(100%)")
            #expect(normal[2].decision == .offloadToANE(share: 1.0))
            #expect(normal[3].decision == .offloadToANE(share: 1.0))
            if case .keepOnGPU(let reason) = normal[4].decision {
                #expect(CoreMLANECoProcessor.formatDecision(normal[4].decision) == "gpu(\(reason))")
            } else {
                Issue.record("expected lowPowerShortPrompt to stay on GPU when lowPowerMode == false")
            }

            let lowPower = coProc.workloadDecisionTable(sequenceLength: 512, lowPowerMode: true)
            #expect(lowPower.count == 5)
            #expect(lowPower[4].decision == .offloadToANE(share: 1.0))
            #expect(CoreMLANECoProcessor.formatDecision(lowPower[4].decision) == "ane(100%)")

            let decode = coProc.workloadDecisionTable(sequenceLength: 1, lowPowerMode: false)
            #expect(CoreMLANECoProcessor.formatDecision(decode[0].decision).hasPrefix("gpu("))
            #expect(CoreMLANECoProcessor.formatDecision(decode[1].decision).hasPrefix("gpu("))
            #expect(CoreMLANECoProcessor.formatDecision(decode[3].decision) == "ane(100%)")
        }
    #endif
}
