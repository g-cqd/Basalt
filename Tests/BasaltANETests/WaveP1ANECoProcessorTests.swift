import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltANE

#if canImport(BasaltCoreML)
    @testable import BasaltCoreML
#endif

/// Regression tests for Wave P1-1 (`t92`, `t93`):
/// - M1–M6 chip-aware roofline heuristics in `ChannelSplitANEFFN` & `CoreMLANECoProcessor`
/// - `S < 4` decode rejection & `S >= 4` row-major padding in `ChannelSplitANEFFN`
/// - 32-channel alignment & dynamic share clamping
/// - Public SIP-safe `CoreMLANECoProcessor` admission gate (ComputePlan + 1-token dense canary)
@Suite("Wave P1-1 ChannelSplit Roofline & Public CoreMLANECoProcessor")
struct WaveP1ANECoProcessorTests {
    // MARK: - t92: ChannelSplitANEFFN M1-M6 Roofline, S>=4 Padding & Share Clamping

    @Test("ChannelSplitANEFFN chip-aware roofline returns 0 for S<4 and scales down on M5/M6")
    func channelSplitRooflineAcrossM1ThroughM6() {
        // S < 4 serial decode always yields 0.0 (AGX GPU wins DRAM-bound decode; avoids 0xe00002c2).
        for gen in 1 ... 6 {
            for tier in ChannelSplitANEFFN.SiliconTier.allCases {
                #expect(ChannelSplitANEFFN.aneShare(chipGeneration: gen, tier: tier, sequenceLength: 1) == 0.0)
                #expect(ChannelSplitANEFFN.aneShare(chipGeneration: gen, tier: tier, sequenceLength: 3) == 0.0)
            }
        }

        // Single proved al roofline table (AlSources/basalt_bridge.al):
        // M1/M2 Base: 0.70, Pro: 0.625; M3/M4 Base: 0.625, Pro: 0.50, Max: 0.35; M5/M6 Pro: 0.25, Max: 0.18, Ultra: 0.16.
        #expect(abs(ChannelSplitANEFFN.aneShare(chipGeneration: 1, tier: .base, sequenceLength: 512) - 0.70) < 1e-6)
        #expect(abs(ChannelSplitANEFFN.aneShare(chipGeneration: 2, tier: .pro, sequenceLength: 512) - 0.625) < 1e-6)
        #expect(abs(ChannelSplitANEFFN.aneShare(chipGeneration: 3, tier: .pro, sequenceLength: 512) - 0.50) < 1e-6)
        #expect(abs(ChannelSplitANEFFN.aneShare(chipGeneration: 4, tier: .base, sequenceLength: 512) - 0.625) < 1e-6)
        #expect(abs(ChannelSplitANEFFN.aneShare(chipGeneration: 4, tier: .max, sequenceLength: 512) - 0.35) < 1e-6)
        #expect(abs(ChannelSplitANEFFN.aneShare(chipGeneration: 5, tier: .pro, sequenceLength: 512) - 0.25) < 1e-6)
        #expect(abs(ChannelSplitANEFFN.aneShare(chipGeneration: 5, tier: .max, sequenceLength: 512) - 0.18) < 1e-6)
        #expect(abs(ChannelSplitANEFFN.aneShare(chipGeneration: 6, tier: .ultra, sequenceLength: 512) - 0.16) < 1e-6)
    }

    @Test("ChannelSplitANEFFN resolves 32-channel-aligned splits and clamps extreme shares safely")
    func channelSplitAlignmentAndClamping() {
        // Exact sum & 32-alignment across realistic FFN intermediate widths.
        for totalF in [128, 1_536, 4_096, 8_192, 14_336] {
            for share in [0.18, 0.25, 0.35, 0.50, 0.625] {
                let (gpuC, aneC) = ChannelSplitANEFFN.resolveChannelCounts(
                    totalIntermediate: totalF, aneShare: share)
                #expect(gpuC + aneC == totalF)
                #expect(aneC % 32 == 0)
                #expect(aneC >= 32 && gpuC >= 32)
            }
        }
        // Share == 0 returns pure GPU; tiny totalF < 64 returns pure GPU; extreme share clamps cleanly.
        #expect(ChannelSplitANEFFN.resolveChannelCounts(totalIntermediate: 4_096, aneShare: 0.0) == (4_096, 0))
        #expect(ChannelSplitANEFFN.resolveChannelCounts(totalIntermediate: 32, aneShare: 0.5) == (32, 0))
        let (gpuHigh, aneHigh) = ChannelSplitANEFFN.resolveChannelCounts(
            totalIntermediate: 1_024, aneShare: 0.99)
        #expect(gpuHigh + aneHigh == 1_024 && gpuHigh >= 32 && aneHigh % 32 == 0)
    }

    @Test("ChannelSplitANEFFN pads S < 4 row-major inputs to S >= 4 without corrupting valid prefix")
    func channelSplitRowMajorPadding() {
        let width = 8
        let tokens = 2
        let padded = ANEFullTransformer.paddedDecodeSequenceWidth(tokens)
        #expect(padded == 4)
        let input = (0 ..< width * tokens).map { Float($0 + 1) }
        let out = ChannelSplitANEFFN.padRowMajorInput(input, width: width, tokens: tokens, paddedTokens: padded)
        #expect(out.count == width * padded)
        #expect(Array(out[0 ..< input.count]) == input)
        #expect(out[input.count...].allSatisfy { $0 == 0 })
    }

    // MARK: - t93: Public SIP-Safe CoreMLANECoProcessor Roofline & Admission Gate

    #if canImport(BasaltCoreML)
        @Test("CoreMLANECoProcessor roofline routes M1-M6 workloads accurately across all 5 roles")
        func coreMLCoProcessorRooflineDecisions() {
            // S < 4 -> GPU for channelSplitFFN and moeSharedExpert.
            if case .keepOnGPU = CoreMLANECoProcessor.route(
                .init(role: .channelSplitFFN, chipGeneration: 2, tier: .pro, sequenceLength: 1))
            {
                // expected
            } else {
                Issue.record("expected S=1 channelSplitFFN to stay on GPU")
            }

            // M2 Pro S = 512 -> ANE split at 0.625.
            #expect(
                CoreMLANECoProcessor.route(
                    .init(role: .channelSplitFFN, chipGeneration: 2, tier: .pro, sequenceLength: 512))
                    == .offloadToANE(share: 0.625))

            // M5 Max S = 512 -> reduced ANE share (0.18).
            #expect(
                CoreMLANECoProcessor.route(
                    .init(role: .channelSplitFFN, chipGeneration: 5, tier: .max, sequenceLength: 512))
                    == .offloadToANE(share: 0.18))

            // Always-parallel coprocessor workloads: neuralConductor & visionEncoder offload even at S = 1.
            #expect(
                CoreMLANECoProcessor.route(
                    .init(role: .neuralConductor, chipGeneration: 5, tier: .ultra, sequenceLength: 1))
                    == .offloadToANE(share: 1.0))
            #expect(
                CoreMLANECoProcessor.route(
                    .init(role: .visionEncoder, chipGeneration: 5, tier: .max, sequenceLength: 1))
                    == .offloadToANE(share: 1.0))

            // MoE shared expert offloads for S >= 4, stays GPU for S < 4.
            #expect(
                CoreMLANECoProcessor.route(
                    .init(role: .moeSharedExpert, chipGeneration: 5, tier: .max, sequenceLength: 16))
                    == .offloadToANE(share: 1.0))
            if case .keepOnGPU = CoreMLANECoProcessor.route(
                .init(role: .moeSharedExpert, chipGeneration: 5, tier: .max, sequenceLength: 1))
            {
                // expected
            } else {
                Issue.record("expected S=1 moeSharedExpert to stay on GPU")
            }

            // Low-power short-prompt prefill: offloads only when lowPowerMode == true and 256 <= S <= 2048.
            #expect(
                CoreMLANECoProcessor.route(
                    .init(
                        role: .lowPowerShortPrompt, chipGeneration: 5, tier: .pro,
                        sequenceLength: 1_024, contextLength: 1_024, lowPowerMode: true))
                    == .offloadToANE(share: 1.0))
            if case .keepOnGPU = CoreMLANECoProcessor.route(
                .init(
                    role: .lowPowerShortPrompt, chipGeneration: 5, tier: .pro,
                    sequenceLength: 1_024, contextLength: 1_024, lowPowerMode: false))
            {
                // expected
            } else {
                Issue.record("expected high-power dense prefill to stay on GPU")
            }

            // Stages exceeding 176 MiB always stay on GPU regardless of role.
            if case .keepOnGPU = CoreMLANECoProcessor.route(
                .init(
                    role: .moeSharedExpert, chipGeneration: 2, tier: .pro,
                    sequenceLength: 64, weightBytes: CoreMLANECoProcessor.maxStageWeightBytes + 1))
            {
                // expected
            } else {
                Issue.record("expected >176 MiB weight stage to stay on GPU")
            }
        }

        @Test("CoreMLANECoProcessor admission gate admits clean ANE plans and falls back to GPU on CPU/QDQ failures")
        func coreMLCoProcessorAdmissionAndFallback() async throws {
            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("basalt-coproc-test-\(UUID().uuidString)", isDirectory: true)
            defer { try? FileManager.default.removeItem(at: root) }

            let coProc = CoreMLANECoProcessor(
                cache: CoreMLModelCache(cacheDirectory: root),
                chipIdentifier: "m5-pro")
            let dummyURL = root.appendingPathComponent("stage0.mlmodelc", isDirectory: true)
            let goodPlan = CoreMLComputePlanGate.PlanReport(
                totalOperations: 12,
                anePreferredOperations: 12,
                weightedOperations: 6,
                anePreferredWeightedOperations: 6,
                cpuFallbackOperations: [],
                gpuFallbackOperations: [])
            let cpuFallbackPlan = CoreMLComputePlanGate.PlanReport(
                totalOperations: 12,
                anePreferredOperations: 6,
                weightedOperations: 6,
                anePreferredWeightedOperations: 2,
                cpuFallbackOperations: ["conv", "conv", "conv", "conv"],
                gpuFallbackOperations: [])
            let canaryIn = CoreMLComputePlanGate.deterministicDenseCanaryInput(count: 128)

            // 1. Clean ANE plan + tight canary -> .admitted
            let admitted = await coProc.verifyCompiledBundle(
                key: "k-good",
                role: .channelSplitFFN,
                compiledURL: dummyURL,
                inspectPlan: { _ in goodPlan },
                runCanary: { _ in (observed: canaryIn.map { $0 * 1.002 }, reference: canaryIn) })
            if case .admitted(let prepared) = admitted {
                #expect(prepared.role == .channelSplitFFN)
                #expect(prepared.planReport.weightedANECoverage == 1.0)
                #expect(prepared.canaryReport.passed)
            } else {
                Issue.record("expected clean ANE bundle to be admitted")
            }

            // 2. Silent CPU fallback plan -> .fallbackToGPU
            let rejectedPlan = await coProc.verifyCompiledBundle(
                key: "k-cpu",
                role: .channelSplitFFN,
                compiledURL: dummyURL,
                inspectPlan: { _ in cpuFallbackPlan },
                runCanary: { _ in (observed: canaryIn, reference: canaryIn) })
            if case .fallbackToGPU(let reason) = rejectedPlan {
                #expect(reason.contains("MLComputePlan rejected"))
            } else {
                Issue.record("expected CPU-fallback plan to fail closed to GPU")
            }

            // 3. CoreAI QDQ-style 300% corrupted canary -> .fallbackToGPU
            let rejectedCanary = await coProc.verifyCompiledBundle(
                key: "k-qdq",
                role: .moeSharedExpert,
                compiledURL: dummyURL,
                inspectPlan: { _ in goodPlan },
                runCanary: { _ in (observed: canaryIn.map { $0 * 4.0 }, reference: canaryIn) })
            if case .fallbackToGPU(let reason) = rejectedCanary {
                #expect(reason.contains("canary failed"))
            } else {
                Issue.record("expected corrupted QDQ canary to fail closed to GPU")
            }

            // 4. Zero-copy surface pair pads S = 1 -> S = 4 cleanly on live Metal device.
            if let device = MTLCreateSystemDefaultDevice() {
                let (inSurf, outSurf) = try coProc.makeZeroCopyPair(
                    inputChannels: 16, outputChannels: 16, sequence: 1, device: device)
                #expect(inSurf.sequence == 4 && outSurf.sequence == 4)
                #expect(inSurf.rowStrideBytes % 64 == 0 && outSurf.rowStrideBytes % 64 == 0)
            }
        }
    #endif
}
