import Foundation
import Metal
import Testing

#if canImport(BasaltCoreML)
    @testable import BasaltCoreML
#endif

/// End-to-end live M2 Pro ANE tests for Wave P8-1 (`t143`):
/// exercises `CoreMLDynamicFFN.prepareLiveSwiGLU` (cold `.mlpackage` emit → public `MLModel.compileModel`
/// → atomic `CoreMLModelCache` store → `MLComputePlan` 3-op ANE check → canary PASS → warm cache hit)
/// and `CoreMLDynamicFFN.executeLiveSwiGLU` zero-copy execution against `evaluateReferenceSwiGLU`.
@Suite("Wave P8-1 CoreMLDynamicFFN 1-Call Live ANE SwiGLU Pipeline")
struct WaveP8CoreMLDynamicFFNLiveTests {
    #if canImport(BasaltCoreML)
        @Test("prepareLiveSwiGLU cold+warm cache hits & executeLiveSwiGLU match FP32 SwiGLU oracle on ANE")
        func livePrepareCacheAndExecuteSwiGLU() async throws {
            guard let device = MTLCreateSystemDefaultDevice() else { return }

            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("basalt-wave-p8-dynffn-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }

            let (hidden, inter, seq) = (16, 32, 4)
            let ffn = try CoreMLDynamicFFN(
                config: CoreMLDynamicFFN.Config(
                    hiddenDimension: hidden,
                    intermediateDimension: inter,
                    sequenceLength: seq,
                    aneShare: 1.0,
                    maximumCanaryL2: 0.02))
            #expect(ffn.config.aneChannels == 32)
            #expect(ffn.config.paddedSequenceLength == 4)

            let gateF32: [Float] = (0 ..< inter * hidden).map { Float(($0 % 7) - 3) * 0.1 }
            let upF32: [Float] = (0 ..< inter * hidden).map { Float((($0 * 3) % 7) - 3) * 0.1 }
            let downF32: [Float] = (0 ..< hidden * inter).map { Float((($0 * 5) % 9) - 4) * 0.05 }
            let weights = CoreMLDynamicFFN.SwiGLUWeights(
                gateFP32: gateF32, upFP32: upF32, downFP32: downF32)

            let cache = CoreMLModelCache(
                cacheDirectory: root.appendingPathComponent("coreml-cache", isDirectory: true))

            // 1. Cold prepare: compiles .mlpackage -> caches atomically -> verifies 3 ANE convs & canary.
            let cold = try await ffn.prepareLiveSwiGLU(
                modelDigest: "wave-p8-model",
                layerIndex: 2,
                weights: weights,
                cache: cache,
                device: device)
            #expect(!cold.wasCacheHit)
            #expect(cold.planReport.weightedOperations == 3)
            #expect(cold.aneSupportedForAllWeightedOps)
            #expect(cold.canaryReport.passed)
            #expect(cold.canaryReport.relativeL2Error < 0.02)
            #expect(FileManager.default.fileExists(atPath: cold.compiledModelURL.path))

            // 2. Warm prepare: hits CoreMLModelCache directly without emitting a new .mlpackage.
            let warm = try await ffn.prepareLiveSwiGLU(
                modelDigest: "wave-p8-model",
                layerIndex: 2,
                weights: weights,
                cache: cache,
                device: device)
            #expect(warm.wasCacheHit)
            #expect(warm.compiledModelURL == cold.compiledModelURL)
            #expect(warm.cacheKey == cold.cacheKey)
            #expect(warm.planReport.weightedOperations == 3)
            #expect(warm.canaryReport.passed)

            // 3. Live zero-copy execution on a fresh distinct input vector matches FP32 oracle (< 2% L2).
            let liveInput: [Float] = (0 ..< seq * hidden)
                .map { i in
                    Float(((i * 11 + 5) % 13) - 6) * 0.15
                }
            let expected = try ffn.evaluateReferenceSwiGLU(
                input: liveInput,
                gateWeights: gateF32,
                upWeights: upF32,
                downWeights: downF32)
            let observed = try await ffn.executeLiveSwiGLU(
                prepared: warm,
                rowMajorInputFP32: liveInput,
                device: device)
            #expect(observed.count == seq * hidden)
            let canary = try ffn.verifyCanary(aneOutput: observed, referenceOutput: expected)
            #expect(canary.passed)
            #expect(canary.relativeL2Error < 0.02)
        }
    #endif
}
