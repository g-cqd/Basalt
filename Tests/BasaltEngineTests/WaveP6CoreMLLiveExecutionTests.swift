import Foundation
import Metal
import Testing

#if canImport(BasaltCoreML)
    @testable import BasaltCoreML
#endif

/// Live end-to-end tests for Wave P6-3 (`t118`):
/// emits a CoreML Spec v7 `.mlpackage` with `CoreMLProgramBuilder`, compiles it via public
/// `MLModel.compileModel(at:)`, caches it atomically in `CoreMLModelCache`, inspects hardware
/// placement via `MLComputePlan`, and runs a live `MLModel.prediction` over zero-copy
/// `CoreMLZeroCopySurface` (`CVPixelBuffer ↔ MLMultiArray ↔ MTLBuffer`) verifying exact numerical output!
@Suite("Wave P6-3 Live Public CoreML MLProgram Compile, Cache, MLComputePlan & Zero-Copy Prediction")
struct WaveP6CoreMLLiveExecutionTests {
    #if canImport(BasaltCoreML)
        @Test(
            "CoreMLProgramBuilder compiles .mlpackage, caches .mlmodelc, verifies MLComputePlan & runs live zero-copy prediction"
        )
        func liveEndToEndCoreMLConv1x1() async throws {
            guard let device = MTLCreateSystemDefaultDevice() else { return }

            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("basalt-wave-p6-coreml-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }

            let pkgURL = root.appendingPathComponent("conv1x1.mlpackage", isDirectory: true)
            let cache = CoreMLModelCache(cacheDirectory: root.appendingPathComponent("cache", isDirectory: true))
            let spec = CoreMLProgramBuilder.ConvSpec(inChannels: 16, outChannels: 16, sequenceLength: 4)

            // Scaled identity weights W = 2.0 * I (exact in FP16: 0x4000) so y = 2.0 * x.
            var weightsFP16 = [UInt16](repeating: 0, count: 16 * 16)
            for c in 0 ..< 16 { weightsFP16[c * 16 + c] = Float16(2.0).bitPattern }

            try CoreMLProgramBuilder.writeConv1x1Package(at: pkgURL, spec: spec, weightsFP16: weightsFP16)
            #expect(FileManager.default.fileExists(atPath: pkgURL.appendingPathComponent("Manifest.json").path))

            let input = CoreMLComputePlanGate.deterministicDenseCanaryInput(count: 16 * 4)
            let expected = input.map { $0 * 2.0 }
            let key = CoreMLModelCache.cacheKey(
                modelDigest: "wave-p6-test", graphTag: "conv1x1-16x16@4", chipIdentifier: "test-host")

            // 1. Cold compile -> atomic cache -> MLComputePlan inspection -> live zero-copy prediction + canary!
            let (compiledURL, report) = try await CoreMLProgramBuilder.compileAndCache(
                packageURL: pkgURL,
                spec: spec,
                cacheKey: key,
                cache: cache,
                device: device,
                canary: (input: input, reference: expected, maxRelativeL2: 1e-2))

            #expect(FileManager.default.fileExists(atPath: compiledURL.path))
            #expect(cache.lookup(key: key) == compiledURL)
            #expect(report.planReport.weightedOperations == 1)
            #expect(report.aneSupportedForAllWeightedOps)
            #expect(report.canaryReport.passed)
            #expect(report.canaryReport.maxAbsoluteError < 1e-2)

            // 2. Warm cache hit (delete source .mlpackage first to prove zero recompilation!).
            try FileManager.default.removeItem(at: pkgURL)
            let warmOutput = try await CoreMLProgramBuilder.runZeroCopyPrediction(
                compiledModelURL: compiledURL,
                spec: spec,
                device: device,
                inputChannelMajorFP32: input)
            #expect(warmOutput.count == expected.count)
            for i in expected.indices {
                #expect(Swift.abs(warmOutput[i] - expected[i]) < 1e-2)
            }
        }
    #endif
}
