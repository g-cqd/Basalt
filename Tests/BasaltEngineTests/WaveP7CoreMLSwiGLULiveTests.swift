import Foundation
import Metal
import Testing

#if canImport(BasaltCoreML)
    @testable import BasaltCoreML
#endif

/// Live end-to-end tests for Wave P7-1 (`t121`):
/// emits a real 3-projection SwiGLU FFN `.mlpackage` (`hidden=16, inter=32, S=4`) backed by a single
/// multi-chunk `MILBlob v2` (`weight.bin`), compiles via public `MLModel.compileModel(at:)`, caches
/// atomically in `CoreMLModelCache`, verifies `MLComputePlan` reports `weightedOperations == 3` and
/// `aneSupportedForAllWeightedOps == true`, executes live zero-copy `CoreMLZeroCopySurface` prediction
/// on this M2 Pro, and verifies exact numerical parity (`relativeL2 < 0.02`, `canary.passed == true`)
/// against `CoreMLDynamicFFN.evaluateReferenceSwiGLU`!
@Suite("Wave P7-1 Live Public CoreML 3-Projection SwiGLU FFN End-to-End")
struct WaveP7CoreMLSwiGLULiveTests {
    #if canImport(BasaltCoreML)
        @Test(
            "CoreMLProgramBuilder compiles 3-projection SwiGLU FFN, verifies 3 ANE-supported convs & matches FP32 oracle"
        )
        func liveEndToEndSwiGLUFFN() async throws {
            guard let device = MTLCreateSystemDefaultDevice() else { return }

            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("basalt-wave-p7-swiglu-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }

            let (hidden, inter, seq) = (16, 32, 4)
            let spec = CoreMLProgramBuilder.SwiGLUSpec(
                hiddenDimension: hidden, intermediateDimension: inter, sequenceLength: seq)
            #expect(spec.paddedSequence == 4)

            // Deterministic non-zero dense weights & inputs (row-major matching CoreMLDynamicFFN oracle).
            let gateF32 = (0 ..< inter * hidden).map { Float(($0 % 7) - 3) * 0.1 }
            let upF32 = (0 ..< inter * hidden).map { Float((($0 * 3) % 7) - 3) * 0.1 }
            let downF32 = (0 ..< hidden * inter).map { Float((($0 * 5) % 9) - 4) * 0.05 }
            let inputRowMajor = CoreMLComputePlanGate.deterministicDenseCanaryInput(count: seq * hidden)

            let dynFFN = try CoreMLDynamicFFN(
                config: CoreMLDynamicFFN.Config(
                    hiddenDimension: hidden,
                    intermediateDimension: inter,
                    sequenceLength: seq,
                    aneShare: 1.0,
                    maximumCanaryL2: 0.02))
            let reference = try dynFFN.evaluateReferenceSwiGLU(
                input: inputRowMajor,
                gateWeights: gateF32,
                upWeights: upF32,
                downWeights: downF32)

            let pkgURL = root.appendingPathComponent("swiglu_ffn.mlpackage", isDirectory: true)
            try CoreMLProgramBuilder.writeSwiGLUFFNPackage(
                at: pkgURL,
                spec: spec,
                gateWeightsFP16: gateF32.map { Float16($0).bitPattern },
                upWeightsFP16: upF32.map { Float16($0).bitPattern },
                downWeightsFP16: downF32.map { Float16($0).bitPattern })

            let cache = CoreMLModelCache(cacheDirectory: root.appendingPathComponent("cache", isDirectory: true))
            let key = dynFFN.cacheKey(modelDigest: "wave-p7-swiglu", layerIndex: 0)

            let (compiledURL, report) = try await CoreMLProgramBuilder.compileAndCacheSwiGLU(
                packageURL: pkgURL,
                spec: spec,
                cacheKey: key,
                cache: cache,
                device: device,
                canary: (rowMajorInput: inputRowMajor, rowMajorReference: reference, maxRelativeL2: 0.02))

            #expect(FileManager.default.fileExists(atPath: compiledURL.path))
            #expect(cache.lookup(key: key) == compiledURL)
            #expect(report.planReport.weightedOperations == 3)
            #expect(report.aneSupportedForAllWeightedOps)
            #expect(report.canaryReport.passed)
            #expect(report.canaryReport.relativeL2Error < 0.02)

            // Warm cache hit without source .mlpackage reproduces exact output via CoreMLDynamicFFN canary!
            try FileManager.default.removeItem(at: pkgURL)
            let warmOut = try await CoreMLProgramBuilder.runZeroCopySwiGLU(
                compiledModelURL: compiledURL,
                spec: spec,
                device: device,
                rowMajorInputFP32: inputRowMajor)
            let warmCanary = try dynFFN.verifyCanary(aneOutput: warmOut, referenceOutput: reference)
            #expect(warmCanary.passed)
            #expect(warmCanary.relativeL2Error < 0.02)
        }
    #endif
}
