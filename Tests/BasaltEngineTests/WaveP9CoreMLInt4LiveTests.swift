import Foundation
import Metal
import Testing

#if canImport(BasaltCoreML)
    @testable import BasaltCoreML
#endif

/// Live end-to-end M2 Pro ANE tests for Wave P9-1 (`t147`):
/// quantizes a `32×32 @ S=4` projection to per-`cout` Direct INT4 (`constexpr_blockwise_shift_scale`,
/// zero palettized LUTs!), emits a CoreML Spec v9 (`CoreML8`) `.mlpackage`, compiles via public
/// `MLModel.compileModel(at:)`, caches in `CoreMLModelCache`, verifies `MLComputePlan` reports
/// `aneSupportedForAllWeightedOps == true`, confirms 4-bit weight storage `< 35%` of FP16 payload size,
/// and validates live zero-copy `CoreMLZeroCopySurface` prediction against the FP32 oracle (`relativeL2 < 0.08`)!
@Suite("Wave P9-1 Public CoreML Direct INT4 (constexpr_blockwise_shift_scale) Live Execution")
struct WaveP9CoreMLInt4LiveTests {
    #if canImport(BasaltCoreML)
        @Test("CoreMLProgramBuilder Direct INT4 compiles, supports ANE in MLComputePlan, shrinks blob & passes canary")
        func liveDirectInt4Conv1x1() async throws {
            guard let device = MTLCreateSystemDefaultDevice() else { return }

            let root = FileManager.default.temporaryDirectory
                .appendingPathComponent("basalt-wave-p9-int4-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }

            let (inC, outC, seq) = (32, 32, 4)
            let spec = CoreMLProgramBuilder.ConvSpec(inChannels: inC, outChannels: outC, sequenceLength: seq)
            #expect(spec.paddedSequence == 4)

            // Well-conditioned dense matrix (realistic LLM weight spread) for per-cout symmetric INT4.
            var weightsFP32 = [Float](repeating: 0, count: outC * inC)
            for oc in 0 ..< outC {
                for ic in 0 ..< inC {
                    let v = Float(((oc * 7 + ic * 11) % 15) - 7) * 0.125
                    weightsFP32[oc * inC + ic] = (oc == ic) ? 0.875 : v
                }
            }

            // Confirm quantized payload size (packed INT4 + per-cout FP16 scales) is < 35% of FP16 weights!
            let quantized = try CoreMLInt4Quantizer.quantizePerChannelInt4(
                weightsFP32: weightsFP32, outChannels: outC, inChannels: inC)
            let int4PayloadBytes = quantized.packedInt4.count + quantized.scalesFP16.count * 2
            let fp16PayloadBytes = outC * inC * 2
            #expect(Double(int4PayloadBytes) < Double(fp16PayloadBytes) * 0.35)

            let pkgURL = root.appendingPathComponent("direct_int4.mlpackage", isDirectory: true)
            let blobBytes = try CoreMLProgramBuilder.writeInt4Conv1x1Package(
                at: pkgURL, spec: spec, weightsFP32: weightsFP32)
            #expect(blobBytes > 128)

            // Dense non-zero channel-major input [inC, S] & FP32 reference Y = W @ X.
            let input = CoreMLComputePlanGate.deterministicDenseCanaryInput(count: inC * seq)
            var reference = [Float](repeating: 0, count: outC * seq)
            for oc in 0 ..< outC {
                for s in 0 ..< seq {
                    var acc: Float = 0
                    for ic in 0 ..< inC { acc += weightsFP32[oc * inC + ic] * input[ic * seq + s] }
                    reference[oc * seq + s] = acc
                }
            }

            let cache = CoreMLModelCache(cacheDirectory: root.appendingPathComponent("cache", isDirectory: true))
            let key = CoreMLModelCache.cacheKey(
                modelDigest: "wave-p9-direct-int4", graphTag: "int4-32x32@4", chipIdentifier: "test-host")

            let (compiledURL, report) = try await CoreMLProgramBuilder.compileAndCacheInt4Conv(
                packageURL: pkgURL,
                spec: spec,
                cacheKey: key,
                cache: cache,
                device: device,
                canary: (input: input, reference: reference, maxRelativeL2: 0.08))

            #expect(FileManager.default.fileExists(atPath: compiledURL.path))
            #expect(cache.lookup(key: key) == compiledURL)
            #expect(report.planReport.weightedOperations == 1)
            #expect(report.aneSupportedForAllWeightedOps)
            #expect(report.canaryReport.passed)
            #expect(report.canaryReport.relativeL2Error < 0.08)
        }
    #endif
}
