import Foundation
import Metal
import Testing

#if canImport(CoreML)
    import CoreML
#endif

#if canImport(BasaltCoreML)
    @testable import BasaltCoreML
#endif

/// Regression tests for Wave P4-3 (`t110`):
/// - `CoreMLDynamicFFN.Config` `S >= 4` padding and 32-channel ANE tile alignment
/// - Zero-copy `CVPixelBuffer ↔ MLMultiArray ↔ MTLBuffer` pack/unpack round-trip on live Metal device
/// - Deterministic SHA-256 `cacheKey(modelDigest:layerIndex:)`
/// - Pure FP32 SwiGLU oracle math & `verifyCanary` pass/fail (rejecting NaN or >2% L2 drift)
@Suite("Wave P4-3 Public SIP-Safe CoreMLDynamicFFN Executor")
struct WaveP4CoreMLDynamicFFNTests {
    #if canImport(BasaltCoreML)
        @Test("Config pads S >= 4 (multiple of 4) and aligns aneChannels to 32-channel ANE tiles")
        func configPaddingAndChannelAlignment() {
            let c1 = CoreMLDynamicFFN.Config(
                hiddenDimension: 64, intermediateDimension: 256, sequenceLength: 1, aneShare: 0.25)
            #expect(c1.paddedSequenceLength == 4)
            #expect(c1.aneChannels == 64)
            #expect(c1.gpuChannels == 192)
            #expect(c1.aneChannels + c1.gpuChannels == 256)

            let c5 = CoreMLDynamicFFN.Config(
                hiddenDimension: 64, intermediateDimension: 256, sequenceLength: 5, aneShare: 0.18)
            #expect(c5.paddedSequenceLength == 8)
            // Int(256 * 0.18) = 46 -> rounds up to 64 (multiple of 32).
            #expect(c5.aneChannels == 64 && c5.aneChannels % 32 == 0)

            let cZero = CoreMLDynamicFFN.Config(
                hiddenDimension: 64, intermediateDimension: 256, sequenceLength: 8, aneShare: 0.0)
            #expect(cZero.aneChannels == 0 && cZero.gpuChannels == 256)

            let cFull = CoreMLDynamicFFN.Config(
                hiddenDimension: 64, intermediateDimension: 100, sequenceLength: 4, aneShare: 1.5)
            #expect(cFull.aneChannels == 100 && cFull.gpuChannels == 0)
        }

        @Test("Zero-copy CVPixelBuffer <-> MLMultiArray <-> MTLBuffer pack/unpack round-trips exactly")
        func zeroCopyPackUnpackRoundTrip() throws {
            guard let device = MTLCreateSystemDefaultDevice() else { return }
            let cfg = CoreMLDynamicFFN.Config(
                hiddenDimension: 8, intermediateDimension: 32, sequenceLength: 3, aneShare: 1.0)
            let ffn = try CoreMLDynamicFFN(config: cfg)
            let bufs = try ffn.makeZeroCopyBuffers(device: device)

            #expect(bufs.input.channels == 8 && bufs.input.sequence == 4)
            #expect(bufs.output.channels == 8 && bufs.output.sequence == 4)
            #expect(bufs.input.rowStrideBytes % 64 == 0)
            let shapeDims = bufs.input.multiArray.shape.map(\.intValue)
            #expect(shapeDims == [1, 8, 1, 4])

            // Row-major [S=3, hidden=8] exact FP16-representable values.
            let input = (0 ..< 3 * 8).map { Float($0 - 12) * 0.25 }
            try ffn.packRowMajorInput(input, into: bufs.input)

            // Verify zero-copy MTLBuffer aliasing directly at [c * rowStrideElements + s].
            let mtlIn = unsafe bufs.input.metalBuffer.contents().assumingMemoryBound(to: UInt16.self)
            let strideElems = bufs.input.rowStrideElements
            for s in 0 ..< 3 {
                for c in 0 ..< 8 {
                    let got = Float(Float16(bitPattern: unsafe mtlIn[c * strideElems + s]))
                    #expect(got == input[s * 8 + c])
                }
            }
            // Padding column s == 3 must be zeroed.
            for c in 0 ..< 8 {
                #expect(unsafe mtlIn[c * strideElems + 3] == 0)
            }

            // Copy directly from input MTLBuffer into output MTLBuffer and unpack valid [0..<3].
            let mtlOut = unsafe bufs.output.metalBuffer.contents().assumingMemoryBound(to: UInt16.self)
            unsafe mtlOut.update(from: mtlIn, count: 8 * strideElems)
            let unpacked = try ffn.unpackRowMajorOutput(from: bufs.output)
            #expect(unpacked == input)
        }

        @Test("Deterministic SHA-256 cacheKey differentiates layer, digest, and shape cleanly")
        func deterministicCacheKey() throws {
            let coProc = CoreMLANECoProcessor(chipIdentifier: "Apple M2 Pro")
            let cfgA = CoreMLDynamicFFN.Config(
                hiddenDimension: 128, intermediateDimension: 512, sequenceLength: 4, aneShare: 0.625)
            let cfgB = CoreMLDynamicFFN.Config(
                hiddenDimension: 128, intermediateDimension: 512, sequenceLength: 8, aneShare: 0.625)
            let ffnA = try CoreMLDynamicFFN(config: cfgA, coProcessor: coProc)
            let ffnB = try CoreMLDynamicFFN(config: cfgB, coProcessor: coProc)

            let k0 = ffnA.cacheKey(modelDigest: "model-sha", layerIndex: 0)
            let k0Repeat = ffnA.cacheKey(modelDigest: "model-sha", layerIndex: 0)
            let k1 = ffnA.cacheKey(modelDigest: "model-sha", layerIndex: 1)
            let kSeq = ffnB.cacheKey(modelDigest: "model-sha", layerIndex: 0)

            #expect(k0.count == 64)
            #expect(k0 == k0Repeat)
            #expect(k0 != k1)
            #expect(k0 != kSeq)
        }

        @Test("SwiGLU FP32 oracle matches manual math and verifyCanary rejects NaN or >2% drift")
        func swigluOracleAndCanaryGate() throws {
            let cfg = CoreMLDynamicFFN.Config(
                hiddenDimension: 4, intermediateDimension: 32, sequenceLength: 2,
                aneShare: 1.0, maximumCanaryL2: 0.02)
            let ffn = try CoreMLDynamicFFN(config: cfg)

            let input: [Float] = [0.5, -0.25, 0.75, -0.5, -0.4, 0.6, 0.2, -0.3]
            let gateW: [Float] = (0 ..< 128).map { i in Float((i % 7) - 3) * 0.1 }
            let upW: [Float] = (0 ..< 128).map { i in Float(((i * 3) % 7) - 3) * 0.1 }
            let downW: [Float] = (0 ..< 128).map { i in Float(((i * 5) % 9) - 4) * 0.05 }

            let ref: [Float] = try ffn.evaluateReferenceSwiGLU(
                input: input, gateWeights: gateW, upWeights: upW, downWeights: downW)
            let allFinite = ref.allSatisfy(\.isFinite)
            #expect(ref.count == 8)
            #expect(allFinite)

            // Spot-check token 0, hidden 0 against direct scalar SwiGLU formula.
            var expected00: Float = 0
            for c in 0 ..< 32 {
                var g: Float = 0
                var u: Float = 0
                for h in 0 ..< 4 {
                    g += input[h] * gateW[c * 4 + h]
                    u += input[h] * upW[c * 4 + h]
                }
                expected00 += (g / (1.0 + Foundation.exp(-g))) * u * downW[c]
            }
            #expect(Swift.abs(ref[0] - expected00) < 1e-5)

            // Tight match (0.5% drift) passes canary.
            let near = ref.map { $0 * 1.005 }
            let okReport = try ffn.verifyCanary(aneOutput: near, referenceOutput: ref)
            #expect(okReport.passed)

            // >2% drift (5%) fails canary cleanly.
            let drifted = ref.map { $0 * 1.05 }
            #expect(throws: CoreMLANEError.self) {
                _ = try ffn.verifyCanary(aneOutput: drifted, referenceOutput: ref)
            }

            // NaN output fails canary cleanly.
            var nanOut = ref
            nanOut[3] = Float.nan
            #expect(throws: CoreMLANEError.self) {
                _ = try ffn.verifyCanary(aneOutput: nanOut, referenceOutput: ref)
            }
        }
    #endif
}
