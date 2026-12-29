import BasaltCore
import Foundation
import Testing

@Suite("Phase 1 CAlBasalt — Bit-Exact Differential Parity (al proven mod vs Swift BasaltCore)")
struct AlParityTests {
    @Test("CAlBasalt XCFramework is linked and available on Apple Silicon")
    func bridgeAvailable() {
        #if os(macOS) || os(iOS)
            #expect(AlBasaltBridge.isAvailable)
        #endif
    }

    @Test("al dequantMXFP4, NVFP4, TQ1_0, TQ2_0 match Swift BlockDequantiser bit-for-bit across random blocks")
    func microscalingAndTernaryBitExactParity() throws {
        guard AlBasaltBridge.isAvailable else { return }
        let cases: [(QuantisationScheme, Int)] = [
            (.mxfp4, 128),
            (.nvfp4, 128),
            (.tq1_0, 256),
            (.tq2_0, 256)
        ]
        for (scheme, cols) in cases {
            let rows = 4
            let totalElements = rows * cols
            let byteCount = try scheme.byteCount(forElements: totalElements)
            var raw = [UInt8](repeating: 0, count: byteCount)
            var rng: UInt64 = 0xA1_BA5A_1700_0001
            for i in 0 ..< byteCount {
                rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                raw[i] = UInt8((rng >> 32) & 0xFF)
            }
            // Keep scales finite & well-conditioned
            if scheme == .tq1_0 {
                for b in 0 ..< (totalElements / 256) {
                    let h = Float16(0.75).bitPattern
                    raw[b * 54 + 52] = UInt8(h & 0xFF)
                    raw[b * 54 + 53] = UInt8(h >> 8)
                }
            } else if scheme == .tq2_0 {
                for b in 0 ..< (totalElements / 256) {
                    let h = Float16(0.375).bitPattern
                    raw[b * 66 + 64] = UInt8(h & 0xFF)
                    raw[b * 66 + 65] = UInt8(h >> 8)
                }
            } else if scheme == .mxfp4 {
                for b in 0 ..< (totalElements / 32) { raw[b * 17] = UInt8(120 + (b % 16)) }
            } else if scheme == .nvfp4 {
                for b in 0 ..< (totalElements / 64) {
                    for s in 0 ..< 4 { raw[b * 36 + s] = UInt8(0x28 + ((b + s) % 24)) }
                }
            }

            let shape = try TensorShape([cols, rows])
            let desc = try TensorDescriptor(
                name: "w_\(scheme)", shape: shape, quantisation: scheme, dataOffset: 0)
            let view = try TensorView(descriptor: desc, bytes: Data(raw))
            var swiftOut = MutableTensor(dataType: .float32, shape: shape)
            try BlockDequantiser.dequantise(view, into: &swiftOut)
            let swiftVals = try swiftOut.toFloat32Array()

            var alVals = [Float](repeating: 0, count: totalElements)
            let ok: Bool =
                switch scheme {
                    case .mxfp4: AlBasaltBridge.dequantMXFP4(raw, blocks: totalElements / 32, into: &alVals)
                    case .nvfp4: AlBasaltBridge.dequantNVFP4(raw, blocks: totalElements / 64, into: &alVals)
                    case .tq1_0: AlBasaltBridge.dequantTQ1Zero(raw, blocks: totalElements / 256, into: &alVals)
                    case .tq2_0: AlBasaltBridge.dequantTQ2Zero(raw, blocks: totalElements / 256, into: &alVals)
                    default: false
                }
            #expect(ok)
            var maxDiff: Float = 0
            for i in 0 ..< totalElements {
                let d = abs(swiftVals[i] - alVals[i])
                if d > maxDiff { maxDiff = d }
            }
            #expect(maxDiff == 0, "\(scheme) al vs Swift maxDiff=\(maxDiff) (expected bit-exact 0)")
        }
    }

    @Test("al argmaxChecked, rmsNorm, moeRouteTopK & ANE proved invariants enforce fail-closed contracts")
    func samplingRmsMoeAndANEGuards() {
        guard AlBasaltBridge.isAvailable else { return }
        #expect(AlBasaltBridge.argmaxChecked([1.0, 5.0, 3.0, -2.0]) == 1)
        #expect(AlBasaltBridge.argmaxChecked([.nan, -.infinity]) == nil)

        var normOut = [Float](repeating: 0, count: 4)
        #expect(AlBasaltBridge.rmsNorm(input: [3.0, 4.0, 0.0, 0.0], weights: [1, 1, 1, 1], into: &normOut))
        #expect(abs(normOut[1] - normOut[0] * (4.0 / 3.0)) < 1e-5)

        let routed = AlBasaltBridge.moeRouteTopK([0.1, 3.5, 2.0, -1.0], topK: 2)
        #expect(routed?.experts == [1, 2])
        #expect((routed?.weights.reduce(0, +) ?? 0) > 0.999)

        #expect(AlBasaltBridge.anePaddedSeqLen(1) == 4)
        #expect(AlBasaltBridge.anePaddedSeqLen(64) == 64)
        #expect(
            AlBasaltBridge.aneValidateGraph(
                blobCount: 16, seqLen: 4, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152))
        #expect(
            !AlBasaltBridge.aneValidateGraph(
                blobCount: 17, seqLen: 4, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152))
        #expect(
            !AlBasaltBridge.aneValidateGraph(
                blobCount: 4, seqLen: 1, channels: 64, rowStrideBytes: 128, surfaceBytes: 49_152))
        #expect(AlBasaltBridge.aneSplitProjection(weightBytes: 2_000_000) == 2)
        #expect(AlBasaltBridge.aneCanaryL2Ok(aneOutput: [1.001, 2.0], reference: [1.0, 2.0], maxRelL2: 0.01))
        #expect(!AlBasaltBridge.aneCanaryL2Ok(aneOutput: [.nan, 2.0], reference: [1.0, 2.0], maxRelL2: 0.01))
    }
}
