import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

@Suite("Wave P1 — Metal Hardware Tiers, Native BF16 simdgroup_bfloat8x8 GEMM & 2-Stage FastLmHead")
struct WaveP1MetalTierAndFastLmHeadTests {
    // MARK: - t94: MetalHardwareTier Detection & Capabilities

    @Test("MetalHardwareTier exposes exact capability matrix and detects live host device")
    func hardwareTierCapabilitiesAndHostDetection() {
        #expect(MetalHardwareTier.metal30.supportsNativeBFloatMMA == false)
        #expect(MetalHardwareTier.metal30.supportsMetal4TensorOps == false)
        #expect(MetalHardwareTier.metal30.recommendedPrefillTileM == 256)

        #expect(MetalHardwareTier.metal31BFloat.supportsNativeBFloatMMA == true)
        #expect(MetalHardwareTier.metal31BFloat.supportsMetal4TensorOps == false)
        #expect(MetalHardwareTier.metal31BFloat.recommendedPrefillTileM == 512)

        #expect(MetalHardwareTier.metal40NAX.supportsNativeBFloatMMA == true)
        #expect(MetalHardwareTier.metal40NAX.supportsMetal4TensorOps == true)
        #expect(MetalHardwareTier.metal40NAX.recommendedPrefillTileM == 512)

        guard let backend = MetalFixtures.backend() else { return }
        let expected: MetalHardwareTier =
            backend.context.device.supportsFamily(.apple10)
            ? .metal40NAX
            : (backend.context.device.supportsFamily(.apple9) ? .metal31BFloat : .metal30)
        #expect(backend.hardwareTier == expected)
    }

    // MARK: - t94: Native simdgroup_bfloat8x8 GEMM Parity vs CPU Reference

    @Test("Native Metal 3.1+ bfloat16 GEMM (gemm_bf16_native_f32a) matches CPU BF16 reference within 5e-2")
    func nativeBFloat16GEMMParity() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let rows = 8
        let inner = 128
        let cols = 64

        let xArr = GraphFixtures.values(count: rows * inner, seed: 111, scale: 0.5)
        let wF32 = GraphFixtures.values(count: cols * inner, seed: 222, scale: 0.5)
        // Encode weights as IEEE bfloat16 (upper 16 bits of float32 with round-to-nearest-even).
        var bf16Bytes = Data(capacity: cols * inner * 2)
        var wQuant = [Float](repeating: 0, count: cols * inner)
        for i in 0 ..< wF32.count {
            let bits = wF32[i].bitPattern
            let rounded = bits &+ (0x7FFF &+ ((bits >> 16) & 1))
            let bf = UInt16(truncatingIfNeeded: rounded >> 16)
            bf16Bytes.append(UInt8(bf & 0xFF))
            bf16Bytes.append(UInt8(bf >> 8))
            wQuant[i] = Float(bitPattern: UInt32(bf) << 16)
        }

        var refOut = [Float](repeating: 0, count: rows * cols)
        for r in 0 ..< rows {
            for c in 0 ..< cols {
                var sum: Float = 0
                for k in 0 ..< inner { sum += xArr[r * inner + k] * wQuant[c * inner + k] }
                refOut[r * cols + c] = sum
            }
        }

        let wShape = try TensorShape([inner, cols])
        let wDesc = try TensorDescriptor(
            name: "w_bf16", shape: wShape, quantisation: .none(.bfloat16), dataOffset: 0)
        let wView = try TensorView(descriptor: wDesc, bytes: bf16Bytes)

        var xTen = MutableTensor(dataType: .float32, shape: try TensorShape([inner, rows]))
        xTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< xArr.count { dst[i] = xArr[i] } }

        let xVal = GraphValue(name: "x", shape: try TensorShape([inner, rows]), dataType: .float32)
        let yVal = GraphValue(name: "y", shape: try TensorShape([cols, rows]), dataType: .float32)
        let graph = ComputeGraph(
            name: "bf16_native_gemm",
            inputs: [xVal],
            outputs: [yVal],
            constants: ["w_bf16": wView],
            nodes: [GraphNode(operation: .matmul, inputs: ["x", "w_bf16"], output: yVal)])

        let region = try await MetalKernel.$preferNativeBFloatGEMM.withValue(true) {
            try await backend.compile(graph)
        }
        var outputs: [String: MutableTensor] = [
            "y": MutableTensor(dataType: .float32, shape: try TensorShape([cols, rows]))
        ]
        try region.execute(inputs: ["x": try xTen.view(named: "x")], outputs: &outputs, cache: nil)
        let gpuOut = try #require(outputs["y"]).toFloat32Array()

        #expect(gpuOut.count == refOut.count)
        var maxDiff: Float = 0
        for i in 0 ..< refOut.count { maxDiff = max(maxDiff, abs(gpuOut[i] - refOut[i])) }
        #expect(maxDiff < 5e-2, "native BF16 GEMM vs CPU maxDiff=\(maxDiff)")
    }

    // MARK: - t95: FastLmHead 2-Stage Zero-Calibration Exact Parity & Candidate Reduction

    @Test(
        "FastLmHead achieves exact greedy argmax parity and >= 16x candidate reduction on realistic vocab sizes",
        arguments: [4096, 16384])
    func fastLmHeadParityAndCandidateReduction(_ vocabSize: Int) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let dim = 128
        let candidateK = 256

        // Generate realistic anisotropic vocabulary weights (energy concentrated in leading dimensions + clear top-1).
        var wArr = GraphFixtures.values(count: vocabSize * dim, seed: UInt64(vocabSize), scale: 0.15)
        var hidden = GraphFixtures.values(count: dim, seed: 909, scale: 0.35)
        for c in 0 ..< 64 {
            hidden[c] *= 2.5
            for r in 0 ..< vocabSize { wArr[r * dim + c] *= 2.0 }
        }
        // Plant a realistic winning token row well aligned with `hidden`.
        let plantedWinner = vocabSize - 137
        for c in 0 ..< dim { wArr[plantedWinner * dim + c] = hidden[c] * 1.4 }

        // Compute exact CPU full-vocab argmax oracle.
        var cpuBestTok = 0
        var cpuBestLogit: Float = -.infinity
        for r in 0 ..< vocabSize {
            let base = r * dim
            var dot: Float = 0
            for c in 0 ..< dim { dot += wArr[base + c] * hidden[c] }
            if dot > cpuBestLogit {
                cpuBestLogit = dot
                cpuBestTok = r
            }
        }

        // Pack as FP16 weights (the common real-world lm_head format).
        var fp16Bytes = Data(capacity: vocabSize * dim * 2)
        for v in wArr {
            let bits = Float16(v).bitPattern
            fp16Bytes.append(UInt8(bits & 0xFF))
            fp16Bytes.append(UInt8(bits >> 8))
        }
        let wDesc = try TensorDescriptor(
            name: "output.weight",
            shape: try TensorShape([dim, vocabSize]),
            quantisation: .none(.float16),
            dataOffset: 0)
        let wView = try TensorView(descriptor: wDesc, bytes: fp16Bytes)

        let head = try FastLmHead(
            weights: wView, on: backend, candidateCount: candidateK, sketchDimension: 64)
        let result = try head.selectArgMax(hidden: hidden, exactFallback: true)

        #expect(result.tokenID == cpuBestTok)
        #expect(abs(result.logit - cpuBestLogit) < 0.1)
        #expect(
            result.evaluatedCandidates <= candidateK,
            "expected <= \(candidateK) evaluated candidates out of \(vocabSize), got \(result.evaluatedCandidates)")
        #expect(!result.usedExactFallback)
    }

    @Test("FastLmHead exactFallback guarantees 100% greedy argmax parity even on quantized Q8_0 weights")
    func fastLmHeadQuantizedQ8_0Parity() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let vocabSize = 1024
        let dim = 128
        let scheme = QuantisationScheme.q8_0
        let byteCount = try scheme.byteCount(forElements: vocabSize * dim)
        var raw = [UInt8](repeating: 0, count: byteCount)
        var rng: UInt64 = 0x51A0_2026_CAFE_0001
        for i in 0 ..< byteCount {
            rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            raw[i] = UInt8((rng >> 32) & 0xFF)
        }
        let totalBlocks = (vocabSize * dim) / 32
        let halfBits = Float16(0.02).bitPattern
        for b in 0 ..< totalBlocks {
            raw[b * 34] = UInt8(halfBits & 0xFF)
            raw[b * 34 + 1] = UInt8(halfBits >> 8)
        }

        let wDesc = try TensorDescriptor(
            name: "output_q8.weight",
            shape: try TensorShape([dim, vocabSize]),
            quantisation: scheme,
            dataOffset: 0)
        let wView = try TensorView(descriptor: wDesc, bytes: Data(raw))

        // Dequantize on CPU to compute exact oracle argmax.
        var deq = MutableTensor(dataType: .float32, shape: try TensorShape([dim, vocabSize]))
        try BlockDequantiser.dequantise(wView, into: &deq)
        let wF32 = try deq.toFloat32Array()
        let hidden = GraphFixtures.values(count: dim, seed: 555, scale: 0.5)
        var cpuBestTok = 0
        var cpuBestLogit: Float = -.infinity
        for r in 0 ..< vocabSize {
            let base = r * dim
            var dot: Float = 0
            for c in 0 ..< dim { dot += wF32[base + c] * hidden[c] }
            if dot > cpuBestLogit {
                cpuBestLogit = dot
                cpuBestTok = r
            }
        }

        let head = try FastLmHead(weights: wView, on: backend, candidateCount: 128, sketchDimension: 64)
        let res = try head.selectArgMax(hidden: hidden, exactFallback: true)
        #expect(res.tokenID == cpuBestTok)
        #expect(abs(res.logit - cpuBestLogit) < 1e-3)
    }
}
