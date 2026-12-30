import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

@Suite("Wave P5 — FastLmHead Support Probing & 32K Q6_K Large-Vocab Parity")
struct WaveP5FastLmHeadEngineTests {
    @Test("makeFastLmHeadIfSupported accepts FP16 and Q6_K and returns nil cleanly for unsupported TQ1_0")
    func makeFastLmHeadIfSupportedProbing() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let vocab = 128
        let dim = 256

        let fp16Desc = try TensorDescriptor(
            name: "head_fp16", shape: try TensorShape([dim, vocab]),
            quantisation: .none(.float16), dataOffset: 0)
        let fp16View = try TensorView(descriptor: fp16Desc, bytes: Data(count: dim * vocab * 2))
        #expect(backend.makeFastLmHeadIfSupported(weights: fp16View, sketchDimension: 64, candidateCount: 32) != nil)

        let q6Bytes = try QuantisationScheme.q6_K.byteCount(forElements: dim * vocab)
        let q6Desc = try TensorDescriptor(
            name: "head_q6k", shape: try TensorShape([dim, vocab]),
            quantisation: .q6_K, dataOffset: 0)
        let q6View = try TensorView(descriptor: q6Desc, bytes: Data(count: q6Bytes))
        #expect(backend.makeFastLmHeadIfSupported(weights: q6View, sketchDimension: 64, candidateCount: 32) != nil)

        let tq1Bytes = try QuantisationScheme.tq1_0.byteCount(forElements: dim * vocab)
        let tq1Desc = try TensorDescriptor(
            name: "head_tq1", shape: try TensorShape([dim, vocab]),
            quantisation: .tq1_0, dataOffset: 0)
        let tq1View = try TensorView(descriptor: tq1Desc, bytes: Data(count: tq1Bytes))
        #expect(backend.makeFastLmHeadIfSupported(weights: tq1View, sketchDimension: 64, candidateCount: 32) == nil)
    }

    @Test("32,768-vocab x 256-hidden Q6_K FastLmHead matches full Metal matrixMultiply with >= 64x reduction")
    func largeVocab32KQ6KParityAndCandidateReduction() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let vocab = 32_768
        let dim = 256
        let candidateK = 256
        let blockBytes = 210

        var raw = [UInt8](repeating: 0, count: vocab * blockBytes)
        var rng: UInt64 = 0x2026_0505_6000_0001
        let baseD = Float16(0.01).bitPattern
        for r in 0 ..< vocab {
            let base = r * blockBytes
            // Fill quantized payload bytes deterministically.
            for j in 0 ..< 192 {
                rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                raw[base + j] = UInt8((rng >> 32) & 0xFF)
            }
            // Give leading 64 dims (sub-scales 0..3) stronger variance than trailing 192 dims (scales 4..15).
            for s in 0 ..< 16 {
                rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                let mag: Int8 = s < 4 ? Int8(Int((rng >> 32) % 9) - 4) : Int8(Int((rng >> 32) % 3) - 1)
                raw[base + 192 + s] = UInt8(bitPattern: mag)
            }
            raw[base + 208] = UInt8(baseD & 0xFF)
            raw[base + 209] = UInt8(baseD >> 8)
        }

        // Hidden state with positive energy in leading 64 dims.
        var hiddenArr = GraphFixtures.values(count: dim, seed: 2026_55, scale: 0.15)
        for c in 0 ..< 64 { hiddenArr[c] = 1.5 + Float(c % 7) * 0.1 }

        // Plant a clear winning token at row 24,571 aligned strongly with `hiddenArr[0..<64]`.
        let plantedWinner = 24_571
        let wBase = plantedWinner * blockBytes
        for j in 0 ..< 128 { raw[wBase + j] = 0xFF }  // low nibbles = 15
        for j in 128 ..< 192 { raw[wBase + j] = 0xFF }  // high 2-bits = 3 -> q = 63 -> (q - 32) = +31
        for s in 0 ..< 16 { raw[wBase + 192 + s] = UInt8(bitPattern: s < 4 ? Int8(48) : Int8(2)) }
        let winD = Float16(0.05).bitPattern
        raw[wBase + 208] = UInt8(winD & 0xFF)
        raw[wBase + 209] = UInt8(winD >> 8)

        let wDesc = try TensorDescriptor(
            name: "output_q6k_32k.weight",
            shape: try TensorShape([dim, vocab]),
            quantisation: .q6_K,
            dataOffset: 0)
        let wView = try TensorView(descriptor: wDesc, bytes: Data(raw))

        var hiddenTen = MutableTensor(dataType: .float32, shape: try TensorShape([dim]))
        hiddenTen.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< dim { dst[i] = hiddenArr[i] }
        }
        let hiddenView = try hiddenTen.view(named: "hidden")

        let head = try #require(
            backend.makeFastLmHeadIfSupported(
                weights: wView, sketchDimension: 64, candidateCount: candidateK))
        let fast = try backend.greedyTokenFast(hidden: hiddenView, head: head, exactFallback: true)
        let exact = try backend.greedyTokenFastOrExact(
            hidden: hiddenView, weights: wView, cachedHead: nil, exactFallback: true)

        #expect(fast.tokenID == plantedWinner)
        #expect(exact.token == plantedWinner)
        #expect(fast.tokenID == exact.token)
        #expect(!fast.usedExactFallback)
        #expect(fast.evaluatedCandidates <= candidateK)
        #expect(vocab / max(fast.evaluatedCandidates, 1) >= 64)
    }
}
