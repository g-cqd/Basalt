import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

@Suite("Wave P7 — 65K Q6_K Large-Vocab FastLmHead Stress, Parity & Latency")
struct WaveP7LiveFastDecodeTests {
    @Test("65,536-vocab x 256-hidden Q6_K FastLmHead matches full Metal GEMV across 3 queries with >= 128x reduction")
    func stress65KQ6KFastLmHeadThreeQueries() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let vocab = 65_536
        let dim = 256
        let candidateK = 256
        let blockBytes = 210

        var raw = [UInt8](repeating: 0, count: vocab * blockBytes)
        var rng: UInt64 = 0x2026_0707_6553_6001
        let baseD = Float16(0.01).bitPattern
        for r in 0 ..< vocab {
            let base = r * blockBytes
            for j in 0 ..< 192 {
                rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                raw[base + j] = UInt8((rng >> 32) & 0xFF)
            }
            // Concentrate variance in the leading 64 dims (sub-scales 0..3) so top-energy column selection picks 0..<64.
            for s in 0 ..< 16 {
                rng = rng &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                let mag: Int8 = s < 4 ? Int8(Int((rng >> 32) % 9) - 4) : Int8(Int((rng >> 32) % 3) - 1)
                raw[base + 192 + s] = UInt8(bitPattern: mag)
            }
            raw[base + 208] = UInt8(baseD & 0xFF)
            raw[base + 209] = UInt8(baseD >> 8)
        }

        // Plant 3 distinct winning rows aligned to disjoint 16-dim sub-blocks inside dims 0..<48.
        let plantedWinners = [12_345, 37_891, 61_009]
        let winD = Float16(0.05).bitPattern
        for (qIdx, winnerRow) in plantedWinners.enumerated() {
            let wBase = winnerRow * blockBytes
            for j in 0 ..< 128 { raw[wBase + j] = 0xFF }
            for j in 128 ..< 192 { raw[wBase + j] = 0xFF }  // q = 63 -> (q - 32) = +31
            for s in 0 ..< 16 {
                let scale: Int8 = (s == qIdx) ? 60 : (s < 4 ? -4 : 1)
                raw[wBase + 192 + s] = UInt8(bitPattern: scale)
            }
            raw[wBase + 208] = UInt8(winD & 0xFF)
            raw[wBase + 209] = UInt8(winD >> 8)
        }

        let wDesc = try TensorDescriptor(
            name: "output_q6k_65k.weight",
            shape: try TensorShape([dim, vocab]),
            quantisation: .q6_K,
            dataOffset: 0)
        let wView = try TensorView(descriptor: wDesc, bytes: Data(raw))

        let head = try #require(
            backend.makeFastLmHeadIfSupported(
                weights: wView, sketchDimension: 64, candidateCount: candidateK))

        let clock = ContinuousClock()
        for (qIdx, expectedWinner) in plantedWinners.enumerated() {
            var hiddenArr = GraphFixtures.values(
                count: dim, seed: UInt64(2026_70 + qIdx), scale: 0.08)
            let activeStart = qIdx * 16
            for c in activeStart ..< (activeStart + 16) {
                hiddenArr[c] = 2.0 + Float(c - activeStart) * 0.05
            }
            var hiddenTen = MutableTensor(dataType: .float32, shape: try TensorShape([dim]))
            hiddenTen.withMutableSpan(of: Float.self) { dst in
                for i in 0 ..< dim { dst[i] = hiddenArr[i] }
            }
            let hiddenView = try hiddenTen.view(named: "hidden_\(qIdx)")

            let t0 = clock.now
            let fast = try backend.greedyTokenFast(
                hidden: hiddenView, head: head, exactFallback: true)
            let fastElapsed = clock.now - t0

            let exact = try backend.greedyTokenFastOrExact(
                hidden: hiddenView, weights: wView, cachedHead: nil, exactFallback: true)

            #expect(fast.tokenID == expectedWinner)
            #expect(exact.token == expectedWinner)
            #expect(fast.tokenID == exact.token)
            #expect(!fast.usedExactFallback)
            #expect(fast.evaluatedCandidates <= candidateK)
            #expect(vocab / max(fast.evaluatedCandidates, 1) >= 128)
            #expect(fastElapsed < .seconds(2), "65K FastLmHead query \(qIdx) took \(fastElapsed)")
        }
    }
}
