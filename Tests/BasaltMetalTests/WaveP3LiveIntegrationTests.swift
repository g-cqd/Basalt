import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

@Suite("Wave P3 — MetalBackend FastLmHead Integration & Hardware Tier Diagnostics")
struct WaveP3LiveIntegrationTests {
    @Test("MetalBackend.makeFastLmHead + greedyTokenFast match CPU argmax with >= 16x candidate reduction")
    func metalBackendFastLmHeadEndToEnd() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let vocabSize = 4096
        let dim = 128
        let candidateK = 256

        var wArr = GraphFixtures.values(count: vocabSize * dim, seed: 2026_03, scale: 0.15)
        var hiddenArr = GraphFixtures.values(count: dim, seed: 2026_04, scale: 0.35)
        for c in 0 ..< 64 {
            hiddenArr[c] *= 2.5
            for r in 0 ..< vocabSize { wArr[r * dim + c] *= 2.0 }
        }
        let plantedWinner = 3071
        for c in 0 ..< dim { wArr[plantedWinner * dim + c] = hiddenArr[c] * 1.5 }

        // Exact CPU full-vocab argmax reference.
        var cpuBestTok = 0
        var cpuBestLogit: Float = -.infinity
        for r in 0 ..< vocabSize {
            let base = r * dim
            var dot: Float = 0
            for c in 0 ..< dim { dot += wArr[base + c] * hiddenArr[c] }
            if dot > cpuBestLogit {
                cpuBestLogit = dot
                cpuBestTok = r
            }
        }

        // Pack weights as FP16 TensorView and hidden state as FP32 TensorView.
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

        var hiddenTen = MutableTensor(dataType: .float32, shape: try TensorShape([dim]))
        hiddenTen.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< hiddenArr.count { dst[i] = hiddenArr[i] }
        }
        let hiddenView = try hiddenTen.view(named: "hidden")

        let head = try backend.makeFastLmHead(
            weights: wView, sketchDimension: 64, candidateCount: candidateK)
        let res = try backend.greedyTokenFast(hidden: hiddenView, head: head, exactFallback: true)

        #expect(res.tokenID == cpuBestTok)
        #expect(abs(res.logit - cpuBestLogit) < 0.1)
        #expect(res.evaluatedCandidates <= candidateK)
        #expect(vocabSize / max(res.evaluatedCandidates, 1) >= 16)
        #expect(!res.usedExactFallback)
    }

    @Test("MetalBackend.hardwareTier matches MetalHardwareTier.detect(for:) on the live GPU")
    func metalBackendHardwareTierMatchesDeviceDetection() {
        guard let backend = MetalFixtures.backend() else { return }
        #expect(backend.hardwareTier == MetalHardwareTier.detect(for: backend.context.device))
    }
}
