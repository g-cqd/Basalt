import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

@Suite("Wave P6 — NAX Dispatch Guard & Speculative Batch FastLmHead Verification")
struct WaveP6NAXDispatchAndDFlashFastHeadTests {
    @Test("naxKernelIfAvailable and canDispatchNAXGemm enforce Apple10+ NAX tier and dtype guards")
    func naxDispatchGuardsAcrossTiers() {
        let m30 = Metal4Capabilities.forTier(.metal30, hasMTL4Runtime: false, hasOS27: true)
        #expect(m30.naxKernelIfAvailable(for: .float16) == nil)
        #expect(m30.naxKernelIfAvailable(for: .bfloat16) == nil)

        let m31 = Metal4Capabilities.forTier(.metal31BFloat, hasMTL4Runtime: true, hasOS27: true)
        #expect(m31.naxKernelIfAvailable(for: .float16) == nil)
        #expect(m31.naxKernelIfAvailable(for: .bfloat16) == nil)

        let m40 = Metal4Capabilities.forTier(.metal40NAX, hasMTL4Runtime: true, hasOS27: true)
        #expect(m40.naxKernelIfAvailable(for: .float16) == "gemm_nax_fp16_f32a")
        #expect(m40.naxKernelIfAvailable(for: .bfloat16) == "gemm_nax_bf16_f32a")
        #expect(m40.naxKernelIfAvailable(for: .float32) == nil)

        guard let backend = MetalFixtures.backend() else { return }
        if !backend.context.device.supportsFamily(.apple10) {
            #expect(backend.canDispatchNAXGemm(for: .float16) == false)
            #expect(backend.canDispatchNAXGemm(for: .bfloat16) == false)
        }
    }

    @Test("greedyTokensFastBatch verifies 4 speculative draft rows against CPU argmax with >= 16x reduction")
    func greedyTokensFastBatchMatchesCPUOracle() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let vocab = 4096
        let dim = 128
        let draftRows = 4
        let candidateK = 256

        var wArr = GraphFixtures.values(count: vocab * dim, seed: 2026_60, scale: 0.12)
        for c in 0 ..< 64 {
            for r in 0 ..< vocab { wArr[r * dim + c] *= 2.0 }
        }

        // Construct 4 distinct speculative hidden rows and plant 4 distinct winning tokens.
        let plantedWinners = [512, 1337, 2890, 3999]
        var hiddenBatch = [Float](repeating: 0, count: draftRows * dim)
        for row in 0 ..< draftRows {
            var h = GraphFixtures.values(count: dim, seed: UInt64(2026_61 + row), scale: 0.35)
            for c in 0 ..< 64 { h[c] *= 2.5 }
            for c in 0 ..< dim {
                hiddenBatch[row * dim + c] = h[c]
                wArr[plantedWinners[row] * dim + c] = h[c] * 1.6
            }
        }

        // Compute exact CPU argmax for all 4 speculative draft rows.
        var cpuWinners: [Int] = []
        for row in 0 ..< draftRows {
            let hBase = row * dim
            var bestTok = 0
            var bestLogit: Float = -.infinity
            for r in 0 ..< vocab {
                let wBase = r * dim
                var acc: Float = 0
                for c in 0 ..< dim { acc += wArr[wBase + c] * hiddenBatch[hBase + c] }
                if acc > bestLogit {
                    bestLogit = acc
                    bestTok = r
                }
            }
            cpuWinners.append(bestTok)
        }

        var fp16Bytes = Data(capacity: vocab * dim * 2)
        for v in wArr {
            let bits = Float16(v).bitPattern
            fp16Bytes.append(UInt8(bits & 0xFF))
            fp16Bytes.append(UInt8(bits >> 8))
        }
        let wDesc = try TensorDescriptor(
            name: "output_batch.weight",
            shape: try TensorShape([dim, vocab]),
            quantisation: .none(.float16),
            dataOffset: 0)
        let wView = try TensorView(descriptor: wDesc, bytes: fp16Bytes)

        var hiddenTen = MutableTensor(dataType: .float32, shape: try TensorShape([dim, draftRows]))
        hiddenTen.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< hiddenBatch.count { dst[i] = hiddenBatch[i] }
        }
        let hiddenView = try hiddenTen.view(named: "hidden_batch")

        let head = try backend.makeFastLmHead(
            weights: wView, sketchDimension: 64, candidateCount: candidateK)
        let results = try backend.greedyTokensFastBatch(
            hiddenRows: hiddenView, rowCount: draftRows, head: head, exactFallback: true)

        #expect(results.count == draftRows)
        for row in 0 ..< draftRows {
            #expect(results[row].tokenID == cpuWinners[row])
            #expect(results[row].tokenID == plantedWinners[row])
            #expect(results[row].evaluatedCandidates <= candidateK)
            #expect(vocab / max(results[row].evaluatedCandidates, 1) >= 16)
        }
    }
}
