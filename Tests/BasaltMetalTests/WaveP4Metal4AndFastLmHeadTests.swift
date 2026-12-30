import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

@Suite("Wave P4 — Metal 4 NAX Capabilities & Seamless FastLmHead Fallback")
struct WaveP4Metal4AndFastLmHeadTests {
    @Test("Metal4Capabilities exposes exact tier matrix and detects live host GPU accurately")
    func metal4CapabilitiesMatrixAndLiveHost() {
        let m30 = Metal4Capabilities.forTier(.metal30, hasMTL4Runtime: false, hasOS27: true)
        #expect(m30.hardwareTier == .metal30)
        #expect(!m30.supportsMTL4CommandBuffer)
        #expect(!m30.supportsInlineTensorOps)
        #expect(!m30.supportsMultiPlaneFP4Tensor)
        #expect(m30.recommendedPrefillWidth == 512)
        #expect(m30.summary == "metal30(prefill=512,nax=false)")

        let m31 = Metal4Capabilities.forTier(.metal31BFloat, hasMTL4Runtime: true, hasOS27: true)
        #expect(m31.hardwareTier == .metal31BFloat)
        #expect(!m31.supportsInlineTensorOps)
        #expect(!m31.supportsMultiPlaneFP4Tensor)
        #expect(m31.recommendedPrefillWidth == 512)

        let m40 = Metal4Capabilities.forTier(.metal40NAX, hasMTL4Runtime: true, hasOS27: true)
        #expect(m40.hardwareTier == .metal40NAX)
        #expect(m40.supportsMTL4CommandBuffer)
        #expect(m40.supportsInlineTensorOps)
        #expect(m40.supportsMultiPlaneFP4Tensor)
        #expect(m40.recommendedPrefillWidth == 1024)
        #expect(m40.summary == "metal40NAX(prefill=1024,nax=true,mxfp4Plane=true)")

        guard let backend = MetalFixtures.backend() else { return }
        let live = backend.metal4Capabilities
        #expect(live.hardwareTier == backend.hardwareTier)
        if !backend.context.device.supportsFamily(.apple10) {
            #expect(!live.supportsInlineTensorOps)
            #expect(live.recommendedPrefillWidth == 512)
        }
    }

    @Test("greedyTokenFastOrExact returns identical greedy argmax with and without cached FastLmHead")
    func greedyTokenFastOrExactBothPaths() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let vocabSize = 4096
        let dim = 128

        var wArr = GraphFixtures.values(count: vocabSize * dim, seed: 2026_40, scale: 0.15)
        var hiddenArr = GraphFixtures.values(count: dim, seed: 2026_41, scale: 0.35)
        for c in 0 ..< 64 {
            hiddenArr[c] *= 2.5
            for r in 0 ..< vocabSize { wArr[r * dim + c] *= 2.0 }
        }
        let plantedWinner = 2468
        for c in 0 ..< dim { wArr[plantedWinner * dim + c] = hiddenArr[c] * 1.6 }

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

        let cachedHead = try backend.makeFastLmHead(
            weights: wView, sketchDimension: 64, candidateCount: 256)
        let fast = try backend.greedyTokenFastOrExact(
            hidden: hiddenView, weights: wView, cachedHead: cachedHead, exactFallback: true)
        let exact = try backend.greedyTokenFastOrExact(
            hidden: hiddenView, weights: wView, cachedHead: nil, exactFallback: true)

        #expect(fast.usedFastPath == true)
        #expect(exact.usedFastPath == false)
        #expect(fast.token == plantedWinner)
        #expect(exact.token == plantedWinner)
        #expect(fast.token == exact.token)
    }
}
