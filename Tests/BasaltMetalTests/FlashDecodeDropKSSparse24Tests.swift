import BasaltBackends
import BasaltCore
import BasaltFormats
import BasaltMetal
import Foundation
import Testing

@Suite("Flash-Decoding compiled dispatch, DropKS Strassen-Winograd & metalSPARSE 2:4")
struct FlashDecodeDropKSSparse24Tests {
    @Test func `Compiled Metal Flash-Decoding split-K matches standard register split on SmolLM2`()
        async throws
    {
        let path = "/tmp/basalt-models/SmolLM2-135M-Instruct-Q8_0.gguf"
        guard FileManager.default.fileExists(atPath: path) else { return }
        let weights = try GGUFFormat.load(at: URL(fileURLWithPath: path))
        let (dispatcher, _) = BackendDispatcher.discovering([MetalBackend.self, ReferenceBackend.self])
        let metal = try #require(dispatcher.backends.compactMap { $0 as? MetalBackend }.first)
        let model = try LanguageModel(weights: weights, dispatcher: dispatcher)

        // Small capacity (< 2048) -> standard single-threadgroup split
        let smallShape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 128, storage: .none(.float16),
            budgetBytes: 64 * 1024 * 1024)
        let smallCache = try MetalKeyValueCache(shape: smallShape, on: metal)
        let (stdModel, _) = await model.preparingDecode(over: smallCache, chaining: 1)

        // Long-context capacity (>= 2048, headCount = 9 <= 16) -> auto-dispatches Flash-Decoding split-K!
        let longShape = try KeyValueCacheShape(
            architecture: weights.architecture, capacity: 2048, storage: .none(.float16),
            budgetBytes: 128 * 1024 * 1024)
        let longCache = try MetalKeyValueCache(shape: longShape, on: metal)
        let (fdModel, _) = await model.preparingDecode(over: longCache, chaining: 1)
        #expect(fdModel.compiledDecoder != nil)

        // Verify exact greedy parity across 24 prompt tokens + 8 decoded tokens!
        let prompt = [1, 464, 3139, 286, 4881, 318, 257, 1402, 1748, 287, 262, 1752, 286, 4881, 13]
        let stdGen = try stdModel.generate(
            prompt: prompt, maximumTokens: 8, cache: smallCache, policy: .greedy)
        let fdGen = try fdModel.generate(
            prompt: prompt, maximumTokens: 8, cache: longCache, policy: .greedy)
        #expect(fdGen.tokens == stdGen.tokens, "Flash-Decoding split-K diverged from standard split")
    }

    @Test func `DropKS 1-level Strassen-Winograd with <bos> row peeling matches exact GEMM`() throws {
        // Test with <bos> row 0 carrying 100x outlier activations + even body [32, 32] x [32, 32]!
        let m = 33  // 1 <bos> row + 32 body rows (even!)
        let k = 32
        let n = 32
        var a = MutableTensor(dataType: .float32, shape: try TensorShape([k, m]))
        var w = MutableTensor(dataType: .float32, shape: try TensorShape([k, n]))
        var bias = MutableTensor(dataType: .float32, shape: try TensorShape([n]))
        a.withMutableSpan(of: Float.self) { dst in
            for r in 0 ..< m {
                let scale: Float = r == 0 ? 100.0 : 0.1
                for c in 0 ..< k { dst[r * k + c] = Float(((r * 17 + c * 13) % 19) - 9) * scale }
            }
        }
        w.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< dst.count { dst[i] = Float(((i * 11) % 23) - 11) * 0.05 }
        }
        bias.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< n { dst[i] = Float(i) * 0.02 - 0.3 }
        }

        let req = try MatrixMultiplyRequest(
            input: try a.view(named: "a"), weights: try w.view(named: "w"),
            bias: try bias.view(named: "b"))
        let ref = ReferenceBackend()
        var refOut = MutableTensor(dataType: .float32, shape: req.outputShape)
        var dropksOut = MutableTensor(dataType: .float32, shape: req.outputShape)
        try ref.matrixMultiply(req, into: &refOut)
        try DropKSStrassen.matrixMultiply(
            req, into: &dropksOut, backend: ref, peelLeadingRows: 1, minimumDimension: 32)

        let rArr = try refOut.toFloat32Array()
        let dArr = try dropksOut.toFloat32Array()
        var maxErr: Float = 0
        for i in 0 ..< rArr.count { maxErr = Swift.max(maxErr, abs(rArr[i] - dArr[i])) }
        #expect(maxErr < 1e-3, "DropKS Strassen-Winograd diverged from exact GEMM: maxErr=\(maxErr)")
    }

    @Test func `metalSPARSE 2:4 GPU GEMV matches host reference and cuts weight footprint by 43.75%`()
        throws
    {
        let (dispatcher, _) = BackendDispatcher.discovering([MetalBackend.self])
        let metal = try #require(dispatcher.backends.compactMap { $0 as? MetalBackend }.first)

        let rows = 128
        let cols = 256
        var dense = [Float](repeating: 0, count: rows * cols)
        for i in 0 ..< dense.count {
            dense[i] = Float(((i * 37) % 41) - 20) * 0.05
        }
        let packed = try Sparse24Format.pack(dense, rows: rows, columns: cols)
        let denseFP16Bytes = rows * cols * 2
        // 4.5 bytes per 4 elements vs 8 bytes FP16 = 56.25% of FP16 size (43.75% smaller!)
        #expect(packed.compressedByteCount * 16 == denseFP16Bytes * 9)

        let x = (0 ..< cols).map { Float(($0 * 13) % 17 - 8) * 0.1 }
        let hostY = try Sparse24Format.gemv(packed, vector: x)
        let gpuY = try metal.sparse24GEMV(packed, vector: x)
        var maxErr: Float = 0
        for i in 0 ..< rows { maxErr = Swift.max(maxErr, abs(hostY[i] - gpuY[i])) }
        #expect(maxErr < 1e-4, "metalSPARSE 2:4 GPU GEMV diverged from host oracle: maxErr=\(maxErr)")
    }

    @Test func `Compiled Metal MoE gather_mm_f16 matches per-expert ReferenceBackend oracle`() throws {
        let (dispatcher, _) = BackendDispatcher.discovering([MetalBackend.self])
        let metal = try #require(dispatcher.backends.compactMap { $0 as? MetalBackend }.first)
        let ref = ReferenceBackend()

        let inner = 64
        let outRows = 48
        let experts = 4
        let tokens = 3
        let topK = 2

        // Build 3D stacked FP16 experts [K=64, N=48, E=4]
        var stacked = MutableTensor(dataType: .float16, shape: try TensorShape([inner, outRows, experts]))
        stacked.withMutableSpan(of: Float16.self) { dst in
            for i in 0 ..< dst.count {
                dst[i] = Float16(Float(((i * 19) % 29) - 14) * 0.04)
            }
        }
        var input = MutableTensor(dataType: .float32, shape: try TensorShape([inner, tokens]))
        input.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< dst.count {
                dst[i] = Float(((i * 7) % 13) - 6) * 0.1
            }
        }
        let chosen = [2, 0, 1, 3, 3, 2]  // 3 tokens × top-2 experts

        let stackedView = try stacked.view(named: "experts")
        let gpuOut = try metal.gatherMatrixMultiply(
            stackedWeights: stackedView, input: try input.view(named: "x"),
            expertIndices: chosen, topK: topK)
        let gpuArr = try gpuOut.toFloat32Array()

        // Verify every (token, slot) pair against slicing the individual expert via ReferenceBackend!
        for t in 0 ..< tokens {
            let xRow = try input.view(named: "x").rows(t ..< (t + 1))
            for s in 0 ..< topK {
                let pair = t * topK + s
                let expertId = chosen[pair]
                let wExpert = try stackedView.expertSlice(expertId)
                let req = try MatrixMultiplyRequest(input: xRow, weights: wExpert)
                var refOut = MutableTensor(dataType: .float32, shape: req.outputShape)
                try ref.matrixMultiply(req, into: &refOut)
                let refArr = try refOut.toFloat32Array()
                for r in 0 ..< outRows {
                    let diff = abs(gpuArr[pair * outRows + r] - refArr[r])
                    #expect(diff < 1e-3, "gather_mm_f16 mismatch at pair=\(pair) row=\(r): \(diff)")
                }
            }
        }
    }

    @Test func `RadixPrefixCache shares common prefixes, splits edges, and evicts LRU leaves`() throws {
        let radix = RadixPrefixCache()
        // Insert conversation turn 1: [1, 2, 3, 4, 5] -> slots [10, 11, 12, 13, 14]
        let added1 = try radix.insert(tokens: [1, 2, 3, 4, 5], slots: [10, 11, 12, 13, 14])
        #expect(added1 == 5)
        #expect(radix.cachedTokenCount == 5)

        // Insert sibling branch sharing [1, 2, 3]: [1, 2, 3, 6, 7] -> slots [10, 11, 12, 20, 21]
        let added2 = try radix.insert(tokens: [1, 2, 3, 6, 7], slots: [10, 11, 12, 20, 21])
        #expect(added2 == 2)
        #expect(radix.cachedTokenCount == 7)

        // Query a continuation of branch 2: matches all 5 tokens [1, 2, 3, 6, 7]
        let m2 = radix.matchPrefix([1, 2, 3, 6, 7, 8, 9])
        #expect(m2.matchedTokenCount == 5)
        #expect(m2.slotIndices == [10, 11, 12, 20, 21])

        // Branch 1 ([4, 5]) is now older than Branch 2 ([6, 7]); LRU eviction must drop [4, 5] first!
        let freed = radix.evictLRU(atLeast: 2)
        #expect(freed == [13, 14])
        #expect(radix.cachedTokenCount == 5)
        // Shared prefix + branch 2 remain intact!
        let after = radix.matchPrefix([1, 2, 3, 6, 7])
        #expect(after.matchedTokenCount == 5)
        #expect(after.slotIndices == [10, 11, 12, 20, 21])
    }
}
