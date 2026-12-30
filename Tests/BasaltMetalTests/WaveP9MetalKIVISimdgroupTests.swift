import BasaltBackends
import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

@Suite("Wave P9 — Hardware simdgroup_float8x8 KIVI4 FlashAttention & Barrier-Reduced HybridChunked")
struct WaveP9MetalKIVISimdgroupTests {
    @Test("Direct attention_flash_kivi4 vs attention_split_kivi4 parity across 2 layers (< 1e-4)")
    func directFlashVsSplitKIVI4KernelParity() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let ctx = backend.context
        let heads = 4
        let kvHeads = 2
        let hd = 64
        let seqLen = 64
        let cap = 128
        let shape = try KeyValueCacheShape(
            layerCount: 2, keyValueHeadCount: kvHeads, headDimension: hd, capacity: cap,
            storage: .kivi4, eviction: .refuse, budgetBytes: 1 << 24)
        let cache = try MetalKeyValueCache(shape: shape, on: backend)
        for layer in 0 ..< 2 {
            var kTen = MutableTensor(dataType: .float32, shape: try TensorShape([hd, kvHeads, seqLen]))
            var vTen = MutableTensor(dataType: .float32, shape: try TensorShape([hd, kvHeads, seqLen]))
            let kVals = GraphFixtures.values(
                count: hd * kvHeads * seqLen, seed: UInt64(101 + layer * 10), scale: 2.0)
            let vVals = GraphFixtures.values(
                count: hd * kvHeads * seqLen, seed: UInt64(102 + layer * 10), scale: 2.0)
            kTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< kVals.count { dst[i] = kVals[i] } }
            vTen.withMutableSpan(of: Float.self) { dst in for i in 0 ..< vVals.count { dst[i] = vVals[i] } }
            try cache.append(
                keys: try kTen.view(named: "k"), values: try vTen.view(named: "v"),
                layer: layer, tokenCount: seqLen)
        }

        let qVals = GraphFixtures.values(count: seqLen * heads * hd, seed: 103, scale: 2.0)
        let qBuf = try #require(
            unsafe ctx.device.makeBuffer(bytes: qVals, length: qVals.count * 4, options: .storageModeShared))
        let outFlash = try #require(ctx.emptyBuffer(byteCount: qVals.count * 4))
        let outSplit = try #require(ctx.emptyBuffer(byteCount: qVals.count * 4))
        let flashPipe = try #require(ctx.flashPipelines.flashKIVIPair(headDimension: hd)?.kivi4)
        let splitPipe = try #require(ctx.flashPipelines.splitPair(headDimension: hd)?.kivi4)

        for layer in 0 ..< 2 {
            var params = AttentionParams(
                headCount: UInt32(heads), keyValueHeadCount: UInt32(kvHeads),
                headDimension: UInt32(hd), length: UInt32(seqLen), tokenCount: UInt32(seqLen),
                capacity: UInt32(cap), start: 0, layer: UInt32(layer), scale: 1.0 / Float(hd).squareRoot(),
                layerCount: 2, splitCount: 1, bidirectional: 0, slidingWindow: 0, cacheHeadStride: 0)
            let cb = try #require(ctx.queue.makeCommandBuffer())
            let enc = try #require(cb.makeComputeCommandEncoder())
            enc.setComputePipelineState(flashPipe)
            enc.setBuffer(qBuf, offset: 0, index: 0)
            enc.setBuffer(cache.planes.keys, offset: 0, index: 1)
            enc.setBuffer(cache.planes.values, offset: 0, index: 2)
            enc.setBuffer(outFlash, offset: 0, index: 3)
            unsafe enc.setBytes(&params, length: MemoryLayout<AttentionParams>.stride, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: heads, height: (seqLen + 7) / 8, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.setComputePipelineState(splitPipe)
            enc.setBuffer(qBuf, offset: 0, index: 0)
            enc.setBuffer(cache.planes.keys, offset: 0, index: 1)
            enc.setBuffer(cache.planes.values, offset: 0, index: 2)
            enc.setBuffer(outSplit, offset: 0, index: 3)
            unsafe enc.setBytes(&params, length: MemoryLayout<AttentionParams>.stride, index: 4)
            enc.setThreadgroupMemoryLength(8 * (hd + 2) * 4, index: 0)
            enc.dispatchThreadgroups(
                MTLSize(width: heads, height: seqLen, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()

            let fPtr = unsafe outFlash.contents().bindMemory(to: Float.self, capacity: qVals.count)
            let sPtr = unsafe outSplit.contents().bindMemory(to: Float.self, capacity: qVals.count)
            var maxDiff: Float = 0
            for i in 0 ..< qVals.count { maxDiff = max(maxDiff, unsafe abs(fPtr[i] - sPtr[i])) }
            #expect(maxDiff < 1e-4, "layer \(layer) attention_flash_kivi4 vs split maxDiff=\(maxDiff)")
        }
    }

    @Test(
        "simdgroup_float8x8 attention_flash_kivi4 matches host KIVI4 forward oracle across multi-block sequences",
        arguments: [64, 512])
    func simdgroupKIVI4FlashAttentionParityAndTiming(_ seqLen: Int) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        var fixture = GraphFixtures(
            width: 128, heads: 4, keyValueHeads: 2, headDimension: 64, feedForward: 256,
            layers: 2, pairing: .halved)
        fixture.fill(attentionBiases: false)
        let weights = try fixture.build(storage: .float32)

        let hostModel = try LanguageModel(
            weights: weights, dispatcher: BackendDispatcher(backends: [ReferenceBackend()]))
        let gpuBase = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))

        let capacity = seqLen + 64
        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: capacity, storage: .kivi4,
            eviction: .refuse, budgetBytes: 1 << 25)
        let hostCache = try InMemoryKeyValueCache(shape: shape)
        let gpuCache = try MetalKeyValueCache(shape: shape, on: backend)

        let (gpuModel, compileErrors) = await gpuBase.preparingPrefill(
            widths: [64, 128, 256, 512].filter { $0 <= capacity }, over: gpuCache)
        #expect(compileErrors.isEmpty, "KIVI4 prefill compile errors: \(compileErrors)")

        let tokens = (0 ..< seqLen).map { ($0 * 11 + 5) % fixture.architecture.vocabularySize }
        let positions = Array(0 ..< seqLen)
        let hostLogits = try hostModel.forward(tokens: tokens, positions: positions, cache: hostCache)

        let clock = ContinuousClock()
        let t0 = clock.now
        let gpuLogits = try gpuModel.forward(tokens: tokens, positions: positions, cache: gpuCache)
        let gpuElapsed = clock.now - t0

        let hVals = try hostLogits.toFloat32Array()
        let gVals = try gpuLogits.toFloat32Array()
        #expect(hVals.count == gVals.count)
        let vocab = fixture.architecture.vocabularySize
        var maxDiff: Float = 0
        for i in 0 ..< hVals.count { maxDiff = max(maxDiff, abs(hVals[i] - gVals[i])) }
        let relErr = HybridKernelHarness.worstRelativeError(gVals, hVals)
        var argmaxMatches = 0
        for t in 0 ..< seqLen {
            let hRow = Array(hVals[(t * vocab) ..< ((t + 1) * vocab)])
            let gRow = Array(gVals[(t * vocab) ..< ((t + 1) * vocab)])
            if SamplingPolicy.argmax(hRow) == SamplingPolicy.argmax(gRow) { argmaxMatches += 1 }
        }
        #expect(argmaxMatches == seqLen, "N=\(seqLen) argmax matched \(argmaxMatches)/\(seqLen)")
        #expect(
            relErr < 1e-2,
            "simdgroup_float8x8 attention_flash_kivi4 (N=\(seqLen)) relErr=\(relErr), maxDiff=\(maxDiff), elapsed=\(gpuElapsed)"
        )
        if seqLen <= 64 {
            #expect(maxDiff < 1e-3, "N=\(seqLen) maxDiff=\(maxDiff)")
        }
        #expect(gpuElapsed < .seconds(5), "N=\(seqLen) KIVI4 prefill took \(gpuElapsed)")
    }

    @Test("Barrier-reduced HybridChunked delta_rule_chunked matches eager HybridReference across N=128 tokens")
    func hybridChunked128TokenParity() throws {
        guard let harness = HybridKernelHarness() else { return }
        let shape = HybridReference.Delta(
            keyHeads: 4, valueHeads: 8, keyDimension: 128, valueDimension: 128, grouped: true)
        let tokens = 128
        let keyWidth = shape.keyHeads * shape.keyDimension
        let valueWidth = shape.valueHeads * shape.valueDimension
        let stride = 2 * keyWidth + valueWidth

        let conv = GraphFixtures.values(count: tokens * stride, seed: 2026_09_01, scale: 2)
        let qk = HybridReference.l2Normalise(
            input: conv, inputStride: stride, heads: 2 * shape.keyHeads, keyHeads: shape.keyHeads,
            dimension: shape.keyDimension, tokens: tokens, epsilon: 1e-6,
            queryScale: 1 / Float(shape.keyDimension).squareRoot())
        let beta = GraphFixtures.values(count: tokens * shape.valueHeads, seed: 2026_09_02, scale: 3)
        let alpha = GraphFixtures.values(count: tokens * shape.valueHeads, seed: 2026_09_03, scale: 3)
        let timeStepBias = GraphFixtures.values(count: shape.valueHeads, seed: 2026_09_04, scale: 1)
        let decayRate = GraphFixtures.values(count: shape.valueHeads, seed: 2026_09_05, scale: 1)
            .map { -abs($0) - 0.01 }
        let initialState = GraphFixtures.values(
            count: shape.valueHeads * shape.valueDimension * shape.keyDimension,
            seed: 2026_09_06, scale: 0.5)

        var expectedState = initialState
        let expected = HybridReference.delta(
            shape, qk: qk, conv: conv, convStride: stride,
            beta: beta, alpha: alpha, timeStepBias: timeStepBias,
            decayRate: decayRate, state: &expectedState, tokens: tokens)

        let stateBuf = harness.buffer(initialState)
        let outBuf = harness.buffer([Float](repeating: .nan, count: expected.count))
        let rowsPerGroup = DeltaParams.chunkedRowsPerThreadgroup
        try harness.run(
            .deltaRuleChunked,
            threadgroups: MTLSize(
                width: (shape.valueDimension + rowsPerGroup - 1) / rowsPerGroup,
                height: shape.valueHeads, depth: 1),
            buffers: [
                harness.buffer(qk), harness.buffer(conv), harness.buffer(beta),
                harness.buffer(alpha), harness.buffer(timeStepBias), harness.buffer(decayRate),
                stateBuf, outBuf
            ],
            parameters: DeltaParams(
                keyHeadCount: UInt32(shape.keyHeads),
                valueHeadCount: UInt32(shape.valueHeads),
                keyHeadDimension: UInt32(shape.keyDimension),
                valueHeadDimension: UInt32(shape.valueDimension),
                tokens: UInt32(tokens),
                grouped: 1,
                stateOffset: 0,
                valueStride: UInt32(stride)))

        let gotOut = harness.floats(outBuf, count: expected.count)
        let gotState = harness.floats(stateBuf, count: expectedState.count)
        var maxOutDiff: Float = 0
        for i in 0 ..< expected.count { maxOutDiff = max(maxOutDiff, abs(gotOut[i] - expected[i])) }
        var maxStateDiff: Float = 0
        for i in 0 ..< expectedState.count {
            maxStateDiff = max(maxStateDiff, abs(gotState[i] - expectedState[i]))
        }
        #expect(maxOutDiff < 1e-2, "HybridChunked N=128 output maxDiff=\(maxOutDiff)")
        #expect(maxStateDiff < 1e-2, "HybridChunked N=128 state maxDiff=\(maxStateDiff)")
    }
}
