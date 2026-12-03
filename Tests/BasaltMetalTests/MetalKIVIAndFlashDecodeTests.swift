import BasaltBackends
import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// Differential verification of KIVI asymmetric 4-bit / 2-bit KV-cache codecs (Liu et al., ICML 2024)
/// on both Host (`InMemoryKeyValueCache`) and Metal (`MetalKeyValueCache` + `kv_append_kivi*` +
/// `attention_split_kivi*`), plus Flash-Decoding split-K attention (`flash_decode_*` + `flash_decode_combine`,
/// Dao et al., 2023).
@Suite("KIVI KV-cache and Flash-Decoding")
struct MetalKIVIAndFlashDecodeTests {
    @Test(arguments: [QuantisationScheme.kivi4, .kivi2])
    func `host and Metal KIVI caches agree bit-for-bit across residual tail and flushed channel blocks`(
        _ scheme: QuantisationScheme
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let shape = try KeyValueCacheShape(
            layerCount: 2, keyValueHeadCount: 2, headDimension: 64, capacity: 80,
            storage: scheme, eviction: .slidingWindow, budgetBytes: 1 << 24)
        let host = try InMemoryKeyValueCache(shape: shape)
        let device = try MetalKeyValueCache(shape: shape, on: backend)

        // Append 17 (partial block 0), 15 (completes block 0 at 32!), 35 (completes block 1 at 64 + 3 residual),
        // then 25 (wraps ring past 80 with slidingWindow eviction!).
        var seed: UInt64 = 101
        for stepCount in [17, 15, 35, 25] {
            let elemCount = stepCount * 2 * 64
            // Inject realistic channel-0 RoPE outlier spike (amplitude 40) vs normal channels (amplitude 1.5)!
            var kVals = GraphFixtures.values(count: elemCount, seed: seed, scale: 1.5)
            for tok in 0 ..< stepCount {
                for h in 0 ..< 2 { kVals[(tok * 2 + h) * 64] *= 25.0 }
            }
            let vVals = GraphFixtures.values(count: elemCount, seed: seed &+ 9, scale: 2.0)
            seed &+= 31
            let tensorShape = try TensorShape([2 * 64, stepCount])
            var kTensor = MutableTensor(dataType: .float32, shape: tensorShape)
            var vTensor = MutableTensor(dataType: .float32, shape: tensorShape)
            kTensor.withMutableSpan(of: Float.self) { dst in
                for i in 0 ..< kVals.count { dst[i] = kVals[i] }
            }
            vTensor.withMutableSpan(of: Float.self) { dst in
                for i in 0 ..< vVals.count { dst[i] = vVals[i] }
            }
            let kView = try kTensor.view(named: "k")
            let vView = try vTensor.view(named: "v")
            for layer in 0 ..< 2 {
                try host.append(keys: kView, values: vView, layer: layer, tokenCount: stepCount)
                try device.append(keys: kView, values: vView, layer: layer, tokenCount: stepCount)
            }

            let len = host.length(ofLayer: 0)
            #expect(device.length(ofLayer: 0) == len)
            for layer in 0 ..< 2 {
                for head in 0 ..< 2 {
                    for plane in [KeyValuePlane.keys, .values] {
                        var hOut = MutableTensor(
                            dataType: .float32, shape: try TensorShape([64, len]))
                        var dOut = MutableTensor(
                            dataType: .float32, shape: try TensorShape([64, len]))
                        try host.read(plane, layer: layer, head: head, into: &hOut)
                        try device.read(plane, layer: layer, head: head, into: &dOut)
                        let hArr = try hOut.toFloat32Array()
                        let dArr = try dOut.toFloat32Array()
                        #expect(
                            hArr == dArr,
                            "\(scheme) \(plane) mismatch at step \(stepCount) L\(layer) H\(head)")
                    }
                }
            }
        }
    }

    @Test(arguments: [QuantisationScheme.kivi4, .kivi2])
    func `compiled Metal KIVI append and split attention match host KIVI forward oracle`(
        _ scheme: QuantisationScheme
    ) async throws {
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

        let shape = try KeyValueCacheShape(
            architecture: fixture.architecture, capacity: 96, storage: scheme,
            eviction: .refuse, budgetBytes: 1 << 24)
        let hostCache = try InMemoryKeyValueCache(shape: shape)
        let gpuCache = try MetalKeyValueCache(shape: shape, on: backend)

        let prepared = await gpuBase.preparingDecode(over: gpuCache)
        #expect(prepared.model.compiledDecoder != nil, "KIVI decode failed: \(prepared.declined ?? "")")

        // Walk 40 single-token steps (crosses the 32-token KIVI per-channel key flush boundary!).
        for pos in 0 ..< 40 {
            let tok = (pos * 5 + 1) % fixture.architecture.vocabularySize
            let expected = try hostModel.logitsOfLastPosition(
                tokens: [tok], positions: [pos], cache: hostCache)
            let produced = try prepared.model.logitsOfLastPosition(
                tokens: [tok], positions: [pos], cache: gpuCache)
            #expect(
                SamplingPolicy.argmax(expected) == SamplingPolicy.argmax(produced),
                "\(scheme) step \(pos) argmax diverged")
            let err = HybridKernelHarness.worstRelativeError(produced, expected)
            #expect(err < 1e-2, "\(scheme) step \(pos) logit error \(err)")
        }
        // Verify L0 and L1 flushed key blocks + residual tail match host KIVI cache (>= 99.9% within 1e-3, <= 1 rounding boundary step).
        for layer in 0 ..< 2 {
            for head in 0 ..< 2 {
                var hK = MutableTensor(dataType: .float32, shape: try TensorShape([64, 40]))
                var dK = MutableTensor(dataType: .float32, shape: try TensorShape([64, 40]))
                try hostCache.read(.keys, layer: layer, head: head, into: &hK)
                try gpuCache.read(.keys, layer: layer, head: head, into: &dK)
                let hArr = try hK.toFloat32Array()
                let dArr = try dK.toFloat32Array()
                let boundaryFlips = (0 ..< hArr.count).count { abs(dArr[$0] - hArr[$0]) > 1e-3 }
                #expect(
                    boundaryFlips <= 2,
                    "\(scheme) L\(layer) H\(head) had \(boundaryFlips) quantization boundary flips")
            }
        }
    }

    @Test(arguments: [(1, 17), (4, 800), (8, 2048), (8, 5)])
    func `Flash-Decoding split-K matches unpartitioned online softmax across context lengths`(
        splits: Int, length: Int
    ) throws {
        guard let backend = MetalFixtures.backend() else { return }
        let ctx = backend.context
        let heads = 8
        let kvHeads = 2
        let hd = 64
        let capacity = length + 64
        let start = 37
        let planeElems = kvHeads * capacity * hd
        let qElems = heads * hd

        let kVals = GraphFixtures.values(count: planeElems, seed: 701, scale: 1.2).map { Float16($0) }
        let vVals = GraphFixtures.values(count: planeElems, seed: 702, scale: 1.2).map { Float16($0) }
        let qVals = GraphFixtures.values(count: qElems, seed: 703, scale: 1.0)

        guard
            let kBuf = ctx.emptyBuffer(byteCount: planeElems * 2),
            let vBuf = ctx.emptyBuffer(byteCount: planeElems * 2),
            let qBuf = ctx.emptyBuffer(byteCount: qElems * 4),
            let partials = ctx.emptyBuffer(byteCount: heads * splits * (hd + 2) * 4),
            let outFD = ctx.emptyBuffer(byteCount: qElems * 4),
            let outRef = ctx.emptyBuffer(byteCount: qElems * 4),
            let fdPair = ctx.flashPipelines.flashDecodePair(headDimension: hd),
            let refPair = ctx.flashPipelines.splitPair(headDimension: hd)
        else {
            Issue.record("could not allocate Flash-Decoding buffers or pipelines")
            return
        }
        qVals.withUnsafeBytes { raw in
            guard let src = raw.baseAddress else { return }
            unsafe qBuf.contents().copyMemory(from: src, byteCount: raw.count)
        }
        kVals.withUnsafeBytes { raw in
            guard let src = raw.baseAddress else { return }
            unsafe kBuf.contents().copyMemory(from: src, byteCount: raw.count)
        }
        vVals.withUnsafeBytes { raw in
            guard let src = raw.baseAddress else { return }
            unsafe vBuf.contents().copyMemory(from: src, byteCount: raw.count)
        }

        var params = AttentionParams(
            headCount: UInt32(heads), keyValueHeadCount: UInt32(kvHeads),
            headDimension: UInt32(hd), length: UInt32(length), tokenCount: 1,
            capacity: UInt32(capacity), start: UInt32(start), layer: 0,
            scale: 1.0 / Float(hd).squareRoot(), layerCount: 1, splitCount: UInt32(splits))
        let scratchBytes = (hd + 2) * 8 * 4

        guard let cmd = ctx.queue.makeCommandBuffer(),
            let enc = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)
        else { return }

        // Reference single-TG split reduction
        enc.setComputePipelineState(refPair.float16)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kBuf, offset: 0, index: 1)
        enc.setBuffer(vBuf, offset: 0, index: 2)
        enc.setBuffer(outRef, offset: 0, index: 3)
        unsafe enc.setBytes(&params, length: MemoryLayout<AttentionParams>.stride, index: 4)
        enc.setThreadgroupMemoryLength(scratchBytes, index: 0)
        enc.dispatchThreadgroups(
            MTLSize(width: heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))

        // Flash-Decoding Stage 1 (`tg.z = splits`) + barrier + Stage 2 combine
        enc.setComputePipelineState(fdPair.float16)
        enc.setBuffer(partials, offset: 0, index: 3)
        unsafe enc.setBytes(&params, length: MemoryLayout<AttentionParams>.stride, index: 4)
        enc.setThreadgroupMemoryLength(scratchBytes, index: 0)
        enc.dispatchThreadgroups(
            MTLSize(width: heads, height: 1, depth: splits),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)

        enc.setComputePipelineState(ctx.pipeline(.flashDecodeCombine))
        enc.setBuffer(partials, offset: 0, index: 0)
        enc.setBuffer(outFD, offset: 0, index: 1)
        unsafe enc.setBytes(&params, length: MemoryLayout<AttentionParams>.stride, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: heads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        #expect(cmd.error == nil)

        let pFD = unsafe outFD.contents().assumingMemoryBound(to: Float.self)
        let pRef = unsafe outRef.contents().assumingMemoryBound(to: Float.self)
        let got = (0 ..< qElems).map { unsafe pFD[$0] }
        let want = (0 ..< qElems).map { unsafe pRef[$0] }
        let err = HybridKernelHarness.worstRelativeError(got, want)
        #expect(err < 1e-5, "Flash-Decoding splits=\(splits) L=\(length) error=\(err)")
    }
}
