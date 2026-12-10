public import BasaltCore
import Foundation
import Metal
import Synchronization

extension MetalDFlash2Accelerator {
    struct DraftLayerContext {
        let blockLen: Int
        let appendPSO: any MTLComputePipelineState
        let attnPSO: any MTLComputePipelineState
        let attnScratchBytes: Int
    }

    public func inject(
        layerInputs: [Int: MutableTensor],
        positions: [Int],
        into draftCache: any KeyValueCache
    ) throws(EngineError) {
        let tokenCount = positions.count
        guard tokenCount > 0 else { return }
        guard let metalCache = draftCache as? MetalKeyValueCache else {
            var fallback = model
            fallback.accelerator = nil
            try fallback.inject(layerInputs: layerInputs, positions: positions, into: draftCache)
            return
        }
        let d = model.architecture.embeddingDimension
        let kvHeads = model.architecture.keyValueHeadCount
        let hd = model.architecture.headDimension
        var tapArrays: [[Float]] = []
        tapArrays.reserveCapacity(model.metadata.targetLayers.count)
        for id in model.metadata.targetLayers {
            guard let t = layerInputs[id] else { throw EngineError.missingTensor(name: "layer_inp.\(id)") }
            tapArrays.append(try t.toFloat32Array())
        }

        let maxChunk = 8
        let res: Result<Void, EngineError> = state.withLock { s in
            do throws(EngineError) {
                var start = 0
                while start < tokenCount {
                    let chunk = Swift.min(maxChunk, tokenCount - start)
                    let posSlice = Array(positions[start ..< (start + chunk)])
                    fillConcat(tapArrays: tapArrays, startToken: start, count: chunk, dim: d, into: s.injectConcatBuf)
                    fillRotary(
                        positions: posSlice, heads: kvHeads, headDim: hd, cos: s.injectCosBuf, sin: s.injectSinBuf)
                    try encodeInjectChunk(chunk: chunk, cache: metalCache, scratch: s)
                    start += chunk
                }
                return .success(())
            } catch { return .failure(error) }
        }
        try res.get()
    }

    public func draftBlock(
        anchorToken: Int,
        startPosition: Int,
        maximumDraft: Int,
        cache draftCache: any KeyValueCache,
        sampling: DFlash2DraftSampling,
        generator: inout SeededGenerator
    ) throws(EngineError) -> DFlash2Proposal {
        let nDraft = Swift.min(Swift.max(maximumDraft, 0), Swift.max(model.metadata.blockSize - 1, 0))
        guard nDraft > 0 else { return DFlash2Proposal(tokens: [], distributions: []) }
        guard let metalCache = draftCache as? MetalKeyValueCache else {
            var fallback = model
            fallback.accelerator = nil
            return try fallback.draftBlock(
                anchorToken: anchorToken, startPosition: startPosition, maximumDraft: maximumDraft,
                cache: draftCache, sampling: sampling, generator: &generator)
        }

        let blockLen = nDraft + 1
        let positions = (0 ..< blockLen).map { startPosition + $0 }
        let savedLength = metalCache.length(ofLayer: 0)
        let topK = Swift.min(
            model.metadata.isDFlash2 ? model.metadata.selectorTopK : 1,
            Swift.min(32, model.target.architecture.vocabularySize))
        let rank = model.metadata.selectorRank

        let gpuOutcome: Result<(topK: [[(token: Int, logit: Float)]], gates: [Float]?), EngineError> =
            state.withLock { s in
                do throws(EngineError) {
                    try fillBlockEmbeddings(anchorToken: anchorToken, blockLen: blockLen, into: s.hiddenA)
                    fillRotary(
                        positions: positions, heads: model.architecture.headCount,
                        headDim: model.architecture.headDimension, cos: s.qCosBuf, sin: s.qSinBuf)
                    fillRotary(
                        positions: positions, heads: model.architecture.keyValueHeadCount,
                        headDim: model.architecture.headDimension, cos: s.kCosBuf, sin: s.kSinBuf)
                    try encodeDraftBlock(blockLen: blockLen, topK: topK, cache: metalCache, scratch: s)
                    try metalCache.truncate(toLength: savedLength)
                    return .success(readTopKAndGates(nDraft: nDraft, topK: topK, rank: rank, scratch: s))
                } catch {
                    try? metalCache.truncate(toLength: savedLength)
                    return .failure(error)
                }
            }
        let pair = try gpuOutcome.get()
        return try model.selectPathFromTopK(
            anchorToken: anchorToken, topKPerPosition: pair.topK, gateVals: pair.gates,
            sampling: sampling, generator: &generator)
    }

    /// GPU-fused target LM-head projection + greedy `argmax` (`32 B` readback instead of `5.3 MiB` logits!).
    public func greedyTargetArgmax(normalised: MutableTensor, rows: Int) throws(EngineError) -> [Int]? {
        guard rows >= 1, rows <= Swift.max(model.metadata.blockSize, 8),
            model.target.support.finalLogitSoftcap == nil
        else { return nil }
        let d = model.architecture.embeddingDimension
        let vals = try normalised.toFloat32Array()
        guard vals.count >= d * rows else { return nil }
        let outcome: Result<[Int], EngineError> = state.withLock { s in
            do throws(EngineError) {
                vals.withUnsafeBytes { raw in
                    _ = unsafe memcpy(s.normBuf.contents(), raw.baseAddress!, d * rows * MemoryLayout<Float>.stride)
                }
                guard let cmd = context.queue.makeCommandBuffer(),
                    let enc = cmd.makeComputeCommandEncoder()
                else {
                    throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: argmax cmd failed")
                }
                try encodeProject(
                    enc, weight: targetOutput, input: (s.normBuf, 0), output: s.logitsBuf, batch: rows)
                encodeTopK(enc, logits: s.logitsBuf, outIdx: s.topKIdxBuf, outVal: s.topKValBuf, rows: rows, topK: 1)
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                guard cmd.status == .completed else {
                    throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: argmax GPU failure")
                }
                let idxPtr = unsafe s.topKIdxBuf.contents().assumingMemoryBound(to: UInt32.self)
                return .success((0 ..< rows).map { Int(unsafe idxPtr[$0]) })
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }

    private func readTopKAndGates(
        nDraft: Int, topK: Int, rank: Int, scratch s: ScratchState
    ) -> (topK: [[(token: Int, logit: Float)]], gates: [Float]?) {
        let idxPtr = unsafe s.topKIdxBuf.contents().assumingMemoryBound(to: UInt32.self)
        let valPtr = unsafe s.topKValBuf.contents().assumingMemoryBound(to: Float.self)
        var cands: [[(token: Int, logit: Float)]] = []
        cands.reserveCapacity(nDraft)
        for row in 0 ..< nDraft {
            var list: [(token: Int, logit: Float)] = []
            list.reserveCapacity(topK)
            let base = row * topK
            for k in 0 ..< topK { list.append((Int(unsafe idxPtr[base + k]), unsafe valPtr[base + k])) }
            cands.append(list)
        }
        guard model.metadata.isDFlash2, model.selectorHiddenName != nil else { return (cands, nil) }
        var arr = [Float](repeating: 0, count: nDraft * rank)
        let gPtr = unsafe s.selGateBuf.contents().assumingMemoryBound(to: Float.self)
        for i in 0 ..< arr.count { arr[i] = unsafe gPtr[i] }
        return (cands, arr)
    }

    private func encodeInjectChunk(
        chunk: Int, cache: MetalKeyValueCache, scratch s: ScratchState
    ) throws(EngineError) {
        let arch = model.architecture
        let d = arch.embeddingDimension
        let kvHeads = arch.keyValueHeadCount
        let hd = arch.headDimension
        let appendPSO = context.pipeline(cache.elementType == .float16 ? .appendCacheFloat16 : .appendCacheFloat32)

        guard let cmd = context.queue.makeCommandBuffer(),
            let enc = cmd.makeComputeCommandEncoder()
        else {
            throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: inject cmd failed")
        }

        try encodeProject(
            enc, weight: wrapped[model.fcName]!, input: (s.injectConcatBuf, 0), output: s.injectFusedBuf, batch: chunk)
        encodeNorm(
            enc, input: s.injectFusedBuf, gain: f32Const[model.encOutputNormName], output: s.injectFusedBuf,
            rows: (d, chunk))

        var plans: [(layer: Int, slot: Int)] = []
        plans.reserveCapacity(model.layers.count)
        for layer in model.layers {
            let plan = try cache.plan(layer: layer.index, tokenCount: chunk)
            plans.append((layer.index, plan.slot))
            try encodeProject(
                enc, weight: wrapped[layer.key]!, input: (s.injectFusedBuf, 0), output: s.injectKBuf,
                batch: chunk, bias: layer.keyBias.flatMap { f32Const[$0] })
            if let vName = layer.value {
                try encodeProject(
                    enc, weight: wrapped[vName]!, input: (s.injectFusedBuf, 0), output: s.injectVBuf,
                    batch: chunk, bias: layer.valueBias.flatMap { f32Const[$0] })
            } else {
                encodeNorm(enc, input: s.injectKBuf, gain: nil, output: s.injectVBuf, rows: (hd, kvHeads * chunk))
            }
            if let kn = layer.keyNorm {
                encodeNorm(
                    enc, input: s.injectKBuf, gain: f32Const[kn], output: s.injectKBuf, rows: (hd, kvHeads * chunk))
            }
            encodeRoPE(
                enc, input: s.injectKBuf, tables: (s.injectCosBuf, s.injectSinBuf),
                output: s.injectKRotBuf, geometry: (kvHeads, hd, chunk))
            encodeAppend(
                enc, pso: appendPSO, kv: (s.injectKRotBuf, s.injectVBuf),
                cache: cache, target: (layer.index, plan.slot, chunk))
        }
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.status != .completed {
            throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: inject GPU failure")
        }
        for p in plans { cache.commit(layer: p.layer, tokenCount: chunk) }
    }

    private func encodeDraftBlock(
        blockLen: Int, topK: Int, cache: MetalKeyValueCache, scratch s: ScratchState
    ) throws(EngineError) {
        let d = model.architecture.embeddingDimension
        let hd = model.architecture.headDimension
        let meta = model.metadata
        let nDraft = blockLen - 1
        let ctx = DraftLayerContext(
            blockLen: blockLen,
            appendPSO: context.pipeline(cache.elementType == .float16 ? .appendCacheFloat16 : .appendCacheFloat32),
            attnPSO: attnSplitPair.of(cache.shape.storage),
            attnScratchBytes: (hd + 2) * 8 * MemoryLayout<Float>.stride)

        guard let cmd = context.queue.makeCommandBuffer(),
            let enc = cmd.makeComputeCommandEncoder()
        else {
            throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: draft cmd failed")
        }
        if let tn = model.tokenNormName {
            encodeNorm(enc, input: s.hiddenA, gain: f32Const[tn], output: s.hiddenA, rows: (d, blockLen))
        }

        var plans: [(layer: Int, slot: Int)] = []
        plans.reserveCapacity(model.layers.count)
        for layer in model.layers {
            plans.append((layer.index, try encodeDraftLayer(enc, layer: layer, ctx: ctx, cache: cache, scratch: s)))
        }

        encodeNorm(enc, input: s.hiddenA, gain: f32Const[model.outputNormName], output: s.normBuf, rows: (d, blockLen))
        let draftOffset = d * MemoryLayout<Float>.stride
        try encodeProject(
            enc, weight: targetOutput, input: (s.normBuf, draftOffset), output: s.logitsBuf, batch: nDraft)
        let logitScale = model.weights.metadata.float(["dflash.logit_scale"], default: 0)
        let softcap = model.weights.metadata.float(["dflash.final_logit_softcapping"], default: 0)
        let preSoftcap: Float = (softcap > 0 && !meta.softcapAfterCorrection) ? softcap : 0
        if logitScale != 0 || preSoftcap > 0 {
            encodePostScale(
                enc, buffer: s.logitsBuf, count: nDraft * model.target.architecture.vocabularySize,
                scale: logitScale, softcap: preSoftcap)
        }
        if meta.isDFlash2, let shName = model.selectorHiddenName {
            try encodeProject(
                enc, weight: wrapped[shName]!, input: (s.normBuf, draftOffset), output: s.selGateBuf, batch: nDraft)
        }
        encodeTopK(enc, logits: s.logitsBuf, outIdx: s.topKIdxBuf, outVal: s.topKValBuf, rows: nDraft, topK: topK)

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if cmd.status != .completed {
            throw EngineError.noBackendAvailable(operation: "MetalDFlash2Accelerator: draft GPU failure")
        }
        for p in plans { cache.commit(layer: p.layer, tokenCount: blockLen) }
    }

    private func encodeDraftLayer(
        _ enc: any MTLComputeCommandEncoder,
        layer: DFlash2Model.LayerWeights,
        ctx: DraftLayerContext,
        cache: MetalKeyValueCache,
        scratch s: ScratchState
    ) throws(EngineError) -> Int {
        let arch = model.architecture
        let d = arch.embeddingDimension
        let heads = arch.headCount
        let kvHeads = arch.keyValueHeadCount
        let hd = arch.headDimension
        let blockLen = ctx.blockLen

        encodeNorm(enc, input: s.hiddenA, gain: f32Const[layer.attnNorm], output: s.normBuf, rows: (d, blockLen))
        var attnInBuf = s.normBuf
        if let projName = layer.attnConvProj, let baseBuf = convBaseBufs["attn.\(layer.index)"] {
            try encodeProject(
                enc, weight: wrapped[projName]!, input: (s.normBuf, 0), output: s.convDynBuf, batch: blockLen)
            encodeDynConv(
                enc, hidden: s.normBuf, dyn: s.convDynBuf, base: baseBuf, output: s.convOutBuf, shape: (d, blockLen, 0))
            attnInBuf = s.convOutBuf
        }
        try encodeProject(
            enc, weight: wrapped[layer.query]!, input: (attnInBuf, 0), output: s.qBuf, batch: blockLen,
            bias: layer.queryBias.flatMap { f32Const[$0] })
        try encodeProject(
            enc, weight: wrapped[layer.key]!, input: (attnInBuf, 0), output: s.kBuf, batch: blockLen,
            bias: layer.keyBias.flatMap { f32Const[$0] })
        if let vName = layer.value {
            try encodeProject(
                enc, weight: wrapped[vName]!, input: (attnInBuf, 0), output: s.vBuf, batch: blockLen,
                bias: layer.valueBias.flatMap { f32Const[$0] })
        } else {
            encodeNorm(enc, input: s.kBuf, gain: nil, output: s.vBuf, rows: (hd, kvHeads * blockLen))
        }
        if let qn = layer.queryNorm {
            encodeNorm(enc, input: s.qBuf, gain: f32Const[qn], output: s.qBuf, rows: (hd, heads * blockLen))
        }
        if let kn = layer.keyNorm {
            encodeNorm(enc, input: s.kBuf, gain: f32Const[kn], output: s.kBuf, rows: (hd, kvHeads * blockLen))
        }
        encodeRoPE(
            enc, input: s.qBuf, tables: (s.qCosBuf, s.qSinBuf), output: s.qRotBuf, geometry: (heads, hd, blockLen))
        encodeRoPE(
            enc, input: s.kBuf, tables: (s.kCosBuf, s.kSinBuf), output: s.kRotBuf, geometry: (kvHeads, hd, blockLen))

        let plan = try cache.plan(layer: layer.index, tokenCount: blockLen)
        encodeAppend(
            enc, pso: ctx.appendPSO, kv: (s.kRotBuf, s.vBuf), cache: cache, target: (layer.index, plan.slot, blockLen))
        encodeBidirectionalAttention(enc, layer: layer.index, slot: plan.slot, ctx: ctx, cache: cache, scratch: s)

        try encodeProject(
            enc, weight: wrapped[layer.output]!, input: (s.attnBuf, 0), output: s.normBuf, batch: blockLen,
            bias: layer.outputBias.flatMap { f32Const[$0] })
        var attnOutBuf = s.normBuf
        if layer.attnConvProj != nil, let baseBuf = convBaseBufs["attn.\(layer.index)"] {
            encodeDynConv(
                enc, hidden: s.normBuf, dyn: s.convDynBuf, base: baseBuf, output: s.convOutBuf, shape: (d, blockLen, 1))
            attnOutBuf = s.convOutBuf
        }
        if let post = layer.attnPostNorm {
            encodeNorm(enc, input: attnOutBuf, gain: f32Const[post], output: attnOutBuf, rows: (d, blockLen))
        }
        encodeElementwise(enc, mode: .add, left: s.hiddenA, right: attnOutBuf, output: s.hiddenB, count: d * blockLen)
        try encodeDraftFFN(enc, layer: layer, blockLen: blockLen, scratch: s)
        return plan.slot
    }

    private func encodeDraftFFN(
        _ enc: any MTLComputeCommandEncoder,
        layer: DFlash2Model.LayerWeights,
        blockLen: Int,
        scratch s: ScratchState
    ) throws(EngineError) {
        let arch = model.architecture
        let d = arch.embeddingDimension
        encodeNorm(enc, input: s.hiddenB, gain: f32Const[layer.ffnNorm], output: s.normBuf, rows: (d, blockLen))
        var ffnInBuf = s.normBuf
        if let projName = layer.ffnConvProj, let baseBuf = convBaseBufs["ffn.\(layer.index)"] {
            try encodeProject(
                enc, weight: wrapped[projName]!, input: (s.normBuf, 0), output: s.convDynBuf, batch: blockLen)
            encodeDynConv(
                enc, hidden: s.normBuf, dyn: s.convDynBuf, base: baseBuf, output: s.convOutBuf, shape: (d, blockLen, 0))
            ffnInBuf = s.convOutBuf
        }
        try encodeProject(enc, weight: wrapped[layer.gate]!, input: (ffnInBuf, 0), output: s.gateBuf, batch: blockLen)
        try encodeProject(enc, weight: wrapped[layer.up]!, input: (ffnInBuf, 0), output: s.upBuf, batch: blockLen)
        let actMode: ElementwiseParams.Mode =
            switch arch.activation {
                case .gelu: .geluGated
                case .geluTanh: .geluTanhGated
                default: .siluGated
            }
        encodeElementwise(
            enc, mode: actMode, left: s.gateBuf, right: s.upBuf, output: s.actBuf,
            count: arch.feedForwardDimension * blockLen)
        try encodeProject(enc, weight: wrapped[layer.down]!, input: (s.actBuf, 0), output: s.normBuf, batch: blockLen)
        var ffnOutBuf = s.normBuf
        if layer.ffnConvProj != nil, let baseBuf = convBaseBufs["ffn.\(layer.index)"] {
            encodeDynConv(
                enc, hidden: s.normBuf, dyn: s.convDynBuf, base: baseBuf, output: s.convOutBuf, shape: (d, blockLen, 1))
            ffnOutBuf = s.convOutBuf
        }
        if let post = layer.ffnPostNorm {
            encodeNorm(enc, input: ffnOutBuf, gain: f32Const[post], output: ffnOutBuf, rows: (d, blockLen))
        }
        encodeElementwise(enc, mode: .add, left: s.hiddenB, right: ffnOutBuf, output: s.hiddenA, count: d * blockLen)
        if let scale = layer.layerOutScale {
            encodePostScale(enc, buffer: s.hiddenA, count: d * blockLen, scale: scale, softcap: 0)
        }
    }
}
