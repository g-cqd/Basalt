import Foundation

extension DFlash2Model {
    /// Fuses extracted target layer inputs (`layerInputs[layer]` for each `layer` in `metadata.targetLayers`)
    /// through `fc` + `enc.output_norm`, projects per-layer `K, V` (+ `k_norm` + NeoX RoPE), and appends
    /// them into `draftCache` at `positions`.
    public func inject(
        layerInputs: [Int: MutableTensor],
        positions: [Int],
        into draftCache: any KeyValueCache
    ) throws(EngineError) {
        let tokenCount = positions.count
        guard tokenCount > 0 else { return }
        if let accelerator, !(featureEncoderHook != nil && tokenCount >= 8) {
            try accelerator.inject(layerInputs: layerInputs, positions: positions, into: draftCache)
            return
        }
        let fused = try encodeTargetFeatures(layerInputs: layerInputs, tokenCount: tokenCount)
        let fusedView = try fused.view(named: "dflash.inp_g")
        let hd = architecture.headDimension
        let kvHeads = architecture.keyValueHeadCount

        for layer in layers {
            var k = try project(fusedView, weightName: layer.key, biasName: layer.keyBias)
            var v: MutableTensor =
                if let vName = layer.value {
                    try project(fusedView, weightName: vName, biasName: layer.valueBias)
                } else { k }
            if let kn = layer.keyNorm {
                k = try perHeadNorm(k, gainName: kn, heads: kvHeads, headDim: hd, tokens: tokenCount)
            }
            if layer.value == nil {
                v = try perHeadRMSNormGainless(v, heads: kvHeads, headDim: hd, tokens: tokenCount)
            }
            try applyRoPE(&k, heads: kvHeads, positions: positions)
            try draftCache.append(
                keys: try k.view(named: "dflash.k_inj.\(layer.index)"),
                values: try v.view(named: "dflash.v_inj.\(layer.index)"),
                layer: layer.index,
                tokenCount: tokenCount)
        }
    }

    /// Runs ONE parallel diffusion forward pass on `[anchorToken, mask, ..., mask]` attending over
    /// `draftCache` context + the block, runs the DFlash2 path selector, and rolls `draftCache` back.
    public func draftBlock(
        anchorToken: Int,
        startPosition: Int,
        maximumDraft: Int,
        cache draftCache: any KeyValueCache,
        sampling: DFlash2DraftSampling = DFlash2DraftSampling(),
        generator: inout SeededGenerator
    ) throws(EngineError) -> DFlash2Proposal {
        if let accelerator {
            return try accelerator.draftBlock(
                anchorToken: anchorToken, startPosition: startPosition, maximumDraft: maximumDraft,
                cache: draftCache, sampling: sampling, generator: &generator)
        }
        let nDraft = Swift.min(Swift.max(maximumDraft, 0), Swift.max(metadata.blockSize - 1, 0))
        guard nDraft > 0 else { return DFlash2Proposal(tokens: [], distributions: []) }
        let blockLen = nDraft + 1
        var tokens = [Int](repeating: maskTokenID, count: blockLen)
        tokens[0] = anchorToken
        let positions = (0 ..< blockLen).map { startPosition + $0 }
        let savedLength = draftCache.length(ofLayer: 0)

        var hidden = try embedBlockTokens(tokens)
        do throws(EngineError) {
            for layer in layers {
                hidden = try runBlockLayer(layer, hidden: hidden, positions: positions, cache: draftCache)
            }
            try draftCache.truncate(toLength: savedLength)
        } catch {
            try? draftCache.truncate(toLength: savedLength)
            throw error
        }

        let normed = try rmsNorm(hidden, gainName: outputNormName)
        let logitsTensor = try projectLMHead(normed)
        return try selectPath(
            anchorToken: anchorToken, embd: normed, logits: logitsTensor,
            blockSize: blockLen, sampling: sampling, generator: &generator)
    }

    private func encodeTargetFeatures(
        layerInputs: [Int: MutableTensor], tokenCount: Int
    ) throws(EngineError) -> MutableTensor {
        let dim = architecture.embeddingDimension
        let tapCount = metadata.targetLayers.count
        let concatDim = dim * tapCount
        var concat = MutableTensor(
            dataType: .float32, shape: try TensorShape([concatDim, tokenCount]))
        var tapArrays: [[Float]] = []
        tapArrays.reserveCapacity(tapCount)
        for layerID in metadata.targetLayers {
            guard let tensor = layerInputs[layerID] else {
                throw EngineError.missingTensor(name: "layer_inp.\(layerID)")
            }
            let vals = try tensor.toFloat32Array()
            guard vals.count >= dim * tokenCount else {
                throw EngineError.shapeMismatch(expected: [dim * tokenCount], actual: [vals.count])
            }
            tapArrays.append(vals)
        }
        let fcNormVals: [Float]? =
            if let fcNormName { try weights.view(of: fcNormName).materialisedFloat32() } else { nil }
        let eps = architecture.normEpsilon
        if let hook = featureEncoderHook, tokenCount >= 8 {
            return try encodeViaFeatureHook(
                hook, tapArrays: tapArrays, fcNormVals: fcNormVals,
                dim: dim, tokenCount: tokenCount, eps: eps)
        }
        concat.withMutableSpan(of: Float.self) { dst in
            for t in 0 ..< tokenCount {
                let rowBase = t * concatDim
                for k in 0 ..< tapCount {
                    let src = tapArrays[k]
                    let srcBase = t * dim
                    let dstBase = rowBase + k * dim
                    if let fcNorm = fcNormVals {
                        var sumSq: Float = 0
                        for c in 0 ..< dim {
                            let v = src[srcBase + c]
                            sumSq += v * v
                        }
                        let inv = 1.0 / (sumSq / Float(dim) + eps).squareRoot()
                        let gBase = k * dim
                        for c in 0 ..< dim {
                            dst[dstBase + c] = src[srcBase + c] * inv * fcNorm[gBase + c]
                        }
                    } else {
                        for c in 0 ..< dim { dst[dstBase + c] = src[srcBase + c] }
                    }
                }
            }
        }
        let projected = try project(try concat.view(named: "dflash.taps"), weightName: fcName, biasName: nil)
        return try rmsNorm(projected, gainName: encOutputNormName)
    }

    private func encodeViaFeatureHook(
        _ hook: FeatureEncoderHook,
        tapArrays: [[Float]],
        fcNormVals: [Float]?,
        dim: Int,
        tokenCount: Int,
        eps: Float
    ) throws(EngineError) -> MutableTensor {
        var normedTaps = tapArrays
        if let fcNorm = fcNormVals {
            for k in 0 ..< tapArrays.count {
                var arr = tapArrays[k]
                let gBase = k * dim
                for t in 0 ..< tokenCount {
                    let base = t * dim
                    var sumSq: Float = 0
                    for c in 0 ..< dim { sumSq += arr[base + c] * arr[base + c] }
                    let inv = 1.0 / (sumSq / Float(dim) + eps).squareRoot()
                    for c in 0 ..< dim { arr[base + c] *= inv * fcNorm[gBase + c] }
                }
                normedTaps[k] = arr
            }
        }
        let encoded = try hook(normedTaps, tokenCount)
        guard encoded.count >= dim * tokenCount else {
            throw EngineError.shapeMismatch(expected: [dim * tokenCount], actual: [encoded.count])
        }
        var out = MutableTensor(dataType: .float32, shape: try TensorShape([dim, tokenCount]))
        out.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< (dim * tokenCount) { dst[i] = encoded[i] }
        }
        return out
    }

    private func embedBlockTokens(_ tokens: [Int]) throws(EngineError) -> MutableTensor {
        let hasOwnEmbed = weights.contains("token_embd.weight")
        let table =
            try
            (hasOwnEmbed
            ? weights.view(of: "token_embd.weight") : target.weights.view(of: target.embeddingName))
        let width = architecture.embeddingDimension
        var hidden = MutableTensor(
            dataType: .float32, shape: try TensorShape([width, tokens.count]))
        var row = MutableTensor(dataType: .float32, shape: try TensorShape([width]))
        let scale = weights.metadata.float(["dflash.embedding_scale"], default: 0)
        for (i, tok) in tokens.enumerated() {
            try LanguageModel.gather(
                token: tok, from: table, scale: scale == 0 ? 1.0 : scale,
                index: i, into: &hidden, row: &row)
        }
        if let tokenNormName { return try rmsNorm(hidden, gainName: tokenNormName) }
        return hidden
    }

    private func runBlockLayer(
        _ layer: LayerWeights,
        hidden: MutableTensor,
        positions: [Int],
        cache: any KeyValueCache
    ) throws(EngineError) -> MutableTensor {
        let tokenCount = positions.count
        let hd = architecture.headDimension
        let heads = architecture.headCount
        let kvHeads = architecture.keyValueHeadCount

        var normIn = try rmsNorm(hidden, gainName: layer.attnNorm)
        var attnDynamic: MutableTensor?
        if let projName = layer.attnConvProj, let base = layer.attnConvBase {
            let dyn = try project(try normIn.view(named: "attn_n"), weightName: projName, biasName: nil)
            attnDynamic = dyn
            normIn = try applyDynamicConv(hidden: normIn, dynamic: dyn, base: base, side: 0)
        }

        let normView = try normIn.view(named: "dflash.attn_in")
        var q = try project(normView, weightName: layer.query, biasName: layer.queryBias)
        var k = try project(normView, weightName: layer.key, biasName: layer.keyBias)
        var v: MutableTensor =
            if let vName = layer.value {
                try project(normView, weightName: vName, biasName: layer.valueBias)
            } else { k }
        if let qn = layer.queryNorm {
            q = try perHeadNorm(q, gainName: qn, heads: heads, headDim: hd, tokens: tokenCount)
        }
        if let kn = layer.keyNorm {
            k = try perHeadNorm(k, gainName: kn, heads: kvHeads, headDim: hd, tokens: tokenCount)
        }
        if layer.value == nil {
            v = try perHeadRMSNormGainless(v, heads: kvHeads, headDim: hd, tokens: tokenCount)
        }
        try applyRoPE(&q, heads: heads, positions: positions)
        try applyRoPE(&k, heads: kvHeads, positions: positions)
        try cache.append(
            keys: try k.view(named: "dflash.bk"),
            values: try v.view(named: "dflash.bv"),
            layer: layer.index,
            tokenCount: tokenCount)

        let attended = try attend(
            queries: q, layer: layer.index, cache: cache, tokens: tokenCount,
            isBidirectional: !metadata.isCausal)
        var attnOut = try project(
            try attended.view(named: "dflash.att"), weightName: layer.output, biasName: layer.outputBias)
        if let dyn = attnDynamic, let base = layer.attnConvBase {
            attnOut = try applyDynamicConv(hidden: attnOut, dynamic: dyn, base: base, side: 1)
        }
        if let post = layer.attnPostNorm { attnOut = try rmsNorm(attnOut, gainName: post) }
        let ffnInp = try add(hidden, attnOut)

        var ffnNormed = try rmsNorm(ffnInp, gainName: layer.ffnNorm)
        var ffnDynamic: MutableTensor?
        if let projName = layer.ffnConvProj, let base = layer.ffnConvBase {
            let dyn = try project(try ffnNormed.view(named: "ffn_n"), weightName: projName, biasName: nil)
            ffnDynamic = dyn
            ffnNormed = try applyDynamicConv(hidden: ffnNormed, dynamic: dyn, base: base, side: 0)
        }
        let ffnView = try ffnNormed.view(named: "dflash.ffn_in")
        let gate = try project(ffnView, weightName: layer.gate, biasName: nil)
        let up = try project(ffnView, weightName: layer.up, biasName: nil)
        var act = MutableTensor(dataType: .float32, shape: gate.shape)
        let gReq = try ActivationRequest(
            input: try up.view(named: "u"),
            gate: try gate.view(named: "g"),
            kind: architecture.activation)
        try dispatcher.backend(for: gReq.descriptor).activation(gReq, into: &act)
        var ffnOut = try project(try act.view(named: "a"), weightName: layer.down, biasName: nil)
        if let dyn = ffnDynamic, let base = layer.ffnConvBase {
            ffnOut = try applyDynamicConv(hidden: ffnOut, dynamic: dyn, base: base, side: 1)
        }
        if let post = layer.ffnPostNorm { ffnOut = try rmsNorm(ffnOut, gainName: post) }
        var out = try add(ffnInp, ffnOut)
        if let s = layer.layerOutScale {
            out.withMutableSpan(of: Float.self) { span in
                for i in 0 ..< span.count { span[i] *= s }
            }
        }
        return out
    }
}
