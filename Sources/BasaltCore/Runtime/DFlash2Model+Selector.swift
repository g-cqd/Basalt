import AemiKernels
import Foundation

extension DFlash2Model {
    /// DFlash2 2-tap dynamic grouped depthwise convolution (`dflash2.cpp:build_dflash2_conv`).
    ///
    /// - `hidden`: `[D, B]`
    /// - `dynamic`: `[2 * K * G, B]` (`[G, K, 2, B]` innermost-first)
    /// - `base`: `[D * K * 2]` (`[D, K, 2]` innermost-first)
    /// - `side`: `0` (pre-sublayer) or `1` (post-sublayer)
    func applyDynamicConv(
        hidden: MutableTensor,
        dynamic: MutableTensor,
        base: [Float],
        side: Int
    ) throws(EngineError) -> MutableTensor {
        let d = architecture.embeddingDimension
        let b = hidden.shape.dimensions.count > 1 ? hidden.shape.dimensions[1] : 1
        let kSize = Swift.max(metadata.convKernelSize, 1)
        let groupSize = Swift.max(metadata.convGroupSize, 1)
        let nGroups = d / groupSize
        let nTaps = Swift.min(kSize, b)

        let hVals = try hidden.toFloat32Array()
        let dynVals = try dynamic.toFloat32Array()
        let dynStrideToken = 2 * kSize * nGroups
        let dynSideBase = side * kSize * nGroups
        let baseSideOff = side * kSize * d

        var out = MutableTensor(dataType: .float32, shape: hidden.shape)
        out.withMutableSpan(of: Float.self) { dst in
            for t in 0 ..< b {
                let tokOut = t * d
                let dynTok = t * dynStrideToken + dynSideBase
                for c in 0 ..< d {
                    let g = c / groupSize
                    var acc: Float = 0
                    for tap in 0 ..< nTaps where t >= tap {
                        let w = base[baseSideOff + tap * d + c] + dynVals[dynTok + tap * nGroups + g]
                        acc += w * hVals[(t - tap) * d + c]
                    }
                    dst[tokOut + c] = acc
                }
            }
        }
        return out
    }

    /// Low-rank bilinear path selector (`dflash2.cpp:build_dflash2_selector` + `speculative.cpp`).
    /// Computes the exact same scores as the `K × K` lattice walk, evaluating only the active
    /// predecessor row at each step (`O(B * K * rank)` = ~25 µs on CPU).
    /// Runs the low-rank DFlash2 path selector over pre-extracted per-position top-K `(token, logit)`
    /// candidates and GPU-projected `selector_hidden` gate values (`O(B * K * rank)` ≈ 20 µs on CPU).
    public func selectPathFromTopK(
        anchorToken: Int,
        topKPerPosition: [[(token: Int, logit: Float)]],
        gateVals: [Float]?,
        sampling: DFlash2DraftSampling,
        generator: inout SeededGenerator
    ) throws(EngineError) -> DFlash2Proposal {
        guard let prevName = selectorPredecessorName,
            let nextName = selectorSuccessorName,
            let gateVals,
            metadata.isDFlash2
        else {
            return DFlash2Proposal(
                tokens: topKPerPosition.compactMap { $0.first?.token }, distributions: [])
        }
        let rank = metadata.selectorRank
        let topK = topKPerPosition.first?.count ?? 0
        guard topK > 0 else { return DFlash2Proposal(tokens: [], distributions: []) }
        let prevTable = try weights.view(of: prevName)
        let nextTable = try weights.view(of: nextName)
        let softcap = weights.metadata.float(["dflash.final_logit_softcapping"], default: 0)
        let postCap: Float = (metadata.softcapAfterCorrection && softcap > 0) ? softcap : 0

        var prevRow = MutableTensor(dataType: .float32, shape: try TensorShape([rank]))
        var prevBuf = MutableTensor(dataType: .float32, shape: try TensorShape([rank, 1]))
        var succBuf = MutableTensor(dataType: .float32, shape: try TensorShape([rank, topK]))
        var cond = [Float](repeating: 0, count: rank)

        var selected: [Int] = []
        selected.reserveCapacity(topKPerPosition.count)
        var distributions: [[(token: Int, probability: Float)]] = []
        if sampling.probabilistic { distributions.reserveCapacity(topKPerPosition.count) }

        var predToken = anchorToken
        for (i, cands) in topKPerPosition.enumerated() {
            try LanguageModel.gather(
                token: predToken, from: prevTable, scale: 1.0, index: 0, into: &prevBuf, row: &prevRow)
            for (ci, cand) in cands.enumerated() {
                try LanguageModel.gather(
                    token: cand.token, from: nextTable, scale: 1.0, index: ci, into: &succBuf, row: &prevRow)
            }
            let predArr = try prevBuf.toFloat32Array()
            let succArr = try succBuf.toFloat32Array()
            let gateBase = i * rank
            for r in 0 ..< rank { cond[r] = predArr[r] * gateVals[gateBase + r] }
            guard
                let picked = pickSelectorCandidate(
                    cands: cands, cond: cond, succArr: succArr,
                    postSoftcap: postCap, sampling: sampling, generator: &generator)
            else { break }
            selected.append(picked.token)
            if sampling.probabilistic { distributions.append(picked.distribution) }
            predToken = picked.token
        }
        return DFlash2Proposal(tokens: selected, distributions: distributions)
    }

    func selectPath(
        anchorToken: Int,
        embd: MutableTensor,
        logits: MutableTensor,
        blockSize: Int,
        sampling: DFlash2DraftSampling,
        generator: inout SeededGenerator
    ) throws(EngineError) -> DFlash2Proposal {
        let vocab = target.architecture.vocabularySize
        let flatLogits = try logits.toFloat32Array()

        guard let hName = selectorHiddenName,
            let prevName = selectorPredecessorName,
            let nextName = selectorSuccessorName,
            metadata.isDFlash2
        else {
            return greedyUnselected(flatLogits: flatLogits, vocab: vocab, blockSize: blockSize)
        }

        let topK = Swift.min(metadata.selectorTopK, vocab)
        let rank = metadata.selectorRank
        let gateTensor = try project(try embd.view(named: "dflash.sel_h"), weightName: hName, biasName: nil)
        let gateVals = try gateTensor.toFloat32Array()
        let prevTable = try weights.view(of: prevName)
        let nextTable = try weights.view(of: nextName)
        let softcap = weights.metadata.float(["dflash.final_logit_softcapping"], default: 0)
        let postCap: Float = (metadata.softcapAfterCorrection && softcap > 0) ? softcap : 0

        var prevRow = MutableTensor(dataType: .float32, shape: try TensorShape([rank]))
        var prevBuf = MutableTensor(dataType: .float32, shape: try TensorShape([rank, 1]))
        var succBuf = MutableTensor(dataType: .float32, shape: try TensorShape([rank, topK]))
        var cond = [Float](repeating: 0, count: rank)

        var selected: [Int] = []
        selected.reserveCapacity(blockSize - 1)
        var distributions: [[(token: Int, probability: Float)]] = []
        if sampling.probabilistic { distributions.reserveCapacity(blockSize - 1) }

        var predToken = anchorToken
        for pos in 1 ..< blockSize {
            let cands = topKCandidates(logits: flatLogits, offset: pos * vocab, vocab: vocab, k: topK)
            try LanguageModel.gather(
                token: predToken, from: prevTable, scale: 1.0, index: 0, into: &prevBuf, row: &prevRow)
            for (ci, cand) in cands.enumerated() {
                try LanguageModel.gather(
                    token: cand.token, from: nextTable, scale: 1.0, index: ci, into: &succBuf, row: &prevRow)
            }
            let predArr = try prevBuf.toFloat32Array()
            let succArr = try succBuf.toFloat32Array()
            let gateBase = pos * rank
            for r in 0 ..< rank { cond[r] = predArr[r] * gateVals[gateBase + r] }

            guard
                let picked = pickSelectorCandidate(
                    cands: cands, cond: cond, succArr: succArr,
                    postSoftcap: postCap, sampling: sampling, generator: &generator)
            else { break }
            selected.append(picked.token)
            if sampling.probabilistic { distributions.append(picked.distribution) }
            predToken = picked.token
        }
        return DFlash2Proposal(tokens: selected, distributions: distributions)
    }

    private func greedyUnselected(
        flatLogits: [Float], vocab: Int, blockSize: Int
    ) -> DFlash2Proposal {
        var draft: [Int] = []
        draft.reserveCapacity(blockSize - 1)
        for pos in 1 ..< blockSize {
            let start = pos * vocab
            var bestIdx = 0
            var bestVal = flatLogits[start]
            for v in 1 ..< vocab where flatLogits[start + v] > bestVal {
                bestVal = flatLogits[start + v]
                bestIdx = v
            }
            draft.append(bestIdx)
        }
        return DFlash2Proposal(tokens: draft, distributions: [])
    }

    private func pickSelectorCandidate(
        cands: [(token: Int, logit: Float)],
        cond: [Float],
        succArr: [Float],
        postSoftcap: Float,
        sampling: DFlash2DraftSampling,
        generator: inout SeededGenerator
    ) -> (token: Int, distribution: [(token: Int, probability: Float)])? {
        let topK = cands.count
        let rank = cond.count
        let invCap = postSoftcap > 0 ? (1.0 / postSoftcap) : 0
        var scores = [Float](repeating: 0, count: topK)
        var bestK = 0
        var bestScore = -Float.infinity
        for ci in 0 ..< topK {
            let sDot: Float = cond.withUnsafeBufferPointer { cp in
                succArr.withUnsafeBufferPointer { sp in
                    unsafe AemiKernels.dotFloat(
                        cp.baseAddress!, sp.baseAddress!.advanced(by: ci * rank), count: rank)
                }
            }
            var sc = cands[ci].logit + sDot
            if postSoftcap > 0 { sc = postSoftcap * tanhf(sc * invCap) }
            scores[ci] = sc
            if sc > bestScore {
                bestScore = sc
                bestK = ci
            }
        }
        let temp: Float = (sampling.probabilistic && sampling.temperature > 0) ? sampling.temperature : 1.0
        var probs: [Float] = []
        if sampling.pMin > 0 || sampling.probabilistic {
            probs = [Float](repeating: 0, count: topK)
            var sum: Float = 0
            for ci in 0 ..< topK {
                let e = expf((scores[ci] - bestScore) / temp)
                probs[ci] = e
                sum += e
            }
            if sampling.pMin > 0, (1.0 / sum) < sampling.pMin { return nil }
            let invSum = 1.0 / sum
            for ci in 0 ..< topK { probs[ci] *= invSum }
        }
        var chosen = bestK
        if sampling.probabilistic {
            let order = (0 ..< topK).sorted { cands[$0].token < cands[$1].token }
            var u = Float(generator.uniform())
            for ci in order {
                u -= probs[ci]
                if u < 0 {
                    chosen = ci
                    break
                }
            }
        }
        let dist = sampling.probabilistic ? (0 ..< topK).map { (cands[$0].token, probs[$0]) } : []
        return (cands[chosen].token, dist)
    }

    private func topKCandidates(
        logits: [Float], offset: Int, vocab: Int, k: Int
    ) -> [(token: Int, logit: Float)] {
        var top: [(token: Int, logit: Float)] = []
        top.reserveCapacity(k + 1)
        var threshold = -Float.infinity
        for v in 0 ..< vocab {
            let val = logits[offset + v]
            if top.count < k {
                top.append((v, val))
                if top.count == k {
                    top.sort { $0.logit > $1.logit }
                    threshold = top[k - 1].logit
                }
            } else if val > threshold {
                var pos = k - 1
                while pos > 0 && val > top[pos - 1].logit {
                    top[pos] = top[pos - 1]
                    pos -= 1
                }
                top[pos] = (v, val)
                threshold = top[k - 1].logit
            }
        }
        if top.count < k { top.sort { $0.logit > $1.logit } }
        return top
    }

    // MARK: - Backend-dispatched layer primitives (Metal GPU when available, CPU fallback)

    func project(
        _ input: TensorView, weightName: String, biasName: String?
    ) throws(EngineError) -> MutableTensor {
        let req = try MatrixMultiplyRequest(input: input, weights: try weights.view(of: weightName))
        var out = MutableTensor(dataType: .float32, shape: req.outputShape)
        try dispatcher.backend(for: req.descriptor).matrixMultiply(req, into: &out)
        if let biasName {
            let bias = try weights.view(of: biasName).materialisedFloat32()
            let cols = bias.count
            out.withMutableSpan(of: Float.self) { dst in
                for i in 0 ..< dst.count { dst[i] += bias[i % cols] }
            }
        }
        return out
    }

    func projectLMHead(_ normed: MutableTensor) throws(EngineError) -> MutableTensor {
        let hasOwnHead = weights.contains("output.weight")
        let headView = try (hasOwnHead ? weights.view(of: "output.weight") : target.weights.view(of: target.outputName))
        let req = try MatrixMultiplyRequest(
            input: try normed.view(named: "dflash.normed"), weights: headView)
        var out = MutableTensor(dataType: .float32, shape: req.outputShape)
        try dispatcher.backend(for: req.descriptor).matrixMultiply(req, into: &out)
        let logitScale = weights.metadata.float(["dflash.logit_scale"], default: 0)
        let softcap = weights.metadata.float(["dflash.final_logit_softcapping"], default: 0)
        if logitScale != 0 || (softcap > 0 && !metadata.softcapAfterCorrection) {
            out.withMutableSpan(of: Float.self) { dst in
                if logitScale != 0 {
                    for i in 0 ..< dst.count { dst[i] *= logitScale }
                }
                if softcap > 0, !metadata.softcapAfterCorrection {
                    let inv = 1.0 / softcap
                    for i in 0 ..< dst.count { dst[i] = softcap * tanhf(dst[i] * inv) }
                }
            }
        }
        return out
    }

    func rmsNorm(_ input: MutableTensor, gainName: String) throws(EngineError) -> MutableTensor {
        let req = try NormalisationRequest(
            input: try input.view(named: "dflash.n"),
            gain: try weights.view(of: gainName),
            epsilon: architecture.normEpsilon)
        var out = MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: req.descriptor).rmsNorm(req, into: &out)
        return out
    }

    func perHeadNorm(
        _ tensor: MutableTensor, gainName: String, heads: Int, headDim: Int, tokens: Int
    ) throws(EngineError) -> MutableTensor {
        let reshaped = try TensorShape([headDim, heads * tokens])
        let view = try TensorView(
            descriptor: TensorDescriptor(
                name: "dflash.ph", shape: reshaped, quantisation: .none(.float32), dataOffset: 0),
            bytes: tensor.bytes)
        let req = try NormalisationRequest(
            input: view, gain: try weights.view(of: gainName), epsilon: architecture.normEpsilon)
        var out = MutableTensor(dataType: .float32, shape: tensor.shape)
        try dispatcher.backend(for: req.descriptor).rmsNorm(req, into: &out)
        return out
    }

    func perHeadRMSNormGainless(
        _ tensor: MutableTensor, heads: Int, headDim: Int, tokens: Int
    ) throws(EngineError) -> MutableTensor {
        let vals = try tensor.toFloat32Array()
        let eps = architecture.normEpsilon
        var out = MutableTensor(dataType: .float32, shape: tensor.shape)
        out.withMutableSpan(of: Float.self) { dst in
            for row in 0 ..< (heads * tokens) {
                let base = row * headDim
                var sq: Float = 0
                for d in 0 ..< headDim {
                    let v = vals[base + d]
                    sq += v * v
                }
                let inv = 1.0 / (sq / Float(headDim) + eps).squareRoot()
                for d in 0 ..< headDim { dst[base + d] = vals[base + d] * inv }
            }
        }
        return out
    }

    func applyRoPE(_ tensor: inout MutableTensor, heads: Int, positions: [Int]) throws(EngineError) {
        let req = try RotaryRequest(
            input: try tensor.view(named: "dflash.r"),
            headDimension: architecture.headDimension,
            headCount: heads,
            positions: positions,
            theta: architecture.ropeTheta,
            pairing: architecture.ropePairing,
            inverseFrequencies: inverseFrequencies.count == architecture.headDimension / 2 ? inverseFrequencies : nil)
        var rotated = MutableTensor(dataType: .float32, shape: tensor.shape)
        try dispatcher.backend(for: req.descriptor).rotaryEmbedding(req, into: &rotated)
        tensor = rotated
    }

    func add(_ a: MutableTensor, _ b: MutableTensor) throws(EngineError) -> MutableTensor {
        let av = try a.toFloat32Array()
        let bv = try b.toFloat32Array()
        var out = MutableTensor(dataType: .float32, shape: a.shape)
        out.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< av.count { dst[i] = av[i] + bv[i] }
        }
        return out
    }

    func attend(
        queries: MutableTensor, layer: Int, cache: any KeyValueCache, tokens: Int, isBidirectional: Bool
    ) throws(EngineError) -> MutableTensor {
        let heads = architecture.headCount
        let kvHeads = architecture.keyValueHeadCount
        let hd = architecture.headDimension
        let length = cache.length(ofLayer: layer)
        var out = MutableTensor(
            dataType: .float32, shape: try TensorShape([heads * hd, tokens]))
        guard length > 0, tokens > 0 else { return out }

        var kPlane = MutableTensor(dataType: .float32, shape: try TensorShape([hd, length]))
        var vPlane = MutableTensor(dataType: .float32, shape: try TensorShape([length, hd]))
        let qVals = try queries.toFloat32Array()
        let causalOffset = length - tokens
        var scores = [Float](repeating: 0, count: length)

        out.withMutableSpan(of: Float.self) { dst in
            for kv in 0 ..< kvHeads {
                guard (try? cache.read(.keys, layer: layer, head: kv, into: &kPlane)) != nil,
                    (try? cache.read(.values, layer: layer, head: kv, into: &vPlane)) != nil,
                    let kVals = try? kPlane.toFloat32Array(),
                    let vVals = try? vPlane.toFloat32Array()
                else { continue }

                for h in 0 ..< heads where Swift.min(h * kvHeads / heads, kvHeads - 1) == kv {
                    for t in 0 ..< tokens {
                        let visible = isBidirectional ? length : Swift.min(length, causalOffset + t + 1)
                        let qBase = (t * heads + h) * hd
                        var mx = -Float.infinity
                        for s in 0 ..< visible {
                            let dot: Float = qVals.withUnsafeBufferPointer { qp in
                                kVals.withUnsafeBufferPointer { kp in
                                    unsafe AemiKernels.dotFloat(
                                        qp.baseAddress!.advanced(by: qBase),
                                        kp.baseAddress!.advanced(by: s * hd),
                                        count: hd)
                                }
                            }
                            let sc = dot * attentionScale
                            scores[s] = sc
                            if sc > mx { mx = sc }
                        }
                        var sum: Float = 0
                        for s in 0 ..< visible {
                            let e = expf(scores[s] - mx)
                            scores[s] = e
                            sum += e
                        }
                        let invSum = sum > 0 ? (1.0 / sum) : 0
                        for s in 0 ..< visible { scores[s] *= invSum }
                        let oBase = (t * heads + h) * hd
                        for d in 0 ..< hd {
                            let vDot: Float = scores.withUnsafeBufferPointer { sp in
                                vVals.withUnsafeBufferPointer { vp in
                                    unsafe AemiKernels.dotFloat(
                                        sp.baseAddress!,
                                        vp.baseAddress!.advanced(by: d * length),
                                        count: visible)
                                }
                            }
                            dst[oBase + d] = vDot
                        }
                    }
                }
            }
        }
        return out
    }
}
