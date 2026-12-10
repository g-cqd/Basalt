/// The reduction `TransformerLayer` spends its time in.
extension TransformerLayer {
    /// Causal masking is an offset, not a mask tensor: row r sees cache indices `0...r+causalOffset`, so both reductions stop at `visible` rather than computing a full row and discarding the softmax-zeroed tail (half the triangle at prefill).
    func attend(
        queries: MutableTensor, cache: any DecoderCache, tokens: Int,
        geometry: (heads: Int, keyDim: Int, valueDim: Int),
        scratch: ScratchArena?, isBidirectional: Bool = false
    ) throws(EngineError) -> MutableTensor {
        let heads = geometry.heads
        let keyDimension = geometry.keyDim
        let valueDimension = geometry.valueDim
        let outputShape = try TensorShape([heads * valueDimension, tokens])
        var output =
            scratch?.take(dataType: .float32, shape: outputShape)
            ?? MutableTensor(dataType: .float32, shape: outputShape)
        let length = cache.length(ofLayer: cacheLayer)
        guard length > 0, tokens > 0 else { return output }

        let cacheGeometry = try cache.layerShape(at: cacheLayer)
        let pricingScheme: QuantisationScheme =
            switch cache.storage {
                case .kivi4, .kivi2, .tq4, .tq2: .q4_0
                default: cache.storage
            }
        _ = try dispatcher.backend(
            for: OperationDescriptor(
                kind: tokens == 1 ? .gemv : .gemm,
                rows: tokens, columns: length, inner: keyDimension, batchCount: heads,
                weightQuantisation: pricingScheme,
                keyValueCacheByteCount: cacheGeometry.bytesReadBesideOneKeyPlane(length: length, storage: cache.storage)
            ))

        let scale =
            usesGemma4Attention
            ? attentionScale : (attentionScale / Float(keyDimension).squareRoot())
        let keyShape = try TensorShape([keyDimension, length])
        let valueShape = try TensorShape([length, valueDimension])
        let scoreShape = try TensorShape([length, tokens])
        var keyScratch =
            scratch?.take(dataType: .float32, shape: keyShape)
            ?? MutableTensor(dataType: .float32, shape: keyShape)
        var valueScratch =
            scratch?.take(dataType: .float32, shape: valueShape)
            ?? MutableTensor(dataType: .float32, shape: valueShape)
        var scores =
            scratch?.take(dataType: .float32, shape: scoreShape)
            ?? MutableTensor(dataType: .float32, shape: scoreShape)
        var weighted =
            scratch?.take(dataType: .float32, shape: scoreShape)
            ?? MutableTensor(dataType: .float32, shape: scoreShape)

        let walk = AttentionWalk(
            heads: heads, keyDimension: keyDimension, valueDimension: valueDimension,
            tokens: tokens, length: length,
            causalOffset: isBidirectional ? length : (length - tokens),
            slidingWindow: isBidirectional ? nil : localSlidingWindow)

        let kvCount = cacheGeometry.keyValueHeadCount
        for keyValueHead in 0 ..< kvCount {
            try cache.read(.keys, layer: cacheLayer, head: keyValueHead, into: &keyScratch)
            try cache.read(.values, layer: cacheLayer, head: keyValueHead, into: &valueScratch)

            for head in 0 ..< heads
            where Swift.min(head * kvCount / heads, kvCount - 1) == keyValueHead {
                walk.score(head: head, queries: queries, keys: keyScratch, into: &scores)
                try weightScores(
                    scores, into: &weighted, scale: scale,
                    causalOffset: isBidirectional ? nil : walk.causalOffset)
                walk.mix(head: head, weights: weighted, values: valueScratch, into: &output)
            }
        }
        scratch?.give(keyScratch)
        scratch?.give(valueScratch)
        scratch?.give(scores)
        scratch?.give(weighted)
        return output
    }

    /// The engine's single hottest loop (27M terms/token at 795 cached positions). Four independent 4-wide accumulators, unrolled: width alone (one SIMD4 lane) leaves 3/4 of it idle, latency alone (one accumulator) serialises each multiply-add — fixing only one measured almost nothing; measured 2.8 cycles/term scalar against below 1 here.
    /// Reassociates (16 interleaved lanes, not left-to-right) rather than the strict sum — differs by a few ULPs, always toward better accuracy, and greedy output over a whole model is unchanged, which is checked, not argued; the `unsafe` loads stay in bounds because `count` is below both spans' extents by construction.
    @inline(__always)
    static func dot(_ left: Span<Float>, _ right: Span<Float>) -> Float {
        let count = Swift.min(left.count, right.count)
        guard count > 0 else { return 0 }
        return left.withUnsafeBufferPointer { leftBuffer in
            right.withUnsafeBufferPointer { rightBuffer in
                guard let leftStart = leftBuffer.baseAddress,
                    let rightStart = rightBuffer.baseAddress
                else { return 0 }
                let leftBytes = unsafe UnsafeRawPointer(leftStart)
                let rightBytes = unsafe UnsafeRawPointer(rightStart)
                let width = MemoryLayout<Float>.stride

                @inline(__always)
                func product(_ offset: Int) -> SIMD4<Float> {
                    let l = unsafe leftBytes.loadUnaligned(
                        fromByteOffset: offset * width, as: SIMD4<Float>.self)
                    let r = unsafe rightBytes.loadUnaligned(
                        fromByteOffset: offset * width, as: SIMD4<Float>.self)
                    return l * r
                }

                var block0 = SIMD4<Float>()
                var block1 = SIMD4<Float>()
                var block2 = SIMD4<Float>()
                var block3 = SIMD4<Float>()
                var index = 0
                while index + 16 <= count {
                    block0 += product(index)
                    block1 += product(index + 4)
                    block2 += product(index + 8)
                    block3 += product(index + 12)
                    index += 16
                }
                var lanes = (block0 + block1) + (block2 + block3)
                while index + 4 <= count {
                    lanes += product(index)
                    index += 4
                }
                var total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
                while index < count {
                    let leftTerm = unsafe leftBuffer[index]
                    let rightTerm = unsafe rightBuffer[index]
                    total += leftTerm * rightTerm
                    index += 1
                }
                return total
            }
        }
    }

    /// `scale` carries YaRN's temperature beside the usual `1/sqrt(d)`; `attentionSoftcap` carries Gemma 2's `tanh` squash, which must be applied inside the softmax — it belongs between the scores and their maximum, and there's nowhere else it can go.
    private func weightScores(
        _ scores: MutableTensor, into weighted: inout MutableTensor, scale: Float,
        causalOffset: Int?
    ) throws(EngineError) {
        let request = try SoftmaxRequest(
            input: try scores.view(named: "scores"), scale: scale, softcap: attentionSoftcap,
            causalOffset: causalOffset)
        try dispatcher.backend(for: request.descriptor).softmax(request, into: &weighted)
    }
}

/// One attention reduction's fixed geometry, so the scoring and mixing loops share it rather than taking it as
/// arguments.
struct AttentionWalk {
    let heads: Int
    let keyDimension: Int
    let valueDimension: Int
    let tokens: Int
    let length: Int
    /// Row r sees cache indices `windowStart ... r+causalOffset`.
    let causalOffset: Int
    let slidingWindow: Int?

    /// Query-key dot products for one head, up to each row's visible length (and `-infinity` prior to `slidingWindow`).
    @inline(__always)
    func score(
        head: Int, queries: MutableTensor, keys: MutableTensor, into scores: inout MutableTensor
    ) {
        queries.withSpan(of: Float.self) { queryValues in
            keys.withSpan(of: Float.self) { keyValues in
                scores.withMutableSpan(of: Float.self) { destination in
                    for query in 0 ..< tokens {
                        let queryBase = (query * heads + head) * keyDimension
                        let queryHead = queryValues.extracting(
                            queryBase ..< (queryBase + keyDimension))
                        let row = query * length
                        let visible = Swift.min(length, query + causalOffset + 1)
                        let windowStart =
                            slidingWindow.map { Swift.max(0, visible - $0) } ?? 0
                        for key in 0 ..< windowStart {
                            destination[row + key] = -Float.infinity
                        }
                        for key in windowStart ..< visible {
                            let keyBase = key * keyDimension
                            destination[row + key] = TransformerLayer.dot(
                                queryHead,
                                keyValues.extracting(keyBase ..< (keyBase + keyDimension)))
                        }
                    }
                }
            }
        }
    }

    /// The softmax-weighted sum of values for one head.
    @inline(__always)
    func mix(
        head: Int, weights: MutableTensor, values: MutableTensor, into output: inout MutableTensor
    ) {
        weights.withSpan(of: Float.self) { attentionWeights in
            values.withSpan(of: Float.self) { valueValues in
                output.withMutableSpan(of: Float.self) { destination in
                    for query in 0 ..< tokens {
                        let row = query * length
                        let outputBase = (query * heads + head) * valueDimension
                        let visible = Swift.min(length, query + causalOffset + 1)
                        let weightRow = attentionWeights.extracting(row ..< (row + visible))
                        for element in 0 ..< valueDimension {
                            // Values are stored element-major, so this walk over positions is contiguous.
                            let valueBase = element * length
                            destination[outputBase + element] = TransformerLayer.dot(
                                weightRow,
                                valueValues.extracting(valueBase ..< (valueBase + visible)))
                        }
                    }
                }
            }
        }
    }
}
