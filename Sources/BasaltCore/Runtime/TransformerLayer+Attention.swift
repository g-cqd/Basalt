/// The reduction ``TransformerLayer`` spends its time in.
///
/// Split from the block's own file because it is the one part of a block whose
/// cost is not a function of the weights: it grows with how far into a
/// conversation the sequence is, it is the only step that reads the cache, and
/// it is the step a compiling backend will claim first. Keeping it apart makes
/// the block's file the sequence of terms a checkpoint declares, and this file
/// the arithmetic those terms feed.
extension TransformerLayer {
    /// Scaled dot-product attention over the cache, with grouped queries and
    /// causal masking.
    ///
    /// Iterated over *key/value* heads on the outside and the query heads that
    /// share each of them on the inside, so a plane is read once per group
    /// rather than once per query head. That is what grouped-query attention is
    /// for, and it is also what makes the bytes this block moves equal the
    /// number the roofline was given for it.
    ///
    /// Causal masking is an offset rather than a mask tensor: row *r* of this
    /// step sits at cache index `length - tokens + r`, so everything at or
    /// before that index is visible and everything after it is not. A
    /// single-token step therefore masks nothing, which is correct — a cache
    /// holds only the past.
    ///
    /// **The mask now bounds the loops, not just the softmax.** Both
    /// contractions stop at row *r*'s own limit. Every term past it was being
    /// computed and then multiplied by a weight the softmax had already set to
    /// zero: at prefill that is the upper half of the score triangle, so the
    /// arithmetic this saves is half of the largest term in a prefill.
    ///
    /// **Everything is borrowed, nothing is copied.** The cache's planes are
    /// read into two scratch tensors that live for the whole reduction, and each
    /// reduction reads them through a ``Span`` rather than through a materialised
    /// array. The array form copied one plane per key/value head per step — at
    /// 64 positions and three key/value heads that is 98 KiB per block per token,
    /// moved for no reason on a path whose entire cost is bytes moved.
    ///
    /// - Complexity: O(*heads* · *tokens* · *length* · *headDim*) at decode,
    ///   halved at prefill by the causal bound, with four buffers allocated for
    ///   the whole call rather than two per head.
    func attend(
        queries: MutableTensor, cache: any KeyValueCache, tokens: Int,
        heads: Int, headDimension: Int, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let outputShape = try TensorShape([heads * headDimension, tokens])
        var output = scratch?.take(dataType: .float32, shape: outputShape)
            ?? MutableTensor(dataType: .float32, shape: outputShape)
        let length = cache.length(ofLayer: index)
        guard length > 0, tokens > 0 else { return output }

        // Priced before it is run. The reduction's cost is dominated by the
        // cache rather than by its arithmetic, so a backend whose working set
        // cannot hold the cache at this length declines here instead of part-way
        // through a block. Selection only — the loops below are the oracle's,
        // and a backend that wants to *run* this asks for the whole region.
        _ = try dispatcher.backend(
            for: OperationDescriptor(
                kind: tokens == 1 ? .gemv : .gemm,
                rows: tokens, columns: length, inner: headDimension, batchCount: heads,
                weightQuantisation: cache.shape.storage,
                keyValueCacheByteCount: cache.shape.bytesReadBesideOnePlane(length: length)))

        // The softmax's scale is where a multiplier on the logits goes, and a
        // long-context scheme's attention temperature is exactly that: YaRN
        // divides the scores by `t`, and its reference implementation reaches
        // the same place by scaling the query and the key by `sqrt(1/t)` each.
        // One multiplication here, no kernel that knows the scheme's name.
        let scale = attentionScale / Float(headDimension).squareRoot()
        let keyShape = try TensorShape([headDimension, length])
        let valueShape = try TensorShape([length, headDimension])
        let scoreShape = try TensorShape([length, tokens])
        var keyScratch = scratch?.take(dataType: .float32, shape: keyShape)
            ?? MutableTensor(dataType: .float32, shape: keyShape)
        var valueScratch = scratch?.take(dataType: .float32, shape: valueShape)
            ?? MutableTensor(dataType: .float32, shape: valueShape)
        var scores = scratch?.take(dataType: .float32, shape: scoreShape)
            ?? MutableTensor(dataType: .float32, shape: scoreShape)
        var weighted = scratch?.take(dataType: .float32, shape: scoreShape)
            ?? MutableTensor(dataType: .float32, shape: scoreShape)

        // Row *r* of this step sees cache indices `0 ... r + causalOffset`, and
        // nothing beyond. Both reductions stop there rather than computing a
        // full row and letting the softmax discard the tail: at prefill that
        // tail is half the triangle, and it is the largest single quantity this
        // block ever computed and threw away.
        let causalOffset = length - tokens

        for keyValueHead in 0..<cache.shape.keyValueHeadCount {
            try cache.read(.keys, layer: index, head: keyValueHead, into: &keyScratch)
            try cache.read(.values, layer: index, head: keyValueHead, into: &valueScratch)

            for head in 0..<heads
            where architecture.keyValueHead(forQueryHead: head) == keyValueHead {
                queries.withSpan(of: Float.self) { queryValues in
                    keyScratch.withSpan(of: Float.self) { keyValues in
                        scores.withMutableSpan(of: Float.self) { destination in
                            for query in 0..<tokens {
                                let queryBase = (query * heads + head) * headDimension
                                let queryHead = queryValues.extracting(
                                    queryBase..<(queryBase + headDimension))
                                let row = query * length
                                let visible = Swift.min(length, query + causalOffset + 1)
                                for key in 0..<visible {
                                    let keyBase = key * headDimension
                                    destination[row + key] = Self.dot(
                                        queryHead,
                                        keyValues.extracting(
                                            keyBase..<(keyBase + headDimension)))
                                }
                            }
                        }
                    }
                }
                try weightScores(scores, into: &weighted, scale: scale, causalOffset: causalOffset)

                weighted.withSpan(of: Float.self) { attentionWeights in
                    valueScratch.withSpan(of: Float.self) { valueValues in
                        output.withMutableSpan(of: Float.self) { destination in
                            for query in 0..<tokens {
                                let row = query * length
                                let outputBase = (query * heads + head) * headDimension
                                // Past `visible` every weight is exactly zero —
                                // the softmax wrote them — so the terms exist
                                // only to be added to nothing.
                                let visible = Swift.min(length, query + causalOffset + 1)
                                let weightRow = attentionWeights.extracting(
                                    row..<(row + visible))
                                for element in 0..<headDimension {
                                    // Values are stored element-major, so this
                                    // walk over positions is contiguous.
                                    let valueBase = element * length
                                    destination[outputBase + element] = Self.dot(
                                        weightRow,
                                        valueValues.extracting(
                                            valueBase..<(valueBase + visible)))
                                }
                            }
                        }
                    }
                }
            }
        }
        scratch?.give(keyScratch)
        scratch?.give(valueScratch)
        scratch?.give(scores)
        scratch?.give(weighted)
        return output
    }

    /// `Σ left[i] · right[i]` over as many terms as both spans have.
    ///
    /// The engine's single hottest loop: every attention score and every element
    /// of every weighted sum is one call, which at 795 cached positions is 27
    /// million terms per token. What it costs per term is what attention costs.
    ///
    /// **Sixteen terms per iteration through four vector accumulators.** Two
    /// separate limits are being dodged and both had to be, because fixing
    /// either alone measured almost nothing:
    ///
    /// - *Width.* One term at a time leaves three quarters of a 128-bit lane
    ///   idle. Four-wide loads use all of it.
    /// - *Latency.* A single accumulator makes each multiply-add wait for the
    ///   previous one, so the loop runs at the unit's latency — about four
    ///   cycles — rather than its throughput of one vector operation per cycle.
    ///   Four independent chains keep it fed.
    ///
    /// Measured on a 795-position decode step: 2.8 cycles per term with a
    /// bounds-checked scalar loop, 1.3 with four scalar accumulators, 1.3 again
    /// with `SIMD4` built element-wise out of the span — because the checked
    /// loads never became vector loads — and this form well below one.
    ///
    /// **The unsafe region is deliberate and is the whole of it.** The spans
    /// arrive already narrowed to exactly the terms to sum, `count` is below
    /// both extents by construction, and the pointer is used only for
    /// `loadUnaligned` at offsets strictly inside it. This is the one place in
    /// the package where the bounds check itself, rather than the work it
    /// guards, was the measured cost.
    ///
    /// **This reassociates, and that is a bounded choice.** Floating point
    /// addition is not associative, so summing in sixteen interleaved lanes is
    /// not the strict left-to-right sum. It differs by a few units in the last
    /// place, in the direction of *better* accuracy — shorter chains accumulate
    /// less rounding — and it is what every vectorised dot product this engine
    /// is compared against already does. The gate is that greedy output over a
    /// whole model is unchanged, which is checked, not argued.
    ///
    /// The cascade combines lanes before the narrower loops run, so the order
    /// depends only on `count` and the same inputs always give the same bits.
    ///
    /// - Complexity: O(*count*).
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

    /// Turns one head's scores into attention weights.
    ///
    /// Both of the terms a checkpoint can put on the logits ride on this call
    /// and neither is visible in its output. `scale` carries YaRN's temperature
    /// beside the usual `1/sqrt(d)`; ``TransformerLayer/attentionSoftcap``
    /// carries Gemma 2's `tanh` squash, which the softmax has to apply because
    /// it belongs between the scores and their maximum and there is nowhere
    /// else it can go.
    ///
    /// - Complexity: O(*tokens* · *length*).
    private func weightScores(
        _ scores: MutableTensor, into weighted: inout MutableTensor, scale: Float,
        causalOffset: Int
    ) throws(EngineError) {
        let request = try SoftmaxRequest(
            input: try scores.view(named: "scores"), scale: scale, softcap: attentionSoftcap,
            causalOffset: causalOffset)
        try dispatcher.backend(for: request.descriptor).softmax(request, into: &weighted)
    }
}
