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
    /// **Everything is borrowed, nothing is copied.** The cache's planes are
    /// read into two scratch tensors that live for the whole reduction, and each
    /// reduction reads them through a ``Span`` rather than through a materialised
    /// array. The array form copied one plane per key/value head per step — at
    /// 64 positions and three key/value heads that is 98 KiB per block per token,
    /// moved for no reason on a path whose entire cost is bytes moved.
    ///
    /// - Complexity: O(*heads* · *tokens* · *length* · *headDim*), with four
    ///   buffers allocated for the whole call rather than two per head.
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

        for keyValueHead in 0..<cache.shape.keyValueHeadCount {
            try cache.read(.keys, layer: index, head: keyValueHead, into: &keyScratch)
            try cache.read(.values, layer: index, head: keyValueHead, into: &valueScratch)

            for head in 0..<heads
            where architecture.keyValueHead(forQueryHead: head) == keyValueHead {
                queries.withSpan(of: Float.self) { queryValues in
                    keyScratch.withSpan(of: Float.self) { keyValues in
                        scores.withMutableSpan(of: Float.self) { destination in
                            for query in 0..<tokens {
                                for key in 0..<length {
                                    var total: Float = 0
                                    for element in 0..<headDimension {
                                        let q = queryValues[
                                            query * heads * headDimension + head * headDimension
                                                + element]
                                        total += q * keyValues[key * headDimension + element]
                                    }
                                    destination[query * length + key] = total
                                }
                            }
                        }
                    }
                }
                try weightScores(scores, into: &weighted, scale: scale, causalOffset: length - tokens)

                weighted.withSpan(of: Float.self) { attentionWeights in
                    valueScratch.withSpan(of: Float.self) { valueValues in
                        output.withMutableSpan(of: Float.self) { destination in
                            for query in 0..<tokens {
                                for element in 0..<headDimension {
                                    var total: Float = 0
                                    for key in 0..<length {
                                        // Values are stored element-major, so
                                        // this walk over positions is contiguous.
                                        total += attentionWeights[query * length + key]
                                            * valueValues[element * length + key]
                                    }
                                    destination[
                                        query * heads * headDimension + head * headDimension
                                            + element] = total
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

    /// - Complexity: O(*tokens* · *length*).
    private func weightScores(
        _ scores: MutableTensor, into weighted: inout MutableTensor, scale: Float,
        causalOffset: Int
    ) throws(EngineError) {
        let request = try SoftmaxRequest(
            input: try scores.view(named: "scores"), scale: scale, causalOffset: causalOffset)
        try dispatcher.backend(for: request.descriptor).softmax(request, into: &weighted)
    }
}
