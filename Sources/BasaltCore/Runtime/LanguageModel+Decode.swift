extension LanguageModel {
    /// Accepted only as a single region covering every node — a partition still pays a submission per region boundary (measured 145-193 µs against 1.55 ms to read a token's weights), so a split graph is no better than the per-operation path it came from.
    public func preparingDecode(
        over cache: any KeyValueCache, chaining: Int = 8
    ) async -> (model: LanguageModel, declined: String?) {
        let graph: ComputeGraph
        do {
            // Enable Flash-Decoding split-K automatically for long-context float16/float32 caches
            // on few-head GQA/MQA checkpoints (e.g. Gemma 4, Qwen3.5) so decode saturates all GPU cores.
            let isFloatingKV =
                cache.shape.storage == .none(.float16) || cache.shape.storage == .none(.float32)
            let fdSplits: Int? =
                (isFloatingKV && cache.shape.capacity >= 2048 && architecture.headCount <= 16)
                ? 4 : nil
            graph = try DecodeGraph.lower(
                of: weights, support: support, layerCount: layerCount,
                outputNorm: outputNormName, head: outputName,
                flashDecodeSplits: fdSplits,
                kvCacheIsQuantised: !isFloatingKV)
        } catch {
            return (self, "the decode step could not be lowered: \(error)")
        }

        let plan = dispatcher.plan(graph)
        guard plan.fallbackNodes.isEmpty, plan.regions.count == 1,
            let region = plan.regions.first, region.nodes.count == graph.nodes.count
        else {
            return (
                self,
                "no backend takes the whole decode step: \(plan.regions.count) region(s) and "
                    + "\(plan.fallbackNodes.count) unclaimed node(s) of \(graph.nodes.count). "
                    + "A partition pays a submission per boundary, which is the cost being removed"
            )
        }
        guard
            let compiler = dispatcher.backends.lazy
                .compactMap({ $0 as? any GraphBackend })
                .first(where: { $0.identifier == region.backend })
        else {
            return (self, "\(region.backend) planned the region and is not registered")
        }

        do {
            let compiled = try await compiler.compile(graph)
            guard compiled.accepts(cache) else {
                return (
                    self,
                    "\(region.backend) compiled the decode step and will not drive this cache: "
                        + "an attention node holds the cache where it computes, and this one lives "
                        + "somewhere else"
                )
            }
            var prepared = self
            prepared.compiledDecoder = try CompiledDecoder(
                compiled: compiled, weights: weights, embedding: embeddingName,
                support: support, nodeCount: graph.nodes.count, dispatcher: dispatcher)
            guard prepared.compiledDecoder?.accepts(cache) == true else {
                return (self, "the compiled decode step does not match this cache's geometry")
            }
            // Reported, not refused: a region that will not chain still decodes one step per submission, which is correct, just not chained.
            let unchained = prepared.compiledDecoder?.preparingChain(steps: chaining)
            return (prepared, unchained.map { "decode steps are not chained: \($0)" })
        } catch {
            return (self, "\(region.backend) refused the decode step: \(error)")
        }
    }

    /// Gemma's `sqrt(d)` is applied here rather than folded into the embedding table at load: the table is mapped and may be quantised, so scaling it in place would mean materialising 2.5 GiB of fp32 to save one multiply per element per token.
    /// `row` is one embedding row of scratch; its length is the width every row is copied at.
    static func gather(
        token: Int, from table: TensorView, scale: Float, index: Int,
        into hidden: inout MutableTensor, row: inout MutableTensor
    ) throws(EngineError) {
        let width = row.elementCount
        try BlockDequantiser.dequantise(try table.rows(token ..< (token + 1)), into: &row)
        row.withSpan(of: Float.self) { values in
            hidden.withMutableSpan(of: Float.self) { destination in
                for element in 0 ..< width {
                    destination[index * width + element] = values[element] * scale
                }
            }
        }
    }
}
