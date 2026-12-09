extension LanguageModel {
    /// Compiles multi-sequence weight-sharing decode regions for each width in `widths` (`2...8`), so `logitsOfBatch`
    /// steps `B` independent sequences in one GPU weight sweep instead of `B` separate sweeps.
    public func preparingBatchedDecode(
        widths: [Int], over cache: any KeyValueCache
    ) async -> (model: LanguageModel, declined: [String]) {
        var prepared = self
        var declined: [String] = []
        let isFloatingKV =
            cache.shape.storage == .none(.float16) || cache.shape.storage == .none(.float32)
        for width in Set(widths).sorted() where width >= 2 && width <= 8 {
            let graph: ComputeGraph
            do {
                graph = try DecodeGraph.lower(
                    of: weights, support: support, layerCount: layerCount,
                    outputNorm: outputNormName, head: outputName, tokenCount: width,
                    kvCacheIsQuantised: !isFloatingKV)
            } catch {
                declined.append("batch \(width): lower failed: \(error)")
                continue
            }
            let plan = dispatcher.plan(graph)
            guard plan.fallbackNodes.isEmpty, plan.regions.count == 1,
                let region = plan.regions.first, region.nodes.count == graph.nodes.count
            else {
                declined.append("batch \(width): not covered by a single backend")
                continue
            }
            guard
                let compiler = dispatcher.backends.lazy
                    .compactMap({ $0 as? any BatchedGraphBackend })
                    .first(where: { $0.identifier == region.backend })
            else {
                declined.append("batch \(width): \(region.backend) does not support batched multi-sequence decode")
                continue
            }
            do {
                let compiled = try await compiler.compileBatched(graph, batchSize: width)
                let batched = try CompiledBatchedDecode(
                    compiled: compiled, weights: weights, embedding: embeddingName,
                    support: support, batchSize: width, nodeCount: graph.nodes.count)
                guard batched.accepts(Array(repeating: cache, count: width)) else {
                    declined.append("batch \(width): compiled region declined the cache geometry")
                    continue
                }
                prepared.compiledBatchedDecodes[width] = batched
            } catch {
                declined.append("batch \(width): \(error)")
            }
        }
        return (prepared, declined)
    }

    /// Advances `tokens.count` independent sequences by one token each, returning one logit vector per sequence.
    /// Uses a compiled weight-sharing batched decode region when one matches `tokens.count` and every cache; falls
    /// back transparently to sequential `logitsOfLastPosition` otherwise.
    public func logitsOfBatch(
        tokens: [Int], positions: [Int], caches: [any DecoderCache]
    ) throws(EngineError) -> [[Float]] {
        guard tokens.count == positions.count, tokens.count == caches.count else {
            throw EngineError.shapeMismatch(expected: [tokens.count], actual: [caches.count])
        }
        guard !tokens.isEmpty else { return [] }
        if tokens.count >= 2, let batched = compiledBatchedDecodes[tokens.count] {
            let uniform = caches.compactMap { $0 as? any KeyValueCache }
            if uniform.count == caches.count, batched.accepts(uniform) {
                return try batched.logits(tokens: tokens, positions: positions, caches: uniform)
            }
        }
        var result: [[Float]] = []
        result.reserveCapacity(tokens.count)
        for index in tokens.indices {
            result.append(
                try logitsOfLastPosition(
                    tokens: [tokens[index]], positions: [positions[index]], cache: caches[index]))
        }
        return result
    }
}
