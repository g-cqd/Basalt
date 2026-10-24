extension LanguageModel {
    /// The head runs over the last row only, not every row: for a 512-token prefill chunk that's one output projection instead of 512, 200 KB of logits instead of 100 MB — why a long prompt need not be fed in one enormous batch to stay cheap.
    public func logitsOfLastPosition(
        tokens: [Int], positions: [Int], cache: any KeyValueCache,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> [Float] {
        // Which of three paths runs is decided by width alone: one token takes the decode region (the head IS one row there); a chunk takes a matching prefill region if compiled; anything else falls back to the slower per-operation loop, which is never wrong.
        if tokens.count == 1, let decoder = compiledDecoder, decoder.accepts(cache) {
            return try decoder.logits(
                token: tokens[0], position: positions[0], cache: cache)
        }
        let normalised: MutableTensor
        if let prefill = compiledPrefills[tokens.count], prefill.accepts(cache) {
            normalised = try prefill.normalisedStates(
                tokens: tokens, positions: positions, cache: cache)
        } else {
            normalised = try normalisedStates(
                tokens: tokens, positions: positions, cache: cache, scratch: scratch)
        }
        let last = try normalised.view(named: "normalised")
            .rows((tokens.count - 1) ..< tokens.count)
        let logits = try projectAfterForward(last, cache: cache, scratch: scratch)
        return try logits.toFloat32Array()
    }
}

extension LanguageModel {
    /// Compiles a region per prompt-chunk width used, since a region resolves every threadgroup count and constant at compile time — a prompt fed in 512-chunks with 795 tokens uses two widths (512, 283), both known before the first token runs.
    public func preparingPrefill(
        widths: [Int], over cache: any KeyValueCache
    ) async -> (model: LanguageModel, declined: [String]) {
        var prepared = self
        var declined: [String] = []
        for width in Set(widths).sorted() where width > 1 {
            switch await compiledPrefill(width: width, over: cache) {
                case .compiled(let region): prepared.compiledPrefills[width] = region
                case .refused(let reason): declined.append("\(width) positions: \(reason)")
            }
        }
        return (prepared, declined)
    }

    enum PrefillOutcome: Sendable {
        case compiled(CompiledPrefill)
        case refused(String)
    }

    private func compiledPrefill(
        width: Int, over cache: any KeyValueCache
    ) async -> PrefillOutcome {
        let graph: ComputeGraph
        do {
            // `head: nil` ends the region at the final normalisation; the output projection runs over one row outside it (see ``CompiledPrefill``).
            graph = try DecodeGraph.lower(
                of: weights, support: support, layerCount: layerCount,
                outputNorm: outputNormName, head: nil, tokenCount: width)
        } catch {
            return .refused("the chunk could not be lowered: \(error)")
        }

        let plan = dispatcher.plan(graph)
        guard plan.fallbackNodes.isEmpty, plan.regions.count == 1,
            let region = plan.regions.first, region.nodes.count == graph.nodes.count
        else {
            return .refused(
                "no backend takes the whole chunk: \(plan.regions.count) region(s) and "
                    + "\(plan.fallbackNodes.count) unclaimed node(s) of \(graph.nodes.count)")
        }
        guard
            let compiler = dispatcher.backends.lazy
                .compactMap({ $0 as? any GraphBackend })
                .first(where: { $0.identifier == region.backend })
        else {
            return .refused("\(region.backend) planned the region and is not registered")
        }

        do {
            let compiled = try await compiler.compile(graph)
            guard compiled.accepts(cache) else {
                return .refused(
                    "\(region.backend) compiled the chunk and will not drive this cache: an "
                        + "attention node holds the cache where it computes, and this one lives "
                        + "somewhere else")
            }
            let prefill = try CompiledPrefill(
                compiled: compiled, weights: weights, embedding: embeddingName,
                support: support, tokenCount: width, nodeCount: graph.nodes.count)
            guard prefill.accepts(cache) else {
                return .refused("the compiled chunk does not match this cache's geometry")
            }
            return .compiled(prefill)
        } catch {
            return .refused("\(region.backend) refused the chunk: \(error)")
        }
    }
}
