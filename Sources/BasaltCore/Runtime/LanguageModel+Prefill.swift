extension LanguageModel {
    /// The head runs over the last row only, not every row: for a 512-token prefill chunk that's one output projection instead of 512, 200 KB of logits instead of 100 MB — why a long prompt need not be fed in one enormous batch to stay cheap.
    public func logitsOfLastPosition(
        tokens: [Int], positions: [Int], cache: any DecoderCache,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> [Float] {
        guard tokens.count == positions.count, !tokens.isEmpty else {
            throw EngineError.shapeMismatch(expected: [positions.count], actual: [tokens.count])
        }
        // Compiled provider interfaces remain uniform. A generalized host cache never masquerades as
        // that specialization, even when this model was prepared over another, device-owned cache.
        let uniform = cache as? any KeyValueCache
        if let uniform, tokens.count == 1, let decoder = compiledDecoder, decoder.accepts(uniform) {
            try cacheRequirements.validate(cache, tokenCount: tokens.count)
            return try decoder.logits(token: tokens[0], position: positions[0], cache: uniform)
        }
        let normalised: MutableTensor
        if let offload = prefillOffloads[tokens.count] {
            normalised = try heterogeneousPrefillNormalisedStates(
                tokens: tokens, positions: positions, cache: cache, offload: offload, scratch: scratch)
        } else if tokens.count > 1, !prefillOffloads.isEmpty,
            let maxOffloadWidth = prefillOffloads.keys.filter({ $0 <= tokens.count && $0 > 1 }).max()
        {
            // Auto-chunk arbitrary prompt lengths across installed fixed-width ANE/heterogeneous
            // offloads (e.g. 256+256+256 ANE chunks + remaining tail on compiled Metal/eager path)
            // so ANE never has to recompile per prompt length.
            return try autoChunkedOffloadLogitsOfLastPosition(
                tokens: tokens, positions: positions, cache: cache,
                maxWidth: maxOffloadWidth, scratch: scratch)
        } else if let uniform, let prefill = compiledPrefills[tokens.count], prefill.accepts(uniform) {
            try cacheRequirements.validate(cache, tokenCount: tokens.count)
            normalised = try prefill.normalisedStates(tokens: tokens, positions: positions, cache: uniform)
        } else if let uniform, tokens.count > 1,
            let maxWidth = compiledPrefills.keys
                .filter({ $0 > 1 && $0 <= tokens.count && compiledPrefills[$0]?.accepts(uniform) == true })
                .max()
        {
            return try autoChunkedCompiledPrefillLogitsOfLastPosition(
                tokens: tokens, positions: positions, cache: uniform,
                maxWidth: maxWidth, scratch: scratch)
        } else {
            normalised = try normalisedStates(
                tokens: tokens, positions: positions, cache: cache, scratch: scratch)
        }
        return try projectLastRowLogits(normalised, cache: cache, scratch: scratch)
    }

    func projectLastRowLogits(
        _ normalised: MutableTensor, cache: any DecoderCache, scratch: ScratchArena?
    ) throws(EngineError) -> [Float] {
        let rowCount = normalised.shape.dimensions.count >= 2 ? normalised.shape.dimensions[1] : 1
        let last = try normalised.view(named: "normalised").rows((rowCount - 1) ..< rowCount)
        let logits = try projectAfterForward(last, cache: cache, scratch: scratch)
        return try logits.toFloat32Array()
    }

    /// Greedily decomposes a prompt `[tokens]` across installed `prefillOffloads` (picking the largest
    /// installed chunk width `<= remaining` at each step) and dispatches any remaining tail `< minWidth`
    /// through the compiled Metal prefill / decode / eager path, returning only the final token's logits.
    private func autoChunkedOffloadLogitsOfLastPosition(
        tokens: [Int], positions: [Int], cache: any DecoderCache,
        maxWidth: Int, scratch: ScratchArena?
    ) throws(EngineError) -> [Float] {
        let sortedWidths = prefillOffloads.keys.filter { $0 > 1 && $0 <= maxWidth }.sorted(by: >)
        var offset = 0
        var lastNormalised: MutableTensor?
        while offset < tokens.count {
            let remaining = tokens.count - offset
            guard let chunkWidth = sortedWidths.first(where: { $0 <= remaining }),
                let offload = prefillOffloads[chunkWidth]
            else {
                return try logitsOfLastPosition(
                    tokens: Array(tokens[offset...]), positions: Array(positions[offset...]),
                    cache: cache, scratch: scratch)
            }
            let end = offset + chunkWidth
            let states = try heterogeneousPrefillNormalisedStates(
                tokens: Array(tokens[offset ..< end]),
                positions: Array(positions[offset ..< end]),
                cache: cache, offload: offload, scratch: scratch)
            if end == tokens.count {
                lastNormalised = states
            } else {
                scratch?.give(states)
            }
            offset = end
        }
        guard let normalised = lastNormalised else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        return try projectLastRowLogits(normalised, cache: cache, scratch: scratch)
    }

    /// Greedily decomposes arbitrary prompt lengths across installed compiled Metal prefill widths
    /// (e.g. 256 + 256 + 64 + 8 + 1) so prompts whose exact length wasn't precompiled still run on
    /// compiled GPU graphs instead of falling back to eager per-op host dispatch.
    private func autoChunkedCompiledPrefillLogitsOfLastPosition(
        tokens: [Int], positions: [Int], cache: any KeyValueCache,
        maxWidth: Int, scratch: ScratchArena?
    ) throws(EngineError) -> [Float] {
        try cacheRequirements.validate(cache, tokenCount: tokens.count)
        let sortedWidths = compiledPrefills.keys
            .filter { $0 > 1 && $0 <= maxWidth && compiledPrefills[$0]?.accepts(cache) == true }
            .sorted(by: >)
        var offset = 0
        var lastNormalised: MutableTensor?
        while offset < tokens.count {
            let remaining = tokens.count - offset
            guard let chunkWidth = sortedWidths.first(where: { $0 <= remaining }),
                let prefill = compiledPrefills[chunkWidth]
            else {
                return try logitsOfLastPosition(
                    tokens: Array(tokens[offset...]), positions: Array(positions[offset...]),
                    cache: cache, scratch: scratch)
            }
            let end = offset + chunkWidth
            let states = try prefill.normalisedStates(
                tokens: Array(tokens[offset ..< end]),
                positions: Array(positions[offset ..< end]),
                cache: cache)
            if end == tokens.count {
                lastNormalised = states
            } else {
                scratch?.give(states)
            }
            offset = end
        }
        guard let normalised = lastNormalised else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        return try projectLastRowLogits(normalised, cache: cache, scratch: scratch)
    }
}

extension LanguageModel {
    /// Compiles a region per prompt-chunk width used, since a region resolves every threadgroup count and constant at compile time — a prompt fed in 512-chunks with 795 tokens uses two widths (512, 283), both known before the first token runs.
    /// When `captureLayerInputs` is non-empty (e.g. DFlash2 target taps), each compiled region exports those pre-layer hidden states in the same GPU command buffer.
    public func preparingPrefill(
        widths: [Int], over cache: any KeyValueCache, captureLayerInputs: [Int] = []
    ) async -> (model: LanguageModel, declined: [String]) {
        var prepared = self
        var declined: [String] = []
        let sortedTaps = Array(Set(captureLayerInputs)).sorted()
        for width in Set(widths).sorted() where width > 0 && (width > 1 || !sortedTaps.isEmpty) {
            switch await compiledPrefill(width: width, over: cache, captureLayerInputs: sortedTaps) {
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
        width: Int, over cache: any KeyValueCache, captureLayerInputs: [Int]
    ) async -> PrefillOutcome {
        // KV-shared prefill pruning (Gemma 4 E2B/E4B): disabled when layer-input taps are requested so every
        // token's full layer trajectory is preserved for DFlash/DFlash2 injection.
        let splitLayer: Int? =
            if captureLayerInputs.isEmpty,
                support.kvOwnerLayerCount > 0, support.kvOwnerLayerCount < layerCount,
                (support.kvOwnerLayerCount ..< layerCount).allSatisfy({ !support.ownsKV(atLayer: $0) })
            {
                support.kvOwnerLayerCount
            } else {
                nil
            }

        let kvQ = cache.shape.storage.isQuantised
        let kvTQ = cache.shape.storage == .tq4 || cache.shape.storage == .tq2
        let graph: ComputeGraph
        let tailGraph: ComputeGraph?
        do {
            if let splitLayer {
                graph = try DecodeGraph.lower(
                    of: weights, support: support, layerCount: layerCount, outputNorm: outputNormName,
                    head: nil, tokenCount: width, layerRange: 0 ..< splitLayer, skipOutputNorm: true,
                    kvCacheIsQuantised: kvQ, kvCacheIsTurboQuant: kvTQ)
                tailGraph = try DecodeGraph.lower(
                    of: weights, support: support, layerCount: layerCount, outputNorm: outputNormName,
                    head: nil, tokenCount: 1, layerRange: splitLayer ..< layerCount, skipOutputNorm: false,
                    kvCacheIsQuantised: kvQ, kvCacheIsTurboQuant: kvTQ)
            } else {
                graph = try DecodeGraph.lower(
                    of: weights, support: support, layerCount: layerCount, outputNorm: outputNormName,
                    head: nil, tokenCount: width, kvCacheIsQuantised: kvQ, kvCacheIsTurboQuant: kvTQ,
                    captureLayerInputs: captureLayerInputs)
                tailGraph = nil
            }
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
            let compiledTail: (any CompiledGraph)?
            if let tailGraph {
                let tail = try await compiler.compile(tailGraph)
                guard tail.accepts(cache) else {
                    return .refused("\(region.backend) compiled the shared tail and will not drive this cache")
                }
                compiledTail = tail
            } else {
                compiledTail = nil
            }
            let totalNodes = graph.nodes.count + (tailGraph?.nodes.count ?? 0)
            let prefill = try CompiledPrefill(
                compiled: compiled, weights: weights, embedding: embeddingName,
                support: support, tokenCount: width, nodeCount: totalNodes,
                dispatcher: dispatcher, sharedTail: compiledTail, sharedSplitLayer: splitLayer,
                capturedLayers: captureLayerInputs)
            guard prefill.accepts(cache) else {
                return .refused("the compiled chunk does not match this cache's geometry")
            }
            return .compiled(prefill)
        } catch {
            return .refused("\(region.backend) refused the chunk: \(error)")
        }
    }
}
