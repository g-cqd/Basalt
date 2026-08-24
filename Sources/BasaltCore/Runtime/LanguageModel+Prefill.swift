extension LanguageModel {
    /// The logits of the last position, which is what a plain decode step and
    /// every prefill chunk want.
    ///
    /// The head runs over one row rather than over all of them. For a decode
    /// step the two are the same thing; for a 512-token prefill chunk the
    /// difference is 512 output projections against one, and 100 MB of logits
    /// against 200 KB. That is why a long prompt does not have to be fed to the
    /// model in one enormous batch to be cheap.
    ///
    /// - Complexity: O(*d* · *vocabulary*) on top of the blocks, independent of
    ///   how many tokens were fed.
    public func logitsOfLastPosition(
        tokens: [Int], positions: [Int], cache: any KeyValueCache,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> [Float] {
        // Three paths, and which one runs is decided by the width alone. A
        // single token takes the decode region, which owns its head because at
        // one position the head *is* one row. A chunk takes a prefill region of
        // its own width when one was compiled, and finishes through the head
        // below. Anything else — a width nobody prepared, a backend that
        // declined — falls back to the per-operation loop, which computes the
        // same thing more slowly and is never wrong.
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
            .rows((tokens.count - 1)..<tokens.count)
        let logits = try project(last, scratch: scratch)
        return try logits.toFloat32Array()
    }
}

extension LanguageModel {
    /// Compiles a region for each prompt-chunk width this generation will use.
    ///
    /// **Why the widths have to be named up front.** A region resolves every
    /// threadgroup count and every constant when it is compiled, which is what
    /// makes running it cost one submission and about five hundred setters — so
    /// it is compiled for a width. A prompt fed in chunks of 512 with 795 tokens
    /// in it uses two widths, 512 and 283, and both are known before the first
    /// token runs. Compiling is also asynchronous, because on some backends it
    /// invokes a model compiler, and
    /// ``logitsOfLastPosition(tokens:positions:cache:scratch:)`` is not; this is
    /// the hook where those two facts are reconciled.
    ///
    /// The second and later regions are much cheaper than the first. What
    /// compiling costs on the GPU is wiring the weights — `bytesNoCopy` at a
    /// measured ~21 µs per MiB — and ``WeightBufferCache`` keys those on the page
    /// range, so a second region over the same checkpoint pays for its
    /// activation buffers and its unpacked weights and nothing else.
    ///
    /// - Parameters:
    ///   - widths: positions per chunk. Duplicates and non-positive values are
    ///     ignored rather than refused, so a caller may hand this
    ///     `[chunk, remainder]` without checking whether the two coincide.
    ///   - cache: the cache the regions will drive. Checked here rather than per
    ///     chunk, for the reason ``preparingDecode(over:)`` gives.
    /// - Returns: the model — with a region per width that compiled — and one
    ///   sentence per width that did not. Returned rather than logged, because
    ///   "why is prefill still slow" is answered by "the region you assumed was
    ///   running was declined, and here is what it said".
    /// - Complexity: one lowering and one compile per distinct width. Called
    ///   before a generation, never inside one.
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

    /// A region, or the sentence explaining why there is none.
    ///
    /// A bespoke enum rather than `Result<_, some Error>` for the reason
    /// ``MetalContext/Outcome`` gives: the failure is a sentence for a human,
    /// and wrapping a `String` in an `Error` conformance adds a type nobody
    /// catches.
    enum PrefillOutcome: Sendable {
        case compiled(CompiledPrefill)
        case refused(String)
    }

    /// A region for one width, or the sentence explaining why there is none.
    ///
    /// - Complexity: one lowering plus the backend's compile.
    private func compiledPrefill(
        width: Int, over cache: any KeyValueCache
    ) async -> PrefillOutcome {
        let graph: ComputeGraph
        do {
            // `head: nil` ends the region at the final normalisation. The output
            // projection runs over one row outside it; see ``CompiledPrefill``.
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
