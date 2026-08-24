extension LanguageModel {
    /// Compiles the whole decode step into one region, if any registered backend
    /// will take all of it.
    ///
    /// **All of it, or none of it, and that is a measurement rather than
    /// fastidiousness.** A partition that covers most of a token still pays a
    /// submission per region boundary, and a submission was measured at
    /// 145–193 µs against the 1.55 ms the whole token's weights cost to read. A
    /// graph split into two regions and thirty fallback nodes is therefore no
    /// better than the per-operation path it came from, and it is a great deal
    /// harder to reason about. So the plan is accepted only when it is a single
    /// region covering every node, and declined with a sentence otherwise.
    ///
    /// The per-operation path is not disturbed. A model this returns unchanged
    /// runs exactly as it did.
    ///
    /// - Parameter cache: the cache the compiled region will drive. Checked here
    ///   rather than per token, because a region whose attention holds the cache
    ///   resident accepts only a cache that lives where it computes, and the
    ///   place to find that out is at load.
    /// - Returns: the model — with ``compiledDecoder`` set when it compiled —
    ///   and the reason it did not, when it did not. The reason is returned
    ///   rather than logged for the same reason
    ///   ``BackendDispatcher/discovering(_:calibration:overrides:)`` returns its
    ///   rejections: "why is this slow" is usually answered by "the path you
    ///   assumed was running isn't".
    /// - Complexity: one lowering, O(*layers*) nodes, plus whatever the backend's
    ///   compile costs — hundreds of milliseconds on some, a pipeline lookup on
    ///   others. Called once, never inside a token.
    public func preparingDecode(
        over cache: any KeyValueCache
    ) async -> (model: LanguageModel, declined: String?) {
        let graph: ComputeGraph
        do {
            graph = try DecodeGraph.lower(
                of: weights, support: support, layerCount: layerCount,
                outputNorm: outputNormName, head: outputName)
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
                support: support, nodeCount: graph.nodes.count)
            guard prepared.compiledDecoder?.accepts(cache) == true else {
                return (self, "the compiled decode step does not match this cache's geometry")
            }
            return (prepared, nil)
        } catch {
            return (self, "\(region.backend) refused the decode step: \(error)")
        }
    }

    // MARK: - What a decode step is made of

    /// Copies one embedding row into position `index` of `hidden`, scaled.
    ///
    /// Extracted so the compiled decode path and the per-operation path gather a
    /// row the same way rather than twice — the scale in particular is invisible
    /// when dropped, because the first block's normalisation divides it straight
    /// back out and only the residual stream carries the difference.
    ///
    /// Gemma's `sqrt(d)` is applied here, where the row is gathered, rather than
    /// folded into the table once at load: the table is mapped, may be
    /// quantised, and is the model's largest tensor — scaling it in place would
    /// mean materialising 2.5 GiB of fp32 to save one multiply per element per
    /// token. See ``ArchitectureSupport/embeddingScale``.
    ///
    /// - Parameter row: scratch for the widened row, `width` fp32 elements.
    /// - Complexity: O(*d*), touching only the pages of the row named.
    static func gather(
        token: Int, from table: TensorView, width: Int, scale: Float, index: Int,
        into hidden: inout MutableTensor, row: inout MutableTensor
    ) throws(EngineError) {
        try BlockDequantiser.dequantise(try table.rows(token..<(token + 1)), into: &row)
        row.withSpan(of: Float.self) { values in
            hidden.withMutableSpan(of: Float.self) { destination in
                for element in 0..<width {
                    destination[index * width + element] = values[element] * scale
                }
            }
        }
    }
}
