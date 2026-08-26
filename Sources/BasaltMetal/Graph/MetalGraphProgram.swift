import BasaltCore
import Metal

/// A ``ComputeGraph`` resolved into device buffers and encodable steps.
///
/// **This is where the region stops being a description and becomes memory.**
/// Every weight is wrapped once — zero-copy out of the mapping the loader
/// produced, wired through ``WeightBufferCache`` so a token never pays the
/// measured 21 µs per MiB again — every intermediate gets a buffer, and every
/// node becomes a ``MetalGraphStep`` with its pipeline and constants already
/// chosen. Building this is the expensive part of compiling and it happens once
/// per model and width.
///
/// **Two pre-passes run over the node list before any of it is emitted**, rather
/// than decisions being taken per node:
///
/// - ``MetalGraphFusion`` decides which adjacent pairs become one kernel. It
///   changes no arithmetic; it removes about ninety launches from a decode
///   step's five hundred and forty.
/// - ``MetalGraphBuilder/planLifetimes(of:)`` decides when an activation buffer
///   may be reused. Not reusing them was once deliberate, and the measurement
///   behind it was a decode measurement: 1.9 MB of intermediates against 105 MB
///   of weights, so a liveness analysis bought nothing and risked a class of
///   aliasing bug that produces fluent output. The same graph over 512 positions
///   is 704 MB of intermediates, which is not a rounding error against anything,
///   and it grows with the prompt while the weights do not.
struct MetalGraphProgram: Sendable {
    let steps: [MetalGraphStep]

    /// What each step actually has to set, having removed everything the step
    /// before it already left bound. One entry per ``steps`` entry, in the same
    /// order — see ``MetalStepEncoding``.
    let encodings: [MetalStepEncoding]
    let buffers: [MetalBufferBox]

    /// Every step's constant, written once. See ``MetalConstantTable``.
    let constants: MetalBufferBox

    /// Where each step's constant starts in that table, in the same order as
    /// ``steps``.
    ///
    /// Kept, though ``encodings`` already folded them in, so that a second
    /// encoding plan can be built from the same region — the complete one a
    /// subset needs. See
    /// ``MetalCompiledGraph/probeDeviceSeconds(omitting:cache:iterations:regrouping:)``.
    let constantOffsets: [Int]

    /// The slots of that table a token rewrites: an append's ring slot and a
    /// reduction's visible length, and nothing else.
    let dynamicPayloads: [MetalCompiledGraph.DynamicPayload]

    /// Values written per execution, with the buffer and byte count each needs.
    let inputs: [(name: String, buffer: Int, byteCount: Int)]

    /// Values read back per execution.
    let outputs: [(name: String, buffer: Int, byteCount: Int)]

    /// Blocks whose attention appends to the cache, in the order they run, with
    /// the positions each appends.
    ///
    /// Carried rather than recovered from ``steps`` because it is consulted once
    /// per block per token: a scan of 480 steps thirty times over is 14,000
    /// iterations inside a budget of half a millisecond.
    let attentionLayers: [(layer: Int, tokenCount: Int)]

    /// What the cache must look like, or `nil` for a region that reads none.
    let cacheRequirement: MetalCacheRequirement?

    /// Bytes of weight this region holds resident — wrapped in place, or
    /// unpacked once for a batched projection.
    let residentByteCount: Int

    /// Bytes of activation buffer, after recycling. Reported apart from the
    /// weights because it is the term that grows with the batch.
    let activationByteCount: Int

    /// Runs of steps with no dependency between them, in order.
    ///
    /// **A compute encoder created with the default dispatch type puts an
    /// implicit barrier between every pair of dispatches**, which is exactly what
    /// an SSA list needs and is free to ask for — and is also far more ordering
    /// than the graph actually requires. A block's query, key and value
    /// projections read the same normalisation and write three different
    /// buffers; so do its gate and up projections. Serialised, each waits for the
    /// one before it to drain.
    ///
    /// So the encoder is created concurrent and the real dependencies are
    /// restored explicitly: the steps are cut into runs where no member writes
    /// what another reads or writes, and one `memoryBarrier` separates each run
    /// from the next.
    ///
    /// **Computed over buffer slots rather than value names**, which is not a
    /// detail: ``MetalGraphBuilder`` recycles a buffer once the value in it is
    /// dead, so two steps can share storage while sharing no value. A grouping
    /// that reasoned about names would call those independent and let them race.
    let groups: [Range<Int>]

    /// Where each step stood before ``MetalGraphSchedule/levelled(_:)`` sorted
    /// them — `emissionOrder[i]` is the lowering's index for `steps[i]`.
    ///
    /// **Kept for one reason: it is what lets the schedule be raced against its
    /// own predecessor in one process.** Undoing this permutation recovers the
    /// order the lowering emitted, and running the same greedy cut over that
    /// recovers the grouping this region would have had — so both arms can be
    /// submitted pass by pass on the same machine in the same window, which is
    /// the only comparison this project accepts. See
    /// ``MetalCompiledGraph/raceOrderings(_:cache:passes:warm:)``.
    let emissionOrder: [Int]

    /// Resolves `graph` against `context`.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` naming
    ///   the node and what about it could not be lowered — a matmul whose
    ///   weights are not a constant, an attribute a node needs and does not
    ///   carry, a packing no kernel reads — or
    ///   ``EngineError/allocationTooLarge(requested:limit:)`` when the region's
    ///   weights and activations together exceed `residentLimit`. Every one is a
    ///   refusal rather than a guess, and the planner reads it as a request to
    ///   split.
    /// - Complexity: O(*nodes*), plus one page-table walk per weight tensor and
    ///   one unpack per quantised weight a batched region reads.
    static func build(
        _ graph: ComputeGraph, context: MetalContext, allocationLimit: Int, residentLimit: Int
    ) throws(EngineError) -> MetalGraphProgram {
        var builder = MetalGraphBuilder(
            context: context, allocationLimit: allocationLimit, residentLimit: residentLimit)
        // One reader analysis, three consumers. Both pre-passes below and every
        // fold rule ask it who reads what; building it once is what let the folds
        // stop being pairs.
        let readers = MetalValueReaders(of: graph)
        // The fusion is decided first because the lifetimes depend on it: a
        // folded set is one dispatch, so the values inside it are not
        // dependencies any barrier has to express.
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        let objections = fusion.objections(against: graph, readers: readers)
        guard objections.isEmpty else {
            throw EngineError.unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue,
                operation:
                    "graph \(graph.name): the fusion plan is unsound and was refused rather than "
                    + "emitted — \(objections.map(\.description).joined(separator: "; "))")
        }
        // After the fusion and before anything is allocated: a buffer's element
        // type decides its size, and a value the fusion dropped never gets one.
        builder.narrowing = MetalNarrowing(of: graph, readers: readers)
        builder.planLifetimes(of: graph, fusion: fusion)
        try builder.resolveInputs(of: graph)
        for (index, node) in graph.nodes.enumerated() {
            // Before the emit, because every allocation this node makes is
            // judged against it: a pooled buffer may only be handed to a value
            // whose level is past the level its last reader ran at. See
            // ``MetalGraphBuilder/take(byteCount:)``.
            builder.level = index < builder.nodeLevels.count ? builder.nodeLevels[index] : 0
            switch fusion.actions[index] {
            case .folded: break
            case .emit: try builder.emit(node)
            case .fused(let fold):
                try builder.emit(
                    node, fold: fold.kind, absorbing: fold.absorbed.map { graph.nodes[$0] })
            }
            // After the emit, never before: a buffer returned first could be
            // handed straight back as this node's own destination, which would
            // put its output on top of an operand it is still reading.
            builder.recycle(after: index)
        }
        return try builder.finish(graph)
    }
}
