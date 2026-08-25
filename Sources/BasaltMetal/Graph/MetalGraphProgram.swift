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
        // The fusion is decided first because the lifetimes depend on it: a
        // folded pair is one dispatch, so the value between them is not a
        // dependency any barrier has to express.
        let fusion = MetalGraphFusion(of: graph)
        builder.planLifetimes(of: graph, fusion: fusion)
        try builder.resolveInputs(of: graph)
        for (index, node) in graph.nodes.enumerated() {
            let action = fusion.actions[index]
            if action != .folded {
                let next = index + 1 < graph.nodes.count ? graph.nodes[index + 1] : nil
                try builder.emit(node, action: action, fused: action == .emit ? nil : next)
            }
            // After the emit, never before: a buffer returned first could be
            // handed straight back as this node's own destination, which would
            // put its output on top of an operand it is still reading.
            builder.recycle(after: index)
        }
        return try builder.finish(graph)
    }
}
