import BasaltCore
import Metal

/// A ``ComputeGraph`` resolved into device buffers and encodable steps.
///
/// **This is where the region stops being a description and becomes memory.**
/// Every weight is wrapped once — zero-copy out of the mapping the loader
/// produced, wired through ``WeightBufferCache`` so a token never pays the
/// measured 21 µs per MiB again — every intermediate gets a buffer sized from
/// its declared shape, and every node becomes a ``MetalGraphStep`` with its
/// pipeline and constants already chosen. Building this is the expensive part of
/// compiling and it happens once per model.
///
/// **Buffers are not reused between values, and that is a deliberate
/// non-optimisation.** A liveness analysis would let thirty blocks share a
/// handful of scratch buffers; the whole of a 30-layer 576-wide model's
/// intermediates is under two megabytes, against 105 MB of weights, so what such
/// an analysis buys is nothing and what it costs is a class of aliasing bug that
/// produces fluent output.
struct MetalGraphProgram: Sendable {
    let steps: [MetalGraphStep]
    let buffers: [MetalBufferBox]

    /// Values written per token, with the buffer and byte count each needs.
    let inputs: [(name: String, buffer: Int, byteCount: Int)]

    /// Values read back per token.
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

    /// Bytes of weight this region holds resident, for a caller sizing a budget.
    let residentByteCount: Int

    /// Resolves `graph` against `context`.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` naming
    ///   the node and what about it could not be lowered — a matmul whose
    ///   weights are not a constant, an attribute a node needs and does not
    ///   carry, a packing no kernel reads. Every one is a refusal rather than a
    ///   guess, and the planner reads it as a request to split.
    /// - Complexity: O(*nodes*), plus one page-table walk per weight tensor.
    static func build(
        _ graph: ComputeGraph, context: MetalContext, allocationLimit: Int
    ) throws(EngineError) -> MetalGraphProgram {
        var builder = MetalGraphBuilder(context: context, allocationLimit: allocationLimit)
        try builder.resolveInputs(of: graph)
        for node in graph.nodes { try builder.emit(node) }
        return try builder.finish(graph)
    }
}
