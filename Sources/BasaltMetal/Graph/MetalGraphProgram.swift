import BasaltCore
import Metal

struct MetalGraphProgram: Sendable {
    let steps: [MetalGraphStep]
    let encodings: [MetalStepEncoding]
    let buffers: [MetalBufferBox]
    let constants: MetalBufferBox
    let constantOffsets: [Int]
    let dynamicPayloads: [MetalCompiledGraph.DynamicPayload]
    let inputs: [(name: String, buffer: Int, byteCount: Int)]
    let outputs: [(name: String, buffer: Int, byteCount: Int)]
    let attentionLayers: [(layer: Int, tokenCount: Int)]
    let cacheRequirement: MetalCacheRequirement?
    let residentByteCount: Int
    let activationByteCount: Int

    /// Runs of steps with no dependency between them, in order. Computed over buffer slots, not value names — two steps can share a recycled buffer with no shared value, and grouping by name would call those independent and race.
    let groups: [Range<Int>]

    let emissionOrder: [Int]

    /// Whether this region's activation buffers come from `context`'s cross-region shared pool (serialised under
    /// `context.sharedExecutionLock` at submission time so prefill widths `[512, 128, 32, 8]` share one buffer set).
    var sharesActivationPool = false

    /// Whether running this region leaves the state after its first token in the cache's checkpoint.
    var savesCheckpoint = false

    /// Number of independent sequences stepped together (`1` for single-sequence decode/prefill).
    var batchSequences = 1

    /// What unpacking every quantised projection over a chunk to fp16 would hold resident: two bytes a weight, once a
    /// matrix however many projections read it.
    static func unpackedBytes(of graph: ComputeGraph) -> Int {
        var counted: Set<String> = []
        var bytes = 0
        for node in graph.nodes where node.operation == .matmul && node.inputs.count == 2 {
            let shape = node.output.shape
            guard shape.elementCount != shape.leadingDimension,
                let weights = graph.constants[node.inputs[1]],
                MetalPacking.of(weights.quantisation) != nil,
                counted.insert(node.inputs[1]).inserted
            else { continue }
            bytes += weights.elementCount * TensorDataType.float16.byteWidth
        }
        return bytes
    }

    static func build(
        _ graph: ComputeGraph, context: MetalContext, allocationLimit: Int, residentLimit: Int,
        batchSequences: Int = 1
    ) throws(EngineError) -> MetalGraphProgram {
        var builder = MetalGraphBuilder(
            context: context, allocationLimit: allocationLimit, residentLimit: residentLimit,
            batchSequences: batchSequences)
        let readers = MetalValueReaders(of: graph)
        // Fusion is decided first because lifetimes depend on it: a folded set is one dispatch, so its values are not dependencies any barrier has to express.
        let fusion = MetalGraphFusion(of: graph, readers: readers, batchSequences: batchSequences)
        let objections = fusion.objections(against: graph, readers: readers)
        guard objections.isEmpty else {
            throw EngineError.unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue,
                operation:
                    "graph \(graph.name): the fusion plan is unsound and was refused rather than "
                    + "emitted — \(objections.map(\.description).joined(separator: "; "))")
        }
        // Must run after fusion and before allocation: a buffer's element type decides its size, and a value the fusion dropped never gets one.
        builder.narrowing = MetalNarrowing(of: graph, readers: readers, fusion: fusion)
        builder.readsPackedWeights =
            MetalKernel.readsPackedWeights ?? (unpackedBytes(of: graph) > residentLimit)
        // Multi-token prefill graphs (width > 2, single-sequence) share one cross-region activation pool so compiling
        // `[512, 128, 32, 8]` allocates only the peak width's buffers once instead of 4 separate copies.
        let maxInputTokens =
            graph.inputs
            .map { v in
                let lead = Swift.max(v.shape.leadingDimension, 1)
                return v.shape.elementCount / lead
            }
            .max() ?? 1
        builder.sharesActivationPool = (batchSequences == 1 && maxInputTokens > 2)
        builder.planLifetimes(of: graph, fusion: fusion)
        try builder.resolveInputs(of: graph)
        for (index, node) in graph.nodes.enumerated() {
            // Set before the emit — a pooled buffer may only go to a value whose level is past its last reader's, and allocation is judged against this.
            builder.level = index < builder.nodeLevels.count ? builder.nodeLevels[index] : 0
            switch fusion.actions[index] {
                case .folded: break
                case .emit: try builder.emit(node)
                case .fused(let fold):
                    try builder.emit(
                        node, fold: fold.kind, absorbing: fold.absorbed.map { graph.nodes[$0] })
            }
            // After the emit, never before — a buffer returned first could be handed straight back as this node's own output, aliasing an operand it's still reading.
            builder.recycle(after: index)
        }
        return try builder.finish(graph)
    }
}
