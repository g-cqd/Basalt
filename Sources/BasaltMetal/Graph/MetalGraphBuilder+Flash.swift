import BasaltCore
import Metal

/// The one-dispatch form of attention, for a region that covers a chunk of
/// positions rather than a single one.
///
/// **Why the shape of the lowering changes and not just the kernel.**
/// ``MetalGraphBuilder/emitAttention(_:)`` lowers to three dispatches — append,
/// split reduction, combine — because a dispatch has no global barrier and a
/// decode step has too few threadgroups to fill the machine without cutting the
/// cached positions up. Over a prompt neither reason holds. A 512-position chunk
/// is already hundreds of threadgroups before any splitting, and a threadgroup
/// that carries its query rows from the first cached position to the last has
/// nothing left to combine. So the split and the combine both go, along with the
/// partials buffer between them, and what is left is the append followed by one
/// launch. See `Flash.metal`.
extension MetalGraphBuilder {
    /// Emits the flash form, or reports that this node keeps the split one.
    ///
    /// Declined for a single position, where the matrix units would run at one
    /// row in eight and the split reduction is the right kernel; and for a head
    /// too wide for a threadgroup's scratch, which is a refusal to be *slower*
    /// rather than a refusal to run — the caller emits the reduction that is
    /// correct at every shape.
    ///
    /// - Returns: whether the step was emitted.
    /// - Throws: whatever allocating the output activation throws.
    /// - Complexity: O(1) to encode; O(*tokens* · *length* · *headDim*)
    ///   arithmetic at run, on the matrix units.
    mutating func emitFlash(
        _ node: GraphNode, queries: MetalGraphStep.Binding, heads: Int, headDimension: Int,
        tokens: Int, keyValueHeads: Int, layer: Int, scale: Float
    ) throws(EngineError) -> Bool {
        guard tokens > 1 else { return false }
        // Sized for the widest element a cache may hold rather than for the one
        // this call will bring, because a region is compiled once and handed a
        // cache per call: an fp32 cache that did not fit would otherwise be
        // discovered at the first token, with the region already built around a
        // kernel that cannot run.
        let layout = FlashAttentionLayout(
            headDimension: headDimension, elementBytes: TensorDataType.float32.byteWidth)
        guard layout.fits(within: context.device.maxThreadgroupMemoryLength) else { return false }
        // Specialised here rather than where the step is encoded, because the
        // scratch this step will be handed is computed from a layout that
        // assumes the specialised kernel ran. A pipeline the device refuses
        // would leave the two disagreeing by the size of the accumulator, which
        // is the failure the driver does not diagnose — so a refusal declines
        // the whole path instead, and the split reduction runs.
        guard context.flashPipelines.pair(headDimension: headDimension) != nil else {
            return false
        }

        let output = try activation(node.output)
        let parameters = AttentionParams(
            headCount: UInt32(heads), keyValueHeadCount: UInt32(keyValueHeads),
            headDimension: UInt32(headDimension), length: 0, tokenCount: UInt32(tokens),
            capacity: 0, start: 0, layer: UInt32(layer), chunkCount: 1, scale: scale)
        steps.append(
            MetalGraphStep(
                kernel: .attentionFlash(headDimension: headDimension),
                bindings: [
                    queries, MetalGraphStep.Binding(.cacheKeys, at: 1),
                    MetalGraphStep.Binding(.cacheValues, at: 2),
                    MetalGraphStep.Binding(.buffer(output), at: 3),
                ],
                payload: .attention(parameters), payloadIndex: 4,
                threadgroups: MTLSize(
                    width: tokens.dividedRoundingUp(by: FlashAttentionLayout.queryTile),
                    height: heads, depth: 1),
                writes: [.buffer(output)], scratch: .flash(headDimension: headDimension),
                layer: layer))
        return true
    }
}
