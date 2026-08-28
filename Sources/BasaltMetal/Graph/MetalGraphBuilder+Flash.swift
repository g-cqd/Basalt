import BasaltCore
import Metal

extension MetalGraphBuilder {
    mutating func emitFlash(
        _ node: GraphNode, queries: MetalGraphStep.Binding, heads: Int, headDimension: Int,
        tokens: Int, keyValueHeads: Int, layer: Int, scale: Float
    ) throws(EngineError) -> Bool {
        guard tokens > 1 else { return false }
        // Sized for fp32 (the widest cache element): layout is fixed per region at compile time, but the cache type is chosen per call.
        let layout = FlashAttentionLayout(
            headDimension: headDimension, elementBytes: TensorDataType.float32.byteWidth)
        guard layout.fits(within: context.device.maxThreadgroupMemoryLength) else { return false }
        // Must decline here: scratch sizing elsewhere assumes this kernel ran, so a later refusal would silently mismatch buffer sizes.
        guard context.flashPipelines.pair(headDimension: headDimension) != nil else {
            return false
        }

        let output = try activation(node.output)
        let parameters = AttentionParams(
            headCount: UInt32(heads), keyValueHeadCount: UInt32(keyValueHeads),
            headDimension: UInt32(headDimension), length: 0, tokenCount: UInt32(tokens),
            capacity: 0, start: 0, layer: UInt32(layer), scale: scale)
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
