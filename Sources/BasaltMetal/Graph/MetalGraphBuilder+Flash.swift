import BasaltCore
import Metal

extension MetalGraphBuilder {
    mutating func emitFlash(
        _ node: GraphNode, queries: MetalGraphStep.Binding, geometry: MetalAttentionGeometry
    ) throws(EngineError) -> Bool {
        let tokens = geometry.tokens
        let heads = geometry.heads
        let headDimension = geometry.headDimension
        if tokens >= 4, node.attributes.kvCacheIsTurboQuant == true,
            context.flashPipelines.flashTQPair(headDimension: headDimension) != nil
        {
            let output = try activation(node.output)
            steps.append(
                MetalGraphStep(
                    kernel: .attentionFlashTQ(headDimension: headDimension),
                    bindings: [
                        queries, MetalGraphStep.Binding(.cacheKeys, at: 1),
                        MetalGraphStep.Binding(.cacheValues, at: 2),
                        MetalGraphStep.Binding(.buffer(output), at: 3)
                    ],
                    payload: .attention(geometry.parameters), payloadIndex: 4,
                    threadgroups: MTLSize(width: heads, height: tokens.dividedRoundingUp(by: 8), depth: 1),
                    writes: [.buffer(output)], layer: geometry.layer))
            return true
        }
        if tokens >= 4, node.attributes.kvCacheIsQuantised == true,
            node.attributes.kvCacheIsTurboQuant != true,
            context.flashPipelines.flashKIVIPair(headDimension: headDimension) != nil
        {
            let output = try activation(node.output)
            steps.append(
                MetalGraphStep(
                    kernel: .attentionFlashKIVI(headDimension: headDimension),
                    bindings: [
                        queries, MetalGraphStep.Binding(.cacheKeys, at: 1),
                        MetalGraphStep.Binding(.cacheValues, at: 2),
                        MetalGraphStep.Binding(.buffer(output), at: 3)
                    ],
                    payload: .attention(geometry.parameters), payloadIndex: 4,
                    threadgroups: MTLSize(width: heads, height: tokens.dividedRoundingUp(by: 8), depth: 1),
                    writes: [.buffer(output)], layer: geometry.layer))
            return true
        }
        guard tokens > 1, node.attributes.kvCacheIsQuantised != true else { return false }
        // Sized for fp32 (the widest cache element): layout is fixed per region at compile time, but the cache type is chosen per call.
        let layout = FlashAttentionLayout(
            headDimension: headDimension, elementBytes: TensorDataType.float32.byteWidth)
        guard layout.fits(within: context.device.maxThreadgroupMemoryLength) else { return false }
        // Must decline here: scratch sizing elsewhere assumes this kernel ran, so a later refusal would silently mismatch buffer sizes.
        guard context.flashPipelines.pair(headDimension: headDimension) != nil else {
            return false
        }

        let output = try activation(node.output)
        let parameters = geometry.parameters
        steps.append(
            MetalGraphStep(
                kernel: .attentionFlash(headDimension: headDimension),
                bindings: [
                    queries, MetalGraphStep.Binding(.cacheKeys, at: 1),
                    MetalGraphStep.Binding(.cacheValues, at: 2),
                    MetalGraphStep.Binding(.buffer(output), at: 3)
                ],
                payload: .attention(parameters), payloadIndex: 4,
                threadgroups: MTLSize(
                    width: tokens.dividedRoundingUp(by: FlashAttentionLayout.queryTile),
                    height: heads, depth: 1),
                writes: [.buffer(output)], scratch: .flash(headDimension: headDimension),
                layer: geometry.layer))
        return true
    }
}
