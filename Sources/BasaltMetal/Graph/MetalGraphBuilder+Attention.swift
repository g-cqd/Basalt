import BasaltCore
import Metal

/// The attention node: a `kv_append` dispatch, then the reduction. Two
/// dispatches because the boundary between them is the only global barrier —
/// the append must complete before any threadgroup of the reduction reads the
/// plane it wrote. The node stays one `GraphOperation` because what passes
/// between them is the cache, which is state rather than a value an SSA list
/// could carry.
extension MetalGraphBuilder {
    /// - Parameter rotatingKeysBy: the `rope` node folded into the append,
    ///   whose rotation the append evaluates as it stores.
    mutating func emitAttention(
        _ node: GraphNode, rotatingKeysBy rotation: GraphNode? = nil
    ) throws(EngineError) {
        guard node.inputs.count == 3 else {
            throw refusal(
                "attention \(node.output.name) takes three operands — this step's rotated queries, "
                    + "keys and values")
        }
        var keySource = node.inputs[1]
        var rotationTables: (cosine: String, sine: String)?
        var interleavedKeys = false
        if let rotation {
            guard rotation.operation == .rope, rotation.inputs.count == 3,
                rotation.output.name == node.inputs[1]
            else {
                throw refusal(
                    "attention \(node.output.name) was planned with a folded key rotation that "
                        + "does not produce its keys. MetalGraphFusion.rotatedAppendFold requires "
                        + "both, so reaching this means the plan and the emitter disagree")
            }
            guard let pairing = rotation.attributes.pairing else {
                throw refusal(
                    "rope \(rotation.output.name) has no pairing. Interleaved (i, i+1) and halved "
                        + "(i, i + headDim/2) are both in the wild at identical shapes, and "
                        + "choosing wrongly gives fluent output that ignores word order")
            }
            interleavedKeys = pairing == .interleaved
            keySource = rotation.inputs[0]
            rotationTables = (cosine: rotation.inputs[1], sine: rotation.inputs[2])
        }
        guard let headDimension = node.attributes.headDimension,
            let heads = node.attributes.headCount,
            let keyValueHeads = node.attributes.keyValueHeadCount,
            let layer = node.attributes.layerIndex,
            let scale = node.attributes.scale
        else {
            throw refusal(
                "attention \(node.output.name) needs headDimension, headCount, "
                    + "keyValueHeadCount, layerIndex and scale. None is inferable from a "
                    + "flattened channel axis, and a wrong one produces fluent output")
        }
        guard headDimension > 0, keyValueHeads > 0, heads > 0, layer >= 0,
            heads % keyValueHeads == 0
        else {
            throw refusal(
                "attention \(node.output.name): \(heads) query heads do not divide into "
                    + "\(keyValueHeads) key/value heads")
        }
        let queryWidth = heads * headDimension
        guard node.output.shape.elementCount % queryWidth == 0 else {
            throw EngineError.shapeMismatch(
                expected: [queryWidth], actual: [node.output.shape.elementCount])
        }
        let tokens = node.output.shape.elementCount / queryWidth
        let keyWidth = keyValueHeads * headDimension
        // A folded rotation leaves the node's key operand unwritten; the
        // rotation's own input is what the append will address.
        for operand in [keySource, node.inputs[2]] {
            guard try elementCount(of: operand) == tokens * keyWidth else {
                throw EngineError.shapeMismatch(
                    expected: [tokens * keyWidth], actual: [try elementCount(of: operand)])
            }
        }
        if let rotationTables {
            for table in [rotationTables.cosine, rotationTables.sine] {
                guard try elementCount(of: table) == tokens * keyWidth else {
                    throw EngineError.shapeMismatch(
                        expected: [tokens * keyWidth], actual: [try elementCount(of: table)])
                }
            }
        }
        guard try elementCount(of: node.inputs[0]) == tokens * queryWidth else {
            throw EngineError.shapeMismatch(
                expected: [tokens * queryWidth], actual: [try elementCount(of: node.inputs[0])])
        }

        // Every block addresses one cache, so the first attention node fixes
        // its geometry and the rest must agree.
        let needed = MetalCacheRequirement(
            layerCount: layer + 1, keyValueHeadCount: keyValueHeads,
            headDimension: headDimension)
        if let existing = requirement {
            guard existing.keyValueHeadCount == keyValueHeads,
                existing.headDimension == headDimension
            else {
                throw refusal(
                    "attention \(node.output.name) wants \(keyValueHeads)x\(headDimension) and an "
                        + "earlier block in this region wants "
                        + "\(existing.keyValueHeadCount)x\(existing.headDimension); one cache "
                        + "cannot be both")
            }
            requirement = MetalCacheRequirement(
                layerCount: Swift.max(existing.layerCount, needed.layerCount),
                keyValueHeadCount: keyValueHeads, headDimension: headDimension)
        } else {
            requirement = needed
        }
        attentionLayers.append((layer: layer, tokenCount: tokens))

        // Buffers 5 and 6 are bound whether or not the rotation was folded in:
        // an argument a kernel declares and a dispatch does not bind fails
        // Metal's validation layer even though `hasRope` keeps it unread.
        let keyBinding = try binding(of: keySource).at(0)
        var cosineBinding = keyBinding.at(5)
        var sineBinding = keyBinding.at(6)
        if let rotationTables {
            cosineBinding = try binding(of: rotationTables.cosine).at(5)
            sineBinding = try binding(of: rotationTables.sine).at(6)
        }
        steps.append(
            MetalGraphStep(
                kernel: .cacheAppend,
                bindings: [
                    keyBinding,
                    try binding(of: node.inputs[2]).at(1),
                    MetalGraphStep.Binding(.cacheKeys, at: 2),
                    MetalGraphStep.Binding(.cacheValues, at: 3),
                    cosineBinding, sineBinding,
                ],
                payload: .append(
                    CacheParams(
                        headCount: UInt32(keyValueHeads), headDimension: UInt32(headDimension),
                        capacity: 0, slot: 0, layer: UInt32(layer),
                        tokenCount: UInt32(tokens),
                        hasRope: rotationTables == nil ? 0 : 1,
                        interleaved: interleavedKeys ? 1 : 0)),
                payloadIndex: 4,
                threadgroups: MTLSize(
                    width: (tokens * keyWidth).dividedRoundingUp(by: Self.threadsPerThreadgroup),
                    height: 1, depth: 1),
                writes: [.cacheKeys, .cacheValues],
                layer: layer))

        let queries = try binding(of: node.inputs[0]).at(0)
        if try emitFlash(
            node, queries: queries, heads: heads, headDimension: headDimension, tokens: tokens,
            keyValueHeads: keyValueHeads, layer: layer, scale: scale)
        {
            return
        }
        // One threadgroup owns a (token, head)'s whole ring walk and
        // normalises in its own epilogue. Chunked splits feeding a combine
        // launch measured 1.01-1.13x slower at every width once the reduction
        // kept its accumulator in registers, so the chunked form was deleted.
        guard context.flashPipelines.splitPair(headDimension: headDimension) != nil else {
            throw refusal(
                "attention \(node.output.name): head dimension \(headDimension) is odd, past "
                    + "\(FlashPipelineCache.widestSplitHead), or refused a pipeline by this "
                    + "device — the register reduction cannot hold it, and the engine refuses "
                    + "what it cannot run right")
        }
        let parameters = AttentionParams(
            headCount: UInt32(heads), keyValueHeadCount: UInt32(keyValueHeads),
            headDimension: UInt32(headDimension), length: 0, tokenCount: UInt32(tokens),
            capacity: 0, start: 0, layer: UInt32(layer), scale: scale)
        // Eight per-simdgroup accumulator rows, then each simdgroup's maximum
        // and denominator — must match the kernel's carve.
        let scratchBytes =
            (headDimension + 2) * Self.simdgroupsPerThreadgroup * MemoryLayout<Float>.stride
        let output = try activation(node.output)
        steps.append(
            MetalGraphStep(
                kernel: .attentionSplit(headDimension: headDimension),
                bindings: [
                    queries, MetalGraphStep.Binding(.cacheKeys, at: 1),
                    MetalGraphStep.Binding(.cacheValues, at: 2),
                    MetalGraphStep.Binding(.buffer(output), at: 3),
                ],
                payload: .attention(parameters), payloadIndex: 4,
                threadgroups: MTLSize(width: heads, height: tokens, depth: 1),
                writes: [.buffer(output)], scratch: .fixed(scratchBytes),
                layer: layer))
    }
}
