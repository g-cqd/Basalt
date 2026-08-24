import BasaltCore
import Metal

/// The node that makes a whole decode step one region.
///
/// **Three dispatches, not one, and the reason is a hardware fact rather than a
/// preference.** A dispatch has no global barrier; only the boundary between two
/// dispatches on the same encoder does. The append has to be complete before any
/// threadgroup of the reduction reads the plane it wrote, and the reduction's
/// chunks have to be complete before they are combined. So the node lowers to
/// `kv_append`, `attention_split` and `attention_combine` — three encoded
/// dispatches out of about 540 and no submission at all. Under the per-operation
/// contract those same three would have been three round trips per layer, 90 per
/// token, and the whole exercise would have been pointless.
///
/// It stays *one* ``GraphOperation`` because the ordering between them is not
/// expressible in an SSA list: the thing that passes from the append to the
/// reduction is the cache, and the cache is state rather than a value.
///
/// **A chunk of positions takes two, and it is a different kernel rather than a
/// wider dispatch of these.** Neither reason for the split survives a batch: a
/// 512-position chunk is hundreds of threadgroups before anything is cut up, and
/// a threadgroup that carries its query rows from the first cached position to
/// the last has nothing to combine. See
/// ``MetalGraphBuilder/emitFlash(_:queries:heads:headDimension:tokens:keyValueHeads:layer:scale:)``,
/// which is tried first and which this falls through to when it declines.
extension MetalGraphBuilder {
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` for a
    ///   missing attribute or a geometry that disagrees with a previous
    ///   attention node in the same region — thirty blocks share one cache, so
    ///   they must agree about its shape.
    /// - Complexity: O(1) to encode; O(*length* · *headDim*) bytes at run.
    mutating func emitAttention(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 3 else {
            throw refusal(
                "attention \(node.output.name) takes three operands — this step's rotated queries, "
                    + "keys and values")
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
        for operand in node.inputs.dropFirst() {
            guard try elementCount(of: operand) == tokens * keyWidth else {
                throw EngineError.shapeMismatch(
                    expected: [tokens * keyWidth], actual: [try elementCount(of: operand)])
            }
        }
        guard try elementCount(of: node.inputs[0]) == tokens * queryWidth else {
            throw EngineError.shapeMismatch(
                expected: [tokens * queryWidth], actual: [try elementCount(of: node.inputs[0])])
        }

        // Thirty blocks address one cache, so the first attention node fixes its
        // geometry and the rest must agree. A disagreement here would be a
        // per-layer head width — a Gemma 3n shape — which this runtime already
        // refuses at load, so reaching it means the refusal was bypassed.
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

        steps.append(
            MetalGraphStep(
                kernel: .cacheAppend,
                bindings: [
                    try binding(of: node.inputs[1]).at(0),
                    try binding(of: node.inputs[2]).at(1),
                    MetalGraphStep.Binding(.cacheKeys, at: 2),
                    MetalGraphStep.Binding(.cacheValues, at: 3),
                ],
                payload: .append(
                    CacheParams(
                        headCount: UInt32(keyValueHeads), headDimension: UInt32(headDimension),
                        capacity: 0, slot: 0, layer: UInt32(layer),
                        tokenCount: UInt32(tokens))),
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
        // **The split exists because a decode step has too few threadgroups, and
        // a batch does not.** One threadgroup per (position, query head) is nine
        // of them at one token on a GPU with tens of cores, which is why the
        // cached positions are cut eight ways there. At 512 positions the same
        // arrangement is already 4608 threadgroups, so splitting again would
        // multiply the partials — 512 · 9 · 8 · 66 floats is 9.7 MB per block,
        // 292 MB across the model — to subdivide work that is not short of
        // parallelism. The chunk count is therefore a property of the node's own
        // width rather than a constant.
        let chunks = tokens == 1 ? AttentionParams.chunks : 1
        // One record of `headDimension + 2` floats per (token, head, chunk): the
        // chunk's weighted sum, then its own maximum and denominator.
        let partials = try scratch(elements: tokens * heads * chunks * (headDimension + 2))
        let parameters = AttentionParams(
            headCount: UInt32(heads), keyValueHeadCount: UInt32(keyValueHeads),
            headDimension: UInt32(headDimension), length: 0, tokenCount: UInt32(tokens),
            capacity: 0, start: 0, layer: UInt32(layer), chunkCount: UInt32(chunks),
            scale: scale)
        // The split kernel carves this into the query it caches, one accumulator
        // per simdgroup, and each simdgroup's running maximum and denominator.
        let scratchBytes =
            (headDimension * (1 + Self.simdgroupsPerThreadgroup)
                + 2 * Self.simdgroupsPerThreadgroup) * MemoryLayout<Float>.stride
        steps.append(
            MetalGraphStep(
                kernel: .attention,
                bindings: [
                    queries, MetalGraphStep.Binding(.cacheKeys, at: 1),
                    MetalGraphStep.Binding(.cacheValues, at: 2),
                    MetalGraphStep.Binding(.buffer(partials), at: 3),
                ],
                payload: .attention(parameters), payloadIndex: 4,
                threadgroups: MTLSize(width: heads, height: tokens, depth: chunks),
                writes: [.buffer(partials)], scratch: .fixed(scratchBytes),
                layer: layer))

        let output = try activation(node.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.attentionCombine),
                bindings: [
                    MetalGraphStep.Binding(.buffer(partials), at: 0),
                    MetalGraphStep.Binding(.buffer(output), at: 1),
                ],
                payload: .attention(parameters), payloadIndex: 2,
                threadgroups: MTLSize(width: heads, height: tokens, depth: 1),
                writes: [.buffer(output)], layer: layer))
        // The partials have no ``GraphValue`` and so no lifetime the graph
        // records; they are dead the instant the combine above has read them,
        // and returned here rather than left to accumulate one per block. At 512
        // positions that is 36 MB reused instead of 36 MB held thirty times.
        // Safe because the encoder runs its dispatches in order — see
        // ``MetalGraphBuilder`` on buffers.
        give(partials)
    }
}
