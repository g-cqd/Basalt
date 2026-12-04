import BasaltCore
import Metal

/// The attention node: a `kv_append` dispatch, then the reduction. Two
/// dispatches because the boundary between them is the only global barrier —
/// the append must complete before any threadgroup of the reduction reads the
/// plane it wrote. The node stays one `GraphOperation` because what passes
/// between them is the cache, which is state rather than a value an SSA list
/// could carry.
extension MetalGraphBuilder {
    /// `rotatingKeysBy`: the `rope` node folded into the append,
    /// whose rotation the append evaluates as it stores.
    mutating func emitAttention(
        _ node: GraphNode, rotatingKeysBy rotation: GraphNode? = nil
    ) throws(EngineError) {
        let geometry = try MetalAttentionGeometry(of: node)
        if geometry.readsSharedCache {
            guard node.inputs.count == 1 else {
                throw refusal(
                    "shared-cache attention \(node.output.name) takes one operand (rotated queries)")
            }
            let queryElements = geometry.tokens * geometry.queryWidth
            guard try elementCount(of: node.inputs[0]) == queryElements else {
                throw EngineError.shapeMismatch(
                    expected: [queryElements], actual: [try elementCount(of: node.inputs[0])])
            }
            try requireCache(for: node, geometry: geometry)
            let queries = try binding(of: node.inputs[0]).at(0)
            if try emitFlash(node, queries: queries, geometry: geometry) { return }
            try emitRegisterReduction(node, queries: queries, geometry: geometry)
            return
        }
        guard node.inputs.count == 3 else {
            throw refusal(
                "attention \(node.output.name) takes three operands — this step's rotated queries, "
                    + "keys and values")
        }
        let keys = try MetalFoldedKeyRotation(attention: node, rotation: rotation)
        try checkOperands(of: node, geometry: geometry, keys: keys)
        try requireCache(for: node, geometry: geometry)
        attentionLayers.append((layer: geometry.layer, tokenCount: geometry.tokens))
        try emitAppend(node, geometry: geometry, keys: keys)

        let queries = try binding(of: node.inputs[0]).at(0)
        if try emitFlash(node, queries: queries, geometry: geometry) {
            return
        }
        try emitRegisterReduction(node, queries: queries, geometry: geometry)
    }

    private func checkOperands(
        of node: GraphNode, geometry: MetalAttentionGeometry, keys: MetalFoldedKeyRotation
    ) throws(EngineError) {
        let keyElements = geometry.tokens * geometry.keyWidth
        var keyShaped = [keys.keySource, node.inputs[2]]
        if let tables = keys.tables {
            keyShaped += [tables.cosine, tables.sine]
        }
        for operand in keyShaped {
            guard try elementCount(of: operand) == keyElements else {
                throw EngineError.shapeMismatch(
                    expected: [keyElements], actual: [try elementCount(of: operand)])
            }
        }
        let queryElements = geometry.tokens * geometry.queryWidth
        guard try elementCount(of: node.inputs[0]) == queryElements else {
            throw EngineError.shapeMismatch(
                expected: [queryElements], actual: [try elementCount(of: node.inputs[0])])
        }
    }

    /// Every block addresses one cache; mixed head widths (e.g. Gemma 4's 256 local / 512 global)
    /// share the maximum head dimension stride (`cacheHeadStride`).
    private mutating func requireCache(
        for node: GraphNode, geometry: MetalAttentionGeometry
    ) throws(EngineError) {
        let needed = MetalCacheRequirement(
            layerCount: geometry.layer + 1, keyValueHeadCount: geometry.keyValueHeads,
            headDimension: geometry.headDimension,
            allowsMixedHeadDimension: geometry.slidingWindow > 0 || geometry.readsSharedCache)
        guard let existing = requirement else {
            requirement = needed
            return
        }
        guard existing.keyValueHeadCount == needed.keyValueHeadCount else {
            throw refusal(
                "attention \(node.output.name) wants \(needed.keyValueHeadCount) kv heads "
                    + "and an earlier block in this region wants \(existing.keyValueHeadCount)")
        }
        let allowMixed = existing.allowsMixedHeadDimension || needed.allowsMixedHeadDimension
        if !allowMixed, existing.headDimension != needed.headDimension {
            throw refusal(
                "attention \(node.output.name) wants \(needed.keyValueHeadCount)x"
                    + "\(needed.headDimension) and an earlier block in this region wants "
                    + "\(existing.keyValueHeadCount)x\(existing.headDimension); one cache "
                    + "cannot be both")
        }
        requirement = MetalCacheRequirement(
            layerCount: Swift.max(existing.layerCount, needed.layerCount),
            keyValueHeadCount: needed.keyValueHeadCount,
            headDimension: Swift.max(existing.headDimension, needed.headDimension),
            allowsMixedHeadDimension: allowMixed)
    }

    /// Buffers 5 and 6 are bound whether or not the rotation was folded in:
    /// an argument a kernel declares and a dispatch does not bind fails
    /// Metal's validation layer even though `hasRope` keeps it unread.
    private mutating func emitAppend(
        _ node: GraphNode, geometry: MetalAttentionGeometry, keys: MetalFoldedKeyRotation
    ) throws(EngineError) {
        let keyBinding = try binding(of: keys.keySource).at(0)
        var cosineBinding = keyBinding.at(5)
        var sineBinding = keyBinding.at(6)
        if let tables = keys.tables {
            cosineBinding = try binding(of: tables.cosine).at(5)
            sineBinding = try binding(of: tables.sine).at(6)
        }
        steps.append(
            MetalGraphStep(
                kernel: .cacheAppend,
                bindings: [
                    keyBinding,
                    try binding(of: node.inputs[2]).at(1),
                    MetalGraphStep.Binding(.cacheKeys, at: 2),
                    MetalGraphStep.Binding(.cacheValues, at: 3),
                    cosineBinding, sineBinding
                ],
                payload: .append(
                    CacheParams(
                        headCount: UInt32(geometry.keyValueHeads),
                        headDimension: UInt32(geometry.headDimension),
                        capacity: 0, slot: 0, layer: UInt32(geometry.layer),
                        tokenCount: UInt32(geometry.tokens),
                        hasRope: keys.tables == nil ? 0 : 1,
                        interleaved: keys.interleaved ? 1 : 0)),
                payloadIndex: 4,
                threadgroups: MTLSize(
                    width: (geometry.tokens * geometry.keyWidth)
                        .dividedRoundingUp(by: Self.threadsPerThreadgroup),
                    height: 1, depth: 1),
                writes: [.cacheKeys, .cacheValues],
                layer: geometry.layer))
    }

    /// One threadgroup owns a (token, head)'s whole ring walk and normalises in its own epilogue,
    /// EXCEPT for few-head single-token decode (`tokens == 1 && heads <= 8`), where Flash-Decoding
    /// split-K (`flash_decode_{f16,f32}` + `flash_decode_combine`, Dao et al. 2023) partitions the KV
    /// ring across `splitCount = 4` threadgroups per head so long-context decode saturates all GPU cores
    /// instead of leaving >50% of cores idle!
    private mutating func emitRegisterReduction(
        _ node: GraphNode, queries: MetalGraphStep.Binding, geometry: MetalAttentionGeometry
    ) throws(EngineError) {
        let headDimension = geometry.headDimension
        if geometry.flashDecodeSplits > 1,
            context.flashPipelines.flashDecodePair(headDimension: headDimension) != nil
        {
            try emitFlashDecodeSplitK(
                node, queries: queries, geometry: geometry, splits: geometry.flashDecodeSplits)
            return
        }
        guard context.flashPipelines.splitPair(headDimension: headDimension) != nil else {
            throw refusal(
                "attention \(node.output.name): head dimension \(headDimension) is odd, past "
                    + "\(FlashPipelineCache.widestSplitHead), or refused a pipeline by this "
                    + "device — the register reduction cannot hold it, and the engine refuses "
                    + "what it cannot run right")
        }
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
                    MetalGraphStep.Binding(.buffer(output), at: 3)
                ],
                payload: .attention(geometry.parameters), payloadIndex: 4,
                threadgroups: MTLSize(width: geometry.heads, height: geometry.tokens, depth: 1),
                writes: [.buffer(output)], scratch: .fixed(scratchBytes),
                layer: geometry.layer))
    }

    private mutating func emitFlashDecodeSplitK(
        _ node: GraphNode, queries: MetalGraphStep.Binding, geometry: MetalAttentionGeometry,
        splits: Int
    ) throws(EngineError) {
        let headDimension = geometry.headDimension
        let scratchBytes =
            (headDimension + 2) * Self.simdgroupsPerThreadgroup * MemoryLayout<Float>.stride
        let partialBytes =
            geometry.tokens * geometry.heads * splits * (headDimension + 2)
            * MemoryLayout<Float>.stride
        guard
            let partialBuf = context.device.makeBuffer(
                length: Swift.max(partialBytes, 16), options: .storageModeShared)
        else {
            throw EngineError.allocationTooLarge(
                requested: partialBytes, limit: allocationLimit)
        }
        buffers.append(MetalBufferBox(partialBuf))
        activationByteCount += partialBuf.length
        let partialsSlot = buffers.count - 1
        let output = try activation(node.output)

        var params = geometry.parameters
        params.splitCount = UInt32(splits)

        // Stage 1: parallel split-K KV ring reduction across `splits` threadgroups per `(head, token)`.
        steps.append(
            MetalGraphStep(
                kernel: .attentionFlashDecode(headDimension: headDimension),
                bindings: [
                    queries, MetalGraphStep.Binding(.cacheKeys, at: 1),
                    MetalGraphStep.Binding(.cacheValues, at: 2),
                    MetalGraphStep.Binding(.buffer(partialsSlot), at: 3)
                ],
                payload: .attention(params), payloadIndex: 4,
                threadgroups: MTLSize(
                    width: geometry.heads, height: geometry.tokens, depth: splits),
                writes: [.buffer(partialsSlot)], scratch: .fixed(scratchBytes),
                layer: geometry.layer))

        // Stage 2: log-sum-exp combine across `0 ..< splits` into final output.
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.flashDecodeCombine),
                bindings: [
                    MetalGraphStep.Binding(.buffer(partialsSlot), at: 0),
                    MetalGraphStep.Binding(.buffer(output), at: 1)
                ],
                payload: .attention(params), payloadIndex: 2,
                threadgroups: MTLSize(width: geometry.heads, height: geometry.tokens, depth: 1),
                writes: [.buffer(output)],
                layer: geometry.layer))
    }
}
