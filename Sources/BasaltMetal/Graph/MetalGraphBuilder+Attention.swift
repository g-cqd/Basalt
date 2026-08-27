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
    /// - Parameter rotatingKeysBy: the `rope` node folded into this one, whose
    ///   rotation the append evaluates as it stores. Its output is never
    ///   written, so this reads *its* activation where it would otherwise read
    ///   the rotated keys. See ``MetalGraphFusion/Fold/Kind/rotatedAppend``.
    mutating func emitAttention(
        _ node: GraphNode, rotatingKeysBy rotation: GraphNode? = nil
    ) throws(EngineError) {
        guard node.inputs.count == 3 else {
            throw refusal(
                "attention \(node.output.name) takes three operands — this step's rotated queries, "
                    + "keys and values")
        }
        // Where the append's keys come from. With the rotation folded in, the
        // node's own key operand is a value nothing writes; what the append
        // reads is what the rotation read.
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
        // `keySource` rather than the node's key operand, which a folded
        // rotation leaves unwritten — and the rotation's own activation is the
        // one the append will address, so it is the one that has to fit.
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

        // Buffers 5 and 6 are bound whether or not the rotation was folded in:
        // the kernel declares them either way, and an argument a kernel declares
        // and a dispatch does not bind fails Metal's validation layer even
        // though `hasRope` keeps it unread. The keys are the cheapest thing to
        // point them at, exactly as a GEMV points its absent residual at its own
        // activation.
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
        // **The split exists because a decode step has too few threadgroups, and
        // a batch does not.** One threadgroup per (position, query head) is nine
        // of them at one token on a GPU with eight cores, which is why the cached
        // positions are cut eight ways *there* and four ways for a fourteen-head
        // block — ``AttentionParams/chunks(forQueryHeads:)`` splits until the
        // grid fills the machine, and the head count is the half of that product
        // the node already knows. At 512 positions the same arrangement is
        // already 4608 threadgroups, so splitting again would multiply the
        // partials — 512 · 9 · 8 · 66 floats is 9.7 MB per block, 292 MB across
        // the model — to subdivide work that is not short of parallelism. The
        // chunk count is therefore a property of the node's own width rather
        // than a constant.
        let chunks = tokens == 1 ? AttentionParams.chunks(forQueryHeads: heads) : 1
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
        // `.attentionSplit` names a pipeline the head dimension decides and
        // falls back to `.attention` when ``FlashPipelineCache/splitPair``
        // declines the shape. The fallback is safe for the pipeline alone —
        // ``MetalStepEncoding/variants(of:)`` resolves a declined
        // specialisation to the unspecialised kernel — but not for the *shape
        // of the region*, so whether the specialisation exists is asked here,
        // through the same memoised cache the encoder will ask, before the
        // combine below is or is not emitted.
        let registered =
            AttentionParams.registeredSplit.withLock({ $0 })
            && context.flashPipelines.splitPair(headDimension: headDimension) != nil
        let split =
            registered
            ? MetalGraphStep.Kernel.attentionSplit(headDimension: headDimension)
            : .attention
        let output = try activation(node.output)

        // **At one chunk there is no combine, and that is a level per block.**
        // One threadgroup holds a (token, head)'s whole reduction, so the
        // registered kernel normalises in its own epilogue and writes the
        // attention output where the record would have gone — deleting a
        // launch *and the barrier between the split and its combine*, which is
        // a whole level of every block's DAG. This is the fold that measured
        // 28% *slower* when it was tried against the old kernel at eight
        // chunks: collapsing to one threadgroup per head was the cost then,
        // and the register kernel's chunk sweep has since made one chunk the
        // optimum on its own merits, which turned the collapse from a price
        // into a refund. Guarded on `registered` because the unspecialised
        // kernel keeps the record contract: an emit that skipped the combine
        // against a declined specialisation would hand the old kernel an
        // output buffer two floats per head too small for the records it
        // writes.
        if registered, chunks == 1 {
            steps.append(
                MetalGraphStep(
                    kernel: split,
                    bindings: [
                        queries, MetalGraphStep.Binding(.cacheKeys, at: 1),
                        MetalGraphStep.Binding(.cacheValues, at: 2),
                        MetalGraphStep.Binding(.buffer(output), at: 3),
                    ],
                    payload: .attention(parameters), payloadIndex: 4,
                    threadgroups: MTLSize(width: heads, height: tokens, depth: 1),
                    writes: [.buffer(output)], scratch: .fixed(scratchBytes),
                    layer: layer))
            return
        }

        // One record of `headDimension + 2` floats per (token, head, chunk): the
        // chunk's weighted sum, then its own maximum and denominator.
        let partials = try scratch(elements: tokens * heads * chunks * (headDimension + 2))
        steps.append(
            MetalGraphStep(
                kernel: split,
                bindings: [
                    queries, MetalGraphStep.Binding(.cacheKeys, at: 1),
                    MetalGraphStep.Binding(.cacheValues, at: 2),
                    MetalGraphStep.Binding(.buffer(partials), at: 3),
                ],
                payload: .attention(parameters), payloadIndex: 4,
                threadgroups: MTLSize(width: heads, height: tokens, depth: chunks),
                writes: [.buffer(partials)], scratch: .fixed(scratchBytes),
                layer: layer))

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
        // ``MetalGraphBuilder`` on buffers. Released at this node's own level:
        // the combine that reads them is this node, so anything taking the slot
        // has to run after it.
        give(partials, releasedAt: level)
    }
}
