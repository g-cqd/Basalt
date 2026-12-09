import BasaltCore
import Synchronization

extension MetalGraphFusion {
    /// A residual add whose sum the next node normalises.
    static func residualNormFold(
        at index: Int, of graph: ComputeGraph, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard node.operation == .add, node.inputs.count == 2, node.attributes.rowLength == nil
        else { return nil }
        for operand in node.inputs where graph.constants[operand] != nil { return nil }
        let next = index + 1
        guard next < graph.nodes.count, !spoken[next] else { return nil }
        let norm = graph.nodes[next]
        guard norm.operation == .rmsNorm, norm.inputs.first == node.output.name,
            norm.attributes.epsilon != nil
        else { return nil }
        // Both extents must agree, not just their product — same kernel, same walk order.
        guard norm.output.shape.elementCount == node.output.shape.elementCount,
            norm.output.shape.leadingDimension == node.output.shape.leadingDimension
        else { return nil }
        return Fold(kind: .residualNorm, host: index, absorbed: [next], dropped: [])
    }

    /// A per-row `rmsNorm` whose sole consumer multiplies it by `silu(gate)` — the GatedDeltaNet head-norm + gate
    /// tail (`rmsnorm(o) · gain · silu(z)`). Runs in both decode and prefill, dropping both `delta_norm` and `silu(z)`.
    static func gatedNormFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        guard fusesGatedNorm else { return nil }
        let norm = graph.nodes[index]
        guard norm.operation == .rmsNorm, norm.attributes.epsilon != nil,
            norm.inputs.count == 1 || norm.inputs.count == 2,
            graph.constants[norm.inputs[0]] == nil,
            norm.inputs.count == 1 || graph.constants[norm.inputs[1]] != nil
        else { return nil }
        let normOut = norm.output.name
        guard readers.useCount(of: normOut) == 1, !readers.escaping.contains(normOut),
            let multiplyIndex = readers.readers(of: normOut).first,
            multiplyIndex > index, !spoken[multiplyIndex]
        else { return nil }
        let multiply = graph.nodes[multiplyIndex]
        guard multiply.operation == .multiply, multiply.inputs.count == 2,
            multiply.attributes.rowLength == nil,
            multiply.output.shape.elementCount == norm.output.shape.elementCount,
            let activated = multiply.inputs.first(where: { $0 != normOut }),
            readers.useCount(of: activated) == 1, !readers.escaping.contains(activated),
            let siluIndex = readers.producer(of: activated),
            siluIndex > index, siluIndex < multiplyIndex, !spoken[siluIndex]
        else { return nil }
        let silu = graph.nodes[siluIndex]
        guard silu.operation == .silu, silu.inputs.count == 1,
            silu.output.shape.elementCount == norm.output.shape.elementCount,
            graph.constants[silu.inputs[0]] == nil,
            (readers.producer(of: silu.inputs[0]) ?? -1) < index
        else { return nil }
        return Fold(
            kind: .gatedNorm, host: index, absorbed: [siluIndex, multiplyIndex],
            dropped: [normOut, activated])
    }

    /// A per-row `rmsNorm` whose sole consumer adds it to `other` — Gemma 2/3/4 post-norm residuals
    /// (`x + post_norm(y)`) and PLE combination (`rms_norm(ple.projected, gain) + ple.tok`).
    static func postNormAddFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        guard fusesPostNormAdd else { return nil }
        let norm = graph.nodes[index]
        guard norm.operation == .rmsNorm, norm.attributes.epsilon != nil,
            norm.inputs.count == 1 || norm.inputs.count == 2,
            graph.constants[norm.inputs[0]] == nil,
            norm.inputs.count == 1 || graph.constants[norm.inputs[1]] != nil
        else { return nil }
        let normOut = norm.output.name
        guard readers.useCount(of: normOut) == 1, !readers.escaping.contains(normOut),
            let addIndex = readers.readers(of: normOut).first,
            addIndex > index, !spoken[addIndex]
        else { return nil }
        let add = graph.nodes[addIndex]
        guard add.operation == .add, add.inputs.count == 2,
            add.attributes.rowLength == nil,
            add.output.shape.elementCount == norm.output.shape.elementCount,
            let other = add.inputs.first(where: { $0 != normOut }),
            graph.constants[other] == nil,
            (readers.producer(of: other) ?? -1) < index
        else { return nil }
        return Fold(kind: .postNormAdd, host: index, absorbed: [addIndex], dropped: [normOut])
    }

    /// An activation whose only consumer is a multiply — the gated feed-forward shape.
    static func gateFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard
            node.operation == .silu || node.operation == .gelu || node.operation == .geluTanh
                || node.operation == .sigmoid
        else { return nil }
        guard readers.useCount(of: node.output.name) == 1 else { return nil }
        let next = index + 1
        guard next < graph.nodes.count, !spoken[next] else { return nil }
        let multiply = graph.nodes[next]
        guard multiply.operation == .multiply, multiply.inputs.count == 2,
            multiply.inputs.contains(node.output.name)
        else { return nil }
        // Right operand must be a value, not a constant: the binary kernel reads it from a device buffer.
        let other = multiply.inputs.first { $0 != node.output.name }
        guard let other, graph.constants[other] == nil else { return nil }
        guard multiply.output.shape.elementCount == node.output.shape.elementCount else {
            return nil
        }
        return Fold(
            kind: .gate, host: index, absorbed: [next], dropped: [node.output.name])
    }

    /// A projection whose only consumer adds a residual to it.
    static func residualFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard isProjection(node, of: graph) else { return nil }
        guard readers.useCount(of: node.output.name) == 1 else { return nil }
        let next = index + 1
        guard next < graph.nodes.count, !spoken[next] else { return nil }
        let add = graph.nodes[next]
        guard add.operation == .add, add.inputs.count == 2,
            add.inputs.contains(node.output.name)
        else { return nil }
        // Bias adds are excluded here (constant right operand) — those broadcast via the elementwise path.
        let other = add.inputs.first { $0 != node.output.name }
        guard let other, graph.constants[other] == nil else { return nil }
        // rowLength guard is redundant today but blocks a future broadcasting producer from reaching this GEMV.
        guard add.attributes.rowLength == nil else { return nil }
        guard isOnePosition(node), add.output.shape.elementCount == node.output.shape.elementCount
        else { return nil }
        return Fold(
            kind: .residual, host: index, absorbed: [next], dropped: [node.output.name])
    }

    /// A projection whose only consumer adds its compiled-in bias to it.
    static func biasFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        guard let bias = biasAdd(after: index, of: graph, readers: readers, spoken: spoken)
        else { return nil }
        return Fold(
            kind: .biasedProjection, host: index, absorbed: [bias],
            dropped: [graph.nodes[index].output.name])
    }

    /// The node after `index` that adds a compiled-in bias row to the projection standing there, or `nil`.
    static func biasAdd(
        after index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Int? {
        guard foldsProjectionBias else { return nil }
        let node = graph.nodes[index]
        guard isProjection(node, of: graph), isOnePosition(node) else { return nil }
        guard readers.useCount(of: node.output.name) == 1 else { return nil }
        let next = index + 1
        guard next < graph.nodes.count, !spoken[next] else { return nil }
        let add = graph.nodes[next]
        guard add.operation == .add, add.inputs.count == 2,
            add.inputs.contains(node.output.name)
        else { return nil }
        guard let other = add.inputs.first(where: { $0 != node.output.name }),
            let bias = graph.constants[other]
        else { return nil }
        let width = node.output.shape.elementCount
        // rowLength must equal width too — above one position sum is width·tokens, keeping this to one-position GEMVs.
        guard add.output.shape.elementCount == width, bias.elementCount == width,
            (add.attributes.rowLength ?? width) == width
        else { return nil }
        return next
    }

    /// A projection whose product an activation of an earlier value gates.
    static func gatedProjectionFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard isProjection(node, of: graph), !isOnePosition(node) else { return nil }
        // A two-position or skinny multi-position GEMV has no gated epilogue; the tiled GEMM's is the one this fold targets.
        if let weights = graph.constants[node.inputs[1]],
            MetalKernel.projectsByTwoPositionGEMV(node, weights: weights)
                || MetalKernel.projectsBySkinnyMultiGEMV(node, weights: weights)
        {
            return nil
        }
        guard readers.useCount(of: node.output.name) == 1,
            let multiplyIndex = readers.readers(of: node.output.name).first,
            !spoken[multiplyIndex]
        else { return nil }
        let multiply = graph.nodes[multiplyIndex]
        guard multiply.operation == .multiply, multiply.inputs.count == 2,
            multiply.attributes.rowLength == nil,
            let activatedName = multiply.inputs.first(where: { $0 != node.output.name }),
            readers.useCount(of: activatedName) == 1,
            let activatedIndex = readers.producer(of: activatedName), !spoken[activatedIndex]
        else { return nil }
        let activation = graph.nodes[activatedIndex]
        // silu only: exact bit match with the elementwise kernel's constant-folded form; no checkpoint here uses gelu.
        guard activation.operation == .silu, activation.inputs.count == 1 else { return nil }
        guard let gateIndex = readers.producer(of: activation.inputs[0]), gateIndex < index
        else { return nil }
        guard index < activatedIndex, activatedIndex < multiplyIndex else { return nil }
        // Accumulator, activation, and output row must be the same elements — one epilogue, one geometry.
        guard multiply.output.shape.elementCount == node.output.shape.elementCount,
            activation.output.shape.elementCount == node.output.shape.elementCount,
            multiply.output.shape.leadingDimension == node.output.shape.leadingDimension
        else { return nil }
        return Fold(
            kind: .gatedProjection, host: index, absorbed: [activatedIndex, multiplyIndex],
            dropped: [node.output.name, activatedName])
    }

    /// Single-token decode attention absorbing Q and/or K whole-head `rope` nodes together with
    /// the KV-cache append into one `attention_fused_decode_{f16,f32}` launch.
    static func fusedDecodeAttentionFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard node.operation == .attention, node.inputs.count == 3,
            node.attributes.isBidirectional != true,
            node.attributes.readsSharedCache != true,
            node.attributes.kvCacheIsQuantised != true,
            let headDimension = node.attributes.headDimension,
            headDimension > 0, headDimension % 2 == 0,
            headDimension <= FlashPipelineCache.widestSplitHead,
            let heads = node.attributes.headCount,
            let keyValueHeads = node.attributes.keyValueHeadCount,
            heads > 0, keyValueHeads > 0, heads % keyValueHeads == 0
        else { return nil }
        let queryWidth = heads * headDimension
        let keyWidth = keyValueHeads * headDimension
        // Decode only: exactly one token.
        guard node.output.shape.elementCount == queryWidth else { return nil }

        func matchRope(_ operand: String, expectedWidth: Int) -> (index: Int, pairing: RotaryPairing)? {
            guard readers.useCount(of: operand) == 1, !readers.escaping.contains(operand),
                let prod = readers.producer(of: operand), !spoken[prod], prod < index
            else { return nil }
            let rope = graph.nodes[prod]
            guard rope.operation == .rope, rope.inputs.count == 3,
                rope.attributes.rotaryDimension == nil,
                rope.attributes.headDimension == headDimension,
                let pairing = rope.attributes.pairing,
                rope.output.shape.elementCount == expectedWidth,
                rope.output.shape.leadingDimension == expectedWidth
            else { return nil }
            for inp in rope.inputs {
                if let p = readers.producer(of: inp), p >= index { return nil }
            }
            return (prod, pairing)
        }

        let qMatch = matchRope(node.inputs[0], expectedWidth: queryWidth)
        let kMatch = matchRope(node.inputs[1], expectedWidth: keyWidth)
        if let q = qMatch, let k = kMatch, q.pairing != k.pairing { return nil }

        var absorbed: [Int] = []
        var dropped: [String] = []
        if let q = qMatch {
            absorbed.append(q.index)
            dropped.append(node.inputs[0])
        }
        if let k = kMatch {
            absorbed.append(k.index)
            dropped.append(node.inputs[1])
        }
        guard !absorbed.isEmpty else { return nil }
        absorbed.sort()
        return Fold(
            kind: .fusedDecodeAttention, host: index, absorbed: absorbed, dropped: dropped)
    }

    /// An attention node whose keys are rotated by the node in front of it.
    static func rotatedAppendFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard node.operation == .attention, node.inputs.count == 3 else { return nil }
        let keys = node.inputs[1]
        guard readers.useCount(of: keys) == 1, !readers.escaping.contains(keys),
            let rotation = readers.producer(of: keys), !spoken[rotation], rotation < index
        else { return nil }
        let rope = graph.nodes[rotation]
        guard rope.operation == .rope, rope.inputs.count == 3 else { return nil }
        // The append evaluates a whole-head rotation as it stores; a half-turned head is its own kernel.
        guard rope.attributes.rotaryDimension == nil else { return nil }
        // Keys are addressed [token][head][element] by both rope and append — checked against the attention node's own geometry, since that's what reads these bytes.
        guard let headDimension = rope.attributes.headDimension,
            headDimension == node.attributes.headDimension, headDimension > 0,
            rope.attributes.pairing != nil,
            let heads = node.attributes.headCount,
            let keyValueHeads = node.attributes.keyValueHeadCount,
            heads > 0, keyValueHeads > 0
        else { return nil }
        let queryWidth = heads * headDimension
        guard queryWidth > 0, node.output.shape.elementCount % queryWidth == 0 else { return nil }
        let tokens = node.output.shape.elementCount / queryWidth
        guard rope.output.shape.elementCount == keyValueHeads * headDimension * tokens,
            rope.output.shape.leadingDimension == keyValueHeads * headDimension
        else { return nil }
        for operand in rope.inputs {
            guard let producer = readers.producer(of: operand) else { continue }
            guard producer < index else { return nil }
        }
        return Fold(
            kind: .rotatedAppend, host: index, absorbed: [rotation], dropped: [keys])
    }

    /// A normalisation every one of whose readers is a projection that can evaluate it.
    static func normalisedProjectionFolds(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> [Fold] {
        let node = graph.nodes[index]
        guard node.operation == .rmsNorm, node.attributes.epsilon != nil,
            node.inputs.count == 1 || node.inputs.count == 2
        else { return [] }
        // Activation must be a written value; gain must be a constant — the GEMV reads gain as a compiled-in device row.
        guard graph.constants[node.inputs[0]] == nil else { return [] }
        if node.inputs.count == 2, graph.constants[node.inputs[1]] == nil { return [] }
        // GEMV has no row index — it normalises the whole activation it's handed, so this needs one position.
        guard isOnePosition(node) else { return [] }
        let name = node.output.name
        let consumers = readers.readers(of: name)
        // Must have a reader and must not escape — this value stops being written at all once folded.
        guard !consumers.isEmpty, !readers.escaping.contains(name) else { return [] }

        var folds: [Fold] = []
        for consumer in consumers {
            guard consumer > index, !spoken[consumer] else { return [] }
            let projection = graph.nodes[consumer]
            guard isProjection(projection, of: graph), isOnePosition(projection),
                projection.inputs[0] == name
            else { return [] }
            guard let weights = graph.constants[projection.inputs[1]],
                let gemv = MetalGraphBuilder.gemvKernel(for: weights.quantisation),
                gemv.normalising != nil,
                gemv.normalisingFoldPays(rows: weights.shape.dimensions.dropFirst().reduce(1, *))
            else { return [] }
            guard residualFold(at: consumer, of: graph, readers: readers, spoken: spoken) == nil
            else { return [] }
            if let swiGLU = normalisedSwiGLUFold(
                normalisation: index, consumer: consumer, consumers: consumers,
                of: graph, readers: readers, spoken: spoken)
            {
                folds.append(swiGLU)
            } else if let bias = biasAdd(after: consumer, of: graph, readers: readers, spoken: spoken) {
                folds.append(
                    Fold(
                        kind: .normalisedBiasedProjection, host: consumer,
                        absorbed: [index, bias],
                        dropped: [name, projection.output.name], replicated: [index]))
            } else {
                folds.append(
                    Fold(
                        kind: .normalisedProjection, host: consumer, absorbed: [index],
                        dropped: [name], replicated: [index]))
            }
        }
        // A gate a SwiGLU fold absorbs is computed by that fold's launch, so it hosts nothing of its own.
        let swallowed = Set(folds.filter { $0.kind == .swiGLUProjection }.flatMap(\.absorbed))
        return folds.filter { !swallowed.contains($0.host) }
    }

    /// Whether `node` is a linear projection against compiled-in weights.
    static func isProjection(_ node: GraphNode, of graph: ComputeGraph) -> Bool {
        node.operation == .matmul && node.inputs.count == 2
            && graph.constants[node.inputs[1]] != nil
    }

    /// Whether `node` writes exactly one position.
    static func isOnePosition(_ node: GraphNode) -> Bool {
        node.output.shape.elementCount == node.output.shape.leadingDimension
    }
}
