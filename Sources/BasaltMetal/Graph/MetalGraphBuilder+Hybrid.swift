import BasaltCore
import Metal

/// The nodes of a gated delta-net block and of a gated attention block: which kernel each becomes, with what
/// parameters, and which of the cache's state it declares itself to write.
///
/// A recurrent node declares `.recurrentConvolution` or `.recurrentDelta` in `writes`, as the attention node
/// declares the cache planes, so the schedule orders two blocks' use of one state buffer exactly as it orders their
/// use of any other.
extension MetalGraphBuilder {
    /// One launch: `bindings` at indices 0 upward, then the node's output at the next, its payload after that.
    /// `state` is the recurrent buffer the kernel rewrites, listed among its writes.
    /// `saving`: where a recurrent kernel writes the state after the chunk's first token, and the argument index it binds
    /// it at; the state's own plane when nothing is saved, since an argument a kernel declares must be bound.
    private mutating func append(
        _ kernel: MetalKernel, reading bindings: [MetalGraphStep.Binding], writing node: GraphNode,
        state: MetalGraphStep.Source? = nil, payload: MetalGraphStep.Payload, over grid: MTLSize,
        saving: (source: MetalGraphStep.Source, index: Int)? = nil
    ) throws(EngineError) {
        let output = try activation(node.output)
        var all = bindings + [MetalGraphStep.Binding(.buffer(output), at: bindings.count)]
        var writes: [MetalGraphStep.Source] = [.buffer(output)] + (state.map { [$0] } ?? [])
        if let saving {
            all.append(MetalGraphStep.Binding(saving.source, at: saving.index))
            if saving.source != state { writes.append(saving.source) }
        }
        steps.append(
            MetalGraphStep(
                kernel: .fixed(kernel), bindings: all, payload: payload,
                payloadIndex: bindings.count + 1, threadgroups: grid, writes: writes))
    }

    /// Whether the recurrent kernels (`conv1d_silu`, `delta_rule`) write the state after token 0 into the
    /// checkpoint plane inside the verify pass itself (`saveAfter == 0`). When enabled on `2..8`-token
    /// speculative verification prefills, a 0-accepted rejection restores the post-token-0 state directly
    /// with ZERO replay pass!
    private mutating func savesFirstToken(of tokens: Int) -> Bool {
        guard tokens >= 2 else { return false }
        if MetalKernel.savesStateAfterFirstToken {
            savesCheckpoint = true
            return true
        }
        // Automatically enable zero-replay post-token-0 checkpointing for skinny speculative verify
        // batches (`tokens <= skinnyMultiMaxBatch`) when the graph contains recurrent nodes!
        if tokens <= MetalKernel.skinnyMultiMaxBatch {
            savesCheckpoint = true
            return true
        }
        return false
    }

    /// A node's linear-attention geometry and the block it belongs to, refused by name when either is missing.
    private func recurrence(
        of node: GraphNode
    ) throws(EngineError) -> (geometry: LinearAttentionGeometry, slot: Int) {
        guard let geometry = node.attributes.linearGeometry, let slot = node.attributes.recurrentSlot,
            slot >= 0
        else {
            throw refusal(
                "\(node.operation.rawValue) \(node.output.name) names no linear-attention geometry "
                    + "or no recurrent slot; without them the state it rewrites cannot be addressed")
        }
        // A graph can arrive here without passing through the lowering that knows the kernels' limits.
        if let (feature, detail) = RecurrentKernelLimits.refusal(of: geometry) {
            throw refusal("\(node.operation.rawValue) \(node.output.name): \(feature); \(detail)")
        }
        return (geometry, slot)
    }

    /// Records that `slot` is rewritten and how many positions each submission folds in, and refuses a second node that disagrees about either the shape or the width of the chunk.
    private mutating func requireRecurrentState(
        for node: GraphNode, geometry: LinearAttentionGeometry, slot: Int, tokens: Int
    ) throws(EngineError) {
        let existing = recurrent
        guard existing == nil || (existing?.geometry == geometry && existing?.tokenCount == tokens)
        else {
            throw refusal(
                "\(node.operation.rawValue) \(node.output.name) disagrees with an earlier block of "
                    + "this region about the recurrent state's shape or the chunk it consumes; one "
                    + "cache cannot serve both")
        }
        recurrent = MetalRecurrentRequirement(
            layerCount: Swift.max(existing?.layerCount ?? 0, slot + 1), geometry: geometry,
            tokenCount: tokens)
    }

    /// Whole rows of `width` the node writes, refused when it writes a fraction of one, and the operands'
    /// element counts, refused when they are not `rows` of the stated widths.
    private func rows(
        of node: GraphNode, width: Int, operands: [(index: Int, width: Int)] = []
    ) throws(EngineError) -> Int {
        let count = node.output.shape.elementCount
        guard width > 0, count > 0, count % width == 0 else {
            throw EngineError.shapeMismatch(
                expected: [width], actual: [node.output.shape.leadingDimension])
        }
        for (index, operandWidth) in operands {
            let actual = try elementCount(of: node.inputs[index])
            guard actual == count / width * operandWidth else {
                throw EngineError.shapeMismatch(
                    expected: [count / width * operandWidth], actual: [actual])
            }
        }
        return count / width
    }

    /// A one-dimensional grid of `count` items at `perGroup` to a threadgroup.
    private func grid(_ count: Int, per perGroup: Int) -> MTLSize {
        MTLSize(width: count.dividedRoundingUp(by: perGroup), height: 1, depth: 1)
    }

    mutating func emitConvolution(_ node: GraphNode) throws(EngineError) {
        let (geometry, slot) = try recurrence(of: node)
        let (channels, width) = (geometry.convolutionChannels, geometry.convolutionWidth)
        guard node.inputs.count == 2, let taps = constants[node.inputs[1]],
            taps.elementCount == channels * width
        else {
            throw refusal(
                "convolution \(node.output.name) takes the channels and, as a constant, "
                    + "\(channels) channels of \(width) taps")
        }
        let tokens = try rows(of: node, width: channels, operands: [(0, channels)])
        if batchSequences > 1 {
            try emitBatchedConvolution(node, geometry: geometry, slot: slot, taps: taps, tokens: tokens)
            return
        }
        try requireRecurrentState(for: node, geometry: geometry, slot: slot, tokens: tokens)
        let saving = savesFirstToken(of: tokens)
        try append(
            .convolution,
            reading: [
                try binding(of: node.inputs[0]).at(0),
                MetalGraphStep.Binding(.buffer(try materialise(taps)), at: 1),
                MetalGraphStep.Binding(.recurrentConvolution, at: 2)
            ],
            writing: node, state: .recurrentConvolution,
            payload: .convolution(
                ConvolutionParams(
                    channels: UInt32(channels), tokens: UInt32(tokens), width: UInt32(width),
                    stateOffset: UInt32(slot * geometry.convolutionStateCount),
                    saveAfter: saving ? 0 : ConvolutionParams.none)),
            over: grid(channels, per: Self.threadsPerThreadgroup),
            saving: (saving ? .checkpointConvolution : .recurrentConvolution, 5))
    }

    mutating func emitL2Norm(_ node: GraphNode) throws(EngineError) {
        let (geometry, _) = try recurrence(of: node)
        guard node.inputs.count == 1, let epsilon = node.attributes.epsilon,
            let queryScale = node.attributes.scale
        else {
            throw refusal(
                "l2Norm \(node.output.name) takes one operand and needs its epsilon and the "
                    + "query's scale; neither is ever defaulted")
        }
        let (channels, width) = (geometry.convolutionChannels, 2 * geometry.keyWidth)
        let tokens = try rows(of: node, width: width, operands: [(0, channels)])
        let heads = 2 * geometry.keyHeadCount
        try append(
            .l2Norm, reading: [try binding(of: node.inputs[0]).at(0)], writing: node,
            payload: .l2Norm(
                L2NormParams(
                    headDimension: UInt32(geometry.keyHeadDimension), headCount: UInt32(heads),
                    keyHeadCount: UInt32(geometry.keyHeadCount), tokens: UInt32(tokens),
                    inputStride: UInt32(channels), outputStride: UInt32(width), epsilon: epsilon,
                    queryScale: queryScale)),
            over: grid(tokens * heads, per: Self.simdgroupsPerThreadgroup))
    }

    mutating func emitDeltaRule(_ node: GraphNode) throws(EngineError) {
        let (geometry, slot) = try recurrence(of: node)
        let heads = geometry.valueHeadCount
        guard node.inputs.count == 6, let bias = constants[node.inputs[4]], bias.elementCount == heads,
            let rate = constants[node.inputs[5]], rate.elementCount == heads
        else {
            throw refusal(
                "deltaRule \(node.output.name) takes the normalised queries and keys, the "
                    + "convolved channels, the write strength, the decay input, and, as constants, "
                    + "the time-step bias and the decay rate of one value per head")
        }
        let tokens = try rows(
            of: node, width: geometry.valueWidth,
            operands: [
                (0, 2 * geometry.keyWidth), (1, geometry.convolutionChannels), (2, heads),
                (3, heads)
            ])
        if batchSequences > 1 {
            try emitBatchedDeltaRule(node, geometry: geometry, slot: slot, bias: bias, rate: rate, tokens: tokens)
            return
        }
        try requireRecurrentState(for: node, geometry: geometry, slot: slot, tokens: tokens)
        var bindings = try (0 ..< 4)
            .map { (index) throws(EngineError) in
                try binding(of: node.inputs[index]).at(index)
            }
        bindings += [
            MetalGraphStep.Binding(.buffer(try materialise(bias)), at: 4),
            MetalGraphStep.Binding(.buffer(try materialise(rate)), at: 5),
            MetalGraphStep.Binding(.recurrentDelta, at: 6)
        ]
        let saving = savesFirstToken(of: tokens)
        let useChunked =
            !saving && tokens >= MetalKernel.chunkedDeltaMinimumTokens
            && geometry.keyHeadDimension % 8 == 0
            && geometry.keyHeadDimension <= RecurrentKernelLimits.maximumKeyHeadDimension
        let rowsPerGroup =
            useChunked ? DeltaParams.chunkedRowsPerThreadgroup : DeltaParams.rowsPerThreadgroup
        try append(
            useChunked ? .deltaRuleChunked : .deltaRule, reading: bindings, writing: node,
            state: .recurrentDelta,
            payload: .delta(
                DeltaParams(
                    geometry: geometry, slot: slot, tokens: tokens,
                    saveAfter: saving ? 0 : ConvolutionParams.none)),
            over: MTLSize(
                width: geometry.valueHeadDimension.dividedRoundingUp(by: rowsPerGroup),
                height: heads, depth: 1),
            saving: (saving ? .checkpointDelta : .recurrentDelta, 9))
    }

    mutating func emitQuerySplit(_ node: GraphNode) throws(EngineError) {
        let strideParts = node.attributes.rowLength ?? 2
        guard node.inputs.count == 1, let headDimension = node.attributes.headDimension,
            headDimension > 0, let heads = node.attributes.headCount, heads > 0,
            let part = node.attributes.part, strideParts >= 2, part >= 0, part < strideParts
        else {
            throw refusal(
                "querySplit \(node.output.name) takes one operand and needs the head count, "
                    + "width, stride parts, and part index")
        }
        let tokens = try rows(of: node, width: heads * headDimension)
        try checkWholeProjection(of: node, tokens: tokens, width: strideParts * heads * headDimension)
        try append(
            .querySplit, reading: [try binding(of: node.inputs[0]).at(0)], writing: node,
            payload: .split(
                SplitParams(
                    headDimension: UInt32(headDimension), headCount: UInt32(heads),
                    tokens: UInt32(tokens), part: UInt32(part),
                    strideParts: UInt32(strideParts))),
            over: grid(node.output.shape.elementCount, per: Self.threadsPerThreadgroup))
    }

    private func checkWholeProjection(
        of node: GraphNode, tokens: Int, width: Int
    ) throws(EngineError) {
        let actual = try elementCount(of: node.inputs[0])
        guard actual == tokens * width else {
            throw EngineError.shapeMismatch(expected: [tokens * width], actual: [actual])
        }
    }

    private mutating func emitBatchedConvolution(
        _ node: GraphNode, geometry: LinearAttentionGeometry, slot: Int, taps: TensorView, tokens: Int
    ) throws(EngineError) {
        guard tokens == batchSequences else {
            throw EngineError.shapeMismatch(expected: [batchSequences], actual: [tokens])
        }
        try requireRecurrentState(for: node, geometry: geometry, slot: slot, tokens: 1)
        let channels = geometry.convolutionChannels
        let width = geometry.convolutionWidth
        let inputBase = try binding(of: node.inputs[0])
        let tapBuf = try materialise(taps)
        let output = try activation(node.output)
        let rowBytes = channels * TensorDataType.float32.byteWidth
        for seq in 0 ..< batchSequences {
            steps.append(
                MetalGraphStep(
                    kernel: .fixed(.convolution),
                    bindings: [
                        inputBase.at(0, offset: seq * rowBytes),
                        MetalGraphStep.Binding(.buffer(tapBuf), at: 1),
                        MetalGraphStep.Binding(.recurrentConvolution, at: 2),
                        MetalGraphStep.Binding(.buffer(output), at: 3, offset: seq * rowBytes),
                        MetalGraphStep.Binding(.recurrentConvolution, at: 5)
                    ],
                    payload: .convolution(
                        ConvolutionParams(
                            channels: UInt32(channels), tokens: 1, width: UInt32(width),
                            stateOffset: UInt32(slot * geometry.convolutionStateCount),
                            saveAfter: ConvolutionParams.none)),
                    payloadIndex: 4,
                    threadgroups: grid(channels, per: Self.threadsPerThreadgroup),
                    writes: [.buffer(output), .recurrentConvolution],
                    sequenceIndex: seq, slice: seq))
        }
    }

    private mutating func emitBatchedDeltaRule(
        _ node: GraphNode, geometry: LinearAttentionGeometry, slot: Int, bias: TensorView, rate: TensorView, tokens: Int
    ) throws(EngineError) {
        guard tokens == batchSequences else {
            throw EngineError.shapeMismatch(expected: [batchSequences], actual: [tokens])
        }
        try requireRecurrentState(for: node, geometry: geometry, slot: slot, tokens: 1)
        let floatBytes = TensorDataType.float32.byteWidth
        let heads = geometry.valueHeadCount
        let qkBase = try binding(of: node.inputs[0])
        let convBase = try binding(of: node.inputs[1])
        let betaBase = try binding(of: node.inputs[2])
        let alphaBase = try binding(of: node.inputs[3])
        let biasBuf = try materialise(bias)
        let rateBuf = try materialise(rate)
        let output = try activation(node.output)
        let qkRow = 2 * geometry.keyWidth * floatBytes
        let convRow = geometry.convolutionChannels * floatBytes
        let headRow = heads * floatBytes
        let valRow = geometry.valueWidth * floatBytes
        for seq in 0 ..< batchSequences {
            steps.append(
                MetalGraphStep(
                    kernel: .fixed(.deltaRule),
                    bindings: [
                        qkBase.at(0, offset: seq * qkRow),
                        convBase.at(1, offset: seq * convRow),
                        betaBase.at(2, offset: seq * headRow),
                        alphaBase.at(3, offset: seq * headRow),
                        MetalGraphStep.Binding(.buffer(biasBuf), at: 4),
                        MetalGraphStep.Binding(.buffer(rateBuf), at: 5),
                        MetalGraphStep.Binding(.recurrentDelta, at: 6),
                        MetalGraphStep.Binding(.buffer(output), at: 7, offset: seq * valRow),
                        MetalGraphStep.Binding(.recurrentDelta, at: 9)
                    ],
                    payload: .delta(
                        DeltaParams(
                            geometry: geometry, slot: slot, tokens: 1,
                            saveAfter: ConvolutionParams.none)),
                    payloadIndex: 8,
                    threadgroups: MTLSize(
                        width: geometry.valueHeadDimension.dividedRoundingUp(
                            by: DeltaParams.rowsPerThreadgroup),
                        height: heads, depth: 1),
                    writes: [.buffer(output), .recurrentDelta],
                    sequenceIndex: seq, slice: seq))
        }
    }
}
