import BasaltCore
import Metal

/// The nodes of a gated delta-net block and of a gated, partially rotated attention block: which kernel each
/// becomes, with what parameters, and which of the cache's state it declares itself to write.
///
/// A recurrent node declares `.recurrentConvolution` or `.recurrentDelta` in `writes`, as the attention node
/// declares the cache planes, so the schedule orders two blocks' use of one state buffer exactly as it orders their
/// use of any other.
extension MetalGraphBuilder {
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
        return (geometry, slot)
    }

    /// Records that `slot` is rewritten and how many positions each submission folds in, and refuses a second node that disagrees about either the shape or the width of the chunk.
    private mutating func requireRecurrentState(
        for node: GraphNode, geometry: LinearAttentionGeometry, slot: Int, tokens: Int
    ) throws(EngineError) {
        guard let existing = recurrent else {
            recurrent = MetalRecurrentRequirement(
                layerCount: slot + 1, geometry: geometry, tokenCount: tokens)
            return
        }
        guard existing.geometry == geometry, existing.tokenCount == tokens else {
            throw refusal(
                "\(node.operation.rawValue) \(node.output.name) disagrees with an earlier block of "
                    + "this region about the recurrent state's shape or the chunk it consumes; one "
                    + "cache cannot serve both")
        }
        recurrent = MetalRecurrentRequirement(
            layerCount: Swift.max(existing.layerCount, slot + 1), geometry: geometry,
            tokenCount: tokens)
    }

    private func checkCount(
        _ name: String, is expected: Int, of node: GraphNode
    ) throws(EngineError) {
        let actual = try elementCount(of: name)
        guard actual == expected else {
            throw EngineError.shapeMismatch(expected: [expected], actual: [actual])
        }
        _ = node
    }

    mutating func emitConvolution(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 2 else {
            throw refusal("convolution \(node.output.name) takes the channels and their taps")
        }
        let (geometry, slot) = try recurrence(of: node)
        let channels = geometry.convolutionChannels
        let width = geometry.convolutionWidth
        let tokens = node.output.shape.elementCount / channels
        guard tokens > 0, node.output.shape.elementCount == tokens * channels else {
            throw EngineError.shapeMismatch(
                expected: [channels], actual: [node.output.shape.leadingDimension])
        }
        try checkCount(node.inputs[0], is: tokens * channels, of: node)
        guard let taps = constants[node.inputs[1]], taps.elementCount == channels * width else {
            throw refusal(
                "convolution \(node.output.name): the taps must be a constant of "
                    + "\(channels) channels by \(width) taps")
        }
        try requireRecurrentState(for: node, geometry: geometry, slot: slot, tokens: tokens)
        let input = try binding(of: node.inputs[0]).at(0)
        let weights = MetalGraphStep.Binding(.buffer(try materialise(taps)), at: 1)
        let output = try activation(node.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.convolution),
                bindings: [
                    input, weights, MetalGraphStep.Binding(.recurrentConvolution, at: 2),
                    MetalGraphStep.Binding(.buffer(output), at: 3)
                ],
                payload: .convolution(
                    ConvolutionParams(
                        channels: UInt32(channels), tokens: UInt32(tokens), width: UInt32(width),
                        stateOffset: UInt32(slot * geometry.convolutionStateCount))),
                payloadIndex: 4,
                threadgroups: MTLSize(
                    width: channels.dividedRoundingUp(by: Self.threadsPerThreadgroup), height: 1,
                    depth: 1),
                writes: [.buffer(output), .recurrentConvolution]))
    }

    mutating func emitL2Norm(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 1 else {
            throw refusal("l2Norm \(node.output.name) takes one operand")
        }
        let (geometry, _) = try recurrence(of: node)
        guard let epsilon = node.attributes.epsilon, let queryScale = node.attributes.scale else {
            throw refusal(
                "l2Norm \(node.output.name) needs its epsilon and the query's scale; neither is "
                    + "ever defaulted")
        }
        let channels = geometry.convolutionChannels
        let width = 2 * geometry.keyWidth
        let tokens = node.output.shape.elementCount / width
        guard tokens > 0, node.output.shape.elementCount == tokens * width else {
            throw EngineError.shapeMismatch(
                expected: [width], actual: [node.output.shape.leadingDimension])
        }
        try checkCount(node.inputs[0], is: tokens * channels, of: node)
        let heads = 2 * geometry.keyHeadCount
        let input = try binding(of: node.inputs[0]).at(0)
        let output = try activation(node.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.l2Norm),
                bindings: [input, MetalGraphStep.Binding(.buffer(output), at: 1)],
                payload: .l2Norm(
                    L2NormParams(
                        headDimension: UInt32(geometry.keyHeadDimension), headCount: UInt32(heads),
                        keyHeadCount: UInt32(geometry.keyHeadCount), tokens: UInt32(tokens),
                        inputStride: UInt32(channels), outputStride: UInt32(width),
                        epsilon: epsilon, queryScale: queryScale)),
                payloadIndex: 2,
                threadgroups: MTLSize(
                    width: (tokens * heads).dividedRoundingUp(by: Self.simdgroupsPerThreadgroup),
                    height: 1, depth: 1),
                writes: [.buffer(output)]))
    }

    mutating func emitDeltaRule(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 6 else {
            throw refusal(
                "deltaRule \(node.output.name) takes the normalised queries and keys, the "
                    + "convolved channels, the write strength, the decay input, and the two "
                    + "per-head constants")
        }
        let (geometry, slot) = try recurrence(of: node)
        let valueWidth = geometry.valueWidth
        let heads = geometry.valueHeadCount
        let tokens = node.output.shape.elementCount / valueWidth
        guard tokens > 0, node.output.shape.elementCount == tokens * valueWidth else {
            throw EngineError.shapeMismatch(
                expected: [valueWidth], actual: [node.output.shape.leadingDimension])
        }
        try checkCount(node.inputs[0], is: tokens * 2 * geometry.keyWidth, of: node)
        try checkCount(node.inputs[1], is: tokens * geometry.convolutionChannels, of: node)
        try checkCount(node.inputs[2], is: tokens * heads, of: node)
        try checkCount(node.inputs[3], is: tokens * heads, of: node)
        guard let bias = constants[node.inputs[4]], bias.elementCount == heads,
            let rate = constants[node.inputs[5]], rate.elementCount == heads
        else {
            throw refusal(
                "deltaRule \(node.output.name): the time-step bias and the decay rate must be "
                    + "constants of one value per head")
        }
        try requireRecurrentState(for: node, geometry: geometry, slot: slot, tokens: tokens)
        let bindings = [
            try binding(of: node.inputs[0]).at(0), try binding(of: node.inputs[1]).at(1),
            try binding(of: node.inputs[2]).at(2), try binding(of: node.inputs[3]).at(3),
            MetalGraphStep.Binding(.buffer(try materialise(bias)), at: 4),
            MetalGraphStep.Binding(.buffer(try materialise(rate)), at: 5),
            MetalGraphStep.Binding(.recurrentDelta, at: 6)
        ]
        let output = try activation(node.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.deltaRule),
                bindings: bindings + [MetalGraphStep.Binding(.buffer(output), at: 7)],
                payload: .delta(
                    DeltaParams(
                        keyHeadCount: UInt32(geometry.keyHeadCount), valueHeadCount: UInt32(heads),
                        keyHeadDimension: UInt32(geometry.keyHeadDimension),
                        valueHeadDimension: UInt32(geometry.valueHeadDimension),
                        tokens: UInt32(tokens),
                        grouped: geometry.valueHeadOrder == .grouped ? 1 : 0,
                        stateOffset: UInt32(slot * geometry.deltaStateCount),
                        valueStride: UInt32(geometry.convolutionChannels))),
                payloadIndex: 8,
                threadgroups: MTLSize(
                    width: geometry.valueHeadDimension.dividedRoundingUp(
                        by: Self.simdgroupsPerThreadgroup),
                    height: heads, depth: 1),
                writes: [.buffer(output), .recurrentDelta]))
    }

    mutating func emitQuerySplit(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 1 else {
            throw refusal("querySplit \(node.output.name) takes one operand")
        }
        guard let headDimension = node.attributes.headDimension, headDimension > 0,
            let heads = node.attributes.headCount, heads > 0,
            let part = node.attributes.part, part == 0 || part == 1
        else {
            throw refusal(
                "querySplit \(node.output.name) needs the head count and width, and which half "
                    + "(0 or 1) it takes")
        }
        let count = node.output.shape.elementCount
        let width = heads * headDimension
        guard count % width == 0 else {
            throw refusal(
                "querySplit \(node.output.name): \(count) elements is not whole "
                    + "\(width)-wide rows")
        }
        let tokens = count / width
        try checkCount(node.inputs[0], is: 2 * count, of: node)
        let input = try binding(of: node.inputs[0]).at(0)
        let output = try activation(node.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.querySplit),
                bindings: [input, MetalGraphStep.Binding(.buffer(output), at: 1)],
                payload: .split(
                    SplitParams(
                        headDimension: UInt32(headDimension), headCount: UInt32(heads),
                        tokens: UInt32(tokens), part: UInt32(part))),
                payloadIndex: 2,
                threadgroups: MTLSize(
                    width: count.dividedRoundingUp(by: Self.threadsPerThreadgroup), height: 1,
                    depth: 1),
                writes: [.buffer(output)]))
    }

    /// The rotation of the first `rotaryDimension` elements of every head; the rest of the head is copied through.
    mutating func emitPartialRope(
        _ node: GraphNode, headDimension: Int, rotaryDimension: Int, heads: Int, tokens: Int
    ) throws(EngineError) {
        guard rotaryDimension > 0, rotaryDimension < headDimension, rotaryDimension % 2 == 0,
            node.attributes.pairing == .halved
        else {
            throw refusal(
                "rope \(node.output.name): a partial rotation of \(rotaryDimension) of "
                    + "\(headDimension) elements must be an even width, under the head's, and "
                    + "halved-pairing; an interleaved partial rotation is not implemented")
        }
        let bindings = [
            try binding(of: node.inputs[0]).at(0), try binding(of: node.inputs[1]).at(1),
            try binding(of: node.inputs[2]).at(2)
        ]
        let output = try activation(node.output)
        let count = tokens * heads * headDimension
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.partialRope),
                bindings: bindings + [MetalGraphStep.Binding(.buffer(output), at: 3)],
                payload: .partialRope(
                    PartialRopeParams(
                        headDimension: UInt32(headDimension),
                        rotaryDimension: UInt32(rotaryDimension), headCount: UInt32(heads),
                        tokenCount: UInt32(tokens))),
                payloadIndex: 4,
                threadgroups: MTLSize(
                    width: count.dividedRoundingUp(by: Self.threadsPerThreadgroup), height: 1,
                    depth: 1),
                writes: [.buffer(output)]))
    }
}
