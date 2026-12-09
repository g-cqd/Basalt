import BasaltCore
import Foundation
import Metal

/// Exactly which kernel each ``GraphOperation`` becomes, and with what parameters.
extension MetalGraphBuilder {
    /// Threadgroup width every fused kernel runs at, and the simdgroup count the attention kernel carves its scratch by.
    static let threadsPerThreadgroup = 256
    static let simdgroupsPerThreadgroup = 8

    mutating func emit(
        _ node: GraphNode, fold: MetalGraphFusion.Fold.Kind? = nil,
        absorbing absorbed: [GraphNode] = []
    ) throws(EngineError) {
        switch node.operation {
            case .matmul where fold == .swiGLUProjection:
                try emitSwiGLUProjection(node, absorbing: absorbed)
            case .matmul:
                let epilogue = try projectionEpilogue(fold, absorbed, of: node)
                try emitMatmul(
                    node, residual: epilogue.addend,
                    gatedBy: fold == .gatedProjection ? absorbed : [],
                    normalisedBy: epilogue.normalisation)
            case .rmsNorm:
                if fold == .gatedNorm {
                    try emitGatedNorm(node, absorbing: absorbed)
                } else if fold == .postNormAdd {
                    try emitPostNormAdd(node, absorbing: absorbed)
                } else {
                    try emitNorm(node)
                }
            case .rope: try emitRope(node)
            case .attention:
                try emitAttention(
                    node, fold: fold, absorbed: absorbed)
            case .add:
                if fold == .residualNorm, let norm = absorbed.first {
                    try emitResidualNorm(node, normalisedBy: norm)
                } else {
                    try emitElementwise(node, .add, operands: 2)
                }
            case .multiply: try emitElementwise(node, .multiply, operands: 2)
            case .subtract: try emitElementwise(node, .subtract, operands: 2)
            case .convolution: try emitConvolution(node)
            case .l2Norm: try emitL2Norm(node)
            case .deltaRule: try emitDeltaRule(node)
            case .querySplit: try emitQuerySplit(node)
            case .moeRouter, .moeGatherMatmul, .moeCombine: try emitMoE(node)
            case .sigmoid:
                try emitActivation(node, .sigmoid, gated: fold == .gate ? absorbed.first : nil)
            case .silu: try emitActivation(node, .silu, gated: fold == .gate ? absorbed.first : nil)
            case .gelu: try emitActivation(node, .gelu, gated: fold == .gate ? absorbed.first : nil)
            case .geluTanh:
                try emitActivation(node, .geluTanh, gated: fold == .gate ? absorbed.first : nil)
            case .identity: try emitElementwise(node, .identity, operands: 1)
            case .softmax, .layerNorm, .reduceMean, .exponential, .absolute, .relu, .tanh:
                throw refusal(
                    "\(node.operation.rawValue) \(node.output.name): this backend ships no kernel for "
                        + "it, and claiming one it does not have would make the planner hand over a "
                        + "region it then has to refuse")
        }
    }

    /// Which of a projection's absorbed nodes is its normalisation and which is the addend; a kind/node-list mismatch here is silently wrong output, not a crash.
    private func projectionEpilogue(
        _ kind: MetalGraphFusion.Fold.Kind?, _ absorbed: [GraphNode], of node: GraphNode
    ) throws(EngineError) -> (normalisation: GraphNode?, addend: GraphNode?) {
        func expect(_ count: Int) throws(EngineError) {
            guard absorbed.count == count else {
                throw refusal(
                    "matmul \(node.output.name) was planned as "
                        + "\(kind?.rawValue ?? "an unfolded projection") over \(absorbed.count) "
                        + "absorbed node(s), which that fold is \(count) of. The plan and the "
                        + "emitter disagree")
            }
        }
        switch kind {
            case .residual, .biasedProjection:
                try expect(1)
                return (nil, absorbed[0])
            case .normalisedProjection:
                try expect(1)
                return (absorbed[0], nil)
            case .normalisedBiasedProjection:
                // Absorption is ascending graph order — normalisation then bias, never swapped — so a mismatch here is silently wrong, not a crash.
                try expect(2)
                return (absorbed[0], absorbed[1])
            default:
                return (nil, nil)
        }
    }

    private mutating func emitNorm(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 1 || node.inputs.count == 2 else {
            throw refusal("rmsNorm \(node.output.name) takes an activation and an optional gain")
        }
        guard let epsilon = node.attributes.epsilon else {
            throw refusal(
                "rmsNorm \(node.output.name) has no epsilon. 1e-5 and 1e-6 give visibly different "
                    + "logits, so it is never defaulted")
        }
        let rowLength = node.output.shape.leadingDimension
        guard rowLength > 0 else {
            throw EngineError.invalidShape(dimensions: node.output.shape.dimensions)
        }
        let rowCount = node.output.shape.elementCount / rowLength
        let source = try binding(of: node.inputs[0]).at(0)
        var gain = source.at(1)
        var hasGain: UInt32 = 0
        if node.inputs.count == 2 {
            guard let view = constants[node.inputs[1]] else {
                throw refusal("rmsNorm \(node.output.name): the gain must be a constant")
            }
            guard view.elementCount == rowLength else {
                throw EngineError.shapeMismatch(
                    expected: [rowLength], actual: [view.elementCount])
            }
            gain = MetalGraphStep.Binding(.buffer(try materialise(view)), at: 1)
            hasGain = 1
        }
        let narrow = narrowing.isNarrow(node.output.name)
        let output = try activation(node.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(narrow ? .rmsNormHalf : .rmsNorm),
                bindings: [source, gain, MetalGraphStep.Binding(.buffer(output), at: 2)],
                payload: .norm(
                    NormParams(
                        rowLength: UInt32(rowLength), rowCount: UInt32(rowCount),
                        hasGain: hasGain, epsilon: epsilon)),
                payloadIndex: 3,
                threadgroups: MTLSize(width: rowCount, height: 1, depth: 1),
                writes: [.buffer(output)]))
    }

    /// One launch computing `silu(gate) · rms_norm(x)` for a ``MetalGraphFusion/Fold/Kind/gatedNorm`` fold.
    private mutating func emitGatedNorm(
        _ node: GraphNode, absorbing absorbed: [GraphNode]
    ) throws(EngineError) {
        guard absorbed.count == 2, absorbed[0].operation == .silu, absorbed[1].operation == .multiply,
            let epsilon = node.attributes.epsilon
        else {
            throw refusal(
                "rmsNorm \(node.output.name) was planned as a gatedNorm over \(absorbed.map(\.operation.rawValue))")
        }
        let rowLength = node.output.shape.leadingDimension
        guard rowLength > 0 else {
            throw EngineError.invalidShape(dimensions: node.output.shape.dimensions)
        }
        let rowCount = node.output.shape.elementCount / rowLength
        let source = try binding(of: node.inputs[0]).at(0)
        var gain = source.at(1)
        var hasGain: UInt32 = 0
        if node.inputs.count == 2 {
            guard let view = constants[node.inputs[1]], view.elementCount == rowLength else {
                throw refusal("rmsNorm \(node.output.name): gatedNorm gain must be a constant matching rowLength")
            }
            gain = MetalGraphStep.Binding(.buffer(try materialise(view)), at: 1)
            hasGain = 1
        }
        let gate = try binding(of: absorbed[0].inputs[0]).at(4)
        let narrow = narrowing.isNarrow(absorbed[1].output.name)
        let destination = try activation(absorbed[1].output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(narrow ? .rmsNormSiluGatedHalf : .rmsNormSiluGated),
                bindings: [source, gain, MetalGraphStep.Binding(.buffer(destination), at: 2), gate],
                payload: .norm(
                    NormParams(
                        rowLength: UInt32(rowLength), rowCount: UInt32(rowCount),
                        hasGain: hasGain, epsilon: epsilon)),
                payloadIndex: 3,
                threadgroups: MTLSize(width: rowCount, height: 1, depth: 1),
                writes: [.buffer(destination)]))
    }

    /// One launch computing `rms_norm(x, gain) + other` for a ``MetalGraphFusion/Fold/Kind/postNormAdd`` fold.
    private mutating func emitPostNormAdd(
        _ node: GraphNode, absorbing absorbed: [GraphNode]
    ) throws(EngineError) {
        guard absorbed.count == 1, absorbed[0].operation == .add,
            let epsilon = node.attributes.epsilon,
            let otherName = absorbed[0].inputs.first(where: { $0 != node.output.name })
        else {
            throw refusal(
                "rmsNorm \(node.output.name) was planned as a postNormAdd over \(absorbed.map(\.operation.rawValue))")
        }
        let rowLength = node.output.shape.leadingDimension
        guard rowLength > 0 else {
            throw EngineError.invalidShape(dimensions: node.output.shape.dimensions)
        }
        let rowCount = node.output.shape.elementCount / rowLength
        let source = try binding(of: node.inputs[0]).at(0)
        var gain = source.at(1)
        var hasGain: UInt32 = 0
        if node.inputs.count == 2 {
            guard let view = constants[node.inputs[1]], view.elementCount == rowLength else {
                throw refusal("rmsNorm \(node.output.name): postNormAdd gain must be a constant matching rowLength")
            }
            gain = MetalGraphStep.Binding(.buffer(try materialise(view)), at: 1)
            hasGain = 1
        }
        let other = try binding(of: otherName).at(4)
        let destination = try activation(absorbed[0].output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.rmsNormAdd),
                bindings: [source, gain, MetalGraphStep.Binding(.buffer(destination), at: 2), other],
                payload: .norm(
                    NormParams(
                        rowLength: UInt32(rowLength), rowCount: UInt32(rowCount),
                        hasGain: hasGain, epsilon: epsilon)),
                payloadIndex: 3,
                threadgroups: MTLSize(width: rowCount, height: 1, depth: 1),
                writes: [.buffer(destination)]))
    }

    /// One launch producing both the residual sum and its normalisation; both must be declared in `writes`, or an undeclared write races silently.
    private mutating func emitResidualNorm(
        _ node: GraphNode, normalisedBy norm: GraphNode
    ) throws(EngineError) {
        guard let epsilon = norm.attributes.epsilon else {
            throw refusal(
                "rmsNorm \(norm.output.name) has no epsilon. 1e-5 and 1e-6 give visibly "
                    + "different logits, so it is never defaulted")
        }
        let rowLength = norm.output.shape.leadingDimension
        guard rowLength > 0 else {
            throw EngineError.invalidShape(dimensions: norm.output.shape.dimensions)
        }
        let left = try binding(of: node.inputs[0]).at(0)
        let right = try binding(of: node.inputs[1]).at(4)
        var gain = left.at(1)
        var hasGain: UInt32 = 0
        if norm.inputs.count == 2 {
            guard let view = constants[norm.inputs[1]] else {
                throw refusal("rmsNorm \(norm.output.name): the gain must be a constant")
            }
            guard view.elementCount == rowLength else {
                throw EngineError.shapeMismatch(
                    expected: [rowLength], actual: [view.elementCount])
            }
            gain = MetalGraphStep.Binding(.buffer(try materialise(view)), at: 1)
            hasGain = 1
        }
        let narrow = narrowing.isNarrow(norm.output.name)
        let sum = try activation(node.output)
        let normalised = try activation(norm.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(narrow ? .rmsNormResidualHalf : .rmsNormResidual),
                bindings: [
                    left, gain, MetalGraphStep.Binding(.buffer(normalised), at: 2), right,
                    MetalGraphStep.Binding(.buffer(sum), at: 5)
                ],
                payload: .norm(
                    NormParams(
                        rowLength: UInt32(rowLength),
                        rowCount: UInt32(norm.output.shape.elementCount / rowLength),
                        hasGain: hasGain, epsilon: epsilon)),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: norm.output.shape.elementCount / rowLength, height: 1, depth: 1),
                writes: [.buffer(sum), .buffer(normalised)]))
    }

    /// An activation, alone or multiplied by the value the node after it gates it with.
    private mutating func emitActivation(
        _ node: GraphNode, _ mode: ElementwiseParams.Mode, gated: GraphNode?
    ) throws(EngineError) {
        guard node.inputs.count == 1 else {
            throw refusal("\(node.operation.rawValue) \(node.output.name) takes one operand")
        }
        guard let gated else { return try emitElementwise(node, mode, operands: 1) }
        guard let other = gated.inputs.first(where: { $0 != node.output.name }) else {
            throw EngineError.malformedField(
                "gate \(gated.output.name) multiplies \(node.output.name) by itself")
        }
        let count = gated.output.shape.elementCount
        guard try elementCount(of: other) == count else {
            throw EngineError.shapeMismatch(
                expected: [count], actual: [try elementCount(of: other)])
        }
        let left = try binding(of: node.inputs[0]).at(0)
        let right = try binding(of: other).at(1)
        let output = try activation(gated.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.elementwise),
                bindings: [left, right, MetalGraphStep.Binding(.buffer(output), at: 2)],
                payload: .elementwise(
                    ElementwiseParams(
                        count: UInt32(count), mode: Self.gatedMode(of: mode).rawValue,
                        rowLength: UInt32(count))),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: count.dividedRoundingUp(by: Self.threadsPerThreadgroup), height: 1,
                    depth: 1),
                writes: [.buffer(output)]))
    }

    private static func gatedMode(of mode: ElementwiseParams.Mode) -> ElementwiseParams.Mode {
        switch mode {
            case .gelu: .geluGated
            case .geluTanh: .geluTanhGated
            case .sigmoid: .sigmoidGated
            default: .siluGated
        }
    }

    private mutating func emitElementwise(
        _ node: GraphNode, _ mode: ElementwiseParams.Mode, operands: Int
    ) throws(EngineError) {
        guard node.inputs.count == operands else {
            throw refusal(
                "\(node.operation.rawValue) \(node.output.name) takes \(operands) operand(s)")
        }
        let count = node.output.shape.elementCount
        let rowLength = node.attributes.rowLength ?? count
        guard rowLength > 0, count % rowLength == 0 else {
            throw refusal(
                "\(node.operation.rawValue) \(node.output.name): a row operand of \(rowLength) "
                    + "does not tile \(count) elements")
        }
        let left = try binding(of: node.inputs[0]).at(0)
        var right = left.at(1)
        if operands == 2 {
            let name = node.inputs[1]
            if let view = constants[name] {
                guard view.elementCount == rowLength else {
                    throw EngineError.shapeMismatch(
                        expected: [rowLength], actual: [view.elementCount])
                }
                right = MetalGraphStep.Binding(.buffer(try materialise(view)), at: 1)
            } else {
                let rhsCount = try elementCount(of: name)
                if mode == .multiply, rhsCount == count / rowLength {
                    // Per-token scalar broadcast `[1, tokens]` over `[rowLength, tokens]` (e.g. MoE shared-expert sigmoid gate).
                    return try emitElementwiseScalarBroadcast(
                        node, left: left, rhsName: name, count: count, rowLength: rowLength)
                }
                guard rhsCount == count else {
                    throw EngineError.shapeMismatch(expected: [count], actual: [rhsCount])
                }
                right = try binding(of: name).at(1)
            }
        }
        let output = try activation(node.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.elementwise),
                bindings: [left, right, MetalGraphStep.Binding(.buffer(output), at: 2)],
                payload: .elementwise(
                    ElementwiseParams(
                        count: UInt32(count), mode: mode.rawValue,
                        rowLength: UInt32(rowLength))),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: count.dividedRoundingUp(by: Self.threadsPerThreadgroup), height: 1,
                    depth: 1),
                writes: [.buffer(output)]))
    }

    private mutating func emitRope(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 3 else {
            throw refusal(
                "rope \(node.output.name) takes three operands — the activation and the cos and "
                    + "sin tables for the positions being computed")
        }
        guard let headDimension = node.attributes.headDimension, headDimension > 0,
            headDimension % 2 == 0
        else {
            throw refusal(
                "rope \(node.output.name) needs an even, positive headDimension: the rotation acts "
                    + "on pairs and the head width cannot be inferred from a flattened channel axis")
        }
        guard let pairing = node.attributes.pairing else {
            throw refusal(
                "rope \(node.output.name) has no pairing. Interleaved (i, i+1) and halved "
                    + "(i, i + headDim/2) are both in the wild at identical shapes, and choosing "
                    + "wrongly gives fluent output that ignores word order")
        }
        let width = node.output.shape.leadingDimension
        guard width % headDimension == 0 else {
            throw refusal(
                "rope \(node.output.name): \(width) channels is not a whole number of "
                    + "\(headDimension)-wide heads")
        }
        let heads = width / headDimension
        let tokens = node.output.shape.elementCount / Swift.max(width, 1)
        for table in node.inputs.dropFirst() {
            guard try elementCount(of: table) == node.output.shape.elementCount else {
                throw EngineError.shapeMismatch(
                    expected: [node.output.shape.elementCount],
                    actual: [try elementCount(of: table)])
            }
        }
        let rotary = try partialRotation(of: node, headDimension: headDimension)
        let bindings = [
            try binding(of: node.inputs[0]).at(0), try binding(of: node.inputs[1]).at(1),
            try binding(of: node.inputs[2]).at(2)
        ]
        let output = try activation(node.output)
        let pairs = tokens * heads * (headDimension / 2)
        let elements = tokens * heads * headDimension
        let payload: MetalGraphStep.Payload =
            rotary.map {
                .partialRope(
                    PartialRopeParams(
                        headDimension: UInt32(headDimension), rotaryDimension: UInt32($0),
                        headCount: UInt32(heads), tokenCount: UInt32(tokens)))
            }
            ?? .rope(
                RopeParams(
                    headDimension: UInt32(headDimension), headCount: UInt32(heads),
                    tokenCount: UInt32(tokens), interleaved: pairing == .interleaved ? 1 : 0))
        steps.append(
            MetalGraphStep(
                kernel: .fixed(rotary == nil ? .rope : .partialRope),
                bindings: bindings + [MetalGraphStep.Binding(.buffer(output), at: 3)],
                payload: payload, payloadIndex: 4,
                threadgroups: MTLSize(
                    width: (rotary == nil ? pairs : elements)
                        .dividedRoundingUp(by: Self.threadsPerThreadgroup),
                    height: 1, depth: 1),
                writes: [.buffer(output)]))
    }
}

extension MetalGraphBuilder {
    /// How many leading elements of a head the rotation turns, or `nil` for the whole head. A partial rotation is
    /// halved-pairing only, the pairing the host oracle's implements.
    fileprivate func partialRotation(
        of node: GraphNode, headDimension: Int
    ) throws(EngineError) -> Int? {
        guard let rotary = node.attributes.rotaryDimension else { return nil }
        guard rotary > 0, rotary < headDimension, rotary % 2 == 0, node.attributes.pairing == .halved
        else {
            throw refusal(
                "rope \(node.output.name): a partial rotation of \(rotary) of \(headDimension) "
                    + "elements must be an even width under the head's, and halved-pairing; an "
                    + "interleaved partial rotation is not implemented")
        }
        return rotary
    }
}
