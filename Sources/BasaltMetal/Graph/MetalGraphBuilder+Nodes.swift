import BasaltCore
import Foundation
import Metal

/// Exactly which kernel each ``GraphOperation`` becomes, and with what
/// parameters.
///
/// The counterpart of `MILLowering+Operations.swift` for this backend, and the
/// same discipline applies: every refusal names the node and what about it could
/// not be lowered, because the planner reads a refusal as a request to split and
/// whoever reads the log next wants to know whether that is permanent.
///
/// **Nothing here reads a token count.** Every node's geometry comes from its
/// declared shape — a normalisation's `rowCount` from the outer extent, an
/// elementwise `count` from the element count — so one lowering serves a decode
/// step and a prompt chunk with no special case. The two places a width was ever
/// assumed are handled where they are named: a projection, which changes
/// roofline above one position and is in
/// ``MetalGraphBuilder/emitMatmul(_:residual:)``, and a broadcast bias, which
/// arrives as ``GraphAttributes/rowLength`` rather than being inferred from two
/// operand sizes that only coincide at one token.
extension MetalGraphBuilder {
    /// Threadgroup width every fused kernel runs at, and the simdgroup count the
    /// attention kernel carves its scratch by.
    static let threadsPerThreadgroup = 256
    static let simdgroupsPerThreadgroup = 8

    /// - Parameters:
    ///   - fold: what ``MetalGraphFusion`` decided this node's launch also
    ///     computes, or `nil` for a node emitted on its own.
    ///   - absorbing: the nodes that fold names, in the order it names them.
    ///     One for every kind but ``MetalGraphFusion/Fold/Kind/gatedProjection``,
    ///     which takes the activation and then the multiply.
    /// - Complexity: O(1) steps per node — one, or three for attention.
    mutating func emit(
        _ node: GraphNode, fold: MetalGraphFusion.Fold.Kind? = nil,
        absorbing absorbed: [GraphNode] = []
    ) throws(EngineError) {
        switch node.operation {
        case .matmul:
            let epilogue = try projectionEpilogue(fold, absorbed, of: node)
            try emitMatmul(
                node, residual: epilogue.addend,
                gatedBy: fold == .gatedProjection ? absorbed : [],
                normalisedBy: epilogue.normalisation)
        case .rmsNorm: try emitNorm(node)
        case .rope: try emitRope(node)
        case .attention:
            try emitAttention(
                node, rotatingKeysBy: fold == .rotatedAppend ? absorbed.first : nil)
        case .add:
            if fold == .residualNorm, let norm = absorbed.first {
                try emitResidualNorm(node, normalisedBy: norm)
            } else {
                try emitElementwise(node, .add, operands: 2)
            }
        case .multiply: try emitElementwise(node, .multiply, operands: 2)
        case .subtract: try emitElementwise(node, .subtract, operands: 2)
        case .silu: try emitActivation(node, .silu, gated: fold == .gate ? absorbed.first : nil)
        case .gelu: try emitActivation(node, .gelu, gated: fold == .gate ? absorbed.first : nil)
        case .identity: try emitElementwise(node, .identity, operands: 1)
        case .softmax, .layerNorm, .reduceMean, .exponential, .absolute, .relu, .sigmoid, .tanh:
            throw refusal(
                "\(node.operation.rawValue) \(node.output.name): this backend ships no kernel for "
                    + "it, and claiming one it does not have would make the planner hand over a "
                    + "region it then has to refuse")
        }
    }

    /// Which of a projection's absorbed nodes is its normalisation and which is
    /// the addend its accumulator takes before it stores.
    ///
    /// **Read off the kind and checked for arity**, rather than off the
    /// operations of what was absorbed. A fold's kind names a shape and the
    /// shape says how many nodes there are; a plan whose kind and node list
    /// disagree is a lowering bug, and the one it would produce here — a
    /// normalisation read as an addend — is fluent text rather than a crash.
    ///
    /// - Complexity: O(1).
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
            // Graph order, which ``MetalGraphFusion/Fold/absorbed`` guarantees is
            // ascending: the normalisation stands before the projection and the
            // bias after it, so the two are never the same way round.
            try expect(2)
            return (absorbed[0], absorbed[1])
        default:
            return (nil, nil)
        }
    }

    // MARK: - Elementwise and normalisation

    /// - Complexity: O(1) to encode.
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

    /// A residual add and the normalisation that reads its sum, as one launch.
    ///
    /// Both destinations are allocated and both are declared in ``writes``: the
    /// sum is a value the graph names and later reads, and a step that writes a
    /// buffer without saying so is a race whose output is fluent. See
    /// ``MetalGraphStep/writes``.
    ///
    /// - Parameter normalisedBy: the `rmsNorm` node folded into this one.
    /// - Complexity: O(1) to encode; one materialised gain.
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
        // The sum first, because it is the earlier value: allocating in graph
        // order keeps the pool's assignment reproducible between two runs of the
        // same compiler.
        let narrow = narrowing.isNarrow(norm.output.name)
        let sum = try activation(node.output)
        let normalised = try activation(norm.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(narrow ? .rmsNormResidualHalf : .rmsNormResidual),
                bindings: [
                    left, gain, MetalGraphStep.Binding(.buffer(normalised), at: 2), right,
                    MetalGraphStep.Binding(.buffer(sum), at: 5),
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

    /// An activation, alone or multiplied by the value the node after it gates
    /// it with.
    ///
    /// - Complexity: O(1) to encode.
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

    /// The gated counterpart of a pointwise activation.
    ///
    /// - Complexity: O(1).
    private static func gatedMode(of mode: ElementwiseParams.Mode) -> ElementwiseParams.Mode {
        mode == .gelu ? .geluGated : .siluGated
    }

    /// - Complexity: O(1) to encode.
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
            // A projection bias arrives as a constant, and is the only operand
            // that may be narrower than the output; every other binary operand
            // is an activation this region already wrote, at the full width.
            if let view = constants[name] {
                guard view.elementCount == rowLength else {
                    throw EngineError.shapeMismatch(
                        expected: [rowLength], actual: [view.elementCount])
                }
                right = MetalGraphStep.Binding(.buffer(try materialise(view)), at: 1)
            } else {
                guard try elementCount(of: name) == count else {
                    throw EngineError.shapeMismatch(
                        expected: [count], actual: [try elementCount(of: name)])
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

    // MARK: - Rotation

    /// - Complexity: O(1) to encode.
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
        let bindings = [
            try binding(of: node.inputs[0]).at(0), try binding(of: node.inputs[1]).at(1),
            try binding(of: node.inputs[2]).at(2),
        ]
        let output = try activation(node.output)
        let pairs = tokens * heads * (headDimension / 2)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.rope),
                bindings: bindings + [MetalGraphStep.Binding(.buffer(output), at: 3)],
                payload: .rope(
                    RopeParams(
                        headDimension: UInt32(headDimension), headCount: UInt32(heads),
                        tokenCount: UInt32(tokens),
                        interleaved: pairing == .interleaved ? 1 : 0)),
                payloadIndex: 4,
                threadgroups: MTLSize(
                    width: pairs.dividedRoundingUp(by: Self.threadsPerThreadgroup), height: 1,
                    depth: 1),
                writes: [.buffer(output)]))
    }
}
