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
extension MetalGraphBuilder {
    /// Threadgroup width every fused kernel runs at, and the simdgroup count the
    /// attention kernel carves its scratch by.
    static let threadsPerThreadgroup = 256
    static let simdgroupsPerThreadgroup = 8

    /// - Complexity: O(1) steps per node — one, or two for attention.
    mutating func emit(_ node: GraphNode) throws(EngineError) {
        switch node.operation {
        case .matmul: try emitMatmul(node)
        case .rmsNorm: try emitNorm(node)
        case .rope: try emitRope(node)
        case .attention: try emitAttention(node)
        case .add: try emitElementwise(node, .add, operands: 2)
        case .multiply: try emitElementwise(node, .multiply, operands: 2)
        case .subtract: try emitElementwise(node, .subtract, operands: 2)
        case .silu: try emitElementwise(node, .silu, operands: 1)
        case .gelu: try emitElementwise(node, .gelu, operands: 1)
        case .identity: try emitElementwise(node, .identity, operands: 1)
        case .softmax, .layerNorm, .reduceMean, .exponential, .absolute, .relu, .sigmoid, .tanh:
            throw refusal(
                "\(node.operation.rawValue) \(node.output.name): this backend ships no kernel for "
                    + "it, and claiming one it does not have would make the planner hand over a "
                    + "region it then has to refuse")
        }
    }

    // MARK: - Projections

    /// A linear projection, through the GEMV kernel the per-operation path uses.
    ///
    /// **The same kernel, byte for byte.** That is the point rather than an
    /// economy: the 211 projections of a decode step already ran through these
    /// kernels, so moving them into a compiled region changes when they are
    /// submitted and nothing about what they compute. Every difference a
    /// token-identity gate then has to absorb comes from the four fused kernels
    /// beside this one, not from the matrix multiplies that dominate the
    /// arithmetic.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` for a
    ///   matmul whose right operand is an activation. Contracting two
    ///   activations is a real operation — attention is one — but it is not a
    ///   projection, and it is spelled ``GraphOperation/attention`` here so that
    ///   it can hold the cache.
    /// - Complexity: O(1) to encode; O(*n* · *k*) bytes at run.
    private mutating func emitMatmul(_ node: GraphNode) throws(EngineError) {
        guard node.inputs.count == 2 else {
            throw refusal("matmul \(node.output.name) takes two operands")
        }
        guard let weights = constants[node.inputs[1]] else {
            throw refusal(
                "matmul \(node.output.name): \(node.inputs[1]) is an activation. This backend "
                    + "lowers a projection against compiled-in weights; a contraction of two "
                    + "activations is spelled `attention`, which also owns the cache")
        }
        guard node.attributes.transposeRight != false else {
            throw refusal(
                "matmul \(node.output.name) asks for an untransposed right operand; this engine's "
                    + "layout contract is C = A · Bᵀ, weights stored n rows of k")
        }
        let inputShape = try shape(of: node.inputs[0])
        let inner = inputShape.leadingDimension
        guard weights.shape.leadingDimension == inner else {
            throw EngineError.shapeMismatch(
                expected: [inner], actual: [weights.shape.leadingDimension])
        }
        let rows = inner > 0 ? inputShape.elementCount / inner : 0
        guard rows == 1 else {
            throw refusal(
                "matmul \(node.output.name) has \(rows) rows; a compiled region is a decode step "
                    + "and prefill runs the per-operation path, where submission is 4% of the "
                    + "wall time rather than 95%")
        }
        let scheme = weights.quantisation
        guard let kernel = Self.gemvKernel(for: scheme) else {
            throw EngineError.unsupportedQuantisation("no Metal GEMV reads \(scheme)")
        }
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
        let packing = MetalPacking.of(scheme)
        let blockSize = Swift.max(scheme.blockElementCount, 1)
        let stride = try MetalBackend.rowStride(of: scheme, inner: inner)

        let activationBinding = try binding(of: node.inputs[0]).at(1)
        let weightBinding = try wrap(weights)
        var bindings = [
            MetalGraphStep.Binding(.buffer(weightBinding.buffer), at: 0), activationBinding,
        ]
        if packing?.hasSiblingPlanes == true {
            guard let scales = weights.scales, let biases = weights.biases else {
                throw EngineError.unsupportedQuantisation(
                    "\(weights.descriptor.name) is \(scheme) and has no scale or bias plane")
            }
            bindings.append(MetalGraphStep.Binding(.buffer(try upload(scales)), at: 4))
            bindings.append(MetalGraphStep.Binding(.buffer(try upload(biases)), at: 5))
        }
        bindings.append(MetalGraphStep.Binding(.buffer(try activation(node.output)), at: 2))
        steps.append(
            MetalGraphStep(
                kernel: .fixed(kernel), bindings: bindings,
                payload: .gemv(
                    GEMVParams(
                        columns: UInt32(inner), rowCount: UInt32(columns),
                        rowStride: UInt32(stride), weightOffset: UInt32(weightBinding.offset),
                        unitsPerRow: UInt32(packing?.unitCount(forElements: inner) ?? inner),
                        groupSize: UInt32(blockSize),
                        groupsPerRow: UInt32(inner / blockSize))),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: columns.dividedRoundingUp(by: MetalKernel.rowsPerThreadgroup),
                    height: 1, depth: 1)))
    }

    /// The GEMV kernel that reads `scheme` directly.
    ///
    /// - Complexity: O(1).
    static func gemvKernel(for scheme: QuantisationScheme) -> MetalKernel? {
        if let packing = MetalPacking.of(scheme) { return packing.gemv }
        switch scheme {
        case .none(.float16): return .gemvFloat16
        case .none(.float32): return .gemvFloat32
        default: return nil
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
        let output = try activation(node.output)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(.rmsNorm),
                bindings: [source, gain, MetalGraphStep.Binding(.buffer(output), at: 2)],
                payload: .norm(
                    NormParams(
                        rowLength: UInt32(rowLength), rowCount: UInt32(rowCount),
                        hasGain: hasGain, epsilon: epsilon)),
                payloadIndex: 3,
                threadgroups: MTLSize(width: rowCount, height: 1, depth: 1)))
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
        let left = try binding(of: node.inputs[0]).at(0)
        var right = left.at(1)
        if operands == 2 {
            let name = node.inputs[1]
            // A projection bias arrives as a constant; every other binary
            // operand is an activation this region already wrote.
            if let view = constants[name] {
                guard view.elementCount == count else {
                    throw EngineError.shapeMismatch(
                        expected: [count], actual: [view.elementCount])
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
                    ElementwiseParams(count: UInt32(count), mode: mode.rawValue)),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: count.dividedRoundingUp(by: Self.threadsPerThreadgroup), height: 1,
                    depth: 1)))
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
                    depth: 1)))
    }

    /// Uploads bytes that are already in the element type a kernel reads.
    ///
    /// - Complexity: O(*n*).
    private mutating func upload(_ data: Data) throws(EngineError) -> Int {
        guard let buffer = context.copiedBuffer(data) else {
            throw refusal("could not upload \(data.count) bytes")
        }
        buffers.append(MetalBufferBox(buffer))
        residentByteCount += data.count
        return buffers.count - 1
    }
}
