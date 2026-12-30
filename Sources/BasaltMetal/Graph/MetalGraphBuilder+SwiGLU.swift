import BasaltCore
import Metal

extension MetalGraphBuilder {
    /// One SwiGLU GEMV for a ``MetalGraphFusion/Fold/Kind/swiGLUProjection`` fold hosted at `up`.
    ///
    /// `absorbed` is the fold's nodes in graph order: the normalisation when the twin folds it, the gate projection, its
    /// activation and the multiply, told apart by operation. The launch reads what the projections read (or what the
    /// normalisation reads) and writes the multiply's product.
    mutating func emitSwiGLUProjection(
        _ up: GraphNode, absorbing absorbed: [GraphNode]
    ) throws(EngineError) {
        let normalisation = absorbed.first { $0.operation == .rmsNorm }
        guard absorbed.count == (normalisation == nil ? 3 : 4),
            let gate = absorbed.first(where: { $0.operation == .matmul }),
            let product = absorbed.first(where: { $0.operation == .multiply }),
            let activationNode = absorbed.first(where: {
                $0.operation == .silu || $0.operation == .geluTanh || $0.operation == .gelu
            }),
            gate.inputs.count == 2, up.inputs.count == 2
        else {
            throw refusal(
                "matmul \(up.output.name) was planned as a SwiGLU projection over "
                    + "\(absorbed.map(\.operation.rawValue)) — a gate projection, a silu and a multiply, after an "
                    + "optional normalisation, is what that fold absorbs. The plan and the emitter disagree")
        }
        guard let gateWeights = constants[gate.inputs[1]], let upWeights = constants[up.inputs[1]],
            gateWeights.quantisation == upWeights.quantisation,
            gateWeights.shape.dimensions == upWeights.shape.dimensions
        else {
            throw refusal(
                "SwiGLU projection \(product.output.name): \(gate.inputs[1]) and \(up.inputs[1]) must be "
                    + "compiled-in weights of one packing and one shape, decoded by one kernel at one stride")
        }
        let scheme = upWeights.quantisation
        let inputShape: TensorShape
        if let normalisation {
            inputShape = normalisation.output.shape
        } else {
            inputShape = try shape(of: up.inputs[0])
        }
        let inner = inputShape.leadingDimension
        let positions = inner > 0 ? (inputShape.elementCount / inner) : 0
        guard inner > 0, upWeights.shape.leadingDimension == inner,
            positions == 1 || (positions == 2 && normalisation == nil),
            inputShape.elementCount == inner * positions
        else {
            throw EngineError.shapeMismatch(expected: [inner], actual: [upWeights.shape.leadingDimension])
        }
        let resolvedKernel: MetalKernel?
        if positions == 2 {
            resolvedKernel = MetalKernel.twoPositionGEMV(for: scheme)?.swiGLU
        } else {
            let plain = Self.gemvKernel(for: scheme)
            resolvedKernel = normalisation == nil ? plain?.swiGLU : plain?.normalising?.swiGLU
        }
        guard let kernel = resolvedKernel else {
            throw EngineError.unsupportedQuantisation(
                "no SwiGLU GEMV reads \(scheme)\(normalisation == nil ? "" : " through a normalisation")")
        }
        let rows = upWeights.shape.dimensions.dropFirst().reduce(1, *)
        let blockSize = Swift.max(scheme.blockElementCount, 1)
        let activationBinding = try binding(of: normalisation?.inputs[0] ?? up.inputs[0]).at(1)
        let gateBinding = try wrap(gateWeights)
        let upBinding = try wrap(upWeights)
        var bindings = [
            MetalGraphStep.Binding(.buffer(gateBinding.buffer), at: 0), activationBinding,
            MetalGraphStep.Binding(.buffer(upBinding.buffer), at: MetalKernel.gemvUpWeightBufferIndex)
        ]
        let gain = try gainBinding(normalisation, inner: inner, fallback: activationBinding)
        if let binding = gain.binding { bindings.append(binding) }
        let destination = try activation(product.output, padded: false)
        bindings.append(MetalGraphStep.Binding(.buffer(destination), at: 2))
        steps.append(
            MetalGraphStep(
                kernel: .fixed(kernel), bindings: bindings,
                payload: .gemv(
                    GEMVParams(
                        columns: UInt32(inner), rowCount: UInt32(rows),
                        rowStride: UInt32(try MetalBackend.rowStride(of: scheme, inner: inner)),
                        weightOffset: UInt32(gateBinding.offset),
                        unitsPerRow: UInt32(MetalPacking.of(scheme)?.unitCount(forElements: inner) ?? inner),
                        groupSize: UInt32(blockSize), groupsPerRow: UInt32(inner / blockSize),
                        hasGain: gain.isRead ? 1 : 0, epsilon: gain.epsilon,
                        upWeightOffset: UInt32(upBinding.offset),
                        gateActivation: Self.gateActivationCode(for: activationNode.operation))),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: rows.dividedRoundingUp(by: kernel.rowsPerThreadgroup), height: 1, depth: 1),
                writes: [.buffer(destination)]))
    }

    private static func gateActivationCode(for operation: GraphOperation) -> UInt32 {
        switch operation {
            case .geluTanh: 1
            case .gelu: 2
            default: 0
        }
    }
}
