import BasaltCore
import Foundation
import Metal
import Synchronization

extension MetalGraphBuilder {
    mutating func emitMatmul(
        _ node: GraphNode, residual: GraphNode?, gatedBy gated: [GraphNode] = [],
        normalisedBy normalisation: GraphNode? = nil
    ) throws(EngineError) {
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
        let inputShape: TensorShape
        if let normalisation {
            inputShape = normalisation.output.shape
        } else {
            inputShape = try shape(of: node.inputs[0])
        }
        let inner = inputShape.leadingDimension
        guard weights.shape.leadingDimension == inner, inner > 0 else {
            throw EngineError.shapeMismatch(
                expected: [inner], actual: [weights.shape.leadingDimension])
        }
        let rows = inputShape.elementCount / inner
        if rows == 1 {
            guard gated.isEmpty else {
                throw refusal(
                    "matmul \(node.output.name) was planned with a gated epilogue at one "
                        + "position, where the projection is a GEMV. The fold is declined there "
                        + "on purpose — see MetalGraphFusion.gatedProjectionFold — so reaching "
                        + "this means the plan and the emitter disagree")
            }
            try emitGEMV(
                node, weights: weights, inner: inner, residual: residual,
                normalisation: normalisation)
        } else if MetalKernel.projectsByTwoPositionGEMV(node, weights: weights),
            residual == nil, normalisation == nil, gated.isEmpty
        {
            try emitTwoPositionGEMV(node, weights: weights, inner: inner)
        } else if MetalKernel.projectsBySkinnyMultiGEMV(node, weights: weights),
            residual == nil, normalisation == nil, gated.isEmpty
        {
            try emitSkinnyMultiGEMV(node, weights: weights, inner: inner, rows: rows)
        } else {
            guard normalisation == nil else {
                throw refusal(
                    "matmul \(node.output.name) was planned with a folded normalisation above "
                        + "one position, where the projection is a tiled GEMM against an operand "
                        + "the staging rounds to fp16. The fold is a GEMV epilogue and is "
                        + "declined there — see MetalGraphFusion.normalisedProjectionFolds")
            }
            guard residual == nil else {
                throw refusal(
                    "matmul \(node.output.name) was planned with a folded residual above one "
                        + "position, where the projection is a tiled GEMM whose store goes "
                        + "through threadgroup memory at the edges")
            }
            try emitGEMM(node, weights: weights, inner: inner, rows: rows, gatedBy: gated)
        }
    }

    private mutating func emitGEMV(
        _ node: GraphNode, weights: TensorView, inner: Int, residual: GraphNode?,
        normalisation: GraphNode? = nil
    ) throws(EngineError) {
        let scheme = weights.quantisation
        let kernel = try Self.gemvKernel(
            for: scheme, normalising: normalisation != nil, inner: inner, product: node.output.name)
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
        let packing = MetalPacking.of(scheme)
        let blockSize = Swift.max(scheme.blockElementCount, 1)
        let stride = try MetalBackend.rowStride(of: scheme, inner: inner)

        let source = normalisation?.inputs[0] ?? node.inputs[0]
        let activationBinding = try binding(of: source).at(1)
        let weightBinding = try wrap(weights)
        var bindings = [
            MetalGraphStep.Binding(.buffer(weightBinding.buffer), at: 0), activationBinding
        ]
        if packing?.hasSiblingPlanes == true {
            guard let scales = weights.scales, let biases = weights.biases else {
                throw EngineError.unsupportedQuantisation(
                    "\(weights.descriptor.name) is \(scheme) and has no scale or bias plane")
            }
            bindings.append(MetalGraphStep.Binding(.buffer(try upload(scales)), at: 4))
            bindings.append(MetalGraphStep.Binding(.buffer(try upload(biases)), at: 5))
        }
        // Bound before the output is allocated, so the pool can't hand the destination the buffer this step is still reading as the residual.
        let addend = try residualBinding(
            residual, product: node.output.name, columns: columns, fallback: activationBinding)
        bindings.append(addend.binding)
        let gain = try gainBinding(normalisation, inner: inner, fallback: activationBinding)
        if let binding = gain.binding { bindings.append(binding) }

        let written = residual?.output ?? node.output
        let destination = try activation(written)
        bindings.append(MetalGraphStep.Binding(.buffer(destination), at: 2))
        steps.append(
            MetalGraphStep(
                kernel: .fixed(kernel), bindings: bindings,
                payload: .gemv(
                    GEMVParams(
                        columns: UInt32(inner), rowCount: UInt32(columns),
                        rowStride: UInt32(stride), weightOffset: UInt32(weightBinding.offset),
                        unitsPerRow: UInt32(packing?.unitCount(forElements: inner) ?? inner),
                        groupSize: UInt32(blockSize),
                        groupsPerRow: UInt32(inner / blockSize),
                        hasResidual: addend.isRead ? 1 : 0, hasGain: gain.isRead ? 1 : 0,
                        epsilon: gain.epsilon)),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: columns.dividedRoundingUp(by: kernel.rowsPerThreadgroup),
                    height: 1, depth: 1),
                // `.none` here means "leave threadgroup memory as the previous step set it," not "zero" — only the staged twin needs its operand row declared.
                writes: [.buffer(destination)],
                scratch: kernel.stagesItsActivation
                    ? .fixed(inner * MemoryLayout<Float>.stride) : .none))
    }

    /// A two-position projection. Most packings share weight reads; q8_0 uses independent position groups to keep the
    /// one-position block kernel's exact arithmetic. Neither residual nor gain folds here.
    private mutating func emitTwoPositionGEMV(
        _ node: GraphNode, weights: TensorView, inner: Int
    ) throws(EngineError) {
        let scheme = weights.quantisation
        guard let kernel = MetalKernel.twoPositionGEMV(for: scheme), let packing = MetalPacking.of(scheme)
        else {
            throw EngineError.unsupportedQuantisation("no two-position GEMV reads \(scheme)")
        }
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
        let blockSize = Swift.max(scheme.blockElementCount, 1)
        let source = try binding(of: node.inputs[0]).at(1)
        let weightBinding = try wrap(weights)
        let destination = try activation(node.output, padded: false)
        var bindings = [
            MetalGraphStep.Binding(.buffer(weightBinding.buffer), at: 0), source,
            MetalGraphStep.Binding(.buffer(destination), at: 2)
        ]
        // The exact q4_0 / q8_0 bodies declare a residual argument (hasResidual stays zero) and run one group per position.
        if scheme == .q8_0 || scheme == .q4_0 { bindings.append(source.at(6)) }
        steps.append(
            MetalGraphStep(
                kernel: .fixed(kernel),
                bindings: bindings,
                payload: .gemv(
                    GEMVParams(
                        columns: UInt32(inner), rowCount: UInt32(columns),
                        rowStride: UInt32(try MetalBackend.rowStride(of: scheme, inner: inner)),
                        weightOffset: UInt32(weightBinding.offset),
                        unitsPerRow: UInt32(packing.unitCount(forElements: inner)),
                        groupSize: UInt32(blockSize), groupsPerRow: UInt32(inner / blockSize))),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: columns.dividedRoundingUp(by: kernel.rowsPerThreadgroup),
                    height: (scheme == .q8_0 || scheme == .q4_0) ? 2 : 1, depth: 1),
                writes: [.buffer(destination)]))
    }

    /// Multi-position skinny-batch GEMV (`M = 2..8`): reads every weight block once per batch,
    /// eliminating the 8×–32× wasted tile padding of a 64×64 tiled GEMM during speculative verification.
    private mutating func emitSkinnyMultiGEMV(
        _ node: GraphNode, weights: TensorView, inner: Int, rows: Int
    ) throws(EngineError) {
        let scheme = weights.quantisation
        guard let kernel = MetalKernel.skinnyMultiGEMV(for: scheme, inner: inner) else {
            throw EngineError.unsupportedQuantisation("no skinny multi-GEMV reads \(scheme)")
        }
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
        let stride = try MetalBackend.rowStride(of: scheme, inner: inner)
        let source = try binding(of: node.inputs[0]).at(1)
        let weightBinding = try wrap(weights)
        let destination = try activation(node.output, padded: false)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(kernel),
                bindings: [
                    MetalGraphStep.Binding(.buffer(weightBinding.buffer), at: 0),
                    source,
                    MetalGraphStep.Binding(.buffer(destination), at: 2)
                ],
                payload: .skinnyGEMV(
                    SkinnyGEMVParams(
                        columns: UInt32(inner), rowCount: UInt32(columns),
                        rowStride: UInt32(stride), weightOffset: UInt32(weightBinding.offset),
                        batch: UInt32(rows))),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: columns.dividedRoundingUp(by: kernel.rowsPerThreadgroup),
                    height: 1, depth: 1),
                writes: [.buffer(destination)]))
    }

    /// The plain GEMV for `scheme`, or its normalising twin when the plan folded a normalisation into the
    /// projection. Staged and twin are bit-identical; picking staged when it fits is a speed choice only, never a
    /// correctness one.
    private static func gemvKernel(
        for scheme: QuantisationScheme, normalising: Bool, inner: Int, product: String
    ) throws(EngineError) -> MetalKernel {
        guard let plain = gemvKernel(for: scheme) else {
            throw EngineError.unsupportedQuantisation("no Metal GEMV reads \(scheme)")
        }
        guard normalising else { return plain }
        guard let twin = plain.normalising else {
            throw EngineError.unsupportedQuantisation(
                "\(plain.rawValue) has no normalising twin, so \(product) cannot "
                    + "absorb the normalisation the plan folded into it")
        }
        if inner * MemoryLayout<Float>.stride <= MetalKernel.stagedNormalisingByteLimit,
            let staged = twin.stagedNormalising
        {
            return staged
        }
        return twin
    }

    /// Buffer 6. A Metal kernel that reads an unbound buffer gets undefined data, not zero, so it is always bound;
    /// the flag, not the binding, decides whether it is read.
    private mutating func residualBinding(
        _ residual: GraphNode?, product: String, columns: Int, fallback: MetalGraphStep.Binding
    ) throws(EngineError) -> (binding: MetalGraphStep.Binding, isRead: Bool) {
        guard let residual else { return (fallback.at(6), false) }
        let addend = try Self.foldedAddend(of: residual, product: product)
        guard let view = constants[addend] else {
            return (try binding(of: addend).at(6), true)
        }
        guard view.elementCount == columns else {
            throw EngineError.shapeMismatch(expected: [columns], actual: [view.elementCount])
        }
        return (MetalGraphStep.Binding(.buffer(try materialise(view, named: addend)), at: 6), true)
    }

    /// The folded normalisation's gain. A normalisation with no gain binds the activation there instead, for the
    /// same reason as buffer 6, and it's at least as long as the row `rms_gain` might load from.
    mutating func gainBinding(
        _ normalisation: GraphNode?, inner: Int, fallback: MetalGraphStep.Binding
    ) throws(EngineError) -> (binding: MetalGraphStep.Binding?, isRead: Bool, epsilon: Float) {
        guard let normalisation else { return (nil, false, 0) }
        guard let epsilon = normalisation.attributes.epsilon else {
            throw refusal(
                "rmsNorm \(normalisation.output.name) has no epsilon. 1e-5 and 1e-6 give "
                    + "visibly different logits, so it is never defaulted")
        }
        guard normalisation.inputs.count == 2 else {
            return (fallback.at(MetalKernel.gemvGainBufferIndex), false, epsilon)
        }
        guard let view = constants[normalisation.inputs[1]] else {
            throw refusal("rmsNorm \(normalisation.output.name): the gain must be a constant")
        }
        guard view.elementCount == inner else {
            throw EngineError.shapeMismatch(expected: [inner], actual: [view.elementCount])
        }
        let gain = MetalGraphStep.Binding(
            .buffer(try materialise(view, named: normalisation.inputs[1])),
            at: MetalKernel.gemvGainBufferIndex)
        return (gain, true, epsilon)
    }

    private static func foldedAddend(
        of node: GraphNode, product: String
    ) throws(EngineError) -> String {
        guard let addend = node.inputs.first(where: { $0 != product }) else {
            throw EngineError.malformedField(
                "residual \(node.output.name) adds \(product) to itself")
        }
        return addend
    }

    static func gemvKernel(for scheme: QuantisationScheme) -> MetalKernel? {
        if let packing = MetalPacking.of(scheme) {
            if packing.gemv == .gemvMLX4,
                MetalKernel.mlxFourBitRowsPerSimdgroup == 1
            {
                return .gemvMLX4OneRow
            }
            return packing.gemv
        }
        switch scheme {
            case .none(.float16): return .gemvFloat16
            case .none(.bfloat16): return .gemvBFloat16
            case .none(.float32): return .gemvFloat32
            default: return nil
        }
    }

    mutating func upload(_ data: Data) throws(EngineError) -> Int {
        guard let buffer = context.copiedBuffer(data) else {
            throw refusal("could not upload \(data.count) bytes")
        }
        buffers.append(MetalBufferBox(buffer))
        residentByteCount += data.count
        return buffers.count - 1
    }
}
