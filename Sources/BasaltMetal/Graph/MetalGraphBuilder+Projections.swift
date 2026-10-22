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
        guard let plain = Self.gemvKernel(for: scheme) else {
            throw EngineError.unsupportedQuantisation("no Metal GEMV reads \(scheme)")
        }
        var kernel = plain
        if normalisation != nil {
            guard let twin = plain.normalising else {
                throw EngineError.unsupportedQuantisation(
                    "\(plain.rawValue) has no normalising twin, so \(node.output.name) cannot "
                        + "absorb the normalisation the plan folded into it")
            }
            kernel = twin
            // Staged and twin are bit-identical; picking staged when it fits is a speed choice only, never a correctness one.
            if inner * MemoryLayout<Float>.stride <= MetalKernel.stagedNormalisingByteLimit,
                let staged = twin.stagedNormalising
            {
                kernel = staged
            }
        }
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
        var hasResidual: UInt32 = 0
        if let residual {
            let addend = try Self.foldedAddend(of: residual, product: node.output.name)
            if let view = constants[addend] {
                guard view.elementCount == columns else {
                    throw EngineError.shapeMismatch(
                        expected: [columns], actual: [view.elementCount])
                }
                bindings.append(
                    MetalGraphStep.Binding(
                        .buffer(try materialise(view, named: addend)), at: 6))
            } else {
                bindings.append(try binding(of: addend).at(6))
            }
            hasResidual = 1
        }
        // A Metal kernel that reads an unbound buffer gets undefined data, not zero, so buffer 6 is always bound; the flag (not the binding) decides whether it's read.
        if hasResidual == 0 { bindings.append(activationBinding.at(6)) }

        // Same reason as buffer 6: a normalisation with no gain binds the activation there instead, and it's at least as long as the row `rms_gain` might load from.
        var hasGain: UInt32 = 0
        var epsilon: Float = 0
        if let normalisation {
            guard let value = normalisation.attributes.epsilon else {
                throw refusal(
                    "rmsNorm \(normalisation.output.name) has no epsilon. 1e-5 and 1e-6 give "
                        + "visibly different logits, so it is never defaulted")
            }
            epsilon = value
            var gain = activationBinding.at(MetalKernel.gemvGainBufferIndex)
            if normalisation.inputs.count == 2 {
                guard let view = constants[normalisation.inputs[1]] else {
                    throw refusal(
                        "rmsNorm \(normalisation.output.name): the gain must be a constant")
                }
                guard view.elementCount == inner else {
                    throw EngineError.shapeMismatch(
                        expected: [inner], actual: [view.elementCount])
                }
                gain = MetalGraphStep.Binding(
                    .buffer(try materialise(view, named: normalisation.inputs[1])),
                    at: MetalKernel.gemvGainBufferIndex)
                hasGain = 1
            }
            bindings.append(gain)
        }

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
                        hasResidual: hasResidual, hasGain: hasGain, epsilon: epsilon)),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: columns.dividedRoundingUp(by: kernel.rowsPerThreadgroup),
                    height: 1, depth: 1),
                // `.none` here means "leave threadgroup memory as the previous step set it," not "zero" — only the staged twin needs its operand row declared.
                writes: [.buffer(destination)],
                scratch: kernel.stagesItsActivation
                    ? .fixed(inner * MemoryLayout<Float>.stride) : .none))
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
                MetalKernel.mlxFourBitRowsPerSimdgroup.withLock({ $0 }) == 1
            {
                return .gemvMLX4OneRow
            }
            return packing.gemv
        }
        switch scheme {
            case .none(.float16): return .gemvFloat16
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
