import BasaltCore
import Foundation
import Metal

/// A linear projection, at whatever width the region covers.
///
/// **One node, two rooflines, and the split is the same one the per-operation
/// path already makes.** A projection over a single position is a decode step:
/// arithmetic intensity near 0.5, bandwidth-bound, so it runs the GEMV that
/// decodes the packing in registers and never materialises a weight. A
/// projection over a prompt is compute-bound, so it runs the tiled
/// `simdgroup_matrix` GEMM against weights unpacked once.
///
/// **Where the two paths differ from the per-operation path, and why.** That
/// path unpacks a quantised matrix to fp32 *per call*, which is right when the
/// call is the only thing that will read it. A region is compiled once and run
/// once per chunk, so the unpack is hoisted to compile time — and it targets
/// fp16 rather than fp32, because ``MetalKernel/gemmFloat16Weights`` stages its
/// weight tile as `half` whatever it is handed, so fp32 would double the
/// residency to buy precision the matrix units immediately discard. For this
/// model that is 268 MB held instead of 537, and one unpack instead of one per
/// prefill chunk.
extension MetalGraphBuilder {
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` for a
    ///   matmul whose right operand is an activation. Contracting two
    ///   activations is a real operation — attention is one — but it is not a
    ///   projection, and it is spelled ``GraphOperation/attention`` here so that
    ///   it can hold the cache.
    /// - Complexity: O(1) to encode; O(*n* · *k*) bytes at run, plus one unpack
    ///   at compile for a quantised weight a batched region reads.
    /// - Parameter normalisedBy: the ``GraphOperation/rmsNorm`` node folded into
    ///   this projection, whose *operand* this step reads in place of its own.
    ///   See ``MetalGraphFusion/Fold/Kind/normalisedProjection``.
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
        // A folded normalisation's output is never allocated, so its shape comes
        // from the node the fold named rather than from the buffer pool. The two
        // are the same declared shape; only one of them still exists.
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

    // MARK: - One position

    /// One output row per simdgroup, eight rows per threadgroup — the kernel the
    /// per-operation path already runs, byte for byte.
    ///
    /// - Parameter residual: the ``GraphOperation/add`` node folded into this
    ///   projection, whose output this step writes instead of its own. See
    ///   ``MetalGraphFusion``.
    /// - Parameter normalisation: the ``GraphOperation/rmsNorm`` node folded into
    ///   this projection. Its operand is what this step reads, its gain is bound
    ///   at ``MetalKernel/gemvGainBufferIndex``, and its own output is never
    ///   written — by this launch or by any other. The kernel becomes the
    ///   normalising twin of whatever the packing would otherwise have used.
    /// - Complexity: O(1) to encode.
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
            // And the staged form of that twin where the operand is narrow
            // enough to hold in threadgroup memory without starving the core of
            // resident threadgroups. Bit-identical either way — the staged form
            // stores exactly what the twin recomputes — so this is a speed
            // choice and nothing else, and a packing with no staged form or an
            // operand too wide for one simply keeps the twin.
            // See ``MetalKernel/stagedNormalisingByteLimit``.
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

        // The operand is the normalisation's own, where one was folded in: the
        // value it would have written no longer exists.
        let source = normalisation?.inputs[0] ?? node.inputs[0]
        let activationBinding = try binding(of: source).at(1)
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
        // The residual is bound before the output is allocated, so the pool
        // cannot hand this step's destination the buffer it is still reading.
        var hasResidual: UInt32 = 0
        if let residual {
            let addend = try Self.foldedAddend(of: residual, product: node.output.name)
            // **One float per output row, from wherever it lives.** A residual
            // is a value this region wrote and a bias is compiled in, and at one
            // position the kernel cannot tell them apart: both are read as
            // `residual[row]`. So the only difference the emitter carries is
            // which buffer to name, and a bias is widened to fp32 on the way —
            // the same treatment ``emitElementwise(_:_:operands:)`` gives it, so
            // the fold reads the bytes the launch it replaces would have read.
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
        // Every kernel here declares buffer 6, and a Metal kernel that reads an
        // unbound buffer is undefined rather than zero — so it is always bound,
        // and the flag rather than the binding is what decides whether it is
        // read. The activation is the cheapest thing to point it at.
        if hasResidual == 0 { bindings.append(activationBinding.at(6)) }

        // The same rule one index along, for the twelve twins that declare a
        // gain. A normalisation with none binds the activation there, which is
        // at least as long as the row `rms_gain` may load from before
        // discarding what it loaded.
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
                // The staged twin's operand row, and only it: every other kernel
                // here declares whatever threadgroup memory it needs statically,
                // and `.none` leaves whatever length the step before set alone
                // rather than restating it.
                writes: [.buffer(destination)],
                scratch: kernel.stagesItsActivation
                    ? .fixed(inner * MemoryLayout<Float>.stride) : .none))
    }

    /// The operand of a folded residual add that is not the projection's own
    /// output.
    ///
    /// - Complexity: O(1).
    private static func foldedAddend(
        of node: GraphNode, product: String
    ) throws(EngineError) -> String {
        guard let addend = node.inputs.first(where: { $0 != product }) else {
            throw EngineError.malformedField(
                "residual \(node.output.name) adds \(product) to itself")
        }
        return addend
    }


    /// The GEMV kernel that reads `scheme` directly.
    ///
    /// - Complexity: O(1).
    static func gemvKernel(for scheme: QuantisationScheme) -> MetalKernel? {
        if let packing = MetalPacking.of(scheme) {
            // The one packing whose geometry is still an open question rather
            // than a settled one. See ``MetalKernel/mlxFourBitRowsPerSimdgroup``.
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

    /// Uploads bytes that are already in the element type a kernel reads.
    ///
    /// Outside the activation pool: these are weight planes, live for as long as
    /// the region is.
    ///
    /// - Complexity: O(*n*).
    mutating func upload(_ data: Data) throws(EngineError) -> Int {
        guard let buffer = context.copiedBuffer(data) else {
            throw refusal("could not upload \(data.count) bytes")
        }
        buffers.append(MetalBufferBox(buffer))
        residentByteCount += data.count
        return buffers.count - 1
    }
}
