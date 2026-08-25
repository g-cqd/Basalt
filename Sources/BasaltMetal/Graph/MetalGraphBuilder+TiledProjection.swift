import BasaltCore
import Foundation
import Metal

/// A projection over a chunk of positions: the tiled `simdgroup_matrix` GEMM,
/// the weights it multiplies, and what its epilogue does with the accumulator.
///
/// Split from `MetalGraphBuilder+Projections.swift`, which keeps the GEMV, for
/// the reason `Tiled.metal` is split from `Dense.metal`: the two are different
/// machines rather than two sizes of one. A GEMV is bandwidth-bound and reduces
/// with `simd_sum` against weights it never materialises; this is compute-bound,
/// tiles through threadgroup memory against weights unpacked once at compile
/// time, and is the only one of the two whose operand element type and epilogue
/// are decisions rather than constants.
extension MetalGraphBuilder {
    /// The tiled `simdgroup_matrix` GEMM over a 64x64 output tile.
    ///
    /// **The rows it is told about are the padded ones**, which is the whole
    /// point of ``MetalGraphBuilder/activationBytes(of:)``: a threadgroup covers
    /// 64 positions whether or not the chunk has them, so this is the difference
    /// between a kernel that computes 320 rows and discards 37 under a bounds test
    /// per staged load, and one that computes 320 rows and writes them into room
    /// that was allocated for them. The dispatch is the same size either way.
    ///
    /// - Complexity: O(1) to encode; O(*m* · *n* · *k*) arithmetic at run.
    mutating func emitGEMM(
        _ node: GraphNode, weights: TensorView, inner: Int, rows: Int, gatedBy gated: [GraphNode]
    ) throws(EngineError) {
        let padded = Self.paddedPositions(rows)
        let scheme = weights.quantisation
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
        // The activation's element type is what ``MetalNarrowing`` decided for
        // the value, not what the weights are: a narrowed operand takes the twin
        // that stages it without a conversion, and everything else takes the one
        // that widens as it always did.
        let narrow = narrowing.isNarrow(node.inputs[0])
        let family: TiledGEMM
        let weightBuffer: Int
        var weightOffset: UInt32 = 0
        switch scheme {
        case .none(.float16):
            let wrapped = try wrap(weights)
            family = narrow ? .float16Activation : .float16Weights
            weightBuffer = wrapped.buffer
            weightOffset = UInt32(wrapped.offset)
        case .none(.float32):
            let wrapped = try wrap(weights)
            // fp32 weights have no narrow-activation twin: the family exists to
            // remove a conversion the fp16 staging was doing, and this one
            // stages fp32 into fp32. A narrowed operand would have to be widened
            // again, which is the trade this whole pass exists to avoid — so the
            // narrowing declines such a reader rather than being undone here.
            family = .float32
            weightBuffer = wrapped.buffer
            weightOffset = UInt32(wrapped.offset)
        default:
            // Unpacked into a buffer of its own, so the weights begin at zero
            // and the staging width turns only on the inner extent.
            family = narrow ? .float16Activation : .float16Weights
            weightBuffer = try unpackedHalf(weights)
        }
        guard narrow == family.readsHalfActivation else {
            throw refusal(
                "matmul \(node.output.name) reads \(node.inputs[0]), which this region keeps in "
                    + "fp16, and its \(scheme) weights have no kernel that stages a narrow "
                    + "activation")
        }
        let epilogue = try Self.gatedEpilogue(of: gated, product: node.output.name)
        guard epilogue == nil || family.hasGatedTwin else {
            throw refusal(
                "matmul \(node.output.name) was planned with a gated epilogue and its \(scheme) "
                    + "weights take a GEMM family that ships none. Refused rather than dispatched "
                    + "ungated, which would drop the gate and read as fluent text")
        }
        let kernel = family.kernel(
            inner: inner, weightOffset: Int(weightOffset), rows: padded, columns: columns,
            gating: epilogue != nil)

        let source = try binding(of: node.inputs[0]).at(0)
        // Bound before the destination is allocated, so the pool cannot hand
        // this step's output the buffer holding the gate it is still reading.
        var extra: [MetalGraphStep.Binding] = []
        if let gate = epilogue?.gate { extra.append(try binding(of: gate).at(5)) }
        // What the launch writes: the multiply's output when it swallowed one,
        // its own product otherwise.
        let written = epilogue?.output ?? node.output
        let output = try activation(written)
        // **The one thing this kernel cannot be allowed to be wrong about.** It
        // stages and stores whole 64-row tiles, and the unchecked twin does so
        // without testing, so the two buffers must have room for `padded` rows
        // and not for `rows`. They do, because ``activationBytes(of:)`` rounds
        // the same axis this rounds — but the two agree only while a value's
        // leading extent is its feature width and its element count is that many
        // positions of it, which is a convention of the *lowering* and not of
        // anything here. So it is checked rather than assumed: a shape that
        // stopped agreeing would otherwise write past an activation and produce
        // a fluent wrong answer.
        //
        // A gated epilogue reads the gate at exactly the addresses it writes the
        // output, so it needs the same room and is checked with the same rule.
        try roomForPaddedRows(
            source.source, rows: padded, width: inner,
            elementBytes: elementBytes(of: node.inputs[0]), of: node.output.name)
        try roomForPaddedRows(
            .buffer(output), rows: padded, width: columns,
            elementBytes: elementBytes(of: written.name), of: node.output.name)
        if let gate = epilogue?.gate {
            try roomForPaddedRows(
                try binding(of: gate).source, rows: padded, width: columns,
                elementBytes: elementBytes(of: gate), of: node.output.name)
        }
        steps.append(
            MetalGraphStep(
                kernel: .fixed(kernel),
                bindings: [
                    source, MetalGraphStep.Binding(.buffer(weightBuffer), at: 1),
                    MetalGraphStep.Binding(.buffer(output), at: 2),
                ] + extra,
                payload: .gemm(
                    GEMMParams(
                        rows: UInt32(padded), columns: UInt32(columns), inner: UInt32(inner)),
                    weightOffset: weightOffset),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: columns.dividedRoundingUp(by: MetalKernel.tileEdge),
                    height: padded.dividedRoundingUp(by: MetalKernel.tileEdge), depth: 1),
                writes: [.buffer(output)]))
    }

    /// What a gated projection's epilogue multiplies its accumulator by, and
    /// what it writes instead of its own product.
    ///
    /// - Parameter gated: the activation node and the multiply node
    ///   ``MetalGraphFusion/Fold/Kind/gatedProjection`` named, in that order.
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` when
    ///   the plan names something this epilogue cannot evaluate. A refusal
    ///   rather than a silent unfused emission, because the plan has already
    ///   marked both nodes folded and nothing else would compute them.
    /// - Complexity: O(1).
    private static func gatedEpilogue(
        of gated: [GraphNode], product: String
    ) throws(EngineError) -> (gate: String, output: GraphValue)? {
        guard !gated.isEmpty else { return nil }
        guard gated.count == 2 else {
            throw EngineError.malformedField(
                "a gated projection folds an activation and a multiply, not \(gated.count) nodes")
        }
        let activation = gated[0]
        let multiply = gated[1]
        guard let gate = activation.inputs.first else {
            throw EngineError.malformedField("gate \(activation.output.name) reads nothing")
        }
        guard multiply.inputs.contains(product), multiply.inputs.contains(activation.output.name)
        else {
            throw EngineError.malformedField(
                "gated projection \(product) is not an operand of \(multiply.output.name)")
        }
        guard activation.operation == .silu else {
            throw EngineError.unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue,
                operation:
                    "\(activation.operation.rawValue) \(activation.output.name): this epilogue "
                    + "evaluates silu, compiled in rather than selected, because selecting costs "
                    + "a last-place difference against the kernel it replaces. The fold is "
                    + "declined for anything else — reaching this means the plan and the emitter "
                    + "disagree")
        }
        return (gate: gate, output: multiply.output)
    }

    /// Refuses a projection whose operand has no room for the padded rows its
    /// tiles cover.
    ///
    /// - Throws: ``EngineError/allocationTooLarge(requested:limit:)`` naming the
    ///   projection, which the planner reads as a request to split — so a shape
    ///   this rule does not fit falls back to the per-operation path rather than
    ///   corrupting a neighbouring activation.
    /// - Complexity: O(1).
    func roomForPaddedRows(
        _ source: MetalGraphStep.Source, rows: Int, width: Int, elementBytes: Int,
        of projection: String
    ) throws(EngineError) {
        guard case .buffer(let slot) = source, slot < buffers.count else { return }
        let needed = rows * width * elementBytes
        guard buffers[slot].buffer.length >= needed else {
            throw EngineError.allocationTooLarge(
                requested: needed, limit: buffers[slot].buffer.length)
        }
    }

    /// Unpacks a quantised weight matrix into a resident fp16 buffer, once.
    ///
    /// Runs its own submission, which is free here and only here: this is
    /// compile time, on the compile thread, and the alternative is encoding an
    /// unpack before every batched projection inside the region — which would
    /// re-read and re-write 268 MB for this model on every prefill chunk.
    ///
    /// - Throws: ``EngineError/unsupportedQuantisation(_:)`` for a packing no
    ///   kernel decodes, or
    ///   ``EngineError/allocationTooLarge(requested:limit:)`` when the unpacked
    ///   matrix will not fit — the region is then refused by name and the caller
    ///   keeps the per-operation path.
    /// - Complexity: O(*n* · *k*) once.
    private mutating func unpackedHalf(_ view: TensorView) throws(EngineError) -> Int {
        guard let packing = MetalPacking.of(view.quantisation) else {
            throw EngineError.unsupportedQuantisation(
                "no Metal kernel unpacks \(view.quantisation) for a batched projection")
        }
        let bytes = view.elementCount * TensorDataType.float16.byteWidth
        guard bytes <= allocationLimit else {
            throw EngineError.allocationTooLarge(requested: bytes, limit: allocationLimit)
        }
        guard residentByteCount + activationByteCount + bytes <= residentLimit else {
            throw EngineError.allocationTooLarge(
                requested: residentByteCount + activationByteCount + bytes, limit: residentLimit)
        }
        guard let result = context.emptyBuffer(byteCount: bytes) else {
            throw EngineError.allocationTooLarge(requested: bytes, limit: allocationLimit)
        }
        let planes = try siblingPlanes(of: view, needed: packing.hasSiblingPlanes)
        let units = packing.unitCount(forElements: view.elementCount)
        var parameters = DequantiseParams(
            unitCount: UInt32(units), weightOffset: 0,
            groupSize: UInt32(view.quantisation.blockElementCount), groupsPerRow: 0)

        var failure: EngineError?
        let wrapped: Void? = context.withDeviceBuffer(view.bytes) { packed, offset in
            parameters.weightOffset = UInt32(offset)
            failure = context.dispatch(
                packing.dequantiseHalf,
                threadgroups: units.dividedRoundingUp(
                    by: packing.dequantiseHalf.threadsPerThreadgroup)
            ) { encoder in
                encoder.setBuffer(packed, offset: 0, index: 0)
                encoder.setBuffer(result, offset: 0, index: 1)
                unsafe encoder.setBytes(
                    &parameters, length: MemoryLayout<DequantiseParams>.stride, index: 2)
                if let planes {
                    encoder.setBuffer(planes.scales, offset: 0, index: 3)
                    encoder.setBuffer(planes.biases, offset: 0, index: 4)
                }
            }
        }
        if let failure { throw failure }
        guard wrapped != nil else {
            throw refusal("could not wrap \(view.descriptor.name) as an MTLBuffer")
        }
        buffers.append(MetalBufferBox(result))
        residentByteCount += bytes
        return buffers.count - 1
    }

    /// The scale and bias planes MLX stores beside the weights.
    ///
    /// - Complexity: O(*n*) in group count.
    private func siblingPlanes(
        of view: TensorView, needed: Bool
    ) throws(EngineError) -> (scales: any MTLBuffer, biases: any MTLBuffer)? {
        guard needed else { return nil }
        guard let scaleBytes = view.scales, let biasBytes = view.biases,
            let scales = context.copiedBuffer(scaleBytes),
            let biases = context.copiedBuffer(biasBytes)
        else {
            throw EngineError.unsupportedQuantisation(
                "\(view.descriptor.name) is \(view.quantisation) and has no scale or bias plane")
        }
        return (scales, biases)
    }
}
