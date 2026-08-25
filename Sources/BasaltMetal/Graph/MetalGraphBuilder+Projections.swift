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
    mutating func emitMatmul(
        _ node: GraphNode, residual: GraphNode?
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
        let inputShape = try shape(of: node.inputs[0])
        let inner = inputShape.leadingDimension
        guard weights.shape.leadingDimension == inner, inner > 0 else {
            throw EngineError.shapeMismatch(
                expected: [inner], actual: [weights.shape.leadingDimension])
        }
        let rows = inputShape.elementCount / inner
        if rows == 1 {
            try emitGEMV(node, weights: weights, inner: inner, residual: residual)
        } else {
            try emitGEMM(node, weights: weights, inner: inner, rows: rows)
        }
    }

    // MARK: - One position

    /// One output row per simdgroup, eight rows per threadgroup — the kernel the
    /// per-operation path already runs, byte for byte.
    ///
    /// - Parameter residual: the ``GraphOperation/add`` node folded into this
    ///   projection, whose output this step writes instead of its own. See
    ///   ``MetalGraphFusion``.
    /// - Complexity: O(1) to encode.
    private mutating func emitGEMV(
        _ node: GraphNode, weights: TensorView, inner: Int, residual: GraphNode?
    ) throws(EngineError) {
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
        // The residual is bound before the output is allocated, so the pool
        // cannot hand this step's destination the buffer it is still reading.
        var hasResidual: UInt32 = 0
        if let residual {
            let addend = try Self.foldedAddend(of: residual, product: node.output.name)
            bindings.append(try binding(of: addend).at(6))
            hasResidual = 1
        }
        // Every kernel here declares buffer 6, and a Metal kernel that reads an
        // unbound buffer is undefined rather than zero — so it is always bound,
        // and the flag rather than the binding is what decides whether it is
        // read. The activation is the cheapest thing to point it at.
        if hasResidual == 0 { bindings.append(activationBinding.at(6)) }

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
                        hasResidual: hasResidual)),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: columns.dividedRoundingUp(by: MetalKernel.rowsPerThreadgroup),
                    height: 1, depth: 1),
                writes: [.buffer(destination)]))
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

    // MARK: - A batch of positions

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
    private mutating func emitGEMM(
        _ node: GraphNode, weights: TensorView, inner: Int, rows: Int
    ) throws(EngineError) {
        let padded = Self.paddedPositions(rows)
        let scheme = weights.quantisation
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
        let family: TiledGEMM
        let weightBuffer: Int
        var weightOffset: UInt32 = 0
        switch scheme {
        case .none(.float16):
            let wrapped = try wrap(weights)
            family = .float16Weights
            weightBuffer = wrapped.buffer
            weightOffset = UInt32(wrapped.offset)
        case .none(.float32):
            let wrapped = try wrap(weights)
            family = .float32
            weightBuffer = wrapped.buffer
            weightOffset = UInt32(wrapped.offset)
        default:
            // Unpacked into a buffer of its own, so the weights begin at zero
            // and the staging width turns only on the inner extent.
            family = .float16Weights
            weightBuffer = try unpackedHalf(weights)
        }
        let kernel = family.kernel(
            inner: inner, weightOffset: Int(weightOffset), rows: padded, columns: columns)

        let source = try binding(of: node.inputs[0]).at(0)
        let output = try activation(node.output)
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
        try roomForPaddedRows(source.source, rows: padded, width: inner, of: node.output.name)
        try roomForPaddedRows(.buffer(output), rows: padded, width: columns, of: node.output.name)
        steps.append(
            MetalGraphStep(
                kernel: .fixed(kernel),
                bindings: [
                    source, MetalGraphStep.Binding(.buffer(weightBuffer), at: 1),
                    MetalGraphStep.Binding(.buffer(output), at: 2),
                ],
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

    /// Refuses a projection whose operand has no room for the padded rows its
    /// tiles cover.
    ///
    /// - Throws: ``EngineError/allocationTooLarge(requested:limit:)`` naming the
    ///   projection, which the planner reads as a request to split — so a shape
    ///   this rule does not fit falls back to the per-operation path rather than
    ///   corrupting a neighbouring activation.
    /// - Complexity: O(1).
    private func roomForPaddedRows(
        _ source: MetalGraphStep.Source, rows: Int, width: Int, of projection: String
    ) throws(EngineError) {
        guard case .buffer(let slot) = source, slot < buffers.count else { return }
        let needed = rows * width * TensorDataType.float32.byteWidth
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
