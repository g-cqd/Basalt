import BasaltCore
import Foundation
import Metal

/// A projection over a chunk of positions: the tiled `simdgroup_matrix` GEMM, the weights it multiplies, and what its epilogue does with the accumulator.
extension MetalGraphBuilder {
    /// The tiled `simdgroup_matrix` GEMM over a 64x64 output tile; `rows` is the chunk's position count, which the launch pads
    /// to the tile edge.
    /// The tiled `simdgroup_matrix` GEMM over a 64x64 output tile; `rows` is the chunk's position count, which the launch pads
    /// to the tile edge.
    mutating func emitGEMM(
        _ node: GraphNode, weights: TensorView, inner: Int, rows: Int, gatedBy gated: [GraphNode]
    ) throws(EngineError) {
        let padded = Self.paddedPositions(rows)
        let scheme = weights.quantisation
        #if canImport(MetalPerformanceShaders)
            if let minRows = MetalKernel.mpsPrefillMinimumRows,
                MetalKernel.readsPackedWeights == nil,
                rows >= minRows,
                try emitMPSPrefillGEMMIfEligible(
                    node, weights: weights, inner: inner, rows: rows, gatedBy: gated)
            {
                return
            }
        #endif
        let blockAlign: Int =
            switch scheme {
                case .q4_K, .q5_K, .q6_K, .tq1_0, .tq2_0: 256
                case .nvfp4: 64
                case .q8_0, .q4_0, .mxfp4: 32
                default: 0
            }
        // Prefer direct on-the-fly packed GEMM for q4_K / q6_K / q8_0 / q4_0 whenever inner aligns:
        // zero resident FP16 weight copies (saving 2–14 GB VRAM and compile latency) AND ~2.9 TFLOP/s on M3!
        let usePacked =
            blockAlign > 0 && inner % blockAlign == 0
            && (MetalKernel.readsPackedWeights ?? true)
            && MetalKernel.packedGEMM(for: scheme, narrow: false, gated: false) != nil
        if usePacked {
            return try emitPackedGEMM(
                node, weights: weights, inner: inner, rows: rows, gatedBy: gated)
        }
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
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
                family = .float32
                weightBuffer = wrapped.buffer
                weightOffset = UInt32(wrapped.offset)
            case .none(.bfloat16):
                let wrapped = try wrap(weights)
                let useNativeBF16 =
                    MetalKernel.preferNativeBFloatGEMM ?? context.hardwareTier.supportsNativeBFloatMMA
                family = narrow ? .bfloat16Activation : (useNativeBF16 ? .bfloat16NativeWeights : .bfloat16Weights)
                weightBuffer = wrapped.buffer
                weightOffset = UInt32(wrapped.offset)
            default:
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

        try appendGEMM(
            node, kernel: kernel, weights: (weightBuffer, weightOffset),
            extent: (inner, columns, rows), epilogue: epilogue)
    }

    /// The launch both GEMM families share: activation at 0, weights at 1, output at 2, the gate at 5, the shape and the
    /// weights' byte offset as the two constants.
    private mutating func appendGEMM(
        _ node: GraphNode, kernel: MetalKernel, weights: (buffer: Int, offset: UInt32),
        extent: (inner: Int, columns: Int, rows: Int), epilogue: (gate: String, output: GraphValue)?
    ) throws(EngineError) {
        let (inner, columns, rows) = extent
        let padded = Self.paddedPositions(rows)
        let tileRows = kernel.packedTileRows
        let source = try binding(of: node.inputs[0]).at(0)
        // Bound before the destination is allocated, so the pool cannot hand this step's output the buffer holding the gate it is still reading.
        var extra: [MetalGraphStep.Binding] = []
        if let gate = epilogue?.gate { extra.append(try binding(of: gate).at(5)) }
        let written = epilogue?.output ?? node.output
        let output = try activation(written)
        // Buffers must have room for `padded` rows, not just `rows` — unchecked, a mismatched shape would write past an activation and produce a fluent wrong answer.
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
                    source, MetalGraphStep.Binding(.buffer(weights.buffer), at: 1),
                    MetalGraphStep.Binding(.buffer(output), at: 2)
                ] + extra,
                payload: .gemm(
                    GEMMParams(
                        rows: UInt32(padded), columns: UInt32(columns), inner: UInt32(inner),
                        liveRows: UInt32(rows)),
                    weightOffset: weights.offset),
                payloadIndex: 3,
                threadgroups: MTLSize(
                    width: columns.dividedRoundingUp(by: MetalKernel.tileEdge),
                    height: padded.dividedRoundingUp(by: tileRows), depth: 1),
                writes: [.buffer(output)]))
    }

    /// A projection that decodes its weight tile from the checkpoint's blocks as it multiplies: no fp16 copy is made, so a
    /// model whose unpacked weights would not fit still compiles its prompt chunks.
    private mutating func emitPackedGEMM(
        _ node: GraphNode, weights: TensorView, inner: Int, rows: Int, gatedBy gated: [GraphNode]
    ) throws(EngineError) {
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
        let narrow = narrowing.isNarrow(node.inputs[0])
        let epilogue = try Self.gatedEpilogue(of: gated, product: node.output.name)
        let writtenName = epilogue?.output.name ?? node.output.name
        let narrowOutput = epilogue != nil && narrowing.isNarrow(writtenName)
        guard
            let kernel = MetalKernel.packedGEMM(
                for: weights.quantisation, narrow: narrow, gated: epilogue != nil,
                tall: MetalKernel.prefersTallPackedTile(for: weights.quantisation, rows: rows),
                narrowOutput: narrowOutput)
        else {
            throw refusal("matmul \(node.output.name): no packed GEMM reads \(weights.quantisation)")
        }
        let wrapped = try wrap(weights)
        try appendGEMM(
            node, kernel: kernel, weights: (wrapped.buffer, UInt32(wrapped.offset)),
            extent: (inner, columns, rows), epilogue: epilogue)
    }

    /// What a gated projection's epilogue multiplies its accumulator by, and what it writes instead of its own product.
    static func gatedEpilogue(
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

    /// Throws rather than lets an undersized buffer overflow into a neighbouring activation.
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
