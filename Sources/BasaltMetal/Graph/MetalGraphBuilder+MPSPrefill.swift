import BasaltCore
import Foundation
import Metal

#if canImport(MetalPerformanceShaders)
    import MetalPerformanceShaders
#endif

/// Transient `dequantise_f16 + MPSMatrixMultiplication` prefill projections backed by a single shared device-private
/// FP16 weight scratch buffer across all layers.
extension MetalGraphBuilder {
    /// Returns a buffer slot backed by `context.sharedMPSWeightScratch` sized for at least `byteCount` bytes.
    mutating func mpsScratchSlot(byteCount: Int) -> Int? {
        if let existing = mpsWeightScratchSlot, buffers[existing].buffer.length >= byteCount {
            return existing
        }
        guard let box = context.sharedMPSWeightScratch(byteCount: byteCount) else { return nil }
        if let existing = mpsWeightScratchSlot {
            buffers[existing] = box
            return existing
        }
        buffers.append(box)
        let slot = buffers.count - 1
        mpsWeightScratchSlot = slot
        return slot
    }

    #if canImport(MetalPerformanceShaders)
        /// Emits `dequantise -> MPSMatrixMultiplication` (and optional `silu(gate) * up` epilogue) for large-M
        /// prefill projections using one shared device-private FP16 weight scratch buffer across all layers.
        mutating func emitMPSPrefillGEMMIfEligible(
            _ node: GraphNode, weights: TensorView, inner: Int, rows: Int, gatedBy gated: [GraphNode]
        ) throws(EngineError) -> Bool {
            let scheme = weights.quantisation
            guard let dequantInfo = Self.mpsDequantKernel(for: scheme, elements: weights.elementCount)
            else { return false }
            let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
            let scratchBytes = columns * inner * TensorDataType.float16.byteWidth
            guard scratchBytes <= allocationLimit,
                let scratchSlot = mpsScratchSlot(byteCount: scratchBytes)
            else { return false }

            let inputSlot = try resolveMPSHalfInput(
                name: node.inputs[0], rows: rows, inner: inner)
            guard let inputSlot else { return false }

            try emitMPSDequantiseStep(
                weights: weights, dequantInfo: dequantInfo, scratchSlot: scratchSlot)

            let epilogue = try Self.gatedEpilogue(of: gated, product: node.output.name)
            if let epilogue {
                try emitMPSGatedProjection(
                    inputSlot: inputSlot, scratchSlot: scratchSlot,
                    rows: rows, columns: columns, inner: inner, epilogue: epilogue)
                return true
            }
            let outSlot = try activation(node.output, padded: false)
            appendMPSMatMulStep(
                inputSlot: inputSlot, weightSlot: scratchSlot, outputSlot: outSlot,
                rows: rows, columns: columns, inner: inner)
            return true
        }

        private mutating func resolveMPSHalfInput(
            name: String, rows: Int, inner: Int
        ) throws(EngineError) -> Int? {
            let inputBinding = try binding(of: name)
            guard case .buffer(let rawSlot) = inputBinding.source else { return nil }
            if narrowing.isNarrow(name) { return rawSlot }
            let halfCount = rows * inner
            let castSlot = try take(byteCount: halfCount * TensorDataType.float16.byteWidth)
            steps.append(
                MetalGraphStep(
                    kernel: .fixed(.castFloat32ToHalf),
                    bindings: [
                        MetalGraphStep.Binding(.buffer(rawSlot), at: 0),
                        MetalGraphStep.Binding(.buffer(castSlot), at: 1)
                    ],
                    payload: .elementwise(
                        ElementwiseParams(
                            count: UInt32(halfCount), mode: 0, rowLength: UInt32(halfCount))),
                    payloadIndex: 3,
                    threadgroups: MTLSize(
                        width: halfCount.dividedRoundingUp(
                            by: MetalKernel.castFloat32ToHalf.threadsPerThreadgroup),
                        height: 1, depth: 1),
                    writes: [.buffer(castSlot)]))
            give(castSlot, releasedAt: level)
            return castSlot
        }

        private mutating func emitMPSDequantiseStep(
            weights: TensorView,
            dequantInfo: (kernel: MetalKernel, units: Int, threadgroups: Int),
            scratchSlot: Int
        ) throws(EngineError) {
            let wrapped = try wrap(weights)
            let params = DequantiseParams(
                unitCount: UInt32(dequantInfo.units),
                weightOffset: UInt32(wrapped.offset),
                groupSize: UInt32(weights.quantisation.blockElementCount),
                groupsPerRow: 0)
            steps.append(
                MetalGraphStep(
                    kernel: .fixed(dequantInfo.kernel),
                    bindings: [
                        MetalGraphStep.Binding(.buffer(wrapped.buffer), at: 0),
                        MetalGraphStep.Binding(.buffer(scratchSlot), at: 1)
                    ],
                    payload: .dequantise(params),
                    payloadIndex: 2,
                    threadgroups: MTLSize(width: dequantInfo.threadgroups, height: 1, depth: 1),
                    writes: [.buffer(scratchSlot)]))
        }

        private mutating func emitMPSGatedProjection(
            inputSlot: Int, scratchSlot: Int,
            rows: Int, columns: Int, inner: Int,
            epilogue: (gate: String, output: GraphValue)
        ) throws(EngineError) {
            let gateBinding = try binding(of: epilogue.gate)
            let upSlot = try take(byteCount: rows * columns * TensorDataType.float32.byteWidth)
            appendMPSMatMulStep(
                inputSlot: inputSlot, weightSlot: scratchSlot, outputSlot: upSlot,
                rows: rows, columns: columns, inner: inner)
            let outSlot = try activation(epilogue.output, padded: false)
            let outIsHalf = narrowing.isNarrow(epilogue.output.name)
            let count = rows * columns
            let fuseKernel: MetalKernel = outIsHalf ? .siluMulFloat32ToHalf : .elementwise
            let fuseMode: UInt32 = outIsHalf ? 0 : 6
            steps.append(
                MetalGraphStep(
                    kernel: .fixed(fuseKernel),
                    bindings: [
                        gateBinding.at(0),
                        MetalGraphStep.Binding(.buffer(upSlot), at: 1),
                        MetalGraphStep.Binding(.buffer(outSlot), at: 2)
                    ],
                    payload: .elementwise(
                        ElementwiseParams(
                            count: UInt32(count), mode: fuseMode, rowLength: UInt32(count))),
                    payloadIndex: 3,
                    threadgroups: MTLSize(
                        width: count.dividedRoundingUp(by: fuseKernel.threadsPerThreadgroup),
                        height: 1, depth: 1),
                    writes: [.buffer(outSlot)]))
            give(upSlot, releasedAt: level)
        }

        private mutating func appendMPSMatMulStep(
            inputSlot: Int, weightSlot: Int, outputSlot: Int,
            rows: Int, columns: Int, inner: Int
        ) {
            let spec = MetalGraphStep.MPSMatMulSpec(
                rows: rows, columns: columns, inner: inner,
                inputIsHalf: true, outputIsHalf: false,
                inputBuffer: inputSlot, weightBuffer: weightSlot, outputBuffer: outputSlot)
            steps.append(
                MetalGraphStep(
                    kernel: .mpsMatMul(spec),
                    bindings: [
                        MetalGraphStep.Binding(.buffer(inputSlot), at: 0),
                        MetalGraphStep.Binding(.buffer(weightSlot), at: 1),
                        MetalGraphStep.Binding(.buffer(outputSlot), at: 2)
                    ],
                    payload: .none, payloadIndex: 0,
                    threadgroups: MTLSize(width: 1, height: 1, depth: 1),
                    writes: [.buffer(outputSlot)]))
        }

        private static func mpsDequantKernel(
            for scheme: QuantisationScheme, elements: Int
        ) -> (kernel: MetalKernel, units: Int, threadgroups: Int)? {
            switch scheme {
                case .q6_K where elements.isMultiple(of: 256):
                    let blocks = elements / 256
                    return (.dequantiseQ6_KBlockHalf, blocks, blocks.dividedRoundingUp(by: 8))
                case .q4_K, .q5_K, .q8_0, .q4_0:
                    guard let packing = MetalPacking.of(scheme), !packing.hasSiblingPlanes else {
                        return nil
                    }
                    let units = packing.unitCount(forElements: elements)
                    return (
                        packing.dequantiseHalf, units,
                        units.dividedRoundingUp(by: packing.dequantiseHalf.threadsPerThreadgroup)
                    )
                default:
                    return nil
            }
        }
    #endif
}
