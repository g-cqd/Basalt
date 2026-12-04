public import BasaltCore
import Metal

/// GPU-native MoE stacked-expert gather matrix multiply (`gather_mm_*`).
extension MetalBackend {
    /// Executes `output[token, slot] = experts[expertIndices[token, slot]] · input[token or pair]`
    /// in a single Metal dispatch over a 3D stacked expert tensor `[K, N, E]`.
    public func gatherMatrixMultiply(
        stackedWeights: TensorView,
        input: TensorView,
        expertIndices: [Int],
        topK: Int,
        inputIsPerPair: Bool = false
    ) throws(EngineError) -> MutableTensor {
        let dims = stackedWeights.shape.dimensions
        guard dims.count == 3 else {
            throw EngineError.invalidShape(dimensions: dims)
        }
        let innerCols = dims[0]
        let outRows = dims[1]
        let expertCount = dims[2]
        let tokens = expertIndices.count / Swift.max(topK, 1)
        guard topK > 0, tokens > 0, expertIndices.count == tokens * topK else {
            throw EngineError.invalidShape(dimensions: [tokens, topK, expertIndices.count])
        }
        for e in expertIndices where e < 0 || e >= expertCount {
            throw EngineError.shapeMismatch(expected: [expertCount], actual: [e])
        }
        let (kernel, rowStride) = try Self.gatherKernel(
            quantisation: stackedWeights.quantisation, innerCols: innerCols)
        let pso = context.pipeline(kernel)
        let params = makeGatherMMParams(
            tokens: tokens, topK: topK, outRows: outRows, innerCols: innerCols,
            rowStride: rowStride, inputIsPerPair: inputIsPerPair)
        return try dispatchGatherMM(
            pso: pso, weights: stackedWeights, input: try input.materialisedFloat32(),
            indices: expertIndices.map { UInt32($0) }, params: params)
    }

    static func gatherKernel(
        quantisation: QuantisationScheme, innerCols: Int
    ) throws(EngineError) -> (kernel: MetalKernel, rowStride: Int) {
        switch quantisation {
            case .none(.float32): (.gatherMMFloat32, innerCols * 4)
            case .none(.float16): (.gatherMMFloat16, innerCols * 2)
            case .q4_0: (.gatherMMQ4_0, (innerCols / 32) * 18)
            case .q8_0: (.gatherMMQ8_0, (innerCols / 32) * 34)
            case .q4_K: (.gatherMMQ4_K, (innerCols / 256) * 144)
            case .q5_K: (.gatherMMQ5_K, (innerCols / 256) * 176)
            case .q6_K: (.gatherMMQ6_K, (innerCols / 256) * 210)
            default:
                throw EngineError.unsupportedQuantisation(
                    "gather_mm supports f32/f16/q4_0/q8_0/q4_K/q5_K/q6_K, not \(quantisation)")
        }
    }

    private func makeGatherMMParams(
        tokens: Int, topK: Int, outRows: Int, innerCols: Int, rowStride: Int, inputIsPerPair: Bool
    ) -> GatherMMParams {
        GatherMMParams(
            tokens: UInt32(tokens), topK: UInt32(topK), outRows: UInt32(outRows),
            innerCols: UInt32(innerCols), expertStride: UInt64(rowStride * outRows),
            rowStride: UInt64(rowStride), inputStride: inputIsPerPair ? UInt32(topK) : 1,
            weightOffset: 0, routeStride: UInt32(topK))
    }

    private func dispatchGatherMM(
        pso: any MTLComputePipelineState, weights: TensorView, input: [Float],
        indices: [UInt32], params: GatherMMParams
    ) throws(EngineError) -> MutableTensor {
        let outPairs = Int(params.tokens * params.topK)
        let outRows = Int(params.outRows)
        let outBytes = outPairs * outRows * MemoryLayout<Float>.stride
        guard
            let wBuf = unsafe weights.bytes.withUnsafeBytes({ raw in
                unsafe context.device.makeBuffer(
                    bytes: raw.baseAddress!, length: Swift.max(weights.bytes.count, 4),
                    options: .storageModeShared)
            }),
            let inBuf = input.withUnsafeBytes({ raw in
                unsafe context.device.makeBuffer(
                    bytes: raw.baseAddress!,
                    length: Swift.max(input.count * MemoryLayout<Float>.stride, 4),
                    options: .storageModeShared)
            }),
            let idxBuf = indices.withUnsafeBytes({ raw in
                unsafe context.device.makeBuffer(
                    bytes: raw.baseAddress!,
                    length: Swift.max(indices.count * MemoryLayout<UInt32>.stride, 4),
                    options: .storageModeShared)
            }),
            let outBuf = context.device.makeBuffer(
                length: Swift.max(outBytes, 4), options: .storageModeShared),
            let cb = context.queue.makeCommandBuffer(),
            let enc = cb.makeComputeCommandEncoder()
        else {
            throw EngineError.allocationTooLarge(
                requested: weights.bytes.count + outBytes,
                limit: capabilities.maxAllocationBytes)
        }

        var localParams = params
        enc.setComputePipelineState(pso)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(inBuf, offset: 0, index: 1)
        enc.setBuffer(idxBuf, offset: 0, index: 2)
        enc.setBuffer(outBuf, offset: 0, index: 3)
        unsafe enc.setBytes(&localParams, length: MemoryLayout<GatherMMParams>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (outRows + 3) / 4, height: outPairs, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        var out = MutableTensor(
            dataType: .float32, shape: try TensorShape([outRows, outPairs]))
        let ptr = unsafe outBuf.contents().bindMemory(to: Float.self, capacity: outPairs * outRows)
        out.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< dst.count { dst[i] = unsafe ptr[i] }
        }
        return out
    }
}
