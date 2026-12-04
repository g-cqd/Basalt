public import BasaltCore
import Foundation
import Metal

extension MetalBackend {
    /// output = input · weightsᵀ (+ bias). One input row runs the register GEMV (bandwidth-bound, never materialises a weight); more than one runs the tiled GEMM (compute-bound, unpacking a quantised matrix once and reusing it across rows).
    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        guard output.elementCount == shape.rows * shape.columns,
            output.dataType == .float32
        else {
            throw EngineError.shapeMismatch(
                expected: [shape.rows * shape.columns], actual: [output.elementCount])
        }
        guard shape.rows > 0, shape.columns > 0 else { return }
        try checkAllocation(request.weights.bytes.count)

        if shape.rows == 1 {
            try runGEMV(request, into: &output)
        } else if shape.rows <= MetalKernel.skinnyMultiMaxBatch,
            request.weights.quantisation.isQuantised,
            let multiKernel = MetalKernel.skinnyMultiGEMV(
                for: request.weights.quantisation, inner: shape.inner)
        {
            try runSkinnyMultiGEMV(request, kernel: multiKernel, into: &output)
        } else {
            try runGEMM(request, into: &output)
        }
        try addBias(request, to: &output)
    }

    private func addBias(
        _ request: MatrixMultiplyRequest, to output: inout MutableTensor
    ) throws(EngineError) {
        guard let bias = request.bias else { return }
        let values = try ReferenceMaterialiser.float32(bias)
        let columns = request.descriptor.columns
        let rows = request.descriptor.rows
        output.withMutableSpan(of: Float.self) { destination in
            for row in 0 ..< rows {
                for column in 0 ..< columns {
                    destination[row * columns + column] += values[column]
                }
            }
        }
    }
}

extension MetalBackend {
    fileprivate func dispatchRowProjection(
        _ request: MatrixMultiplyRequest,
        outputBytes: Int,
        kernel: MetalKernel,
        into output: inout MutableTensor,
        encodeParameters: (any MTLComputeCommandEncoder, any MTLBuffer, Int) -> Void
    ) throws(EngineError) {
        let activations = try Self.activationFloat32(request.input)
        let columns = request.descriptor.columns
        var failure: EngineError?
        var produced: Data?
        let wrapped: Void? = context.withDeviceBuffer(request.weights.bytes) {
            weightBuffer, offset in
            guard let x = context.copiedBuffer(activations),
                let y = context.emptyBuffer(byteCount: outputBytes)
            else {
                failure = .allocationTooLarge(
                    requested: outputBytes, limit: capabilities.maxAllocationBytes)
                return
            }
            failure = context.dispatch(
                kernel,
                threadgroups: columns.dividedRoundingUp(by: kernel.rowsPerThreadgroup)
            ) { encoder in
                encoder.setBuffer(weightBuffer, offset: 0, index: 0)
                encoder.setBuffer(x, offset: 0, index: 1)
                encoder.setBuffer(y, offset: 0, index: 2)
                encodeParameters(encoder, x, offset)
            }
            guard failure == nil else { return }
            produced = unsafe Data(bytes: y.contents(), count: outputBytes)
        }
        if let failure { throw failure }
        guard wrapped != nil, let produced else {
            throw EngineError.unsupportedOperation(
                backend: Self.backendIdentifier.rawValue,
                operation: "could not wrap \(request.weights.descriptor.name) as an MTLBuffer")
        }
        output = try MutableTensor(dataType: .float32, shape: output.shape, bytes: produced)
    }

    fileprivate func runGEMV(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        let scheme = request.weights.quantisation
        let kernel = try gemvKernel(for: scheme)
        let stride = try Self.rowStride(of: scheme, inner: shape.inner)
        let outputBytes = shape.columns * TensorDataType.float32.byteWidth

        let packing = MetalPacking.of(scheme)
        let unitsPerRow = packing?.unitCount(forElements: shape.inner) ?? shape.inner
        let blockSize = Swift.max(scheme.blockElementCount, 1)
        var parameters = GEMVParams(
            columns: UInt32(shape.inner), rowCount: UInt32(shape.columns),
            rowStride: UInt32(stride), weightOffset: 0,
            unitsPerRow: UInt32(unitsPerRow), groupSize: UInt32(blockSize),
            groupsPerRow: UInt32(shape.inner / blockSize))
        let planes = try siblingPlanes(
            of: request.weights, needed: packing?.hasSiblingPlanes ?? false)

        try dispatchRowProjection(
            request, outputBytes: outputBytes, kernel: kernel, into: &output
        ) { encoder, x, offset in
            parameters.weightOffset = UInt32(offset)
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<GEMVParams>.stride, index: 3)
            if let planes {
                encoder.setBuffer(planes.scales, offset: 0, index: 4)
                encoder.setBuffer(planes.biases, offset: 0, index: 5)
            }
            // hasResidual stays zero here (never folded), but every GEMV kernel declares the residual buffer — an unbound declared argument fails Metal's validation layer, so the activation is bound as the cheapest placeholder.
            for index in MetalKernel.gemvPlaceholderBufferIndices {
                encoder.setBuffer(x, offset: 0, index: index)
            }
        }
    }

    /// Multi-position skinny-batch MMA (`M = 2..8`): reads every quantized weight block ONCE from DRAM
    /// without unpacking the weight matrix to FP32 — eliminates the 60–220 ms dequant+GEMM cliff on
    /// speculative head projections (`[vocab, M]`) and small-batch calls.
    fileprivate func runSkinnyMultiGEMV(
        _ request: MatrixMultiplyRequest, kernel: MetalKernel, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        let stride = try Self.rowStride(of: request.weights.quantisation, inner: shape.inner)
        let outputBytes = shape.rows * shape.columns * TensorDataType.float32.byteWidth
        var parameters = SkinnyGEMVParams(
            columns: UInt32(shape.inner), rowCount: UInt32(shape.columns),
            rowStride: UInt32(stride), weightOffset: 0, batch: UInt32(shape.rows))
        try dispatchRowProjection(
            request, outputBytes: outputBytes, kernel: kernel, into: &output
        ) { encoder, _, offset in
            parameters.weightOffset = UInt32(offset)
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<SkinnyGEMVParams>.stride, index: 3)
        }
    }

    private func gemvKernel(for scheme: QuantisationScheme) throws(EngineError) -> MetalKernel {
        if let packing = MetalPacking.of(scheme) { return packing.gemv }
        switch scheme {
            case .none(.float16): return .gemvFloat16
            case .none(.bfloat16): return .gemvBFloat16
            case .none(.float32): return .gemvFloat32
            default:
                throw EngineError.unsupportedQuantisation("no Metal GEMV reads \(scheme)")
        }
    }
}

extension MetalBackend {
    fileprivate func runGEMM(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        let scheme = request.weights.quantisation
        let outputBytes = shape.rows * shape.columns * TensorDataType.float32.byteWidth
        try checkAllocation(outputBytes)

        // The activations stay fp32 whatever the weights are: rounding them to half is an input rounding the caller did not ask for
        // (70000 becomes infinity, 4095.0005 loses its low digits, 1e-8 vanishes), and the weights alone being half does not license it.
        let family: TiledGEMM =
            (scheme == .none(.float16) || scheme == .none(.bfloat16))
            ? .float16WeightsFloatStaging : .float32
        let activations = try Self.activationFloat32(request.input)

        var parameters = GEMMParams(
            rows: UInt32(shape.rows), columns: UInt32(shape.columns),
            inner: UInt32(shape.inner), liveRows: UInt32(shape.rows))
        var weightOffset = UInt32(0)
        let tilesHigh = shape.rows.dividedRoundingUp(by: MetalKernel.tileEdge)
        let tilesWide = shape.columns.dividedRoundingUp(by: MetalKernel.tileEdge)

        var failure: EngineError?
        var produced: Data?

        /// Runs the GEMM against an already-bound weight buffer.
        func encode(weights: any MTLBuffer, offset: UInt32) {
            guard let a = context.copiedBuffer(activations),
                let c = context.emptyBuffer(byteCount: outputBytes)
            else {
                failure = .allocationTooLarge(
                    requested: outputBytes, limit: capabilities.maxAllocationBytes)
                return
            }
            weightOffset = offset
            let kernel = family.kernel(
                inner: shape.inner, weightOffset: Int(offset), rows: shape.rows,
                columns: shape.columns)
            failure = context.dispatch(kernel, tilesWide: tilesWide, tilesHigh: tilesHigh) {
                encoder in
                encoder.setBuffer(a, offset: 0, index: 0)
                encoder.setBuffer(weights, offset: 0, index: 1)
                encoder.setBuffer(c, offset: 0, index: 2)
                unsafe encoder.setBytes(
                    &parameters, length: MemoryLayout<GEMMParams>.stride, index: 3)
                unsafe encoder.setBytes(&weightOffset, length: MemoryLayout<UInt32>.stride, index: 4)
            }
            guard failure == nil else { return }
            produced = unsafe Data(bytes: c.contents(), count: outputBytes)
        }

        if scheme.isQuantised {
            encode(weights: try dequantisedBuffer(request.weights), offset: 0)
        } else if scheme == .none(.bfloat16) {
            let count = request.weights.elementCount
            var halfData = Data(count: count * 2)
            unsafe halfData.withUnsafeMutableBytes { dstRaw in
                let dst = unsafe dstRaw.bindMemory(to: Float16.self)
                unsafe request.weights.bytes.withUnsafeBytes { raw in
                    let src = unsafe raw.bindMemory(to: UInt16.self)
                    for i in 0 ..< count {
                        unsafe dst[i] = Float16(Float(bitPattern: UInt32(unsafe src[i]) << 16))
                    }
                }
            }
            guard let buf = context.copiedBuffer(halfData) else {
                throw EngineError.allocationTooLarge(
                    requested: count * 2, limit: capabilities.maxAllocationBytes)
            }
            encode(weights: buf, offset: 0)
        } else {
            let wrapped: Void? = context.withDeviceBuffer(request.weights.bytes) {
                weights, offset in
                encode(weights: weights, offset: UInt32(offset))
            }
            if wrapped == nil, failure == nil {
                failure = .unsupportedOperation(
                    backend: Self.backendIdentifier.rawValue,
                    operation: "could not wrap \(request.weights.descriptor.name) as an MTLBuffer")
            }
        }
        if let failure { throw failure }
        guard let produced else {
            throw EngineError.unsupportedOperation(
                backend: Self.backendIdentifier.rawValue,
                operation: "GEMM produced no output for \(shape.description)")
        }
        output = try MutableTensor(dataType: .float32, shape: output.shape, bytes: produced)
    }
}

enum ReferenceMaterialiser {
    static func float32(_ view: TensorView) throws(EngineError) -> [Float] {
        var buffer = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &buffer)
        return try buffer.toFloat32Array()
    }
}
