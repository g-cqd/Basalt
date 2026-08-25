import BasaltCore
import Foundation
import Metal

extension MetalBackend {
    /// `output = input · weightsᵀ (+ bias)`, in the layout documented on
    /// ``MatrixMultiplyRequest``.
    ///
    /// Two regimes, split on the one number that decides which roofline the
    /// operation sits on. A single input row is a decode step: bandwidth-bound
    /// at an arithmetic intensity near 0.5, so it runs a GEMV that decodes the
    /// packing in registers and never materialises a weight. More than one row
    /// is prefill: compute-bound, so it runs the tiled `simdgroup_matrix` GEMM,
    /// and a quantised weight matrix is unpacked once on the device and reused
    /// across every row rather than re-decoded per row.
    ///
    /// That asymmetry is the whole design. Unpacking is a fixed cost per weight
    /// and prefill amortises it over `m` rows, while decode has nothing to
    /// amortise it against — which is exactly why the CPU oracle, which unpacks
    /// either way, is *slower* in Q4_K than in fp32.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for an output
    ///   that is not `m * n` fp32 elements,
    ///   ``EngineError/unsupportedQuantisation(_:)`` for a packing no kernel
    ///   reads, or ``EngineError/allocationTooLarge(requested:limit:)`` when an
    ///   operand exceeds the device's single-allocation ceiling.
    /// - Complexity: O(*m* · *n* · *k*) arithmetic; O(*n* · *k*) bytes read, at
    ///   the weights' *packed* size.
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
        } else {
            try runGEMM(request, into: &output)
        }
        try addBias(request, to: &output)
    }

    /// Adds the bias row to every output row, on the host.
    ///
    /// Left off the GPU deliberately. Most transformer projections have no bias
    /// at all, and where there is one it is `n` values against the `n · k`
    /// weights the kernel just streamed — so folding it into the kernel would
    /// add a branch to the hot loop of every packing to save a pass over less
    /// than a thousandth of the bytes.
    ///
    /// - Complexity: O(*m* · *n*).
    private func addBias(
        _ request: MatrixMultiplyRequest, to output: inout MutableTensor
    ) throws(EngineError) {
        guard let bias = request.bias else { return }
        let values = try ReferenceMaterialiser.float32(bias)
        let columns = request.descriptor.columns
        let rows = request.descriptor.rows
        output.withMutableSpan(of: Float.self) { destination in
            for row in 0..<rows {
                for column in 0..<columns {
                    destination[row * columns + column] += values[column]
                }
            }
        }
    }
}

// MARK: - Decode

extension MetalBackend {
    /// One output row per simdgroup, eight rows per threadgroup.
    ///
    /// The weights are wrapped, never copied: a 3072x3072 Q4_K projection is 5.3
    /// MB of packed bytes that the GPU reads in place out of the same mapped
    /// pages the loader produced. The activations are copied, because they are
    /// one row and the copy buys guaranteed alignment.
    ///
    /// - Complexity: O(*n* · *k*) arithmetic, O(*n* · *k* · bpw / 8) bytes.
    fileprivate func runGEMV(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        let scheme = request.weights.quantisation
        let kernel = try gemvKernel(for: scheme)
        let stride = try Self.rowStride(of: scheme, inner: shape.inner)
        let activations = try Self.activationFloat32(request.input)
        let outputBytes = shape.columns * TensorDataType.float32.byteWidth

        let packing = MetalPacking.of(scheme)
        // The dense kernels consume one element per unit; the quantised ones
        // consume what four packed bytes decode to.
        let unitsPerRow = packing?.unitCount(forElements: shape.inner) ?? shape.inner
        let blockSize = Swift.max(scheme.blockElementCount, 1)
        var parameters = GEMVParams(
            columns: UInt32(shape.inner), rowCount: UInt32(shape.columns),
            rowStride: UInt32(stride), weightOffset: 0,
            unitsPerRow: UInt32(unitsPerRow), groupSize: UInt32(blockSize),
            groupsPerRow: UInt32(shape.inner / blockSize))
        let planes = try siblingPlanes(
            of: request.weights, needed: packing?.hasSiblingPlanes ?? false)

        var failure: EngineError?
        var produced: Data?
        let wrapped: Void? = context.withDeviceBuffer(request.weights.bytes) {
            weights, offset in
            guard let x = context.copiedBuffer(activations),
                let y = context.emptyBuffer(byteCount: outputBytes)
            else {
                failure = .allocationTooLarge(
                    requested: outputBytes, limit: capabilities.maxAllocationBytes)
                return
            }
            parameters.weightOffset = UInt32(offset)
            failure = context.dispatch(
                kernel,
                threadgroups: shape.columns.dividedRoundingUp(by: MetalKernel.rowsPerThreadgroup)
            ) { encoder in
                encoder.setBuffer(weights, offset: 0, index: 0)
                encoder.setBuffer(x, offset: 0, index: 1)
                encoder.setBuffer(y, offset: 0, index: 2)
                unsafe encoder.setBytes(
                    &parameters, length: MemoryLayout<GEMVParams>.stride, index: 3)
                if let planes {
                    encoder.setBuffer(planes.scales, offset: 0, index: 4)
                    encoder.setBuffer(planes.biases, offset: 0, index: 5)
                }
                // This path never folds a residual — `hasResidual` stays zero and
                // no kernel here reads the pointer — but every GEMV kernel
                // declares one, and an argument a kernel declares and a dispatch
                // leaves empty fails Metal's validation layer. The activation is
                // the cheapest thing to point it at, which is what a compiled
                // region does for the same reason. See
                // ``MetalKernel/gemvPlaceholderBufferIndices``.
                for index in MetalKernel.gemvPlaceholderBufferIndices {
                    encoder.setBuffer(x, offset: 0, index: index)
                }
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
        output = try MutableTensor(
            dataType: .float32, shape: output.shape, bytes: produced)
    }

    /// The GEMV kernel that reads `scheme` directly.
    ///
    /// - Complexity: O(1).
    private func gemvKernel(for scheme: QuantisationScheme) throws(EngineError) -> MetalKernel {
        if let packing = MetalPacking.of(scheme) { return packing.gemv }
        switch scheme {
        case .none(.float16): return .gemvFloat16
        case .none(.float32): return .gemvFloat32
        default:
            throw EngineError.unsupportedQuantisation("no Metal GEMV reads \(scheme)")
        }
    }
}

// MARK: - Prefill

extension MetalBackend {
    /// The tiled `simdgroup_matrix` GEMM, over a 64x64 output tile.
    ///
    /// A quantised weight matrix is unpacked to fp32 on the device first and the
    /// GEMM runs against that. It is the right trade at this shape and the wrong
    /// one at decode: the unpack is O(*n* · *k*) and is paid once, while the
    /// arithmetic it feeds is O(*m* · *n* · *k*), so the overhead falls as `1/m`
    /// and prefill is precisely where `m` is large. Doing the same thing at
    /// `m = 1` is the inversion this backend exists to remove.
    ///
    /// - Complexity: O(*m* · *n* · *k*) arithmetic; O(*n* · *k*) extra bytes for
    ///   the unpacked weights, which is why the allocation ceiling is checked.
    fileprivate func runGEMM(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        let scheme = request.weights.quantisation
        let outputBytes = shape.rows * shape.columns * TensorDataType.float32.byteWidth
        try checkAllocation(outputBytes)

        // fp16 weights keep the fp16 matrix path, which measured 1244 GFLOP/s
        // against 900 for the fp32 one on this GPU. Everything else — fp32
        // weights, and every packing once unpacked — takes the fp32 path.
        let useHalf = scheme == .none(.float16)
        let family: TiledGEMM = useHalf ? .float16 : .float32
        let activations =
            useHalf
            ? try Self.activationFloat16(request.input)
            : try Self.activationFloat32(request.input)

        var parameters = GEMMParams(
            rows: UInt32(shape.rows), columns: UInt32(shape.columns),
            inner: UInt32(shape.inner))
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

// MARK: - Activation staging

extension MetalBackend {
    /// Copies `view` into fp16, for the fp16 matrix path.
    ///
    /// Narrowing is safe here and only here: the weights this feeds are already
    /// fp16, so the product's precision is bounded by them and rounding the
    /// activation costs at most one unit in the last place of a factor that was
    /// going to be multiplied by an fp16 number anyway. The GEMV path never does
    /// this — it keeps activations fp32 throughout.
    ///
    /// - Complexity: O(*n*) in activation elements.
    static func activationFloat16(_ view: TensorView) throws(EngineError) -> Data {
        let values = try ReferenceMaterialiser.float32(view)
        var bytes = Data(count: values.count * TensorDataType.float16.byteWidth)
        unsafe bytes.withUnsafeMutableBytes { raw in
            let typed = unsafe raw.bindMemory(to: Float16.self)
            var span = unsafe typed.mutableSpan
            for index in 0..<values.count { span[index] = Float16(values[index]) }
        }
        return bytes
    }
}

/// Widens any tensor to fp32 on the host.
///
/// A free function rather than a method so both activation stagers share one
/// implementation and neither reaches into the other's extension.
enum ReferenceMaterialiser {
    /// - Complexity: O(*n*).
    static func float32(_ view: TensorView) throws(EngineError) -> [Float] {
        var buffer = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &buffer)
        return try buffer.toFloat32Array()
    }
}
