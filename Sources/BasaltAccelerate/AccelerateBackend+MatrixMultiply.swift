import BasaltCore
import CBasaltBNNS
import Foundation

extension AccelerateBackend {
    /// `output = input · weightsᵀ (+ bias)`, in the layout documented on
    /// ``MatrixMultiplyRequest``.
    ///
    /// BNNS is told to transpose the second operand rather than being handed a
    /// transposed copy, so a weight matrix is read in exactly the layout the
    /// model file stores it in and nothing is moved. Both precisions are real
    /// kernels rather than a kernel and a conversion, and both accumulate in
    /// fp32 — verified rather than assumed, by summing 2048 + 2047 ones through
    /// the fp16 path and getting exactly 4095 back.
    ///
    /// The one operand that may be copied is an activation whose element type is
    /// not the compute type, which is the same trade every backend here makes:
    /// activations are a row or a few, weights are megabytes.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for an output
    ///   that is not `m * n` fp32 elements,
    ///   ``EngineError/invalidShape(dimensions:)`` for an extent BNNS cannot
    ///   index, or ``EngineError/unsupportedOperation(backend:operation:)``
    ///   carrying the BNNS status when the framework refuses the shape.
    /// - Complexity: O(*m* · *n* · *k*) arithmetic; O(*n* · *k*) bytes read, in
    ///   place, once per call.
    public func matrixMultiply(
        _ request: MatrixMultiplyRequest, into output: inout MutableTensor
    ) throws(EngineError) {
        let shape = request.descriptor
        guard output.elementCount == shape.rows * shape.columns, output.dataType == .float32
        else {
            throw EngineError.shapeMismatch(
                expected: [shape.rows * shape.columns], actual: [output.elementCount])
        }
        guard shape.rows > 0, shape.columns > 0, shape.inner > 0 else { return }
        guard let rows = Int32(exactly: shape.rows),
            let columns = Int32(exactly: shape.columns),
            let inner = Int32(exactly: shape.inner)
        else {
            throw EngineError.invalidShape(
                dimensions: [shape.inner, shape.columns, shape.rows])
        }

        // fp16 only when *both* operands already are. Narrowing fp32 weights to
        // reach the faster kernel would be a precision claim made on the
        // caller's behalf, and the fp32 kernel is right there.
        let half = request.input.quantisation == .none(.float16)
            && request.weights.quantisation == .none(.float16)
        let activations = half
            ? try Self.materialise(request.input, as: .float16)
            : try Self.materialise(request.input, as: .float32)
        let weights = half
            ? request.weights.bytes
            : try Self.materialise(request.weights, as: .float32)

        var produced = Data(count: shape.rows * shape.columns * TensorDataType.float32.byteWidth)
        let status: Int32 = unsafe produced.withUnsafeMutableBytes { destination in
            unsafe activations.withUnsafeBytes { a in
                unsafe weights.withUnsafeBytes { b in
                    guard let a = a.baseAddress, let b = b.baseAddress,
                        let c = destination.baseAddress
                    else { return Int32(-1) }
                    let out = unsafe c.assumingMemoryBound(to: Float.self)
                    return half
                        ? unsafe basalt_bnns_matmul_f16(
                            a.assumingMemoryBound(to: Float16.self),
                            b.assumingMemoryBound(to: Float16.self),
                            out, rows, columns, inner)
                        : unsafe basalt_bnns_matmul_f32(
                            a.assumingMemoryBound(to: Float.self),
                            b.assumingMemoryBound(to: Float.self),
                            out, rows, columns, inner)
                }
            }
        }
        guard status == 0 else {
            throw EngineError.unsupportedOperation(
                backend: Self.backendIdentifier.rawValue,
                operation: "BNNSMatMul returned \(status) for \(shape.description)")
        }

        output = try MutableTensor(dataType: .float32, shape: output.shape, bytes: produced)
        try Self.addBias(request, to: &output)
    }

    /// Copies `view` into contiguous bytes of `type`, or hands back the bytes it
    /// already has when they are the right ones.
    ///
    /// The early return is what makes the weight operand zero-copy in the fp16
    /// case: a `Data` slice of a mapped file is returned as-is and BNNS reads
    /// the model's own pages.
    ///
    /// - Complexity: O(1) when the types already match, O(*n*) otherwise.
    static func materialise(
        _ view: TensorView, as type: TensorDataType
    ) throws(EngineError) -> Data {
        if view.quantisation == .none(type) { return view.bytes }
        var widened = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &widened)
        guard type == .float16 else { return widened.bytes }
        let values = try widened.toFloat32Array()
        var bytes = Data(count: values.count * TensorDataType.float16.byteWidth)
        unsafe bytes.withUnsafeMutableBytes { raw in
            let typed = unsafe raw.bindMemory(to: Float16.self)
            var span = unsafe typed.mutableSpan
            for index in 0..<values.count { span[index] = Float16(values[index]) }
        }
        return bytes
    }

    /// Adds the bias row to every output row.
    ///
    /// BNNS's matrix multiply takes no bias term — that belongs to a fully
    /// connected *layer*, which is a filter object with a lifecycle — so this is
    /// a pass over `m · n` values against the `n · k` weights just read.
    ///
    /// - Complexity: O(*m* · *n*).
    static func addBias(
        _ request: MatrixMultiplyRequest, to output: inout MutableTensor
    ) throws(EngineError) {
        guard let bias = request.bias else { return }
        var widened = MutableTensor(dataType: .float32, shape: bias.shape)
        try BlockDequantiser.dequantise(bias, into: &widened)
        let values = try widened.toFloat32Array()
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
