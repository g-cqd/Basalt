import BasaltCore
import Foundation
import Metal
import MetalPerformanceShaders

extension MPSMatrixBackend {
    /// `output = input · weightsᵀ (+ bias)`, in the layout documented on
    /// ``MatrixMultiplyRequest``.
    ///
    /// The weight matrix is described to MPS exactly as the model file stores it
    /// — `n` rows of `k`, row-major — and `transposeRight` does the rest, so
    /// nothing is transposed in memory and the buffer is a zero-copy wrap of the
    /// mapped pages. Activations are copied, because they are one row at decode
    /// and the copy buys alignment.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for an output
    ///   that is not `m * n` fp32 elements,
    ///   ``EngineError/unsupportedQuantisation(_:)`` for a packing with no
    ///   `MPSDataType`, ``EngineError/allocationTooLarge(requested:limit:)`` when
    ///   an operand exceeds the device's single-allocation ceiling, or
    ///   ``EngineError/unsupportedOperation(backend:operation:)`` carrying what
    ///   the driver refused.
    /// - Complexity: O(*m* · *n* · *k*) arithmetic; O(*n* · *k*) weight bytes,
    ///   read in place.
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
        guard let weightType = Self.dataType(of: request.weights.quantisation) else {
            throw EngineError.unsupportedQuantisation(
                "no MPSDataType for \(request.weights.quantisation)")
        }
        try checkAllocation(request.weights.bytes.count)

        // Activations are staged to the weights' precision. Narrowing an fp32
        // activation to meet fp16 weights is sound for the reason it always is
        // here: the product's precision was already bounded by the weights.
        let activations = try Self.materialise(request.input, as: weightType.element)
        let outputBytes = shape.rows * shape.columns * TensorDataType.float32.byteWidth
        try checkAllocation(outputBytes)

        var failure: EngineError?
        var produced: Data?
        let wrapped: Void? = context.withWeightBuffer(
            request.weights.bytes, offsetAlignment: weightType.byteWidth
        ) { buffer, offset in
            guard let left = context.copiedBuffer(activations),
                let result = context.emptyBuffer(byteCount: outputBytes)
            else {
                failure = .allocationTooLarge(
                    requested: outputBytes, limit: capabilities.maxAllocationBytes)
                return
            }
            let a = MPSMatrix(
                buffer: left,
                descriptor: MPSMatrixDescriptor(
                    rows: shape.rows, columns: shape.inner,
                    rowBytes: shape.inner * weightType.byteWidth, dataType: weightType.mps))
            let b = MPSMatrix(
                buffer: buffer, offset: offset,
                descriptor: MPSMatrixDescriptor(
                    rows: shape.columns, columns: shape.inner,
                    rowBytes: shape.inner * weightType.byteWidth, dataType: weightType.mps))
            let c = MPSMatrix(
                buffer: result,
                descriptor: MPSMatrixDescriptor(
                    rows: shape.rows, columns: shape.columns,
                    rowBytes: shape.columns * TensorDataType.float32.byteWidth,
                    dataType: .float32))
            // `transposeRight` is what makes the engine's layout contract free:
            // op(B) = Bᵀ turns `n` rows of `k` into the `k` x `n` a GEMM wants.
            let kernel = MPSMatrixMultiplication(
                device: context.device, transposeLeft: false, transposeRight: true,
                resultRows: shape.rows, resultColumns: shape.columns,
                interiorColumns: shape.inner, alpha: 1, beta: 0)
            guard let commands = context.queue.makeCommandBuffer() else {
                failure = .unsupportedOperation(
                    backend: Self.backendIdentifier.rawValue,
                    operation: "the queue refused a command buffer")
                return
            }
            kernel.encode(
                commandBuffer: commands, leftMatrix: a, rightMatrix: b, resultMatrix: c)
            commands.commit()
            commands.waitUntilCompleted()
            if let error = commands.error {
                failure = .unsupportedOperation(
                    backend: Self.backendIdentifier.rawValue,
                    operation: "\(shape.description) failed: \(error.localizedDescription)")
                return
            }
            produced = unsafe Data(bytes: result.contents(), count: outputBytes)
        }
        if let failure { throw failure }
        guard wrapped != nil, let produced else {
            throw EngineError.unsupportedOperation(
                backend: Self.backendIdentifier.rawValue,
                operation: "could not wrap \(request.weights.descriptor.name) as an MTLBuffer")
        }
        output = try MutableTensor(dataType: .float32, shape: output.shape, bytes: produced)
        try Self.addBias(request, to: &output)
    }

    /// Refuses a buffer the device cannot allocate in one piece.
    ///
    /// A real refusal rather than a restatement of "out of memory": the ceilings
    /// differ — 8.888 GiB in one allocation against a 13.00 GiB working set — and
    /// the caller's remedy is to split by rows, not to free something.
    ///
    /// - Complexity: O(1).
    func checkAllocation(_ byteCount: Int) throws(EngineError) {
        guard byteCount <= capabilities.maxAllocationBytes else {
            throw EngineError.allocationTooLarge(
                requested: byteCount, limit: capabilities.maxAllocationBytes)
        }
    }
}

/// The two precisions both Metal Performance Shaders backends read, and the
/// three spellings each of them needs.
///
/// `package` because ``BasaltMPSGraph`` maps the same schemes to the same
/// `MPSDataType` values and a second copy of this table is a second place for
/// fp16 to be mapped to fp32 by mistake.
package enum MPSElementType: Sendable {
    case float16
    case float32

    package var mps: MPSDataType { self == .float16 ? .float16 : .float32 }
    package var element: TensorDataType { self == .float16 ? .float16 : .float32 }
    package var byteWidth: Int { element.byteWidth }

    /// The type to run `scheme` at, or `nil` when there is no such kernel.
    package static func of(_ scheme: QuantisationScheme) -> MPSElementType? {
        switch scheme {
        case .none(.float16): .float16
        case .none(.float32): .float32
        default: nil
        }
    }
}

extension MPSMatrixBackend {
    /// The element type to run `scheme` at.
    static func dataType(of scheme: QuantisationScheme) -> MPSElementType? {
        MPSElementType.of(scheme)
    }

    /// Copies `view` into contiguous bytes of `type`, or hands back the bytes it
    /// already has when they are the right ones.
    ///
    /// - Complexity: O(1) when the types already match, O(*n*) otherwise.
    package static func materialise(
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

    /// Adds the bias row to every output row, on the host.
    ///
    /// `beta` and a preloaded result matrix could do it on the device, at the
    /// cost of a second buffer the size of the output and a broadcast that MPS
    /// does not offer for a row vector. Most transformer projections have no bias
    /// at all.
    ///
    /// - Complexity: O(*m* · *n*).
    package static func addBias(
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
