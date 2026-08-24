import BasaltCore
import Foundation

extension AMXBackend {
    /// `output = input · weightsᵀ (+ bias)`, in the layout documented on
    /// ``MatrixMultiplyRequest``.
    ///
    /// The weights are packed once per tensor and reused; only the activation
    /// panel is gathered per call. That split is why the coprocessor is worth
    /// reaching at all from an inference engine — the same kernel measured
    /// 1085.9 GFLOP/s packing both operands per call against 1184.0 with the
    /// weights already packed, at 2048 wide and K = 4096.
    ///
    /// Both operands enter the multiplier as fp16 and the accumulator is fp32,
    /// which is the only usable arrangement: the fp16-accumulate operation
    /// returns `2048.0` for `2049 + 1.0`.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for an output
    ///   that is not `m * n` fp32 elements,
    ///   ``EngineError/unsupportedQuantisation(_:)`` for weights that are not
    ///   dense fp16, ``EngineError/invalidShape(dimensions:)`` for an extent the
    ///   C entry point cannot index, or
    ///   ``EngineError/allocationTooLarge(requested:limit:)`` when the packing
    ///   scratch cannot be had.
    /// - Complexity: O(*m* · *n* · *k*) arithmetic on the coprocessor, plus
    ///   O(*m* · *k*) to gather the activations. The O(*n* · *k*) weight gather
    ///   is paid once per tensor, not once per call.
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
        guard request.weights.quantisation == .none(Self.kernelType) else {
            throw EngineError.unsupportedQuantisation(
                "the coprocessor multiplies f16 only, and these weights are "
                    + "\(request.weights.quantisation)")
        }
        // The C entry points index with `int`. Checked rather than assumed: a
        // 128k-token vocabulary at 8192 wide is well inside the range, but the
        // truncation that would follow a shape outside it is silent.
        guard let rows = Int32(exactly: shape.rows),
            let columns = Int32(exactly: shape.columns),
            let inner = Int32(exactly: shape.inner)
        else {
            throw EngineError.invalidShape(
                dimensions: [shape.inner, shape.columns, shape.rows])
        }

        // Both gathers happen on the calling thread, so the one worker is never
        // blocked staging operands it could be multiplying. Neither issues a
        // coprocessor word.
        let activations = try Self.activationFloat16(request.input)
        let panels = try packed.panels(
            for: request.weights, columns: shape.columns, inner: shape.inner)

        // `token.multiply` is the module's only call into the microkernel, and it
        // is spellable only from inside this closure — the token cannot be
        // constructed anywhere else and cannot escape.
        let produced = try AMXWorker.shared.run { token throws(EngineError) -> Data in
            try token.multiply(
                activations: activations, panels: panels,
                rows: rows, columns: columns, inner: inner)
        }

        output = try MutableTensor(dataType: .float32, shape: output.shape, bytes: produced)
        try addBias(request, to: &output)
    }

    /// Adds the bias row to every output row, on the host.
    ///
    /// Left out of the kernel for the reason the GPU backend leaves it out of
    /// its shaders: most transformer projections have no bias at all, and where
    /// there is one it is `n` values against the `n · k` weights the tile
    /// sequence just consumed.
    ///
    /// - Complexity: O(*m* · *n*).
    private func addBias(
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

    /// Copies `view` into a contiguous fp16 activation panel.
    ///
    /// An fp16 input is copied byte for byte and is therefore exact. Anything
    /// else is widened to fp32 by the shared decoder and then rounded, which is
    /// sound here and only here: the weights it will meet are fp16, so the
    /// product's precision was already bounded by them before the activation was
    /// touched. The weights themselves are never rounded — see
    /// ``AMXBackend/matrixMultiply(_:into:)``, which refuses them instead.
    ///
    /// - Complexity: O(*n*) in activation elements.
    static func activationFloat16(_ view: TensorView) throws(EngineError) -> Data {
        if view.quantisation == .none(.float16) { return view.bytes }
        var widened = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &widened)
        let values = try widened.toFloat32Array()
        var bytes = Data(count: values.count * TensorDataType.float16.byteWidth)
        unsafe bytes.withUnsafeMutableBytes { raw in
            let typed = unsafe raw.bindMemory(to: Float16.self)
            var span = unsafe typed.mutableSpan
            for index in 0..<values.count { span[index] = Float16(values[index]) }
        }
        return bytes
    }
}
