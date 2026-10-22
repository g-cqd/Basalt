public import BasaltCore
import Foundation

extension AMXBackend {
    // output = input · weightsᵀ (+ bias). Both operands enter the multiplier as fp16 with an fp32 accumulator — the only usable arrangement, since the fp16-accumulate operation returns `2048.0` for `2049 + 1.0`.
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
        // The C entry points index with `int`; checked rather than assumed, because a shape outside Int32 range would otherwise truncate silently.
        guard let rows = Int32(exactly: shape.rows),
            let columns = Int32(exactly: shape.columns),
            let inner = Int32(exactly: shape.inner)
        else {
            throw EngineError.invalidShape(
                dimensions: [shape.inner, shape.columns, shape.rows])
        }

        // Both gathers run on the calling thread and issue no coprocessor word, so the one AMX worker is never blocked staging operands it could be multiplying.
        let activations = try Self.activationFloat16(request.input)
        let panels = try packed.panels(
            for: request.weights, columns: shape.columns, inner: shape.inner)

        // `token.multiply` is the module's only call into the microkernel and is spellable only inside this closure: the token cannot be constructed anywhere else and cannot escape.
        let produced = try AMXWorker.shared.run { token throws(EngineError) -> Data in
            try token.multiply(
                activations: activations, panels: panels,
                rows: rows, columns: columns, inner: inner)
        }

        output = try MutableTensor(dataType: .float32, shape: output.shape, bytes: produced)
        try addBias(request, to: &output)
    }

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
            for row in 0 ..< rows {
                for column in 0 ..< columns {
                    destination[row * columns + column] += values[column]
                }
            }
        }
    }

    // fp16 input is copied byte for byte, exactly; anything else is widened and rounded, which is sound only because the weights it will meet are fp16 and already bound the product's precision. Weights themselves are never rounded — `matrixMultiply` refuses them instead.
    static func activationFloat16(_ view: TensorView) throws(EngineError) -> Data {
        if view.quantisation == .none(.float16) { return view.bytes }
        var widened = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &widened)
        let values = try widened.toFloat32Array()
        var bytes = Data(count: values.count * TensorDataType.float16.byteWidth)
        unsafe bytes.withUnsafeMutableBytes { raw in
            let typed = unsafe raw.bindMemory(to: Float16.self)
            var span = unsafe typed.mutableSpan
            for index in 0 ..< values.count { span[index] = Float16(values[index]) }
        }
        return bytes
    }
}
