import BasaltBackends
import BasaltCore
import CBasaltBNNS
import Testing

@testable import BasaltAccelerate

@Suite("Accelerate mixed precision")
struct AccelerateMixedPrecisionTests {
    @Test func `mixed operand support is probed independently of the base backend`() {
        guard let backend = AccelerateFixtures.backend() else { return }
        #expect(backend.supportsMixedOperands == basalt_bnns_mixed_available())
        #expect(!AccelerateBackend(calibration: .appleM1, supportsMixedOperands: false).supportsMixedOperands)
    }

    @Test(arguments: AccelerateFixtures.shapes, [true, false])
    func `mixed descriptors and widened fallback preserve layout bias and fp32 activations`(
        shape: (rows: Int, columns: Int, inner: Int), mixed: Bool
    ) throws {
        let backend = AccelerateBackend(calibration: .appleM1, supportsMixedOperands: mixed)
        let left = AccelerateFixtures.values(rows: shape.rows, columns: shape.inner, seed: 1)
            .enumerated().map { $0.element + Float($0.offset % 7 + 1) / 16384 }
        let input = try input(left, rows: shape.rows, columns: shape.inner)
        let weights = try AccelerateFixtures.tensor(rows: shape.columns, columns: shape.inner, seed: 5)
        let bias = try AccelerateFixtures.tensor(rows: 1, columns: shape.columns, seed: 77)
        let request = try MatrixMultiplyRequest(input: input, weights: weights, bias: bias)
        var produced = MutableTensor(dataType: .float32, shape: request.outputShape)
        var expected = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &produced)
        try ReferenceBackend().matrixMultiply(request, into: &expected)
        let worst = AccelerateFixtures.backwardError(
            try produced.toFloat32Array(), against: try expected.toFloat32Array(),
            left: left, right: AccelerateFixtures.values(rows: shape.columns, columns: shape.inner, seed: 5),
            rows: shape.rows, columns: shape.columns, inner: shape.inner)
        #expect(worst < AccelerateFixtures.tolerance, "backward error \(worst), mixed \(mixed)")
    }

    @Test(arguments: [true, false])
    func `activations and output never round through half precision`(mixed: Bool) throws {
        let backend = AccelerateBackend(calibration: .appleM1, supportsMixedOperands: mixed)
        let values: [Float] = [1.000244140625, 4095, 1e10, -1e-10]
        let source = try input(values, rows: values.count, columns: 1)
        var weights = MutableTensor(dataType: .float16, shape: try TensorShape([1, 1]))
        weights.withMutableSpan(of: Float16.self) { $0[0] = 1 }
        let request = try MatrixMultiplyRequest(input: source, weights: weights.view())
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &output)
        #expect(try output.toFloat32Array() == values)
    }

    @Test func `mixed products accumulate beyond half precision`() throws {
        let count = 4095
        let source = try input([Float](repeating: 1, count: count), rows: 1, columns: count)
        var weights = MutableTensor(dataType: .float16, shape: try TensorShape([count, 1]))
        weights.withMutableSpan(of: Float16.self) { span in
            for index in 0 ..< span.count { span[index] = 1 }
        }
        let request = try MatrixMultiplyRequest(input: source, weights: weights.view())
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try AccelerateBackend(calibration: .appleM1, supportsMixedOperands: true)
            .matrixMultiply(request, into: &output)
        #expect(try output.toFloat32Array() == [4095])
    }

    private func input(_ values: [Float], rows: Int, columns: Int) throws -> TensorView {
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape([columns, rows]))
        tensor.withMutableSpan(of: Float.self) { span in
            for index in 0 ..< span.count { span[index] = values[index] }
        }
        return try tensor.view()
    }
}
