import BasaltBackends
import BasaltCore
import Testing

@Suite("MPS mixed operands")
struct MPSMixedPrecisionTests {
    enum Route: CaseIterable { case matrix, graph }

    @Test(arguments: Route.allCases, [1, 2, 17])
    func `half weights never narrow float activations`(route: Route, rows: Int) throws {
        let backend: (any ComputeBackend)? =
            route == .matrix ? MPSFixtures.matrixBackend() : MPSFixtures.graphBackend()
        guard let backend else { return }
        let width = 5
        var weights = MutableTensor(dataType: .float16, shape: try TensorShape([width, width]))
        weights.withMutableSpan(of: Float16.self) { span in
            for index in 0 ..< width * width { span[index] = index / width == index % width ? 1 : 0 }
        }
        // Warm the identical shape with half activations: the executable cache must distinguish
        // activation precision, not just shape and weight precision.
        let halfInput = try MPSFixtures.tensor(rows: rows, columns: width, seed: 1)
        let warm = try MatrixMultiplyRequest(input: halfInput, weights: weights.view())
        var output = MutableTensor(dataType: .float32, shape: warm.outputShape)
        try backend.matrixMultiply(warm, into: &output)

        let values: [Float] = [Float(1).nextUp, 4095, 70000, 1e-8, -70000]
        var input = MutableTensor(dataType: .float32, shape: try TensorShape([width, rows]))
        input.withMutableSpan(of: Float.self) { span in
            for index in 0 ..< width * rows { span[index] = values[index % width] }
        }
        let request = try MatrixMultiplyRequest(input: input.view(), weights: weights.view())
        var expected = MutableTensor(dataType: .float32, shape: request.outputShape)
        try ReferenceBackend().matrixMultiply(request, into: &expected)
        try backend.matrixMultiply(request, into: &output)
        #expect(try output.toFloat32Array() == expected.toFloat32Array())
    }
}
