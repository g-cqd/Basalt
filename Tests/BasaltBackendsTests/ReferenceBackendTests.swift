import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// The oracle is only worth having if it is right, so it is tested harder than
/// anything it will later be used to check: against closed forms, against
/// shapes that are not multiples of anything, and at the degenerate ends where
/// an index calculation goes wrong quietly.
@Suite("Reference backend")
struct ReferenceBackendTests {
    private let sut = ReferenceBackend()

    private func multiply(
        _ input: TensorView, _ weights: TensorView, bias: TensorView? = nil
    ) throws -> [Float] {
        let request = try MatrixMultiplyRequest(input: input, weights: weights, bias: bias)
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try sut.matrixMultiply(request, into: &output)
        return try output.toFloat32Array()
    }

    // MARK: - Matrix multiplication

    @Test func `a matrix times the identity is the matrix`() throws {
        // The one case with an answer nobody has to compute: any indexing
        // error shows up as a permutation rather than as a small difference.
        let size = 5
        var identity = [Float](repeating: 0, count: size * size)
        for index in 0 ..< size { identity[index * size + index] = 1 }
        let values = TensorFixtures.values(count: 3 * size, seed: 1)

        let result = try multiply(
            try TensorFixtures.float32(values, shape: [size, 3]),
            try TensorFixtures.float32(identity, shape: [size, size]))
        #expect(result == values)
    }

    @Test func `a GEMV agrees with the dot products written out by hand`() throws {
        let input = try TensorFixtures.float32([1, 2, 3], shape: [3])
        // Two output rows of three weights each, innermost-first.
        let weights = try TensorFixtures.float32([1, 0, -1, 2, 2, 2], shape: [3, 2])
        let expected: [Float] = [-2, 12]
        #expect(try multiply(input, weights) == expected)
    }

    @Test func `a bias is added once per output column, not once per row`() throws {
        let input = try TensorFixtures.float32([1, 1, 1, 1], shape: [2, 2])
        let weights = try TensorFixtures.float32([1, 1, 1, 1], shape: [2, 2])
        let bias = try TensorFixtures.float32([10, 20], shape: [2])
        let expected: [Float] = [12, 22, 12, 22]
        #expect(try multiply(input, weights, bias: bias) == expected)
    }

    @Test(arguments: [1, 2, 3, 7, 13, 17, 31, 33, 63, 65])
    func `dimensions that are not multiples of any tile still multiply correctly`(
        size: Int
    ) throws {
        // Every fast backend blocks by 4, 8, 16, 32 or 64. The oracle must be
        // right at every remainder, since that is where the backends it checks
        // will be wrong.
        let inner = size
        let rows = max(1, size % 5)
        let columns = max(1, size % 7)
        let inputValues = TensorFixtures.values(count: rows * inner, seed: UInt64(size))
        let weightValues = TensorFixtures.values(count: columns * inner, seed: UInt64(size) + 99)

        let result = try multiply(
            try TensorFixtures.float32(inputValues, shape: [inner, rows]),
            try TensorFixtures.float32(weightValues, shape: [inner, columns]))

        #expect(result.count == rows * columns)
        let budget = Tolerance.float32DotProduct(terms: inner)
        for row in 0 ..< rows {
            for column in 0 ..< columns {
                var expected: Float = 0
                for index in 0 ..< inner {
                    expected +=
                        inputValues[row * inner + index]
                        * weightValues[column * inner + index]
                }
                #expect(
                    Tolerance.agree(result[row * columns + column], expected, relative: budget))
            }
        }
    }

    @Test func `a single-element multiply is a multiply`() throws {
        let result = try multiply(
            try TensorFixtures.float32([3], shape: [1]),
            try TensorFixtures.float32([4], shape: [1, 1]))
        #expect(result == [12])
    }

    @Test func `a zero-width reduction produces zeros, not garbage`() throws {
        // k = 0 is the empty sum, which is 0 by definition. An implementation
        // that reads one element anyway returns whatever was in the buffer.
        let input = try TensorFixtures.float32([], shape: [0, 2])
        let weights = try TensorFixtures.float32([], shape: [0, 3])
        let request = try MatrixMultiplyRequest(input: input, weights: weights)
        // The output shape comes from the operands' outer extents, not from
        // dividing their element counts — at k = 0 the division says nothing,
        // since a [0, 3] matrix and a [0, 7] one both hold no elements.
        #expect(request.outputShape.dimensions == [3, 2])
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try sut.matrixMultiply(request, into: &output)
        let expected = [Float](repeating: 0, count: 6)
        #expect(try output.toFloat32Array() == expected)
    }

    @Test func `an empty tensor multiplies to an empty result`() throws {
        let input = try TensorFixtures.float32([], shape: [4, 0])
        let weights = try TensorFixtures.float32(
            TensorFixtures.values(count: 8, seed: 3), shape: [4, 2])
        #expect(try multiply(input, weights).isEmpty)
    }

    @Test func `operands that disagree on the reduction length are refused`() throws {
        let input = try TensorFixtures.float32([1, 2, 3], shape: [3])
        let weights = try TensorFixtures.float32([1, 2, 3, 4], shape: [4, 1])
        #expect(throws: EngineError.shapeMismatch(expected: [3], actual: [4])) {
            try MatrixMultiplyRequest(input: input, weights: weights)
        }
    }

    @Test func `an output of the wrong size is refused rather than overrun`() throws {
        let input = try TensorFixtures.float32([1, 2], shape: [2])
        let weights = try TensorFixtures.float32([1, 2, 3, 4], shape: [2, 2])
        let request = try MatrixMultiplyRequest(input: input, weights: weights)
        var tooSmall = MutableTensor(dataType: .float32, shape: try TensorShape([1]))
        #expect(throws: EngineError.self) { try sut.matrixMultiply(request, into: &tooSmall) }
    }

    @Test func `fp16 operands land within what fp16 storage can represent`() throws {
        // The tolerance is a property of the fixture, not of the kernel: a
        // value stored as fp16 is already up to 2^-11 from the fp32 it came
        // from, and no arithmetic afterwards can recover it.
        let inner = 64
        let inputValues = TensorFixtures.values(count: inner, seed: 7)
        let weightValues = TensorFixtures.values(count: 2 * inner, seed: 8)

        let exact = try multiply(
            try TensorFixtures.float32(inputValues, shape: [inner]),
            try TensorFixtures.float32(weightValues, shape: [inner, 2]))
        let rounded = try multiply(
            try TensorFixtures.float16(inputValues, shape: [inner]),
            try TensorFixtures.float16(weightValues, shape: [inner, 2]))

        for index in 0 ..< exact.count {
            #expect(
                Tolerance.agree(
                    exact[index], rounded[index],
                    relative: 4 * Tolerance.float16Storage, absolute: 1e-3),
                "fp16 result \(rounded[index]) against fp32 \(exact[index])")
        }
    }

    @Test(arguments: [
        QuantisationScheme.q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_K, .q5_K, .q6_K
    ])
    func `every packing multiplies to what dequantising it first would give`(
        scheme: QuantisationScheme
    ) throws {
        // Dequantise-on-the-fly must agree exactly with dequantise-then-
        // multiply, since it is the same arithmetic in a different order. Any
        // difference here is an indexing bug, not rounding.
        let inner = scheme.blockElementCount * 2
        let columns = 3
        var packed = Data(
            count: try scheme.byteCount(forElements: inner * columns))
        // A deterministic bit pattern rather than zeros: an all-zero block
        // decodes to zeros whatever the layout, so it proves nothing. Bytes are
        // held below 0x40 so that whichever pair of them a block treats as an
        // fp16 scale is finite — the exponent field cannot reach all-ones — and
        // the test measures indexing rather than the fixture's luck.
        for index in 0 ..< packed.count {
            packed[index] = UInt8(truncatingIfNeeded: index &* 37 &+ 11) & 0x3F
        }
        let descriptor = try TensorDescriptor(
            name: "packed", shape: try TensorShape([inner, columns]), quantisation: scheme,
            dataOffset: 0)
        let weights = try TensorView(descriptor: descriptor, bytes: packed)

        var unpacked = MutableTensor(dataType: .float32, shape: weights.shape)
        try sut.dequantise(weights, into: &unpacked)
        let unpackedValues = try unpacked.toFloat32Array()
        #expect(unpackedValues.allSatisfy { $0.isFinite })

        let inputValues = TensorFixtures.values(count: inner, seed: 11)
        let input = try TensorFixtures.float32(inputValues, shape: [inner])
        let onTheFly = try multiply(input, weights)
        let afterwards = try multiply(
            input, try TensorFixtures.float32(unpackedValues, shape: [inner, columns]))
        #expect(onTheFly == afterwards)
    }
}
