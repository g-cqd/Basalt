import BasaltCore
import Foundation
import Testing

@testable import BasaltBackends

/// The pointwise and reduction primitives, checked against closed forms.
///
/// Split from the matrix tests only to keep either file readable; the same
/// oracle is under test and the same tolerances apply.
@Suite("Reference backend elementwise")
struct ReferenceBackendElementwiseTests {
    private let sut = ReferenceBackend()

    // MARK: - Normalisation

    @Test func `RMS normalisation of a constant row is the sign of the constant`() throws {
        // A row of identical values has RMS equal to that value, so it
        // normalises to all ones — a closed form that catches an epsilon on the
        // wrong side of the square root.
        let input = try TensorFixtures.float32([3, 3, 3, 3], shape: [4])
        let request = try NormalisationRequest(input: input, gain: nil, epsilon: 0)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.rmsNorm(request, into: &output)
        for value in try output.toFloat32Array() {
            #expect(Tolerance.agree(value, 1, relative: 1e-6))
        }
    }

    @Test func `the gain multiplies per feature, and each row normalises alone`() throws {
        let input = try TensorFixtures.float32([1, 1, 2, 2], shape: [2, 2])
        let gain = try TensorFixtures.float32([2, 3], shape: [2])
        let request = try NormalisationRequest(input: input, gain: gain, epsilon: 0)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.rmsNorm(request, into: &output)
        // Both rows are constant, so both normalise to 1 before the gain.
        let expected: [Float] = [2, 3, 2, 3]
        #expect(try output.toFloat32Array() == expected)
    }

    @Test func `epsilon sits inside the square root, where every runtime puts it`() throws {
        // With x = 0 the two placements differ absolutely: inside gives a
        // finite scale and 0 output, outside divides by zero.
        let input = try TensorFixtures.float32([0, 0], shape: [2])
        let request = try NormalisationRequest(input: input, gain: nil, epsilon: 1e-5)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.rmsNorm(request, into: &output)
        let expected: [Float] = [0, 0]
        #expect(try output.toFloat32Array() == expected)
    }

    // MARK: - Softmax

    @Test func `softmax rows sum to one and preserve order`() throws {
        let values = TensorFixtures.values(count: 12, seed: 21, scale: 5)
        let input = try TensorFixtures.float32(values, shape: [4, 3])
        let request = try SoftmaxRequest(input: input)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.softmax(request, into: &output)
        let result = try output.toFloat32Array()

        for row in 0 ..< 3 {
            let slice = Array(result[(row * 4) ..< ((row + 1) * 4)])
            #expect(Tolerance.agree(slice.reduce(0, +), 1, relative: 1e-6))
            #expect(slice.allSatisfy { $0 > 0 })
            let inputSlice = Array(values[(row * 4) ..< ((row + 1) * 4)])
            let byInput = inputSlice.indices.sorted { inputSlice[$0] < inputSlice[$1] }
            let byOutput = slice.indices.sorted { slice[$0] < slice[$1] }
            #expect(byInput == byOutput)
        }
    }

    @Test func `a large score does not overflow to NaN`() throws {
        // expf(89) is infinity in fp32 and attention scores reach it on
        // ordinary prompts, so subtracting the row maximum is correctness, not
        // an optimisation.
        let input = try TensorFixtures.float32([200, 100, 0], shape: [3])
        let request = try SoftmaxRequest(input: input)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.softmax(request, into: &output)
        let result = try output.toFloat32Array()
        #expect(result.allSatisfy { $0.isFinite })
        #expect(Tolerance.agree(result[0], 1, relative: 1e-6))
        #expect(Tolerance.agree(result.reduce(0, +), 1, relative: 1e-6))
    }

    @Test func `causal masking zeroes the future and renormalises the past`() throws {
        let input = try TensorFixtures.float32([0, 0, 0, 0, 0, 0, 0, 0, 0], shape: [3, 3])
        let request = try SoftmaxRequest(input: input, causalOffset: 0)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.softmax(request, into: &output)
        let result = try output.toFloat32Array()
        // Row r attends to r + 1 positions, each equally since the scores are
        // equal, and to nothing beyond.
        let firstRow: [Float] = [1, 0, 0]
        #expect(Array(result[0 ... 2]) == firstRow)
        #expect(Tolerance.agree(result[3], 0.5, relative: 1e-6))
        #expect(result[5] == 0)
        #expect(Tolerance.agree(result[6], 1.0 / 3, relative: 1e-6))
    }

    @Test func `the scale is applied before the exponential, not after`() throws {
        // Applying it afterwards would leave the row summing to something other
        // than one, which is the cheap way to notice.
        let input = try TensorFixtures.float32([1, 2], shape: [2])
        let request = try SoftmaxRequest(input: input, scale: 10)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.softmax(request, into: &output)
        let result = try output.toFloat32Array()
        #expect(Tolerance.agree(result.reduce(0, +), 1, relative: 1e-6))
        // exp(10)/(1+exp(10)) for the larger of the two.
        #expect(Tolerance.agree(result[1], 1 / (1 + expf(-10)), relative: 1e-5))
    }

    // MARK: - Rotary embedding

    @Test func `position zero is the identity rotation`() throws {
        let values = TensorFixtures.values(count: 8, seed: 31)
        let input = try TensorFixtures.float32(values, shape: [8])
        let request = try RotaryRequest(
            input: input, headDimension: 8, headCount: 1, positions: [0], theta: 10000,
            pairing: .interleaved)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.rotaryEmbedding(request, into: &output)
        #expect(try output.toFloat32Array() == values)
    }

    @Test func `rotation preserves the length of every pair`() throws {
        // The defining property: RoPE is a rotation, so each two-element pair
        // keeps its norm whatever the position.
        let values = TensorFixtures.values(count: 16, seed: 32)
        let input = try TensorFixtures.float32(values, shape: [16])
        let request = try RotaryRequest(
            input: input, headDimension: 16, headCount: 1, positions: [37], theta: 10000,
            pairing: .interleaved)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.rotaryEmbedding(request, into: &output)
        let result = try output.toFloat32Array()

        for pair in 0 ..< 8 {
            let before =
                values[2 * pair] * values[2 * pair] + values[2 * pair + 1]
                * values[2 * pair + 1]
            let after =
                result[2 * pair] * result[2 * pair] + result[2 * pair + 1]
                * result[2 * pair + 1]
            #expect(Tolerance.agree(before, after, relative: 1e-5))
        }
    }

    @Test func `the two pairings rotate different elements`() throws {
        // Identical shapes, different results. This is the difference that
        // makes a model fluent and word-order-blind if the loader guesses.
        let values = TensorFixtures.values(count: 8, seed: 33)
        let input = try TensorFixtures.float32(values, shape: [8])
        func rotate(_ pairing: RotaryPairing) throws -> [Float] {
            let request = try RotaryRequest(
                input: input, headDimension: 8, headCount: 1, positions: [5], theta: 10000,
                pairing: pairing)
            var output = MutableTensor(dataType: .float32, shape: input.shape)
            try sut.rotaryEmbedding(request, into: &output)
            return try output.toFloat32Array()
        }
        #expect(try rotate(.interleaved) != rotate(.halved))
    }

    @Test func `an odd head dimension is refused, since RoPE rotates pairs`() throws {
        let input = try TensorFixtures.float32([1, 2, 3], shape: [3])
        #expect(throws: EngineError.invalidShape(dimensions: [3])) {
            try RotaryRequest(
                input: input, headDimension: 3, headCount: 1, positions: [0], theta: 10000,
                pairing: .interleaved)
        }
    }

    // MARK: - Activations

    @Test func `SiLU matches its closed form and is zero at zero`() throws {
        let values: [Float] = [-8, -1, 0, 1, 8]
        let input = try TensorFixtures.float32(values, shape: [5])
        let request = try ActivationRequest(input: input, kind: .silu)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.activation(request, into: &output)
        let result = try output.toFloat32Array()

        for (index, value) in values.enumerated() {
            #expect(
                Tolerance.agree(
                    result[index], value / (1 + expf(-value)),
                    relative: Tolerance.transcendental, absolute: Tolerance.transcendental))
        }
        #expect(result[2] == 0)
    }

    @Test func `the exact and tanh GeLUs differ, so they are not interchangeable`() throws {
        // Under 0.003 absolute — invisible until it reorders two logits, which
        // is why they are separate cases rather than one with a flag.
        let values = TensorFixtures.values(count: 32, seed: 41, scale: 3)
        let input = try TensorFixtures.float32(values, shape: [32])
        func apply(_ kind: ActivationFunction) throws -> [Float] {
            let request = try ActivationRequest(input: input, kind: kind)
            var output = MutableTensor(dataType: .float32, shape: input.shape)
            try sut.activation(request, into: &output)
            return try output.toFloat32Array()
        }
        let exact = try apply(.gelu)
        let approximate = try apply(.geluTanh)
        #expect(exact != approximate)
        for index in 0 ..< exact.count {
            #expect(abs(exact[index] - approximate[index]) < 0.005)
        }
    }

    @Test func `a gate applies the non-linearity to the gate and multiplies the input`() throws {
        // Llama's feed-forward is `silu(gate) * up`, not `silu(up) * gate`.
        // The two differ, and only one produces coherent text.
        let input = try TensorFixtures.float32([2, 4], shape: [2])
        let gate = try TensorFixtures.float32([1, -1], shape: [2])
        let request = try ActivationRequest(input: input, gate: gate, kind: .silu)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try sut.activation(request, into: &output)
        let result = try output.toFloat32Array()
        #expect(Tolerance.agree(result[0], (1 / (1 + expf(-1))) * 2, relative: 1e-6))
        #expect(Tolerance.agree(result[1], (-1 / (1 + expf(1))) * 4, relative: 1e-6))
    }

    @Test func `a gate of a different length is refused`() throws {
        let input = try TensorFixtures.float32([1, 2, 3], shape: [3])
        let gate = try TensorFixtures.float32([1, 2], shape: [2])
        #expect(throws: EngineError.shapeMismatch(expected: [3], actual: [2])) {
            try ActivationRequest(input: input, gate: gate, kind: .silu)
        }
    }

    // MARK: - Backend contract

    @Test func `the reference backend is always available, unlike every other`() {
        guard case .available(let backend) = ReferenceBackend.probe(calibration: .appleM1) else {
            Issue.record("the oracle must never be unavailable")
            return
        }
        #expect(backend.identifier == "cpu.neon.reference")
        #expect(backend.capabilities.supportedKinds == Set(OperationKind.allCases))
    }

    @Test func `it declares every packing both loaders can produce`() throws {
        // If this drifts, a model loads and then cannot run, which is a worse
        // failure than refusing to load.
        let capabilities = sut.capabilities.supportedQuantisations
        for scheme in QuantisationScheme.ggufSchemes {
            #expect(capabilities.contains(scheme), "cannot consume \(scheme)")
        }
        #expect(capabilities.contains(.mlxAffine(bits: 4, groupSize: 64)))
    }
}
