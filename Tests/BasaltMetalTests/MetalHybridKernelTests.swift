import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// Each hybrid kernel alone, against a scalar restatement of the specification, on random inputs and on the
/// inputs that break a careless recurrence.
///
/// **Tolerance.** Every comparison is `max|produced - expected| / max|expected|`, below ``tolerance`` (1e-5).
/// The kernels and the references do the same arithmetic in fp32; they differ in what a sum is associated as (a
/// lane's four products, then a simdgroup reduction, against one left-to-right loop), in fused multiply-add
/// contraction, and in the transcendental (`exp`, `log`) each platform's library rounds. Each of those is a few
/// units in the last place (6e-8) per operation; a 128-term sum and a recurrence of tens of tokens, whose state is
/// contractive (`|exp(g)| <= 1`), measured at most 4.8e-7 over every case here (the 33-token grouped delta rule).
/// 1e-5 leaves a margin of twenty and is still two orders of magnitude below what a wrong tap, a wrong head pairing or a missed decay produces (each moves an
/// output by a fraction of its own size).
@Suite("Hybrid kernels")
struct MetalHybridKernelTests {
    static let tolerance: Float = 1e-5

    private func random(_ count: Int, seed: UInt64, scale: Float = 1) -> [Float] {
        GraphFixtures.values(count: count, seed: seed, scale: scale)
    }

    // MARK: - Convolution

    struct ConvolutionCase: CustomTestStringConvertible, Sendable {
        let channels: Int
        let width: Int
        let tokens: Int
        let scale: Float
        var testDescription: String {
            "\(channels) channels, \(width) taps, \(tokens) tokens, activations of order \(scale)"
        }
    }

    static let convolutionCases = [
        ConvolutionCase(channels: 37, width: 4, tokens: 1, scale: 1),
        ConvolutionCase(channels: 37, width: 4, tokens: 2, scale: 1),
        ConvolutionCase(channels: 37, width: 4, tokens: 3, scale: 1),
        ConvolutionCase(channels: 6144, width: 4, tokens: 5, scale: 1),
        ConvolutionCase(channels: 129, width: 4, tokens: 70, scale: 1),
        ConvolutionCase(channels: 33, width: 2, tokens: 9, scale: 1),
        ConvolutionCase(channels: 33, width: 8, tokens: 11, scale: 1),
        // SiLU saturates both ways and the history carries the huge inputs forward.
        ConvolutionCase(channels: 64, width: 4, tokens: 6, scale: 3000)
    ]

    @Test(arguments: convolutionCases)
    func `the convolution and its history match the reference`(_ shape: ConvolutionCase) throws {
        guard let harness = HybridKernelHarness() else { return }
        let input = random(shape.tokens * shape.channels, seed: 1, scale: shape.scale)
        let taps = random(shape.channels * shape.width, seed: 2, scale: 0.7)
        let history = random((shape.width - 1) * shape.channels, seed: 3, scale: shape.scale)
        var expectedHistory = history
        let expected = HybridReference.convolve(
            input: input, taps: taps, history: &expectedHistory, channels: shape.channels,
            width: shape.width, tokens: shape.tokens)

        // The history sits at an offset inside a larger plane, as one block's does among many; the words around it
        // must come back untouched.
        let offset = 11
        let plane = [Float](repeating: -7, count: offset) + history + [Float](repeating: -9, count: 5)
        let state = harness.buffer(plane)
        let output = harness.buffer([Float](repeating: .nan, count: shape.tokens * shape.channels))
        try harness.run(
            .convolution,
            threadgroups: MTLSize(width: (shape.channels + 255) / 256, height: 1, depth: 1),
            buffers: [harness.buffer(input), harness.buffer(taps), state, output],
            parameters: ConvolutionParams(
                channels: UInt32(shape.channels), tokens: UInt32(shape.tokens),
                width: UInt32(shape.width), stateOffset: UInt32(offset)))

        let produced = harness.floats(output, count: expected.count)
        let after = harness.floats(state, count: plane.count)
        #expect(HybridKernelHarness.worstRelativeError(produced, expected) < Self.tolerance)
        #expect(Array(after[offset ..< (offset + history.count)]) == expectedHistory)
        #expect(Array(after[..<offset]) == [Float](repeating: -7, count: offset))
        #expect(Array(after[(offset + history.count)...]) == [Float](repeating: -9, count: 5))
    }

    // MARK: - L2 normalisation

    @Test(arguments: [(2, 128, 3), (3, 8, 1), (1, 5, 4), (16, 128, 17)])
    func `the per-head L2 norm matches the reference, the query alone scaled`(
        _ shape: (keyHeads: Int, dimension: Int, tokens: Int)
    ) throws {
        guard let harness = HybridKernelHarness() else { return }
        let heads = 2 * shape.keyHeads
        // A convolution output row is wider than the query and key it begins with: the value follows.
        let stride = heads * shape.dimension + 3 * shape.dimension
        let input = random(shape.tokens * stride, seed: 5, scale: 4)
        let epsilon: Float = 1e-6
        let queryScale = 1 / Float(shape.dimension).squareRoot()
        let expected = HybridReference.l2Normalise(
            input: input, inputStride: stride, heads: heads, keyHeads: shape.keyHeads,
            dimension: shape.dimension, tokens: shape.tokens, epsilon: epsilon,
            queryScale: queryScale)
        let output = harness.buffer([Float](repeating: .nan, count: expected.count))
        let units = shape.tokens * heads
        try harness.run(
            .l2Norm, threadgroups: MTLSize(width: (units + 7) / 8, height: 1, depth: 1),
            buffers: [harness.buffer(input), output],
            parameters: L2NormParams(
                headDimension: UInt32(shape.dimension), headCount: UInt32(heads),
                keyHeadCount: UInt32(shape.keyHeads), tokens: UInt32(shape.tokens),
                inputStride: UInt32(stride), outputStride: UInt32(heads * shape.dimension),
                epsilon: epsilon, queryScale: queryScale))
        let produced = harness.floats(output, count: expected.count)
        #expect(HybridKernelHarness.worstRelativeError(produced, expected) < Self.tolerance)
    }

    @Test
    func `a head of zeros normalises to zeros, not to NaN`() throws {
        guard let harness = HybridKernelHarness() else { return }
        let output = harness.buffer([Float](repeating: .nan, count: 16))
        try harness.run(
            .l2Norm, threadgroups: MTLSize(width: 1, height: 1, depth: 1),
            buffers: [harness.buffer([Float](repeating: 0, count: 16)), output],
            parameters: L2NormParams(
                headDimension: 8, headCount: 2, keyHeadCount: 1, tokens: 1, inputStride: 16,
                outputStride: 16, epsilon: 1e-6, queryScale: 0.5))
        #expect(harness.floats(output, count: 16).allSatisfy { $0 == 0 })
    }

    // MARK: - Delta rule

    struct DeltaCase: CustomTestStringConvertible, Sendable {
        let shape: HybridReference.Delta
        let tokens: Int
        var testDescription: String {
            "\(shape.keyHeads)/\(shape.valueHeads) heads, \(shape.keyDimension)x\(shape.valueDimension), "
                + "\(shape.grouped ? "grouped" : "tiled"), \(tokens) tokens"
        }
    }

    static let deltaCases = [
        DeltaCase(
            shape: .init(keyHeads: 2, valueHeads: 4, keyDimension: 8, valueDimension: 5, grouped: false), tokens: 1),
        DeltaCase(
            shape: .init(keyHeads: 2, valueHeads: 4, keyDimension: 8, valueDimension: 5, grouped: true), tokens: 7),
        DeltaCase(
            shape: .init(keyHeads: 3, valueHeads: 3, keyDimension: 12, valueDimension: 9, grouped: false), tokens: 16),
        DeltaCase(
            shape: .init(keyHeads: 16, valueHeads: 16, keyDimension: 128, valueDimension: 128, grouped: false),
            tokens: 1),
        DeltaCase(
            shape: .init(keyHeads: 16, valueHeads: 32, keyDimension: 128, valueDimension: 128, grouped: false),
            tokens: 13),
        DeltaCase(
            shape: .init(keyHeads: 4, valueHeads: 8, keyDimension: 128, valueDimension: 128, grouped: true), tokens: 33),
        DeltaCase(
            shape: .init(keyHeads: 1, valueHeads: 3, keyDimension: 100, valueDimension: 10, grouped: false), tokens: 4),
        // Past the 1024 tokens whose gates a threadgroup holds at once: the kernel walks it in two segments.
        DeltaCase(
            shape: .init(keyHeads: 2, valueHeads: 4, keyDimension: 8, valueDimension: 5, grouped: false), tokens: 1500)
    ]

    /// What a test may say about one run of the delta kernel: the inputs, and how to bend them.
    struct DeltaInputs {
        var qk: [Float]
        var conv: [Float]
        var beta: [Float]
        var alpha: [Float]
        var timeStepBias: [Float]
        var decayRate: [Float]
        var state: [Float]
        let convStride: Int
        let tokens: Int
    }

    private func deltaInputs(_ shape: HybridReference.Delta, tokens: Int, seed: UInt64) -> DeltaInputs {
        let keyWidth = shape.keyHeads * shape.keyDimension
        let valueWidth = shape.valueHeads * shape.valueDimension
        let stride = 2 * keyWidth + valueWidth
        let conv = random(tokens * stride, seed: seed, scale: 2)
        let heads = 2 * shape.keyHeads
        let qk = HybridReference.l2Normalise(
            input: conv, inputStride: stride, heads: heads, keyHeads: shape.keyHeads,
            dimension: shape.keyDimension, tokens: tokens, epsilon: 1e-6,
            queryScale: 1 / Float(shape.keyDimension).squareRoot())
        return DeltaInputs(
            qk: qk, conv: conv,
            beta: random(tokens * shape.valueHeads, seed: seed &+ 1, scale: 3),
            alpha: random(tokens * shape.valueHeads, seed: seed &+ 2, scale: 3),
            timeStepBias: random(shape.valueHeads, seed: seed &+ 3, scale: 1),
            decayRate: random(shape.valueHeads, seed: seed &+ 4, scale: 1).map { -abs($0) - 0.01 },
            state: random(shape.valueHeads * shape.valueDimension * shape.keyDimension, seed: seed &+ 5, scale: 0.5),
            convStride: stride, tokens: tokens)
    }

    /// Runs the kernel and the reference on `inputs`; returns the worst relative error of the output and of the
    /// state they leave behind.
    private func compareDelta(
        _ shape: HybridReference.Delta, _ inputs: DeltaInputs, harness: HybridKernelHarness
    ) throws -> (output: Float, state: Float) {
        var expectedState = inputs.state
        let expected = HybridReference.delta(
            shape, qk: inputs.qk, conv: inputs.conv, convStride: inputs.convStride,
            beta: inputs.beta, alpha: inputs.alpha, timeStepBias: inputs.timeStepBias,
            decayRate: inputs.decayRate, state: &expectedState, tokens: inputs.tokens)
        let offset = 6
        let plane = [Float](repeating: 0, count: offset) + inputs.state
        let state = harness.buffer(plane)
        let output = harness.buffer([Float](repeating: .nan, count: expected.count))
        try harness.run(
            .deltaRule,
            threadgroups: MTLSize(
                width: (shape.valueDimension + DeltaParams.rowsPerThreadgroup - 1) / DeltaParams.rowsPerThreadgroup,
                height: shape.valueHeads, depth: 1),
            buffers: [
                harness.buffer(inputs.qk), harness.buffer(inputs.conv), harness.buffer(inputs.beta),
                harness.buffer(inputs.alpha), harness.buffer(inputs.timeStepBias),
                harness.buffer(inputs.decayRate), state, output
            ],
            parameters: DeltaParams(
                keyHeadCount: UInt32(shape.keyHeads), valueHeadCount: UInt32(shape.valueHeads),
                keyHeadDimension: UInt32(shape.keyDimension),
                valueHeadDimension: UInt32(shape.valueDimension), tokens: UInt32(inputs.tokens),
                grouped: shape.grouped ? 1 : 0, stateOffset: UInt32(offset),
                valueStride: UInt32(inputs.convStride)))
        let produced = harness.floats(output, count: expected.count)
        let after = Array(harness.floats(state, count: plane.count)[offset...])
        // The words before the block's state are another block's, and must come back as they were.
        #expect(harness.floats(state, count: offset) == [Float](repeating: 0, count: offset))
        return (
            HybridKernelHarness.worstRelativeError(produced, expected),
            HybridKernelHarness.worstRelativeError(after, expectedState)
        )
    }

    @Test(arguments: deltaCases)
    func `the delta rule matches the reference on random inputs`(_ test: DeltaCase) throws {
        guard let harness = HybridKernelHarness() else { return }
        let inputs = deltaInputs(test.shape, tokens: test.tokens, seed: 40)
        let worst = try compareDelta(test.shape, inputs, harness: harness)
        #expect(worst.output < Self.tolerance, "output")
        #expect(worst.state < Self.tolerance, "state")
    }

    private static let adversarialShape = HybridReference.Delta(
        keyHeads: 2, valueHeads: 4, keyDimension: 128, valueDimension: 20, grouped: false)

    @Test
    func `a zero write strength leaves only the decay of the state`() throws {
        guard let harness = HybridKernelHarness() else { return }
        var inputs = deltaInputs(Self.adversarialShape, tokens: 9, seed: 50)
        // sigmoid(-1e4) underflows to exactly zero.
        inputs.beta = inputs.beta.map { _ in -1e4 }
        let worst = try compareDelta(Self.adversarialShape, inputs, harness: harness)
        #expect(worst.output < Self.tolerance)
        #expect(worst.state < Self.tolerance)
    }

    @Test
    func `a decay that underflows wipes the state without leaving NaN`() throws {
        guard let harness = HybridKernelHarness() else { return }
        var inputs = deltaInputs(Self.adversarialShape, tokens: 6, seed: 51)
        // softplus(30) * -50 = -1500: exp underflows to zero in fp32.
        inputs.alpha = inputs.alpha.map { _ in 30 }
        inputs.decayRate = inputs.decayRate.map { _ in -50 }
        let worst = try compareDelta(Self.adversarialShape, inputs, harness: harness)
        #expect(worst.output.isFinite && worst.output < Self.tolerance)
        #expect(worst.state.isFinite && worst.state < Self.tolerance)
    }

    @Test
    func `a pre-activation past the softplus guard is taken as it stands`() throws {
        guard let harness = HybridKernelHarness() else { return }
        var inputs = deltaInputs(Self.adversarialShape, tokens: 5, seed: 52)
        // alpha + bias above 20 takes the identity branch; a naive log(1 + exp(x)) would overflow at 89.
        inputs.alpha = inputs.alpha.map { _ in 95 }
        inputs.decayRate = inputs.decayRate.map { _ in -0.001 }
        let worst = try compareDelta(Self.adversarialShape, inputs, harness: harness)
        #expect(worst.output < Self.tolerance)
        #expect(worst.state < Self.tolerance)
    }

    @Test
    func `values and state of enormous magnitude stay finite and agree`() throws {
        guard let harness = HybridKernelHarness() else { return }
        var inputs = deltaInputs(Self.adversarialShape, tokens: 8, seed: 53)
        inputs.conv = inputs.conv.map { $0 * 1e6 }
        inputs.state = inputs.state.map { $0 * 1e5 }
        let worst = try compareDelta(Self.adversarialShape, inputs, harness: harness)
        #expect(worst.output < Self.tolerance)
        #expect(worst.state < Self.tolerance)
    }

    @Test
    func `a state of denormals decays to nothing on both sides`() throws {
        guard let harness = HybridKernelHarness() else { return }
        var inputs = deltaInputs(Self.adversarialShape, tokens: 3, seed: 54)
        inputs.state = inputs.state.map { $0 * Float.leastNonzeroMagnitude * 1e6 }
        inputs.conv = inputs.conv.map { $0 * 1e-30 }
        // A device may flush denormals; neither answer is then meaningful beyond "finite and negligible".
        let worst = try compareDelta(Self.adversarialShape, inputs, harness: harness)
        #expect(worst.output.isFinite)
        #expect(worst.state.isFinite)
    }

    // MARK: - Reshapes

    @Test(arguments: [(8, 4, 1), (3, 16, 5), (1, 7, 2)])
    func `the query and the gate come apart head by head`(
        _ shape: (heads: Int, dimension: Int, tokens: Int)
    ) throws {
        guard let harness = HybridKernelHarness() else { return }
        let input = random(shape.tokens * shape.heads * 2 * shape.dimension, seed: 60)
        for part in 0 ..< 2 {
            var expected: [Float] = []
            for slot in 0 ..< (shape.tokens * shape.heads) {
                let base = slot * 2 * shape.dimension + part * shape.dimension
                expected += input[base ..< (base + shape.dimension)]
            }
            let output = harness.buffer([Float](repeating: .nan, count: expected.count))
            try harness.run(
                .querySplit,
                threadgroups: MTLSize(width: (expected.count + 255) / 256, height: 1, depth: 1),
                buffers: [harness.buffer(input), output],
                parameters: SplitParams(
                    headDimension: UInt32(shape.dimension), headCount: UInt32(shape.heads),
                    tokens: UInt32(shape.tokens), part: UInt32(part)))
            #expect(harness.floats(output, count: expected.count) == expected, "part \(part)")
        }
    }

    @Test(arguments: [(8, 256, 64, 1), (2, 16, 8, 3), (3, 12, 12, 2), (4, 256, 64, 9)])
    func `a partial rotation turns the leading elements and leaves the rest`(
        _ shape: (heads: Int, dimension: Int, rotary: Int, tokens: Int)
    ) throws {
        guard let harness = HybridKernelHarness() else { return }
        let width = shape.heads * shape.dimension
        let input = random(shape.tokens * width, seed: 70, scale: 3)
        // Tables as the decoder fills them: full width, the angle of pair `p` at element `p` of each head's row.
        var cosine = [Float](repeating: 1, count: input.count)
        var sine = [Float](repeating: 0, count: input.count)
        for token in 0 ..< shape.tokens {
            for pair in 0 ..< (shape.rotary / 2) {
                let angle = Float(token + 3) * powf(10_000, -2 * Float(pair) / Float(shape.rotary))
                for head in 0 ..< shape.heads {
                    let base = (token * shape.heads + head) * shape.dimension
                    cosine[base + pair] = cosf(angle)
                    sine[base + pair] = sinf(angle)
                }
            }
        }
        var expected = input
        let half = shape.rotary / 2
        for slot in 0 ..< (shape.tokens * shape.heads) {
            let base = slot * shape.dimension
            for pair in 0 ..< half {
                let first = input[base + pair]
                let second = input[base + pair + half]
                expected[base + pair] = first * cosine[base + pair] - second * sine[base + pair]
                expected[base + pair + half] = second * cosine[base + pair] + first * sine[base + pair]
            }
        }
        let output = harness.buffer([Float](repeating: .nan, count: input.count))
        try harness.run(
            .partialRope,
            threadgroups: MTLSize(width: (input.count + 255) / 256, height: 1, depth: 1),
            buffers: [harness.buffer(input), harness.buffer(cosine), harness.buffer(sine), output],
            parameters: PartialRopeParams(
                headDimension: UInt32(shape.dimension), rotaryDimension: UInt32(shape.rotary),
                headCount: UInt32(shape.heads), tokenCount: UInt32(shape.tokens)))
        let produced = harness.floats(output, count: input.count)
        #expect(HybridKernelHarness.worstRelativeError(produced, expected) < Self.tolerance)
        // The tail of every head is copied, not rotated.
        for slot in 0 ..< (shape.tokens * shape.heads) {
            let base = slot * shape.dimension
            #expect(
                Array(produced[(base + shape.rotary) ..< (base + shape.dimension)])
                    == Array(input[(base + shape.rotary) ..< (base + shape.dimension)]))
        }
    }

    // MARK: - The state after the first token

    @Test
    func `the convolution saves its history after the chosen token, and still ends where it would`() throws {
        guard let harness = HybridKernelHarness() else { return }
        let (channels, width, tokens) = (40, 4, 3)
        let input = random(tokens * channels, seed: 81)
        let taps = random(channels * width, seed: 82)
        let history = random((width - 1) * channels, seed: 83)
        var afterFirst = history
        _ = HybridReference.convolve(
            input: Array(input[..<channels]), taps: taps, history: &afterFirst, channels: channels,
            width: width, tokens: 1)
        var atEnd = history
        _ = HybridReference.convolve(
            input: input, taps: taps, history: &atEnd, channels: channels, width: width, tokens: tokens)
        let state = harness.buffer(history)
        let saved = harness.buffer([Float](repeating: .nan, count: history.count))
        try harness.run(
            .convolution, threadgroups: MTLSize(width: 1, height: 1, depth: 1),
            buffers: [
                harness.buffer(input), harness.buffer(taps), state,
                harness.buffer([Float](repeating: 0, count: tokens * channels))
            ],
            parameters: ConvolutionParams(
                channels: UInt32(channels), tokens: UInt32(tokens), width: UInt32(width), stateOffset: 0,
                saveAfter: 0),
            extra: [(saved, 5)])
        #expect(harness.floats(saved, count: history.count) == afterFirst)
        #expect(harness.floats(state, count: history.count) == atEnd)
    }

    @Test
    func `the delta rule saves its matrices after the chosen token, and still ends where it would`() throws {
        guard let harness = HybridKernelHarness() else { return }
        let shape = HybridReference.Delta(
            keyHeads: 2, valueHeads: 4, keyDimension: 128, valueDimension: 20, grouped: false)
        let inputs = deltaInputs(shape, tokens: 3, seed: 90)
        var afterFirst = inputs.state
        _ = HybridReference.delta(
            shape, qk: inputs.qk, conv: inputs.conv, convStride: inputs.convStride, beta: inputs.beta,
            alpha: inputs.alpha, timeStepBias: inputs.timeStepBias, decayRate: inputs.decayRate,
            state: &afterFirst, tokens: 1)
        var atEnd = inputs.state
        _ = HybridReference.delta(
            shape, qk: inputs.qk, conv: inputs.conv, convStride: inputs.convStride, beta: inputs.beta,
            alpha: inputs.alpha, timeStepBias: inputs.timeStepBias, decayRate: inputs.decayRate,
            state: &atEnd, tokens: 3)
        let state = harness.buffer(inputs.state)
        let saved = harness.buffer([Float](repeating: .nan, count: inputs.state.count))
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: 4, keyHeadCount: 2, valueHeadCount: 4, keyHeadDimension: 128,
            valueHeadDimension: 20, valueHeadOrder: .tiled)
        try harness.run(
            .deltaRule,
            threadgroups: MTLSize(
                width: (20 + DeltaParams.rowsPerThreadgroup - 1) / DeltaParams.rowsPerThreadgroup, height: 4,
                depth: 1),
            buffers: [
                harness.buffer(inputs.qk), harness.buffer(inputs.conv), harness.buffer(inputs.beta),
                harness.buffer(inputs.alpha), harness.buffer(inputs.timeStepBias),
                harness.buffer(inputs.decayRate), state,
                harness.buffer([Float](repeating: 0, count: 3 * 4 * 20))
            ],
            parameters: DeltaParams(geometry: geometry, slot: 0, tokens: 3, saveAfter: 0),
            extra: [(saved, 9)])
        let savedValues = harness.floats(saved, count: inputs.state.count)
        #expect(HybridKernelHarness.worstRelativeError(savedValues, afterFirst) < Self.tolerance)
        #expect(
            HybridKernelHarness.worstRelativeError(
                harness.floats(state, count: inputs.state.count), atEnd) < Self.tolerance)
    }
}
