import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// The hybrid kernels composed into one block's recurrence, against the host oracle `GatedDeltaNet.run`, which is
/// what the per-operation path executes and what the compiled path must agree with.
///
/// The recurrence is fed the projections an ordinary matrix multiply would produce (here random, with the
/// magnitudes real activations have), and judged on the gated output it hands to the output projection and on the
/// convolution history and delta state it leaves behind. The tolerance is `MetalHybridKernelTests.tolerance`.
@Suite("Hybrid block recurrence")
struct MetalHybridBlockTests {
    struct BlockCase: CustomTestStringConvertible, Sendable {
        let keyHeads: Int
        let valueHeads: Int
        let keyDimension: Int
        let valueDimension: Int
        let order: ValueHeadOrder
        let tokens: Int
        /// Where to cut the tokens into separate submissions; empty runs them as one chunk.
        let chunks: [Int]
        var testDescription: String {
            "\(keyHeads)/\(valueHeads) heads, \(keyDimension)x\(valueDimension), \(order.rawValue), "
                + "\(tokens) tokens in chunks of \(chunks.isEmpty ? [tokens] : chunks)"
        }
    }

    static let cases = [
        BlockCase(keyHeads: 2, valueHeads: 4, keyDimension: 8, valueDimension: 6, order: .tiled, tokens: 7, chunks: []),
        BlockCase(
            keyHeads: 2, valueHeads: 4, keyDimension: 8, valueDimension: 6, order: .grouped, tokens: 7, chunks: [3, 4]),
        BlockCase(
            keyHeads: 2, valueHeads: 4, keyDimension: 8, valueDimension: 6, order: .tiled, tokens: 7,
            chunks: [1, 1, 1, 1, 1, 1, 1]),
        BlockCase(
            keyHeads: 3, valueHeads: 3, keyDimension: 12, valueDimension: 5, order: .tiled, tokens: 2, chunks: []),
        BlockCase(
            keyHeads: 16, valueHeads: 16, keyDimension: 128, valueDimension: 128, order: .tiled, tokens: 9,
            chunks: [1, 5, 3]),
        BlockCase(
            keyHeads: 16, valueHeads: 32, keyDimension: 128, valueDimension: 128, order: .tiled, tokens: 20, chunks: [])
    ]

    @Test(arguments: cases)
    func `the composed kernels agree with the oracle on output and state`(_ shape: BlockCase) throws {
        guard let harness = HybridKernelHarness() else { return }
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: 4, keyHeadCount: shape.keyHeads, valueHeadCount: shape.valueHeads,
            keyHeadDimension: shape.keyDimension, valueHeadDimension: shape.valueDimension,
            valueHeadOrder: shape.order)
        let channels = geometry.convolutionChannels
        let valueWidth = geometry.valueWidth
        let epsilon: Float = 1e-6
        let tokens = shape.tokens

        // Weights, as the file stores them: taps channel-major, the decay rate already negative.
        let storedTaps = GraphFixtures.values(count: channels * 4, seed: 1, scale: 0.6)
        var tapMajor = [Float](repeating: 0, count: channels * 4)
        for channel in 0 ..< channels {
            for tap in 0 ..< 4 { tapMajor[tap * channels + channel] = storedTaps[channel * 4 + tap] }
        }
        let bias = GraphFixtures.values(count: shape.valueHeads, seed: 2, scale: 1)
        let rate = GraphFixtures.values(count: shape.valueHeads, seed: 3, scale: 1).map { -abs($0) - 0.05 }
        let gain = GraphFixtures.values(count: shape.valueDimension, seed: 4, scale: 0.5).map { $0 + 1 }
        let oracle = GatedDeltaNet(
            geometry: geometry, epsilon: epsilon, convolutionTaps: tapMajor, timeStepBias: bias,
            decayRate: rate, normalisationGain: gain)

        let projections = GatedDeltaNet.Projections(
            mixed: GraphFixtures.values(count: tokens * channels, seed: 5, scale: 2),
            gate: GraphFixtures.values(count: tokens * valueWidth, seed: 6, scale: 2),
            beta: GraphFixtures.values(count: tokens * shape.valueHeads, seed: 7, scale: 2),
            alpha: GraphFixtures.values(count: tokens * shape.valueHeads, seed: 8, scale: 2))

        // The oracle starts from a non-zero state, so that the decay and the history are both exercised.
        let startConvolution = GraphFixtures.values(count: geometry.convolutionStateCount, seed: 9, scale: 1)
        let startDelta = GraphFixtures.values(count: geometry.deltaStateCount, seed: 10, scale: 0.3)
        var oracleConvolution = try tensor(startConvolution)
        var oracleDelta = try tensor(startDelta)
        let expected = try oracle.run(
            tokens: tokens, projections: projections, convolutionState: &oracleConvolution,
            deltaState: &oracleDelta)

        let device = DeviceBlock(
            harness: harness, geometry: geometry, taps: storedTaps, bias: bias, rate: rate, gain: gain,
            epsilon: epsilon, convolution: startConvolution, delta: startDelta)
        var produced: [Float] = []
        var first = 0
        for length in shape.chunks.isEmpty ? [tokens] : shape.chunks {
            produced += try device.run(
                projections: projections, tokens: first ..< (first + length))
            first += length
        }

        #expect(first == tokens)
        let output = HybridKernelHarness.worstRelativeError(produced, try expected.toFloat32Array())
        let convolution = HybridKernelHarness.worstRelativeError(
            device.convolutionState(), try oracleConvolution.toFloat32Array())
        let delta = HybridKernelHarness.worstRelativeError(
            device.deltaState(), try oracleDelta.toFloat32Array())
        #expect(output < MetalHybridKernelTests.tolerance, "gated output")
        #expect(convolution < MetalHybridKernelTests.tolerance, "convolution history")
        #expect(delta < MetalHybridKernelTests.tolerance, "delta state")
    }

    private func tensor(_ values: [Float]) throws -> MutableTensor {
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape([values.count]))
        tensor.withMutableSpan(of: Float.self) { span in
            for index in values.indices { span[index] = values[index] }
        }
        return tensor
    }
}

/// One block's recurrence on the device: the five kernels in order, over shared state buffers.
private struct DeviceBlock {
    let harness: HybridKernelHarness
    let geometry: LinearAttentionGeometry
    let epsilon: Float
    let taps: any MTLBuffer
    let bias: any MTLBuffer
    let rate: any MTLBuffer
    let gain: any MTLBuffer
    let convolution: any MTLBuffer
    let delta: any MTLBuffer

    init(
        harness: HybridKernelHarness, geometry: LinearAttentionGeometry, taps: [Float],
        bias: [Float], rate: [Float], gain: [Float], epsilon: Float, convolution: [Float],
        delta: [Float]
    ) {
        self.harness = harness
        self.geometry = geometry
        self.epsilon = epsilon
        self.taps = harness.buffer(taps)
        self.bias = harness.buffer(bias)
        self.rate = harness.buffer(rate)
        self.gain = harness.buffer(gain)
        self.convolution = harness.buffer(convolution)
        self.delta = harness.buffer(delta)
    }

    func convolutionState() -> [Float] {
        harness.floats(convolution, count: geometry.convolutionStateCount)
    }

    func deltaState() -> [Float] {
        harness.floats(delta, count: geometry.deltaStateCount)
    }

    func run(
        projections: GatedDeltaNet.Projections, tokens range: Range<Int>
    ) throws -> [Float] {
        let channels = geometry.convolutionChannels
        let valueWidth = geometry.valueWidth
        let heads = geometry.valueHeadCount
        let count = range.count
        func slice(_ values: [Float], width: Int) -> [Float] {
            Array(values[(range.lowerBound * width) ..< (range.upperBound * width)])
        }
        let mixed = harness.buffer(slice(projections.mixed, width: channels))
        let gate = harness.buffer(slice(projections.gate, width: valueWidth))
        let beta = harness.buffer(slice(projections.beta, width: heads))
        let alpha = harness.buffer(slice(projections.alpha, width: heads))
        let convolved = harness.buffer([Float](repeating: .nan, count: count * channels))
        let normalised = harness.buffer([Float](repeating: .nan, count: count * 2 * geometry.keyWidth))
        let raw = harness.buffer([Float](repeating: .nan, count: count * valueWidth))
        let scaled = harness.buffer([Float](repeating: .nan, count: count * valueWidth))
        let output = harness.buffer([Float](repeating: .nan, count: count * valueWidth))

        try harness.run(
            .convolution, threadgroups: MTLSize(width: (channels + 255) / 256, height: 1, depth: 1),
            buffers: [mixed, taps, convolution, convolved],
            parameters: ConvolutionParams(
                channels: UInt32(channels), tokens: UInt32(count),
                width: UInt32(geometry.convolutionWidth), stateOffset: 0))
        let normHeads = 2 * geometry.keyHeadCount
        try harness.run(
            .l2Norm,
            threadgroups: MTLSize(width: (count * normHeads + 7) / 8, height: 1, depth: 1),
            buffers: [convolved, normalised],
            parameters: L2NormParams(
                headDimension: UInt32(geometry.keyHeadDimension), headCount: UInt32(normHeads),
                keyHeadCount: UInt32(geometry.keyHeadCount), tokens: UInt32(count),
                inputStride: UInt32(channels), outputStride: UInt32(2 * geometry.keyWidth),
                epsilon: epsilon, queryScale: 1 / Float(geometry.keyHeadDimension).squareRoot()))
        try harness.run(
            .deltaRule,
            threadgroups: MTLSize(
                width: (geometry.valueHeadDimension + 7) / 8, height: heads, depth: 1),
            buffers: [normalised, convolved, beta, alpha, bias, rate, delta, raw],
            parameters: DeltaParams(
                keyHeadCount: UInt32(geometry.keyHeadCount), valueHeadCount: UInt32(heads),
                keyHeadDimension: UInt32(geometry.keyHeadDimension),
                valueHeadDimension: UInt32(geometry.valueHeadDimension), tokens: UInt32(count),
                grouped: geometry.valueHeadOrder == .grouped ? 1 : 0, stateOffset: 0,
                valueStride: UInt32(channels)))
        // The gated normalisation is two kernels that already existed: a per-head RMS norm with a gain, then
        // `silu(z) * normalised` as the elementwise kernel's gated mode.
        let rows = count * heads
        try harness.run(
            .rmsNorm, threadgroups: MTLSize(width: rows, height: 1, depth: 1),
            buffers: [raw, gain, scaled],
            parameters: NormParams(
                rowLength: UInt32(geometry.valueHeadDimension), rowCount: UInt32(rows), hasGain: 1,
                epsilon: epsilon))
        try harness.run(
            .elementwise,
            threadgroups: MTLSize(width: (count * valueWidth + 255) / 256, height: 1, depth: 1),
            buffers: [gate, scaled, output],
            parameters: ElementwiseParams(
                count: UInt32(count * valueWidth),
                mode: ElementwiseParams.Mode.siluGated.rawValue, rowLength: UInt32(count * valueWidth)))
        return harness.floats(output, count: count * valueWidth)
    }
}
