import BasaltBackends
import BasaltCore
import Testing

@testable import BasaltANE

import struct Foundation.Data

/// The acceptance gate: every region this backend compiles is checked against
/// the oracle before it is believed.
///
/// **A backend that is fast and wrong is worth less than no backend at all**,
/// because it is fast enough to be chosen and wrong in a way that reads as the
/// model being bad. So the numbers, not the shapes, decide whether this lands.
///
/// ### The metric, and why it is not per-element relative error
/// Error is measured as the largest absolute disagreement **divided by the
/// largest magnitude the oracle produced** — relative to the region's own
/// dynamic range, not to each element.
///
/// Per-element relative error is the wrong statistic for a chain of
/// reductions and would have been read here as a fault that is not one. A
/// fused block over these fixtures produces outputs spanning ±3.23 with a
/// worst disagreement of 0.048, which is 1.5% of the range and 4% of the one
/// element it lands on — because that element sits near a cancellation. The
/// values agree to three significant figures throughout and the RMS
/// disagreement is 0.015. Nothing is wrong; the denominator was.
///
/// ### The tolerance, and why it is that number
/// Every edge is fp16, whose relative epsilon is 2⁻¹¹ ≈ 4.88e-4. Accumulated
/// drift through a chain of reductions of total depth `k` runs at roughly
/// √k · ε: the feed-forward block reduces over 32, 32 and 64, so √128 · ε ≈
/// 5.5e-3, and the measured worst is 1.5e-2 — about 30 ulp of the output range,
/// which is what three chained fp16 matmuls cost.
///
/// ``tolerance`` is 3e-2, twice the measured worst. Loose enough not to be
/// flaky across shapes; tight enough to have teeth, which
/// ``the gate has teeth`` demonstrates rather than asserts. Every real fault
/// found while building this backend — the padded row stride, the alphabetical
/// surface binding, a transposed weight — moves this metric to order 1, thirty
/// times the bound.
@Suite("ANE numerical verification")
struct ANENumericalVerificationTests {
    /// Largest tolerated disagreement, as a fraction of the output's range.
    static let tolerance = 3e-2

    private func backend() throws -> ANEGraphBackend {
        guard let backend = ANEGraphBackend.probe(calibration: .appleM1).backend
            as? ANEGraphBackend
        else { throw EngineError.noBackendAvailable(operation: "ane.compiled") }
        return backend
    }

    /// Runs `graph` on the accelerator and on the oracle and returns the worst
    /// disagreement as a fraction of the oracle's output range.
    ///
    /// Inputs are given `[token][channel]`, the engine's convention, and
    /// transposed into the accelerator's `[1, C, 1, S]` on the way in.
    private func worstError(
        _ graph: ComputeGraph, inputs: [String: [[Double]]]
    ) async throws -> Double {
        let compiled = try await backend().compile(graph)

        var accelerated: [String: MutableTensor] = [:]
        for output in graph.outputs {
            accelerated[output.name] = MutableTensor(
                dataType: .float32, shape: output.shape)
        }
        var views: [String: TensorView] = [:]
        for input in graph.inputs {
            guard let matrix = inputs[input.name] else { continue }
            views[input.name] = try Self.channelMajorView(matrix, name: input.name)
        }
        try compiled.execute(inputs: views, outputs: &accelerated)

        let expected = try ReferenceGraphEvaluator().evaluate(graph, inputs: inputs)
        var worst = 0.0
        for output in graph.outputs {
            guard let want = expected[output.name], let got = accelerated[output.name] else {
                throw EngineError.missingTensor(name: output.name)
            }
            let channels = want.first?.count ?? 0
            let produced = try got.toFloat32Array()
            var largestReference = 0.0
            var largestError = 0.0
            for token in want.indices {
                for channel in 0..<channels {
                    // The accelerator writes channel-major: [c][s]. Reading this
                    // as [s][c] is the transposition mistake the whole harness
                    // exists to make impossible to ship.
                    let actual = Double(produced[channel * want.count + token])
                    let reference = want[token][channel]
                    largestReference = Swift.max(largestReference, Swift.abs(reference))
                    largestError = Swift.max(largestError, Swift.abs(actual - reference))
                }
            }
            worst = Swift.max(worst, largestError / Swift.max(largestReference, 1e-6))
        }
        return worst
    }

    /// Packs `[token][channel]` into the accelerator's `[1, C, 1, S]` fp16
    /// layout — the transpose every real caller has to do.
    static func channelMajorView(
        _ matrix: [[Double]], name: String
    ) throws -> TensorView {
        let sequence = matrix.count
        let channels = matrix.first?.count ?? 0
        var data = Data(capacity: channels * sequence * 2)
        for channel in 0..<channels {
            for token in 0..<sequence {
                let pattern = Float16(matrix[token][channel]).bitPattern
                data.append(UInt8(truncatingIfNeeded: pattern))
                data.append(UInt8(truncatingIfNeeded: pattern >> 8))
            }
        }
        let descriptor = try TensorDescriptor(
            name: name, shape: try GraphFixtures.channelSequence(
                channels: channels, sequence: sequence),
            quantisation: .none(.float16), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: data)
    }

    /// Deterministic, well-conditioned activations: bounded, mixed sign, and
    /// exactly representable in fp16 so the input itself contributes no error.
    static func activations(sequence: Int, channels: Int) -> [[Double]] {
        (0..<sequence).map { token in
            (0..<channels).map { channel in
                Double((token &* 7 &+ channel &* 3) % 17 - 8) / 4
            }
        }
    }

    // MARK: - Per-operation

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: [
        GraphOperation.identity, .relu, .sigmoid, .tanh, .gelu, .silu, .absolute,
    ])
    func `each unary matches the oracle`(operation: GraphOperation) async throws {
        let graph = try GraphFixtures.singleNode(operation, channels: 32, sequence: 16)
        let error = try await worstError(
            graph, inputs: ["x": Self.activations(sequence: 16, channels: 32)])
        #expect(error < Self.tolerance, "\(operation.rawValue) drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: [
        GraphOperation.add, .subtract, .multiply,
    ])
    func `each binary matches the oracle`(operation: GraphOperation) async throws {
        let shape = try GraphFixtures.channelSequence(channels: 32, sequence: 16)
        let graph = ComputeGraph(
            name: "binary",
            inputs: [GraphFixtures.value("x", shape), GraphFixtures.value("z", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: operation, inputs: ["x", "z"],
                    output: GraphFixtures.value("y", shape))
            ])
        let error = try await worstError(
            graph,
            inputs: [
                "x": Self.activations(sequence: 16, channels: 32),
                "z": Self.activations(sequence: 16, channels: 32).map { $0.reversed() },
            ])
        #expect(error < Self.tolerance, "\(operation.rawValue) drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a normalisation matches the oracle, including its axis`() async throws {
        // The test that catches normalising across tokens instead of across
        // channels. That mistake is invisible in the shapes and produces a model
        // that is fluent and says nothing.
        let graph = try GraphFixtures.singleNode(
            .rmsNorm, inputs: ["x", "g"],
            attributes: GraphAttributes(epsilon: 1e-5),
            constants: ["g": try Self.gain(count: 32)],
            channels: 32, sequence: 16)
        let error = try await worstError(
            graph, inputs: ["x": Self.activations(sequence: 16, channels: 32)])
        #expect(error < Self.tolerance, "rmsNorm drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a projection matches the oracle, including its weight orientation`() async throws {
        // The test that catches a transposed weight. The accelerator's kernel is
        // [Cout, Cin, 1, 1] and the engine stores n rows of k; if those are not
        // the same bytes in the same order, this fails by orders of magnitude.
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"],
            constants: ["w": try Self.weights(outputs: 48, inputs: 32)],
            channels: 32, sequence: 16, outputChannels: 48)
        let error = try await worstError(
            graph, inputs: ["x": Self.activations(sequence: 16, channels: 32)])
        #expect(error < Self.tolerance, "matmul drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a softmax matches the oracle`() async throws {
        let graph = try GraphFixtures.singleNode(
            .softmax, attributes: GraphAttributes(scale: 0.25), channels: 32, sequence: 16)
        let error = try await worstError(
            graph, inputs: ["x": Self.activations(sequence: 16, channels: 32)])
        #expect(error < Self.tolerance, "softmax drifted by \(error)")
    }

    // MARK: - Whole regions

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a fused feed-forward block matches the oracle`() async throws {
        // Seven nodes, three chained projections, a normalisation, a gated
        // non-linearity and a residual, all in one dispatch. This is the
        // acceptance gate for the thing the backend exists to do.
        let graph = try TransformerBlockFixture.graph(
            channels: 32, hidden: 64, sequence: 16)
        let error = try await worstError(
            graph, inputs: ["x": Self.activations(sequence: 16, channels: 32)])
        #expect(error < Self.tolerance, "the fused block drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a multi-output region matches the oracle on every output`() async throws {
        // Also the regression test for surface binding: the outputs are q, k, v
        // and the hardware binds them k, q, v. Bound by declaration order this
        // fails on two of the three.
        let graph = try TransformerBlockFixture.attentionProjections(
            channels: 32, sequence: 16)
        let error = try await worstError(
            graph, inputs: ["x": Self.activations(sequence: 16, channels: 32)])
        #expect(error < Self.tolerance, "the projections drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: [1, 3, 16, 32])
    func `a decode-shaped region matches the oracle`(sequence: Int) async throws {
        // One token wide is the shape the engine spends its life in, and the one
        // where the padded row stride and the dense layout diverge. Before the
        // stride was handled, `sequence: 1` returned garbage from a region that
        // reported success.
        let graph = try TransformerBlockFixture.graph(
            channels: 32, hidden: 64, sequence: sequence)
        let error = try await worstError(
            graph, inputs: ["x": Self.activations(sequence: sequence, channels: 32)])
        #expect(error < Self.tolerance, "S=\(sequence) drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `the gate has teeth`() async throws {
        // A gate that cannot fail is not a gate. This compiles a region whose
        // weight matrix is transposed — the exact mistake that a uniform-valued
        // fixture would hide and that the layout bridge invites — and asserts
        // that the metric notices by more than an order of magnitude.
        let square = 32
        let straight = try Self.weights(outputs: square, inputs: square)
        let values = try ReferenceGraphEvaluator.unpack(straight)
        var transposed = [Double](repeating: 0, count: values.count)
        for row in 0..<square {
            for column in 0..<square {
                transposed[column * square + row] = values[row * square + column]
            }
        }
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"],
            constants: ["w": try Self.constant(name: "w", values: transposed)],
            channels: square, sequence: 16, outputChannels: square)
        // The oracle is given the straight weights, the hardware the transposed
        // ones, so the two genuinely disagree about the arithmetic.
        let oracleGraph = ComputeGraph(
            name: graph.name, inputs: graph.inputs, outputs: graph.outputs,
            constants: ["w": straight], nodes: graph.nodes)
        let compiled = try await backend().compile(graph)
        let activations = Self.activations(sequence: 16, channels: square)
        var accelerated = [
            "y": MutableTensor(dataType: .float32, shape: graph.outputs[0].shape)
        ]
        try compiled.execute(
            inputs: ["x": try Self.channelMajorView(activations, name: "x")],
            outputs: &accelerated)
        let want = try ReferenceGraphEvaluator().evaluate(
            oracleGraph, inputs: ["x": activations])["y"] ?? []
        let produced = try #require(accelerated["y"]).toFloat32Array()
        var largestReference = 0.0
        var largestError = 0.0
        for token in want.indices {
            for channel in 0..<square {
                let reference = want[token][channel]
                largestReference = Swift.max(largestReference, Swift.abs(reference))
                largestError = Swift.max(
                    largestError,
                    Swift.abs(Double(produced[channel * want.count + token]) - reference))
            }
        }
        let error = largestError / Swift.max(largestReference, 1e-6)
        #expect(error > Self.tolerance * 10, "a transposed weight only moved the metric to \(error)")
    }

    // MARK: - Fixtures

    /// A per-channel gain, exactly representable in fp16.
    static func gain(count: Int) throws -> TensorView {
        try Self.constant(
            name: "g", values: (0..<count).map { 0.5 + Double($0 % 5) / 4 })
    }

    /// `outputs` rows of `inputs`, the engine's weight layout.
    static func weights(outputs: Int, inputs: Int) throws -> TensorView {
        try Self.constant(
            name: "w",
            values: (0..<(outputs * inputs)).map {
                Double(($0 &* 2_654_435_761) % 9) / 16 - 0.25
            })
    }

    static func constant(name: String, values: [Double]) throws -> TensorView {
        var data = Data(capacity: values.count * 2)
        for value in values {
            let pattern = Float16(value).bitPattern
            data.append(UInt8(truncatingIfNeeded: pattern))
            data.append(UInt8(truncatingIfNeeded: pattern >> 8))
        }
        let descriptor = try TensorDescriptor(
            name: name, shape: try TensorShape([values.count]),
            quantisation: .none(.float16), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: data)
    }
}
