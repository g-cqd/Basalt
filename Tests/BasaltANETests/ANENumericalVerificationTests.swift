import BasaltBackends
import BasaltCore
import Testing

@testable import BasaltANE

/// Every region this backend compiles, checked against the oracle before it is
/// believed.
///
/// The metric, the tolerance and the harness live in ``NumericalGate``, which
/// explains why they are what they are. This file is the operations and the
/// regions; ``ANERotaryVerificationTests`` is the rotary embedding.
@Suite("ANE numerical verification")
struct ANENumericalVerificationTests {
    // MARK: - Per-operation

    @Test(
        .enabled(if: ANERuntime.isAvailable),
        arguments: [
            GraphOperation.identity, .relu, .sigmoid, .tanh, .gelu, .silu, .absolute
        ])
    func `each unary matches the oracle`(operation: GraphOperation) async throws {
        let graph = try GraphFixtures.singleNode(operation, channels: 32, sequence: 16)
        let error = try await NumericalGate.worstError(
            graph, inputs: ["x": NumericalGate.activations(sequence: 16, channels: 32)])
        #expect(error < NumericalGate.tolerance, "\(operation.rawValue) drifted by \(error)")
    }

    @Test(
        .enabled(if: ANERuntime.isAvailable),
        arguments: [
            GraphOperation.add, .subtract, .multiply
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
        let error = try await NumericalGate.worstError(
            graph,
            inputs: [
                "x": NumericalGate.activations(sequence: 16, channels: 32),
                "z": NumericalGate.activations(sequence: 16, channels: 32).map { $0.reversed() }
            ])
        #expect(error < NumericalGate.tolerance, "\(operation.rawValue) drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a normalisation matches the oracle, including its axis`() async throws {
        // The test that catches normalising across tokens instead of across
        // channels. That mistake is invisible in the shapes and produces a model
        // that is fluent and says nothing.
        let graph = try GraphFixtures.singleNode(
            .rmsNorm, inputs: ["x", "g"],
            attributes: GraphAttributes(epsilon: 1e-5),
            constants: ["g": try NumericalGate.gain(count: 32)],
            channels: 32, sequence: 16)
        let error = try await NumericalGate.worstError(
            graph, inputs: ["x": NumericalGate.activations(sequence: 16, channels: 32)])
        #expect(error < NumericalGate.tolerance, "rmsNorm drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a projection matches the oracle, including its weight orientation`() async throws {
        // The test that catches a transposed weight. The accelerator's kernel is
        // [Cout, Cin, 1, 1] and the engine stores n rows of k; if those are not
        // the same bytes in the same order, this fails by orders of magnitude.
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"],
            constants: ["w": try NumericalGate.weights(outputs: 48, inputs: 32)],
            channels: 32, sequence: 16, outputChannels: 48)
        let error = try await NumericalGate.worstError(
            graph, inputs: ["x": NumericalGate.activations(sequence: 16, channels: 32)])
        #expect(error < NumericalGate.tolerance, "matmul drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a softmax matches the oracle`() async throws {
        let graph = try GraphFixtures.singleNode(
            .softmax, attributes: GraphAttributes(scale: 0.25), channels: 32, sequence: 16)
        let error = try await NumericalGate.worstError(
            graph, inputs: ["x": NumericalGate.activations(sequence: 16, channels: 32)])
        #expect(error < NumericalGate.tolerance, "softmax drifted by \(error)")
    }

    // MARK: - Whole regions

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a fused feed-forward block matches the oracle`() async throws {
        // Seven nodes, three chained projections, a normalisation, a gated
        // non-linearity and a residual, all in one dispatch.
        let graph = try TransformerBlockFixture.graph(channels: 32, hidden: 64, sequence: 16)
        let error = try await NumericalGate.worstError(
            graph, inputs: ["x": NumericalGate.activations(sequence: 16, channels: 32)])
        #expect(error < NumericalGate.tolerance, "the fused block drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: [1, 4, 16])
    func `a whole transformer block matches the oracle`(sequence: Int) async throws {
        // Sixteen nodes: a normalisation, three projections, two rotary
        // embeddings, the attention core, an output projection, a residual and
        // the whole gated feed-forward. One dispatch, and the deepest thing this
        // gate has ever judged — the fp16 drift accumulates through eight
        // chained reductions and a softmax.
        let channels = 32
        let positions = (0 ..< sequence).map { 11 + $0 * 3 }
        let tables = RotaryFixture.tableMatrices(
            headDimension: channels, heads: 1, positions: positions, theta: 10000,
            pairing: .halved)
        let error = try await NumericalGate.worstError(
            try TransformerBlockFixture.wholeBlock(
                channels: channels, hidden: 64, sequence: sequence),
            inputs: [
                "x": NumericalGate.activations(sequence: sequence, channels: channels),
                "rcos": tables.cosines, "rsin": tables.sines
            ],
            positions: positions)
        #expect(error < NumericalGate.tolerance, "the whole block drifted by \(error) at S=\(sequence)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `a multi-output region matches the oracle on every output`() async throws {
        // Also the regression test for surface binding: the outputs are q, k, v
        // and the hardware binds them k, q, v. Bound by declaration order this
        // fails on two of the three.
        let graph = try TransformerBlockFixture.attentionProjections(channels: 32, sequence: 16)
        let error = try await NumericalGate.worstError(
            graph, inputs: ["x": NumericalGate.activations(sequence: 16, channels: 32)])
        #expect(error < NumericalGate.tolerance, "the projections drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: [1, 3, 16, 32])
    func `a decode-shaped region matches the oracle`(sequence: Int) async throws {
        // One token wide is the shape the engine spends its life in, and the one
        // where the padded row stride and the dense layout diverge. Before the
        // stride was handled, `sequence: 1` returned garbage from a region that
        // reported success.
        let graph = try TransformerBlockFixture.graph(
            channels: 32, hidden: 64, sequence: sequence)
        let error = try await NumericalGate.worstError(
            graph, inputs: ["x": NumericalGate.activations(sequence: sequence, channels: 32)])
        #expect(error < NumericalGate.tolerance, "S=\(sequence) drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `the gate has teeth`() async throws {
        // A gate that cannot fail is not a gate. This compiles a region whose
        // weight matrix is transposed — the exact mistake that a uniform-valued
        // fixture would hide and that the layout bridge invites — and asserts
        // that the metric notices by more than an order of magnitude.
        let square = 32
        let straight = try NumericalGate.weights(outputs: square, inputs: square)
        let values = try ReferenceGraphEvaluator.unpack(straight)
        var transposed = [Double](repeating: 0, count: values.count)
        for row in 0 ..< square {
            for column in 0 ..< square {
                transposed[column * square + row] = values[row * square + column]
            }
        }
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"],
            constants: ["w": try NumericalGate.constant(name: "w", values: transposed)],
            channels: square, sequence: 16, outputChannels: square)
        // The oracle is given the straight weights, the hardware the transposed
        // ones, so the two genuinely disagree about the arithmetic.
        let oracleGraph = ComputeGraph(
            name: graph.name, inputs: graph.inputs, outputs: graph.outputs,
            constants: ["w": straight], nodes: graph.nodes)
        let compiled = try await NumericalGate.backend().compile(graph)
        let activations = NumericalGate.activations(sequence: 16, channels: square)
        var accelerated = [
            "y": MutableTensor(dataType: .float32, shape: graph.outputs[0].shape)
        ]
        try compiled.execute(
            inputs: ["x": try NumericalGate.channelMajorView(activations, name: "x")],
            outputs: &accelerated)
        let want =
            try
            ReferenceGraphEvaluator()
            .evaluate(
                oracleGraph, inputs: ["x": activations])["y"] ?? []
        let produced = try #require(accelerated["y"]).toFloat32Array()
        let error = NumericalGate.disagreement(produced, against: want)
        #expect(
            error > NumericalGate.tolerance * 10,
            "a transposed weight only moved the metric to \(error)")
    }
}
