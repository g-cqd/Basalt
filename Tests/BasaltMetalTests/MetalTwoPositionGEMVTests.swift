import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// The GEMV that multiplies two positions per weight read, against the one-position GEMV a decode step runs.
///
/// **Bit for bit where the kernels share arithmetic.** `q4_0` shares the per-unit decoder; `q8_0` runs its one-position
/// block body in independent position groups. For `q4_K` and `q6_K` each position runs the decode
/// step's super-block expressions in another kernel, which fast math contracts differently; `q5_K` keeps the per-unit decoder.
/// There the bound is the branch's 1e-5 for a reassociated fp32 sum. A projection before a normalisation is included because
/// the knob also has to keep that normalisation's output in fp32 (a narrowed one would be read as fp16 by a kernel that
/// expects fp32); a gated feed-forward because the gate must stay its own launch.
@Suite("Two-position GEMV")
struct MetalTwoPositionGEMVTests {
    static let schemes: [QuantisationScheme] = [.q4_0, .q8_0, .q4_K, .q5_K, .q6_K]

    private func value(_ name: String, _ width: Int, _ tokens: Int) throws -> GraphValue {
        GraphValue(name: name, shape: try TensorShape([width, tokens]), dataType: .float32)
    }

    /// `rmsNorm` then a gate and an up projection and their `silu` product: the feed-forward's front.
    private func graph(
        _ scheme: QuantisationScheme, tokens: Int, inner: Int = 512, columns: Int = 72
    ) throws -> ComputeGraph {
        let constants = [
            "gate": try MetalFixtures.tensor(shape: [inner, columns], scheme: scheme, seed: 31, name: "gate"),
            "up": try MetalFixtures.tensor(shape: [inner, columns], scheme: scheme, seed: 32, name: "up"),
            "gain": try MetalFixtures.tensor(shape: [inner], scheme: .none(.float32), seed: 33, name: "gain")
        ]
        let projection = GraphAttributes(transposeRight: true)
        return ComputeGraph(
            name: "two.\(scheme).\(tokens)", inputs: [try value("x", inner, tokens)],
            outputs: [try value("y", columns, tokens)], constants: constants,
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: ["x", "gain"], output: try value("n", inner, tokens),
                    attributes: GraphAttributes(epsilon: 1e-6)),
                GraphNode(
                    operation: .matmul, inputs: ["n", "gate"], output: try value("g", columns, tokens),
                    attributes: projection),
                GraphNode(
                    operation: .matmul, inputs: ["n", "up"], output: try value("u", columns, tokens),
                    attributes: projection),
                GraphNode(operation: .silu, inputs: ["g"], output: try value("a", columns, tokens)),
                GraphNode(operation: .multiply, inputs: ["a", "u"], output: try value("y", columns, tokens))
            ])
    }

    private func run(
        _ graph: ComputeGraph, input: [Float], tokens: Int, backend: MetalBackend
    ) async throws -> (bits: [UInt32], kernels: Set<String>) {
        let compiled = try await MetalKernel.$projectsTwoPositionsByGEMV.withValue(true) {
            try await backend.compile(graph)
        }
        let region = try #require(compiled as? MetalCompiledGraph)
        var tensor = MutableTensor(dataType: .float32, shape: try #require(graph.inputs.first).shape)
        tensor.withMutableSpan(of: Float.self) { span in
            for index in input.indices { span[index] = input[index] }
        }
        let output = try #require(graph.outputs.first)
        var outputs = [output.name: MutableTensor(dataType: .float32, shape: output.shape)]
        try compiled.execute(inputs: ["x": try tensor.view(named: "x")], outputs: &outputs, cache: nil)
        let kernels = Set(
            region.program.steps.compactMap { step -> String? in
                guard case .fixed(let kernel) = step.kernel else { return nil }
                return kernel.rawValue
            })
        return (try #require(outputs[output.name]).toFloat32Array().map(\.bitPattern), kernels)
    }

    @Test(arguments: [1, 17, 71], [QuantisationScheme.q8_0, .q4_0])
    func `both positions preserve exact output on partial rows`(
        rows: Int, scheme: QuantisationScheme
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = 96
        let input = GraphFixtures.values(count: 2 * inner, seed: 43, scale: 2)
        let pair = try await run(
            graph(scheme, tokens: 2, inner: inner, columns: rows), input: input, tokens: 2, backend: backend)
        var expected: [UInt32] = []
        for position in 0 ..< 2 {
            let row = Array(input[(position * inner) ..< ((position + 1) * inner)])
            expected += try await run(
                graph(scheme, tokens: 1, inner: inner, columns: rows), input: row, tokens: 1, backend: backend
            )
            .bits
        }
        #expect(pair.bits.count == 2 * rows)
        #expect(pair.bits == expected)
        #expect(pair.kernels.contains(scheme == .q8_0 ? "gemv2_q8_0_blk" : "gemv2_q4_0_blk"))
    }

    @Test(arguments: schemes)
    func `each position of a two-position projection is what a decode step computes`(
        scheme: QuantisationScheme
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let input = GraphFixtures.values(count: 2 * 512, seed: 41, scale: 2)
        let pair = try await run(try graph(scheme, tokens: 2), input: input, tokens: 2, backend: backend)
        #expect(pair.kernels.contains { $0.hasPrefix("gemv2_") }, "\(pair.kernels)")
        #expect(!pair.kernels.contains { $0.hasPrefix("gemm_") }, "\(pair.kernels)")
        let single = try graph(scheme, tokens: 1)
        var expected: [UInt32] = []
        for position in 0 ..< 2 {
            let row = Array(input[(position * 512) ..< ((position + 1) * 512)])
            expected += try await run(single, input: row, tokens: 1, backend: backend).bits
        }
        #expect(pair.bits.allSatisfy { Float(bitPattern: $0).isFinite })
        let differing = zip(pair.bits, expected).count { $0 != $1 }
        let produced = pair.bits.map { Float(bitPattern: $0) }
        let reference = expected.map { Float(bitPattern: $0) }
        let worst = HybridKernelHarness.worstRelativeError(produced, reference)
        switch scheme {
            case .q4_0, .q8_0:
                // Both positions run the decode step's arithmetic body, with the same terms in the same order.
                #expect(differing == 0, "\(differing) of \(expected.count) outputs differ from the decode step's")
            default:
                // `q4_K` and `q6_K` run the decode step's super-block decomposition, its expressions copied into another
                // kernel, which Metal's fast math contracts differently (worst 1.4e-7 and 6.5e-8); `q5_K` keeps the
                // per-unit decoder (worst 1.1e-7). The bound is the 1e-5 every reassociated fp32 sum here is held to.
                #expect(worst < MetalHybridKernelTests.tolerance, "worst relative difference \(worst)")
        }
    }

    @Test
    func `two-position Q6_K SwiGLU projection matches the three unfused launches`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = 512
        let rows = 70
        let gateWeights = try MetalFixtures.tensor(
            shape: [inner, rows], scheme: .q6_K, seed: 101, name: "w_gate")
        let upWeights = try MetalFixtures.tensor(
            shape: [inner, rows], scheme: .q6_K, seed: 202, name: "w_up")
        let inputDesc = GraphValue(name: "x", shape: try TensorShape([inner, 2]), dataType: .float32)
        let outDesc = GraphValue(name: "y", shape: try TensorShape([rows, 2]), dataType: .float32)
        let graph = ComputeGraph(
            name: "swiglu2.q6_K",
            inputs: [inputDesc],
            outputs: [outDesc],
            constants: ["w_gate": gateWeights, "w_up": upWeights],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w_gate"],
                    output: GraphValue(name: "g", shape: try TensorShape([rows, 2]), dataType: .float32),
                    attributes: GraphAttributes(transposeRight: true)),
                GraphNode(
                    operation: .silu, inputs: ["g"],
                    output: GraphValue(name: "sg", shape: try TensorShape([rows, 2]), dataType: .float32)),
                GraphNode(
                    operation: .matmul, inputs: ["x", "w_up"],
                    output: GraphValue(name: "u", shape: try TensorShape([rows, 2]), dataType: .float32),
                    attributes: GraphAttributes(transposeRight: true)),
                GraphNode(
                    operation: .multiply, inputs: ["sg", "u"], output: outDesc)
            ])
        try graph.validate()

        let input = GraphFixtures.values(count: 2 * inner, seed: 303, scale: 1.5)
        let fused = try await MetalGraphFusion.$fusesSwiGLUProjection.withValue(true) {
            try await run(graph, input: input, tokens: 2, backend: backend)
        }
        let unfused = try await MetalGraphFusion.$fusesSwiGLUProjection.withValue(false) {
            try await run(graph, input: input, tokens: 2, backend: backend)
        }
        #expect(fused.kernels == ["gemv2_q6_K_blk_swiglu"], "expected fused 2-pos SwiGLU, got \(fused.kernels)")
        let produced = fused.bits.map { Float(bitPattern: $0) }
        let reference = unfused.bits.map { Float(bitPattern: $0) }
        let worst = HybridKernelHarness.worstRelativeError(produced, reference)
        #expect(worst < MetalHybridKernelTests.tolerance, "worst relative difference \(worst)")
    }

    @Test
    func `GreedyLogitGraph executeArgmax matches host SamplingPolicy argmax on multi-row output`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let inner = 512
        let vocab = 1024
        let weights = try MetalFixtures.tensor(
            shape: [inner, vocab], scheme: .q6_K, seed: 77, name: "w_head")
        let graph = ComputeGraph(
            name: "argmax2.q6_K",
            inputs: [GraphValue(name: "x", shape: try TensorShape([inner, 2]), dataType: .float32)],
            outputs: [GraphValue(name: "logits", shape: try TensorShape([vocab, 2]), dataType: .float32)],
            constants: ["w_head": weights],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w_head"],
                    output: GraphValue(name: "logits", shape: try TensorShape([vocab, 2]), dataType: .float32),
                    attributes: GraphAttributes(transposeRight: true))
            ])
        try graph.validate()
        let compiled = try await MetalKernel.$projectsTwoPositionsByGEMV.withValue(true) {
            try await backend.compile(graph)
        }
        let argmaxGraph = try #require(compiled as? any GreedyLogitGraph)
        let input = GraphFixtures.values(count: 2 * inner, seed: 88, scale: 2.0)
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape([inner, 2]))
        tensor.withMutableSpan(of: Float.self) { span in
            for i in input.indices { span[i] = input[i] }
        }
        let view = try tensor.view(named: "x")
        var fullOut: [String: MutableTensor] = [
            "logits": MutableTensor(dataType: .float32, shape: try TensorShape([vocab, 2]))
        ]
        try compiled.execute(inputs: ["x": view], outputs: &fullOut, cache: nil)
        let flat = try fullOut["logits"]!.toFloat32Array()
        let expected = [
            SamplingPolicy.argmax(Array(flat[0 ..< vocab])),
            SamplingPolicy.argmax(Array(flat[vocab ..< (2 * vocab)]))
        ]
        var extra: [String: MutableTensor] = [:]
        let got = try argmaxGraph.executeArgmax(
            inputs: ["x": view], logitsOutput: "logits", rows: 2, vocabulary: vocab,
            extraOutputs: &extra, cache: nil)
        #expect(got == expected)
    }
}
