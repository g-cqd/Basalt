import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// The projection that decodes its weight tile from the checkpoint's blocks, against the one that multiplies an fp16 copy
/// unpacked when the region was compiled.
///
/// **Asserted bit for bit, not within a tolerance.** The packed kernel runs the format's own decoder into threadgroup
/// memory and rounds each weight to `half` exactly as the unpacking sink does, stages the activation the same way, and
/// accumulates the same 8-wide fragments in the same k order; nothing in it is allowed to round differently. A tolerance
/// here would let a wrong scale index through, which moves an output by a few percent of itself.
@Suite("Packed-weight GEMM")
struct MetalPackedGEMMTests {
    struct Shape: CustomTestStringConvertible, Sendable {
        let scheme: QuantisationScheme
        let inner: Int
        let columns: Int
        let tokens: Int
        let gated: Bool
        let narrow: Bool
        var testDescription: String {
            "\(scheme) \(inner)->\(columns) at \(tokens) tokens\(gated ? ", gated" : "")"
                + (narrow ? ", fp16 activation" : "")
        }
    }

    static let shapes: [Shape] = [
        Shape(scheme: .q4_K, inner: 256, columns: 64, tokens: 64, gated: false, narrow: false),
        Shape(scheme: .q4_K, inner: 512, columns: 100, tokens: 5, gated: false, narrow: false),
        Shape(scheme: .q4_K, inner: 768, columns: 130, tokens: 70, gated: true, narrow: false),
        Shape(scheme: .q4_K, inner: 512, columns: 96, tokens: 9, gated: false, narrow: true),
        Shape(scheme: .q5_K, inner: 256, columns: 64, tokens: 64, gated: false, narrow: false),
        Shape(scheme: .q5_K, inner: 512, columns: 100, tokens: 17, gated: true, narrow: true),
        Shape(scheme: .q6_K, inner: 256, columns: 64, tokens: 64, gated: false, narrow: false),
        Shape(scheme: .q6_K, inner: 512, columns: 72, tokens: 3, gated: true, narrow: false),
        Shape(scheme: .q6_K, inner: 1024, columns: 200, tokens: 33, gated: false, narrow: true),
        // Past one tall tile: two threadgroups down, the second partial.
        Shape(scheme: .q6_K, inner: 512, columns: 64, tokens: 150, gated: false, narrow: false),
        Shape(scheme: .q4_K, inner: 256, columns: 70, tokens: 130, gated: true, narrow: true)
    ]

    private func value(_ name: String, _ width: Int, _ tokens: Int) throws -> GraphValue {
        GraphValue(name: name, shape: try TensorShape([width, tokens]), dataType: .float32)
    }

    /// One projection, gated by `silu` of a second one when asked (the shape a feed-forward's up projection folds), and
    /// narrowed to an fp16 activation when its input is a normalisation that only projections read.
    private func graph(_ shape: Shape) throws -> ComputeGraph {
        let up = try MetalFixtures.tensor(
            shape: [shape.inner, shape.columns], scheme: shape.scheme, seed: 11, name: "up")
        let gate = try MetalFixtures.tensor(
            shape: [shape.inner, shape.columns], scheme: shape.scheme, seed: 12, name: "gate")
        let gain = try MetalFixtures.tensor(shape: [shape.inner], scheme: .none(.float32), seed: 13, name: "gain")
        var nodes: [GraphNode] = []
        var source = "x"
        if shape.narrow {
            nodes.append(
                GraphNode(
                    operation: .rmsNorm, inputs: ["x", "gain"],
                    output: try value("n", shape.inner, shape.tokens),
                    attributes: GraphAttributes(epsilon: 1e-6)))
            source = "n"
        }
        let projection = GraphAttributes(transposeRight: true)
        let width = shape.columns
        if shape.gated {
            nodes += [
                GraphNode(
                    operation: .matmul, inputs: [source, "gate"],
                    output: try value("g", width, shape.tokens), attributes: projection),
                GraphNode(
                    operation: .matmul, inputs: [source, "up"],
                    output: try value("u", width, shape.tokens), attributes: projection),
                GraphNode(operation: .silu, inputs: ["g"], output: try value("a", width, shape.tokens)),
                GraphNode(operation: .multiply, inputs: ["a", "u"], output: try value("y", width, shape.tokens))
            ]
        } else {
            nodes.append(
                GraphNode(
                    operation: .matmul, inputs: [source, "up"],
                    output: try value("y", width, shape.tokens), attributes: projection))
        }
        return ComputeGraph(
            name: "packed.\(shape.testDescription)", inputs: [try value("x", shape.inner, shape.tokens)],
            outputs: [try value("y", width, shape.tokens)],
            constants: ["up": up, "gate": gate, "gain": gain], nodes: nodes)
    }

    private func run(
        _ graph: ComputeGraph, packed: Bool, tileRows: Int = 64, input: TensorView,
        backend: MetalBackend
    ) async throws -> (bits: [UInt32], kernels: Set<String>) {
        let compiled = try await MetalKernel.$readsPackedWeights.withValue(packed) {
            try await MetalKernel.$packedTileRows.withValue(tileRows) {
                try await backend.compile(graph)
            }
        }
        let region = try #require(compiled as? MetalCompiledGraph)
        let kernels = Set(
            region.program.steps.compactMap { step -> String? in
                guard case .fixed(let kernel) = step.kernel else { return nil }
                return kernel.rawValue
            })
        let output = try #require(graph.outputs.first)
        var outputs = [output.name: MutableTensor(dataType: .float32, shape: output.shape)]
        try compiled.execute(inputs: ["x": input], outputs: &outputs, cache: nil)
        let produced = try #require(outputs[output.name]).toFloat32Array()
        return (produced.map(\.bitPattern), kernels)
    }

    @Test(arguments: shapes)
    func `the packed GEMM writes the unpacked GEMM's output bit for bit`(_ shape: Shape) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let graph = try graph(shape)
        var input = MutableTensor(dataType: .float32, shape: try TensorShape([shape.inner, shape.tokens]))
        let values = GraphFixtures.values(count: shape.inner * shape.tokens, seed: 21, scale: 2)
        input.withMutableSpan(of: Float.self) { span in
            for index in values.indices { span[index] = values[index] }
        }
        let view = try input.view(named: "x")
        let unpacked = try await run(graph, packed: false, input: view, backend: backend)
        #expect(!unpacked.kernels.contains { $0.hasPrefix("gemm_q") }, "the unpacked arm used \(unpacked.kernels)")
        let finite = unpacked.bits.allSatisfy { Float(bitPattern: $0).isFinite }
        #expect(finite, "the fixture's weights must decode to finite values for the comparison to mean anything")
        // Both tile heights: the tall one covers 128 positions a threadgroup (q4_K, q5_K, q6_K).
        let tileHeights = [64, 128]
        for tileRows in tileHeights {
            let packed = try await run(
                graph, packed: true, tileRows: tileRows, input: view, backend: backend)
            let packing: String =
                switch shape.scheme {
                    case .q4_K: "q4_K"
                    case .q5_K: "q5_K"
                    default: "q6_K"
                }
            let expected =
                "gemm_\(packing)_\(shape.narrow ? "f16a" : "f32a")\(shape.gated ? "_gated" : "")"
                + (tileRows == 128 ? "_tall" : "")
            #expect(packed.kernels.contains(expected), "\(expected) not among \(packed.kernels)")
            let differing = zip(packed.bits, unpacked.bits).count { $0 != $1 }
            #expect(differing == 0, "\(differing) of \(packed.bits.count) outputs differ at \(tileRows) rows")
        }
    }

    @Test func `auto packed tile height picks 128 only for q6_K multiples of 128 and honours overrides`() {
        #expect(!MetalKernel.prefersTallPackedTile(for: .q6_K, rows: 64))
        #expect(MetalKernel.prefersTallPackedTile(for: .q6_K, rows: 128))
        #expect(MetalKernel.prefersTallPackedTile(for: .q6_K, rows: 256))
        #expect(!MetalKernel.prefersTallPackedTile(for: .q6_K, rows: 192))
        #expect(!MetalKernel.prefersTallPackedTile(for: .q4_K, rows: 256))
        #expect(!MetalKernel.prefersTallPackedTile(for: .q5_K, rows: 256))
        #expect(MetalKernel.$packedTileRows.withValue(128) { MetalKernel.prefersTallPackedTile(for: .q4_K, rows: 64) })
        #expect(!MetalKernel.$packedTileRows.withValue(64) { MetalKernel.prefersTallPackedTile(for: .q6_K, rows: 256) })
    }

    /// Alternating device-time race of 64-row vs 128-row packed tiles on a 9B feed-forward projection (`4096 -> 12288`).
    @Test(.measurementOnly, arguments: [QuantisationScheme.q4_K, .q5_K, .q6_K], [128, 256])
    func `packed tile height 64 vs 128 at power-of-two chunk widths`(
        scheme: QuantisationScheme, tokens: Int
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let shape = Shape(scheme: scheme, inner: 4096, columns: 12288, tokens: tokens, gated: false, narrow: true)
        let graph = try graph(shape)
        let compiled64 = try #require(
            try await MetalKernel.$readsPackedWeights.withValue(true) {
                try await MetalKernel.$packedTileRows.withValue(64) { try await backend.compile(graph) }
            } as? MetalCompiledGraph)
        let compiled128 = try #require(
            try await MetalKernel.$readsPackedWeights.withValue(true) {
                try await MetalKernel.$packedTileRows.withValue(128) { try await backend.compile(graph) }
            } as? MetalCompiledGraph)
        var best = [Double.infinity, .infinity]
        for round in 0 ..< 6 {
            for idx in round.isMultiple(of: 2) ? [0, 1] : [1, 0] {
                let sec = try [compiled64, compiled128][idx].probeDeviceSeconds(omitting: [], cache: nil, iterations: 4)
                best[idx] = Swift.min(best[idx], sec)
            }
        }
        let flops = 2.0 * Double(tokens) * 4096.0 * 12288.0
        let ms64 = Int((best[0] * 1e5).rounded())
        let ms128 = Int((best[1] * 1e5).rounded())
        let tf64 = Int((flops / best[0] / 1e10).rounded())
        let tf128 = Int((flops / best[1] / 1e10).rounded())
        print(
            "[packed-tile] \(scheme) M=\(tokens): BM64 \(Double(ms64)/100) ms (\(Double(tf64)/100) TFLOP/s), "
                + "BM128 \(Double(ms128)/100) ms (\(Double(tf128)/100) TFLOP/s), "
                + "ratio \(Int((best[1] / best[0] * 1000).rounded()))/1000"
        )
    }
}
