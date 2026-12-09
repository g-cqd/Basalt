import BasaltBackends
import BasaltCore
import Testing

@testable import BasaltMetal

/// Which values a region is allowed to keep in fp16, and — the part that
/// matters — which it is not.
///
/// **The claim under test is not "a normalisation is narrow".** It is "*this*
/// value's every reader would have rounded it to fp16 anyway", and the
/// difference is the whole safety argument. A normalisation whose output is read
/// by a rotation, by an addition, by a GEMV, by a projection against fp32
/// weights, or by the host at the region's boundary must stay wide, and every
/// one of those readers exists in some checkpoint this engine runs. So each is
/// built here and each is required to decline.
@Suite("Metal activation narrowing")
struct MetalNarrowingTests {
    /// Wide enough for a K-quant's 256-element super-block, which is the
    /// smallest thing a packed weight tensor can be.
    static let width = 32

    /// - Complexity: O(1).
    private func value(_ name: String, _ width: Int, _ tokens: Int) throws -> GraphValue {
        GraphValue(name: name, shape: try TensorShape([width, tokens]), dataType: .float32)
    }

    /// A normalisation and one reader of it, with everything else held fixed.
    ///
    /// `reader`: the node that consumes the normalised row.
    /// `weights`: what the region compiles in, so a projection reader can be
    /// given a packing to be tested against.
    /// `escapes`: whether the region hands the normalised row back.
    /// `Complexity`: O(1).
    private func region(
        reader: GraphNode, constants: [String: TensorView], escapes: Bool, tokens: Int
    ) throws -> ComputeGraph {
        let width = Self.width
        var everything = constants
        everything["gain"] = try MetalFixtures.tensor(
            shape: [width], scheme: .none(.float32), seed: 3, name: "gain")
        return ComputeGraph(
            name: "narrowing", inputs: [try value("in", width, tokens)],
            outputs: escapes
                ? [try value("n", width, tokens)] : [reader.output],
            constants: everything,
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: ["in", "gain"],
                    output: try value("n", width, tokens),
                    attributes: GraphAttributes(epsilon: 1e-5)),
                reader
            ])
    }

    /// A projection reader against `scheme` weights.
    ///
    /// - Complexity: O(1).
    private func projection(
        of scheme: QuantisationScheme, tokens: Int
    ) throws -> (node: GraphNode, constants: [String: TensorView]) {
        let width = Self.width
        let view = try MetalFixtures.tensor(
            shape: [width, width], scheme: scheme, seed: 11, name: "w")
        return (
            GraphNode(
                operation: .matmul, inputs: ["n", "w"],
                output: try value("p", width, tokens),
                attributes: GraphAttributes(transposeRight: true)),
            ["w": view]
        )
    }

    /// - Complexity: O(1).
    private func narrows(_ graph: ComputeGraph) -> Bool {
        MetalNarrowing(of: graph, readers: MetalValueReaders(of: graph)).isNarrow("n")
    }

    @Test("a normalisation read only by a tiled projection is narrowed")
    func projectionReaderNarrows() throws {
        for scheme in [QuantisationScheme.none(.float16), .q4_K, .q8_0] {
            let (node, constants) = try projection(of: scheme, tokens: 16)
            #expect(
                narrows(try region(reader: node, constants: constants, escapes: false, tokens: 16)),
                "\(scheme) weights stage as half and should have narrowed the operand")
        }
    }

    @Test("a projection against fp32 weights keeps the operand wide")
    func floatWeightsDecline() throws {
        // `gemm_f32` stages fp32 into fp32 tiles, so its operand is not rounded
        // to half before it is multiplied and narrowing it would be a real loss.
        let (node, constants) = try projection(of: .none(.float32), tokens: 16)
        #expect(!narrows(try region(reader: node, constants: constants, escapes: false, tokens: 16)))
    }

    @Test("a projection at one position keeps the operand wide")
    func gemvDeclines() throws {
        // At one position a projection is a GEMV, which reads fp32 and reduces
        // in fp32 without staging anything.
        let (node, constants) = try projection(of: .q4_K, tokens: 1)
        #expect(!narrows(try region(reader: node, constants: constants, escapes: false, tokens: 1)))
    }

    @Test("a rotation reader keeps the operand wide")
    func rotationDeclines() throws {
        // Qwen3's shape: the query normalisation is read by the rope.
        let node = GraphNode(
            operation: .rope, inputs: ["n", "cos", "sin"], output: try value("r", Self.width, 16),
            attributes: GraphAttributes(pairing: .halved, headDimension: 4))
        #expect(!narrows(try region(reader: node, constants: [:], escapes: false, tokens: 16)))
    }

    @Test("an addition reader keeps the operand wide")
    func additionDeclines() throws {
        // Gemma's shape: a sub-block's output is normalised on its way back to
        // the residual stream, and the addition reads fp32.
        let node = GraphNode(
            operation: .add, inputs: ["n", "in"], output: try value("s", Self.width, 16))
        #expect(!narrows(try region(reader: node, constants: [:], escapes: false, tokens: 16)))
    }

    @Test("a normalisation the region hands back keeps the operand wide")
    func escapingDeclines() throws {
        // A prompt chunk ends at the final normalisation and stages it out to
        // the host, which reads four bytes an element.
        let (node, constants) = try projection(of: .q4_K, tokens: 16)
        #expect(!narrows(try region(reader: node, constants: constants, escapes: true, tokens: 16)))
    }

    @Test("one reader that is not a projection is enough to decline")
    func oneBadReaderDeclines() throws {
        let width = Self.width
        let (node, constants) = try projection(of: .q4_K, tokens: 16)
        var everything = constants
        everything["gain"] = try MetalFixtures.tensor(
            shape: [width], scheme: .none(.float32), seed: 3, name: "gain")
        let graph = ComputeGraph(
            name: "mixed", inputs: [try value("in", Self.width, 16)],
            outputs: [try value("s", Self.width, 16)], constants: everything,
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: ["in", "gain"],
                    output: try value("n", Self.width, 16),
                    attributes: GraphAttributes(epsilon: 1e-5)),
                node,
                GraphNode(operation: .add, inputs: ["n", "p"], output: try value("s", Self.width, 16))
            ])
        #expect(!narrows(graph))
    }

    /// What a real region actually narrows, named.
    ///
    /// The two per block that the win was priced on, and nothing else — no
    /// residual stream, no rotation, no attention output, and not the final
    /// normalisation, which a prompt chunk hands back.
    @Test("a prompt chunk narrows both of a block's normalisations and no more")
    func aRegionNarrowsExactlyTheProjectionOperands() throws {
        var fixture = GraphFixtures(
            width: 8, heads: 2, keyValueHeads: 1, headDimension: 4, feedForward: 16, layers: 2)
        fixture.fill()
        let weights = try fixture.build(storage: .float16)
        let support = try ArchitectureSupport(of: weights)
        let graph = try DecodeGraph.lower(
            of: weights, support: support, layerCount: 2, outputNorm: "output_norm.weight",
            head: nil, tokenCount: 16)
        let narrowing = MetalNarrowing(of: graph, readers: MetalValueReaders(of: graph))
        #expect(
            narrowing.narrowed == [
                "blk0.attn_norm", "blk0.ffn_norm", "blk1.attn_norm", "blk1.ffn_norm"
            ])
        // And at one position the same lowering narrows nothing at all.
        let decode = try DecodeGraph.lower(
            of: weights, support: support, layerCount: 2, outputNorm: "output_norm.weight",
            head: "output.weight", tokenCount: 1)
        #expect(MetalNarrowing(of: decode, readers: MetalValueReaders(of: decode)).narrowed.isEmpty)
    }

    @Test("a gatedNorm feeding a prefill tiled GEMM narrows to rms_norm_silu_gated_half")
    func gatedNormNarrowsIntoPrefillGEMM() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let headDim = 64
        let heads = 4
        let width = headDim * heads
        let tokens = 16
        func f32(_ count: Int, _ dims: [Int], _ name: String, seed: Int) throws -> (MutableTensor, TensorView) {
            var t = try MutableTensor(dataType: .float32, shape: TensorShape(dims))
            t.withMutableSpan(of: Float.self) { span in
                for i in 0 ..< count { span[i] = Float((i * 17 + seed * 31) % 97 - 48) * 0.03 }
            }
            return (t, try t.view(named: name))
        }
        let (gainBuf, gainView) = try f32(headDim, [headDim], "gain", seed: 1)
        let (xBuf, xView) = try f32(width * tokens, [width, tokens], "x", seed: 3)
        let (zBuf, zView) = try f32(width * tokens, [width, tokens], "z", seed: 4)
        let wView = try MetalFixtures.tensor(shape: [width, width], scheme: .none(.float16), seed: 7, name: "w")
        _ = (gainBuf, xBuf, zBuf)

        let graph = ComputeGraph(
            name: "gated_norm_narrow",
            inputs: [
                GraphValue(name: "x", shape: try TensorShape([width, tokens]), dataType: .float32),
                GraphValue(name: "z", shape: try TensorShape([width, tokens]), dataType: .float32)
            ],
            outputs: [GraphValue(name: "y", shape: try TensorShape([width, tokens]), dataType: .float32)],
            constants: ["gain": gainView, "w": wView],
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: ["x", "gain"],
                    output: GraphValue(
                        name: "n", shape: try TensorShape([headDim, heads * tokens]), dataType: .float32),
                    attributes: GraphAttributes(epsilon: 1e-6)),
                GraphNode(
                    operation: .silu, inputs: ["z"],
                    output: GraphValue(name: "za", shape: try TensorShape([width, tokens]), dataType: .float32)),
                GraphNode(
                    operation: .multiply, inputs: ["za", "n"],
                    output: GraphValue(name: "g", shape: try TensorShape([width, tokens]), dataType: .float32)),
                GraphNode(
                    operation: .matmul, inputs: ["g", "w"],
                    output: GraphValue(name: "y", shape: try TensorShape([width, tokens]), dataType: .float32),
                    attributes: GraphAttributes(transposeRight: true))
            ])
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        let narrowing = MetalNarrowing(of: graph, readers: readers, fusion: fusion)
        #expect(narrowing.isNarrow("g"))

        let fused = try #require(
            try await MetalGraphFusion.$fusesGatedNorm.withValue(true) {
                try await backend.compile(graph)
            } as? MetalCompiledGraph)
        let apart = try #require(
            try await MetalGraphFusion.$fusesGatedNorm.withValue(false) {
                try await backend.compile(graph)
            } as? MetalCompiledGraph)
        if case .fixed(let first) = fused.program.steps.first?.kernel {
            #expect(first == .rmsNormSiluGatedHalf)
        } else {
            Issue.record("expected fixed rmsNormSiluGatedHalf step")
        }
        func run(_ compiled: MetalCompiledGraph) throws -> [Float] {
            var outputs = ["y": try MutableTensor(dataType: .float32, shape: TensorShape([width, tokens]))]
            try compiled.execute(inputs: ["x": xView, "z": zView], outputs: &outputs, cache: nil)
            return try #require(outputs["y"]).view(named: "y").materialisedFloat32()
        }
        let got = try run(fused)
        let ref = try run(apart)
        let differing = zip(got, ref).filter { $0.bitPattern != $1.bitPattern }
        #expect(differing.isEmpty, "\(differing.count) elements differ between narrowed and fp32 gatedNorm GEMM")
    }
}
