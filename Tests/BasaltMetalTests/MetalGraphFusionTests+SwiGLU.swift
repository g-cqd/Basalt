import BasaltCore
import Testing

@testable import BasaltMetal

extension MetalGraphFusionTests {
    /// The gated feed-forward at `tokens` positions against weights of the two packings given, read straight or through a
    /// normalisation.
    func feedForward(
        gate: QuantisationScheme, up: QuantisationScheme, inner: Int, normalised: Bool
    ) throws -> ComputeGraph {
        let width = 8
        let attributes = GraphAttributes(transposeRight: true)
        let source = normalised ? "n" : "x"
        var nodes: [GraphNode] = []
        if normalised {
            nodes.append(node(.rmsNorm, ["x", "gain"], try value("n", inner, 1), GraphAttributes(epsilon: 1e-5)))
        }
        nodes += [
            node(.matmul, [source, "wg"], try value("g", width, 1), attributes),
            node(.matmul, [source, "wu"], try value("u", width, 1), attributes),
            node(.silu, ["g"], try value("a", width, 1)),
            node(.multiply, ["a", "u"], try value("y", width, 1))
        ]
        return ComputeGraph(
            name: "ff", inputs: [try value("x", inner, 1)], outputs: [try value("y", width, 1)],
            constants: [
                "wg": try MetalFixtures.tensor(shape: [inner, width], scheme: gate, seed: 7, name: "wg"),
                "wu": try MetalFixtures.tensor(shape: [inner, width], scheme: up, seed: 8, name: "wu"),
                "gain": try MetalFixtures.tensor(shape: [inner], scheme: .none(.float32), seed: 9, name: "gain")
            ],
            nodes: nodes)
    }

    /// Two projections, an activation and a multiply become one launch at the up projection, which absorbs a node on
    /// each side of it.
    @Test("at one position a gated feed-forward is one SwiGLU projection")
    func swiGLUProjectionIsPlanned() throws {
        let graph = try feedForward(tokens: 1)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        guard case .fused(let fold) = fusion.actions[1] else {
            Issue.record("the up projection is not a fold host: \(fusion.actions)")
            return
        }
        #expect(fold.kind == .swiGLUProjection)
        #expect(fold.absorbed == [0, 2, 3])
        #expect(Set(fold.dropped) == ["g", "a", "u"])
        #expect(fold.replicated.isEmpty)
        #expect(fold.covered == [0, 1, 2, 3])
        #expect([0, 2, 3].allSatisfy { fusion.actions[$0] == .folded })
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// The normalisation both projections read is absorbed too — and the gate, which would otherwise host its own
    /// normalised projection, hosts nothing.
    @Test("a normalised gated feed-forward folds its normalisation into the same launch")
    func normalisedSwiGLUProjectionIsPlanned() throws {
        let graph = try feedForward(gate: .none(.float32), up: .none(.float32), inner: 4, normalised: true)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        guard case .fused(let fold) = fusion.actions[2] else {
            Issue.record("the up projection is not a fold host: \(fusion.actions)")
            return
        }
        #expect(fold.kind == .swiGLUProjection)
        #expect(fold.absorbed == [0, 1, 3, 4])
        #expect(fold.replicated == [0])
        #expect(Set(fold.dropped) == ["n", "g", "a", "u"])
        #expect([0, 1, 3, 4].allSatisfy { fusion.actions[$0] == .folded })
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// A packing with no SwiGLU twin keeps two GEMVs, and the multiply still folds pairwise into the activation.
    @Test("a packing without a SwiGLU twin keeps the pairwise gate fold")
    func packingWithoutTwinIsDeclined() throws {
        #expect(MetalGraphBuilder.gemvKernel(for: .q5_1)?.swiGLU == nil)
        let graph = try feedForward(gate: .q5_1, up: .q5_1, inner: 32, normalised: false)
        let fusion = MetalGraphFusion(of: graph, readers: MetalValueReaders(of: graph))
        #expect(fusion.actions[0] == .emit)
        #expect(fusion.actions[1] == .emit)
        guard case .fused(let fold) = fusion.actions[2] else {
            Issue.record("the activation is not a fold host: \(fusion.actions)")
            return
        }
        #expect(fold.kind == .gate)
    }

    /// One kernel decodes both rows at one stride, so two packings cannot share it.
    @Test("gate and up weights of different packings are not folded together")
    func mixedPackingsAreDeclined() throws {
        let graph = try feedForward(gate: .none(.float32), up: .none(.float16), inner: 4, normalised: false)
        let fusion = MetalGraphFusion(of: graph, readers: MetalValueReaders(of: graph))
        #expect(fusion.actions[1] == .emit)
        guard case .fused(let fold) = fusion.actions[2] else {
            Issue.record("the activation is not a fold host: \(fusion.actions)")
            return
        }
        #expect(fold.kind == .gate)
    }

    /// A product the region hands back must be written, so the launch that would not write it is declined.
    @Test("an up projection the region returns is not folded away")
    func escapingProductIsDeclined() throws {
        let base = try feedForward(tokens: 1)
        let graph = ComputeGraph(
            name: base.name, inputs: base.inputs, outputs: base.outputs + [try value("u", 8, 1)],
            constants: base.constants, nodes: base.nodes)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        #expect(
            !fusion.actions.contains { action in
                guard case .fused(let fold) = action else { return false }
                return fold.kind == .swiGLUProjection
            })
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }
}
