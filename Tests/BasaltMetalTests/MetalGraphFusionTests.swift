import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// The fold planner and the rules that make its generality safe.
///
/// **Tested on the mechanism, not through the wins it was built for.** A fold
/// that reads a value before the launch that writes it does not crash and does
/// not fail a shape check — it produces fluent text, thirty blocks deep, on one
/// architecture. So the invariants are stated as
/// ``MetalGraphFusion/Objection``s and this suite hands the checker plans no
/// recogniser would ever build, one per objection, and requires each to be named
/// rather than merely rejected.
///
/// Nothing here touches a GPU: a plan is a function of a ``ComputeGraph`` and a
/// ``MetalValueReaders``, both of which are ordinary values.
@Suite("Metal graph fusion")
struct MetalGraphFusionTests {
    /// A value of `[width, tokens]`.
    ///
    /// - Complexity: O(1).
    func value(_ name: String, _ width: Int, _ tokens: Int) throws -> GraphValue {
        GraphValue(
            name: name, shape: try TensorShape([width, tokens]), dataType: .float32)
    }

    /// One node.
    ///
    /// - Complexity: O(1).
    func node(
        _ operation: GraphOperation, _ inputs: [String], _ output: GraphValue,
        _ attributes: GraphAttributes = GraphAttributes()
    ) -> GraphNode {
        GraphNode(operation: operation, inputs: inputs, output: output, attributes: attributes)
    }

    /// A gated feed-forward's four nodes, at `tokens` positions: two projections
    /// off one normalised row, an activation, and the multiply that ends it.
    ///
    /// The shape every recogniser here is about, written out rather than lowered
    /// from a checkpoint so that a test can perturb one node of it.
    ///
    /// - Complexity: O(1).
    func feedForward(tokens: Int) throws -> ComputeGraph {
        let width = 8
        let inner = 4
        let normalised = try value("x", inner, tokens)
        let view = try MetalFixtures.tensor(
            shape: [inner, width], scheme: .none(.float32), seed: 7, name: "w")
        return ComputeGraph(
            name: "ff", inputs: [normalised], outputs: [try value("y", width, tokens)],
            constants: ["wg": view, "wu": view],
            nodes: [
                node(
                    .matmul, ["x", "wg"], try value("g", width, tokens),
                    GraphAttributes(transposeRight: true)),
                node(
                    .matmul, ["x", "wu"], try value("u", width, tokens),
                    GraphAttributes(transposeRight: true)),
                node(.silu, ["g"], try value("a", width, tokens)),
                node(.multiply, ["a", "u"], try value("y", width, tokens))
            ])
    }

    // MARK: - What the planner finds

    /// The fold the pairwise machinery could not express: a host in the middle,
    /// two absorbed nodes that do not touch it, and one of them reading a value
    /// from outside the fold.
    @Test("a gated feed-forward folds into the up projection above one position")
    func gatedProjectionIsPlanned() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        guard case .fused(let fold) = fusion.actions[1] else {
            Issue.record("the up projection is not a fold host: \(fusion.actions)")
            return
        }
        #expect(fold.kind == .gatedProjection)
        #expect(fold.host == 1)
        #expect(fold.absorbed == [2, 3])
        #expect(Set(fold.dropped) == ["u", "a"])
        #expect(fusion.actions[0] == .emit)
        #expect(fusion.actions[2] == .folded)
        #expect(fusion.actions[3] == .folded)
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// At one position, with the SwiGLU fold off, the same four nodes take the
    /// pairwise gate fold instead, which keeps the two projections independent.
    @Test("at one position without the SwiGLU fold the pairwise gate fold takes it")
    func onePositionKeepsTheGateFold() throws {
        let graph = try feedForward(tokens: 1)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion.$fusesSwiGLUProjection.withValue(false) {
            MetalGraphFusion(of: graph, readers: readers)
        }
        #expect(fusion.actions[0] == .emit)
        #expect(fusion.actions[1] == .emit)
        guard case .fused(let fold) = fusion.actions[2] else {
            Issue.record("the activation is not a fold host: \(fusion.actions)")
            return
        }
        #expect(fold.kind == .gate)
        #expect(fold.absorbed == [3])
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// A second reader of the projection's product means the product must exist,
    /// so the fold that stops writing it is declined.
    @Test("a projection read twice is not folded away")
    func aSecondReaderDeclinesTheFold() throws {
        let base = try feedForward(tokens: 16)
        let graph = ComputeGraph(
            name: base.name, inputs: base.inputs,
            outputs: base.outputs + [try value("u", 8, 16)],
            constants: base.constants, nodes: base.nodes)
        let readers = MetalValueReaders(of: graph)
        #expect(readers.useCount(of: "u") == 2)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        // The up projection keeps its launch and its output.
        #expect(fusion.actions[1] == .emit)
        // And the multiply falls back to the pairwise fold, which drops the
        // activation and not the product.
        guard case .fused(let fold) = fusion.actions[2] else {
            Issue.record("the activation should still take the pairwise fold")
            return
        }
        #expect(fold.kind == .gate)
        #expect(fold.dropped == ["a"])
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    // MARK: - What the checker refuses

    /// The objection the whole checker exists for: a launch that computes a node
    /// whose operand is written after it.
    @Test("a fold that reads a value written after it is named")
    func operandNotYetWritten() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        // Host the *gate* projection and absorb the activation, which reads the
        // gate's own output — legal — and the multiply, which reads `u`, written
        // by node 1 and therefore after this launch stands.
        let plan = MetalGraphFusion(actions: [
            .fused(
                MetalGraphFusion.Fold(
                    kind: .gatedProjection, host: 0, absorbed: [2, 3], dropped: ["g", "a"])),
            .emit, .folded, .folded
        ])
        #expect(
            plan.objections(against: graph, readers: readers)
                .contains(.operandNotYetWritten(host: 0, node: 3, operand: "u")))
    }

    /// A launch may only stop writing a value it was going to write.
    ///
    /// `g` is produced by the gate projection, which this fold does not contain,
    /// so dropping it would delete a value nobody in the fold computes — even
    /// though every *reader* of it happens to be inside.
    @Test("a dropped value the fold does not produce is named")
    func droppedFromOutside() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [
            .emit,
            .fused(
                MetalGraphFusion.Fold(
                    kind: .gatedProjection, host: 1, absorbed: [2, 3], dropped: ["u", "a", "g"])),
            .folded, .folded
        ])
        let objections = plan.objections(against: graph, readers: readers)
        #expect(objections.contains(.droppedFromOutside(host: 1, value: "g")))
        // And the two legitimate drops draw no objection of either kind.
        #expect(!objections.contains(.droppedFromOutside(host: 1, value: "u")))
        #expect(!objections.contains(.droppedButStillRead(host: 1, value: "a")))
    }

    /// A value the launch stops writing must have no reader outside it.
    @Test("a dropped value something outside the fold reads is named")
    func droppedButStillRead() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        // The gate projection hosting nothing, but declining to write its own
        // product — which the activation, outside the fold, still reads.
        let plan = MetalGraphFusion(actions: [
            .fused(MetalGraphFusion.Fold(kind: .gate, host: 0, absorbed: [], dropped: ["g"])),
            .emit, .emit, .emit
        ])
        #expect(
            plan.objections(against: graph, readers: readers)
                .contains(.droppedButStillRead(host: 0, value: "g")))
    }

    /// A value the region hands back is read by the boundary, which no fold sees.
    @Test("a dropped value the region returns is named")
    func droppedValueEscapes() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [
            .emit,
            .fused(
                MetalGraphFusion.Fold(
                    kind: .gatedProjection, host: 1, absorbed: [2, 3], dropped: ["u", "a", "y"])),
            .folded, .folded
        ])
        #expect(
            plan.objections(against: graph, readers: readers)
                .contains(.droppedButStillRead(host: 1, value: "y")))
    }

    /// A node the plan says is folded and no fold computes would simply not run.
    @Test("a node folded by nobody is named")
    func foldedByNobody() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [.emit, .emit, .folded, .emit])
        #expect(
            plan.objections(against: graph, readers: readers).contains(.foldedByNobody(node: 2)))
    }

    /// A node absorbed by a fold and still emitted on its own would run twice.
    @Test("a node absorbed and still emitted is named")
    func absorbedButNotFolded() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [
            .emit,
            .fused(
                MetalGraphFusion.Fold(
                    kind: .gatedProjection, host: 1, absorbed: [2, 3], dropped: ["u", "a"])),
            .emit, .folded
        ])
        #expect(
            plan.objections(against: graph, readers: readers)
                .contains(.absorbedButNotFolded(node: 2, host: 1)))
    }

    /// Two folds claiming one node, a fold claiming itself, and a fold naming a
    /// node the graph does not have.
    @Test("the structural objections are named")
    func structuralObjections() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [
            .fused(MetalGraphFusion.Fold(kind: .gate, host: 0, absorbed: [2], dropped: [])),
            .fused(
                MetalGraphFusion.Fold(
                    kind: .gate, host: 1, absorbed: [1, 2, 9], dropped: [])),
            .folded, .emit
        ])
        let objections = plan.objections(against: graph, readers: readers)
        #expect(objections.contains(.absorbedTwice(node: 2, by: 0, and: 1)))
        #expect(objections.contains(.absorbedItsHost(host: 1)))
        #expect(objections.contains(.absorbedOutOfRange(host: 1, node: 9)))
    }

    /// A plan of the wrong length is refused before anything else is read.
    @Test("a plan that does not cover the graph is named")
    func wrongLength() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [.emit, .emit])
        #expect(
            plan.objections(against: graph, readers: readers)
                == [.wrongLength(actions: 2, nodes: 4)])
    }

    // MARK: - A node computed by more than one launch

    /// A normalisation and the two projections that read it.
    ///
    /// - Complexity: O(1).
    func normalisedPair(tokens: Int) throws -> ComputeGraph {
        let width = 8
        let inner = 4
        let weights = try MetalFixtures.tensor(
            shape: [inner, width], scheme: .none(.float32), seed: 7, name: "w")
        let gain = try MetalFixtures.tensor(
            shape: [inner], scheme: .none(.float32), seed: 9, name: "gain")
        return ComputeGraph(
            name: "attn", inputs: [try value("h", inner, tokens)],
            outputs: [try value("q", width, tokens), try value("k", width, tokens)],
            constants: ["wq": weights, "wk": weights, "gain": gain],
            nodes: [
                node(
                    .rmsNorm, ["h", "gain"], try value("n", inner, tokens),
                    GraphAttributes(epsilon: 1e-5)),
                node(
                    .matmul, ["n", "wq"], try value("q", width, tokens),
                    GraphAttributes(transposeRight: true)),
                node(
                    .matmul, ["n", "wk"], try value("k", width, tokens),
                    GraphAttributes(transposeRight: true))
            ])
    }

    /// Both projections become hosts of the *same* absorbed normalisation, which
    /// is the shape no earlier fold here could take.
    @Test("a normalisation is replicated into every projection that reads it")
    func normalisationIsReplicated() throws {
        let graph = try normalisedPair(tokens: 1)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        #expect(fusion.actions[0] == .folded)
        for host in [1, 2] {
            guard case .fused(let fold) = fusion.actions[host] else {
                Issue.record("node \(host) is not a fold host: \(fusion.actions)")
                return
            }
            #expect(fold.kind == .normalisedProjection)
            #expect(fold.host == host)
            #expect(fold.absorbed == [0])
            #expect(fold.dropped == ["n"])
            #expect(fold.replicated == [0])
            // Graph order, as for every fold: the normalisation is evaluated
            // before the projection that consumes it.
            #expect(fold.covered == [0, host])
        }
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// Above one position the projections are tiled GEMMs and the fold is a GEMV
    /// epilogue, so nothing is planned — which is what keeps a prompt chunk's
    /// census where ``MetalFoldPricingTests`` says it is.
    @Test("a normalisation above one position is left alone")
    func normalisationAboveOnePositionIsDeclined() throws {
        let graph = try normalisedPair(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        #expect(fusion.actions[0] == .emit)
        #expect(fusion.actions[1] == .emit)
        #expect(fusion.actions[2] == .emit)
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// A reader outside the set means the value still has to be written, so the
    /// whole set is declined rather than part of it taken.
    @Test("a normalisation the region hands back is not folded")
    func escapingNormalisationIsDeclined() throws {
        let base = try normalisedPair(tokens: 1)
        let graph = ComputeGraph(
            name: base.name, inputs: base.inputs,
            outputs: base.outputs + [try value("n", 4, 1)], constants: base.constants,
            nodes: base.nodes)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        #expect(fusion.actions.allSatisfy { $0 == .emit })
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// **The objection the replication exists to still be checked by.** Two
    /// launches sharing a node is now legal, and the thing that must not become
    /// legal with it is dropping a value one of its readers was left out of.
    ///
    /// The plan below folds the normalisation into the query projection only and
    /// still drops its output, so the key projection would read a buffer nothing
    /// writes — fluent text, thirty blocks deep. No recogniser builds this; the
    /// checker is handed it directly, which is how the relaxation is shown to
    /// have been narrow.
    @Test("a normalisation replicated into only some of its readers is named")
    func partialReplicationIsRefused() throws {
        let graph = try normalisedPair(tokens: 1)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [
            .folded,
            .fused(
                MetalGraphFusion.Fold(
                    kind: .normalisedProjection, host: 1, absorbed: [0], dropped: ["n"],
                    replicated: [0])),
            .emit
        ])
        let objections = plan.objections(against: graph, readers: readers)
        #expect(objections.contains(.droppedButStillRead(host: 1, value: "n")))
        // And the complete plan, which differs only in covering the second
        // reader, is accepted — so the objection above is about the coverage and
        // not about replication as such.
        let whole = MetalGraphFusion(actions: [
            .folded,
            .fused(
                MetalGraphFusion.Fold(
                    kind: .normalisedProjection, host: 1, absorbed: [0], dropped: ["n"],
                    replicated: [0])),
            .fused(
                MetalGraphFusion.Fold(
                    kind: .normalisedProjection, host: 2, absorbed: [0], dropped: ["n"],
                    replicated: [0]))
        ])
        #expect(whole.objections(against: graph, readers: readers).isEmpty)
    }

    @Test(
        "gatedNorm folds per-head RMSNorm + silu(gate) * norm into one bit-exact launch",
        arguments: [1, 16], [true, false]
    )
    func gatedNormBitExact(tokens: Int, hasGain: Bool) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let headDim = 128
        let heads = 4
        let width = headDim * heads
        let total = width * tokens
        func tensor(_ values: [Float], _ dims: [Int], _ name: String) throws -> (MutableTensor, TensorView) {
            var t = try MutableTensor(dataType: .float32, shape: TensorShape(dims))
            t.withMutableSpan(of: Float.self) { span in
                for index in values.indices { span[index] = values[index] }
            }
            return (t, try t.view(named: name))
        }
        let xVals = (0 ..< total).map { Float(sin(Double($0) * 0.13)) * 1.4 }
        let gVals = (0 ..< total).map { Float(cos(Double($0) * 0.19)) * 1.2 }
        let gainVals = (0 ..< headDim).map { Float(0.8 + 0.3 * sin(Double($0) * 0.11)) }
        let (gainBuf, gainView) = try tensor(gainVals, [headDim], "gain")
        let (xBuf, xView) = try tensor(xVals, [width, tokens], "x")
        let (gBuf, gView) = try tensor(gVals, [width, tokens], "z")
        _ = (gainBuf, xBuf, gBuf)

        let normInputs = hasGain ? ["x", "gain"] : ["x"]
        let graph = ComputeGraph(
            name: "gated_norm",
            inputs: [
                GraphValue(name: "x", shape: try TensorShape([width, tokens]), dataType: .float32),
                GraphValue(name: "z", shape: try TensorShape([width, tokens]), dataType: .float32)
            ],
            outputs: [GraphValue(name: "out", shape: try TensorShape([width, tokens]), dataType: .float32)],
            constants: hasGain ? ["gain": gainView] : [:],
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: normInputs,
                    output: GraphValue(
                        name: "n", shape: try TensorShape([headDim, heads * tokens]), dataType: .float32),
                    attributes: GraphAttributes(epsilon: 1e-6)),
                GraphNode(
                    operation: .silu, inputs: ["z"],
                    output: GraphValue(name: "za", shape: try TensorShape([width, tokens]), dataType: .float32)),
                GraphNode(
                    operation: .multiply, inputs: ["za", "n"],
                    output: GraphValue(name: "out", shape: try TensorShape([width, tokens]), dataType: .float32))
            ])

        let fused = try #require(
            try await MetalGraphFusion.$fusesGatedNorm.withValue(true) {
                try await backend.compile(graph)
            } as? MetalCompiledGraph)
        let apart = try #require(
            try await MetalGraphFusion.$fusesGatedNorm.withValue(false) {
                try await backend.compile(graph)
            } as? MetalCompiledGraph)
        #expect(fused.stepCount == 1)
        #expect(apart.stepCount == 2)
        #expect(fused.barrierCount == apart.barrierCount - 1)
        func run(_ compiled: MetalCompiledGraph) throws -> [Float] {
            var outputs = ["out": try MutableTensor(dataType: .float32, shape: TensorShape([width, tokens]))]
            try compiled.execute(inputs: ["x": xView, "z": gView], outputs: &outputs, cache: nil)
            return try #require(outputs["out"]).view(named: "out").materialisedFloat32()
        }
        let got = try run(fused)
        let ref = try run(apart)
        #expect(got.allSatisfy { $0.isFinite })
        let differing = zip(got, ref).filter { $0.bitPattern != $1.bitPattern }
        #expect(differing.isEmpty, "tokens=\(tokens) hasGain=\(hasGain): \(differing.count)/\(total) differ")
    }

    @Test(
        "postNormAdd folds Gemma post-norm residual and PLE norm+add into one bit-exact launch",
        arguments: [1, 16], [(true, true), (true, false), (false, true), (false, false)]
    )
    func postNormAddBitExact(tokens: Int, variant: (hasGain: Bool, normFirst: Bool)) async throws {
        let (hasGain, normFirst) = variant
        guard let backend = MetalFixtures.backend() else { return }
        let rowWidth = 256
        let rowsPerToken = 2
        let width = rowWidth * rowsPerToken
        let total = width * tokens
        func tensor(_ values: [Float], _ dims: [Int], _ name: String) throws -> (MutableTensor, TensorView) {
            var t = try MutableTensor(dataType: .float32, shape: TensorShape(dims))
            t.withMutableSpan(of: Float.self) { span in
                for index in values.indices { span[index] = values[index] }
            }
            return (t, try t.view(named: name))
        }
        let xVals = (0 ..< total).map { Float(sin(Double($0) * 0.11)) * 1.6 }
        let rVals = (0 ..< total).map { Float(cos(Double($0) * 0.17)) * 1.1 }
        let gainVals = (0 ..< rowWidth).map { Float(0.75 + 0.35 * sin(Double($0) * 0.09)) }
        let (gainBuf, gainView) = try tensor(gainVals, [rowWidth], "gain")
        let (xBuf, xView) = try tensor(xVals, [width, tokens], "x")
        let (rBuf, rView) = try tensor(rVals, [width, tokens], "r")
        _ = (gainBuf, xBuf, rBuf)

        let normInputs = hasGain ? ["x", "gain"] : ["x"]
        let addInputs = normFirst ? ["n", "r"] : ["r", "n"]
        let graph = ComputeGraph(
            name: "post_norm_add",
            inputs: [
                GraphValue(name: "x", shape: try TensorShape([width, tokens]), dataType: .float32),
                GraphValue(name: "r", shape: try TensorShape([width, tokens]), dataType: .float32)
            ],
            outputs: [GraphValue(name: "out", shape: try TensorShape([width, tokens]), dataType: .float32)],
            constants: hasGain ? ["gain": gainView] : [:],
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: normInputs,
                    output: GraphValue(
                        name: "n", shape: try TensorShape([rowWidth, rowsPerToken * tokens]), dataType: .float32),
                    attributes: GraphAttributes(epsilon: 1e-6)),
                GraphNode(
                    operation: .add, inputs: addInputs,
                    output: GraphValue(name: "out", shape: try TensorShape([width, tokens]), dataType: .float32))
            ])

        let fused = try #require(
            try await MetalGraphFusion.$fusesPostNormAdd.withValue(true) {
                try await backend.compile(graph)
            } as? MetalCompiledGraph)
        let apart = try #require(
            try await MetalGraphFusion.$fusesPostNormAdd.withValue(false) {
                try await backend.compile(graph)
            } as? MetalCompiledGraph)
        #expect(fused.stepCount == 1)
        #expect(apart.stepCount == 2)
        #expect(fused.barrierCount == apart.barrierCount - 1)
        func run(_ compiled: MetalCompiledGraph) throws -> [Float] {
            var outputs = ["out": try MutableTensor(dataType: .float32, shape: TensorShape([width, tokens]))]
            try compiled.execute(inputs: ["x": xView, "r": rView], outputs: &outputs, cache: nil)
            return try #require(outputs["out"]).view(named: "out").materialisedFloat32()
        }
        let got = try run(fused)
        let ref = try run(apart)
        #expect(got.allSatisfy { $0.isFinite })
        let differing = zip(got, ref).filter { $0.bitPattern != $1.bitPattern }
        #expect(
            differing.isEmpty,
            "tokens=\(tokens) hasGain=\(hasGain) normFirst=\(normFirst): \(differing.count)/\(total) differ")
    }
}
