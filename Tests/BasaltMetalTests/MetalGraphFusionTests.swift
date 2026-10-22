import BasaltCore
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
    private func value(_ name: String, _ width: Int, _ tokens: Int) throws -> GraphValue {
        GraphValue(
            name: name, shape: try TensorShape([width, tokens]), dataType: .float32)
    }

    /// One node.
    ///
    /// - Complexity: O(1).
    private func node(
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
    private func feedForward(tokens: Int) throws -> ComputeGraph {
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

    /// At one position the same four nodes take the pairwise gate fold instead,
    /// which keeps the two projections independent.
    @Test("at one position the pairwise gate fold takes it")
    func onePositionKeepsTheGateFold() throws {
        let graph = try feedForward(tokens: 1)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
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

    // MARK: - The fold that reaches backwards

    /// A block's two rotations and the attention node that reads both.
    ///
    /// - Complexity: O(1).
    private func rotations() throws -> ComputeGraph {
        let headDimension = 4
        let heads = 2
        let keyValueHeads = 1
        let queryWidth = heads * headDimension
        let keyWidth = keyValueHeads * headDimension
        let rotation = GraphAttributes(
            theta: 10000, pairing: .interleaved, headDimension: headDimension)
        return ComputeGraph(
            name: "attn",
            inputs: [
                try value("q", queryWidth, 1), try value("k", keyWidth, 1),
                try value("v", keyWidth, 1),
                try value("qcos", queryWidth, 1), try value("qsin", queryWidth, 1),
                try value("kcos", keyWidth, 1), try value("ksin", keyWidth, 1)
            ],
            outputs: [try value("attended", queryWidth, 1)], constants: [:],
            nodes: [
                node(.rope, ["q", "qcos", "qsin"], try value("qr", queryWidth, 1), rotation),
                node(.rope, ["k", "kcos", "ksin"], try value("kr", keyWidth, 1), rotation),
                node(
                    .attention, ["qr", "kr", "v"], try value("attended", queryWidth, 1),
                    GraphAttributes(
                        scale: 0.5, headDimension: headDimension, headCount: heads,
                        keyValueHeadCount: keyValueHeads, layerIndex: 0))
            ])
    }

    /// The key rotation is absorbed by the attention node that stores it, and
    /// the query rotation is deliberately left alone.
    ///
    /// **Both halves of that are the point.** The two rotations are
    /// interchangeable to look at and are not interchangeable to fold: the key
    /// one empties the group they share, and the query one would leave the key
    /// one holding it. See ``MetalFoldPricingTests``, which prices both.
    @Test("the key rotation folds into the attention node and the query one does not")
    func keyRotationIsAbsorbed() throws {
        let graph = try rotations()
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        #expect(fusion.actions[0] == .emit)
        #expect(fusion.actions[1] == .folded)
        guard case .fused(let fold) = fusion.actions[2] else {
            Issue.record("the attention node is not a fold host: \(fusion.actions)")
            return
        }
        #expect(fold.kind == .rotatedAppend)
        #expect(fold.host == 2)
        #expect(fold.absorbed == [1])
        #expect(fold.dropped == ["kr"])
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// The absorbed node comes *before* the host, so the launch evaluates it
    /// first — and ``MetalGraphFusion/Fold/covered`` has to say so.
    ///
    /// Checked apart from the plan because it is what makes the availability
    /// objection mean anything for this fold: walking `covered` in graph order
    /// is what lets "no member reads what no earlier member wrote" be a real
    /// test rather than a vacuous one.
    @Test("a fold that reaches backwards is covered in graph order")
    func coveredIsGraphOrder() throws {
        let graph = try rotations()
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        guard case .fused(let fold) = fusion.actions[2] else { return }
        #expect(fold.covered == [1, 2])
        // And the epilogue folds are unmoved by the same change.
        let feed = try feedForward(tokens: 16)
        let plan = MetalGraphFusion(of: feed, readers: MetalValueReaders(of: feed))
        guard case .fused(let gated) = plan.actions[1] else { return }
        #expect(gated.covered == [1, 2, 3])
    }

    /// A second reader of the rotated keys means they must exist, so the fold
    /// that stops writing them is declined.
    @Test("a key rotation read twice is not folded away")
    func twiceReadRotationIsDeclined() throws {
        var graph = try rotations()
        graph = ComputeGraph(
            name: graph.name, inputs: graph.inputs,
            outputs: graph.outputs + [try value("kr", 4, 1)], constants: graph.constants,
            nodes: graph.nodes)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        #expect(fusion.actions[1] == .emit)
        #expect(fusion.actions[2] == .emit)
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    // MARK: - A node computed by more than one launch

    /// A normalisation and the two projections that read it.
    ///
    /// - Complexity: O(1).
    private func normalisedPair(tokens: Int) throws -> ComputeGraph {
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

    // MARK: - A projection's own bias

    /// A normalisation, the two projections that read it, and the bias each of
    /// them adds — Qwen2.5's attention shape, which is where the fold that
    /// removes a whole level of a block lives.
    ///
    /// `normalised`: whether the projections read a normalisation or
    /// the region's input directly. The second is what a projection whose
    /// packing declines the normalising twin looks like, and it is where
    /// ``MetalGraphFusion/Fold/Kind/biasedProjection`` is planned on its own.
    /// - Complexity: O(1).
    private func biasedPair(tokens: Int, normalised: Bool = true) throws -> ComputeGraph {
        let width = 8
        let inner = 4
        let weights = try MetalFixtures.tensor(
            shape: [inner, width], scheme: .none(.float32), seed: 7, name: "w")
        let gain = try MetalFixtures.tensor(
            shape: [inner], scheme: .none(.float32), seed: 9, name: "gain")
        let bias = try MetalFixtures.tensor(
            shape: [width], scheme: .none(.float32), seed: 11, name: "bias")
        let operand = normalised ? "n" : "h"
        // The lowering states `rowLength` on a bias at every width, so the
        // fixture does too — the fold's own guard is that it equals the whole
        // output, which is true at one position and false above it.
        let broadcast = GraphAttributes(rowLength: width)
        var nodes = [
            node(
                .matmul, [operand, "wq"], try value("q", width, tokens),
                GraphAttributes(transposeRight: true)),
            node(.add, ["q", "bq"], try value("qb", width, tokens), broadcast),
            node(
                .matmul, [operand, "wk"], try value("k", width, tokens),
                GraphAttributes(transposeRight: true)),
            node(.add, ["k", "bk"], try value("kb", width, tokens), broadcast)
        ]
        if normalised {
            nodes.insert(
                node(
                    .rmsNorm, ["h", "gain"], try value("n", inner, tokens),
                    GraphAttributes(epsilon: 1e-5)), at: 0)
        }
        return ComputeGraph(
            name: "attn", inputs: [try value("h", inner, tokens)],
            outputs: [try value("qb", width, tokens), try value("kb", width, tokens)],
            constants: ["wq": weights, "wk": weights, "gain": gain, "bq": bias, "bk": bias],
            nodes: nodes)
    }

    /// **The level this fold exists to remove.** Both projections absorb the
    /// normalisation *and* their own bias, so the three nodes of each become one
    /// launch and the two bias adds stop being a group of their own.
    @Test("a projection absorbs its bias and the normalisation it reads")
    func normalisedAndBiasedProjectionIsPlanned() throws {
        let graph = try biasedPair(tokens: 1)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        #expect(fusion.actions[0] == .folded)
        for (host, bias, product) in [(1, 2, "q"), (3, 4, "k")] {
            guard case .fused(let fold) = fusion.actions[host] else {
                Issue.record("node \(host) is not a fold host: \(fusion.actions)")
                return
            }
            #expect(fold.kind == .normalisedBiasedProjection)
            #expect(fold.absorbed == [0, bias])
            #expect(Set(fold.dropped) == ["n", product])
            // The normalisation is shared with the sibling projection; the bias
            // belongs to this launch alone. That distinction is the whole reason
            // `replicated` is a set.
            #expect(fold.replicated == [0])
            #expect(fold.covered == [0, host, bias])
            #expect(fusion.actions[bias] == .folded)
        }
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// Without a normalisation in front of it the same projection takes the bias
    /// on its own — which is what every MLX four-bit and K-quant projection does,
    /// their normalising twins having been priced out.
    @Test("a projection with no normalisation still absorbs its bias")
    func biasedProjectionIsPlannedAlone() throws {
        let graph = try biasedPair(tokens: 1, normalised: false)
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        for (host, bias, product) in [(0, 1, "q"), (2, 3, "k")] {
            guard case .fused(let fold) = fusion.actions[host] else {
                Issue.record("node \(host) is not a fold host: \(fusion.actions)")
                return
            }
            #expect(fold.kind == .biasedProjection)
            #expect(fold.absorbed == [bias])
            #expect(fold.dropped == [product])
            #expect(fold.replicated.isEmpty)
            #expect(fusion.actions[bias] == .folded)
        }
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
    }

    /// **Above one position the bias is a real broadcast and the fold is
    /// declined**, because the GEMV that would evaluate it reads one float per
    /// output row and a chunk's product has one per row *per position*. The
    /// guard is `rowLength`, which the lowering states at every width, rather
    /// than two extents that happen to coincide at one token.
    @Test("a bias above one position is left alone")
    func biasAboveOnePositionIsDeclined() throws {
        for normalised in [true, false] {
            let graph = try biasedPair(tokens: 16, normalised: normalised)
            let readers = MetalValueReaders(of: graph)
            let fusion = MetalGraphFusion(of: graph, readers: readers)
            for action in fusion.actions {
                guard case .fused(let fold) = action else { continue }
                #expect(fold.kind != .biasedProjection)
                #expect(fold.kind != .normalisedBiasedProjection)
            }
            #expect(fusion.objections(against: graph, readers: readers).isEmpty)
        }
    }

    /// **The relaxation is per node, and this is what says so.** The two folds
    /// share the normalisation, which is legal, and both also claim the *same
    /// bias add* — which neither replicates, and which is the plan
    /// ``MetalGraphFusion/Objection/absorbedTwice(node:by:and:)`` exists for.
    ///
    /// This is the shape a flag on the fold could not express: while replication
    /// was a property of the whole fold, naming a second absorbed node handed it
    /// the relaxation for free, and two launches each adding the same bias to a
    /// different destination would have been accepted.
    @Test("a bias two replicating folds both claim is still named")
    func exclusiveClaimInsideAReplicatingFoldIsRefused() throws {
        let graph = try biasedPair(tokens: 1)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [
            .folded,
            .fused(
                MetalGraphFusion.Fold(
                    kind: .normalisedBiasedProjection, host: 1, absorbed: [0, 2],
                    dropped: ["n", "q"], replicated: [0])),
            .folded,
            .fused(
                MetalGraphFusion.Fold(
                    kind: .normalisedBiasedProjection, host: 3, absorbed: [0, 2],
                    dropped: ["n", "k"], replicated: [0])),
            .emit
        ])
        let objections = plan.objections(against: graph, readers: readers)
        #expect(objections.contains(.absorbedTwice(node: 2, by: 1, and: 3)))
        #expect(!objections.contains(.absorbedTwice(node: 0, by: 1, and: 3)))
    }

    /// A fold that says it shares a node it does not compute would widen the set
    /// a drop is judged private to, which is the one direction that turns a real
    /// objection into silence.
    @Test("a fold replicating a node it does not absorb is named")
    func replicationWithoutAbsorptionIsRefused() throws {
        let graph = try normalisedPair(tokens: 1)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [
            .folded,
            .fused(
                MetalGraphFusion.Fold(
                    kind: .normalisedProjection, host: 1, absorbed: [0], dropped: ["n"],
                    replicated: [0, 2])),
            .emit
        ])
        #expect(
            plan.objections(against: graph, readers: readers)
                .contains(.replicatedButNotAbsorbed(host: 1, node: 2)))
    }

    /// Two folds may share a node only when *both* say they are recomputing it.
    ///
    /// A replicating fold and an exclusive one claiming the same node is a plan
    /// where one of the two is not doing what it says, and it stays an
    /// objection.
    @Test("a shared node claimed exclusively by either fold is still named")
    func mixedClaimsAreRefused() throws {
        let graph = try normalisedPair(tokens: 1)
        let readers = MetalValueReaders(of: graph)
        let plan = MetalGraphFusion(actions: [
            .folded,
            .fused(
                MetalGraphFusion.Fold(
                    kind: .normalisedProjection, host: 1, absorbed: [0], dropped: ["n"],
                    replicated: [0])),
            .fused(
                MetalGraphFusion.Fold(
                    kind: .residual, host: 2, absorbed: [0], dropped: ["n"]))
        ])
        #expect(
            plan.objections(against: graph, readers: readers)
                .contains(.absorbedTwice(node: 0, by: 1, and: 2)))
    }

    // MARK: - The reader analysis underneath

    /// The two counts are different questions and give different answers.
    @Test("uses and readers are counted differently")
    func usesAndReaders() throws {
        let graph = try feedForward(tokens: 16)
        let readers = MetalValueReaders(of: graph)
        // `x` feeds both projections: two nodes, two slots.
        #expect(readers.readers(of: "x") == [0, 1])
        #expect(readers.useCount(of: "x") == 2)
        // `y` is read by no node and handed back, so it has a use and no reader.
        #expect(readers.readers(of: "y").isEmpty)
        #expect(readers.useCount(of: "y") == 1)
        #expect(readers.producer(of: "y") == 3)
        #expect(readers.producer(of: "x") == nil)
        #expect(readers.isPrivate("u", to: [1, 2, 3]))
        #expect(!readers.isPrivate("y", to: [1, 2, 3]))
    }
}
