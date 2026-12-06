import BasaltCore
import Testing

@testable import BasaltMetal

extension MetalGraphFusionTests {
    func rotations() throws -> ComputeGraph {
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

    @Test("at decode width both rotations fold into fused decode attention; with fused decode off only keys fold")
    func keyRotationIsAbsorbed() throws {
        let graph = try rotations()
        let readers = MetalValueReaders(of: graph)

        let fused = MetalGraphFusion(of: graph, readers: readers)
        #expect(fused.actions[0] == .folded)
        #expect(fused.actions[1] == .folded)
        guard case .fused(let fusedFold) = fused.actions[2] else {
            Issue.record("the attention node is not a fold host: \(fused.actions)")
            return
        }
        #expect(fusedFold.kind == .fusedDecodeAttention)
        #expect(fusedFold.host == 2)
        #expect(fusedFold.absorbed == [0, 1])
        #expect(fusedFold.dropped == ["qr", "kr"])
        #expect(fused.objections(against: graph, readers: readers).isEmpty)

        let fallback = MetalGraphFusion.$fusesDecodeAttention.withValue(false) {
            MetalGraphFusion(of: graph, readers: readers)
        }
        #expect(fallback.actions[0] == .emit)
        #expect(fallback.actions[1] == .folded)
        guard case .fused(let fold) = fallback.actions[2] else {
            Issue.record("the attention node is not a fold host: \(fallback.actions)")
            return
        }
        #expect(fold.kind == .rotatedAppend)
        #expect(fold.host == 2)
        #expect(fold.absorbed == [1])
        #expect(fold.dropped == ["kr"])
        #expect(fallback.objections(against: graph, readers: readers).isEmpty)
    }

    @Test("a fold that reaches backwards is covered in graph order")
    func coveredIsGraphOrder() throws {
        let graph = try rotations()
        let readers = MetalValueReaders(of: graph)
        let fusion = MetalGraphFusion(of: graph, readers: readers)
        guard case .fused(let fold) = fusion.actions[2] else { return }
        #expect(fold.covered == [0, 1, 2])
        let fallback = MetalGraphFusion.$fusesDecodeAttention.withValue(false) {
            MetalGraphFusion(of: graph, readers: readers)
        }
        guard case .fused(let rotFold) = fallback.actions[2] else { return }
        #expect(rotFold.covered == [1, 2])
    }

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
        #expect(fusion.objections(against: graph, readers: readers).isEmpty)
        let fallback = MetalGraphFusion.$fusesDecodeAttention.withValue(false) {
            MetalGraphFusion(of: graph, readers: readers)
        }
        #expect(fallback.actions[1] == .emit)
        #expect(fallback.actions[2] == .emit)
        #expect(fallback.objections(against: graph, readers: readers).isEmpty)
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
