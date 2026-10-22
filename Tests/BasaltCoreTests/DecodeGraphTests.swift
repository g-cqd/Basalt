import Foundation
import Testing

@testable import BasaltCore

/// The decode step's lowering: what it emits, what it refuses, and the one piece
/// of arithmetic it performs itself.
///
/// No backend is involved. These are questions about the *description* — does
/// every optional term a checkpoint can ship become a node, is every value
/// defined before it is read, is a term this IR cannot spell refused by name
/// rather than approximated — and the answers must not depend on which silicon
/// happens to be in the machine.
@Suite("Decode graph lowering")
struct DecodeGraphTests {
    private func graph(
        layers: Int = 2, extraTensors: [String] = []
    ) throws -> (graph: ComputeGraph, weights: ModelWeights) {
        let weights = try SyntheticWeights.llama(
            layers: layers, extraTensors: ["output.weight"] + extraTensors)
        return (
            try DecodeGraph.lower(
                of: weights, support: try ArchitectureSupport(of: weights), layerCount: layers,
                outputNorm: "output_norm.weight", head: "output.weight"),
            weights
        )
    }

    private func count(_ graph: ComputeGraph, _ operation: GraphOperation) -> Int {
        graph.nodes.filter { $0.operation == operation }.count
    }

    // MARK: - Shape

    @Test func `a llama-shaped block lowers to sixteen nodes and the model to one region`()
        throws
    {
        let (sut, _) = try graph(layers: 3)
        // Per block: one pre-normalisation, three projections, two rotations,
        // attention, the output projection, the residual add, the second
        // normalisation, gate, up, the activation, the gating multiply, down,
        // the second residual. Plus the final normalisation and the head.
        #expect(sut.nodes.count == 3 * 16 + 2)
        #expect(count(sut, .attention) == 3)
        #expect(count(sut, .rope) == 6)
        #expect(count(sut, .matmul) == 3 * 7 + 1)
        #expect(count(sut, .rmsNorm) == 3 * 2 + 1)
        // Five values per token — the embedding row and four rotation tables —
        // and one read back.
        #expect(sut.inputs.count == 5)
        #expect(sut.outputs.map(\.name) == [DecodeGraph.logitsName])
        try sut.validate()
    }

    @Test func `every value is defined before it is read`() throws {
        let (sut, _) = try graph(layers: 2)
        var defined = Set(sut.inputs.map(\.name))
        defined.formUnion(sut.constants.keys)
        for node in sut.nodes {
            for operand in node.inputs {
                #expect(
                    defined.contains(operand),
                    "\(node.operation.rawValue) reads \(operand) before it exists")
            }
            #expect(
                defined.insert(node.output.name).inserted,
                "\(node.output.name) is written twice; one block would read another's activations")
        }
    }

    @Test func `the weights are constants and the embedding table is not`() throws {
        let (sut, _) = try graph(layers: 2)
        // The head is compiled in; the embedding *table* is not, because only
        // one row of it enters a step and that row is an input.
        #expect(sut.constants["output.weight"] != nil)
        #expect(sut.constants["token_embd.weight"] == nil)
        #expect(sut.constants["blk.1.ffn_down.weight"] != nil)
    }

    // MARK: - Optional terms

    @Test func `an optional term becomes a node only when the checkpoint ships its tensor`()
        throws
    {
        let (plain, _) = try graph(layers: 1)
        let (withPostNorms, _) = try graph(
            layers: 1,
            extraTensors: [
                "blk.0.post_attention_norm.weight", "blk.0.post_ffw_norm.weight"
            ])
        let (withHeadNorms, _) = try graph(
            layers: 1,
            extraTensors: ["blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight"])
        let (withBiases, _) = try graph(
            layers: 1,
            extraTensors: ["blk.0.attn_q.bias", "blk.0.attn_k.bias", "blk.0.attn_v.bias"])

        #expect(count(withPostNorms, .rmsNorm) == count(plain, .rmsNorm) + 2)
        #expect(count(withHeadNorms, .rmsNorm) == count(plain, .rmsNorm) + 2)
        // A bias is an elementwise add, exact only at one token — which is what
        // makes this a decode lowering and nothing else.
        #expect(count(withBiases, .add) == count(plain, .add) + 3)
    }

    @Test func `a per-head normalisation reduces over one head, not over every head at once`()
        throws
    {
        let (sut, weights) = try graph(
            layers: 1, extraTensors: ["blk.0.attn_q_norm.weight"])
        let headDimension = weights.architecture.headDimension
        guard let node = sut.nodes.first(where: { $0.output.name == "blk0.q_norm" }) else {
            Issue.record("the per-head normalisation was not emitted")
            return
        }
        // The row the reduction walks is one head. Declaring it the projection's
        // full width would produce one scale where there should be `heads` of
        // them, and it would not even fail loudly on a single-head model.
        #expect(node.output.shape.leadingDimension == headDimension)
        #expect(
            node.output.shape.elementCount
                == weights.architecture.headCount * headDimension)
    }

    // MARK: - The attention node

    @Test func `the attention node carries everything a cache needs and guesses nothing`()
        throws
    {
        let (sut, weights) = try graph(layers: 2)
        let attention = sut.nodes.filter { $0.operation == .attention }
        #expect(attention.count == 2)
        for (index, node) in attention.enumerated() {
            #expect(node.inputs.count == 3, "queries, keys and values")
            #expect(node.attributes.layerIndex == index)
            #expect(node.attributes.headCount == weights.architecture.headCount)
            #expect(
                node.attributes.keyValueHeadCount == weights.architecture.keyValueHeadCount)
            #expect(node.attributes.headDimension == weights.architecture.headDimension)
            let expected = 1 / Float(weights.architecture.headDimension).squareRoot()
            #expect(node.attributes.scale == expected)
        }
    }

    // MARK: - Refusals

    @Test func `a tanh-approximated GeLU is refused by name rather than substituted`() throws {
        #expect(try TransformerBlockLowering.activation(.silu) == .silu)
        #expect(try TransformerBlockLowering.activation(.gelu) == .gelu)
        // The two forms differ by up to 0.003 absolute, which is small until it
        // is the difference between two token logits.
        #expect(throws: EngineError.self) {
            _ = try TransformerBlockLowering.activation(.geluTanh)
        }
    }

    @Test func `a cap on the attention scores is refused by the region and run by the block`()
        throws
    {
        // ``GraphOperation/attention`` fuses the score, the mask, the softmax
        // and the weighted sum into one node, and the only thing
        // ``GraphAttributes`` says about what happens between a score and its
        // exponential is the scale. A `softcap` attribute beside it would be
        // honoured by whichever graph backend was taught about it and ignored by
        // the others, and a cap applied on one path and not another is worse
        // than a cap applied on neither: the two paths would disagree about what
        // the checkpoint means and both would produce fluent text.
        //
        // So the region declines, by name, and the model keeps the
        // per-operation path — which carries the term on
        // ``SoftmaxRequest/softcap`` and is checked to apply it in
        // `AttentionSoftcapTests`.
        let weights = try SyntheticWeights.llama(
            layers: 2, extraTensors: ["output.weight"],
            metadata: [("attn_logit_softcapping", .float(50))])
        let support = try ArchitectureSupport(of: weights)
        #expect(support.attentionLogitSoftcap == 50, "the checkpoint's cap was not read at all")
        do {
            _ = try DecodeGraph.lower(
                of: weights, support: support, layerCount: 2,
                outputNorm: "output_norm.weight", head: "output.weight")
            Issue.record("the region was built and would have dropped the cap")
        } catch {
            guard case .unsupportedArchitecture(let feature, _) = error else {
                Issue.record("lowered and failed for another reason: \(error)")
                return
            }
            #expect(feature == "attention logit softcapping in a compiled region")
        }

        // And a checkpoint that does not cap still lowers, so the refusal is
        // about the term and not about the shape of the fixture.
        let plain = try SyntheticWeights.llama(layers: 2, extraTensors: ["output.weight"])
        _ = try DecodeGraph.lower(
            of: plain, support: try ArchitectureSupport(of: plain), layerCount: 2,
            outputNorm: "output_norm.weight", head: "output.weight")
    }

    @Test func `a region over many tokens carries the batch in every shape`() throws {
        let weights = try SyntheticWeights.llama(layers: 1, extraTensors: ["output.weight"])
        let support = try ArchitectureSupport(of: weights)
        let graph = try DecodeGraph.lower(
            of: weights, support: support, layerCount: 1,
            outputNorm: "output_norm.weight", head: "output.weight", tokenCount: 6)
        // The outer extent of every activation is the batch. A node that still
        // said one would read the first position's row for all six, which is a
        // model that ignores its own prompt and says so nowhere.
        for value in graph.inputs {
            #expect(value.shape.dimensions.last == 6, "input \(value.name) is not batched")
        }
        for node in graph.nodes where node.operation != .rmsNorm {
            #expect(
                node.output.shape.elementCount % 6 == 0,
                "\(node.output.name) does not divide into six positions")
        }
    }

    @Test func `a projection bias is a declared broadcast at every width`() throws {
        // Qwen2 ships q, k and v biases; llama ships none. The bias add is exact
        // as a plain elementwise add only where a bias row and an output are the
        // same shape, which is only at one position — so the width it repeats
        // over is carried on the node rather than inferred from two operand
        // sizes that happen to agree there.
        let weights = try SyntheticWeights.llama(
            layers: 1, extraTensors: ["output.weight", "blk.0.attn_q.bias"])
        let support = try ArchitectureSupport(of: weights)
        for tokens in [1, 4] {
            let graph = try DecodeGraph.lower(
                of: weights, support: support, layerCount: 1,
                outputNorm: "output_norm.weight", head: "output.weight", tokenCount: tokens)
            let biased = graph.nodes.first { $0.output.name.hasSuffix("_biased") }
            #expect(biased?.attributes.rowLength != nil, "the bias add declares no row width")
            #expect(biased?.attributes.rowLength == biased?.output.shape.leadingDimension)
        }
    }

    @Test func `a prefill region ends at the normalisation`() throws {
        let weights = try SyntheticWeights.llama(layers: 2, extraTensors: ["output.weight"])
        let support = try ArchitectureSupport(of: weights)
        let graph = try DecodeGraph.lower(
            of: weights, support: support, layerCount: 2,
            outputNorm: "output_norm.weight", head: nil, tokenCount: 5)
        #expect(graph.outputs.count == 1)
        #expect(graph.outputs.first?.name == DecodeGraph.normalisedName)
        // The head is the one term a prompt does not want batched: it is the
        // widest projection in the model and 4 of its 5 rows would be discarded.
        #expect(!graph.constants.keys.contains("output.weight"))
        #expect(graph.nodes.last?.operation == .rmsNorm)
    }

    @Test func `a value emitted twice is refused where it happens`() throws {
        var builder = DecodeGraphBuilder(tokenCount: 1, inputs: ["x"])
        _ = try builder.emit(.identity, ["x"], named: "y", shape: [4, 1])
        #expect(throws: EngineError.self) {
            _ = try builder.emit(.identity, ["x"], named: "y", shape: [4, 1])
        }
    }

    // MARK: - The rotation tables

    @Test(arguments: [RotaryPairing.interleaved, .halved])
    func `the rotation tables hold one angle per pair, at the activation's own shape`(
        pairing: RotaryPairing
    ) throws {
        let headDimension = 6
        let heads = 3
        let positions = [0, 5, 41]
        let frequencies = (0 ..< (headDimension / 2))
            .map {
                1 / powf(10_000, Float(2 * $0) / Float(headDimension))
            }
        let shape = try TensorShape([heads * headDimension, positions.count])
        var cosine = MutableTensor(dataType: .float32, shape: shape)
        var sine = MutableTensor(dataType: .float32, shape: shape)
        DecodeGraphBuilder.RotaryTables.fill(
            cosine: &cosine, sine: &sine, positions: positions, heads: heads,
            schedule: DecodeGraphBuilder.RotaryTables.Schedule(
                headDimension: headDimension, pairing: pairing, inverseFrequencies: frequencies))

        let cosines = try cosine.toFloat32Array()
        let sines = try sine.toFloat32Array()
        let half = headDimension / 2
        for (index, position) in positions.enumerated() {
            for head in 0 ..< heads {
                let base = (index * heads + head) * headDimension
                for pair in 0 ..< half {
                    let angle = Float(position) * frequencies[pair]
                    let (first, second) =
                        switch pairing {
                            case .interleaved: (2 * pair, 2 * pair + 1)
                            case .halved: (pair, pair + half)
                        }
                    // Both elements of a pair hold the same angle: that
                    // redundancy is what lets a kernel apply the rotation with
                    // two multiplies and an add and no knowledge of the pairing.
                    #expect(cosines[base + first] == cosf(angle))
                    #expect(cosines[base + second] == cosf(angle))
                    #expect(sines[base + first] == sinf(angle))
                    #expect(sines[base + second] == sinf(angle))
                }
            }
        }
    }
}
