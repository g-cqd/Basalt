import BasaltCore

/// The largest piece of a real transformer that this hardware will take as one
/// compiled region, built the way a planner would hand it over.
///
/// **Why it is the feed-forward and not the whole block.** A rotary embedding
/// has no MIL spelling here — the pairwise form needs `slice_by_index`, which is
/// rejected — so a block from any modern LLM is split around it whatever else
/// works. What is left on the large side of that split is the gated
/// feed-forward with its pre-normalisation and residual: seven nodes, three
/// weight-bearing projections, and roughly two thirds of a block's arithmetic.
/// A model with learned positional embeddings rather than rotary ones has no
/// such split and fuses whole.
///
/// Every projection is a 1x1 convolution over `[1, C, 1, S]`, which is the shape
/// the 9534 GFLOP/s measurement was taken in.
enum TransformerBlockFixture {
    /// Pre-norm gated feed-forward with a residual.
    ///
    /// ```text
    /// n    = rmsNorm(x, gain)
    /// gate = n · Wgateᵀ          silu
    /// up   = n · Wupᵀ            elementwise product
    /// down = (silu(gate) * up) · Wdownᵀ
    /// out  = x + down
    /// ```
    static func graph(
        channels: Int = 64, hidden: Int = 128, sequence: Int = 32
    ) throws -> ComputeGraph {
        let wide = try GraphFixtures.channelSequence(channels: channels, sequence: sequence)
        let inner = try GraphFixtures.channelSequence(channels: hidden, sequence: sequence)
        func value(_ name: String, _ shape: TensorShape) -> GraphValue {
            GraphValue(name: name, shape: shape, dataType: .float16)
        }
        return ComputeGraph(
            name: "ffn", inputs: [value("x", wide)], outputs: [value("block_out", wide)],
            constants: [
                "ffn_norm.weight": try GraphFixtures.constant(
                    "ffn_norm.weight", elementCount: channels, seed: 1),
                "ffn_gate.weight": try GraphFixtures.constant(
                    "ffn_gate.weight", elementCount: hidden * channels, seed: 2),
                "ffn_up.weight": try GraphFixtures.constant(
                    "ffn_up.weight", elementCount: hidden * channels, seed: 3),
                "ffn_down.weight": try GraphFixtures.constant(
                    "ffn_down.weight", elementCount: channels * hidden, seed: 4),
            ],
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: ["x", "ffn_norm.weight"],
                    output: value("n", wide), attributes: GraphAttributes(epsilon: 1e-5)),
                GraphNode(
                    operation: .matmul, inputs: ["n", "ffn_gate.weight"],
                    output: value("gate", inner)),
                GraphNode(
                    operation: .matmul, inputs: ["n", "ffn_up.weight"],
                    output: value("up", inner)),
                GraphNode(operation: .silu, inputs: ["gate"], output: value("activated", inner)),
                GraphNode(
                    operation: .multiply, inputs: ["activated", "up"],
                    output: value("gated", inner)),
                GraphNode(
                    operation: .matmul, inputs: ["gated", "ffn_down.weight"],
                    output: value("down", wide)),
                GraphNode(
                    operation: .add, inputs: ["x", "down"], output: value("block_out", wide)),
            ])
    }

    /// The other fusable half of a block: the normalisation and the three
    /// attention projections, which is everything up to the point rotary
    /// embedding forces a split.
    static func attentionProjections(
        channels: Int = 64, sequence: Int = 32
    ) throws -> ComputeGraph {
        let shape = try GraphFixtures.channelSequence(channels: channels, sequence: sequence)
        func value(_ name: String) -> GraphValue {
            GraphValue(name: name, shape: shape, dataType: .float16)
        }
        var constants: [String: TensorView] = [
            "attn_norm.weight": try GraphFixtures.constant(
                "attn_norm.weight", elementCount: channels, seed: 5)
        ]
        var nodes = [
            GraphNode(
                operation: .rmsNorm, inputs: ["x", "attn_norm.weight"], output: value("n"),
                attributes: GraphAttributes(epsilon: 1e-5))
        ]
        // Seeded by position, not by `hashValue`: String hashing is seeded per
        // process, so the fixture would differ between runs and a golden test
        // over the packed blob would be flaky in a way that looks like hardware.
        for (offset, projection) in ["q", "k", "v"].enumerated() {
            let name = "attn_\(projection).weight"
            constants[name] = try GraphFixtures.constant(
                name, elementCount: channels * channels, seed: 6 + offset)
            nodes.append(
                GraphNode(operation: .matmul, inputs: ["n", name], output: value(projection)))
        }
        return ComputeGraph(
            name: "attention_projections", inputs: [value("x")],
            outputs: [value("q"), value("k"), value("v")],
            constants: constants, nodes: nodes)
    }
}
