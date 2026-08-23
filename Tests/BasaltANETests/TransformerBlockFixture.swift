import BasaltCore

/// Transformer blocks, built the way a planner would hand them over.
///
/// **This used to be the feed-forward only**, because a rotary embedding was
/// recorded as having no MIL spelling and every block of every modern model
/// split around it. It has one, so ``wholeBlock(channels:hidden:sequence:)``
/// is now the fixture that matters: pre-normalisation, three projections, both
/// rotary embeddings, the attention core, the output projection, the residual
/// and the gated feed-forward — sixteen nodes, seven weight matrices, one
/// procedure. The feed-forward on its own stays because it is what the split
/// used to leave behind, and the comparison between them is the measurement.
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

    /// A complete transformer block: attention with rotary embedding, then the
    /// feed-forward, in one region.
    ///
    /// ```text
    /// n      = rmsNorm(x, attn_norm)
    /// q,k,v  = n · Wqᵀ, n · Wkᵀ, n · Wvᵀ
    /// qr,kr  = rope(q, cos, sin), rope(k, cos, sin)
    /// scores = qr · krᵀ                      scaled softmax over the keys
    /// ctx    = attn · v
    /// h      = x + ctx · Woᵀ
    /// out    = h + feed-forward(h)
    /// ```
    ///
    /// Single-head, because the attention core contracts over the whole channel
    /// axis and ``GraphOperation`` has no node for the per-head slice that
    /// multi-head would need — a gap in the graph IR rather than in this
    /// hardware, and not the one this fixture was rewritten for. The rotary
    /// embedding itself is multi-head wherever `headDimension` says so.
    ///
    /// - Complexity: O(1) to build; sixteen nodes.
    static func wholeBlock(
        channels: Int = 32, hidden: Int = 64, sequence: Int = 16
    ) throws -> ComputeGraph {
        let wide = try GraphFixtures.channelSequence(channels: channels, sequence: sequence)
        let inner = try GraphFixtures.channelSequence(channels: hidden, sequence: sequence)
        let square = try GraphFixtures.matrix(rows: sequence, columns: sequence)
        func value(_ name: String, _ shape: TensorShape) -> GraphValue {
            GraphValue(name: name, shape: shape, dataType: .float16)
        }
        var constants: [String: TensorView] = [
            "attn_norm.weight": try GraphFixtures.constant(
                "attn_norm.weight", elementCount: channels, seed: 5),
            "ffn_norm.weight": try GraphFixtures.constant(
                "ffn_norm.weight", elementCount: channels, seed: 1),
            "ffn_gate.weight": try GraphFixtures.constant(
                "ffn_gate.weight", elementCount: hidden * channels, seed: 2),
            "ffn_up.weight": try GraphFixtures.constant(
                "ffn_up.weight", elementCount: hidden * channels, seed: 3),
            "ffn_down.weight": try GraphFixtures.constant(
                "ffn_down.weight", elementCount: channels * hidden, seed: 4),
        ]
        for (offset, projection) in ["q", "k", "v", "output"].enumerated() {
            constants["attn_\(projection).weight"] = try GraphFixtures.constant(
                "attn_\(projection).weight", elementCount: channels * channels, seed: 6 + offset)
        }
        let scale = 1 / Float(channels).squareRoot()
        return ComputeGraph(
            name: "block",
            inputs: [
                value("x", wide), value("rcos", wide), value("rsin", wide),
            ],
            outputs: [value("block_out", wide)],
            constants: constants,
            nodes: [
                GraphNode(
                    operation: .rmsNorm, inputs: ["x", "attn_norm.weight"],
                    output: value("n", wide), attributes: GraphAttributes(epsilon: 1e-5)),
                GraphNode(
                    operation: .matmul, inputs: ["n", "attn_q.weight"], output: value("q", wide)),
                GraphNode(
                    operation: .matmul, inputs: ["n", "attn_k.weight"], output: value("k", wide)),
                GraphNode(
                    operation: .matmul, inputs: ["n", "attn_v.weight"], output: value("v", wide)),
                GraphNode(
                    operation: .rope, inputs: ["q", "rcos", "rsin"], output: value("qr", wide),
                    attributes: GraphAttributes(
                        theta: 10000, pairing: .halved, headDimension: channels)),
                GraphNode(
                    operation: .rope, inputs: ["k", "rcos", "rsin"], output: value("kr", wide),
                    attributes: GraphAttributes(
                        theta: 10000, pairing: .halved, headDimension: channels)),
                GraphNode(
                    operation: .matmul, inputs: ["qr", "kr"], output: value("scores", square)),
                GraphNode(
                    operation: .softmax, inputs: ["scores"], output: value("attn", square),
                    attributes: GraphAttributes(scale: scale)),
                GraphNode(
                    operation: .matmul, inputs: ["attn", "v"], output: value("ctx", wide),
                    attributes: GraphAttributes(transposeRight: false)),
                GraphNode(
                    operation: .matmul, inputs: ["ctx", "attn_output.weight"],
                    output: value("projected", wide)),
                GraphNode(
                    operation: .add, inputs: ["x", "projected"], output: value("h", wide)),
                GraphNode(
                    operation: .rmsNorm, inputs: ["h", "ffn_norm.weight"],
                    output: value("fn", wide), attributes: GraphAttributes(epsilon: 1e-5)),
                GraphNode(
                    operation: .matmul, inputs: ["fn", "ffn_gate.weight"],
                    output: value("gate", inner)),
                GraphNode(
                    operation: .matmul, inputs: ["fn", "ffn_up.weight"],
                    output: value("up", inner)),
                GraphNode(operation: .silu, inputs: ["gate"], output: value("activated", inner)),
                GraphNode(
                    operation: .multiply, inputs: ["activated", "up"],
                    output: value("gated", inner)),
                GraphNode(
                    operation: .matmul, inputs: ["gated", "ffn_down.weight"],
                    output: value("down", wide)),
                GraphNode(
                    operation: .add, inputs: ["h", "down"], output: value("block_out", wide)),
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
