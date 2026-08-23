/// Resolves one transformer block's tensors, whichever convention the file uses.
///
/// This is where format-blindness is actually achieved. GGUF calls a block's
/// query projection `blk.0.attn_q.weight` and a Hugging Face or MLX export
/// calls it `model.layers.0.self_attn.q_proj.weight`; nothing else about the
/// two differs by the time the runtime sees them, because the loaders already
/// reconciled shapes, packings and hyperparameters. So the last difference is
/// resolved once, by asking the model which names it actually has, and the
/// runtime never branches on format again.
///
/// Resolution is by presence rather than by ``ModelWeights/format``, because a
/// converter that mixes conventions — and they exist — then still loads.
public struct LayerTensorNames: Sendable, Hashable {
    public let attentionNorm: String
    public let query: String
    public let key: String
    public let value: String
    public let attentionOutput: String
    public let feedForwardNorm: String
    public let gate: String
    public let up: String
    public let down: String

    /// Candidate spellings, most specific first.
    private static let conventions: [@Sendable (Int) -> [String: String]] = [
        // llama.cpp / GGUF
        { index in
            [
                "attentionNorm": "blk.\(index).attn_norm.weight",
                "query": "blk.\(index).attn_q.weight",
                "key": "blk.\(index).attn_k.weight",
                "value": "blk.\(index).attn_v.weight",
                "attentionOutput": "blk.\(index).attn_output.weight",
                "feedForwardNorm": "blk.\(index).ffn_norm.weight",
                "gate": "blk.\(index).ffn_gate.weight",
                "up": "blk.\(index).ffn_up.weight",
                "down": "blk.\(index).ffn_down.weight",
            ]
        },
        // Hugging Face / MLX
        { index in
            [
                "attentionNorm": "model.layers.\(index).input_layernorm.weight",
                "query": "model.layers.\(index).self_attn.q_proj.weight",
                "key": "model.layers.\(index).self_attn.k_proj.weight",
                "value": "model.layers.\(index).self_attn.v_proj.weight",
                "attentionOutput": "model.layers.\(index).self_attn.o_proj.weight",
                "feedForwardNorm": "model.layers.\(index).post_attention_layernorm.weight",
                "gate": "model.layers.\(index).mlp.gate_proj.weight",
                "up": "model.layers.\(index).mlp.up_proj.weight",
                "down": "model.layers.\(index).mlp.down_proj.weight",
            ]
        },
    ]

    /// Finds layer `index`'s tensors in `weights`.
    ///
    /// - Throws: ``EngineError/missingTensor(name:)`` naming the query
    ///   projection under the first convention, since a model with neither is
    ///   not a decoder-only transformer this runtime can drive and the query
    ///   projection is the most recognisable thing to have looked for.
    /// - Complexity: O(1) — a fixed number of dictionary lookups.
    public init(layer index: Int, in weights: ModelWeights) throws(EngineError) {
        for convention in Self.conventions {
            let names = convention(index)
            guard let query = names["query"], weights.contains(query) else { continue }
            self.attentionNorm = names["attentionNorm"] ?? ""
            self.query = query
            self.key = names["key"] ?? ""
            self.value = names["value"] ?? ""
            self.attentionOutput = names["attentionOutput"] ?? ""
            self.feedForwardNorm = names["feedForwardNorm"] ?? ""
            self.gate = names["gate"] ?? ""
            self.up = names["up"] ?? ""
            self.down = names["down"] ?? ""
            return
        }
        throw EngineError.missingTensor(name: "blk.\(index).attn_q.weight")
    }

    /// Every name, for a caller that wants to check they all exist before
    /// starting.
    public var all: [String] {
        [
            attentionNorm, query, key, value, attentionOutput,
            feedForwardNorm, gate, up, down,
        ]
    }
}
