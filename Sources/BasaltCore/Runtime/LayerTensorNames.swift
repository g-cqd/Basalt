/// Resolves one transformer block's tensors, whichever naming convention the file uses, by presence rather than by ``ModelWeights/format`` (so a converter that mixes conventions still loads). Optional names are not conveniences: each is a term in the arithmetic that the header usually says nothing about — the tensor's presence is the only announcement, and a resolved optional name instructs ``TransformerLayer`` to compute one more term.
public struct LayerTensorNames: Sendable, Hashable {
    /// `nil` for a block that normalises only after its sub-blocks (OLMo 2, EXAONE 4) and reads the residual stream unnormalised on the way in.
    public let attentionNorm: String?
    public let query: String
    public let key: String
    public let value: String
    public let attentionOutput: String
    /// `nil` for the same reason as ``attentionNorm``.
    public let feedForwardNorm: String?
    public let gate: String
    public let up: String
    public let down: String

    public let attentionPostNorm: String?

    public let feedForwardPostNorm: String?

    /// Gemma3/Qwen3's per-head query normalisation gain is `headDimension` long, not `headCount · headDimension` — the whole of what makes the axis a trap.
    public let queryNorm: String?

    public let keyNorm: String?

    /// Qwen2 has a query-projection bias, llama does not, and neither says so in its header.
    public let queryBias: String?

    public let keyBias: String?
    public let valueBias: String?

    /// Rarer than the other three (Qwen2 biases Q/K/V but not its output); resolved for the same reason — an unresolved bias disagrees with the checkpoint by a constant per feature, forever.
    public let attentionOutputBias: String?

    /// Added *before* the activation, making this the one ordering point in the feed-forward.
    public let gateBias: String?

    public let upBias: String?
    public let downBias: String?

    private struct Convention {
        let attentionNorm: String
        let query: String
        let key: String
        let value: String
        let attentionOutput: String

        /// Most specific first: a checkpoint with a dedicated pre-feed-forward gain uses that one, and only a checkpoint without it means what llama means by `post_attention_layernorm`.
        let feedForwardNorm: [String]

        let gate: String
        let up: String
        let down: String
        let attentionPostNorm: [String]
        let feedForwardPostNorm: [String]
        let queryNorm: String
        let keyNorm: String
    }

    private static func gguf(_ index: Int) -> Convention {
        Convention(
            attentionNorm: "blk.\(index).attn_norm.weight",
            query: "blk.\(index).attn_q.weight",
            key: "blk.\(index).attn_k.weight",
            value: "blk.\(index).attn_v.weight",
            attentionOutput: "blk.\(index).attn_output.weight",
            feedForwardNorm: ["blk.\(index).ffn_norm.weight"],
            gate: "blk.\(index).ffn_gate.weight",
            up: "blk.\(index).ffn_up.weight",
            down: "blk.\(index).ffn_down.weight",
            attentionPostNorm: ["blk.\(index).post_attention_norm.weight"],
            // `post_ffw_norm` (llama.cpp's own Gemma2/3 converter) and `ffn_post_norm` (other converters) name the same tensor; knowing only one runs the other checkpoint a normalisation short.
            feedForwardPostNorm: [
                "blk.\(index).post_ffw_norm.weight", "blk.\(index).ffn_post_norm.weight",
            ],
            queryNorm: "blk.\(index).attn_q_norm.weight",
            keyNorm: "blk.\(index).attn_k_norm.weight")
    }

    private static func huggingFace(_ index: Int) -> Convention {
        Convention(
            attentionNorm: "model.layers.\(index).input_layernorm.weight",
            query: "model.layers.\(index).self_attn.q_proj.weight",
            key: "model.layers.\(index).self_attn.k_proj.weight",
            value: "model.layers.\(index).self_attn.v_proj.weight",
            attentionOutput: "model.layers.\(index).self_attn.o_proj.weight",
            // The one genuinely ambiguous spelling: llama's `post_attention_layernorm` sits before its feed-forward, but Gemma reuses that name for the gain after attention and uses `pre_feedforward_layernorm` before the feed-forward. Reading a Gemma with llama's table resolves every tensor but normalises the wrong things.
            feedForwardNorm: [
                "model.layers.\(index).pre_feedforward_layernorm.weight",
                "model.layers.\(index).post_attention_layernorm.weight",
            ],
            gate: "model.layers.\(index).mlp.gate_proj.weight",
            up: "model.layers.\(index).mlp.up_proj.weight",
            down: "model.layers.\(index).mlp.down_proj.weight",
            attentionPostNorm: ["model.layers.\(index).post_attention_layernorm.weight"],
            feedForwardPostNorm: ["model.layers.\(index).post_feedforward_layernorm.weight"],
            queryNorm: "model.layers.\(index).self_attn.q_norm.weight",
            keyNorm: "model.layers.\(index).self_attn.k_norm.weight")
    }

    /// Derived rather than listed a second time per convention: both spell it as the weight name with `.bias` for `.weight`, and a duplicated table is a table that drifts.
    public static func biasName(besides weight: String) -> String {
        weight.hasSuffix(".weight")
            ? weight.dropLast("weight".count) + "bias" : weight + ".bias"
    }

    public init(layer index: Int, in weights: ModelWeights) throws(EngineError) {
        for convention in [Self.gguf(index), Self.huggingFace(index)] {
            guard weights.contains(convention.query) else { continue }
            // The last candidate is the fallback rather than `nil`, so a missing feed-forward gain fails later by name instead of by empty string.
            let feedForwardNorm =
                convention.feedForwardNorm.first(where: weights.contains)
                ?? convention.feedForwardNorm[convention.feedForwardNorm.count - 1]
            // Resolved by presence, not by convention: a pre-norm-absent block has no such tensor, and demanding one refuses a family this runtime can otherwise run. A block that has neither pre- nor post-normalisation is a different matter and is refused at the gate.
            self.attentionNorm =
                weights.contains(convention.attentionNorm) ? convention.attentionNorm : nil
            self.query = convention.query
            self.key = convention.key
            self.value = convention.value
            self.attentionOutput = convention.attentionOutput
            self.feedForwardNorm =
                weights.contains(feedForwardNorm) ? feedForwardNorm : nil
            self.gate = convention.gate
            self.up = convention.up
            self.down = convention.down
            // Excluding the name already taken as the feed-forward's gain keeps a llama from acquiring a post-normalisation it was never trained with: `post_attention_layernorm` is a candidate for both and cannot be both.
            self.attentionPostNorm = convention.attentionPostNorm.first {
                $0 != feedForwardNorm && weights.contains($0)
            }
            self.feedForwardPostNorm = convention.feedForwardPostNorm
                .first(where: weights.contains)
            self.queryNorm = weights.contains(convention.queryNorm) ? convention.queryNorm : nil
            self.keyNorm = weights.contains(convention.keyNorm) ? convention.keyNorm : nil
            func bias(of weight: String) -> String? {
                let name = Self.biasName(besides: weight)
                return weights.contains(name) ? name : nil
            }
            self.queryBias = bias(of: convention.query)
            self.keyBias = bias(of: convention.key)
            self.valueBias = bias(of: convention.value)
            self.attentionOutputBias = bias(of: convention.attentionOutput)
            self.gateBias = bias(of: convention.gate)
            self.upBias = bias(of: convention.up)
            self.downBias = bias(of: convention.down)
            return
        }
        throw EngineError.missingTensor(name: "blk.\(index).attn_q.weight")
    }

    /// Resolved by convention (only ``query`` is checked for presence before a convention is chosen), so a name here isn't necessarily one the file contains — ``ArchitectureSupport`` closes that gap at the gate, before a checkpoint dies on its first forward pass naming a tensor it never had.
    public var required: [String] {
        [
            query, key, value, attentionOutput, gate, up, down,
        ] + [attentionNorm, feedForwardNorm].compactMap(\.self)
    }

    public var all: [String] {
        required
            + [
                attentionPostNorm, feedForwardPostNorm, queryNorm, keyNorm, queryBias, keyBias,
                valueBias, attentionOutputBias, gateBias, upBias, downBias,
            ].compactMap(\.self)
    }
}
