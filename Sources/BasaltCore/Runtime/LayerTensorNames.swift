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
///
/// ### Optional names are how an architectural term is detected
/// Nine tensors are required and the rest are optional, and the optional ones
/// are not conveniences: each is a *term in the arithmetic* that the header
/// usually says nothing about. A Qwen2 export announces nothing about its
/// attention biases and a Gemma3 announces nothing about its QK normalisation;
/// both simply ship the tensor. So the tensor is the announcement, and an
/// optional name that resolves is an instruction to ``TransformerLayer`` to
/// compute one more term.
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

    /// The gain of the normalisation applied to the attention output *before*
    /// it rejoins the residual stream, or `nil` for the llama shape that has
    /// none.
    public let attentionPostNorm: String?

    /// The same for the feed-forward's output.
    public let feedForwardPostNorm: String?

    /// The gain of the normalisation applied to each *head* of the query
    /// projection, before the rotation. Gemma3 and Qwen3 have one; it is
    /// `headDimension` long, not `headCount · headDimension`, and that is the
    /// whole of what makes the axis a trap.
    public let queryNorm: String?

    /// The same for the key projection.
    public let keyNorm: String?

    /// The bias added to the query projection, or `nil`. Qwen2 has one, llama
    /// does not, and neither says so in its header.
    public let queryBias: String?

    public let keyBias: String?
    public let valueBias: String?

    /// The bias on the attention output projection. Rarer than the other three
    /// — Qwen2 biases its queries, keys and values and not its output — and
    /// resolved for the same reason: a checkpoint that has one and a runtime
    /// that ignores it disagree by a constant per feature, forever.
    public let attentionOutputBias: String?

    /// The bias on the gate projection, which is added *before* the activation
    /// and is therefore the one ordering point in the feed-forward.
    public let gateBias: String?

    public let upBias: String?
    public let downBias: String?

    /// One naming scheme's spellings for a single block.
    ///
    /// Candidate lists rather than single names wherever two exports disagree
    /// about which tensor a spelling refers to. Everything else is a fixed
    /// string, because everything else means the same thing everywhere.
    private struct Convention {
        let attentionNorm: String
        let query: String
        let key: String
        let value: String
        let attentionOutput: String

        /// Most specific first. A checkpoint with a *dedicated* pre-feed-forward
        /// gain uses that one, and only a checkpoint without it means what a
        /// llama means by `post_attention_layernorm`.
        let feedForwardNorm: [String]

        let gate: String
        let up: String
        let down: String
        let attentionPostNorm: [String]
        let feedForwardPostNorm: [String]
        let queryNorm: String
        let keyNorm: String
    }

    /// llama.cpp / GGUF.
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
            // `post_ffw_norm` is what llama.cpp's own converter writes for
            // Gemma2 and Gemma3; `ffn_post_norm` is the spelling other
            // converters chose for the same tensor. Knowing only one of them
            // would run the other checkpoint a normalisation short.
            feedForwardPostNorm: [
                "blk.\(index).post_ffw_norm.weight", "blk.\(index).ffn_post_norm.weight",
            ],
            queryNorm: "blk.\(index).attn_q_norm.weight",
            keyNorm: "blk.\(index).attn_k_norm.weight")
    }

    /// Hugging Face / MLX.
    private static func huggingFace(_ index: Int) -> Convention {
        Convention(
            attentionNorm: "model.layers.\(index).input_layernorm.weight",
            query: "model.layers.\(index).self_attn.q_proj.weight",
            key: "model.layers.\(index).self_attn.k_proj.weight",
            value: "model.layers.\(index).self_attn.v_proj.weight",
            attentionOutput: "model.layers.\(index).self_attn.o_proj.weight",
            // The one genuinely ambiguous spelling in either convention. A
            // llama calls the gain *before* its feed-forward
            // `post_attention_layernorm`; a Gemma calls the one *after its
            // attention* by that same name and puts `pre_feedforward_layernorm`
            // before the feed-forward. Reading a Gemma with a llama's table
            // resolves every tensor, misses nothing, normalises the attention
            // output twice and the feed-forward input not at all, and produces
            // fluent text that means something else.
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

    /// The bias that sits beside a projection's weights: the same name with
    /// `.bias` in place of `.weight`.
    ///
    /// Derived rather than listed a second time per convention, because both
    /// conventions spell it that way and a duplicated table is a table that
    /// drifts — `blk.0.attn_q.weight` becomes `blk.0.attn_q.bias` and
    /// `model.layers.0.self_attn.q_proj.weight` becomes
    /// `model.layers.0.self_attn.q_proj.bias`.
    public static func biasName(besides weight: String) -> String {
        weight.hasSuffix(".weight")
            ? weight.dropLast("weight".count) + "bias" : weight + ".bias"
    }

    /// Finds layer `index`'s tensors in `weights`.
    ///
    /// - Throws: ``EngineError/missingTensor(name:)`` naming the query
    ///   projection under the first convention, since a model with neither is
    ///   not a decoder-only transformer this runtime can drive and the query
    ///   projection is the most recognisable thing to have looked for.
    /// - Complexity: O(1) — a fixed number of dictionary lookups.
    public init(layer index: Int, in weights: ModelWeights) throws(EngineError) {
        for convention in [Self.gguf(index), Self.huggingFace(index)] {
            guard weights.contains(convention.query) else { continue }
            // The last candidate is the fallback rather than `nil`, so a model
            // missing its feed-forward gain entirely fails later by *name*
            // instead of by empty string.
            let feedForwardNorm =
                convention.feedForwardNorm.first(where: weights.contains)
                ?? convention.feedForwardNorm[convention.feedForwardNorm.count - 1]
            self.attentionNorm = convention.attentionNorm
            self.query = convention.query
            self.key = convention.key
            self.value = convention.value
            self.attentionOutput = convention.attentionOutput
            self.feedForwardNorm = feedForwardNorm
            self.gate = convention.gate
            self.up = convention.up
            self.down = convention.down
            // Excluding the name already taken as the feed-forward's own gain
            // is what keeps a llama from acquiring a post-normalisation it was
            // never trained with: `post_attention_layernorm` is a candidate for
            // both, and it cannot be both.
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

    /// The nine this block reads on every token, whatever the checkpoint is.
    ///
    /// Resolved by *convention* rather than by presence — only ``query`` is
    /// looked up before a convention is chosen — so a name here is a name the
    /// block will ask for and not necessarily one the file contains. That gap
    /// is what ``ArchitectureSupport`` closes at the gate; before it did, a
    /// post-normalised checkpoint loaded, resolved, and died on its first
    /// forward pass naming a tensor it was never going to have.
    public var required: [String] {
        [
            attentionNorm, query, key, value, attentionOutput,
            feedForwardNorm, gate, up, down,
        ]
    }

    /// Every name this block resolved, for a caller that wants to check they
    /// all exist before starting. Optional terms appear only when the
    /// checkpoint ships them, so they are present by construction.
    public var all: [String] {
        required
            + [
                attentionPostNorm, feedForwardPostNorm, queryNorm, keyNorm, queryBias, keyBias,
                valueBias, attentionOutputBias, gateBias, upBias, downBias,
            ].compactMap(\.self)
    }
}
