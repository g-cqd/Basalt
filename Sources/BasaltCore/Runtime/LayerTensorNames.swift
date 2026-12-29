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

    /// Present for a linear-attention block, which has none of ``query``, ``key``, ``value`` or
    /// ``attentionOutput``: those four still hold the names a full-attention block would use, and nothing reads
    /// them when this is set.
    public let linearAttention: LinearAttentionTensorNames?

    /// Present for a sparse Mixture-of-Experts block (`qwen3moe`, `qwen35moe`), replacing `gate` / `up` / `down`.
    public let moe: MoELayerTensorNames?

    /// Per-layer embedding block tensors (Gemma 4 E2B/E4B): input gate, output projection, post-norm.
    public let perLayerInputGate: String?
    public let perLayerProjection: String?
    public let perLayerPostNorm: String?

    /// Scalar residual output multiplier (`blk.N.layer_output_scale.weight`, Gemma 4).
    public let layerOutputScale: String?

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
        let perLayerInputGate: String
        let perLayerProjection: String
        let perLayerPostNorm: String
        let layerOutputScale: String
        let linear: LinearAttentionTensorNames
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
                "blk.\(index).post_ffw_norm.weight", "blk.\(index).ffn_post_norm.weight"
            ],
            queryNorm: "blk.\(index).attn_q_norm.weight",
            keyNorm: "blk.\(index).attn_k_norm.weight",
            perLayerInputGate: "blk.\(index).inp_gate.weight",
            perLayerProjection: "blk.\(index).proj.weight",
            perLayerPostNorm: "blk.\(index).post_norm.weight",
            layerOutputScale: "blk.\(index).layer_output_scale.weight",
            linear: LinearAttentionTensorNames(
                qkv: "blk.\(index).attn_qkv.weight", gate: "blk.\(index).attn_gate.weight",
                convolution: "blk.\(index).ssm_conv1d.weight",
                timeStepBias: "blk.\(index).ssm_dt.bias", decay: "blk.\(index).ssm_a",
                decayIsLogarithm: false, beta: "blk.\(index).ssm_beta.weight",
                alpha: "blk.\(index).ssm_alpha.weight", norm: "blk.\(index).ssm_norm.weight",
                output: "blk.\(index).ssm_out.weight"))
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
                "model.layers.\(index).post_attention_layernorm.weight"
            ],
            gate: "model.layers.\(index).mlp.gate_proj.weight",
            up: "model.layers.\(index).mlp.up_proj.weight",
            down: "model.layers.\(index).mlp.down_proj.weight",
            attentionPostNorm: ["model.layers.\(index).post_attention_layernorm.weight"],
            feedForwardPostNorm: ["model.layers.\(index).post_feedforward_layernorm.weight"],
            queryNorm: "model.layers.\(index).self_attn.q_norm.weight",
            keyNorm: "model.layers.\(index).self_attn.k_norm.weight",
            perLayerInputGate: "model.layers.\(index).per_layer_input_gate.weight",
            perLayerProjection: "model.layers.\(index).per_layer_projection.weight",
            perLayerPostNorm: "model.layers.\(index).post_per_layer_input_norm.weight",
            layerOutputScale: "model.layers.\(index).layer_scalar",
            linear: LinearAttentionTensorNames(
                qkv: "model.layers.\(index).linear_attn.in_proj_qkv.weight",
                gate: "model.layers.\(index).linear_attn.in_proj_z.weight",
                convolution: "model.layers.\(index).linear_attn.conv1d.weight",
                timeStepBias: "model.layers.\(index).linear_attn.dt_bias",
                decay: "model.layers.\(index).linear_attn.A_log", decayIsLogarithm: true,
                beta: "model.layers.\(index).linear_attn.in_proj_b.weight",
                alpha: "model.layers.\(index).linear_attn.in_proj_a.weight",
                norm: "model.layers.\(index).linear_attn.norm.weight",
                output: "model.layers.\(index).linear_attn.out_proj.weight"))
    }

    /// Families whose `post_attention_norm` is the gain applied before the feed-forward.
    static let postAttentionNormPrecedesFeedForward: Set<String> = [
        "qwen35", "qwen35moe", "qwen3_5_text", "qwen3_5_moe_text"
    ]

    /// Derived rather than listed a second time per convention: both spell it as the weight name with `.bias` for `.weight`, and a duplicated table is a table that drifts.
    public static func biasName(besides weight: String) -> String {
        weight.hasSuffix(".weight")
            ? weight.dropLast("weight".count) + "bias" : weight + ".bias"
    }

    public init(layer index: Int, in weights: ModelWeights) throws(EngineError) {
        for convention in [Self.gguf(index), Self.huggingFace(index)]
        where weights.contains(convention.query) || weights.contains(convention.linear.qkv) {
            // Qwen3.5 names the gain before its feed-forward `post_attention_norm`, the way Gemma names the gain
            // after attention. Which meaning applies is the family's, and no tensor says: OLMo 2 ships the same
            // name for a gain that is applied after attention.
            var feedForwardCandidates = convention.feedForwardNorm
            if Self.postAttentionNormPrecedesFeedForward.contains(weights.architecture.architecture) {
                feedForwardCandidates = convention.attentionPostNorm + feedForwardCandidates
            }
            // The last candidate is the fallback rather than `nil`, so a missing feed-forward gain fails later by name instead of by empty string.
            let feedForwardNorm =
                feedForwardCandidates.first(where: weights.contains)
                ?? feedForwardCandidates[feedForwardCandidates.count - 1]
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
            self.linearAttention =
                weights.contains(convention.linear.qkv) ? convention.linear : nil
            self.moe = MoELayerTensorNames.resolve(layer: index, in: weights)
            self.perLayerInputGate =
                weights.contains(convention.perLayerInputGate)
                ? convention.perLayerInputGate : nil
            self.perLayerProjection =
                weights.contains(convention.perLayerProjection)
                ? convention.perLayerProjection : nil
            self.perLayerPostNorm =
                weights.contains(convention.perLayerPostNorm)
                ? convention.perLayerPostNorm : nil
            self.layerOutputScale =
                weights.contains(convention.layerOutputScale)
                ? convention.layerOutputScale : nil
            return
        }
        throw EngineError.missingTensor(name: "blk.\(index).attn_q.weight")
    }

    /// Resolved by convention (only ``query`` is checked for presence before a convention is chosen), so a name here isn't necessarily one the file contains — ``ArchitectureSupport`` closes that gap at the gate, before a checkpoint dies on its first forward pass naming a tensor it never had.
    public func requiredTensors(in weights: ModelWeights, sharesKV: Bool = false) -> [String] {
        let kvList: [String]
        if let linear = linearAttention {
            kvList = linear.required
        } else if sharesKV {
            kvList = [query, attentionOutput]
        } else {
            let arch = weights.architecture.architecture.lowercased()
            let isGemma4 =
                arch == "gemma4" || arch == "gemma4-assistant"
                || arch == "gemma4_text" || arch == "gemma4_moe"
            let kEqV =
                (isGemma4
                    || weights.metadata["attention_k_eq_v"]?.boolValue == true
                    || weights.metadata["\(weights.architecture.architecture).attention.k_eq_v"]?
                        .boolValue == true)
                && !weights.contains(value) && weights.contains(key)
            kvList = kEqV ? [query, key, attentionOutput] : [query, key, value, attentionOutput]
        }
        let ffn = moe?.required ?? [gate, up, down]
        return kvList + ffn + [attentionNorm, feedForwardNorm].compactMap(\.self)
    }

    public var required: [String] {
        let mixer = linearAttention?.required ?? [query, key, value, attentionOutput]
        let ffn = moe?.required ?? [gate, up, down]
        return mixer + ffn + [attentionNorm, feedForwardNorm].compactMap(\.self)
    }

    public var all: [String] {
        required
            + [
                attentionPostNorm, feedForwardPostNorm, queryNorm, keyNorm, queryBias, keyBias,
                valueBias, attentionOutputBias, gateBias, upBias, downBias
            ]
            .compactMap(\.self)
    }
}

/// The tensors of one gated delta-net block.
///
/// Everything here but `gate` and `beta`'s siblings is small: only the five projections are matrices, and the
/// rest are per-channel or per-head vectors read once at load.
public struct LinearAttentionTensorNames: Sendable, Hashable {
    /// Queries, keys and values together: `[embedding, 2·keyWidth + valueWidth]`.
    public let qkv: String

    /// The output gate `z`: `[embedding, valueWidth]`.
    public let gate: String

    /// The depthwise causal convolution's taps, one row per channel of ``qkv``.
    public let convolution: String

    public let timeStepBias: String

    /// Either the per-head decay rate `A` already negated (GGUF stores `-exp(A_log)`), or `A_log` itself, which
    /// is what ``decayIsLogarithm`` says.
    public let decay: String
    public let decayIsLogarithm: Bool

    /// The write strength before its sigmoid: `[embedding, valueHeads]`.
    public let beta: String

    /// The decay's input before the softplus: `[embedding, valueHeads]`.
    public let alpha: String

    /// The gain of the gated normalisation over each value head.
    public let norm: String

    public let output: String

    public var required: [String] {
        [qkv, gate, convolution, timeStepBias, decay, beta, alpha, norm, output]
    }
}
