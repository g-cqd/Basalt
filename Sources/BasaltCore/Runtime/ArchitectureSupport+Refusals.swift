/// The half of ``ArchitectureSupport`` that says no.
///
/// Split from the type's own file only to keep either readable; the rule is
/// stated there, and every refusal below is one instance of it. Two kinds live
/// here and they are found in opposite ways. A *scalar* refusal reads a key the
/// header states and ``ArchitectureMetadata`` deliberately does not model. A
/// *tensor* refusal reads no key at all, because the checkpoints that need one
/// announce nothing: a Qwen2 says nothing about its attention biases and a
/// Gemma 3 says nothing about its QK normalisation. The tensor is the
/// announcement.
///
/// These are `internal` rather than `private` because they sit in a different
/// file from the initialiser that calls them, and for no other reason. Nothing
/// outside this type should call them.
extension ArchitectureSupport {
    // MARK: - Refusals from the header

    /// Features a scalar in the header gives away.
    ///
    /// ### Two Gemma 4 terms that no refusal below names, and why
    /// Read from llama.cpp's `models/gemma4.cpp` while working out what the
    /// E4B checkpoint needs, recorded here because they are invisible in the
    /// header, invisible in the tensor names, and both fluent-and-wrong:
    ///
    /// - **The attention logits are not scaled at all.** `f_attention_scale` is
    ///   set to `1.0f`, not `1/sqrt(headWidth)` — the QK normalisation has
    ///   already fixed the scale of the scores, so the usual divisor is not
    ///   applied. A runtime that applies it anyway divides every score by 16 on
    ///   a local block and 22.6 on a global one, which does not fail any check;
    ///   it just flattens attention everywhere.
    /// - **The values are RMS-normalised, with no gain.** `Vcur` goes through a
    ///   bare `ggml_rms_norm` before it reaches the cache. There is no
    ///   `attn_v_norm` tensor to give it away, because there is no tensor.
    ///
    /// Neither is refused separately: every real Gemma 4 trips one of the three
    /// refusals below first, and a refusal that can never be provoked would
    /// fail the set-equality this file's tests enforce. They are written down
    /// so that whoever implements the three below implements these five, rather
    /// than shipping a model that loads, runs, and is subtly not itself.
    ///
    /// - Complexity: O(1).
    static func refuseScalarFeatures(
        metadata: ModelMetadata, key: (String) -> String, family: String,
        architecture: ArchitectureMetadata, weightsCarry: (String) -> Bool
    ) throws(EngineError) {
        // Gemma's two scalar extras — the sqrt(d) embedding scale and the four
        // normalisations per block — are implemented, so the family name is no
        // longer a refusal. What replaces it is narrower and, for a Gemma 3n or
        // a Gemma 4, load-bearing: those checkpoints vary their *attention
        // geometry* by layer, and a runtime carrying one head width would run
        // five sixths of the blocks at the wrong shape.
        if let localWidth = metadata.first(of: [key("attention.key_length_swa")])?.intValue,
            localWidth != architecture.headDimension
        {
            throw EngineError.unsupportedArchitecture(
                feature: "per-layer attention geometry",
                detail:
                    "\(key("attention.key_length_swa")) is \(localWidth) against a head width of "
                    + "\(architecture.headDimension), so the local and global blocks have "
                    + "different head widths, different rotary tables and different cache "
                    + "planes. This runtime carries one of each")
        }

        // Gemma 3n and Gemma 4 read a second embedding table, one row per token
        // per layer, and mix it into every block through a gate of its own.
        // Nothing about the nine tensors a block resolves gives this away, and
        // dropping it leaves a model that runs and is not the checkpoint.
        for name in ["per_layer_token_embd.weight", "per_layer_model_proj.weight"]
        where weightsCarry(name) {
            throw EngineError.unsupportedArchitecture(
                feature: "per-layer embeddings",
                detail:
                    "\(name) is present: the checkpoint conditions every block on a per-layer "
                    + "embedding of the token, projected and gated per block. Running the blocks "
                    + "without it is a different model")
        }

        // A checkpoint where the last layers reuse an earlier layer's keys and
        // values. The tensors are usually still in the file, so nothing is
        // missing — the blocks would simply attend over their own keys instead
        // of the shared ones, which is fluent and wrong.
        if let shared = metadata.first(of: [key("attention.shared_kv_layers")])?.intValue,
            shared > 0
        {
            throw EngineError.unsupportedArchitecture(
                feature: "key/value cache sharing across layers",
                detail:
                    "\(key("attention.shared_kv_layers")) is \(shared), so the last \(shared) of "
                    + "\(architecture.layerCount) blocks attend over a cache an earlier block "
                    + "wrote. Every block here writes and reads its own")
        }

        if let window = metadata.first(of: [key("attention.sliding_window"), "sliding_window"])?
            .intValue, window > 0, window < architecture.contextLength,
            metadata.first(of: ["use_sliding_window"])?.boolValue != false
        {
            throw EngineError.unsupportedArchitecture(
                feature: "sliding-window attention",
                detail:
                    "the checkpoint attends over the last \(window) positions of "
                    + "\(architecture.contextLength). Attending over all of them instead is not "
                    + "an approximation of that, it is a different model")
        }

        let rotary = metadata.first(of: [key("rope.dimension_count")])?.intValue
        if let rotary, rotary != architecture.headDimension {
            throw EngineError.unsupportedArchitecture(
                feature: "partial RoPE",
                detail:
                    "\(key("rope.dimension_count")) is \(rotary) against a head width of "
                    + "\(architecture.headDimension); this runtime rotates the whole head")
        }
        if let fraction = metadata.first(of: ["partial_rotary_factor"])?.doubleValue,
            fraction < 1
        {
            throw EngineError.unsupportedArchitecture(
                feature: "partial RoPE",
                detail: "partial_rotary_factor is \(fraction); this runtime rotates the whole head")
        }

        // The *final* cap is implemented; see ``finalLogitSoftcap``. The
        // attention one is not, and is a different term in a different place:
        // it squashes the scores inside every softmax, which would need a field
        // on `SoftmaxRequest` that every backend — reference, Metal and the
        // accelerator's lowering — honours. Until all three do, naming it is
        // the only honest option, because a cap applied by one backend and not
        // another is worse than a cap applied by none.
        if let cap = metadata.first(of: [key("attn_logit_softcapping"), "attn_logit_softcapping"])?
            .doubleValue
        {
            throw EngineError.unsupportedArchitecture(
                feature: "attention logit softcapping",
                detail:
                    "attn_logit_softcapping is \(cap), which squashes every attention score "
                    + "through a tanh before the softmax. That is a term inside the reduction, "
                    + "not after it, and no softmax in this package carries it")
        }

        if architecture.sparsity?.isSparse == true {
            throw EngineError.unsupportedArchitecture(
                feature: "mixture-of-experts routing",
                detail:
                    "the checkpoint stores several feed-forward experts and reads a few per "
                    + "token. Running one of them, or all of them, is a different model")
        }
    }

    // MARK: - Refusals from the tensors

    /// One layer's optional extras, in both conventions.
    ///
    /// Detected by presence rather than by metadata because this is the half of
    /// the problem the header does not state: a Qwen2 export announces nothing
    /// about its attention biases, and a Gemma3 announces nothing about its QK
    /// normalisation. The tensor is the announcement.
    static let extraSuffixes:
        [(feature: String, why: String, names: [String])] = [
            (
                "mixture-of-experts routing",
                "a router that selects which feed-forward experts fire for each token",
                ["ffn_gate_inp.weight", "mlp.gate.weight", "mlp.router.weight"]
            ),
            (
                "layer normalisation with a bias",
                "a bias on a normalisation, which makes it a layer normalisation rather than the "
                    + "root-mean-square form this runtime implements",
                [
                    "attn_norm.bias", "ffn_norm.bias",
                    "input_layernorm.bias", "post_attention_layernorm.bias",
                ]
            ),
        ]

    /// Features a tensor's presence gives away, checked over every block.
    ///
    /// Every block rather than block zero: Gemma3 alternates local and global
    /// attention layers and Mixtral's router is per layer, so a checkpoint can
    /// be a plain llama for its first block and not for its eleventh.
    ///
    /// - Complexity: O(*layers*) dictionary lookups.
    static func refuseTensorFeatures(in weights: ModelWeights) throws(EngineError) {
        for layer in 0..<weights.architecture.layerCount {
            for extra in extraSuffixes {
                for suffix in extra.names {
                    let candidates = ["blk.\(layer).\(suffix)", "model.layers.\(layer).\(suffix)"]
                    guard let found = candidates.first(where: weights.contains) else { continue }
                    throw EngineError.unsupportedArchitecture(
                        feature: extra.feature, detail: "\(found) is present: \(extra.why)")
                }
            }
        }
    }

    /// Refuses a header that promises a bias the blocks do not carry.
    ///
    /// The biases are implemented, so a bias *tensor* is no longer a refusal —
    /// ``LayerTensorNames`` resolves it and ``TransformerLayer`` adds it. What
    /// is still a refusal is the other direction: `attention_bias` or
    /// `mlp_bias` set true and no such tensor findable under either naming
    /// convention in any block. That means either the file is incomplete or it
    /// spells the biases a third way, and in both cases the runtime would drop
    /// a term the header has just told it about — which is the one thing this
    /// type exists to prevent.
    ///
    /// Resolved through ``LayerTensorNames`` rather than against a list of
    /// suffixes kept here, so the names this checks are by construction the
    /// names the block will actually use.
    ///
    /// - Complexity: O(*layers*) dictionary lookups.
    static func refuseUndiscoverableBias(in weights: ModelWeights) throws(EngineError) {
        var attention = false
        var feedForward = false
        for layer in 0..<weights.architecture.layerCount {
            guard let names = try? LayerTensorNames(layer: layer, in: weights) else { continue }
            attention =
                attention || names.queryBias != nil || names.keyBias != nil
                || names.valueBias != nil || names.attentionOutputBias != nil
            feedForward =
                feedForward || names.gateBias != nil || names.upBias != nil
                || names.downBias != nil
        }
        let metadata = weights.metadata
        if metadata.first(of: ["attention_bias"])?.boolValue == true, !attention {
            throw EngineError.unsupportedArchitecture(
                feature: "attention bias",
                detail:
                    "attention_bias is set and no block carries `attn_q.bias` or "
                    + "`self_attn.q_proj.bias`, so the biases the header promises cannot be "
                    + "applied")
        }
        if metadata.first(of: ["mlp_bias"])?.boolValue == true, !feedForward {
            throw EngineError.unsupportedArchitecture(
                feature: "feed-forward bias",
                detail:
                    "mlp_bias is set and no block carries `ffn_gate.bias` or "
                    + "`mlp.gate_proj.bias`, so the biases the header promises cannot be applied")
        }
    }
}
