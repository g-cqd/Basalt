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

    /// Refuses a checkpoint that normalises *after* each sub-block instead of
    /// before it.
    ///
    /// **The shape.** This runtime runs `x + norm_post(f(norm_pre(x)))`, with
    /// `norm_post` optional — that is Gemma 2, Gemma 3 and the llama shape that
    /// drops the second term. OLMo-2 runs `x + norm_post(f(x))`: it keeps the
    /// post-normalisations and ships **no** `attn_norm.weight` at all. So does
    /// EXAONE 4. Reading llama.cpp's `models/olmo2.cpp` at `c060ca9`, its
    /// `load_arch_tensors` creates `attn_q_norm`, `attn_k_norm`,
    /// `attn_post_norm` and `ffn_post_norm` and neither `attn_norm` nor
    /// `ffn_norm`.
    ///
    /// **Why the tensor is the announcement here too.** llama.cpp reads no key
    /// for the placement: `llama_model_olmo2::load_arch_hparams` reads the RMS
    /// epsilon and the sliding-window keys and nothing else, so a GGUF header
    /// says where its normalisations sit only by `general.architecture`. A
    /// refusal keyed on that string would name one family and miss EXAONE 4 —
    /// which is in this loader's rotary tables today — and every family after
    /// it. Presence names all of them: a block that carries a post-normalisation
    /// gain and no pre-normalisation gain is post-normalised, whatever it calls
    /// itself.
    ///
    /// **Why it is a refusal and not a `missingTensor`.** Both are failures, but
    /// only one of them says what is wrong. Running the blocks without the
    /// pre-normalisation is not "a tensor was absent", it is a different
    /// arithmetic — and running them *with* the post-normalisation moved to the
    /// front would be fluent, finite, and not the checkpoint.
    ///
    /// - Complexity: O(*layers*) dictionary lookups.
    static func refusePostNormalisation(in weights: ModelWeights) throws(EngineError) {
        for layer in 0..<weights.architecture.layerCount {
            guard let names = try? LayerTensorNames(layer: layer, in: weights) else { continue }
            guard let post = names.attentionPostNorm ?? names.feedForwardPostNorm else { continue }
            guard !weights.contains(names.attentionNorm) else { continue }
            throw EngineError.unsupportedArchitecture(
                feature: "normalisation after the sub-block instead of before",
                detail:
                    "\(post) is present and \(names.attentionNorm) is not, so block \(layer) "
                    + "normalises its sub-block outputs on the way back to the residual stream "
                    + "and its inputs not at all. This runtime normalises before the sub-block "
                    + "and optionally after it; there is nowhere to put a block that only does "
                    + "the second")
        }
    }

    /// Refuses a checkpoint that does not contain a tensor its blocks resolved.
    ///
    /// **The failure this closes, and its shape.** ``LayerTensorNames`` picks a
    /// naming convention from one lookup — the query projection — and then
    /// *derives* the other eight. Every one of them is a name the block will ask
    /// for on its first token, and until now nothing checked that the file held
    /// it. A checkpoint whose blocks are shaped even slightly differently
    /// therefore loaded clean, passed every refusal above, built a decode graph,
    /// and threw ``EngineError/missingTensor(name:)`` from the middle of the
    /// first forward pass.
    ///
    /// It is not one architecture. Cross-referencing the families this loader
    /// gives a rotation to against llama.cpp's `src/models/*.cpp` at `c060ca9`
    /// finds the class: `falcon`, `phi2`, `command-r`, `cohere2`, `plamo` and
    /// `dbrx` build no `ffn_norm` because attention and the feed-forward run in
    /// parallel off one normalisation; `olmo` normalises with no gain at all;
    /// `bert`, `nomic-bert`, `jina-bert-v3` and `talkie` are shaped differently
    /// again. Some of those trip an earlier refusal for an unrelated reason on
    /// any real checkpoint — `dbrx` ships a router — and that is exactly why a
    /// per-family list is the wrong instrument: it would have to be right about
    /// which refusal fires first.
    ///
    /// **Why this one is not `unsupportedArchitecture`.** It cannot name a
    /// feature, because it has not identified one — it knows only that the file
    /// does not contain what the block is about to ask for. Naming the tensor is
    /// the whole of what it honestly knows, and moving that from the first
    /// forward pass to the gate is the whole of what it is for. Anything in this
    /// class that *is* nameable belongs in a refusal above, which is where
    /// ``refusePostNormalisation(in:)`` came from.
    ///
    /// Runs last, so a checkpoint with a named shape is refused by that name
    /// rather than by whichever of its tensors happens to be missing.
    ///
    /// - Throws: ``EngineError/missingTensor(name:)`` naming the first required
    ///   tensor, in the first block, that the file does not hold.
    /// - Complexity: O(*layers*) dictionary lookups.
    static func refuseUnresolvableTensors(in weights: ModelWeights) throws(EngineError) {
        for layer in 0..<weights.architecture.layerCount {
            let names = try LayerTensorNames(layer: layer, in: weights)
            for name in names.required where !weights.contains(name) {
                throw EngineError.missingTensor(name: name)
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
