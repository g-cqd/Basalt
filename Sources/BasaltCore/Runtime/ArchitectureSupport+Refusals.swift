/// Refusals for `ArchitectureSupport`: scalar refusals read a header key; tensor refusals read tensor presence, since some checkpoints announce a feature only by shipping its tensor.
extension ArchitectureSupport {
    static let supportedMoEFamilies: Set<String> = [
        "qwen3moe", "qwen3_moe", "qwen35moe", "qwen3_5_moe_text", "qwen4exp", "qwen4_moe",
        "gemma4", "gemma4_text", "gemma4_moe"
    ]

    static func refuseScalarFeatures(
        metadata: ModelMetadata, key: (String) -> String, family: String,
        architecture: ArchitectureMetadata, weightsCarry: (String) -> Bool,
        allowLayerVariation: Bool = false
    ) throws(EngineError) {
        if !allowLayerVariation {
            try architecture.requireUniformAttentionGeometry()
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
        } else {
            try architecture.validateLayerAttentionCount()
        }

        if !allowLayerVariation {
            for name in ["per_layer_token_embd.weight", "per_layer_model_proj.weight"]
            where weightsCarry(name) {
                throw EngineError.unsupportedArchitecture(
                    feature: "per-layer embeddings",
                    detail:
                        "\(name) is present: the checkpoint conditions every block on a per-layer "
                        + "embedding of the token, projected and gated per block. Running the blocks "
                        + "without it is a different model")
            }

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
        }

        if !allowLayerVariation,
            let window = metadata.first(of: [key("attention.sliding_window"), "sliding_window"])?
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

        // The rotated slice is the architecture's own statement (`ropeDimension`), so what is refused is a header
        // that disagrees with it, and a whole head is not assumed.
        let rotary = metadata.first(of: [key("rope.dimension_count")])?.intValue
        if let rotary, rotary != architecture.ropeDimension {
            throw EngineError.unsupportedArchitecture(
                feature: "partial RoPE",
                detail:
                    "\(key("rope.dimension_count")) is \(rotary) against a rotated width of "
                    + "\(architecture.ropeDimension) in the architecture")
        }
        if let fraction = metadata.first(of: ["partial_rotary_factor"])?.doubleValue,
            fraction < 1,
            Double(architecture.ropeDimension) != fraction * Double(architecture.headDimension)
        {
            throw EngineError.unsupportedArchitecture(
                feature: "partial RoPE",
                detail:
                    "partial_rotary_factor is \(fraction) of a \(architecture.headDimension)-wide "
                    + "head, and the architecture rotates \(architecture.ropeDimension)")
        }
        guard architecture.ropeDimension > 0, architecture.ropeDimension <= architecture.headDimension,
            architecture.ropeDimension % 2 == 0
        else {
            throw EngineError.invalidShape(dimensions: [architecture.ropeDimension])
        }

        try Self.refuseSparsityIfUnsupported(
            family: family, architecture: architecture, weightsCarry: weightsCarry)
    }

    private static func refuseSparsityIfUnsupported(
        family: String, architecture: ArchitectureMetadata, weightsCarry: (String) -> Bool
    ) throws(EngineError) {
        guard architecture.sparsity?.isSparse == true else { return }
        let validQwenMoE =
            supportedMoEFamilies.contains(family)
            && (architecture.sparsity?.activeExpertCount ?? 0) >= 1
            && (architecture.sparsity?.expertCount ?? 0) >= 1
            && (0 ..< architecture.layerCount)
                .contains {
                    weightsCarry("blk.\($0).ffn_gate_inp.weight")
                        || weightsCarry("model.layers.\($0).mlp.gate.weight")
                        || weightsCarry("model.layers.\($0).router.proj.weight")
                }
        if !validQwenMoE {
            throw EngineError.unsupportedArchitecture(
                feature: "mixture-of-experts routing",
                detail:
                    "the checkpoint stores several feed-forward experts and reads a few per "
                    + "token. Running one of them, or all of them, is a different model")
        }
    }

    static let extraSuffixes: [(feature: String, why: String, names: [String])] = [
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
                "input_layernorm.bias", "post_attention_layernorm.bias"
            ]
        )
    ]

    /// Checks every block, not just block zero: Gemma3 alternates local/global attention and Mixtral's router is per layer, so block 11 can differ from block 0.
    static func refuseTensorFeatures(in weights: ModelWeights, family: String) throws(EngineError) {
        for layer in 0 ..< weights.architecture.layerCount {
            for extra in extraSuffixes {
                if extra.feature == "mixture-of-experts routing",
                    supportedMoEFamilies.contains(family),
                    (weights.architecture.sparsity?.activeExpertCount ?? 0) >= 1,
                    MoELayerTensorNames.resolve(layer: layer, in: weights) != nil
                {
                    continue
                }
                for suffix in extra.names {
                    let candidates = ["blk.\(layer).\(suffix)", "model.layers.\(layer).\(suffix)"]
                    guard let found = candidates.first(where: weights.contains) else { continue }
                    throw EngineError.unsupportedArchitecture(
                        feature: extra.feature, detail: "\(found) is present: \(extra.why)")
                }
            }
        }
    }

    /// Refuses a block that normalises nowhere.
    ///
    /// This used to refuse the post-norm-only shape as well — OLMo 2 and
    /// EXAONE 4, which normalise on the way back to the residual stream and
    /// not on the way in. That shape now runs: pre-normalisation is resolved
    /// by presence rather than by convention, and a block without it emits no
    /// node and reads the residual stream directly.
    ///
    /// What is left is the genuinely unrunnable case. A block with neither
    /// gain is not a normalisation placement this runtime lacks, it is a
    /// transformer missing a term altogether, and running it would produce
    /// fluent text that means something the checkpoint does not.
    static func refuseUnnormalisedBlocks(in weights: ModelWeights) throws(EngineError) {
        for layer in 0 ..< weights.architecture.physicalLayerCount {
            guard let names = try? LayerTensorNames(layer: layer, in: weights) else { continue }
            // Per sub-block, not per block. A block whose feed-forward is
            // normalised and whose attention is not is not a placement — it is
            // a llama with a tensor missing, and running it unnormalised is the
            // fluent-wrong-text failure this gate exists for.
            let unnormalised: String?
            if names.attentionNorm == nil, names.attentionPostNorm == nil {
                unnormalised = "attention"
            } else if names.feedForwardNorm == nil, names.feedForwardPostNorm == nil {
                unnormalised = "feed-forward"
            } else {
                unnormalised = nil
            }
            guard let sub = unnormalised else { continue }
            throw EngineError.unsupportedArchitecture(
                feature: "a block that normalises neither before nor after its sub-blocks",
                detail:
                    "block \(layer)'s \(sub) sub-block carries neither a pre-normalisation gain "
                    + "nor a post-normalisation one, so it reads and writes the residual stream "
                    + "unnormalised. That is a missing term rather than a placement this runtime "
                    + "does not implement, and a transformer missing one produces fluent text "
                    + "that means something the checkpoint does not")
        }
    }

    /// Catches any tensor `LayerTensorNames` derives but the file doesn't hold, before the first forward pass reads it.
    static func refuseUnresolvableTensors(
        in weights: ModelWeights, sharedKVSourceLayer: [Int?] = []
    ) throws(EngineError) {
        for layer in 0 ..< weights.architecture.physicalLayerCount {
            let names = try LayerTensorNames(layer: layer, in: weights)
            let sharesKV =
                layer < sharedKVSourceLayer.count && sharedKVSourceLayer[layer] != nil
            for name in names.requiredTensors(in: weights, sharesKV: sharesKV)
            where !weights.contains(name) {
                throw EngineError.missingTensor(name: name)
            }
        }
    }

    /// Resolved via `LayerTensorNames` (not a separate suffix list), so the names checked here are exactly the names a block will use.
    static func refuseUndiscoverableBias(in weights: ModelWeights) throws(EngineError) {
        var attention = false
        var feedForward = false
        for layer in 0 ..< weights.architecture.physicalLayerCount {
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
