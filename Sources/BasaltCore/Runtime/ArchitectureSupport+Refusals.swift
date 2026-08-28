/// Refusals for `ArchitectureSupport`: scalar refusals read a header key; tensor refusals read tensor presence, since some checkpoints announce a feature only by shipping its tensor.
extension ArchitectureSupport {
    static func refuseScalarFeatures(
        metadata: ModelMetadata, key: (String) -> String, family: String,
        architecture: ArchitectureMetadata, weightsCarry: (String) -> Bool
    ) throws(EngineError) {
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

    /// Checks every block, not just block zero: Gemma3 alternates local/global attention and Mixtral's router is per layer, so block 11 can differ from block 0.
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

    /// Refuses a checkpoint whose blocks carry a post-normalisation gain and no pre-normalisation gain (the OLMo-2/EXAONE-4 shape), which this runtime cannot run.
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

    /// Catches any tensor `LayerTensorNames` derives but the file doesn't hold, before the first forward pass reads it.
    static func refuseUnresolvableTensors(in weights: ModelWeights) throws(EngineError) {
        for layer in 0..<weights.architecture.layerCount {
            let names = try LayerTensorNames(layer: layer, in: weights)
            for name in names.required where !weights.contains(name) {
                throw EngineError.missingTensor(name: name)
            }
        }
    }

    /// Resolved via `LayerTensorNames` (not a separate suffix list), so the names checked here are exactly the names a block will use.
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
