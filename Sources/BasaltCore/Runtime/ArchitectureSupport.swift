/// What this runtime can honour about a checkpoint, decided once at load.
///
/// **The failure this type exists to prevent.** A decoder-only transformer is
/// nine tensors a block and a handful of scalars, and almost every architecture
/// in the wild differs from llama only by *adding a term*: a second pair of
/// normalisations, a bias on the query projection, a normalisation inside
/// attention, a cap on the logits, a window that hides the distant past. Drop
/// any one of those and the model does not crash, does not produce NaNs, and
/// does not fail a finiteness check or a magnitude check. It produces fluent
/// text that means something slightly different from what the checkpoint means.
/// There is no downstream test for that, so the only place to catch it is here,
/// before a single token is generated, by *naming* the term that is missing.
///
/// So the rule for this file is: every architectural feature the runtime knows
/// exists is either implemented or detected and refused. Nothing is ignored. A
/// feature that is neither implemented nor detectable is a gap in this file and
/// is worth more than a gap anywhere else in the package.
///
/// **What is implemented**: RoPE with no scaling, with linear scaling, with
/// llama3's frequency correction, and with llama.cpp's precomputed per-pair
/// multipliers; grouped-query and multi-query attention; RMS normalisation with
/// a gain, before each sub-block and — when the checkpoint ships the tensor —
/// after it as well; per-head normalisation of the queries and keys before the
/// rotation; gated SiLU/GeLU feed-forward; a bias on any of the seven
/// projections; tied and untied output projections.
///
/// **What is refused, by name**: see ``refusableFeatures``.
public struct ArchitectureSupport: Sendable, Hashable {
    /// The scaling scheme the checkpoint declared, or the one the caller
    /// supplied.
    public let scaling: RotaryScaling

    /// The inverse frequencies one head rotates by, one per rotated pair,
    /// computed once for the whole model.
    ///
    /// Precomputed rather than derived per pair per token because the derivation
    /// is a `powf` — measured as the dominant scalar cost of the rotation — and
    /// because it is the only place a scaling scheme can be applied without the
    /// kernel knowing one exists.
    public let inverseFrequencies: [Float]

    /// What the checkpoint's scaling scheme multiplies the attention logits by,
    /// `1` for every scheme that has no such term.
    ///
    /// The second and last thing a long-context scheme can ask for beyond a
    /// frequency series. YaRN raises the softmax temperature so that a
    /// stretched model's attention stays as sharp as it was trained to be, and
    /// a runtime that applied YaRN's frequencies without its temperature would
    /// produce text whose attention is uniformly flatter than the checkpoint
    /// means — which reads as vagueness, not as an error.
    public let attentionScale: Float

    /// Every feature this runtime detects and declines to run, in the wording
    /// its refusals use — all of them, and nothing that is not thrown.
    ///
    /// Public so that a caller can tell a user what an engine build supports
    /// without discovering it one refused checkpoint at a time.
    ///
    /// **Why the equality is enforced rather than intended.** This list drifted
    /// twice while nobody noticed, in both directions. Three of its entries
    /// were the RoPE schemes, whose refusals were built by interpolating the
    /// scheme's name into a string — so the constant and the thrown value were
    /// never the same expression and a rename of either would not have shown
    /// up. Two more refusals, `an empty vocabulary` and the bare `RoPE
    /// scaling` a flattened header produces, were thrown and never listed at
    /// all. `ArchitectureSupportTests` now pairs every entry here with a
    /// checkpoint that provokes it and asserts *set equality* both ways, so an
    /// entry that stops being thrown and a refusal that stops being advertised
    /// are the same failure.
    public static let refusableFeatures: [String] =
        [
            "an empty vocabulary",
            "sliding-window attention",
            "embedding scaling",
            "partial RoPE",
            "logit softcapping",
            "mixture-of-experts routing",
            "layer normalisation with a bias",
            "attention bias",
            "feed-forward bias",
        ] + RotaryScaling.refusableFeatures

    /// Decides whether this runtime can run `weights`, and prepares what it
    /// needs if it can.
    ///
    /// - Parameters:
    ///   - weights: the loaded checkpoint. Both its parsed shape and its whole
    ///     original header are consulted, because half of what is refused here
    ///     is a key ``ArchitectureMetadata`` deliberately does not model.
    ///   - scaling: the RoPE scaling to use, overriding whatever the metadata
    ///     says. The escape hatch for a loader whose header flattening lost the
    ///     `rope_scaling` object: the runtime refuses to guess, and this is how
    ///     a caller that *knows* tells it.
    /// - Throws: ``EngineError/unsupportedArchitecture(feature:detail:)`` naming
    ///   the first feature found that this runtime cannot express, or
    ///   ``EngineError/invalidShape(dimensions:)`` for a head width RoPE cannot
    ///   rotate.
    /// - Complexity: O(*layers*) dictionary lookups plus O(*headDimension*)
    ///   arithmetic. No tensor bytes are read unless the checkpoint carries
    ///   precomputed rotary multipliers, which are one row.
    public init(
        of weights: ModelWeights, scaling: RotaryScaling? = nil
    ) throws(EngineError) {
        let architecture = weights.architecture
        let family = architecture.architecture
        let metadata = weights.metadata
        func key(_ suffix: String) -> String { "\(family).\(suffix)" }

        guard architecture.headDimension > 0, architecture.headDimension % 2 == 0 else {
            throw EngineError.invalidShape(dimensions: [architecture.headDimension])
        }
        guard architecture.vocabularySize > 0 else {
            throw EngineError.unsupportedArchitecture(
                feature: "an empty vocabulary",
                detail:
                    "the checkpoint states \(architecture.vocabularySize) tokens, so no logit row "
                    + "can be sampled from")
        }

        try Self.refuseScalarFeatures(
            metadata: metadata, key: key, family: family.lowercased(), architecture: architecture)
        try Self.refuseTensorFeatures(in: weights)
        try Self.refuseUndiscoverableBias(in: weights)

        let resolved: RotaryScaling
        if let scaling {
            resolved = scaling
        } else {
            resolved = try RotaryScaling(metadata: metadata, family: family)
        }
        var frequencies = resolved.inverseFrequencies(
            headDimension: architecture.headDimension, theta: architecture.ropeTheta)
        try Self.applyPrecomputedMultipliers(from: weights, to: &frequencies)

        self.scaling = resolved
        self.inverseFrequencies = frequencies
        self.attentionScale = resolved.attentionScale
    }

    // MARK: - Refusals from the header

    /// Features a scalar in the header gives away.
    ///
    /// - Complexity: O(1).
    private static func refuseScalarFeatures(
        metadata: ModelMetadata, key: (String) -> String, family: String,
        architecture: ArchitectureMetadata
    ) throws(EngineError) {
        // Gemma multiplies the embeddings by sqrt(d) before the first block and
        // normalises four times per layer rather than twice. Both are silent:
        // the shapes are a llama's, every tensor resolves, and the output is
        // fluent and wrong.
        guard !family.hasPrefix("gemma") else {
            throw EngineError.unsupportedArchitecture(
                feature: "embedding scaling",
                detail:
                    "\(architecture.architecture) scales the embeddings by sqrt(embedding "
                    + "dimension) and normalises four times per block. Both resolve to the same "
                    + "tensors a llama has, so running it here would be fluent and wrong")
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

        for name in ["attn_logit_softcapping", "final_logit_softcapping"] {
            guard metadata.first(of: [key(name), name])?.doubleValue != nil else { continue }
            throw EngineError.unsupportedArchitecture(
                feature: "logit softcapping",
                detail:
                    "\(name) squashes the scores through a tanh, which changes every "
                    + "probability rather than only the extremes")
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
    private static let extraSuffixes:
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
    private static func refuseTensorFeatures(in weights: ModelWeights) throws(EngineError) {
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
    private static func refuseUndiscoverableBias(in weights: ModelWeights) throws(EngineError) {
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

    // MARK: - Precomputed rotary multipliers

    /// Divides the frequency table by llama.cpp's per-pair multipliers, when the
    /// checkpoint carries them.
    ///
    /// **Why this exists.** llama.cpp does not record `rope_scaling` for a
    /// llama3 model. Its converter evaluates the ramp ahead of time and writes
    /// one multiplier per rotated pair into `rope_freqs.weight`, which ggml then
    /// divides the frequency by. A GGUF Llama 3.1 or 3.2 therefore declares *no*
    /// scaling and still needs one, and a runtime that only read the metadata
    /// would run it unstretched and never know.
    ///
    /// The convention — a divisor, not a multiplier — is pinned by
    /// `RotaryScalingTests` against the closed form, so a reciprocal flipped
    /// here shows up as a test failure rather than as text that has lost its
    /// sense of distance.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when the tensor
    ///   is not one value per rotated pair, which would mean it belongs to a
    ///   different head width than the one the header states.
    /// - Complexity: O(*headDimension*), reading one row.
    private static func applyPrecomputedMultipliers(
        from weights: ModelWeights, to frequencies: inout [Float]
    ) throws(EngineError) {
        let candidates = ["rope_freqs.weight", "rope.freqs", "model.rotary_emb.inv_freq"]
        guard let name = candidates.first(where: weights.contains) else { return }
        let view = try weights.view(of: name)
        var buffer = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &buffer)
        let multipliers = try buffer.toFloat32Array()
        guard multipliers.count == frequencies.count else {
            throw EngineError.shapeMismatch(
                expected: [frequencies.count], actual: [multipliers.count])
        }
        for pair in 0..<frequencies.count where multipliers[pair] > 0 {
            frequencies[pair] /= multipliers[pair]
        }
    }
}
