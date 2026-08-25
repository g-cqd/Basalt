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
/// llama3's frequency correction, with YaRN's ramp and temperature, with
/// llama.cpp's precomputed per-pair multipliers, and with a second base for the
/// blocks a checkpoint says attend locally; grouped-query and multi-query
/// attention; RMS normalisation with
/// a gain, before each sub-block and — when the checkpoint ships the tensor —
/// after it as well; per-head normalisation of the queries and keys before the
/// rotation; gated SiLU/GeLU feed-forward; a bias on any of the seven
/// projections; tied and untied output projections; Gemma's `sqrt(d)` scale on
/// the embeddings; a `tanh` softcap on the final logits and another on the
/// attention scores inside every softmax.
///
/// **What is refused, by name**: see ``refusableFeatures``.
///
/// ### A note on the family this file is named after
/// Gemma used to be refused wholesale, on the grounds that it scales its
/// embeddings and normalises four times per block. Both of those are now run —
/// the scale from the family name, the normalisations from the tensors — and a
/// Gemma 1, 2 or 3 goes through. What refuses a Gemma 3n or a Gemma 4 is three
/// *different* things, and naming them separately is the point: the local and
/// global blocks have different head widths, there is a second embedding table
/// read once per layer, and the last blocks attend over a cache an earlier
/// block wrote. A single "the gemma family" refusal said none of that and would
/// have gone on saying none of it after the easy two-thirds were implemented.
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
    ///
    /// This is the series the blocks that attend over the whole cache turn by,
    /// which for every family but Gemma 3's is every block. Ask ``rotary``
    /// rather than this when the block is known.
    public let inverseFrequencies: [Float]

    /// The series each block turns by, which for the Gemma 3 family is two
    /// series and a pattern rather than one series.
    public let rotary: LayerRotaryFrequencies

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

    /// What the embeddings are multiplied by before the first block, `1` for a
    /// family that does not scale them.
    ///
    /// Gemma multiplies by the square root of the embedding width — around 50
    /// for a 2560-wide model. **Why dropping it is invisible.** The first thing
    /// the first block does is normalise, which divides that factor straight
    /// back out, so every activation downstream is very nearly right and no
    /// magnitude check fires. What changes is the *residual*: the stream that
    /// skips the normalisation carries a fiftieth of the weight it should
    /// against everything attention and the feed-forward add to it, for every
    /// block. The model still writes English. It is just markedly less itself.
    ///
    /// `sqrtf` in fp32, matching llama.cpp rather than the reference
    /// implementation, which computes the factor in the model's own dtype and
    /// rounds it to bf16 first. The two differ in the last few bits.
    public let embeddingScale: Float

    /// The value the final logits are squashed towards, or `nil` for a
    /// checkpoint that does not cap them.
    ///
    /// `cap · tanh(logits / cap)`, applied once after the output projection.
    /// Not a clamp: it moves every logit, by a different amount each, and it is
    /// strictly increasing — so it cannot change an argmax and *no greedy test
    /// can see it*. It changes only the shape of the distribution a sampler
    /// draws from, which is exactly the kind of term that ships broken.
    public let finalLogitSoftcap: Float?

    /// The value every *attention score* is squashed towards inside the
    /// softmax, or `nil` for a checkpoint that does not cap them.
    ///
    /// One word away from ``finalLogitSoftcap`` and not the same problem. That
    /// one is a monotone map over a finished logit row, so it changes a sampled
    /// distribution and nothing else. This one sits between the scores and
    /// their exponential, where the map is *not* monotone in what comes out:
    /// squashing the scores compresses the gaps between them unevenly, so the
    /// attention weights change, so the values that get mixed change, so the
    /// residual stream changes, so a greedy decode changes. A Gemma 2 run
    /// without it attends far more sharply than the checkpoint means to,
    /// everywhere, in every block.
    ///
    /// Carried here and handed to ``SoftmaxRequest/softcap`` rather than
    /// applied by the block, because the term is inside the reduction: there is
    /// no point in the block's own code where the raw scores exist and the
    /// softmax has not yet run.
    public let attentionLogitSoftcap: Float?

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
            "per-layer attention geometry",
            "per-layer embeddings",
            "key/value cache sharing across layers",
            "partial RoPE",
            "per-layer rotary bases",
            "mixture-of-experts routing",
            "layer normalisation with a bias",
            "normalisation after the sub-block instead of before",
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
    ///   the first feature found that this runtime cannot express,
    ///   ``EngineError/invalidShape(dimensions:)`` for a head width RoPE cannot
    ///   rotate, or ``EngineError/missingTensor(name:)`` for a tensor a block
    ///   will read and the file does not hold — which is refused here rather
    ///   than discovered on the first forward pass.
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
            metadata: metadata, key: key, family: family.lowercased(), architecture: architecture,
            weightsCarry: weights.contains)
        try Self.refuseTensorFeatures(in: weights)
        try Self.refuseUndiscoverableBias(in: weights)
        try Self.refusePostNormalisation(in: weights)
        // Last, so that a checkpoint whose shape has a name is refused under it
        // rather than under whichever of its tensors is missing.
        try Self.refuseUnresolvableTensors(in: weights)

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
        self.rotary = try LayerRotaryFrequencies(
            frequencies: frequencies, metadata: metadata, key: key, architecture: architecture,
            scaling: resolved)
        self.attentionScale = resolved.attentionScale
        // The family name is the only signal there is. Gemma states nothing
        // about the scale in its header and ships the same tensors a llama
        // does, which is exactly why this used to be a refusal.
        self.embeddingScale =
            family.lowercased().hasPrefix("gemma")
            ? Float(architecture.embeddingDimension).squareRoot() : 1
        self.finalLogitSoftcap =
            metadata.first(of: [key("final_logit_softcapping"), "final_logit_softcapping"])?
            .floatValue
        self.attentionLogitSoftcap =
            metadata.first(of: [key("attn_logit_softcapping"), "attn_logit_softcapping"])?
            .floatValue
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
