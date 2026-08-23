/// Everything a decoder-only transformer runtime needs to know about a model's
/// shape, extracted from whatever the file called it.
///
/// This is the part of the format protocol that does the real work. GGUF says
/// `llama.attention.head_count_kv`, MLX's `config.json` says
/// `num_key_value_heads`, and the runtime should see neither — it should see
/// ``keyValueHeadCount``. Everything here is a number the forward pass cannot
/// be written without, and nothing here is optional-with-a-guess: a field the
/// file does not state is either derived from ones it does or the load fails.
public struct ArchitectureMetadata: Sendable, Hashable {
    /// The family name the file declares — `llama`, `gemma3`, `qwen2`. Kept
    /// because per-architecture quirks are real and the runtime must be able to
    /// branch on them explicitly rather than sniffing tensor names.
    public let architecture: String

    /// Transformer blocks.
    public let layerCount: Int

    /// Residual stream width.
    public let embeddingDimension: Int

    /// Inner width of the feed-forward network.
    public let feedForwardDimension: Int

    /// Query heads.
    public let headCount: Int

    /// Key/value heads. Equal to ``headCount`` for multi-head attention, fewer
    /// for grouped-query, one for multi-query. It is the number that decides
    /// how large the KV cache is, and the KV cache is what decode reads.
    public let keyValueHeadCount: Int

    /// Width of one attention head.
    ///
    /// Usually `embeddingDimension / headCount`, but not always — Gemma states
    /// it independently — so it is carried rather than computed.
    public let headDimension: Int

    /// Token count.
    public let vocabularySize: Int

    /// Longest sequence the model was trained for.
    public let contextLength: Int

    /// Epsilon inside the normalisation's square root.
    public let normEpsilon: Float

    /// Base of RoPE's frequency series.
    public let ropeTheta: Float

    /// Which elements RoPE rotates together. GGUF and Hugging Face differ, and
    /// the difference is invisible in the output shape but not in the output.
    public let ropePairing: RotaryPairing

    /// The feed-forward non-linearity.
    public let activation: ActivationFunction

    /// Whether the output projection reuses the embedding matrix. When true
    /// there is no `output.weight` tensor and the runtime must transpose the
    /// embeddings instead — a difference that shows up as a missing tensor
    /// rather than as bad output, so it belongs in the metadata.
    public let tiesWordEmbeddings: Bool

    /// How much of the model runs for one token, when that is less than all of
    /// it.
    ///
    /// `nil` means dense. It should not be assumed: the checkpoints this engine
    /// is aimed at include mixture-of-experts models, where a few experts of
    /// many fire per token, and nested or per-layer-embedding models such as
    /// Gemma's "E4B", where roughly 4B of 12B stored parameters are read.
    /// Because decode runs at 96-104% of the memory roof, the ratio between
    /// stored and active parameters is very nearly the ratio between the token
    /// rates, so it is the single most consequential number in this struct.
    public let sparsity: SparseActivation?

    public init(
        architecture: String,
        layerCount: Int,
        embeddingDimension: Int,
        feedForwardDimension: Int,
        headCount: Int,
        keyValueHeadCount: Int,
        headDimension: Int,
        vocabularySize: Int,
        contextLength: Int,
        normEpsilon: Float,
        ropeTheta: Float,
        ropePairing: RotaryPairing,
        activation: ActivationFunction,
        tiesWordEmbeddings: Bool,
        sparsity: SparseActivation? = nil
    ) {
        self.architecture = architecture
        self.layerCount = layerCount
        self.embeddingDimension = embeddingDimension
        self.feedForwardDimension = feedForwardDimension
        self.headCount = headCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDimension = headDimension
        self.vocabularySize = vocabularySize
        self.contextLength = contextLength
        self.normEpsilon = normEpsilon
        self.ropeTheta = ropeTheta
        self.ropePairing = ropePairing
        self.activation = activation
        self.tiesWordEmbeddings = tiesWordEmbeddings
        self.sparsity = sparsity
    }

    /// How many query heads share each key/value head.
    public var groupedQueryFactor: Int {
        keyValueHeadCount > 0 ? headCount / keyValueHeadCount : 1
    }

    /// The key/value head that query head `queryHead` reads.
    ///
    /// Grouped-query attention is the normal case — eight key/value heads
    /// against thirty-two query heads is routine — and this mapping is the one
    /// piece of it that can be silently wrong: reading the neighbouring head's
    /// keys produces fluent text that means nothing, which no norm-based check
    /// catches.
    ///
    /// Written as `queryHead * keyValueHeadCount / headCount` rather than as
    /// `queryHead / groupedQueryFactor` because the two differ when the counts
    /// do not divide. Every checkpoint in the wild divides, but the division
    /// form maps the last query head *outside* the cache when they do not, and
    /// an out-of-range read is a crash rather than a refusal.
    public func keyValueHead(forQueryHead queryHead: Int) -> Int {
        guard headCount > 0, keyValueHeadCount > 0 else { return 0 }
        return Swift.min(queryHead * keyValueHeadCount / headCount, keyValueHeadCount - 1)
    }

    /// Bytes of KV cache one token costs at `dataType`, across all layers.
    ///
    /// Worth having on the metadata because it is the number that decides
    /// whether a context length fits, and because decode reads the whole cache
    /// every token — at 54-59 GB/s that read is a direct term in the token
    /// rate, so a runtime that cannot compute it cannot predict its own speed.
    public func keyValueCacheBytesPerToken(dataType: TensorDataType) -> Int {
        2 * layerCount * keyValueHeadCount * headDimension * dataType.byteWidth
    }
}

/// How much of a checkpoint runs for one token.
///
/// Two shapes are represented because two exist in the wild and they are not
/// the same thing. A mixture of experts stores `expertCount` copies of the
/// feed-forward weights and reads `activeExpertCount` of them, chosen per
/// token by a router; a nested model stores one set and reads a *slice* of
/// each tensor. The first is expressed by counting experts, the second by a
/// fraction, and a checkpoint may be both.
///
/// The engine does not attempt to run either yet. What it must not do is
/// *assume neither*, because the assumption is invisible until the token rate
/// is three times lower than it should be and the dispatcher has been choosing
/// backends on a bytes estimate that was never right.
public struct SparseActivation: Sendable, Hashable {
    /// Feed-forward expert copies stored, or `nil` for a model that is not a
    /// mixture of experts.
    public let expertCount: Int?

    /// Experts read per token.
    public let activeExpertCount: Int?

    /// Inner width of one expert's feed-forward, which for a mixture is
    /// usually much smaller than ``ArchitectureMetadata/feedForwardDimension``.
    public let expertFeedForwardDimension: Int?

    /// Share of stored parameters read for one token, as the checkpoint
    /// declares or as it can be derived. `nil` when the format does not say —
    /// which is itself worth knowing, since it means any estimate is a guess.
    public let activeParameterFraction: Double?

    public init(
        expertCount: Int? = nil,
        activeExpertCount: Int? = nil,
        expertFeedForwardDimension: Int? = nil,
        activeParameterFraction: Double? = nil
    ) {
        self.expertCount = expertCount
        self.activeExpertCount = activeExpertCount
        self.expertFeedForwardDimension = expertFeedForwardDimension
        // A router that fires k of n experts reads k/n of the feed-forward
        // weights, and the feed-forward is where most of a decoder's
        // parameters are, so the expert ratio is the fraction when nothing
        // more precise is stated.
        if let activeParameterFraction {
            self.activeParameterFraction = activeParameterFraction
        } else if let expertCount, let activeExpertCount, expertCount > 0 {
            self.activeParameterFraction = Double(activeExpertCount) / Double(expertCount)
        } else {
            self.activeParameterFraction = nil
        }
    }

    /// Whether anything here says the model is sparse.
    public var isSparse: Bool {
        (activeParameterFraction ?? 1) < 1
    }
}

/// Where the tokenizer for a model lives.
///
/// A reference rather than the tokenizer itself: a 128k-entry vocabulary with
/// merges is tens of megabytes of strings, and a caller that only wants to know
/// a model's shape should not pay for it. The reference is enough to build one
/// on demand, and the raw header stays available on ``ModelWeights/metadata``
/// for the embedded case.
public enum TokenizerReference: Sendable, Hashable {
    /// The vocabulary is in the model file's own header, under the given
    /// tokenizer model name (`gpt2`, `llama`, `bert`).
    case embedded(model: String)

    /// A sidecar `tokenizer.json` in Hugging Face format.
    case sidecarFile(path: String)

    /// The file said nothing. Legal — a raw weights dump is still loadable —
    /// but the caller must supply one before generating text.
    case absent
}
