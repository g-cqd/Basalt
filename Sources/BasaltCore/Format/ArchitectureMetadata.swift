public struct ArchitectureMetadata: Sendable, Hashable {
    public let architecture: String
    public let layerCount: Int
    public let embeddingDimension: Int
    public let feedForwardDimension: Int
    public let headCount: Int

    /// Equal to ``headCount`` for multi-head attention, fewer for grouped-query, one for multi-query.
    public let keyValueHeadCount: Int

    /// Usually `embeddingDimension / headCount`, but not always (Gemma states it independently), so it is carried rather than computed.
    public let headDimension: Int

    public let vocabularySize: Int
    public let contextLength: Int
    public let normEpsilon: Float
    public let ropeTheta: Float
    public let ropePairing: RotaryPairing
    public let activation: ActivationFunction

    /// When true there is no `output.weight` tensor and the runtime must transpose the embeddings instead.
    public let tiesWordEmbeddings: Bool

    /// How much of the model runs for one token; `nil` means dense. Must not be assumed dense — mixture-of-experts and nested/per-layer-embedding checkpoints read a fraction of stored parameters.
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

    public var groupedQueryFactor: Int {
        keyValueHeadCount > 0 ? headCount / keyValueHeadCount : 1
    }

    /// Written as `queryHead * keyValueHeadCount / headCount` rather than `queryHead / groupedQueryFactor`: the two differ when the counts don't divide, and the division form can map the last query head out of range.
    public func keyValueHead(forQueryHead queryHead: Int) -> Int {
        guard headCount > 0, keyValueHeadCount > 0 else { return 0 }
        return Swift.min(queryHead * keyValueHeadCount / headCount, keyValueHeadCount - 1)
    }

    public func keyValueCacheBytesPerToken(dataType: TensorDataType) -> Int {
        2 * layerCount * keyValueHeadCount * headDimension * dataType.byteWidth
    }
}

/// How much of a checkpoint runs for one token: a mixture of experts counts them, a nested model states a fraction, and a checkpoint may be both.
public struct SparseActivation: Sendable, Hashable {
    /// `nil` for a model that is not a mixture of experts.
    public let expertCount: Int?

    public let activeExpertCount: Int?

    /// For a mixture, usually much smaller than ``ArchitectureMetadata/feedForwardDimension``.
    public let expertFeedForwardDimension: Int?

    /// `nil` when the format does not say, which means any estimate is a guess.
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
        // The feed-forward holds most of a decoder's parameters, so the expert ratio approximates the fraction when nothing more precise is stated.
        if let activeParameterFraction {
            self.activeParameterFraction = activeParameterFraction
        } else if let expertCount, let activeExpertCount, expertCount > 0 {
            self.activeParameterFraction = Double(activeExpertCount) / Double(expertCount)
        } else {
            self.activeParameterFraction = nil
        }
    }

    public var isSparse: Bool {
        (activeParameterFraction ?? 1) < 1
    }
}

public enum TokenizerReference: Sendable, Hashable {
    case embedded(model: String)
    case sidecarFile(path: String)

    /// Legal — a raw weights dump is still loadable — but the caller must supply a tokenizer before generating text.
    case absent
}
