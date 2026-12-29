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

    /// How many leading elements of each head are rotated. Equal to ``headDimension`` for every family but
    /// Qwen3.5, which turns a quarter of each head and leaves the rest as projected.
    public let ropeDimension: Int

    /// Whether the query projection is twice as wide, its second half being a per-element gate applied to the
    /// attention output through a sigmoid (Qwen3.5's full-attention blocks).
    public let attentionOutputGate: Bool

    /// `nil` for a model whose every block is full attention.
    public let hybrid: HybridLayout?

    /// Optional geometry per trunk block. Merely carrying it does not enable non-uniform execution.
    public let layerAttention: [AttentionLayerGeometry]?

    /// Optional per-layer feed-forward widths (e.g. Gemma 4 double-wide MLP: `[6144 × 15, 12288 × 20]`).
    /// `nil` when every block uses ``feedForwardDimension``.
    public let layerFeedForwardDimensions: [Int]?

    /// Number of times the looped core (`loopRange ?? 0 ..< physicalLayerCount`) runs in sequence
    /// (`2` for Nanbeige4.3-3B whole-trunk loop; `N` for `inkling2_loop` partial-core loop).
    public let loopCount: Int

    /// Physical layer range `[coreStart ..< coreEnd)` repeated `loopCount` times when `loopCount > 1`;
    /// `nil` means the entire physical trunk `[0 ..< physicalLayerCount)` is looped.
    public let loopRange: Range<Int>?

    /// When `false` (default for Nanbeige4.3), applies `output_norm` between consecutive loops.
    public let skipLoopFinalNorm: Bool

    /// Non-`nil` for `general.architecture == "dflash"` DFlash / DFlash2 parallel speculative draft checkpoints.
    public let dflash: DFlashMetadata?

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
        sparsity: SparseActivation? = nil,
        ropeDimension: Int? = nil,
        attentionOutputGate: Bool = false,
        hybrid: HybridLayout? = nil,
        layerAttention: [AttentionLayerGeometry]? = nil,
        layerFeedForwardDimensions: [Int]? = nil,
        loopCount: Int = 1,
        loopRange: Range<Int>? = nil,
        skipLoopFinalNorm: Bool = false,
        dflash: DFlashMetadata? = nil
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
        self.ropeDimension = ropeDimension ?? headDimension
        self.attentionOutputGate = attentionOutputGate
        self.hybrid = hybrid
        self.layerAttention = layerAttention
        self.layerFeedForwardDimensions = layerFeedForwardDimensions
        self.loopCount = Swift.max(loopCount, 1)
        self.loopRange = loopRange
        self.skipLoopFinalNorm = skipLoopFinalNorm
        self.dflash = dflash
    }

    /// Number of distinct physical weight blocks stored in the checkpoint.
    /// For partial-core loops (`loopRange = coreStart ..< coreEnd`), `layerCount == physical + (loopCount - 1) * coreLen`.
    public var physicalLayerCount: Int {
        guard loopCount > 1 else { return layerCount }
        if let range = loopRange, !range.isEmpty {
            return layerCount - (loopCount - 1) * range.count
        }
        return layerCount / loopCount
    }

    /// Maps logical layer index `0 ..< layerCount` to its physical weight block `0 ..< physicalLayerCount`.
    public func physicalLayer(forLogical index: Int) -> Int {
        guard loopCount > 1 else { return index }
        if let range = loopRange, !range.isEmpty {
            let coreLen = range.count
            let loopedTotal = loopCount * coreLen
            if index < range.lowerBound { return index }
            let offsetInCore = index - range.lowerBound
            if offsetInCore < loopedTotal {
                return range.lowerBound + (offsetInCore % coreLen)
            }
            return range.upperBound + (offsetInCore - loopedTotal)
        }
        return index % physicalLayerCount
    }

    /// Whether an inter-loop `output_norm` RMSNorm runs after logical layer `index`.
    public func appliesLoopBoundaryNorm(afterLogicalLayer index: Int) -> Bool {
        guard loopCount > 1, !skipLoopFinalNorm, (index + 1) < layerCount else { return false }
        if let range = loopRange, !range.isEmpty {
            let coreLen = range.count
            let offsetAfter = (index + 1) - range.lowerBound
            return offsetAfter > 0 && offsetAfter < loopCount * coreLen && (offsetAfter % coreLen) == 0
        }
        return ((index + 1) % physicalLayerCount) == 0
    }

    /// The feed-forward width of block `layer`, falling back to ``feedForwardDimension`` when uniform.
    public func feedForwardDimension(atLayer layer: Int) -> Int {
        if let perLayer = layerFeedForwardDimensions, layer >= 0, layer < perLayer.count {
            return perLayer[layer]
        }
        return feedForwardDimension
    }

    /// Whether `layer` is a linear-attention block, which owns recurrent state and no keys or values.
    public func isLinearAttention(layer: Int) -> Bool {
        guard let hybrid, layer >= 0, layer < hybrid.isLinear.count else { return false }
        return hybrid.isLinear[layer]
    }

    /// The slot of the key/value cache `layer` owns, or `nil` for a block that keeps none. A cache is sized for
    /// the blocks that attend, so a hybrid model's cache is a quarter of the size a dense count would make it.
    public func attentionSlot(ofLayer layer: Int) -> Int? {
        guard !isLinearAttention(layer: layer) else { return nil }
        return layer - (0 ..< layer).count(where: { isLinearAttention(layer: $0) })
    }

    /// How many of the first `depth` blocks attend, and so how many cache slots they need.
    public func attentionLayerCount(upTo depth: Int? = nil) -> Int {
        let depth = Swift.min(depth ?? layerCount, layerCount)
        return depth - (0 ..< depth).count(where: { isLinearAttention(layer: $0) })
    }

    /// The linear-attention block's slot among the recurrent states, or `nil` for an attending block.
    public func recurrentSlot(ofLayer layer: Int) -> Int? {
        guard isLinearAttention(layer: layer) else { return nil }
        return (0 ..< layer).count(where: { isLinearAttention(layer: $0) })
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
        2 * attentionLayerCount() * keyValueHeadCount * headDimension * dataType.byteWidth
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
