/// Pooling and Matryoshka Representation Learning (Kusupati et al., NeurIPS 2022) configuration for
/// `EmbeddingModel`: supports both bidirectional encoders (ModernBERT, Nomic, BGE, E5) and causal
/// decoder-based embedders (Qwen3-Embedding, NV-Embed, GritLM).
public enum EmbeddingPooling: Sendable, Hashable {
    /// First token (`row 0`, `[CLS]` / `<bos>`): used by BGE, BERT, RoBERTa, ModernBERT-CLS.
    case cls
    /// Arithmetic mean across all input tokens (`1/T ∑ h_t`): used by Nomic-Embed, E5, Sentence-BERT.
    case mean
    /// Final token (`row T - 1`, `<eos>`): used by causal LLM embedders such as Qwen3-Embedding!
    case lastToken
    /// Position-weighted linear decay mean (`w_t = (t + 1) / ∑_{s=1}^T s`, Muennighoff SGPT, 2022):
    /// gives later tokens in causal embedders strictly higher weight without discarding early context.
    case weightedMean
}

/// Complete specification of how `EmbeddingModel` contextualises, pools, truncates, and normalises
/// a token sequence into a dense embedding vector.
public struct EmbeddingConfiguration: Sendable, Hashable {
    /// `true` for bidirectional encoders (every token attends to every token); `false` for causal
    /// decoder-based embedders (Qwen3-Embedding, SGPT) where token `t` attends only to `0 ... t`.
    public var isBidirectional: Bool
    /// How `[T, D]` contextualized final-norm hidden states collapse to `[D]`.
    public var pooling: EmbeddingPooling
    /// Optional Matryoshka prefix dimension `1 <= m <= embeddingDimension` (e.g., 64, 128, 256, 512, 768)
    /// applied *before* L2 normalisation so every prefix slice lies on the unit hypersphere.
    public var matryoshkaDimension: Int?
    /// Whether to L2-normalise (`v / max(||v||_2, 1e-12)`) the output vector so dot product equals cosine similarity.
    public var l2Normalise: Bool

    public init(
        isBidirectional: Bool = true,
        pooling: EmbeddingPooling = .mean,
        matryoshkaDimension: Int? = nil,
        l2Normalise: Bool = true
    ) {
        self.isBidirectional = isBidirectional
        self.pooling = pooling
        self.matryoshkaDimension = matryoshkaDimension
        self.l2Normalise = l2Normalise
    }

    /// Standard preset for Qwen3-Embedding / decoder-only EOS-pooled embeddings.
    public static func causalLastToken(
        matryoshkaDimension: Int? = nil, l2Normalise: Bool = true
    ) -> EmbeddingConfiguration {
        EmbeddingConfiguration(
            isBidirectional: false, pooling: .lastToken,
            matryoshkaDimension: matryoshkaDimension, l2Normalise: l2Normalise)
    }

    /// Standard preset for bidirectional mean-pooled encoders (Nomic, E5, ModernBERT).
    public static func encoderMean(
        matryoshkaDimension: Int? = nil, l2Normalise: Bool = true
    ) -> EmbeddingConfiguration {
        EmbeddingConfiguration(
            isBidirectional: true, pooling: .mean,
            matryoshkaDimension: matryoshkaDimension, l2Normalise: l2Normalise)
    }

    /// Standard preset for bidirectional `[CLS]`-pooled encoders (BGE, BERT).
    public static func encoderCLS(
        matryoshkaDimension: Int? = nil, l2Normalise: Bool = true
    ) -> EmbeddingConfiguration {
        EmbeddingConfiguration(
            isBidirectional: true, pooling: .cls,
            matryoshkaDimension: matryoshkaDimension, l2Normalise: l2Normalise)
    }
}
