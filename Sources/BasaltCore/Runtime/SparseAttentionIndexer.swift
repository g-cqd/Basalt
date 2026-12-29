/// Hardware-aligned Native Sparse Attention / QSA block-pooled indexer configuration
/// (Yuan et al. / DeepSeek-AI, arXiv:2502.11089; `qwen4exp` `attention.indexer.*`).
public struct SparseAttentionIndexerConfig: Sendable, Hashable {
    public let headCount: Int
    public let headDimension: Int
    public let topK: Int
    public let compressRatio: Int

    /// Number of compressed coarse blocks selected (`topK / compressRatio`).
    public var selectedBlockCount: Int { topK / compressRatio }

    public init(headCount: Int, headDimension: Int, topK: Int, compressRatio: Int) throws(EngineError) {
        guard headCount > 0, headDimension > 0 else {
            throw EngineError.malformedField(
                "attention.indexer headCount=\(headCount) headDimension=\(headDimension) must be positive")
        }
        guard compressRatio > 1 else {
            throw EngineError.malformedField("attention.compress_ratios = \(compressRatio) must be > 1")
        }
        guard topK > 0, topK % compressRatio == 0 else {
            throw EngineError.malformedField(
                "attention.indexer.top_k = \(topK) must be positive and divisible by compressRatio = \(compressRatio)")
        }
        self.headCount = headCount
        self.headDimension = headDimension
        self.topK = topK
        self.compressRatio = compressRatio
    }

    /// Parses `<family>.attention.indexer.*` and `attention.compress_ratios` from GGUF metadata, returning `nil` if absent.
    public static func resolve(from metadata: ModelMetadata, family: String) throws(EngineError) -> Self? {
        guard let heads = metadata["\(family).attention.indexer.head_count"]?.intValue else { return nil }
        let dim = metadata["\(family).attention.indexer.key_length"]?.intValue ?? 0
        let topK = metadata["\(family).attention.indexer.top_k"]?.intValue ?? 0
        let ratio =
            metadata["\(family).attention.compress_ratios"]?.intArrayValue?.first
            ?? metadata["\(family).attention.compress_ratios"]?.intValue ?? 0
        return try Self(headCount: heads, headDimension: dim, topK: topK, compressRatio: ratio)
    }
}

/// Deterministic coarse-block pooling and top-k selection for QSA / NSA sparse attention.
/// Guarantees that the newest tail block is always included and breaks ties deterministically by block index.
public enum SparseAttentionIndexer {
    /// Pools per-block indexer scores (`blockCount = ceil(totalTokens / compressRatio)`) and returns the
    /// sorted ascending indices of selected blocks (at most `config.selectedBlockCount`), always retaining
    /// the tail block (`blockCount - 1`).
    public static func selectBlocks(
        blockScores: [Float], config: SparseAttentionIndexerConfig
    ) -> [Int] {
        let totalBlocks = blockScores.count
        guard totalBlocks > 0 else { return [] }
        let budget = config.selectedBlockCount
        if totalBlocks <= budget {
            return Array(0 ..< totalBlocks)
        }
        let tail = totalBlocks - 1
        let remainingBudget = Swift.max(0, budget - 1)
        var nonTail = Array(0 ..< tail)
        nonTail.sort { a, b in
            let sa = blockScores[a]
            let sb = blockScores[b]
            if sa != sb { return sa > sb }
            return a < b
        }
        var chosen = Array(nonTail.prefix(remainingBudget))
        chosen.append(tail)
        chosen.sort()
        return chosen
    }

    /// Expands selected coarse block indices into exact token position ranges clipped to `0 ..< totalTokens`.
    public static func tokenRanges(
        forBlocks blocks: [Int], totalTokens: Int, compressRatio: Int
    ) -> [Range<Int>] {
        guard totalTokens > 0, compressRatio > 0 else { return [] }
        return blocks.compactMap { block in
            let start = block * compressRatio
            guard start < totalTokens else { return nil }
            return start ..< Swift.min(start + compressRatio, totalTokens)
        }
    }
}
