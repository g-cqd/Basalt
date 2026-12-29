import Foundation

/// End-to-end forward-pass wiring for `qwen4exp` frontier primitives:
/// - Manifold-Constrained Hyper-Connections (`mHC`: Sinkhorn-Knopp multi-stream residual mixing)
/// - QSA / NSA block-pooled sparse attention (`SparseAttentionIndexer`)
/// - Engram N-gram Hash Per-Layer Embedding injection (`EngramLookup` + `EngramTableReader`).
public enum Qwen4ForwardPass {
    /// Expands a single-stream hidden state `[dim, tokens]` into `C` identical residual streams
    /// `[C, dim]` per token for `mHC` multi-stream execution.
    public static func expandStreams(
        hidden: [Float], streamCount: Int, dimension: Int
    ) throws(EngineError) -> [Float] {
        guard streamCount > 1, dimension > 0, hidden.count == dimension else {
            throw EngineError.shapeMismatch(expected: [dimension], actual: [hidden.count])
        }
        var streams: [Float] = []
        streams.reserveCapacity(streamCount * dimension)
        for _ in 0 ..< streamCount {
            streams.append(contentsOf: hidden)
        }
        return streams
    }

    /// Per-layer weights for one `mHC` residual mixing step.
    public struct HyperConnectionWeights: Sendable {
        public let pre: [Float]
        public let post: [Float]
        public let residualLogits: [Float]

        public init(pre: [Float], post: [Float], residualLogits: [Float]) {
            self.pre = pre
            self.post = post
            self.residualLogits = residualLogits
        }
    }

    /// Runs one `mHC` residual step on `streams` (`[C × d]`):
    /// collapses via `H_pre`, evaluates `layerTransform`, projects `H_res` via Sinkhorn-Knopp,
    /// and updates `streams = H_res · streams + H_post ⊗ layerTransform(x)`.
    public static func stepHyperConnection(
        streams: [Float],
        config: HyperConnectionConfig,
        dimension: Int,
        weights: HyperConnectionWeights,
        layerTransform: ([Float]) throws(EngineError) -> [Float]
    ) throws(EngineError) -> [Float] {
        let collapsed = try HyperConnections.mixInput(
            streams: streams, streamCount: config.streamCount, dimension: dimension,
            hPre: weights.pre)
        let delta = try layerTransform(collapsed)
        let hRes = try HyperConnections.sinkhornProject(
            weights.residualLogits, size: config.streamCount, iterations: config.sinkhornIterations)
        return try HyperConnections.mixResidual(
            streams: streams, branchOutput: delta,
            streamCount: config.streamCount, dimension: dimension,
            hRes: hRes, hPost: weights.post)
    }

    /// Averages the `C` mHC streams back into a single `[dimension]` vector before final output norm.
    public static func collapseStreams(
        _ streams: [Float], streamCount: Int, dimension: Int
    ) throws(EngineError) -> [Float] {
        guard streamCount > 0, dimension > 0, streams.count == streamCount * dimension else {
            throw EngineError.shapeMismatch(
                expected: [streamCount * dimension], actual: [streams.count])
        }
        let inv = 1.0 / Float(streamCount)
        var out = [Float](repeating: 0, count: dimension)
        for c in 0 ..< streamCount {
            let base = c * dimension
            for d in 0 ..< dimension { out[d] += streams[base + d] * inv }
        }
        return out
    }

    /// Input tensors for one QSA / NSA sparse attention evaluation.
    public struct SparseAttentionInputs: Sendable {
        public let query: [Float]
        public let keys: [Float]
        public let values: [Float]
        public let headDimension: Int
        public let totalTokens: Int

        public init(
            query: [Float], keys: [Float], values: [Float],
            headDimension: Int, totalTokens: Int
        ) {
            self.query = query
            self.keys = keys
            self.values = values
            self.headDimension = headDimension
            self.totalTokens = totalTokens
        }
    }

    /// Computes QSA / NSA block-pooled sparse attention for one query vector `[headDim]` over
    /// `totalTokens` cached keys/values `[totalTokens × headDim]`:
    /// 1. Mean-pools keys into coarse blocks of size `config.compressRatio` and scores against `query`.
    /// 2. Selects top-k coarse blocks (always retaining the newest tail block) via `SparseAttentionIndexer`.
    /// 3. Evaluates exact scaled dot-product softmax attention strictly over selected token ranges.
    public static func sparseAttention(
        inputs: SparseAttentionInputs,
        config: SparseAttentionIndexerConfig,
        scale: Float
    ) throws(EngineError) -> [Float] {
        let (query, keys, values) = (inputs.query, inputs.keys, inputs.values)
        let (headDimension, totalTokens) = (inputs.headDimension, inputs.totalTokens)
        guard headDimension > 0, totalTokens > 0,
            query.count == headDimension,
            keys.count == totalTokens * headDimension,
            values.count == totalTokens * headDimension
        else {
            throw EngineError.shapeMismatch(
                expected: [totalTokens * headDimension], actual: [keys.count])
        }
        let blockSize = config.compressRatio
        let blockCount = (totalTokens + blockSize - 1) / blockSize
        var blockScores = [Float](repeating: 0, count: blockCount)
        for b in 0 ..< blockCount {
            let start = b * blockSize
            let end = Swift.min(start + blockSize, totalTokens)
            let invLen = 1.0 / Float(end - start)
            var dot: Float = 0
            for t in start ..< end {
                let kBase = t * headDimension
                for d in 0 ..< headDimension { dot += query[d] * keys[kBase + d] }
            }
            blockScores[b] = dot * invLen * scale
        }
        let chosen = SparseAttentionIndexer.selectBlocks(blockScores: blockScores, config: config)
        let ranges = SparseAttentionIndexer.tokenRanges(
            forBlocks: chosen, totalTokens: totalTokens, compressRatio: blockSize)

        var maxScore: Float = -.infinity
        var scores: [(token: Int, score: Float)] = []
        for range in ranges {
            for t in range {
                let kBase = t * headDimension
                var s: Float = 0
                for d in 0 ..< headDimension { s += query[d] * keys[kBase + d] }
                s *= scale
                if s > maxScore { maxScore = s }
                scores.append((t, s))
            }
        }
        var sumExp: Float = 0
        var out = [Float](repeating: 0, count: headDimension)
        for entry in scores {
            let w = expf(entry.score - maxScore)
            sumExp += w
            let vBase = entry.token * headDimension
            for d in 0 ..< headDimension { out[d] += w * values[vBase + d] }
        }
        let invSum = sumExp > 0 ? (1.0 / sumExp) : 0
        for d in 0 ..< headDimension { out[d] *= invSum }
        return out
    }

    /// Computes Engram N-gram hash PLE vector for `tokens` at `position` by hashing via `EngramLookup`
    /// and gathering + averaging rows from an SSD-backed `EngramTableReader` (`F_NOCACHE`), adding
    /// the gated Engram residual onto `hidden`.
    public static func applyEngramInjection(
        tokens: [Int],
        position: Int,
        hidden: inout [Float],
        config: EngramConfig,
        reader: EngramTableReader,
        gate: Float = 1.0
    ) throws(EngineError) {
        guard hidden.count == reader.rowElements else {
            throw EngineError.shapeMismatch(expected: [reader.rowElements], actual: [hidden.count])
        }
        let indices = EngramLookup.hashIndices(tokens: tokens, position: position, config: config)
        guard !indices.isEmpty else { return }
        let rows = try reader.gatherRows(indices)
        let dim = reader.rowElements
        let scale = gate / Float(indices.count)
        for h in 0 ..< indices.count {
            let base = h * dim
            for d in 0 ..< dim {
                hidden[d] += rows[base + d] * scale
            }
        }
    }
}
