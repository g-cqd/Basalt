import Foundation

/// Manifold-Constrained Hyper-Connections (`mHC`, Xie et al. / DeepSeek-AI, arXiv:2512.24880;
/// Zhu et al., arXiv:2409.19606) used by `qwen4exp`.
///
/// Replaces single-stream residual `x + F(x)` with `C` parallel residual streams (`H ∈ R^{C×d}`)
/// mixed by Sinkhorn-Knopp doubly-stochastic matrices `H_res` (preserving identity-mapping stability)
/// plus per-stream input collapse `H_pre` and branch distribution `H_post`.
public struct HyperConnectionConfig: Sendable, Hashable {
    public let streamCount: Int
    public let lowRank: Int
    public let sinkhornIterations: Int

    public init(streamCount: Int, lowRank: Int, sinkhornIterations: Int = 20) throws(EngineError) {
        guard streamCount > 1 else {
            throw EngineError.malformedField("hyper_connection.count = \(streamCount) must be > 1")
        }
        guard lowRank > 0 else {
            throw EngineError.malformedField("hyper_connection.low_rank = \(lowRank) must be > 0")
        }
        guard sinkhornIterations >= 1 else {
            throw EngineError.malformedField("sinkhornIterations = \(sinkhornIterations) must be >= 1")
        }
        self.streamCount = streamCount
        self.lowRank = lowRank
        self.sinkhornIterations = sinkhornIterations
    }

    /// Parses `<family>.hyper_connection.count` and `low_rank` from GGUF metadata, returning `nil` if absent.
    public static func resolve(from metadata: ModelMetadata, family: String) throws(EngineError) -> Self? {
        let countKey = "\(family).hyper_connection.count"
        guard let rawCount = metadata[countKey]?.intValue else { return nil }
        let rawRank = metadata["\(family).hyper_connection.low_rank"]?.intValue ?? 0
        return try Self(streamCount: rawCount, lowRank: rawRank)
    }
}

/// Pure host reference kernels for Manifold-Constrained Hyper-Connections (`mHC`).
public enum HyperConnections {
    /// Projects a `size × size` row-major matrix of raw logits onto the doubly-stochastic Birkhoff polytope
    /// via numerically stabilized `exp` + Sinkhorn-Knopp alternating row/column normalization.
    public static func sinkhornProject(
        _ logits: [Float], size: Int, iterations: Int = 20, epsilon: Float = 1e-12
    ) throws(EngineError) -> [Float] {
        guard size > 0, logits.count == size * size else {
            throw EngineError.shapeMismatch(expected: [size * size], actual: [logits.count])
        }
        let iters = Swift.max(1, iterations)
        if epsilon == 1e-12, let verified = AlBasaltBridge.mhcSinkhornProject(logits, size: size, iterations: iters) {
            return verified
        }
        let maxVal = logits.max() ?? 0
        var matrix = logits.map { expf($0 - maxVal) }
        for _ in 0 ..< Swift.max(1, iterations) {
            for r in 0 ..< size {
                var rowSum: Float = 0
                for c in 0 ..< size { rowSum += matrix[r * size + c] }
                let inv = 1.0 / Swift.max(rowSum, epsilon)
                for c in 0 ..< size { matrix[r * size + c] *= inv }
            }
            for c in 0 ..< size {
                var colSum: Float = 0
                for r in 0 ..< size { colSum += matrix[r * size + c] }
                let inv = 1.0 / Swift.max(colSum, epsilon)
                for r in 0 ..< size { matrix[r * size + c] *= inv }
            }
        }
        return matrix
    }

    /// Collapses `C` parallel residual streams `[C × d]` into a single sub-block input `[d]` via `H_pre`.
    public static func mixInput(
        streams: [Float], streamCount: Int, dimension: Int, hPre: [Float]
    ) throws(EngineError) -> [Float] {
        guard streams.count == streamCount * dimension else {
            throw EngineError.shapeMismatch(expected: [streamCount * dimension], actual: [streams.count])
        }
        guard hPre.count == streamCount else {
            throw EngineError.shapeMismatch(expected: [streamCount], actual: [hPre.count])
        }
        var out = [Float](repeating: 0, count: dimension)
        for s in 0 ..< streamCount {
            let w = hPre[s]
            let base = s * dimension
            for d in 0 ..< dimension {
                out[d] += w * streams[base + d]
            }
        }
        return out
    }

    /// Updates `C` parallel residual streams: `H' = H_res · H + H_post ⊗ branchOutput`.
    public static func mixResidual(
        streams: [Float], branchOutput: [Float],
        streamCount: Int, dimension: Int,
        hRes: [Float], hPost: [Float]
    ) throws(EngineError) -> [Float] {
        guard streams.count == streamCount * dimension else {
            throw EngineError.shapeMismatch(expected: [streamCount * dimension], actual: [streams.count])
        }
        guard branchOutput.count == dimension else {
            throw EngineError.shapeMismatch(expected: [dimension], actual: [branchOutput.count])
        }
        guard hRes.count == streamCount * streamCount else {
            throw EngineError.shapeMismatch(expected: [streamCount * streamCount], actual: [hRes.count])
        }
        guard hPost.count == streamCount else {
            throw EngineError.shapeMismatch(expected: [streamCount], actual: [hPost.count])
        }
        var next = [Float](repeating: 0, count: streamCount * dimension)
        for dstStream in 0 ..< streamCount {
            let dstBase = dstStream * dimension
            let postW = hPost[dstStream]
            for d in 0 ..< dimension {
                next[dstBase + d] = postW * branchOutput[d]
            }
            for srcStream in 0 ..< streamCount {
                let resW = hRes[dstStream * streamCount + srcStream]
                let srcBase = srcStream * dimension
                for d in 0 ..< dimension {
                    next[dstBase + d] += resW * streams[srcBase + d]
                }
            }
        }
        return next
    }
}
