import BasaltCore
import Foundation

/// Host-side embedding gather, RoPE cos/sin table construction, additive causal mask construction,
/// and FP16 `Data` bridging helpers for ``ANEFullTransformer``.
extension ANEFullTransformer {
    func gatherEmbeddingsChannelMajorFP16(
        tokens: [Int], paddedS: Int
    ) throws(EngineError) -> [Float16] {
        let dim = architecture.embeddingDimension
        let table = try weights.view(of: embeddingName)
        let scale = support.embeddingScale
        var out = [Float16](repeating: 0, count: dim * paddedS)
        var rowBuf = MutableTensor(dataType: .float32, shape: try TensorShape([dim]))
        for (t, tok) in tokens.enumerated() {
            let slice = try table.rows(tok ..< (tok + 1))
            try BlockDequantiser.dequantise(slice, into: &rowBuf)
            let vals = try rowBuf.toFloat32Array()
            for c in 0 ..< dim { out[c * paddedS + t] = Float16(vals[c] * scale) }
        }
        return out
    }

    func buildRoPETables(
        startPos: Int, validCount: Int, paddedS: Int, heads: Int, headDim: Int
    ) -> (cos: Data, sin: Data) {
        let half = headDim / 2
        let totalC = heads * headDim
        var cosVals = [Float16](repeating: 1, count: totalC * paddedS)
        var sinVals = [Float16](repeating: 0, count: totalC * paddedS)
        let isInterleaved = architecture.ropePairing == .interleaved
        for t in 0 ..< validCount {
            let pos = Float(startPos + t)
            for pair in 0 ..< half {
                let angle = pos * inverseFrequencies[pair]
                let c16 = Float16(Foundation.cos(angle))
                let s16 = Float16(Foundation.sin(angle))
                let (i0, i1) = isInterleaved ? (2 * pair, 2 * pair + 1) : (pair, pair + half)
                for h in 0 ..< heads {
                    let hBase = h * headDim
                    cosVals[(hBase + i0) * paddedS + t] = c16
                    cosVals[(hBase + i1) * paddedS + t] = c16
                    sinVals[(hBase + i0) * paddedS + t] = s16
                    sinVals[(hBase + i1) * paddedS + t] = s16
                }
            }
        }
        return (Self.fp16Data(cosVals), Self.fp16Data(sinVals))
    }

    func buildAdditiveMask(
        startPos: Int, validCount: Int, paddedS: Int, pastC: Int
    ) -> Data {
        let totalK = pastC + paddedS
        let negInf = Float16(-65504.0)
        var vals = [Float16](repeating: negInf, count: paddedS * totalK)
        for qi in 0 ..< paddedS {
            let rowOff = qi * totalK
            if qi < validCount {
                for ki in 0 ..< Swift.min(startPos, pastC) { vals[rowOff + ki] = 0 }
                for ki in 0 ... qi { vals[rowOff + pastC + ki] = 0 }
            } else {
                vals[rowOff + pastC] = 0
            }
        }
        return Self.fp16Data(vals)
    }

    static func fp16Data(_ array: [Float16]) -> Data {
        array.withUnsafeBytes { raw in unsafe Data(raw) }
    }

    static func extractFloat16Array(_ tensor: MutableTensor) -> [Float16] {
        var out = [Float16](repeating: 0, count: tensor.elementCount)
        out.withUnsafeMutableBytes { dst in
            unsafe tensor.bytes.withUnsafeBytes { src in
                if let d = dst.baseAddress, let s = src.baseAddress {
                    unsafe memcpy(d, s, Swift.min(dst.count, src.count))
                }
            }
        }
        return out
    }
}
