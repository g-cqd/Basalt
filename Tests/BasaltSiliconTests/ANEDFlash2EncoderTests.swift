import BasaltSilicon
import Foundation
import Testing

@Suite("ANE DFlash2 multi-tap feature encoder")
struct ANEDFlash2EncoderTests {
    private static func cosine(_ a: [Float], _ b: [Float]) -> Float {
        var dot: Float = 0
        var na: Float = 0
        var nb: Float = 0
        for i in 0 ..< a.count {
            dot += a[i] * b[i]
            na += a[i] * a[i]
            nb += b[i] * b[i]
        }
        return dot / max(na.squareRoot() * nb.squareRoot(), 1e-12)
    }

    @Test
    func
        `ANEDFlash2FeatureEncoder matches exact FP32 oracle across FP16 & INT8 and benchmarks Nanbeige 15360->3072 on M3 ANE`()
        throws
    {
        let caps = SiliconCapabilities.probe()
        guard caps.hasANE, caps.supportsPrecompiledHWX else { return }

        // 1. Exact numerical parity check on 3 taps x 256 dim -> 256 dim (`S = 16`, 5 tokens ragged tail)
        let taps = 3
        let dim = 256
        let tokens = 5
        let concatDim = taps * dim
        var state: UInt64 = 0xDF2A_4E01_0001
        func nextVal(_ scale: Float) -> Float {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= (z >> 31)
            return (Float(Int64(bitPattern: z >> 1) % 2001 - 1000) / 1000.0) * scale
        }
        let fcWeights = (0 ..< dim * concatDim).map { _ in nextVal(0.08) }
        let normGain = (0 ..< dim).map { _ in 0.8 + abs(nextVal(0.4)) }
        let tapInputs = (0 ..< taps).map { _ in (0 ..< tokens * dim).map { _ in nextVal(0.5) } }

        // CPU FP32 oracle: y[t, o] = RMSNorm(sum_k sum_i W[o, k*dim + i] * tap_k[t, i]) * gain[o]
        var expected = [Float](repeating: 0, count: tokens * dim)
        for t in 0 ..< tokens {
            var row = [Float](repeating: 0, count: dim)
            for o in 0 ..< dim {
                var acc: Float = 0
                let wRow = o * concatDim
                for k in 0 ..< taps {
                    let src = tapInputs[k]
                    let sBase = t * dim
                    let wBase = wRow + k * dim
                    for i in 0 ..< dim { acc += fcWeights[wBase + i] * src[sBase + i] }
                }
                row[o] = acc
            }
            let sumSq = row.reduce(Float(0)) { $0 + $1 * $1 }
            let inv = 1.0 / (sumSq / Float(dim) + 1e-5).squareRoot()
            for o in 0 ..< dim { expected[t * dim + o] = row[o] * inv * normGain[o] }
        }

        let encFP16 = try ANEDFlash2FeatureEncoder(
            tapCount: taps, dimension: dim, spatialWidth: 16, precision: .fp16,
            fcWeightsRowMajor: fcWeights, encOutputNormGain: normGain)
        let encINT8 = try ANEDFlash2FeatureEncoder(
            tapCount: taps, dimension: dim, spatialWidth: 16, precision: .int8,
            fcWeightsRowMajor: fcWeights, encOutputNormGain: normGain)
        let outFP16 = try encFP16.encode(tapInputs: tapInputs, tokenCount: tokens)
        let outINT8 = try encINT8.encode(tapInputs: tapInputs, tokenCount: tokens)

        let cosFP16 = Self.cosine(outFP16, expected)
        let cosINT8 = Self.cosine(outINT8, expected)
        #expect(cosFP16 > 0.999, "ANE FP16 DFlash2 encoder cosine too low: \(cosFP16)")
        #expect(cosINT8 > 0.995, "ANE INT8 DFlash2 encoder cosine too low: \(cosINT8)")

        // 2. Live full-scale Nanbeige4.3-3B-Dflash2 geometry benchmark on M3 ANE: 5 taps x 3072 -> 3072 (S=16)!
        let nbTaps = 5
        let nbDim = 3072
        let nbTokens = 8
        let nbW = (0 ..< nbDim * nbTaps * nbDim).map { Float(($0 % 17) - 8) * 0.01 }
        let nbGain = [Float](repeating: 1.0, count: nbDim)
        let nbIn = (0 ..< nbTaps).map { k in (0 ..< nbTokens * nbDim).map { Float((($0 + k) % 13) - 6) * 0.05 } }
        let nbEnc = try ANEDFlash2FeatureEncoder(
            tapCount: nbTaps, dimension: nbDim, spatialWidth: 16, precision: .int8,
            fcWeightsRowMajor: nbW, encOutputNormGain: nbGain)
        // Warmup + 10 timed runs
        _ = try nbEnc.encode(tapInputs: nbIn, tokenCount: nbTokens)
        let clock = ContinuousClock()
        var timesMs: [Double] = []
        for _ in 0 ..< 10 {
            let dt = try clock.measure { _ = try nbEnc.encode(tapInputs: nbIn, tokenCount: nbTokens) }
            timesMs.append(Double(dt.components.seconds) * 1e3 + Double(dt.components.attoseconds) * 1e-15)
        }
        let medMs = timesMs.sorted()[5]
        let flops = 2.0 * Double(nbTaps * nbDim) * Double(nbDim) * 16.0  // S=16 ANE tile
        let tflops = flops / (medMs * 1e9)
        print(
            "[ane-dflash2] 256d parity: FP16 cos=\((Double(cosFP16) * 10_000).rounded() / 10_000), "
                + "INT8 cos=\((Double(cosINT8) * 10_000).rounded() / 10_000) | "
                + "Nanbeige 15360->3072 (S=16, INT8) on ANE: \((medMs * 100).rounded() / 100) ms (\((tflops * 100).rounded() / 100) TFLOP/s)"
        )
    }
}
