import AemiKernel
import Foundation

/// Native Apple Neural Engine (HWX) multi-tap feature fusion encoder for DFlash / DFlash2 checkpoints
/// (`y = RMSNorm(sum_{k=0}^{T-1} W_k · x_k) * gain`), mapping `T` target layer-input hidden states
/// of width `dim` (`dim >= 64`, `dim % 64 == 0`, `dim != 128`) into a single `[dim, tokens]` fused
/// representation directly on ANE (`spatialWidth = 16` tokens per dispatch).
/// SAFETY: all shader execution and shared-surface access is serialized by the internal `gate` `Mutex`.
public final class ANEDFlash2FeatureEncoder: @unchecked Sendable {
    public let tapCount: Int
    public let dimension: Int
    public let spatialWidth: Int
    public let precision: ANEWeightPrecision

    private let shaders: [ANEShader]
    private let normGain: [Float]
    private let normEpsilon: Float
    private let gate = Lock<Void>(())

    public init(
        tapCount: Int,
        dimension: Int,
        spatialWidth: Int = 16,
        precision: ANEWeightPrecision = .int8,
        fcWeightsRowMajor: [Float],
        encOutputNormGain: [Float],
        normEpsilon: Float = 1e-5
    ) throws(SiliconError) {
        guard tapCount >= 1,
            dimension >= 64, dimension.isMultiple(of: 64), dimension != 128,
            spatialWidth >= 16, spatialWidth <= 128, spatialWidth.isMultiple(of: 16)
        else {
            throw .invalidShape(
                "ANEDFlash2FeatureEncoder: unsupported tap=\(tapCount) dim=\(dimension) S=\(spatialWidth)")
        }
        guard fcWeightsRowMajor.count == dimension * tapCount * dimension,
            encOutputNormGain.count == dimension
        else {
            throw .invalidShape("ANEDFlash2FeatureEncoder: weight/norm length mismatch")
        }

        var compiled: [ANEShader] = []
        compiled.reserveCapacity(tapCount)
        for tap in 0 ..< tapCount {
            compiled.append(
                try Self.compileTapShader(
                    fcWeightsRowMajor: fcWeightsRowMajor, tap: tap, tapCount: tapCount,
                    dimension: dimension, spatialWidth: spatialWidth, precision: precision))
        }
        self.tapCount = tapCount
        self.dimension = dimension
        self.spatialWidth = spatialWidth
        self.precision = precision
        self.shaders = compiled
        self.normGain = encOutputNormGain
        self.normEpsilon = normEpsilon
    }

    private static func compileTapShader(
        fcWeightsRowMajor: [Float],
        tap: Int,
        tapCount: Int,
        dimension: Int,
        spatialWidth: Int,
        precision: ANEWeightPrecision
    ) throws(SiliconError) -> ANEShader {
        let concatDim = tapCount * dimension
        let tapColStart = tap * dimension
        switch precision {
            case .fp16:
                var w16 = [Float16](repeating: 0, count: dimension * dimension)
                for o in 0 ..< dimension {
                    let srcRow = o * concatDim + tapColStart
                    let dstRow = o * dimension
                    for i in 0 ..< dimension { w16[dstRow + i] = Float16(fcWeightsRowMajor[srcRow + i]) }
                }
                let data = w16.withUnsafeBytes { raw in unsafe Data(raw) }
                return try ANEShader.compileNativeDense(
                    inputChannels: dimension, outputChannels: dimension,
                    spatialWidth: spatialWidth, precision: .fp16, activation: .none, weights: data)
            case .int8:
                var w8 = [Int8](repeating: 0, count: dimension * dimension)
                var scales = [UInt16](repeating: 0, count: dimension)
                for o in 0 ..< dimension {
                    let srcRow = o * concatDim + tapColStart
                    var mx: Float = 0
                    for i in 0 ..< dimension { mx = Swift.max(mx, abs(fcWeightsRowMajor[srcRow + i])) }
                    let scale = mx > 1e-12 ? (mx / 127.0) : 1.0
                    let inv = mx > 1e-12 ? (1.0 / scale) : 0.0
                    scales[o] = Float16(scale).bitPattern
                    let dstRow = o * dimension
                    for i in 0 ..< dimension {
                        let scaled = (fcWeightsRowMajor[srcRow + i] * inv).rounded()
                        let q = scaled.isFinite ? Int(Swift.max(-127.0, Swift.min(127.0, scaled))) : 0
                        w8[dstRow + i] = Int8(Swift.max(-127, Swift.min(127, q)))
                    }
                }
                let data = w8.withUnsafeBytes { raw in unsafe Data(raw) }
                return try ANEShader.compileNativeDense(
                    inputChannels: dimension, outputChannels: dimension,
                    spatialWidth: spatialWidth, precision: .int8, activation: .none,
                    weights: data, scalesFP16: scales)
            case .int4:
                var w4 = [UInt8](repeating: 0, count: (dimension * dimension) / 2)
                var scales = [UInt16](repeating: 0, count: dimension)
                for o in 0 ..< dimension {
                    let srcRow = o * concatDim + tapColStart
                    var mx: Float = 0
                    for i in 0 ..< dimension { mx = Swift.max(mx, abs(fcWeightsRowMajor[srcRow + i])) }
                    let scale = mx > 1e-12 ? (mx / 7.0) : 1.0
                    let inv = mx > 1e-12 ? (1.0 / scale) : 0.0
                    scales[o] = Float16(scale).bitPattern
                    let dstRow = (o * dimension) / 2
                    for i in stride(from: 0, to: dimension, by: 2) {
                        let s0 = (fcWeightsRowMajor[srcRow + i] * inv).rounded()
                        let s1 = (fcWeightsRowMajor[srcRow + i + 1] * inv).rounded()
                        let q0 = s0.isFinite ? Int(Swift.max(-8.0, Swift.min(7.0, s0))) : 0
                        let q1 = s1.isFinite ? Int(Swift.max(-8.0, Swift.min(7.0, s1))) : 0
                        w4[dstRow + (i / 2)] = UInt8(q0 & 0x0F) | UInt8((q1 & 0x0F) << 4)
                    }
                }
                let data = w4.withUnsafeBytes { raw in unsafe Data(raw) }
                return try ANEShader.compileNativeDense(
                    inputChannels: dimension, outputChannels: dimension,
                    spatialWidth: spatialWidth, precision: .int4, activation: .none,
                    weights: data, scalesFP16: scales)
        }
    }

    public func encode(tapInputs: [[Float]], tokenCount: Int) throws(SiliconError) -> [Float] {
        guard tapInputs.count == tapCount, tokenCount > 0 else {
            throw .invalidShape("ANEDFlash2FeatureEncoder: expected \(tapCount) taps and positive tokenCount")
        }
        for tap in tapInputs where tap.count < tokenCount * dimension {
            throw .invalidShape("ANEDFlash2FeatureEncoder: tap input shorter than tokenCount * dim")
        }

        let res: Result<[Float], SiliconError> = gate.withLock { _ in
            do throws(SiliconError) {
                var output = [Float](repeating: 0, count: tokenCount * dimension)
                var inChunk = [Float](repeating: 0, count: spatialWidth * dimension)
                let rowBytes = spatialWidth * 2
                let rowStride = (rowBytes + 63) & ~63
                var start = 0
                while start < tokenCount {
                    let chunk = Swift.min(spatialWidth, tokenCount - start)
                    for t in 0 ..< chunk {
                        let dstBase = (start + t) * dimension
                        for c in 0 ..< dimension { output[dstBase + c] = 0 }
                    }
                    for tap in 0 ..< tapCount {
                        let src = tapInputs[tap]
                        for t in 0 ..< chunk {
                            let sBase = (start + t) * dimension
                            let dBase = t * dimension
                            for c in 0 ..< dimension { inChunk[dBase + c] = src[sBase + c] }
                        }
                        if chunk < spatialWidth {
                            for i in (chunk * dimension) ..< (spatialWidth * dimension) { inChunk[i] = 0 }
                        }
                        let inPlanar16 = ANEShader.neonTransposeF32ToF16(
                            inChunk, width: dimension, tokens: spatialWidth)
                        let inData = inPlanar16.withUnsafeBytes { raw in unsafe Data(raw) }
                        let shader = shaders[tap]
                        try shader.writeInput(
                            inData, at: 0, rowBytes: rowBytes, rowStride: rowStride, rowCount: dimension)
                        try shader.evaluate()
                        let outData = try shader.readOutput(
                            at: 0, rowBytes: rowBytes, rowStride: rowStride, rowCount: dimension)
                        var outPlanar16 = [UInt16](repeating: 0, count: dimension * spatialWidth)
                        outPlanar16.withUnsafeMutableBytes { dst in
                            unsafe outData.withUnsafeBytes { src in
                                _ = unsafe memcpy(dst.baseAddress!, src.baseAddress!, Swift.min(dst.count, src.count))
                            }
                        }
                        let outChunk = ANEShader.neonTransposeF16ToF32(
                            outPlanar16, width: dimension, tokens: spatialWidth)
                        for t in 0 ..< chunk {
                            let sBase = t * dimension
                            let dBase = (start + t) * dimension
                            for c in 0 ..< dimension { output[dBase + c] += outChunk[sBase + c] }
                        }
                    }
                    applyNormInPlace(&output, startToken: start, count: chunk)
                    start += chunk
                }
                return .success(output)
            } catch {
                return .failure(error)
            }
        }
        return try res.get()
    }

    private func applyNormInPlace(_ output: inout [Float], startToken: Int, count: Int) {
        for t in 0 ..< count {
            let base = (startToken + t) * dimension
            var sumSq: Float = 0
            for c in 0 ..< dimension {
                let v = output[base + c]
                sumSq += v * v
            }
            let inv = 1.0 / (sumSq / Float(dimension) + normEpsilon).squareRoot()
            for c in 0 ..< dimension { output[base + c] = output[base + c] * inv * normGain[c] }
        }
    }
}
