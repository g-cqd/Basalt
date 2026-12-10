import AemiKernels
import AemiVector

import func Foundation.sqrt

/// **TurboQuant + Extended RaBitQ / QJL** (Zandieh et al., ICLR 2026; Gao et al., SIGMOD 2025):
/// Randomized orthogonal block-Hadamard preconditioning (`AemiVector.BlockHadamardRotation`) +
/// exact finite-`d` `Beta((d-1)/2, (d-1)/2)` Lloyd-Max scalar quantization (`AemiVector.BetaLloydMaxCodebook`)
/// supporting:
/// 1. **Extended RaBitQ length-renormalization (`quantizeRenorm` / `innerProductRenorm`)**: 2-, 3-, or 4-bit
///    codebook with a single unbiased length-renormalization scalar `||x|| / <u, x_hat>` (zero extra bit-plane,
///    zero second FWHT, ~2× lower attention KL & 2× higher retrieval R@1 than 3+1 QJL at 4 bits/dim).
/// 2. **1-bit QJL residual mode (`quantize` / `innerProduct`)**: 2- or 3-bit Lloyd-Max + 1-bit QJL residual
///    sign projection retained for compatibility and head-to-head comparison.
public struct TurboQuantCodec: Sendable {
    public let dimension: Int
    public let valueBits: Int
    private let rotation: BlockHadamardRotation
    private let codebook: BetaLloydMaxCodebook
    /// Exact finite-`d` `Beta((d-1)/2, (d-1)/2)` Lloyd-Max centroids.
    public var centroids: [Float] { codebook.centroids }
    /// Deterministic Rademacher diagonal signs (`+1` / `-1`) for the legacy single-round QJL path.
    public let signs: [Float]
    /// Deterministic second Rademacher diagonal for QJL residual projection `H · D_qjl`.
    public let qjlSigns: [Float]

    /// Compact length-renormalized representation (`valueBits` bits/dim + 1 float `||x|| / <u, x_hat>`).
    public struct PackedRenormVector: Sendable, Equatable {
        /// Original L2 norm `||x||_2`.
        public let norm: Float
        /// Length-renormalization factor `||x||_2 / max(<u, x_hat>, 1e-6)` for unbiased inner products.
        public let renormScale: Float
        /// Packed exact Beta Lloyd-Max centroid indices (`valueBits` bits per coordinate).
        public let codes: [UInt8]
    }

    /// Packed representation of one rotated key/value vector (`valueBits` Lloyd-Max + 1-bit QJL residual).
    public struct PackedVector: Sendable, Equatable {
        public let norm: Float
        public let residualNorm: Float
        public let codes: [UInt8]
        public let qjlBits: [UInt64]
    }

    public init(dimension: Int, valueBits: Int = 4, seed: UInt64 = 0x5455_5242_4F51_5541) throws(EngineError) {
        guard dimension >= 8, dimension <= BlockHadamardRotation.maxDimension, dimension % 8 == 0 else {
            throw EngineError.invalidShape(dimensions: [dimension])
        }
        guard valueBits >= 2, valueBits <= 4 else {
            throw EngineError.unsupportedQuantisation(
                "TurboQuant supports 2-, 3-, or 4-bit codebooks, not \(valueBits)")
        }
        do {
            self.rotation = try BlockHadamardRotation(dimension: dimension, seed: seed)
            self.codebook = try BetaLloydMaxCodebook.make(bits: valueBits, dimension: dimension)
        } catch {
            throw EngineError.invalidShape(dimensions: [dimension])
        }
        self.dimension = dimension
        self.valueBits = valueBits
        self.signs = Self.rademacher(count: dimension, seed: seed)
        self.qjlSigns = Self.rademacher(count: dimension, seed: seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    /// Quantizes `vector` using 2-round permuted block-Hadamard + exact finite-`d` Beta Lloyd-Max
    /// + RaBitQ length-renormalization (`||x|| / <u, x_hat>`). Works for any `8 | dimension`.
    public func quantizeRenorm(_ vector: [Float]) throws(EngineError) -> PackedRenormVector {
        guard vector.count == dimension else {
            throw EngineError.shapeMismatch(expected: [dimension], actual: [vector.count])
        }
        let normSq: Float = vector.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return 0 }
            return unsafe AemiKernels.l2NormSquaredFloat(ptr, count: dimension)
        }
        let norm = sqrt(normSq)
        guard norm > 1e-12 else {
            return PackedRenormVector(
                norm: 0, renormScale: 0,
                codes: Self.packCodes([UInt8](repeating: 0, count: dimension), bits: valueBits))
        }
        var rotated = [Float](repeating: 0, count: dimension)
        var scratch = [Float](repeating: 0, count: dimension)
        rotation.applyScaled(from: vector, scale: 1.0 / norm, into: &rotated, scratch: &scratch)

        let cents = codebook.centroids
        var indices = [UInt8](repeating: 0, count: dimension)
        var align: Float = 0
        for i in 0 ..< dimension {
            let code = codebook.encodeScalar(rotated[i])
            indices[i] = UInt8(code)
            align += rotated[i] * cents[code]
        }
        return PackedRenormVector(
            norm: norm, renormScale: norm / max(align, 1e-6),
            codes: Self.packCodes(indices, bits: valueBits))
    }

    /// Unbiased inner product `<query, key>` directly in rotated space via RaBitQ length-renormalization.
    public func innerProductRenorm(query: [Float], key: PackedRenormVector) throws(EngineError) -> Float {
        guard query.count == dimension else {
            throw EngineError.shapeMismatch(expected: [dimension], actual: [query.count])
        }
        var qRot = [Float](repeating: 0, count: dimension)
        var scratch = [Float](repeating: 0, count: dimension)
        rotation.applyScaled(from: query, scale: 1.0, into: &qRot, scratch: &scratch)
        let cents = codebook.centroids
        let indices = Self.unpackCodes(key.codes, count: dimension, bits: valueBits)
        var dot: Float = 0
        for i in 0 ..< dimension { dot += qRot[i] * cents[Int(indices[i])] }
        return dot * key.renormScale
    }

    /// Reconstructs an approximate dense vector in the original basis from a length-renormalized code.
    public func dequantizeRenorm(_ packed: PackedRenormVector) throws(EngineError) -> [Float] {
        let cents = codebook.centroids
        let indices = Self.unpackCodes(packed.codes, count: dimension, bits: valueBits)
        var rotHat = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension { rotHat[i] = cents[Int(indices[i])] * packed.norm }
        do {
            return try rotation.applyInverse(rotHat)
        } catch {
            throw EngineError.invalidShape(dimensions: [dimension])
        }
    }

    /// Quantizes `vector` (`dimension` power-of-2 floats) into `valueBits` Beta Lloyd-Max + 1-bit QJL residual.
    public func quantize(_ vector: [Float]) throws(EngineError) -> PackedVector {
        guard vector.count == dimension else {
            throw EngineError.shapeMismatch(expected: [dimension], actual: [vector.count])
        }
        guard (dimension & (dimension - 1)) == 0 else {
            throw EngineError.invalidShape(dimensions: [dimension])
        }
        let normSq: Float = vector.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return 0 }
            return unsafe AemiKernels.l2NormSquaredFloat(ptr, count: dimension)
        }
        let norm = sqrt(normSq)
        let invNorm: Float = norm > 1e-12 ? (1.0 / norm) : 0
        var rotated = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension { rotated[i] = vector[i] * invNorm * signs[i] }
        Self.applyFWHT(&rotated)

        let cents = codebook.centroids
        var indices = [UInt8](repeating: 0, count: dimension)
        var residual = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension {
            let bestIdx = codebook.encodeScalar(rotated[i])
            indices[i] = UInt8(bestIdx)
            residual[i] = rotated[i] - cents[bestIdx]
        }

        let resNormSq: Float = residual.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return 0 }
            return unsafe AemiKernels.l2NormSquaredFloat(ptr, count: dimension)
        }
        let resNorm = sqrt(resNormSq)
        var qjlProj = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension { qjlProj[i] = residual[i] * qjlSigns[i] }
        Self.applyFWHT(&qjlProj)

        let wordCount = (dimension + 63) >> 6
        var qjlBits = [UInt64](repeating: 0, count: wordCount)
        for i in 0 ..< dimension where qjlProj[i] >= 0 {
            qjlBits[i >> 6] |= (UInt64(1) << UInt64(i & 63))
        }
        return PackedVector(
            norm: norm, residualNorm: resNorm,
            codes: Self.packCodes(indices, bits: valueBits), qjlBits: qjlBits)
    }

    /// Computes the unbiased inner product `<query, key>` in rotated space with 1-bit QJL correction.
    public func innerProduct(query: [Float], key: PackedVector) throws(EngineError) -> Float {
        guard query.count == dimension else {
            throw EngineError.shapeMismatch(expected: [dimension], actual: [query.count])
        }
        var qRot = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension { qRot[i] = query[i] * signs[i] }
        Self.applyFWHT(&qRot)

        let cents = codebook.centroids
        let indices = Self.unpackCodes(key.codes, count: dimension, bits: valueBits)
        var mainDot: Float = 0
        for i in 0 ..< dimension { mainDot += qRot[i] * cents[Int(indices[i])] }

        var qQjl = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension { qQjl[i] = qRot[i] * qjlSigns[i] }
        Self.applyFWHT(&qQjl)
        var qjlDot: Float = 0
        for i in 0 ..< dimension {
            let bit = (key.qjlBits[i >> 6] >> UInt64(i & 63)) & 1
            qjlDot += (bit == 1) ? qQjl[i] : -qQjl[i]
        }
        let qjlScale = Float(1.2533141373155001) / sqrt(Float(dimension))
        return key.norm * (mainDot + key.residualNorm * qjlScale * qjlDot)
    }

    /// Reconstructs an approximate dense vector in the original basis from a QJL `PackedVector`.
    public func dequantize(_ packed: PackedVector) -> [Float] {
        let cents = codebook.centroids
        let indices = Self.unpackCodes(packed.codes, count: dimension, bits: valueBits)
        var vec = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension { vec[i] = cents[Int(indices[i])] * packed.norm }
        Self.applyFWHT(&vec)
        for i in 0 ..< dimension { vec[i] *= signs[i] }
        return vec
    }

    private static func applyFWHT(_ data: inout [Float]) {
        let n = data.count
        let invSqrtN = 1.0 / sqrt(Float(n))
        data.withUnsafeMutableBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return }
            unsafe AemiKernels.whtBlockFloat(ptr, block: n, invSqrtBlock: invSqrtN)
        }
    }

    private static func rademacher(count: Int, seed: UInt64) -> [Float] {
        var state = seed
        var out = [Float](repeating: 1, count: count)
        for i in 0 ..< count {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= (z >> 31)
            out[i] = (z & 1) == 0 ? 1.0 : -1.0
        }
        return out
    }

    private static func packCodes(_ indices: [UInt8], bits: Int) -> [UInt8] {
        let totalBits = indices.count * bits
        var out = [UInt8](repeating: 0, count: (totalBits + 7) >> 3)
        var bitPos = 0
        for code in indices {
            for b in 0 ..< bits {
                if ((code >> b) & 1) != 0 { out[bitPos >> 3] |= UInt8(1 << (bitPos & 7)) }
                bitPos += 1
            }
        }
        return out
    }

    private static func unpackCodes(_ packed: [UInt8], count: Int, bits: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: count)
        var bitPos = 0
        for i in 0 ..< count {
            var v: UInt8 = 0
            for b in 0 ..< bits {
                if ((packed[bitPos >> 3] >> (bitPos & 7)) & 1) != 0 { v |= UInt8(1 << b) }
                bitPos += 1
            }
            out[i] = v
        }
        return out
    }
}
