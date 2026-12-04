import AemiKernels

import func Foundation.sqrt

/// **TurboQuant / PolarQuant + QJL** (Zandieh, Daliri, Hadian & Mirrokni, Google Research 2025):
/// Randomized Walsh-Hadamard preconditioning (`AemiKernels.fwhtFloat`) + optimal Gaussian Lloyd-Max
/// scalar quantization + **1-bit Quantized Johnson-Lindenstrauss (QJL)** residual sign correction for
/// **strictly unbiased inner-product estimation** `<q, k>` at 3–4 bits per key coordinate!
///
/// Why this beats uniform affine KIVI at 2–4 bits:
/// 1. Random signed Walsh-Hadamard transform (`H · D · x`, in $O(d \log d)$ using `AemiKernels.fwhtFloat`)
///    rotates outlier channels evenly across all coordinates, turning arbitrary KV distributions into
///    near-i.i.d. $\mathcal{N}(0, \|x\|_2^2 / d)$ without storing per-channel min/max metadata.
/// 2. Optimal 3-bit (7-level) or 2-bit (3-level) Lloyd-Max centroids minimize MSE on the rotated vector.
/// 3. The quantization residual $r = \tilde{x} - \hat{x}$ is compressed to **1 sign bit per coordinate**
///    with norm $\|r\|_2$ (QJL): $\mathbb{E}[\langle q, \hat{x}_{\text{qjl}} \rangle] = \langle q, x \rangle$
///    with zero bias, cutting attention logit distortion sharply compared to biased uniform rounding.
public struct TurboQuantCodec: Sendable {
    public let dimension: Int
    public let valueBits: Int
    /// Deterministic Rademacher diagonal signs (`+1` / `-1`) for the preconditioning transform `H · D`.
    public let signs: [Float]
    /// Deterministic second Rademacher diagonal for QJL residual projection `H · D_qjl`.
    public let qjlSigns: [Float]

    /// Optimal unit-normal Lloyd-Max centroids for 2-bit (4 levels) and 3-bit (8 levels) quantization.
    static let centroids2Bit: [Float] = [-1.5104176, -0.4527800, 0.4527800, 1.5104176]
    static let centroids3Bit: [Float] = [
        -2.1519927, -1.3439093, -0.7560053, -0.2450942,
        0.2450942, 0.7560053, 1.3439093, 2.1519927
    ]

    /// Packed representation of one rotated key/value vector (`valueBits` Lloyd-Max + 1-bit QJL residual).
    public struct PackedVector: Sendable, Equatable {
        /// Original L2 norm `||x||_2`.
        public let norm: Float
        /// Residual L2 norm `||r||_2` after Lloyd-Max quantization (for unbiased QJL inner-product correction).
        public let residualNorm: Float
        /// Packed Lloyd-Max centroid indices (`valueBits` bits per coordinate).
        public let codes: [UInt8]
        /// Packed 1-bit QJL signs of `H · D_qjl · r` (1 bit per coordinate: bit=1 means `+1`, bit=0 means `-1`).
        public let qjlBits: [UInt64]
    }

    public init(dimension: Int, valueBits: Int = 3, seed: UInt64 = 0x5455_5242_4F51_5541) throws(EngineError) {
        guard dimension >= 8, (dimension & (dimension - 1)) == 0 else {
            throw EngineError.invalidShape(dimensions: [dimension])
        }
        guard valueBits == 2 || valueBits == 3 else {
            throw EngineError.unsupportedQuantisation(
                "TurboQuant supports 2-bit or 3-bit (+1-bit QJL), not \(valueBits)")
        }
        self.dimension = dimension
        self.valueBits = valueBits
        self.signs = Self.rademacher(count: dimension, seed: seed)
        self.qjlSigns = Self.rademacher(count: dimension, seed: seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    /// Quantizes `vector` (`dimension` floats) into a `PackedVector` (`(valueBits + 1)` bits/dim + 2 floats).
    public func quantize(_ vector: [Float]) throws(EngineError) -> PackedVector {
        guard vector.count == dimension else {
            throw EngineError.shapeMismatch(expected: [dimension], actual: [vector.count])
        }
        let normSq: Float = vector.withUnsafeBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return 0 }
            return unsafe AemiKernels.l2NormSquaredFloat(ptr, count: dimension)
        }
        let norm = sqrt(normSq)
        let invNorm: Float = norm > 1e-12 ? (1.0 / norm) : 0
        // 1. Normalize and apply randomized Hadamard rotation `H · D · (x / ||x||)`.
        var rotated = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension { rotated[i] = vector[i] * invNorm * signs[i] }
        Self.applyFWHT(&rotated)

        // 2. Nearest Lloyd-Max centroid on coordinates scaled by `sqrt(d)` (so variance == 1).
        let sqrtD = sqrt(Float(dimension))
        let invSqrtD = 1.0 / sqrtD
        let table = valueBits == 3 ? Self.centroids3Bit : Self.centroids2Bit
        var indices = [UInt8](repeating: 0, count: dimension)
        var residual = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension {
            let scaled = rotated[i] * sqrtD
            let bestIdx = Self.nearestCentroid(scaled, in: table)
            indices[i] = UInt8(bestIdx)
            residual[i] = rotated[i] - table[bestIdx] * invSqrtD
        }

        // 3. 1-bit QJL compression of `residual`: `sign(H · D_qjl · residual)` + `||residual||_2`.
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

    /// Computes the unbiased inner product `<query, key>` directly in rotated space with QJL correction!
    public func innerProduct(query: [Float], key: PackedVector) throws(EngineError) -> Float {
        guard query.count == dimension else {
            throw EngineError.shapeMismatch(expected: [dimension], actual: [query.count])
        }
        var qRot = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension { qRot[i] = query[i] * signs[i] }
        Self.applyFWHT(&qRot)

        // 1. Main Lloyd-Max term: `norm * <qRot, xHat>`
        let invSqrtD = 1.0 / sqrt(Float(dimension))
        let table = valueBits == 3 ? Self.centroids3Bit : Self.centroids2Bit
        let indices = Self.unpackCodes(key.codes, count: dimension, bits: valueBits)
        var mainDot: Float = 0
        for i in 0 ..< dimension {
            mainDot += qRot[i] * table[Int(indices[i])] * invSqrtD
        }

        // 2. Unbiased 1-bit QJL residual term: `norm * residualNorm * sqrt(pi/2)/d * <H·D_qjl·qRot, sign(H·D_qjl·r)>`
        var qQjl = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension { qQjl[i] = qRot[i] * qjlSigns[i] }
        Self.applyFWHT(&qQjl)
        var qjlDot: Float = 0
        for i in 0 ..< dimension {
            let bit = (key.qjlBits[i >> 6] >> UInt64(i & 63)) & 1
            qjlDot += (bit == 1) ? qQjl[i] : -qQjl[i]
        }
        let qjlScale = Float(1.2533141373155001) / sqrt(Float(dimension))  // sqrt(pi / 2) / sqrt(d)
        return key.norm * (mainDot + key.residualNorm * qjlScale * qjlDot)
    }

    /// Reconstructs an approximate dense vector in the original basis (for value-cache aggregation).
    public func dequantize(_ packed: PackedVector) -> [Float] {
        let invSqrtD = 1.0 / sqrt(Float(dimension))
        let table = valueBits == 3 ? Self.centroids3Bit : Self.centroids2Bit
        let indices = Self.unpackCodes(packed.codes, count: dimension, bits: valueBits)
        var vec = [Float](repeating: 0, count: dimension)
        for i in 0 ..< dimension {
            vec[i] = table[Int(indices[i])] * invSqrtD * packed.norm
        }
        // Inverse of orthogonal `H · D` is `D · H` (since `H` is symmetric orthogonal!).
        Self.applyFWHT(&vec)
        for i in 0 ..< dimension { vec[i] *= signs[i] }
        return vec
    }

    /// In-place normalized Walsh-Hadamard transform via `AemiKernels.fwhtFloat` (SIMD NEON/AVX2!).
    private static func applyFWHT(_ data: inout [Float]) {
        let n = data.count
        data.withUnsafeMutableBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return }
            unsafe AemiKernels.fwhtFloat(ptr, count: n)
        }
        let invSqrtN = 1.0 / sqrt(Float(n))
        data.withUnsafeMutableBufferPointer { buf in
            guard let ptr = buf.baseAddress else { return }
            unsafe AemiKernels.scaleFloat(into: ptr, from: ptr, count: n, by: invSqrtN)
        }
    }

    private static func nearestCentroid(_ value: Float, in centroids: [Float]) -> Int {
        var best = 0
        var bestDist = abs(value - centroids[0])
        for i in 1 ..< centroids.count {
            let d = abs(value - centroids[i])
            if d < bestDist {
                bestDist = d
                best = i
            }
        }
        return best
    }

    private static func packCodes(_ indices: [UInt8], bits: Int) -> [UInt8] {
        let totalBits = indices.count * bits
        var out = [UInt8](repeating: 0, count: (totalBits + 7) >> 3)
        var bitPos = 0
        let mask = UInt8((1 << bits) - 1)
        for idx in indices {
            let v = idx & mask
            let byteIdx = bitPos >> 3
            let shift = bitPos & 7
            out[byteIdx] |= v << shift
            if shift + bits > 8 {
                out[byteIdx + 1] |= v >> (8 - shift)
            }
            bitPos += bits
        }
        return out
    }

    private static func unpackCodes(_ bytes: [UInt8], count: Int, bits: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: count)
        var bitPos = 0
        let mask = UInt8((1 << bits) - 1)
        for i in 0 ..< count {
            let byteIdx = bitPos >> 3
            let shift = bitPos & 7
            var v = bytes[byteIdx] >> shift
            if shift + bits > 8 {
                v |= bytes[byteIdx + 1] << (8 - shift)
            }
            out[i] = v & mask
            bitPos += bits
        }
        return out
    }

    private static func rademacher(count: Int, seed: UInt64) -> [Float] {
        var state = seed
        var out = [Float](repeating: 1, count: count)
        for i in 0 ..< count {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            z ^= z >> 31
            out[i] = (z & 1) == 0 ? 1.0 : -1.0
        }
        return out
    }
}
