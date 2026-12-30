import Foundation

/// Combinatorial Residue Number System (RNS) scheme solver and Garner/CRT coefficients for
/// Ozaki-II floating-point GEMM emulation over exact `int8 × int8 -> int32` hardware
/// (Mazumder, Calotoiu & Hoefler, *Accelerating Ozaki-II GEMM Emulation via Combinatorial
/// Optimization*, arXiv:2609.37693, 2026).
///
/// Given a target dynamic range `targetBits` (e.g., 24 bits for exact IEEE-754 FP32 mantissa
/// accumulation, 36 bits for extended FP32, or 53 bits for IEEE-754 FP64), `solve(targetBits:inner:)`
/// searches subsets of pairwise-coprime odd moduli `m_i <= 256` (+ optional power-of-two modulus
/// `m_0 = 2^b <= 256`) whose centered residues `[-⌊m_i/2⌋, ⌊m_i/2⌋]` fit strictly in `Int8`
/// (`[-128, 127]`) and whose worst-case inner product `inner * ⌊m_i/2⌋^2` never overflows signed
/// `Int32` (`2^31 - 1`), minimizing modulus count `N` first and maximizing dynamic range `log2(M)`
/// second (`§4.1`, Eq. 6–10).
public struct OzakiRNSScheme: Sendable, Equatable {
    /// Pairwise-coprime moduli `m_0, ..., m_{N-1}` (`3 <= m_i <= 256`).
    public let moduli: [Int]
    /// Precomputed 64-bit Barrett multipliers `⌊2^48 / m_i⌋` for division-free modular reduction (`§4.3.2`).
    public let barrettMultipliers: [UInt64]
    /// Garner mixed-radix inverse table `inv[i][j] = m_i^{-1} mod m_j` for `0 <= i < j < N`,
    /// enabling arbitrary-N exact CRT reconstruction without 128-bit overflow even at `targetBits = 53`!
    public let garnerInverses: [[Int]]
    /// Dynamic range `log2(∏ m_i)` in bits.
    public let dynamicRangeBits: Double

    /// Candidate prime-power & odd coprime moduli `<= 256` sorted descending to pack maximum bits per pass.
    private static let oddCandidates: [Int] = [
        255, 253, 251, 249, 247, 245, 243, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193, 191,
        181, 179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127
    ]

    public static func gcd(_ a: Int, _ b: Int) -> Int {
        var x = abs(a)
        var y = abs(b)
        while y != 0 { (x, y) = (y, x % y) }
        return x
    }

    public static func modInverse(_ a: Int, modulus m: Int) -> Int {
        var t = 0
        var newT = 1
        var r = m
        var newR = ((a % m) + m) % m
        while newR != 0 {
            let q = r / newR
            (t, newT) = (newT, t - q * newT)
            (r, newR) = (newR, r - q * newR)
        }
        return t < 0 ? t + m : t
    }

    public init(moduli: [Int]) {
        self.moduli = moduli
        // 64-bit Barrett multiplier `⌊2^64 / m_i⌋`: exact quotient up to `-1` for all `|x| <= Int64.max`!
        self.barrettMultipliers = moduli.map { m in
            let q = UInt64.max / UInt64(m)
            let rem = UInt64.max % UInt64(m)
            return rem + 1 == UInt64(m) ? q + 1 : q
        }
        var inv = Array(repeating: Array(repeating: 0, count: moduli.count), count: moduli.count)
        for i in 0 ..< moduli.count {
            for j in (i + 1) ..< moduli.count {
                inv[i][j] = Self.modInverse(moduli[i], modulus: moduli[j])
            }
        }
        self.garnerInverses = inv
        self.dynamicRangeBits = moduli.reduce(0.0) { $0 + log2(Double($1)) }
    }

    /// Combinatorial solver (`§4.1`): finds the minimum-`N`, maximum-range pairwise-coprime tuple
    /// satisfying `inner * halfMax^2 <= Int32.max` and `∑ log2(m_i) >= Double(targetBits) + 1.0`
    /// (including 1 sign bit for centered reconstruction `[-M/2, M/2)`).
    public static func solve(targetBits: Int, inner: Int = 4096) -> OzakiRNSScheme {
        let safeK = Swift.max(inner, 1)
        let root = Double(Int32.max / Int32(Swift.min(safeK, 131_072))).squareRoot()
        let maxHalf = root.isFinite ? Swift.min(127, Int(Swift.max(0.0, Swift.min(127.0, root)))) : 0
        // Highest admissible power-of-two modulus `2^b <= 2 * maxHalf` (`256` -> centered `[-128, 127]`!).
        // Note: `m = 256` uses `[-128, 127]` (`128^2 * K <= 2^31 - 1` holds up to `K = 131,071`!).
        let allow256 = Int64(safeK) * 128 * 128 <= Int64(Int32.max)
        let pow2Candidates = allow256 ? [256, 128, 0] : (maxHalf >= 64 ? [128, 0] : [0])
        let validOdds = oddCandidates.filter { ($0 / 2) <= maxHalf }
        let neededBits = Double(targetBits) + 1.0

        for count in 2 ... 9 {
            var bestModuli: [Int]?
            var bestBits = -1.0

            for p2 in pow2Candidates {
                let needOdds = p2 > 0 ? count - 1 : count
                guard needOdds >= 0, needOdds <= validOdds.count else { continue }
                var chosen: [Int] = p2 > 0 ? [p2] : []
                let initialBits = p2 > 0 ? log2(Double(p2)) : 0.0

                func search(startIdx: Int, currentBits: Double) {
                    let rem = (p2 > 0 ? count : count) - chosen.count
                    if rem == 0 {
                        if currentBits >= neededBits && currentBits > bestBits {
                            bestBits = currentBits
                            bestModuli = chosen
                        }
                        return
                    }
                    guard startIdx + rem <= validOdds.count else { return }
                    // Upper-bound prune using largest remaining candidates:
                    var upper = currentBits
                    for k in 0 ..< rem { upper += log2(Double(validOdds[startIdx + k])) }
                    if upper < neededBits || upper <= bestBits { return }

                    for idx in startIdx ..< validOdds.count {
                        let cand = validOdds[idx]
                        if chosen.allSatisfy({ gcd($0, cand) == 1 }) {
                            chosen.append(cand)
                            search(startIdx: idx + 1, currentBits: currentBits + log2(Double(cand)))
                            chosen.removeLast()
                        }
                    }
                }
                search(startIdx: 0, currentBits: initialBits)
            }
            if let bestModuli { return OzakiRNSScheme(moduli: bestModuli) }
        }
        return OzakiRNSScheme(moduli: [256, 255, 253, 251, 247, 241, 239])
    }

    /// Division-free centered residue of signed 64-bit integer `x` modulo `moduli[index]` in `[-⌊m/2⌋, ⌊m/2⌋]`
    /// (for `m = 256`, `[-128, 127]` via bitmask; for odd `m`, 64-bit Barrett reduction).
    public func centeredResidue(_ x: Int64, modulusIndex index: Int) -> Int8 {
        let m = moduli[index]
        if m == 256 {
            return Int8(truncatingIfNeeded: x)
        }
        if m == 128 {
            let r = Int(x & 127)
            return Int8(r >= 64 ? r - 128 : r)
        }
        let m64 = Int64(m)
        let mag = UInt64(x.magnitude)
        let mu = barrettMultipliers[index]
        let q = mag.multipliedFullWidth(by: mu).high
        var r = Int64(mag &- q &* UInt64(m))
        if r >= m64 { r -= m64 }
        if x < 0 && r != 0 { r = m64 - r }
        let half = m64 >> 1
        if r > half { r -= m64 }
        return Int8(r)
    }

    /// Reconstructs the unique signed integer `Z ∈ [-M/2, M/2)` from modular dot-product accumulators
    /// `residues` via Garner's mixed-radix algorithm in exact 128-bit integer arithmetic (`Int128`),
    /// preserving all 55+ bits without IEEE-754 `Double` mantissa truncation!
    @inline(__always)
    public func reconstructExact(_ residues: [Int32], baseOffset: Int = 0, stride: Int = 1) -> Int128 {
        let n = moduli.count
        var d0 = 0
        var d1 = 0
        var d2 = 0
        var d3 = 0
        var d4 = 0
        var d5 = 0
        var d6 = 0
        var d7 = 0
        var d8 = 0
        @inline(__always) func getD(_ idx: Int) -> Int {
            switch idx {
                case 0: d0
                case 1: d1
                case 2: d2
                case 3: d3
                case 4: d4
                case 5: d5
                case 6: d6
                case 7: d7
                default: d8
            }
        }
        @inline(__always) func setD(_ idx: Int, _ val: Int) {
            switch idx {
                case 0: d0 = val
                case 1: d1 = val
                case 2: d2 = val
                case 3: d3 = val
                case 4: d4 = val
                case 5: d5 = val
                case 6: d6 = val
                case 7: d7 = val
                default: d8 = val
            }
        }
        for i in 0 ..< n {
            let mi = moduli[i]
            var v = Int(residues[baseOffset + i * stride]) % mi
            if v < 0 { v += mi }
            for j in 0 ..< i {
                var diff = (v - getD(j)) % mi
                if diff < 0 { diff += mi }
                v = (diff * garnerInverses[j][i]) % mi
            }
            setD(i, v)
        }
        var total: Int128 = 0
        var prod: Int128 = 1
        for i in 0 ..< n {
            total += Int128(getD(i)) * prod
            prod *= Int128(moduli[i])
        }
        if total >= (prod >> 1) { total -= prod }
        return total
    }

    @inline(__always)
    public func reconstruct(_ residues: [Int32], baseOffset: Int = 0, stride: Int = 1) -> Double {
        Double(reconstructExact(residues, baseOffset: baseOffset, stride: stride))
    }
}
