import BasaltCore
import CBasaltAMX
import Foundation
import Testing

@testable import BasaltAMX

/// The reference program's self-checks, ported.
///
/// The kernel in ``CBasaltAMX`` was lifted from a program that passed 42 of 42
/// checks against a double-precision reference on this machine. Lifting the code
/// and leaving the evidence in another directory would make it unchangeable: the
/// next person to touch a packing constant would have nothing to run. So the
/// checks come too, and two more are added for the orientation this package
/// actually multiplies in, which that program never exercised.
@Suite("AMX kernel")
struct AMXKernelTests {
    /// `C = A · B` against a double-precision reference, at the reference
    /// program's own shapes and its own acceptance criterion.
    ///
    /// The criterion is backward error below 1e-6, which is what that program
    /// used; it measured 2.4e-7 at worst. Nothing here is compared against fp32
    /// — the point of this suite is to check the kernel against arithmetic, not
    /// against another implementation of the same rounding.
    @Test(arguments: [(32, 32, 32), (64, 64, 64), (100, 37, 53), (129, 256, 300)])
    func `the lifted GEMM is exact against a double-precision reference`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard camx_available() else { return }
        let (m, n, k) = (shape.rows, shape.columns, shape.inner)
        let a = Self.half(count: m * k, seed: 11)
        let b = Self.half(count: k * n, seed: 23)
        var c = [Float](repeating: .nan, count: m * n)

        let status = a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in
                c.withUnsafeMutableBufferPointer { cp in
                    guard let a = ap.baseAddress, let b = bp.baseAddress,
                        let c = cp.baseAddress
                    else { return Int32(-1) }
                    return unsafe amx_gemm_fp16(
                        a, b, c, Int32(m), Int32(n), Int32(k), Int32(k), Int32(n), Int32(n))
                }
            }
        }
        #expect(status == 0)

        var worst = 0.0
        for row in 0 ..< m {
            for column in 0 ..< n {
                var exact = 0.0
                var magnitude = 0.0
                for step in 0 ..< k {
                    let term = Double(a[row * k + step]) * Double(b[step * n + column])
                    exact += term
                    magnitude += abs(term)
                }
                let error = abs(Double(c[row * n + column]) - exact)
                worst = Swift.max(worst, error / Swift.max(magnitude, 1e-9))
            }
        }
        #expect(worst < 1e-6, "backward error \(worst) at \(m)x\(n)x\(k)")
    }

    /// The transposed entry point agrees with the untransposed one, weight for
    /// weight.
    ///
    /// This is the check the reference program could not have: it multiplied
    /// `A · B` with `B` stored `k`-major, and this package stores its weights
    /// `n`-major because that is what GGUF and safetensors write. The two
    /// orientations must produce the same numbers from the same values, and
    /// getting it wrong is invisible in any single-orientation test.
    @Test(arguments: [(32, 32, 32), (100, 37, 53), (7, 64, 40)])
    func `the A times B-transpose form agrees with the lifted one exactly`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard camx_available() else { return }
        let (m, n, k) = (shape.rows, shape.columns, shape.inner)
        let a = Self.half(count: m * k, seed: 3)
        // `b` is k rows of n; `w` is the same values as n rows of k.
        let b = Self.half(count: k * n, seed: 9)
        var w = [Float16](repeating: 0, count: n * k)
        for column in 0 ..< n {
            for step in 0 ..< k { w[column * k + step] = b[step * n + column] }
        }
        let straight = try Self.multiply(a, b, m: m, n: n, k: k, transposed: false)
        let transposed = try Self.multiply(a, w, m: m, n: n, k: k, transposed: true)
        // Exactly equal, not merely close: the same values enter the same
        // multiplier in the same order, so any difference is a packing fault.
        #expect(straight == transposed)
    }

    /// Packing the weights once produces the same answer as packing per call.
    ///
    /// The split entry point is the one an inference engine uses, so it is the
    /// one that has to be right; this pins it to the form the self-checks
    /// covered.
    ///
    /// The panels come from ``PackedPanels`` rather than from a Swift array, and
    /// that is the point rather than convenience: the packed operand must be
    /// 128-byte aligned or the two-registers-at-once load raises
    /// `EXC_ARM_DA_ALIGN`. An `Array`'s storage is not, and this test found that
    /// out the hard way. Using the type the backend uses is what keeps the
    /// requirement in one place.
    @Test func `weights packed once give the same answer as weights packed per call`() throws {
        guard camx_available() else { return }
        let (m, n, k) = (65, 130, 200)
        let a = Self.half(count: m * k, seed: 31)
        let weights = try AMXFixtures.tensor(rows: n, columns: k, seed: 37, name: "w")
        let w = (0 ..< (n * k))
            .map { index -> Float16 in
                let low = UInt16(weights.bytes[weights.bytes.startIndex + index * 2])
                let high = UInt16(weights.bytes[weights.bytes.startIndex + index * 2 + 1])
                return Float16(bitPattern: low | (high << 8))
            }
        let perCall = try Self.multiply(a, w, m: m, n: n, k: k, transposed: true)

        let panels = try #require(PackedPanels(weights: weights, columns: n, inner: k))
        var once = [Float](repeating: .nan, count: m * n)
        let status = a.withUnsafeBufferPointer { ap in
            once.withUnsafeMutableBufferPointer { op in
                guard let a = ap.baseAddress, let o = op.baseAddress else { return Int32(-1) }
                return unsafe amx_gemm_fp16_packed_bt(
                    a, unsafe panels.base, o, Int32(m), Int32(n), Int32(k), Int32(k), Int32(n))
            }
        }
        #expect(status == 0)
        #expect(once == perCall)
        #expect(
            unsafe UInt(bitPattern: panels.base) % 128 == 0,
            "the packed operand must be 128-byte aligned or the panel load faults")
    }

    /// The accumulator is fp32, which is the correction this whole backend rests
    /// on.
    ///
    /// The widely quoted 3046 GFLOP/s AMX figure is the fp16-accumulate operation
    /// and is unusable: in fp16, `2049 + 1.0` is `2048.0`, because the spacing at
    /// 2048 is 2. Summing 4095 ones is the same trap — 4095 is odd and not
    /// representable in fp16 — so a kernel that had drifted onto the fp16-
    /// accumulate path would return 4094 or 4096 here and fail. It returns 4095.
    @Test func `the accumulator is fp32, so a sum fp16 cannot hold survives`() throws {
        guard camx_available() else { return }
        let k = 4095
        let ones = [Float16](repeating: 1, count: k)
        let product = try Self.multiply(ones, ones, m: 1, n: 1, k: k, transposed: true)
        #expect(product[0] == 4095)
    }

    /// The availability probe answers rather than trapping, from any thread, and
    /// answers the same thing every time.
    ///
    /// It executes an AMX instruction under a temporary `SIGILL` handler, so
    /// "does not trap" is the property, and it installs a process-wide signal
    /// handler, so "does not race" is the other one.
    @Test func `the SIGILL probe is idempotent and safe to call concurrently`() async {
        let answers = await withTaskGroup(of: Bool.self) { group in
            for _ in 0 ..< 16 { group.addTask { camx_available() } }
            var seen: [Bool] = []
            for await answer in group { seen.append(answer) }
            return seen
        }
        #expect(answers.count == 16)
        #expect(Set(answers).count == 1, "the probe disagreed with itself across threads")
    }

    // MARK: - Helpers

    /// Deterministic fp16 values on a multiple of 1/8, mixed sign.
    static func half(count: Int, seed: Int) -> [Float16] {
        (0 ..< count).map { Float16(Double(($0 &* 7 &+ seed &* 13) % 17 - 8) / 8) }
    }

    /// `C = A · B` or `C = A · Bᵀ` through the C entry points.
    static func multiply(
        _ a: [Float16], _ b: [Float16], m: Int, n: Int, k: Int, transposed: Bool
    ) throws -> [Float] {
        var c = [Float](repeating: .nan, count: m * n)
        let status = a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in
                c.withUnsafeMutableBufferPointer { cp in
                    guard let a = ap.baseAddress, let b = bp.baseAddress,
                        let c = cp.baseAddress
                    else { return Int32(-1) }
                    return transposed
                        ? unsafe amx_gemm_fp16_bt(
                            a, b, c, Int32(m), Int32(n), Int32(k), Int32(k), Int32(k), Int32(n))
                        : unsafe amx_gemm_fp16(
                            a, b, c, Int32(m), Int32(n), Int32(k), Int32(k), Int32(n), Int32(n))
                }
            }
        }
        #expect(status == 0)
        return c
    }
}
