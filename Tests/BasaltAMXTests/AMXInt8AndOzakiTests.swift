import BasaltBackends
import BasaltCore
import CBasaltAMX
import Foundation
import Testing

@testable import BasaltAMX

/// Differential verification of:
/// 1. Hardware-verified `int8 × int8 -> int32` AMX `matint` (`0x8004280004000000`, `16 × 64` tile),
/// 2. Combinatorial RNS scheme solver + Barrett reduction + Garner CRT (`OzakiRNSScheme`,
///    Mazumder, Calotoiu & Hoefler, arXiv:2609.37693),
/// 3. `OzakiAMXBackend` exact-accumulation GEMM across catastrophic cancellation & ill-conditioned
///    dot products where standard FP16 / naive FP32 accumulation loses significant digits.
@Suite("AMX INT8 and Ozaki-II RNS Backend")
struct AMXInt8AndOzakiTests {
    @Test(arguments: [(16, 64, 8), (32, 128, 64), (17, 67, 53), (73, 195, 1024)])
    func `AMX int8 matint microkernel is bit-exact against 64-bit integer reference`(
        shape: (rows: Int, columns: Int, inner: Int)
    ) throws {
        guard camx_available() else { return }
        let (m, n, k) = shape
        var a = [Int8](repeating: 0, count: m * k)
        var w = [Int8](repeating: 0, count: n * k)
        for i in 0 ..< a.count { a[i] = Int8(truncatingIfNeeded: (i &* 37 &+ 13) ^ 0xA5) }
        for i in 0 ..< w.count { w[i] = Int8(truncatingIfNeeded: (i &* 53 &+ 29) ^ 0x5A) }
        // Inject boundary extremes `-128` and `+127` explicitly!
        a[0] = -128
        w[0] = -128
        a[a.count - 1] = 127
        w[w.count - 1] = -128

        var got = [Int32](repeating: 0, count: m * n)
        let rc = a.withUnsafeBufferPointer { ap in
            w.withUnsafeBufferPointer { wp in
                got.withUnsafeMutableBufferPointer { cp in
                    guard let pa = ap.baseAddress, let pw = wp.baseAddress,
                        let pc = cp.baseAddress
                    else { return Int32(-1) }
                    return unsafe amx_gemm_int8_bt(
                        pa, pw, pc, Int32(m), Int32(n), Int32(k), Int32(k), Int32(k), Int32(n))
                }
            }
        }
        #expect(rc == 0)

        for r in 0 ..< m {
            for c in 0 ..< n {
                var ref: Int64 = 0
                for s in 0 ..< k {
                    ref += Int64(a[r * k + s]) * Int64(w[c * k + s])
                }
                #expect(
                    Int64(got[r * n + c]) == ref,
                    "AMX int8 mismatch at [\(r),\(c)]: got \(got[r * n + c]) want \(ref)")
            }
        }
    }

    @Test
    func `AMXBackend executes int8 x int8 GEMM through PackedWeightCache`() throws {
        guard case .available(let backend) = AMXBackend.probe(calibration: .unmeasured) else {
            return
        }
        let m = 19
        let n = 70
        let k = 45
        let aBytes = (0 ..< (m * k)).map { UInt8(bitPattern: Int8(($0 % 200) - 100)) }
        let wBytes = (0 ..< (n * k)).map { UInt8(bitPattern: Int8((($0 * 7) % 200) - 100)) }
        let aView = try TensorView(
            descriptor: TensorDescriptor(
                name: "a", shape: TensorShape([k, m]), quantisation: .none(.int8), dataOffset: 0),
            bytes: Data(aBytes))
        let wView = try TensorView(
            descriptor: TensorDescriptor(
                name: "w", shape: TensorShape([k, n]), quantisation: .none(.int8), dataOffset: 0),
            bytes: Data(wBytes))
        let req = try MatrixMultiplyRequest(input: aView, weights: wView)
        var out = MutableTensor(dataType: .float32, shape: try TensorShape([n, m]))
        try backend.matrixMultiply(req, into: &out)
        let produced = try out.toFloat32Array()

        for r in 0 ..< m {
            for c in 0 ..< n {
                var sum: Int32 = 0
                for s in 0 ..< k {
                    let av = Int32(Int8(bitPattern: aBytes[r * k + s]))
                    let wv = Int32(Int8(bitPattern: wBytes[c * k + s]))
                    sum += av * wv
                }
                #expect(produced[r * n + c] == Float(sum))
            }
        }
    }

    @Test
    func `combinatorial RNS solver chooses minimum pairwise-coprime moduli and exact Garner CRT`() {
        let s32 = OzakiRNSScheme.solve(targetBits: 28, inner: 4096)
        #expect(s32.moduli.count == 4)
        #expect(s32.moduli == [256, 255, 253, 251])
        #expect(s32.dynamicRangeBits > 31.9)

        let s64 = OzakiRNSScheme.solve(targetBits: 53, inner: 4096)
        #expect(s64.moduli.count == 7)
        #expect(s64.dynamicRangeBits > 54.0)
        for i in 0 ..< s64.moduli.count {
            for j in (i + 1) ..< s64.moduli.count {
                #expect(OzakiRNSScheme.gcd(s64.moduli[i], s64.moduli[j]) == 1)
            }
        }

        // Round-trip large positive and negative 52-bit signed integers directly through Barrett + Garner!
        let testValues: [Int64] = [
            0, 1, -1, 127, -128, 255, -256, 123_456_789, -987_654_321,
            (Int64(1) << 40) - 1, -((Int64(1) << 40) - 1),
            (Int64(1) << 41) + 255 * 1_000_000_000,
            (Int64(1) << 53) - 255, -((Int64(1) << 53) - 255),
            (Int64(1) << 50) - 1337, -((Int64(1) << 50) - 4242)
        ]
        for x in testValues {
            let res = (0 ..< s64.moduli.count)
                .map { mIdx -> Int32 in
                    let r = Int32(s64.centeredResidue(x, modulusIndex: mIdx))
                    return r + Int32(mIdx * 17 * s64.moduli[mIdx])
                }
            let got = s64.reconstructExact(res)
            #expect(got == Int128(x), "CRT round-trip failed for \(x): got \(got)")
        }
        // Also assert exact Barrett reduction where `⌊2^64 / m⌋` underestimates the quotient by 1 (`v` is an exact high multiple of `m`, where raw `r == m` must wrap to `0`, NOT `-128` overflow in `Int8(r)`)!
        for mIdx in 0 ..< s64.moduli.count {
            let m = Int64(s64.moduli[mIdx])
            guard m != 256 && m != 128 else { continue }
            let exactMultiple = (Int64.max / m) * m
            let got = Int64(s64.centeredResidue(exactMultiple, modulusIndex: mIdx))
            #expect(got == 0, "Barrett exact-multiple mismatch for m=\(m): got \(got)")
        }
    }

    @Test
    func `OzakiAMXBackend preserves exact cancellation that destroys FP16 and matches FP64 reference`()
        throws
    {
        guard case .available = OzakiAMXBackend.probe(calibration: .unmeasured) else { return }
        let ozaki = OzakiAMXBackend(tier: .fp64Exact)

        // Construct a 4 × 8 × 64 matrix product with catastrophic cancellation:
        // Columns 0..31 cancel `+16384.0` against `-16384.0`, leaving small signal `0.125 * (s + 1)` in columns 32..63!
        // In FP16-accumulate or naive narrow-mantissa GEMM, `16384 + 0.125 = 16384` wipes out the signal completely!
        let m = 4
        let n = 8
        let k = 64
        var a = [Float](repeating: 0, count: m * k)
        var w = [Float](repeating: 0, count: n * k)
        for r in 0 ..< m {
            for s in 0 ..< 16 {
                a[r * k + s] = 256.0 * Float(r + 1)
                a[r * k + 16 + s] = 256.0 * Float(r + 1)
            }
            for s in 32 ..< k {
                a[r * k + s] = 0.25 * Float((s - 31) * (r + 1))
            }
        }
        for c in 0 ..< n {
            for s in 0 ..< 16 {
                w[c * k + s] = 64.0 * Float(c + 1)
                w[c * k + 16 + s] = -64.0 * Float(c + 1)
            }
            for s in 32 ..< k {
                w[c * k + s] = (s % 2 == 0 ? 0.5 : -0.25) * Float(c + 1)
            }
        }

        var aTensor = MutableTensor(dataType: .float32, shape: try TensorShape([k, m]))
        var wTensor = MutableTensor(dataType: .float32, shape: try TensorShape([k, n]))
        aTensor.withMutableSpan(of: Float.self) { dst in for i in 0 ..< a.count { dst[i] = a[i] } }
        wTensor.withMutableSpan(of: Float.self) { dst in for i in 0 ..< w.count { dst[i] = w[i] } }

        let req = try MatrixMultiplyRequest(
            input: try aTensor.view(named: "a"), weights: try wTensor.view(named: "w"))
        var out = MutableTensor(dataType: .float32, shape: try TensorShape([n, m]))
        try ozaki.matrixMultiply(req, into: &out)
        let got = try out.toFloat32Array()

        for r in 0 ..< m {
            for c in 0 ..< n {
                var exact = 0.0
                for s in 0 ..< k {
                    exact += Double(a[r * k + s]) * Double(w[c * k + s])
                }
                let relErr = abs(Double(got[r * n + c]) - exact) / Swift.max(abs(exact), 1e-9)
                #expect(
                    relErr < 1e-6,
                    "Ozaki-II cancellation cell [\(r),\(c)]: got \(got[r * n + c]) want \(exact) (relErr=\(relErr))")
            }
        }
    }

    @Test(.enabled(if: ProcessInfo.processInfo.environment["BASALT_MEASURE"] == "1"))
    func `interleaved A-B throughput race of AMX INT8 vs AMX FP16 and Ozaki-II tiers`() throws {
        guard camx_available() else { return }
        let m = 512
        let n = 2048
        let k = 2048
        let ops = 2.0 * Double(m) * Double(n) * Double(k)
        let a16 = [Float16](repeating: 1, count: m * k)
        let w16 = [Float16](repeating: 1, count: n * k)
        var c32 = [Float](repeating: 0, count: m * n)
        guard
            let wp16 = unsafe aligned_alloc(
                128, (amx_packed_operand_bytes(Int32(n), Int32(k)) + 127) & ~127),
            let wp8 = unsafe aligned_alloc(
                128, (amx_packed_int8_b_bytes(Int32(n), Int32(k)) + 127) & ~127)
        else { return }
        defer {
            unsafe free(wp16)
            unsafe free(wp8)
        }
        a16.withUnsafeBufferPointer { _ in }
        w16.withUnsafeBufferPointer { buf in
            guard let src = buf.baseAddress else { return }
            unsafe amx_pack_bt(src, wp16, Int32(n), Int32(k), Int32(k))
        }

        let a8 = [Int8](repeating: 1, count: m * k)
        let w8 = [Int8](repeating: 1, count: n * k)
        var ci32 = [Int32](repeating: 0, count: m * n)
        w8.withUnsafeBufferPointer { buf in
            guard let src = buf.baseAddress else { return }
            unsafe amx_pack_int8_bt(src, wp8, Int32(n), Int32(k), Int32(k))
        }

        var t16: [Double] = []
        var t8: [Double] = []
        for r in 0 ..< 12 {
            let s0 = ContinuousClock.now
            _ = a16.withUnsafeBufferPointer { ap -> Int32 in
                c32.withUnsafeMutableBufferPointer { cp -> Int32 in
                    guard let a = ap.baseAddress, let c = cp.baseAddress else { return -1 }
                    return unsafe amx_gemm_fp16_packed_bt(
                        a, wp16, c, Int32(m), Int32(n), Int32(k), Int32(k), Int32(n))
                }
            }
            let d16 = ContinuousClock.now - s0
            let s1 = ContinuousClock.now
            _ = a8.withUnsafeBufferPointer { ap -> Int32 in
                ci32.withUnsafeMutableBufferPointer { cp -> Int32 in
                    guard let a = ap.baseAddress, let c = cp.baseAddress else { return -1 }
                    return unsafe amx_gemm_int8_packed_bt(
                        a, wp8, c, Int32(m), Int32(n), Int32(k), Int32(k), Int32(n))
                }
            }
            let d8 = ContinuousClock.now - s1
            if r >= 2 {
                t16.append(Double(d16.components.seconds) * 1e3 + Double(d16.components.attoseconds) * 1e-15)
                t8.append(Double(d8.components.seconds) * 1e3 + Double(d8.components.attoseconds) * 1e-15)
            }
        }
        t16.sort()
        t8.sort()
        let med16 = t16[t16.count / 2]
        let med8 = t8[t8.count / 2]
        let gops16 = Int((ops / (med16 * 1e-3)) / 1e9)
        let gops8 = Int((ops / (med8 * 1e-3)) / 1e9)
        print(
            "AMX_AB[512x2048x2048]: fp16->fp32=\((med16*100).rounded()/100) ms (\(gops16) GFLOP/s), int8->int32=\((med8*100).rounded()/100) ms (\(gops8) GIOP/s)"
        )
    }
}
