import BasaltCore
import CBasaltAMX
import Foundation
import Testing

@testable import BasaltAMX

@Suite("AMX Extended Shaders (BF16 MATFP & GENLUT Q4)")
struct AMXExtendedShaderTests {
    @Test("Hardware probe separates M1 GENLUT from M2/M3 BF16 MATFP")
    func probeDetectsExtendedISA() {
        guard camx_available() else { return }
        // GENLUT (op 22) is verified on M1, M2 Pro, and M3; BF16 matfp (mode 1) is M2/M3+.
        #expect(camx_has_genlut())
        #expect(camx_has_bf16_and_genlut() == (camx_has_bf16() && camx_has_genlut()))
    }

    @Test("Native AMX BF16 x BF16 -> FP32 GEMM matches scalar FP32 oracle")
    func bf16GemmMatchesOracle() throws {
        guard camx_has_bf16() else { return }
        let m = 45
        let n = 70
        let k = 67
        var aBits = [UInt16](repeating: 0, count: m * k)
        var wBits = [UInt16](repeating: 0, count: n * k)
        for idx in 0 ..< aBits.count {
            let v = Float(((idx * 13) % 19) - 9) * 0.25
            aBits[idx] = UInt16(v.bitPattern >> 16)
        }
        for idx in 0 ..< wBits.count {
            let v = Float(((idx * 7) % 17) - 8) * 0.125
            wBits[idx] = UInt16(v.bitPattern >> 16)
        }

        let panels = try #require(PackedPanels(bf16Weights: wBits, columns: n, inner: k))
        let aCopy = aBits
        let got: [Float] = try AMXWorker.shared.run { (token) throws(EngineError) -> [Float] in
            var local = [Float](repeating: 0, count: m * n)
            try token.multiplyBF16(
                activations: aCopy, panels: panels,
                rows: Int32(m), columns: Int32(n), inner: Int32(k), into: &local
            )
            return local
        }

        var maxErr: Float = 0
        for row in 0 ..< m {
            for col in 0 ..< n {
                var acc: Float = 0
                for kk in 0 ..< k {
                    let av = Float(bitPattern: UInt32(aBits[row * k + kk]) << 16)
                    let wv = Float(bitPattern: UInt32(wBits[col * k + kk]) << 16)
                    acc += av * wv
                }
                maxErr = max(maxErr, abs(got[row * n + col] - acc))
            }
        }
        #expect(maxErr < 1e-3, "maxErr=\(maxErr)")
    }

    @Test("Fused AMX GENLUT13 + MATINT Q4 x INT8 -> INT32 GEMM is bit-exact against scalar oracle")
    func q4Int8GenlutGemmIsBitExact() throws {
        guard camx_has_genlut() else { return }
        let m = 37
        let n = 135
        let k = 72
        var a = [Int8](repeating: 0, count: m * k)
        for idx in 0 ..< a.count {
            a[idx] = Int8(((idx * 37 + 11) % 255) - 127)
        }
        var w4 = [UInt8](repeating: 0, count: n * (k / 2))
        for idx in 0 ..< w4.count {
            w4[idx] = UInt8((idx * 73 + 5) & 0xff)
        }
        let lut: [Int8] = [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7]

        let panels = try #require(PackedPanels(q4PackedWeights: Data(w4), columns: n, inner: k))
        let aCopy = a
        let got: [Int32] = try AMXWorker.shared.run { (token) throws(EngineError) -> [Int32] in
            var local = [Int32](repeating: 0, count: m * n)
            try token.multiplyQ4Int8(
                activations: aCopy, panels: panels, lut16: lut,
                rows: Int32(m), columns: Int32(n), inner: Int32(k), into: &local
            )
            return local
        }

        for row in 0 ..< m {
            for col in 0 ..< n {
                var acc: Int32 = 0
                for kk in 0 ..< k {
                    let byte = w4[col * (k / 2) + (kk / 2)]
                    let nibble = Int((kk & 1) != 0 ? (byte >> 4) : (byte & 0x0f))
                    acc += Int32(a[row * k + kk]) * Int32(lut[nibble])
                }
                #expect(got[row * n + col] == acc, "mismatch at (\(row),\(col))")
            }
        }
    }

    @Test("AMXBackend dispatches and executes BF16 x BF16 -> FP32 GEMM + bias through ComputeBackend")
    func backendBF16MatrixMultiply() throws {
        guard camx_has_bf16(),
            case .available(let backend) = AMXBackend.probe(calibration: .appleM1)
        else { return }
        let m = 20
        let n = 48
        let k = 64
        let aBits: [UInt16] = (0 ..< m * k)
            .map {
                UInt16(Float((($0 * 11) % 17) - 8).bitPattern >> 16)
            }
        let wBits: [UInt16] = (0 ..< n * k)
            .map {
                UInt16((Float((($0 * 7) % 13) - 6) * 0.25).bitPattern >> 16)
            }
        let biasVals: [Float] = (0 ..< n).map { Float($0 % 7 - 3) * 0.5 }
        let aData = aBits.withUnsafeBytes { raw in unsafe Data(raw) }
        let wData = wBits.withUnsafeBytes { raw in unsafe Data(raw) }
        let aView = try TensorView(
            descriptor: TensorDescriptor(
                name: "a", shape: TensorShape([k, m]), quantisation: .none(.bfloat16), dataOffset: 0),
            bytes: aData)
        let wView = try TensorView(
            descriptor: TensorDescriptor(
                name: "w", shape: TensorShape([k, n]), quantisation: .none(.bfloat16), dataOffset: 0),
            bytes: wData)
        var biasTensor = MutableTensor(dataType: .float32, shape: try TensorShape([n]))
        biasTensor.withMutableSpan(of: Float.self) { span in
            for i in 0 ..< n { span[i] = biasVals[i] }
        }
        let request = try MatrixMultiplyRequest(
            input: aView, weights: wView, bias: try biasTensor.view(named: "bias"))
        #expect(backend.estimatedCost(of: request.descriptor) != nil)
        var out = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &out)
        let got = try out.toFloat32Array()
        var maxErr: Float = 0
        for r in 0 ..< m {
            for c in 0 ..< n {
                var acc = biasVals[c]
                for kk in 0 ..< k {
                    let av = Float(bitPattern: UInt32(aBits[r * k + kk]) << 16)
                    let wv = Float(bitPattern: UInt32(wBits[c * k + kk]) << 16)
                    acc += av * wv
                }
                maxErr = max(maxErr, abs(got[r * n + c] - acc))
            }
        }
        #expect(maxErr < 1e-3, "backend BF16 maxErr=\(maxErr)")
    }
}
