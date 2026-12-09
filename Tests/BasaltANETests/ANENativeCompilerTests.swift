import BasaltCore
import CBasaltANE
import Foundation
import Testing

@testable import BasaltANE

@Suite("ANE Native NEON HWX Compiler")
struct ANENativeCompilerTests {
    @Test("Host architecture probe returns h14g or h15g on Apple M2/M3")
    func hostArchProbe() throws {
        guard basalt_ane_probe() == 0 else { return }
        let arch = ANEArchitecture.host()
        #expect(arch == .h14g || arch == .h15g)
    }

    @Test("NEON compiler emits valid Mach-O HWX headers for both h14g and h15g offline")
    func emitsValidHeadersForBothArchs() throws {
        let cin = 256
        let cout = 256
        let seq = 64
        let fp16Weights = Data(repeating: 0x3c, count: cin * cout * 2)
        let int8Weights = Data(repeating: 3, count: cin * cout)
        let int4Weights = Data(repeating: 0x35, count: (cin * cout) / 2)
        let scales = [UInt16](repeating: 0x2c00, count: cout)

        for arch in [ANEArchitecture.h14g, .h15g] {
            let expectedSubtype: UInt32 = (arch == .h14g) ? 5 : 6
            let expectedTextLen: UInt64 = (arch == .h14g) ? 408 : 444

            for (fmt, w, sc): (ANENativeWeightFormat, Data, [UInt16]?) in [
                (.fp16, fp16Weights, nil),
                (.int8, int8Weights, scales),
                (.int4, int4Weights, scales)
            ] {
                for act in [ANEFusedActivation.none, .relu, .sigmoid, .tanh, .silu] {
                    let hwx = try ANENativeCompiler.compileDense(
                        architecture: arch,
                        cin: cin, cout: cout, sequence: seq,
                        weightFormat: fmt, activation: act,
                        weights: w, scalesFP16: sc
                    )
                    #expect(hwx.count >= 0xc000)
                    let magic = readU32(hwx, at: 0x00)
                    let subtype = readU32(hwx, at: 0x08)
                    let textLen = readU64(hwx, at: 0x208)
                    #expect(magic == 0xBEEF_FACE)
                    #expect(subtype == expectedSubtype)
                    #expect(textLen == expectedTextLen)
                }
            }
        }
    }

    @Test("Live ANE execution of NEON-compiled FP16, INT8, INT4, and INT4+SiLU matches FP32 oracle")
    func liveHardwareVerification() throws {
        guard ANEArchitecture.host() != nil else { return }

        try verifyLiveDense(cin: 256, cout: 256, seq: 64, format: .fp16, activation: .none)
        try verifyLiveDense(cin: 256, cout: 256, seq: 64, format: .int8, activation: .none)
        try verifyLiveDense(cin: 512, cout: 512, seq: 128, format: .int4, activation: .none)
        try verifyLiveDense(cin: 256, cout: 256, seq: 64, format: .int4, activation: .relu)
        try verifyLiveDense(cin: 256, cout: 256, seq: 64, format: .int4, activation: .silu)
        try verifyLiveDense(cin: 256, cout: 256, seq: 64, format: .fp16, activation: .geluTanh)
        try verifyLiveDense(cin: 256, cout: 256, seq: 64, format: .int4, activation: .gelu)
        let mishLUT = ANENativeCompiler.buildLUT128 { x in x * tanh(log1p(exp(x))) }
        try verifyLiveDense(
            cin: 256, cout: 256, seq: 64, format: .fp16, activation: .customLUT, customLUT128: mishLUT)
    }

    @Test("ANEGraphBackend automatically uses native NEON HWX fast path on supported hosts")
    func graphBackendUsesNativeFastPath() async throws {
        guard ANEHWXCache.isSupportedOnHost else { return }
        guard case .available(let rawBackend) = ANEGraphBackend.probe(calibration: .unmeasured),
            let backend = rawBackend as? ANEGraphBackend
        else {
            return
        }
        let cin = 256
        let cout = 256
        let seq = 64
        var wBits = [UInt16](repeating: 0, count: cin * cout)
        for o in 0 ..< cout {
            for i in 0 ..< cin {
                wBits[o * cin + i] = Float16(Float(((o * 7 + i * 3) % 11) - 5) * 0.0625).bitPattern
            }
        }
        let wData = wBits.withUnsafeBytes { raw in unsafe Data(raw) }
        let wDesc = try TensorDescriptor(
            name: "w", shape: try TensorShape([cin, cout]),
            quantisation: .none(.float16), dataOffset: 0)
        let wView = try TensorView(descriptor: wDesc, bytes: wData)
        let inShape = try TensorShape([seq, 1, cin, 1])
        let outShape = try TensorShape([seq, 1, cout, 1])
        let graph = ComputeGraph(
            name: "native_dense_silu",
            inputs: [GraphValue(name: "x", shape: inShape, dataType: .float16)],
            outputs: [GraphValue(name: "y", shape: outShape, dataType: .float16)],
            constants: ["w": wView],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w"],
                    output: GraphValue(name: "lin", shape: outShape, dataType: .float16),
                    attributes: GraphAttributes(transposeRight: true)),
                GraphNode(
                    operation: .silu, inputs: ["lin"],
                    output: GraphValue(name: "y", shape: outShape, dataType: .float16))
            ])

        let compiled = try await backend.compile(graph)
        let aneCompiled = try #require(compiled as? ANECompiledGraph)
        // Native NEON path leaves MIL text empty (zero Apple MIL / ANECCompile invoked!).
        #expect(aneCompiled.program.text.isEmpty)
        #expect(aneCompiled.usesDirectEvaluate)

        var xFloat = [Float](repeating: 0, count: cin * seq)
        var xF16 = [UInt16](repeating: 0, count: cin * seq)
        for c in 0 ..< cin {
            for t in 0 ..< seq {
                let v = Float(((c * 5 + t * 3) % 9) - 4) * 0.03125
                xFloat[c * seq + t] = v
                xF16[c * seq + t] = Float16(v).bitPattern
            }
        }
        let xBytes = xF16.withUnsafeBytes { raw in unsafe Data(raw) }
        let xDesc = try TensorDescriptor(
            name: "x", shape: inShape, quantisation: .none(.float16), dataOffset: 0)
        let xView = try TensorView(descriptor: xDesc, bytes: xBytes)
        var outputs: [String: MutableTensor] = [
            "y": MutableTensor(dataType: .float16, shape: outShape)
        ]
        try compiled.execute(inputs: ["x": xView], outputs: &outputs, cache: nil)
        let outTensor = try #require(outputs["y"])
        let gotBits: [UInt16] = unsafe outTensor.bytes.withUnsafeBytes { buf in
            unsafe Array(buf.bindMemory(to: UInt16.self))
        }
        var maxErr: Float = 0
        for o in stride(from: 0, to: cout, by: 8) {
            for t in stride(from: 0, to: seq, by: 8) {
                var dot: Float = 0
                for i in 0 ..< cin {
                    dot += Float(((o * 7 + i * 3) % 11) - 5) * 0.0625 * xFloat[i * seq + t]
                }
                let expected = dot / (1.0 + exp(-dot))
                let got = Float(Float16(bitPattern: gotBits[o * seq + t]))
                maxErr = max(maxErr, abs(got - expected))
            }
        }
        #expect(maxErr < 0.05, "maxErr=\(maxErr)")
    }

    @Test("NEON FP32<->FP16 boundary transposes are bit-exact across odd and aligned shapes")
    func neonBoundaryTransposesMatchScalar() {
        for (width, tokens) in [(64, 32), (576, 64), (73, 19)] {
            var src = [Float](repeating: 0, count: width * tokens)
            for idx in 0 ..< src.count {
                src[idx] = Float(((idx * 17) % 23) - 11) * 0.125
            }
            var chFirst = [UInt16](repeating: 0, count: width * tokens)
            src.withUnsafeBufferPointer { sBuf in
                chFirst.withUnsafeMutableBufferPointer { dBuf in
                    unsafe basalt_ane_neon_f32_to_f16_transpose(
                        sBuf.baseAddress, dBuf.baseAddress, Int32(width), Int32(tokens))
                }
            }
            for t in 0 ..< tokens {
                for c in 0 ..< width {
                    let want = Float16(src[t * width + c]).bitPattern
                    #expect(chFirst[c * tokens + t] == want)
                }
            }
            var roundtrip = [Float](repeating: 0, count: width * tokens)
            chFirst.withUnsafeBufferPointer { sBuf in
                roundtrip.withUnsafeMutableBufferPointer { dBuf in
                    unsafe basalt_ane_neon_f16_to_f32_transpose(
                        sBuf.baseAddress, dBuf.baseAddress, Int32(width), Int32(tokens))
                }
            }
            for idx in 0 ..< src.count {
                #expect(roundtrip[idx] == Float(Float16(src[idx])))
            }
        }
    }

    private func verifyLiveDense(
        cin: Int, cout: Int, seq: Int,
        format: ANENativeWeightFormat, activation: ANEFusedActivation,
        customLUT128: Data? = nil
    ) throws {
        let scale: Float = 0.0625
        let scaleF16 = Float16(scale).bitPattern
        let scales = [UInt16](repeating: scaleF16, count: cout)

        let weightData: Data
        switch format {
            case .fp16:
                var vals = [UInt16](repeating: 0, count: cin * cout)
                for o in 0 ..< cout {
                    for i in 0 ..< cin {
                        let q = ((o * 7 + i * 3) % 11) - 5
                        vals[o * cin + i] = Float16(Float(q) * scale).bitPattern
                    }
                }
                weightData = vals.withUnsafeBytes { raw in unsafe Data(raw) }
            case .int8:
                var vals = [Int8](repeating: 0, count: cin * cout)
                for o in 0 ..< cout {
                    for i in 0 ..< cin {
                        vals[o * cin + i] = Int8(((o * 7 + i * 3) % 11) - 5)
                    }
                }
                weightData = vals.withUnsafeBytes { raw in unsafe Data(raw) }
            case .int4:
                var packed = [UInt8](repeating: 0, count: (cin * cout) / 2)
                for o in 0 ..< cout {
                    for i in stride(from: 0, to: cin, by: 2) {
                        let q0 = UInt8(bitPattern: Int8(((o * 7 + i * 3) % 11) - 5)) & 0x0f
                        let q1 = UInt8(bitPattern: Int8(((o * 7 + (i + 1) * 3) % 11) - 5)) & 0x0f
                        packed[o * (cin / 2) + i / 2] = q0 | (q1 << 4)
                    }
                }
                weightData = Data(packed)
        }

        let model = try ANENativeCompiler.loadDense(
            cin: cin, cout: cout, sequence: seq,
            weightFormat: format, activation: activation,
            weights: weightData, scalesFP16: format == .fp16 ? nil : scales,
            customLUT128: customLUT128
        )
        let isDirect = model.usesDirectEvaluate
        #expect(isDirect)

        var xFloat = [Float](repeating: 0, count: cin * seq)
        var xF16 = [UInt16](repeating: 0, count: cin * seq)
        for c in 0 ..< cin {
            for t in 0 ..< seq {
                let v = Float(((c * 5 + t * 3) % 9) - 4) * 0.03125
                xFloat[c * seq + t] = v
                xF16[c * seq + t] = Float16(v).bitPattern
            }
        }
        let xBytes = xF16.withUnsafeBytes { raw in unsafe Data(raw) }
        try model.write(xBytes, toInput: 0)
        try model.evaluate()

        var outTensor = try MutableTensor(
            dataType: .float16,
            shape: TensorShape([seq, 1, cout, 1]),
            bytes: Data(count: cout * seq * 2)
        )
        try model.read(output: 0, into: &outTensor)

        let gotBits: [UInt16] = unsafe outTensor.bytes.withUnsafeBytes { buf in
            unsafe Array(buf.bindMemory(to: UInt16.self))
        }

        var maxErr: Float = 0
        for o in stride(from: 0, to: cout, by: max(1, cout / 32)) {
            for t in stride(from: 0, to: seq, by: max(1, seq / 8)) {
                var dot: Float = 0
                for i in 0 ..< cin {
                    let w = Float(((o * 7 + i * 3) % 11) - 5) * scale
                    dot += w * xFloat[i * seq + t]
                }
                let expected: Float
                switch activation {
                    case .none: expected = dot
                    case .relu: expected = max(0, dot)
                    case .sigmoid: expected = 1.0 / (1.0 + exp(-dot))
                    case .tanh: expected = tanh(dot)
                    case .silu: expected = dot / (1.0 + exp(-dot))
                    case .geluTanh:
                        let k = Float(sqrt(2.0 / Double.pi))
                        expected = 0.5 * dot * (1.0 + tanh(k * (dot + 0.044715 * dot * dot * dot)))
                    case .gelu:
                        expected = 0.5 * dot * (1.0 + Float(erf(Double(dot) / sqrt(2.0))))
                    case .customLUT:
                        expected = dot * tanh(log1p(exp(dot)))
                }
                let got = Float(Float16(bitPattern: gotBits[o * seq + t]))
                maxErr = max(maxErr, abs(got - expected))
            }
        }
        let tolerance: Float = (activation == .none || activation == .relu) ? 0.02 : 0.05
        #expect(maxErr < tolerance, "format=\(format) act=\(activation) maxErr=\(maxErr)")
    }

    private func readU32(_ data: Data, at offset: Int) -> UInt32 {
        unsafe data.withUnsafeBytes { raw in
            unsafe raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)
        }
    }

    private func readU64(_ data: Data, at offset: Int) -> UInt64 {
        unsafe data.withUnsafeBytes { raw in
            unsafe raw.loadUnaligned(fromByteOffset: offset, as: UInt64.self)
        }
    }
}
