import BasaltSilicon
import Foundation
import Metal
import Testing

@Suite("BasaltSilicon Standalone Accelerator SDK", .serialized)
struct BasaltSiliconTests {
    @Test("Capabilities probe detects Apple Silicon GPU, ANE, and AMX cleanly")
    func capabilitiesProbe() {
        let caps = SiliconCapabilities.probe()
        #expect(caps.gpuName != nil)
        #expect(caps.gpuArchitecture == .agx2 || caps.gpuArchitecture == .agx3)
        #expect(caps.hasAMX)
        #expect(caps.hasAMXGenLUT)
    }

    @Test("Zero-copy Metal -> ANE -> Metal hardware-synchronized pipeline executes without CPU copy")
    func zeroCopyMetalANEMetalPipeline() throws {
        let caps = SiliconCapabilities.probe()
        guard caps.supportsPrecompiledHWX,
            let device = MTLCreateSystemDefaultDevice(),
            let queue = device.makeCommandQueue()
        else { return }

        let (cin, cout, seq) = (256, 256, 64)
        let scale: Float = 0.0625
        let (packedW, scales) = Self.makeInt4Fixture(cin: cin, cout: cout, scale: scale)
        let shader = try ANEShader.compileNativeDense(
            inputChannels: cin, outputChannels: cout, spatialWidth: seq,
            precision: .int4, activation: .silu, weights: Data(packedW), scalesFP16: scales)
        #expect(shader.usesDirectEvaluation)

        let inShared = try shader.sharedInputBuffer(at: 0, device: device)
        let outShared = try shader.sharedOutputBuffer(at: 0, device: device)
        let bridge = try MetalANEEventBridge(device: device)

        // Metal compute shader writes inputs directly into the shared IOSurface pages,
        // signals gpuToANEEvent = 1, ANE runs in firmware and signals aneToGPUEvent = 1,
        // and a second Metal compute shader reads ANE output directly from outShared!
        let msl = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void fill_input(device half* dst [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
                uint c = gid / 64;
                uint t = gid % 64;
                float v = float((int((c * 5 + t * 3) % 9) - 4)) * 0.03125f;
                dst[gid] = half(v);
            }
            kernel void scale_output(device const half* src [[buffer(0)]],
                                     device float* dst [[buffer(1)]],
                                     uint gid [[thread_position_in_grid]]) {
                dst[gid] = float(src[gid]) * 2.0f;
            }
            """
        let lib = try device.makeLibrary(source: msl, options: nil)
        let fillPSO = try device.makeComputePipelineState(
            function: try #require(lib.makeFunction(name: "fill_input")))
        let readPSO = try device.makeComputePipelineState(
            function: try #require(lib.makeFunction(name: "scale_output")))

        let finalBuf = try #require(
            device.makeBuffer(length: cout * seq * 4, options: .storageModeShared))

        // 1. GPU producer -> signals gpuToANEEvent = 1
        let cb1 = try #require(queue.makeCommandBuffer())
        let enc1 = try #require(cb1.makeComputeCommandEncoder())
        enc1.setComputePipelineState(fillPSO)
        enc1.setBuffer(inShared.metalBuffer, offset: 0, index: 0)
        enc1.dispatchThreads(
            MTLSize(width: cin * seq, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc1.endEncoding()
        cb1.encodeSignalEvent(bridge.gpuToANEEvent, value: 1)
        cb1.commit()

        // 2. ANE async firmware wait(1) -> execute -> signal(1)
        try shader.enqueueAsync(events: bridge, waitValue: 1, signalValue: 1)

        // 3. GPU consumer waits on aneToGPUEvent = 1 -> reads outShared directly
        let cb2 = try #require(queue.makeCommandBuffer())
        cb2.encodeWaitForEvent(bridge.aneToGPUEvent, value: 1)
        let enc2 = try #require(cb2.makeComputeCommandEncoder())
        enc2.setComputePipelineState(readPSO)
        enc2.setBuffer(outShared.metalBuffer, offset: 0, index: 0)
        enc2.setBuffer(finalBuf, offset: 0, index: 1)
        enc2.dispatchThreads(
            MTLSize(width: cout * seq, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc2.endEncoding()
        cb2.commit()
        cb2.waitUntilCompleted()
        #expect(bridge.waitForCompletion(timeoutMilliseconds: 2_000))

        let ptr = unsafe finalBuf.contents().bindMemory(to: Float.self, capacity: cout * seq)
        var maxErr: Float = 0
        for o in stride(from: 0, to: cout, by: 16) {
            for t in stride(from: 0, to: seq, by: 8) {
                var dot: Float = 0
                for i in 0 ..< cin {
                    let w = Float(((o * 7 + i * 3) % 11) - 5) * scale
                    let x = Float(((i * 5 + t * 3) % 9) - 4) * 0.03125
                    dot += w * x
                }
                let expected = 2.0 * (dot / (1.0 + exp(-dot)))
                let got = unsafe ptr[o * seq + t]
                maxErr = max(maxErr, abs(got - expected))
            }
        }
        #expect(maxErr < 0.08, "maxErr=\(maxErr)")
    }

    private static func makeInt4Fixture(
        cin: Int, cout: Int, scale: Float
    ) -> (packed: [UInt8], scales: [UInt16]) {
        let scales = [UInt16](repeating: Float16(scale).bitPattern, count: cout)
        var packed = [UInt8](repeating: 0, count: (cin * cout) / 2)
        for o in 0 ..< cout {
            for i in stride(from: 0, to: cin, by: 2) {
                let q0 = UInt8(bitPattern: Int8(((o * 7 + i * 3) % 11) - 5)) & 0x0f
                let q1 = UInt8(bitPattern: Int8(((o * 7 + (i + 1) * 3) % 11) - 5)) & 0x0f
                packed[o * (cin / 2) + i / 2] = q0 | (q1 << 4)
            }
        }
        return (packed, scales)
    }

    @Test("AGXBinaryArchive disassembles, audits, and checked-patches live Metal archive slices on AGX3")
    func binaryArchiveAudit() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { return }
        let caps = SiliconCapabilities.probe(device: device)
        let msl = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void k(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
                y[i] = simd_sum(x[i]);
            }
            """
        let lib = try device.makeLibrary(source: msl, options: nil)
        let fn = try #require(lib.makeFunction(name: "k"))
        let archDesc = MTLBinaryArchiveDescriptor()
        let archive = try device.makeBinaryArchive(descriptor: archDesc)
        _ = try AGXBinaryArchive.makeCachedComputePipeline(
            device: device, function: fn, archive: archive)

        let tmpURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("basalt-silicon-audit-\(UUID().uuidString).metalar")
        defer { try? FileManager.default.removeItem(at: tmpURL) }
        try archive.serialize(to: tmpURL)
        let data = try Data(contentsOf: tmpURL)
        let slices = AGXBinaryArchive.slices(in: data)
        #expect(!slices.isEmpty)

        if caps.gpuArchitecture == .agx3 {
            let audits = AGXBinaryArchive.auditAGX3Slices(in: data)
            #expect(!audits.isEmpty)
            #expect(audits[0].architectureName?.hasPrefix("applegpu_g15") == true)
            #expect(audits[0].simdCount >= 1)
            #expect(audits[0].memoryWaitCount >= 1)

            // Disassemble and verify checked in-place patching of simd_sum -> simd_max!
            let agx3Slice = try #require(slices.first { $0.isa == .agx3 })
            let decoded = AGXBinaryArchive.disassembleAGX3(agx3Slice.textBytes)
            let sumInst = try #require(
                decoded.first {
                    if case .simdReduce(op: .sum, _) = $0.instruction { return true }
                    return false
                })
            guard case .simdReduce(_, let routing) = sumInst.instruction else { return }
            let replacement = AGX3Instruction.simdReduce(op: .max, routing: routing)
            let patched = try AGXBinaryArchive.patchAGX3(
                archiveData: data, replacing: sumInst.instruction, with: replacement)
            #expect(patched.replacements == 1)
            let patchedSlice = try #require(
                AGXBinaryArchive.slices(in: patched.data).first { $0.isa == .agx3 })
            let hasMax = AGXBinaryArchive.disassembleAGX3(patchedSlice.textBytes)
                .contains {
                    $0.instruction == replacement
                }
            #expect(hasMax)
        }
    }

    @Test("AGX3Instruction float literals and instruction codec round-trip exactly")
    func agx3InstructionCodecRoundTrip() {
        #expect(AGX3Instruction.floatLiteralValue(0xb9) == 1.5)
        #expect(AGX3Instruction.encodeFloatLiteral(3.0) == 0xc9)
        #expect(AGX3Instruction.encodeFloatLiteral(0.1) == nil)

        let rawRT: [UInt8] = [
            0x5f, 0x02, 0x56, 0x02, 0x0c, 0x1c, 0x20, 0x00, 0x80, 0x8b, 0x83, 0x00, 0x68, 0x00
        ]
        let decoded = AGX3Instruction.decode(rawRT, at: 0)
        #expect(decoded?.0 == .rayTrace(raw: rawRT))
        #expect(decoded?.1 == 14)
        #expect(decoded?.0.encode() == rawRT)
    }

    @Test("AGX2Decoder decodes real M1/M2 AGX2 instructions and audits stop/barrier/ALU density")
    func agx2DecoderAndAudit() {
        // Real AGX2 bytes from M1/M2 (g13g/g14s): mov_imm r0l, 0 (62 00 00 00) + stop (88 00) + zero pad
        let sample: [UInt8] = [0x62, 0x00, 0x00, 0x00, 0x88, 0x00, 0x00, 0x00, 0x00, 0x00]
        let items = AGXBinaryArchive.disassembleAGX2(sample)
        #expect(items.count == 3)
        if case .instruction(offset: 0, length: 4, mnemonic: let m0, _) = items[0] {
            #expect(m0 == "mov_imm")
        } else {
            Issue.record("expected mov_imm at offset 0, got \(items[0])")
        }
        if case .instruction(offset: 4, length: 2, mnemonic: let m1, _) = items[1] {
            #expect(m1 == "stop")
        } else {
            Issue.record("expected stop at offset 4, got \(items[1])")
        }
        let audit = AGX2Decoder.audit(sample, subtype: 0x1b2)
        #expect(audit.architectureName == "applegpu_g14s")
        #expect(audit.instructionCount == 2)
        #expect(audit.stopCount == 1)
        #expect(audit.unknownHalfwordCount == 0)
    }

    @Test("AMXCompute exposes standalone FP16, BF16, and GENLUT Q4xINT8 GEMM")
    func amxStandaloneCompute() throws {
        let caps = SiliconCapabilities.probe()
        guard caps.hasAMX else { return }

        let m = 16
        let n = 64
        let k = 64
        if caps.hasAMXGenLUT {
            let a = [Int8](repeating: 3, count: m * k)
            let w4 = Data(repeating: 0x99, count: n * (k / 2))  // nibble 9 -> lut[9] = +1
            let packed = try #require(AMXCompute.packQ4Int8(weights: w4, rows: n, inner: k))
            let c = try AMXCompute.gemmQ4Int8(activations: a, packedWeights: packed, m: m)
            #expect(c.count == m * n)
            #expect(c[0] == Int32(k * 3))
        }
        if caps.hasAMXBF16 {
            let two: UInt16 = 0x4000
            let three: UInt16 = 0x4040
            let a = [UInt16](repeating: two, count: m * k)
            let w = [UInt16](repeating: three, count: n * k)
            let packed = try #require(AMXCompute.packBF16(weights: w, rows: n, inner: k))
            let c = try AMXCompute.gemmBF16(activations: a, packedWeights: packed, m: m)
            #expect(abs(c[0] - Float(k * 6)) < 1e-2)
        }
    }
}
