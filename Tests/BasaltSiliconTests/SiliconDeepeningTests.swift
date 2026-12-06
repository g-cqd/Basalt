import BasaltSilicon
import Foundation
import Metal
import Testing

@Suite("BasaltSilicon Deepening: AGX3Decoder, ANEShaderChain & MetalANEPipeline", .serialized)
struct SiliconDeepeningTests {
    @Test("AGX3Decoder disassembles full AGX3 streams with typed operand details and round-trips")
    func agx3StreamDisassemblyAndOperands() {
        let stream: [UInt8] =
            AGX3Instruction.barrier(scope: .threadgroup).encode()
            + AGX3Instruction.simdReduce(op: .sum, routing: [0x00, 0x00, 0x00, 0x00]).encode()
            + AGX3Instruction.simdShuffle(
                mode: .simdXor, routing: [0x01, 0x02, 0x03, 0x04], lane: 16
            )
            .encode()
            + AGX3Instruction.binaryFloatImm(op: .add, literal: 0xc1, src: 0x02).encode()
            + AGX3Instruction.rayTrace(
                raw: [0x5f, 0x02, 0x04, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0, 0xb0]
            )
            .encode()
            + AGX3Instruction.wait(mask: 0x80).encode()
            + AGX3Instruction.stop.encode()

        let decoded = AGX3Decoder.disassemble(stream)
        #expect(decoded.count == 7)
        #expect(decoded[0].offset == 0)
        #expect(decoded[0].mnemonic == "barrier.tg")
        #expect(decoded[1].mnemonic == "simd_sum")
        #expect(decoded[2].mnemonic == "simd_shuffle_xor")
        #expect(decoded[2].detail == .simdShuffle(mode: .simdXor, lane: 16))
        #expect(decoded[3].mnemonic == "fadd32.imm")
        if case .floatImmediate(let val) = decoded[3].detail {
            #expect(abs(val - 2.0) < 1e-6)
        } else {
            Issue.record("expected .floatImmediate detail, got \(String(describing: decoded[3].detail))")
        }
        #expect(decoded[4].mnemonic == "ray_trace")
        #expect(decoded[4].detail == .rayTrace(subop: 0x04))
        #expect(decoded[5].mnemonic == "wait")
        #expect(decoded[5].detail == .wait(mask: 0x80))
        #expect(decoded[6].mnemonic == "stop")

        let reencoded = decoded.flatMap(\.rawBytes)
        #expect(reencoded == stream)

        let summary = AGX3Decoder.summarize(decoded)
        #expect(summary.totalInstructions == 7)
        #expect(summary.unknownWords == 0)
        #expect(summary.hasHardwareRaytracing)
        #expect(summary.barrierCount == 1)
    }

    @Test("AGX3Decoder advances cleanly past unrecognised halfwords without infinite loops")
    func agx3UnknownHalfwordRecovery() {
        let bytes: [UInt8] = [0xaa, 0xbb] + AGX3Instruction.stop.encode()
        let decoded = AGX3Decoder.disassemble(bytes)
        #expect(decoded.count == 2)
        #expect(decoded[0].instruction == nil)
        #expect(decoded[0].length == 2)
        #expect(decoded[1].instruction == .stop)
        let summary = AGX3Decoder.summarize(decoded)
        #expect(summary.unknownWords == 1)
    }

    @Test("ANEShaderChain executes a 2-stage ping-pong resident-state chain in one host submit")
    func aneShaderChainPingPongAndState() throws {
        guard ANEShaderChain.isAvailable else { return }

        func stage(stateName: String) -> ANEShaderChain.Stage {
            let mil = """
                program(1.3)
                [buildInfo = dict<string, string>({{"coremltools-version", "9.0"}})]
                {
                  func main<ios18>(tensor<fp16, [1, 16, 1, 16]> x, state<tensor<fp16, [1, 16, 1, 16]>> \(stateName)) {
                    tensor<fp16, [1, 16, 1, 16]> old = read_state(input=\(stateName));
                    tensor<fp16, [1, 16, 1, 16]> upd = add(x=old, y=x);
                    write_state(input=\(stateName), data=upd);
                    tensor<fp16, [1, 16, 1, 16]> out = add(x=upd, y=x);
                  } -> (out);
                }
                """
            return ANEShaderChain.Stage(milText: mil)
        }

        let chain = try ANEShaderChain(
            stages: [stage(stateName: "s0"), stage(stateName: "s1")],
            deviceMask: .aneAndCPU)
        #expect(chain.stageCount == 2)
        #expect(chain.stateBufferCount == 2)

        let ones = [Float16](repeating: 1.0, count: 256)
        let onesData = ones.withUnsafeBytes { raw in unsafe Data(raw) }
        try chain.zeroStates()

        try chain.writeInput("x", data: onesData)
        try chain.execute()
        let out1 = try chain.readOutputFP16(count: 256)
        #expect(abs(Float(out1[0]) - 4.0) < 1e-2)

        try chain.writeInput("x", data: onesData)
        try chain.execute()
        let out2 = try chain.readOutputFP16(count: 256)
        #expect(abs(Float(out2[0]) - 8.0) < 1e-2)
    }

    @Test("MetalANEPipeline double-buffers Metal -> ANE -> Metal frames with hardware event overlap")
    func doubleBufferedMetalANEPipeline() throws {
        let caps = SiliconCapabilities.probe()
        guard caps.supportsPrecompiledHWX,
            let device = MTLCreateSystemDefaultDevice(),
            let queue = device.makeCommandQueue()
        else { return }

        let cin = 64
        let cout = 64
        let seq = 16
        // Identity FP16 weights so Y = X (ReLU of positive X = X)
        var weights = [Float16](repeating: 0, count: cin * cout)
        for i in 0 ..< cout { weights[i * cin + i] = 1.0 }
        let weightData = weights.withUnsafeBytes { raw in unsafe Data(raw) }

        let pipeline = try MetalANEPipeline(
            device: device,
            depth: 2,
            makeShader: {
                try ANEShader.compileNativeDense(
                    inputChannels: cin, outputChannels: cout, spatialWidth: seq,
                    precision: .fp16, activation: .relu, weights: weightData)
            })
        #expect(pipeline.depth == 2)

        let msl = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void write_val(device half *dst [[buffer(0)]], constant float &val [[buffer(1)]],
                                  uint gid [[thread_position_in_grid]]) {
                dst[gid] = half(val);
            }
            kernel void copy_out(device const half *src [[buffer(0)]], device float *dst [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) {
                dst[gid] = float(src[gid]);
            }
            """
        let lib = try device.makeLibrary(source: msl, options: nil)
        let writePSO = try device.makeComputePipelineState(
            function: try #require(lib.makeFunction(name: "write_val")))
        let copyPSO = try device.makeComputePipelineState(
            function: try #require(lib.makeFunction(name: "copy_out")))

        let strideElements = ((seq * 2 + 63) & ~63) / 2
        let totalElements = cin * strideElements

        var outBuffers: [any MTLBuffer] = []
        var consumerCmds: [any MTLCommandBuffer] = []

        for frame in 1 ... 4 {
            var val = Float(frame) * 1.5
            let outBuf = try #require(
                device.makeBuffer(length: totalElements * 4, options: .storageModeShared))
            outBuffers.append(outBuf)

            let cbOut = try pipeline.submitFrame(
                queue: queue,
                encodeProducer: { enc, inputBuffer in
                    enc.setComputePipelineState(writePSO)
                    enc.setBuffer(inputBuffer.metalBuffer, offset: 0, index: 0)
                    unsafe enc.setBytes(&val, length: 4, index: 1)
                    enc.dispatchThreads(
                        MTLSize(width: totalElements, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                },
                encodeConsumer: { enc, outputBuffer in
                    enc.setComputePipelineState(copyPSO)
                    enc.setBuffer(outputBuffer.metalBuffer, offset: 0, index: 0)
                    enc.setBuffer(outBuf, offset: 0, index: 1)
                    enc.dispatchThreads(
                        MTLSize(width: totalElements, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                })
            consumerCmds.append(cbOut)
        }

        pipeline.waitUntilIdle()
        for (idx, cb) in consumerCmds.enumerated() {
            cb.waitUntilCompleted()
            let expected = Float(idx + 1) * 1.5
            let ptr = unsafe outBuffers[idx].contents().bindMemory(to: Float.self, capacity: totalElements)
            for c in stride(from: 0, to: cout, by: 8) {
                let got = unsafe ptr[c * strideElements]
                #expect(abs(got - expected) < 0.05, "frame=\(idx + 1) c=\(c) got=\(got) expected=\(expected)")
            }
        }
    }

    @Test("MetalANEPipeline handles concurrent multi-threaded frame submissions safely without event or surface races")
    func concurrentMetalANEPipelineStress() async throws {
        let caps = SiliconCapabilities.probe()
        guard caps.supportsPrecompiledHWX,
            let device = MTLCreateSystemDefaultDevice(),
            let queue = device.makeCommandQueue()
        else { return }

        let (cin, cout, seq) = (64, 64, 16)
        var weights = [Float16](repeating: 0, count: cin * cout)
        for i in 0 ..< cout { weights[i * cin + i] = 1.0 }
        let weightData = weights.withUnsafeBytes { raw in unsafe Data(raw) }
        let pipeline = try MetalANEPipeline(
            device: device, depth: 2,
            makeShader: {
                try ANEShader.compileNativeDense(
                    inputChannels: cin, outputChannels: cout, spatialWidth: seq,
                    precision: .fp16, activation: .relu, weights: weightData)
            })

        let msl = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void w(device half *dst [[buffer(0)]], constant float &v [[buffer(1)]],
                          uint gid [[thread_position_in_grid]]) { dst[gid] = half(v); }
            kernel void r(device const half *src [[buffer(0)]], device float *dst [[buffer(1)]],
                          uint gid [[thread_position_in_grid]]) { dst[gid] = float(src[gid]); }
            """
        let lib = try await device.makeLibrary(source: msl, options: nil)
        let wPSO = try await device.makeComputePipelineState(
            function: try #require(lib.makeFunction(name: "w")))
        let rPSO = try await device.makeComputePipelineState(
            function: try #require(lib.makeFunction(name: "r")))
        let strideEl = ((seq * 2 + 63) & ~63) / 2
        let totalEl = cin * strideEl

        let okCount = try await withThrowingTaskGroup(of: Int.self) { group in
            for worker in 1 ... 4 {
                group.addTask {
                    var passed = 0
                    for iter in 1 ... 3 {
                        var val = Float(worker * 10 + iter) * 0.25
                        guard let outBuf = device.makeBuffer(length: totalEl * 4, options: .storageModeShared)
                        else { continue }
                        let cb = try pipeline.submitFrame(
                            queue: queue,
                            encodeProducer: { enc, inBuf in
                                enc.setComputePipelineState(wPSO)
                                enc.setBuffer(inBuf.metalBuffer, offset: 0, index: 0)
                                unsafe enc.setBytes(&val, length: 4, index: 1)
                                enc.dispatchThreads(
                                    MTLSize(width: totalEl, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                            },
                            encodeConsumer: { enc, outShared in
                                enc.setComputePipelineState(rPSO)
                                enc.setBuffer(outShared.metalBuffer, offset: 0, index: 0)
                                enc.setBuffer(outBuf, offset: 0, index: 1)
                                enc.dispatchThreads(
                                    MTLSize(width: totalEl, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                            })
                        await cb.completed()
                        let ptr = unsafe outBuf.contents().bindMemory(to: Float.self, capacity: totalEl)
                        if abs(unsafe ptr[0] - val) < 0.05 { passed += 1 }
                    }
                    return passed
                }
            }
            var total = 0
            for try await n in group { total += n }
            return total
        }
        pipeline.waitUntilIdle()
        #expect(okCount == 12)
    }
}
