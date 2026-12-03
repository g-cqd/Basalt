import BasaltBackends
import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltANE

/// Differential verification of Track A4 ANE upgrades:
/// 1. `_ANEClient` direct evaluation (`doEvaluateDirectWithModel:` + `mapIOSurfacesWithModel:`),
/// 2. Per-channel INT8 weight lowering (`constexpr_affine_dequantize` with `tensor<fp16, [Cout]>` scales,
///    halving compiled weight blob bytes for `.q8_0` and `.none(.int8)` 1×1 convolutions),
/// 3. Zero-copy `IOSurface` ↔ `MTLBuffer` unified-memory handoff (`makeZeroCopyMetalBuffer` +
///    `evaluateInPlace()`), eliminating CPU staging and `memcpy` between Metal GPU and ANE!
@Suite("ANE direct evaluation, INT8 weights, and zero-copy Metal bridge")
struct ANEDirectInt8ZeroCopyTests {
    /// Builds a valid `.q8_0` tensor view (`32` int8 codes + `fp16` scale = `34` bytes per block).
    private static func makeQ8Tensor(
        name: String, outChannels: Int, inChannels: Int, seed: Int
    ) throws -> TensorView {
        precondition(inChannels % 32 == 0)
        let blocks = (outChannels * inChannels) / 32
        var bytes = Data(capacity: blocks * 34)
        for b in 0 ..< blocks {
            let scale = Float16(0.03125 * Float(1 + (b % 4)))
            let bits = scale.bitPattern
            bytes.append(UInt8(truncatingIfNeeded: bits))
            bytes.append(UInt8(truncatingIfNeeded: bits >> 8))
            for i in 0 ..< 32 {
                let raw = ((b * 31 + i * 17 + seed * 13) % 241) - 120
                let q = Int8(i == 0 ? 127 : raw)
                bytes.append(UInt8(bitPattern: q))
            }
        }
        let desc = try TensorDescriptor(
            name: name, shape: try TensorShape([inChannels, outChannels]),
            quantisation: .q8_0, dataOffset: 0)
        return try TensorView(descriptor: desc, bytes: bytes)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `compiled region maps IOSurfaces and activates _ANEClient direct evaluation`() async throws {
        let graph = try GraphFixtures.singleNode(.relu, channels: 64, sequence: 32)
        let compiled = try await NumericalGate.backend().compile(graph)
        let aneGraph = try #require(compiled as? ANECompiledGraph)
        #expect(aneGraph.usesDirectEvaluate, "_ANEClient direct evaluation should be active on macOS 27")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `q8_0 projection lowers to constexpr_affine_dequantize and matches ReferenceBackend`()
        async throws
    {
        let cin = 64
        let cout = 96
        let seq = 32
        let wQ8 = try Self.makeQ8Tensor(name: "w", outChannels: cout, inChannels: cin, seed: 7)
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"], constants: ["w": wQ8],
            channels: cin, sequence: seq, outputChannels: cout)

        let program = try MILLowering.lower(graph)
        #expect(program.text.contains("constexpr_affine_dequantize()"))
        #expect(program.text.contains("scale=tensor<fp16, [\(cout)]>"))

        // Compare FP16 weight blob size vs INT8 weight blob size on a larger `512 × 512` projection!
        let largeFP16 = try GraphFixtures.constant("wl", elementCount: 512 * 512)
        let largeQ8 = try Self.makeQ8Tensor(name: "wl", outChannels: 512, inChannels: 512, seed: 3)
        let progFP16 = try MILLowering.lower(
            GraphFixtures.singleNode(
                .matmul, inputs: ["x", "wl"], constants: ["wl": largeFP16],
                channels: 512, sequence: 32, outputChannels: 512))
        let progINT8 = try MILLowering.lower(
            GraphFixtures.singleNode(
                .matmul, inputs: ["x", "wl"], constants: ["wl": largeQ8],
                channels: 512, sequence: 32, outputChannels: 512))
        #expect(
            progINT8.constantByteCount < progFP16.constantByteCount,
            "INT8 blob (\(progINT8.constantByteCount) B) must be smaller than FP16 (\(progFP16.constantByteCount) B)")

        let err = try await NumericalGate.worstError(
            graph, inputs: ["x": NumericalGate.activations(sequence: seq, channels: cin)])
        #expect(err < NumericalGate.tolerance, "q8_0 ANE projection error \(err)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `zero-copy MTLBuffer writes directly into ANE IOSurface and reads ANE output without memcpy`()
        async throws
    {
        guard let mtlDevice = MTLCreateSystemDefaultDevice(),
            let queue = mtlDevice.makeCommandQueue()
        else { return }

        // Sequence = 32 -> 32 * 2 = 64 bytes per channel row, matching ANE's 64-byte row stride densely!
        let channels = 64
        let sequence = 32
        let elemCount = channels * sequence
        let w = try GraphFixtures.constant("w", elementCount: channels * channels, seed: 5)
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"], constants: ["w": w],
            channels: channels, sequence: sequence, outputChannels: channels)

        let compiled = try await NumericalGate.backend().compile(graph)
        let aneGraph = try #require(compiled as? ANECompiledGraph)
        let inZeroCopy = try #require(aneGraph.makeZeroCopyMetalBuffer(forInput: "x", device: mtlDevice))
        let outZeroCopy = try #require(aneGraph.makeZeroCopyMetalBuffer(forOutput: "y", device: mtlDevice))

        // Populate a separate GPU source buffer and use a Metal GPU blit command buffer to write directly
        // into `inZeroCopy.buffer` (proving the GPU hardware writes into the ANE IOSurface's pages!).
        let activations = NumericalGate.activations(sequence: sequence, channels: channels)
        var channelMajor = [Float16](repeating: 0, count: elemCount)
        for c in 0 ..< channels {
            for s in 0 ..< sequence {
                channelMajor[c * sequence + s] = Float16(activations[s][c])
            }
        }
        guard let gpuSrc = mtlDevice.makeBuffer(length: elemCount * 2, options: .storageModeShared)
        else { return }
        channelMajor.withUnsafeBytes { raw in
            guard let src = raw.baseAddress else { return }
            unsafe gpuSrc.contents().copyMemory(from: src, byteCount: raw.count)
        }

        let cmd = try #require(queue.makeCommandBuffer())
        let blit = try #require(cmd.makeBlitCommandEncoder())
        blit.copy(from: gpuSrc, sourceOffset: 0, to: inZeroCopy.buffer, destinationOffset: 0, size: elemCount * 2)
        blit.endEncoding()
        cmd.commit()
        await cmd.completed()

        // Evaluate ANE directly in-place on the GPU-populated IOSurface!
        try aneGraph.evaluateInPlace()

        // Compare `outZeroCopy.buffer` directly against standard `execute(inputs:outputs:)`!
        var stdOutputs: [String: MutableTensor] = [
            "y": MutableTensor(dataType: .float32, shape: graph.outputs[0].shape)
        ]
        let view = try NumericalGate.channelMajorView(activations, name: "x")
        try aneGraph.execute(inputs: ["x": view], outputs: &stdOutputs, cache: nil)
        let expected = try #require(stdOutputs["y"]).toFloat32Array()

        let outPtr = unsafe outZeroCopy.buffer.contents().assumingMemoryBound(to: Float16.self)
        let zeroCopyValues = (0 ..< elemCount).map { Float(unsafe outPtr[$0]) }
        #expect(zeroCopyValues == expected, "zero-copy Metal<->ANE bridge must match standard path bit-for-bit")
    }
}
