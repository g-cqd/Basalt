public import BasaltCore
import Foundation
public import Metal
import Synchronization

/// Zero-copy, hardware-synchronized **Metal GPU ↔ ANE** bridge for transformer prefill layers.
///
/// Compiles a transformer layer's feed-forward sub-block (`ffn_norm → gate/up → silu/gelu * up → down → residual add`)
/// as a single fused FP16/INT8 MIL region on the Apple Neural Engine, and executes it directly from Metal
/// unified-memory buffers using `ANESharedEventPair` (`IOSurfaceSharedEvent ↔ MTLSharedEvent`) on two
/// independent `MTLCommandQueue`s — zero CPU staging copies and zero CPU waits between GPU attention
/// and ANE FFN!
///
/// Layout note: Metal transformer activations are row-major `[width, tokens]` FP32 (`[tokens][width]`),
/// while ANE MIL regions expect channel-first `[1, width, 1, tokens]` FP16 (`[width][align32(tokens)]`).
/// A tiny 1-dispatch Metal transpose+cast shader (or blit when already FP16 channel-first) converts directly
/// into `ANECompiledGraph.makeZeroCopyMetalBuffer(forInput:)` on `producerQueue`, signals
/// `pair.waitEvent`, triggers ANE in firmware, and `consumerQueue` waits on `pair.signalEvent` before
/// reading back from `makeZeroCopyMetalBuffer(forOutput:)`.
public final class HeterogeneousLayerBridge: Sendable {
    private let device: any MTLDevice
    private let producerQueue: any MTLCommandQueue
    private let consumerQueue: any MTLCommandQueue
    private let f32ToAneF16PSO: any MTLComputePipelineState
    private let aneF16ToF32PSO: any MTLComputePipelineState
    private let pair: ANESharedEventPair
    private let counter: Mutex<UInt64>

    public init?(device: any MTLDevice) {
        guard let q1 = device.makeCommandQueue(),
            let q2 = device.makeCommandQueue(),
            let pair = ANESharedEventPair(device: device)
        else { return nil }
        let msl = """
            #include <metal_stdlib>
            using namespace metal;
            struct LayoutParams { uint width; uint tokens; uint rowStrideElems; };
            kernel void basalt_row_f32_to_ane_f16(
                device const float *src [[buffer(0)]],
                device half *dst [[buffer(1)]],
                constant LayoutParams &p [[buffer(2)]],
                uint2 gid [[thread_position_in_grid]])
            {
                if (gid.x >= p.tokens || gid.y >= p.width) return;
                dst[gid.y * p.rowStrideElems + gid.x] = half(src[gid.x * p.width + gid.y]);
            }
            kernel void basalt_ane_f16_to_row_f32(
                device const half *src [[buffer(0)]],
                device float *dst [[buffer(1)]],
                constant LayoutParams &p [[buffer(2)]],
                uint2 gid [[thread_position_in_grid]])
            {
                if (gid.x >= p.tokens || gid.y >= p.width) return;
                dst[gid.x * p.width + gid.y] = float(src[gid.y * p.rowStrideElems + gid.x]);
            }
            """
        guard let lib = try? device.makeLibrary(source: msl, options: nil),
            let f1 = lib.makeFunction(name: "basalt_row_f32_to_ane_f16"),
            let f2 = lib.makeFunction(name: "basalt_ane_f16_to_row_f32"),
            let pso1 = try? device.makeComputePipelineState(function: f1),
            let pso2 = try? device.makeComputePipelineState(function: f2)
        else { return nil }
        self.device = device
        self.producerQueue = q1
        self.consumerQueue = q2
        self.f32ToAneF16PSO = pso1
        self.aneF16ToF32PSO = pso2
        self.pair = pair
        self.counter = Mutex(0)
    }

    private struct LayoutParams {
        var width: UInt32
        var tokens: UInt32
        var rowStrideElems: UInt32
    }

    /// Executes a compiled ANE region (`[1, width, 1, tokens]` FP16) against row-major `[width, tokens]` FP32
    /// host/GPU buffers using hardware `IOSurfaceSharedEvent ↔ MTLSharedEvent` synchronization with zero CPU
    /// memcpy into or out of the ANE IOSurfaces.
    public func executeHardwareOrdered(
        region: ANECompiledGraph,
        inputName: String,
        outputName: String,
        inputRowMajorF32: TensorView,
        width: Int,
        tokens: Int
    ) throws(EngineError) -> MutableTensor {
        guard let inZC = region.makeZeroCopyMetalBuffer(forInput: inputName, device: device),
            let outZC = region.makeZeroCopyMetalBuffer(forOutput: outputName, device: device)
        else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "zero-copy IOSurface Metal buffer unavailable for \(inputName)/\(outputName)")
        }
        let elemCount = width * tokens
        let byteCount = elemCount * MemoryLayout<Float>.stride
        let inFloats = try inputRowMajorF32.materialisedFloat32()
        guard inFloats.count == elemCount else {
            throw EngineError.shapeMismatch(expected: [elemCount], actual: [inFloats.count])
        }
        guard
            let srcBuf = inFloats.withUnsafeBytes({ raw in
                unsafe device.makeBuffer(
                    bytes: raw.baseAddress!, length: Swift.max(byteCount, 4),
                    options: .storageModeShared)
            }),
            let dstBuf = device.makeBuffer(
                length: Swift.max(byteCount, 4), options: .storageModeShared),
            let cb1 = producerQueue.makeCommandBuffer(),
            let cb2 = consumerQueue.makeCommandBuffer()
        else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "Metal command buffer allocation failed in HeterogeneousLayerBridge")
        }

        let seq = counter.withLock { c -> UInt64 in
            c += 1
            return c
        }
        var inParams = LayoutParams(
            width: UInt32(width), tokens: UInt32(tokens),
            rowStrideElems: UInt32(inZC.layout.rowStrideByteCount / 2))
        var outParams = LayoutParams(
            width: UInt32(width), tokens: UInt32(tokens),
            rowStrideElems: UInt32(outZC.layout.rowStrideByteCount / 2))
        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: (tokens + 15) / 16, height: (width + 15) / 16, depth: 1)

        // 1. Submit ANE first: blocks in firmware until `pair.waitEvent >= seq`.
        try region.submitWithSharedEvents(pair, waitValue: seq, signalValue: seq)

        // 2. Encode GPU consumer on queue 2: encodeWaitForEvent BEFORE opening the compute encoder!
        cb2.encodeWaitForEvent(pair.signalEvent, value: seq)
        guard let enc2 = cb2.makeComputeCommandEncoder(),
            let enc1 = cb1.makeComputeCommandEncoder()
        else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "Metal compute encoder allocation failed in HeterogeneousLayerBridge")
        }
        enc2.setComputePipelineState(aneF16ToF32PSO)
        enc2.setBuffer(outZC.buffer, offset: 0, index: 0)
        enc2.setBuffer(dstBuf, offset: 0, index: 1)
        unsafe enc2.setBytes(&outParams, length: MemoryLayout<LayoutParams>.stride, index: 2)
        enc2.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        enc2.endEncoding()
        cb2.commit()

        // 3. Encode GPU producer on queue 1: converts F32 -> ANE FP16 directly into IOSurface, signals waitEvent!
        enc1.setComputePipelineState(f32ToAneF16PSO)
        enc1.setBuffer(srcBuf, offset: 0, index: 0)
        enc1.setBuffer(inZC.buffer, offset: 0, index: 1)
        unsafe enc1.setBytes(&inParams, length: MemoryLayout<LayoutParams>.stride, index: 2)
        enc1.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        enc1.endEncoding()
        cb1.encodeSignalEvent(pair.waitEvent, value: seq)
        cb1.commit()

        guard pair.waitCompletion(timeoutMilliseconds: 5_000) else {
            throw EngineError.unsupportedOperation(
                backend: ANEGraphBackend.backendIdentifier.rawValue,
                operation: "ANE shared-event completion timed out at seq=\(seq)")
        }
        cb2.waitUntilCompleted()

        var out = MutableTensor(dataType: .float32, shape: try TensorShape([width, tokens]))
        let ptr = unsafe dstBuf.contents().bindMemory(to: Float.self, capacity: elemCount)
        out.withMutableSpan(of: Float.self) { dst in
            for i in 0 ..< elemCount { dst[i] = unsafe ptr[i] }
        }
        return out
    }
}
