public import BasaltCore
import Foundation
import Metal

/// Metal GPU dequantization wrappers for ultra-low-bit compression formats (`UltraLowBit.metal`),
/// matching `CAlBasalt` (`al/std/ml/`) bit-for-bit:
/// - `Paired-VQ16` (42 bytes → 32 float32 weights per block)
/// - `QTIP-256st` (68 bytes → 256 float32 weights per block, O(1) parallel trellis window)
public enum MetalUltraLowBitCodecs {
    public static let pairedVQ16BlockBytes = 42
    public static let pairedVQ16BlockElements = 32
    public static let qtip256BlockBytes = 68
    public static let qtip256BlockElements = 256

    private struct Params {
        var blockCount: UInt32
    }

    /// Dequantizes `blocks` packed `Paired-VQ16` blocks (`42 * blocks` bytes) into `32 * blocks` floats on GPU.
    public static func dequantisePairedVQ16(
        _ raw: [UInt8], blocks: Int, on backend: MetalBackend
    ) throws(EngineError) -> [Float] {
        guard blocks > 0, raw.count == blocks * pairedVQ16BlockBytes else {
            throw EngineError.invalidShape(dimensions: [raw.count, blocks * pairedVQ16BlockBytes])
        }
        return try dispatch(
            raw: raw,
            blocks: blocks,
            threadsTotal: blocks * 8,
            outputElements: blocks * pairedVQ16BlockElements,
            kernel: .dequantisePairedVQ16,
            on: backend)
    }

    /// Dequantizes `blocks` packed `QTIP-256st` bitshift-trellis blocks (`68 * blocks` bytes) into
    /// `256 * blocks` floats on GPU.
    public static func dequantiseQTIP256(
        _ raw: [UInt8], blocks: Int, on backend: MetalBackend
    ) throws(EngineError) -> [Float] {
        guard blocks > 0, raw.count == blocks * qtip256BlockBytes else {
            throw EngineError.invalidShape(dimensions: [raw.count, blocks * qtip256BlockBytes])
        }
        return try dispatch(
            raw: raw,
            blocks: blocks,
            threadsTotal: blocks * qtip256BlockElements,
            outputElements: blocks * qtip256BlockElements,
            kernel: .dequantiseQTIP256,
            on: backend)
    }

    private static func dispatch(
        raw: [UInt8],
        blocks: Int,
        threadsTotal: Int,
        outputElements: Int,
        kernel: MetalKernel,
        on backend: MetalBackend
    ) throws(EngineError) -> [Float] {
        let ctx = backend.context
        let outBytes = outputElements * MemoryLayout<Float>.stride
        guard
            let srcBuf: any MTLBuffer = raw.withUnsafeBytes({ ptr in
                guard let base = ptr.baseAddress else { return nil }
                return unsafe ctx.device.makeBuffer(
                    bytes: base, length: raw.count, options: .storageModeShared)
            }),
            let dstBuf = ctx.device.makeBuffer(length: outBytes, options: .storageModeShared),
            let cb = ctx.queue.makeCommandBuffer(),
            let enc = cb.makeComputeCommandEncoder()
        else {
            throw EngineError.allocationTooLarge(
                requested: raw.count + outBytes, limit: ctx.allocationBytes)
        }
        var params = Params(blockCount: UInt32(blocks))
        enc.setComputePipelineState(ctx.pipeline(kernel))
        enc.setBuffer(srcBuf, offset: 0, index: 0)
        enc.setBuffer(dstBuf, offset: 0, index: 1)
        unsafe enc.setBytes(&params, length: MemoryLayout<Params>.stride, index: 2)
        let tgWidth = 256
        let tg = MTLSize(width: tgWidth, height: 1, depth: 1)
        let grid = MTLSize(width: threadsTotal.dividedRoundingUp(by: tgWidth), height: 1, depth: 1)
        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()

        let ptr = unsafe dstBuf.contents().assumingMemoryBound(to: Float.self)
        return unsafe Array(UnsafeBufferPointer(start: ptr, count: outputElements))
    }
}
