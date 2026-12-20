import AemiVector
public import BasaltCore
import Foundation
public import Metal

/// Device-resident Metal GPU TurboQuant + Extended RaBitQ 4-bit / 2-bit KV-cache attention store.
/// Uses exact finite-`D` `Beta((D-1)/2, (D-1)/2)` Lloyd-Max centroids (`AemiVector.BetaLloydMaxCodebook`),
/// in-register `simd_shuffle_xor` Walsh-Hadamard preconditioning, and single-FP16 RaBitQ length-renormalization
/// (`D/2 + 2` B/slot at 4-bit = 3.88× smaller than FP16; `D/4 + 2` B/slot at 2-bit = 7.53× smaller).
/// SAFETY: Metal pipelines and buffer allocations are immutable after `init`; GPU writes occur exclusively through serialized command buffers on the owning cache.
public final class MetalTurboQuantKV: @unchecked Sendable {
    private struct Params {
        var headDim: UInt32
        var kvHeads: UInt32
        var queryHeads: UInt32
        var capacity: UInt32
        var slotStart: UInt32
        var tokenCount: UInt32
        var seqLen: UInt32
        var attnScale: Float
    }

    public let headDimension: Int
    public let kvHeads: Int
    public let capacity: Int
    public let bitWidth: Int
    public let totalBytes: Int

    private let device: any MTLDevice
    private let appendPSO: any MTLComputePipelineState
    private let attendPSO: any MTLComputePipelineState
    private let kCodes: any MTLBuffer
    private let kScales: any MTLBuffer
    private let vCodes: any MTLBuffer
    private let vScales: any MTLBuffer
    private let centroidsBuffer: any MTLBuffer
    private let boundariesBuffer: any MTLBuffer

    public init(
        device: any MTLDevice,
        headDimension: Int,
        kvHeads: Int,
        capacity: Int,
        bitWidth: Int = 4
    ) throws(EngineError) {
        guard headDimension == 64 || headDimension == 128 || headDimension == 256 else {
            throw EngineError.invalidShape(dimensions: [headDimension])
        }
        guard bitWidth == 2 || bitWidth == 4 else {
            throw EngineError.unsupportedQuantisation("MetalTurboQuantKV supports 2-bit or 4-bit, not \(bitWidth)")
        }
        guard kvHeads > 0, capacity > 0 else {
            throw EngineError.invalidShape(dimensions: [kvHeads, capacity])
        }
        let codebook: BetaLloydMaxCodebook
        do {
            codebook = try BetaLloydMaxCodebook.make(bits: bitWidth, dimension: headDimension)
        } catch {
            throw EngineError.invalidShape(dimensions: [headDimension])
        }

        let library: any MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle.module)
        } catch {
            throw EngineError.noBackendAvailable(operation: "MetalTurboQuantKV: default.metallib unavailable: \(error)")
        }
        let appendName = (bitWidth == 4) ? "tq_kv_append_4bit" : "tq_kv_append_2bit"
        let attendName = (bitWidth == 4) ? "tq_kv_attend_4bit" : "tq_kv_attend_2bit"
        guard let appendFn = library.makeFunction(name: appendName),
            let attendFn = library.makeFunction(name: attendName)
        else {
            throw EngineError.noBackendAvailable(
                operation: "MetalTurboQuantKV: missing Metal kernels \(appendName)/\(attendName)")
        }
        do {
            self.appendPSO = try device.makeComputePipelineState(function: appendFn)
            self.attendPSO = try device.makeComputePipelineState(function: attendFn)
        } catch {
            throw EngineError.noBackendAvailable(operation: "MetalTurboQuantKV: pipeline compile failed: \(error)")
        }

        let codeBytesPerSlot = (bitWidth == 4) ? (headDimension / 2) : (headDimension / 4)
        let codeBytes = kvHeads * capacity * codeBytesPerSlot
        let scaleBytes = kvHeads * capacity * MemoryLayout<UInt16>.stride
        guard let kc = device.makeBuffer(length: codeBytes, options: .storageModeShared),
            let ks = device.makeBuffer(length: scaleBytes, options: .storageModeShared),
            let vc = device.makeBuffer(length: codeBytes, options: .storageModeShared),
            let vs = device.makeBuffer(length: scaleBytes, options: .storageModeShared),
            let cb = codebook.centroids.withUnsafeBytes({ raw in
                unsafe device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
            }),
            let bb = codebook.boundaries.withUnsafeBytes({ raw in
                unsafe device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
            })
        else {
            throw EngineError.noBackendAvailable(operation: "MetalTurboQuantKV: failed to allocate Metal buffers")
        }

        self.device = device
        self.headDimension = headDimension
        self.kvHeads = kvHeads
        self.capacity = capacity
        self.bitWidth = bitWidth
        self.kCodes = kc
        self.kScales = ks
        self.vCodes = vc
        self.vScales = vs
        self.centroidsBuffer = cb
        self.boundariesBuffer = bb
        self.totalBytes = (codeBytes + scaleBytes) * 2
    }

    /// Quantizes and appends `tokenCount` KV frames (`[tokenCount, kvHeads, headDimension]` row-major floats)
    /// starting at cache slot `slotStart`.
    public func append(
        keys: [Float],
        values: [Float],
        slotStart: Int,
        tokenCount: Int,
        queue: any MTLCommandQueue
    ) throws(EngineError) {
        let expected = tokenCount * kvHeads * headDimension
        guard keys.count == expected, values.count == expected else {
            throw EngineError.shapeMismatch(expected: [expected], actual: [keys.count])
        }
        guard tokenCount > 0 else { return }
        guard
            let kBuf = keys.withUnsafeBytes({ raw in
                unsafe device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
            }),
            let vBuf = values.withUnsafeBytes({ raw in
                unsafe device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
            }),
            let cmd = queue.makeCommandBuffer(),
            let enc = cmd.makeComputeCommandEncoder()
        else {
            throw EngineError.noBackendAvailable(
                operation: "MetalTurboQuantKV: failed to allocate append buffers/encoder")
        }
        var params = Params(
            headDim: UInt32(headDimension), kvHeads: UInt32(kvHeads), queryHeads: UInt32(kvHeads),
            capacity: UInt32(capacity), slotStart: UInt32(slotStart), tokenCount: UInt32(tokenCount),
            seqLen: 0, attnScale: 0)
        enc.setComputePipelineState(appendPSO)
        enc.setBuffer(kBuf, offset: 0, index: 0)
        enc.setBuffer(vBuf, offset: 0, index: 1)
        enc.setBuffer(kCodes, offset: 0, index: 2)
        enc.setBuffer(kScales, offset: 0, index: 3)
        enc.setBuffer(vCodes, offset: 0, index: 4)
        enc.setBuffer(vScales, offset: 0, index: 5)
        enc.setBuffer(centroidsBuffer, offset: 0, index: 6)
        enc.setBuffer(boundariesBuffer, offset: 0, index: 7)
        unsafe enc.setBytes(&params, length: MemoryLayout<Params>.size, index: 8)
        enc.dispatchThreadgroups(
            MTLSize(width: kvHeads, height: tokenCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: headDimension, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
    }

    /// Runs single-token GQA FlashAttention over `seqLen` cached slots in rotated space and returns
    /// `[queryHeads * headDimension]` output floats plus GPU execution time in microseconds.
    public func attend(
        queries: [Float],
        queryHeads: Int,
        seqLen: Int,
        attnScale: Float? = nil,
        queue: any MTLCommandQueue
    ) throws(EngineError) -> (output: [Float], gpuMicroseconds: Double) {
        let expected = queryHeads * headDimension
        guard queries.count == expected, seqLen > 0, seqLen <= capacity, queryHeads % kvHeads == 0 else {
            throw EngineError.shapeMismatch(expected: [expected], actual: [queries.count])
        }
        let scale = attnScale ?? (1.0 / Float(headDimension).squareRoot())
        guard
            let qBuf = queries.withUnsafeBytes({ raw in
                unsafe device.makeBuffer(bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)
            }),
            let outBuf = device.makeBuffer(length: expected * MemoryLayout<Float>.stride, options: .storageModeShared),
            let cmd = queue.makeCommandBuffer(),
            let enc = cmd.makeComputeCommandEncoder()
        else {
            throw EngineError.noBackendAvailable(
                operation: "MetalTurboQuantKV: failed to allocate attend buffers/encoder")
        }
        var params = Params(
            headDim: UInt32(headDimension), kvHeads: UInt32(kvHeads), queryHeads: UInt32(queryHeads),
            capacity: UInt32(capacity), slotStart: 0, tokenCount: 0,
            seqLen: UInt32(seqLen), attnScale: scale)
        enc.setComputePipelineState(attendPSO)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(kCodes, offset: 0, index: 1)
        enc.setBuffer(kScales, offset: 0, index: 2)
        enc.setBuffer(vCodes, offset: 0, index: 3)
        enc.setBuffer(vScales, offset: 0, index: 4)
        enc.setBuffer(centroidsBuffer, offset: 0, index: 5)
        enc.setBuffer(outBuf, offset: 0, index: 6)
        unsafe enc.setBytes(&params, length: MemoryLayout<Params>.size, index: 7)
        enc.dispatchThreadgroups(
            MTLSize(width: queryHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let gpuUs = max(0, (cmd.gpuEndTime - cmd.gpuStartTime) * 1e6)
        var out = [Float](repeating: 0, count: expected)
        out.withUnsafeMutableBufferPointer { dst in
            _ = unsafe memcpy(dst.baseAddress!, outBuf.contents(), expected * MemoryLayout<Float>.stride)
        }
        return (out, gpuUs)
    }
}
