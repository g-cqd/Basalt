import BasaltCore
import Foundation
import Metal

extension MetalDFlash2Accelerator {
    private struct DFlash2ConvParams {
        var dim: UInt32
        var tokens: UInt32
        var kernelSize: UInt32
        var groupSize: UInt32
        var side: UInt32
    }

    private struct DFlash2BiasParams {
        var cols: UInt32
        var count: UInt32
    }

    private struct DFlash2ScaleParams {
        var count: UInt32
        var scale: Float
        var softcap: Float
    }

    private struct DFlash2TopKParams {
        var vocab: UInt32
        var rows: UInt32
        var topK: UInt32
    }

    func encodeBidirectionalAttention(
        _ enc: any MTLComputeCommandEncoder,
        layer: Int,
        slot: Int,
        ctx: DraftLayerContext,
        cache: MetalKeyValueCache,
        scratch s: ScratchState
    ) {
        let arch = model.architecture
        let totalLen = Swift.min(cache.length(ofLayer: layer) + ctx.blockLen, cache.shape.capacity)
        let startSlot = (slot + ctx.blockLen - totalLen + cache.shape.capacity) % cache.shape.capacity
        var ap = AttentionParams(
            headCount: UInt32(arch.headCount), keyValueHeadCount: UInt32(arch.keyValueHeadCount),
            headDimension: UInt32(arch.headDimension), length: UInt32(totalLen),
            tokenCount: UInt32(ctx.blockLen), capacity: UInt32(cache.shape.capacity),
            start: UInt32(startSlot), layer: UInt32(layer),
            scale: model.attentionScale, layerCount: UInt32(cache.shape.layerCount),
            splitCount: 1, bidirectional: model.metadata.isCausal ? 0 : 1,
            slidingWindow: 0, cacheHeadStride: UInt32(cache.shape.headDimension))
        enc.setComputePipelineState(ctx.attnPSO)
        enc.setBuffer(s.qRotBuf, offset: 0, index: 0)
        enc.setBuffer(cache.planes.keys, offset: 0, index: 1)
        enc.setBuffer(cache.planes.values, offset: 0, index: 2)
        enc.setBuffer(s.attnBuf, offset: 0, index: 3)
        unsafe enc.setBytes(&ap, length: MemoryLayout<AttentionParams>.stride, index: 4)
        enc.setThreadgroupMemoryLength(ctx.attnScratchBytes, index: 0)
        enc.dispatchThreadgroups(
            MTLSize(width: arch.headCount, height: ctx.blockLen, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodeProject(
        _ enc: any MTLComputeCommandEncoder,
        weight: WrappedTensor,
        input: (buffer: any MTLBuffer, offset: Int),
        output: any MTLBuffer,
        batch: Int,
        bias: (any MTLBuffer)? = nil
    ) throws(EngineError) {
        let stride = try MetalBackend.rowStride(of: weight.quantisation, inner: weight.inner)
        var params = SkinnyGEMVParams(
            columns: UInt32(weight.inner), rowCount: UInt32(weight.columns),
            rowStride: UInt32(stride), weightOffset: UInt32(weight.offset), batch: UInt32(batch))
        if let kernel = MetalKernel.skinnyMultiGEMV(for: weight.quantisation, inner: weight.inner) {
            enc.setComputePipelineState(context.pipeline(kernel))
            enc.setBuffer(weight.buffer, offset: 0, index: 0)
            enc.setBuffer(input.buffer, offset: input.offset, index: 1)
            enc.setBuffer(output, offset: 0, index: 2)
            unsafe enc.setBytes(&params, length: MemoryLayout<SkinnyGEMVParams>.stride, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: weight.columns.dividedRoundingUp(by: kernel.rowsPerThreadgroup), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: kernel.threadsPerThreadgroup, height: 1, depth: 1))
        } else if weight.quantisation == .none(.bfloat16) || weight.quantisation == .none(.float32) {
            enc.setComputePipelineState(weight.quantisation == .none(.bfloat16) ? multiBF16PSO : multiF32PSO)
            enc.setBuffer(weight.buffer, offset: 0, index: 0)
            enc.setBuffer(input.buffer, offset: input.offset, index: 1)
            enc.setBuffer(output, offset: 0, index: 2)
            unsafe enc.setBytes(&params, length: MemoryLayout<SkinnyGEMVParams>.stride, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: weight.columns, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            throw EngineError.unsupportedQuantisation(
                "MetalDFlash2Accelerator: unsupported quant \(weight.quantisation)")
        }
        if let bias {
            var bp = DFlash2BiasParams(cols: UInt32(weight.columns), count: UInt32(weight.columns * batch))
            enc.setComputePipelineState(biasPSO)
            enc.setBuffer(output, offset: 0, index: 0)
            enc.setBuffer(bias, offset: 0, index: 1)
            unsafe enc.setBytes(&bp, length: MemoryLayout<DFlash2BiasParams>.stride, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: (weight.columns * batch).dividedRoundingUp(by: 256), height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    func encodeNorm(
        _ enc: any MTLComputeCommandEncoder,
        input: any MTLBuffer, gain: (any MTLBuffer)?, output: any MTLBuffer,
        rows: (length: Int, count: Int)
    ) {
        var np = NormParams(
            rowLength: UInt32(rows.length), rowCount: UInt32(rows.count),
            hasGain: gain == nil ? 0 : 1, epsilon: model.architecture.normEpsilon)
        enc.setComputePipelineState(context.pipeline(.rmsNorm))
        enc.setBuffer(input, offset: 0, index: 0)
        enc.setBuffer(gain ?? input, offset: 0, index: 1)
        enc.setBuffer(output, offset: 0, index: 2)
        unsafe enc.setBytes(&np, length: MemoryLayout<NormParams>.stride, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: rows.count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: MetalKernel.rmsNorm.threadsPerThreadgroup, height: 1, depth: 1))
    }

    func encodeDynConv(
        _ enc: any MTLComputeCommandEncoder,
        hidden: any MTLBuffer, dyn: any MTLBuffer, base: any MTLBuffer, output: any MTLBuffer,
        shape: (dim: Int, tokens: Int, side: Int)
    ) {
        var cp = DFlash2ConvParams(
            dim: UInt32(shape.dim), tokens: UInt32(shape.tokens),
            kernelSize: UInt32(model.metadata.convKernelSize),
            groupSize: UInt32(model.metadata.convGroupSize), side: UInt32(shape.side))
        enc.setComputePipelineState(convPSO)
        enc.setBuffer(hidden, offset: 0, index: 0)
        enc.setBuffer(dyn, offset: 0, index: 1)
        enc.setBuffer(base, offset: 0, index: 2)
        enc.setBuffer(output, offset: 0, index: 3)
        unsafe enc.setBytes(&cp, length: MemoryLayout<DFlash2ConvParams>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (shape.dim * shape.tokens).dividedRoundingUp(by: 256), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodeRoPE(
        _ enc: any MTLComputeCommandEncoder,
        input: any MTLBuffer, tables: (cos: any MTLBuffer, sin: any MTLBuffer),
        output: any MTLBuffer, geometry: (heads: Int, headDim: Int, tokens: Int)
    ) {
        let pairs = geometry.tokens * geometry.heads * (geometry.headDim / 2)
        var rp = RopeParams(
            headDimension: UInt32(geometry.headDim), headCount: UInt32(geometry.heads),
            tokenCount: UInt32(geometry.tokens),
            interleaved: model.architecture.ropePairing == .interleaved ? 1 : 0)
        enc.setComputePipelineState(context.pipeline(.rope))
        enc.setBuffer(input, offset: 0, index: 0)
        enc.setBuffer(tables.cos, offset: 0, index: 1)
        enc.setBuffer(tables.sin, offset: 0, index: 2)
        enc.setBuffer(output, offset: 0, index: 3)
        unsafe enc.setBytes(&rp, length: MemoryLayout<RopeParams>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: pairs.dividedRoundingUp(by: 256), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodeAppend(
        _ enc: any MTLComputeCommandEncoder, pso: any MTLComputePipelineState,
        kv: (keys: any MTLBuffer, values: any MTLBuffer), cache: MetalKeyValueCache,
        target: (layer: Int, slot: Int, tokens: Int)
    ) {
        let total = target.tokens * cache.shape.keyValueHeadCount * cache.shape.headDimension
        var cp = CacheParams(
            headCount: UInt32(cache.shape.keyValueHeadCount), headDimension: UInt32(cache.shape.headDimension),
            capacity: UInt32(cache.shape.capacity), slot: UInt32(target.slot),
            layer: UInt32(target.layer), tokenCount: UInt32(target.tokens),
            hasRope: 0, interleaved: 0, tableOffset: 0,
            layerCount: UInt32(cache.shape.layerCount), cacheHeadStride: UInt32(cache.shape.headDimension))
        enc.setComputePipelineState(pso)
        enc.setBuffer(kv.keys, offset: 0, index: 0)
        enc.setBuffer(kv.values, offset: 0, index: 1)
        enc.setBuffer(cache.planes.keys, offset: 0, index: 2)
        enc.setBuffer(cache.planes.values, offset: 0, index: 3)
        unsafe enc.setBytes(&cp, length: MemoryLayout<CacheParams>.stride, index: 4)
        enc.setBuffer(kv.keys, offset: 0, index: 5)
        enc.setBuffer(kv.keys, offset: 0, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: total.dividedRoundingUp(by: 256), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodeElementwise(
        _ enc: any MTLComputeCommandEncoder, mode: ElementwiseParams.Mode,
        left: any MTLBuffer, right: any MTLBuffer, output: any MTLBuffer, count: Int
    ) {
        var ep = ElementwiseParams(count: UInt32(count), mode: mode.rawValue, rowLength: UInt32(count))
        enc.setComputePipelineState(context.pipeline(.elementwise))
        enc.setBuffer(left, offset: 0, index: 0)
        enc.setBuffer(right, offset: 0, index: 1)
        enc.setBuffer(output, offset: 0, index: 2)
        unsafe enc.setBytes(&ep, length: MemoryLayout<ElementwiseParams>.stride, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: count.dividedRoundingUp(by: 256), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodePostScale(
        _ enc: any MTLComputeCommandEncoder, buffer: any MTLBuffer, count: Int, scale: Float, softcap: Float
    ) {
        var sp = DFlash2ScaleParams(count: UInt32(count), scale: scale, softcap: softcap)
        enc.setComputePipelineState(postScalePSO)
        enc.setBuffer(buffer, offset: 0, index: 0)
        unsafe enc.setBytes(&sp, length: MemoryLayout<DFlash2ScaleParams>.stride, index: 1)
        enc.dispatchThreadgroups(
            MTLSize(width: count.dividedRoundingUp(by: 256), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func encodeTopK(
        _ enc: any MTLComputeCommandEncoder,
        logits: any MTLBuffer, outIdx: any MTLBuffer, outVal: any MTLBuffer, rows: Int, topK: Int
    ) {
        var tkp = DFlash2TopKParams(
            vocab: UInt32(model.target.architecture.vocabularySize), rows: UInt32(rows), topK: UInt32(topK))
        enc.setComputePipelineState(topKPSO)
        enc.setBuffer(logits, offset: 0, index: 0)
        enc.setBuffer(outIdx, offset: 0, index: 1)
        enc.setBuffer(outVal, offset: 0, index: 2)
        unsafe enc.setBytes(&tkp, length: MemoryLayout<DFlash2TopKParams>.stride, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }

    func fillConcat(
        tapArrays: [[Float]], startToken: Int, count: Int, dim: Int, into buf: any MTLBuffer
    ) {
        let tapCount = tapArrays.count
        let concatDim = dim * tapCount
        let eps = model.architecture.normEpsilon
        let dst = unsafe buf.contents().assumingMemoryBound(to: Float.self)
        for t in 0 ..< count {
            let srcTok = startToken + t
            let rowBase = t * concatDim
            for k in 0 ..< tapCount {
                let src = tapArrays[k]
                let srcBase = srcTok * dim
                let dstBase = rowBase + k * dim
                if let fcNorm = fcNormValues {
                    var sumSq: Float = 0
                    for c in 0 ..< dim {
                        let v = src[srcBase + c]
                        sumSq += v * v
                    }
                    let inv = 1.0 / (sumSq / Float(dim) + eps).squareRoot()
                    let gBase = k * dim
                    for c in 0 ..< dim { unsafe dst[dstBase + c] = src[srcBase + c] * inv * fcNorm[gBase + c] }
                } else {
                    for c in 0 ..< dim { unsafe dst[dstBase + c] = src[srcBase + c] }
                }
            }
        }
    }

    func fillBlockEmbeddings(
        anchorToken: Int, blockLen: Int, into buf: any MTLBuffer
    ) throws(EngineError) {
        let arr = try model.embedBlockFloats(anchorToken: anchorToken, blockLen: blockLen)
        arr.withUnsafeBytes { raw in
            _ = unsafe memcpy(buf.contents(), raw.baseAddress!, raw.count)
        }
    }

    func fillRotary(
        positions: [Int], heads: Int, headDim: Int, cos: any MTLBuffer, sin: any MTLBuffer
    ) {
        let half = headDim / 2
        let freqs = model.inverseFrequencies
        let cosPtr = unsafe cos.contents().assumingMemoryBound(to: Float.self)
        let sinPtr = unsafe sin.contents().assumingMemoryBound(to: Float.self)
        for (t, pos) in positions.enumerated() {
            let p = Float(pos)
            for h in 0 ..< heads {
                let base = (t * heads + h) * headDim
                for i in 0 ..< half {
                    let angle = p * freqs[i]
                    let c = cosf(angle)
                    let s = sinf(angle)
                    unsafe cosPtr[base + i] = c
                    unsafe sinPtr[base + i] = s
                    unsafe cosPtr[base + half + i] = c
                    unsafe sinPtr[base + half + i] = s
                }
            }
        }
    }
}
