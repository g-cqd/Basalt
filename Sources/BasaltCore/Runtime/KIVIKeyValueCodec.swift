/// Asymmetric 4-bit / 2-bit KV-cache codec following KIVI (Liu et al., ICML 2024) with
/// per-channel mean-centered local affine key quantization (arXiv:2612.03029, Dec 2026):
/// - **Keys** are quantised **per-channel** across aligned `groupSize = 32` ring-slot blocks after
///   subtracting the block's per-channel mean `mu_c` (which cancels in exact softmax and eliminates
///   persistent RoPE/k_proj-bias range waste on biased architectures like Qwen2.5), then restoring
///   `mu_c` in the block's exact offset (`offset = mu_c + min_centered`), while keeping any incomplete
///   tail block in a 32-slot exact FP16 residual window until the block fills.
/// - **Values** are quantised **per-token** across `groupSize = 32` head-dimension elements upon append.
struct KIVIKeyValueCodec: Sendable {
    static let groupSize = 32

    let shape: KeyValueCacheShape
    let bits: Int
    let valuesPerByte: Int
    let maxCode: Float
    let headGroups: Int
    let slotBlocks: Int

    init(shape: KeyValueCacheShape, bits: Int) {
        self.shape = shape
        self.bits = bits
        self.valuesPerByte = 8 / bits
        self.maxCode = Float((1 << bits) - 1)
        self.headGroups = shape.headDimension / Self.groupSize
        self.slotBlocks = (shape.capacity + Self.groupSize - 1) / Self.groupSize
    }

    var keyPackedByteCount: Int {
        shape.layerCount * shape.keyValueHeadCount * slotBlocks * shape.headDimension
            * (Self.groupSize / valuesPerByte)
    }

    var keyParamHalfCount: Int {
        shape.layerCount * shape.keyValueHeadCount * slotBlocks * shape.headDimension * 2
    }

    var keyResidualHalfCount: Int {
        shape.layerCount * shape.keyValueHeadCount * Self.groupSize * shape.headDimension
    }

    var keyResidualOwnerCount: Int {
        shape.layerCount * shape.keyValueHeadCount * Self.groupSize
    }

    var valuePackedByteCount: Int {
        shape.layerCount * shape.keyValueHeadCount * shape.capacity * (shape.headDimension / valuesPerByte)
    }

    var valueParamHalfCount: Int {
        shape.layerCount * shape.keyValueHeadCount * shape.capacity * headGroups * 2
    }

    /// Computes `(min, scale)` using exact mean-centered range (`v' = v - mu`), reducing float32/fp16
    /// catastrophic cancellation when a channel carries a large persistent offset (e.g. `mu = 40.0`,
    /// dynamic variation `±0.5`, arXiv:2612.03029)!
    @inline(__always)
    static func centeredMinScale(
        values: (Int) -> Float, count: Int, maxCode: Float
    ) -> (offset: Float16, scale: Float16) {
        var sum: Float = 0
        for i in 0 ..< count { sum += values(i) }
        let mu = sum / Float(Swift.max(count, 1))
        var lo = Float.infinity
        var hi = -Float.infinity
        for i in 0 ..< count {
            let centered = values(i) - mu
            if centered < lo { lo = centered }
            if centered > hi { hi = centered }
        }
        let span = Swift.max(hi - lo, 0)
        let offset16 = Float16(mu + lo)
        let exactHi = Float(Float16(mu + hi))
        let scale16 = Float16(Swift.max(exactHi - Float(offset16), span) / maxCode)
        return (offset16, scale16)
    }

    @inline(__always)
    private func packByte(_ codes: [UInt8], base: Int) -> UInt8 {
        if bits == 4 {
            return (codes[base] & 0x0F) | ((codes[base + 1] & 0x0F) << 4)
        }
        return (codes[base] & 0x03) | ((codes[base + 1] & 0x03) << 2)
            | ((codes[base + 2] & 0x03) << 4) | ((codes[base + 3] & 0x03) << 6)
    }

    @inline(__always)
    private func unpackCode(_ byte: UInt8, sub: Int) -> Float {
        bits == 4 ? Float((byte >> (sub * 4)) & 0x0F) : Float((byte >> (sub * 2)) & 0x03)
    }

    func scatterValues(
        _ values: [Float], into packed: inout MutableTensor, params: inout MutableTensor,
        span: KeyValueRingSpan
    ) {
        let heads = shape.keyValueHeadCount
        let dim = shape.headDimension
        let cap = shape.capacity
        let width = heads * dim
        let bytesPerHead = dim / valuesPerByte
        var codes = [UInt8](repeating: 0, count: Self.groupSize)
        packed.withMutableSpan(of: UInt8.self) { outBytes in
            params.withMutableSpan(of: Float16.self) { outParams in
                for token in 0 ..< span.count {
                    let slot = (span.start + token) % cap
                    for head in 0 ..< heads {
                        let basePlane = span.layer * heads + head
                        let srcRow = token * width + head * dim
                        let dstByteBase = (basePlane * cap + slot) * bytesPerHead
                        let dstParamBase = (basePlane * cap + slot) * headGroups * 2
                        for g in 0 ..< headGroups {
                            let gStart = srcRow + g * Self.groupSize
                            let (min16, scale16) = Self.centeredMinScale(
                                values: { values[gStart + $0] }, count: Self.groupSize,
                                maxCode: maxCode)
                            let minF = Float(min16)
                            let scaleF = Float(scale16)
                            let inv = scaleF > 0 ? 1 / scaleF : 0
                            outParams[dstParamBase + g * 2] = scale16
                            outParams[dstParamBase + g * 2 + 1] = min16
                            for i in 0 ..< Self.groupSize {
                                let q = ((values[gStart + i] - minF) * inv).rounded(.toNearestOrAwayFromZero)
                                codes[i] = UInt8(Swift.min(Swift.max(q, 0), maxCode))
                            }
                            let groupByteBase = dstByteBase + g * (Self.groupSize / valuesPerByte)
                            for b in 0 ..< (Self.groupSize / valuesPerByte) {
                                outBytes[groupByteBase + b] = packByte(codes, base: b * valuesPerByte)
                            }
                        }
                    }
                }
            }
        }
    }

    func scatterKeys(
        _ keys: [Float], into packed: inout MutableTensor, params: inout MutableTensor,
        residual: inout MutableTensor, owners: inout MutableTensor, span: KeyValueRingSpan
    ) {
        let heads = shape.keyValueHeadCount
        let dim = shape.headDimension
        let cap = shape.capacity
        let width = heads * dim
        var codes = [UInt8](repeating: 0, count: Self.groupSize)
        packed.withMutableSpan(of: UInt8.self) { outBytes in
            params.withMutableSpan(of: Float16.self) { outParams in
                residual.withMutableSpan(of: Float16.self) { resBuf in
                    owners.withMutableSpan(of: Int32.self) { ownBuf in
                        for token in 0 ..< span.count {
                            let slot = (span.start + token) % cap
                            let blk = slot / Self.groupSize
                            let inBlk = slot % Self.groupSize
                            let blkLen = Swift.min(Self.groupSize, cap - blk * Self.groupSize)
                            for head in 0 ..< heads {
                                let plane = span.layer * heads + head
                                let resBase = (plane * Self.groupSize + inBlk) * dim
                                let srcBase = token * width + head * dim
                                for c in 0 ..< dim { resBuf[resBase + c] = Float16(keys[srcBase + c]) }
                                ownBuf[plane * Self.groupSize + inBlk] = Int32(slot)
                                if inBlk + 1 == blkLen {
                                    flushKeyBlock(
                                        location: (plane: plane, blk: blk, blkLen: blkLen),
                                        resBuf: resBuf, outBytes: &outBytes, outParams: &outParams,
                                        codes: &codes)
                                    for s in 0 ..< blkLen { ownBuf[plane * Self.groupSize + s] = -1 }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func flushKeyBlock(
        location: (plane: Int, blk: Int, blkLen: Int), resBuf: borrowing MutableSpan<Float16>,
        outBytes: inout MutableSpan<UInt8>, outParams: inout MutableSpan<Float16>, codes: inout [UInt8]
    ) {
        let (plane, blk, blkLen) = location
        let dim = shape.headDimension
        let bytesPerChannel = Self.groupSize / valuesPerByte
        let blockByteBase = (plane * slotBlocks + blk) * dim * bytesPerChannel
        let blockParamBase = (plane * slotBlocks + blk) * dim * 2
        for c in 0 ..< dim {
            let (min16, scale16) = Self.centeredMinScale(
                values: { Float(resBuf[(plane * Self.groupSize + $0) * dim + c]) },
                count: blkLen, maxCode: maxCode)
            let minF = Float(min16)
            let scaleF = Float(scale16)
            let inv = scaleF > 0 ? 1 / scaleF : 0
            outParams[blockParamBase + c * 2] = scale16
            outParams[blockParamBase + c * 2 + 1] = min16
            for s in 0 ..< Self.groupSize {
                if s < blkLen {
                    let v = Float(resBuf[(plane * Self.groupSize + s) * dim + c])
                    let q = ((v - minF) * inv).rounded(.toNearestOrAwayFromZero)
                    codes[s] = UInt8(Swift.min(Swift.max(q, 0), maxCode))
                } else {
                    codes[s] = 0
                }
            }
            let chByteBase = blockByteBase + c * bytesPerChannel
            for b in 0 ..< bytesPerChannel {
                outBytes[chByteBase + b] = packByte(codes, base: b * valuesPerByte)
            }
        }
    }

    func gatherKeys(
        _ packed: MutableTensor, params: MutableTensor, residual: MutableTensor,
        owners: MutableTensor, window: KeyValueRingWindow, into destination: inout MutableTensor
    ) {
        let dim = shape.headDimension
        let cap = shape.capacity
        let plane = window.layer * shape.keyValueHeadCount + window.head
        let bytesPerChannel = Self.groupSize / valuesPerByte
        packed.withSpan(of: UInt8.self) { inBytes in
            params.withSpan(of: Float16.self) { inParams in
                residual.withSpan(of: Float16.self) { resBuf in
                    owners.withSpan(of: Int32.self) { ownBuf in
                        destination.withMutableSpan(of: Float.self) { out in
                            for pos in 0 ..< window.length {
                                let slot = (window.start + pos) % cap
                                let inBlk = slot % Self.groupSize
                                let dstRow = pos * dim
                                if ownBuf[plane * Self.groupSize + inBlk] == Int32(slot) {
                                    let resBase = (plane * Self.groupSize + inBlk) * dim
                                    for c in 0 ..< dim { out[dstRow + c] = Float(resBuf[resBase + c]) }
                                } else {
                                    let blk = slot / Self.groupSize
                                    let byteIdx = inBlk / valuesPerByte
                                    let subIdx = inBlk % valuesPerByte
                                    let blockByteBase = (plane * slotBlocks + blk) * dim * bytesPerChannel
                                    let blockParamBase = (plane * slotBlocks + blk) * dim * 2
                                    for c in 0 ..< dim {
                                        let scale = Float(inParams[blockParamBase + c * 2])
                                        let minVal = Float(inParams[blockParamBase + c * 2 + 1])
                                        let byte = inBytes[blockByteBase + c * bytesPerChannel + byteIdx]
                                        out[dstRow + c] = unpackCode(byte, sub: subIdx) * scale + minVal
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    func gatherValues(
        _ packed: MutableTensor, params: MutableTensor, window: KeyValueRingWindow,
        into destination: inout MutableTensor
    ) {
        let dim = shape.headDimension
        let cap = shape.capacity
        let length = window.length
        let plane = window.layer * shape.keyValueHeadCount + window.head
        let bytesPerHead = dim / valuesPerByte
        packed.withSpan(of: UInt8.self) { inBytes in
            params.withSpan(of: Float16.self) { inParams in
                destination.withMutableSpan(of: Float.self) { out in
                    for pos in 0 ..< length {
                        let slot = (window.start + pos) % cap
                        let byteBase = (plane * cap + slot) * bytesPerHead
                        let paramBase = (plane * cap + slot) * headGroups * 2
                        for g in 0 ..< headGroups {
                            let scale = Float(inParams[paramBase + g * 2])
                            let minVal = Float(inParams[paramBase + g * 2 + 1])
                            let gByteBase = byteBase + g * (Self.groupSize / valuesPerByte)
                            for i in 0 ..< Self.groupSize {
                                let c = g * Self.groupSize + i
                                let byte = inBytes[gByteBase + i / valuesPerByte]
                                out[c * length + pos] = unpackCode(byte, sub: i % valuesPerByte) * scale + minVal
                            }
                        }
                    }
                }
            }
        }
    }
}
