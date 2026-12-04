import BasaltCore
import Metal

/// Arena byte geometry and host-side scatter/gather for device-resident KIVI (`kivi4` / `kivi2`) caches,
/// matching `KIVIArena.h` byte-for-byte so compiled regions and host `append` / `read` share one layout.
enum MetalKIVILayout {
    static let groupSize = 32

    static func align16(_ n: Int) -> Int { (n + 15) & ~15 }

    struct Offsets: Sendable {
        let bits: Int
        let valuesPerByte: Int
        let maxCode: Float
        let headGroups: Int
        let slotBlocks: Int
        let totalPlanes: Int
        let bytesPerChan: Int
        let bytesPerValHead: Int
        let keyParamsOffset: Int
        let keyResidualOffset: Int
        let keyOwnerOffset: Int
        let keyArenaBytes: Int
        let valParamsOffset: Int
        let valArenaBytes: Int
    }

    struct Buffers {
        let shape: KeyValueCacheShape
        let offsets: Offsets
        let keys: any MTLBuffer
        let values: any MTLBuffer
    }

    static func offsets(of shape: KeyValueCacheShape, bits: Int) -> Offsets {
        let vpb = 8 / bits
        let dim = shape.headDimension
        let cap = shape.capacity
        let headGroups = dim / groupSize
        let slotBlocks = (cap + groupSize - 1) / groupSize
        let totalPlanes = shape.layerCount * shape.keyValueHeadCount
        let bytesPerChan = groupSize / vpb
        let bytesPerValHead = dim / vpb

        let kParamsOff = align16(totalPlanes * slotBlocks * dim * bytesPerChan)
        let kResOff = align16(kParamsOff + totalPlanes * slotBlocks * dim * 4)
        let kOwnOff = align16(kResOff + totalPlanes * groupSize * dim * 2)
        let kTotal = align16(kOwnOff + totalPlanes * groupSize * 4)

        let vParamsOff = align16(totalPlanes * cap * bytesPerValHead)
        let vTotal = align16(vParamsOff + totalPlanes * cap * headGroups * 4)

        return Offsets(
            bits: bits, valuesPerByte: vpb, maxCode: Float((1 << bits) - 1),
            headGroups: headGroups, slotBlocks: slotBlocks, totalPlanes: totalPlanes,
            bytesPerChan: bytesPerChan, bytesPerValHead: bytesPerValHead,
            keyParamsOffset: kParamsOff, keyResidualOffset: kResOff, keyOwnerOffset: kOwnOff,
            keyArenaBytes: kTotal, valParamsOffset: vParamsOff, valArenaBytes: vTotal)
    }

    static func resetOwners(in keyBuffer: any MTLBuffer, offsets: Offsets) {
        let count = offsets.totalPlanes * groupSize
        let ptr = unsafe keyBuffer.contents().advanced(by: offsets.keyOwnerOffset)
            .bindMemory(to: Int32.self, capacity: count)
        for i in 0 ..< count { unsafe ptr[i] = -1 }
    }

    static func scatter(
        keys: [Float], values: [Float], into buffers: Buffers, span: KeyValueRingSpan
    ) {
        let shape = buffers.shape
        let o = buffers.offsets
        let heads = shape.keyValueHeadCount
        let dim = shape.headDimension
        let cap = shape.capacity
        let width = heads * dim
        for tok in 0 ..< span.count {
            let slot = (span.start + tok) % cap
            let blk = slot / groupSize
            let inBlk = slot % groupSize
            let blkLen = Swift.min(groupSize, cap - blk * groupSize)
            for head in 0 ..< heads {
                let plane = span.layer * heads + head
                let rowBase = tok * width + head * dim
                writeKeyResidual(
                    keys, rowBase: rowBase, plane: plane, slot: slot, inBlk: inBlk, into: buffers)
                quantiseValueRow(
                    values, rowBase: rowBase, plane: plane, slot: slot, into: buffers)
                if inBlk + 1 == blkLen {
                    flushKeyBlock(plane: plane, blk: blk, blkLen: blkLen, into: buffers)
                }
            }
        }
        _ = o
    }

    private static func writeKeyResidual(
        _ keys: [Float], rowBase: Int, plane: Int, slot: Int, inBlk: Int, into b: Buffers
    ) {
        let dim = b.shape.headDimension
        let o = b.offsets
        let kRes = unsafe b.keys.contents().advanced(by: o.keyResidualOffset)
            .assumingMemoryBound(to: Float16.self)
        let kOwn = unsafe b.keys.contents().advanced(by: o.keyOwnerOffset)
            .assumingMemoryBound(to: Int32.self)
        let resOff = (plane * groupSize + inBlk) * dim
        for c in 0 ..< dim { unsafe kRes[resOff + c] = Float16(keys[rowBase + c]) }
        unsafe kOwn[plane * groupSize + inBlk] = Int32(slot)
    }

    private static func quantiseValueRow(
        _ values: [Float], rowBase: Int, plane: Int, slot: Int, into b: Buffers
    ) {
        let cap = b.shape.capacity
        let o = b.offsets
        let vBase = unsafe b.values.contents().assumingMemoryBound(to: UInt8.self)
        let vParams = unsafe b.values.contents().advanced(by: o.valParamsOffset)
            .assumingMemoryBound(to: Float16.self)
        for g in 0 ..< o.headGroups {
            let gStart = rowBase + g * groupSize
            let (min16, scale16) = minScale(values, start: gStart, count: groupSize, maxCode: o.maxCode)
            let minF = Float(min16)
            let scaleF = Float(scale16)
            let inv = scaleF > 0 ? 1 / scaleF : 0
            let pIdx = ((plane * cap + slot) * o.headGroups + g) * 2
            unsafe vParams[pIdx] = scale16
            unsafe vParams[pIdx + 1] = min16
            let dst = (plane * cap + slot) * o.bytesPerValHead + g * o.bytesPerChan
            for byteIdx in 0 ..< o.bytesPerChan {
                var packed: UInt8 = 0
                for s in 0 ..< o.valuesPerByte {
                    let q = ((values[gStart + byteIdx * o.valuesPerByte + s] - minF) * inv)
                        .rounded(.toNearestOrAwayFromZero)
                    packed |= UInt8(Swift.min(Swift.max(q, 0), o.maxCode)) << (s * o.bits)
                }
                unsafe vBase[dst + byteIdx] = packed
            }
        }
    }

    private static func flushKeyBlock(plane: Int, blk: Int, blkLen: Int, into b: Buffers) {
        let dim = b.shape.headDimension
        let o = b.offsets
        let kBase = unsafe b.keys.contents().assumingMemoryBound(to: UInt8.self)
        let kParams = unsafe b.keys.contents().advanced(by: o.keyParamsOffset)
            .assumingMemoryBound(to: Float16.self)
        let kRes = unsafe b.keys.contents().advanced(by: o.keyResidualOffset)
            .assumingMemoryBound(to: Float16.self)
        let kOwn = unsafe b.keys.contents().advanced(by: o.keyOwnerOffset)
            .assumingMemoryBound(to: Int32.self)
        let pBlkBase = (plane * o.slotBlocks + blk) * dim * 2
        let bBlkBase = (plane * o.slotBlocks + blk) * dim * o.bytesPerChan
        for c in 0 ..< dim {
            var sum: Float = 0
            for s in 0 ..< blkLen { sum += Float(unsafe kRes[(plane * groupSize + s) * dim + c]) }
            let mu = sum / Float(Swift.max(blkLen, 1))
            var lo = Float.infinity
            var hi = -Float.infinity
            for s in 0 ..< blkLen {
                let centered = Float(unsafe kRes[(plane * groupSize + s) * dim + c]) - mu
                if centered < lo { lo = centered }
                if centered > hi { hi = centered }
            }
            let min16 = Float16(mu + lo)
            let minF = Float(min16)
            let exactHi = Float(Float16(mu + hi))
            let scale16 = Float16(Swift.max(exactHi - minF, Swift.max(hi - lo, 0)) / o.maxCode)
            let scaleF = Float(scale16)
            let inv = scaleF > 0 ? 1 / scaleF : 0
            unsafe kParams[pBlkBase + c * 2] = scale16
            unsafe kParams[pBlkBase + c * 2 + 1] = min16
            for byteIdx in 0 ..< o.bytesPerChan {
                var packed: UInt8 = 0
                for sub in 0 ..< o.valuesPerByte {
                    let s = byteIdx * o.valuesPerByte + sub
                    guard s < blkLen else { continue }
                    let v = Float(unsafe kRes[(plane * groupSize + s) * dim + c])
                    let q = ((v - minF) * inv).rounded(.toNearestOrAwayFromZero)
                    packed |= UInt8(Swift.min(Swift.max(q, 0), o.maxCode)) << (sub * o.bits)
                }
                unsafe kBase[bBlkBase + c * o.bytesPerChan + byteIdx] = packed
            }
        }
        for s in 0 ..< blkLen { unsafe kOwn[plane * groupSize + s] = -1 }
    }

    private static func minScale(
        _ values: [Float], start: Int, count: Int, maxCode: Float
    ) -> (min: Float16, scale: Float16) {
        var sum: Float = 0
        for i in 0 ..< count { sum += values[start + i] }
        let mu = sum / Float(Swift.max(count, 1))
        var lo = Float.infinity
        var hi = -Float.infinity
        for i in 0 ..< count {
            let centered = values[start + i] - mu
            if centered < lo { lo = centered }
            if centered > hi { hi = centered }
        }
        let min16 = Float16(mu + lo)
        let exactHi = Float(Float16(mu + hi))
        return (min16, Float16(Swift.max(exactHi - Float(min16), Swift.max(hi - lo, 0)) / maxCode))
    }

    static func gather(
        _ planeKind: KeyValuePlane, from b: Buffers, window: KeyValueRingWindow,
        into destination: inout MutableTensor
    ) {
        switch planeKind {
            case .keys: gatherKeys(from: b, window: window, into: &destination)
            case .values: gatherValues(from: b, window: window, into: &destination)
        }
    }

    private static func gatherKeys(
        from b: Buffers, window: KeyValueRingWindow, into destination: inout MutableTensor
    ) {
        let dim = b.shape.headDimension
        let cap = b.shape.capacity
        let o = b.offsets
        let plane = window.layer * b.shape.keyValueHeadCount + window.head
        let mask = UInt8((1 << o.bits) - 1)
        let kBase = unsafe b.keys.contents().assumingMemoryBound(to: UInt8.self)
        let kParams = unsafe b.keys.contents().advanced(by: o.keyParamsOffset)
            .assumingMemoryBound(to: Float16.self)
        let kRes = unsafe b.keys.contents().advanced(by: o.keyResidualOffset)
            .assumingMemoryBound(to: Float16.self)
        let kOwn = unsafe b.keys.contents().advanced(by: o.keyOwnerOffset)
            .assumingMemoryBound(to: Int32.self)
        destination.withMutableSpan(of: Float.self) { out in
            for pos in 0 ..< window.length {
                let slot = (window.start + pos) % cap
                let inBlk = slot % groupSize
                let dstRow = pos * dim
                if unsafe kOwn[plane * groupSize + inBlk] == Int32(slot) {
                    let resOff = (plane * groupSize + inBlk) * dim
                    for c in 0 ..< dim { out[dstRow + c] = Float(unsafe kRes[resOff + c]) }
                } else {
                    let blk = slot / groupSize
                    let byteIdx = inBlk / o.valuesPerByte
                    let shift = (inBlk % o.valuesPerByte) * o.bits
                    let bBlkBase = (plane * o.slotBlocks + blk) * dim * o.bytesPerChan
                    let pBlkBase = (plane * o.slotBlocks + blk) * dim * 2
                    for c in 0 ..< dim {
                        let sc = Float(unsafe kParams[pBlkBase + c * 2])
                        let mn = Float(unsafe kParams[pBlkBase + c * 2 + 1])
                        let bv = unsafe kBase[bBlkBase + c * o.bytesPerChan + byteIdx]
                        out[dstRow + c] = Float((bv >> shift) & mask) * sc + mn
                    }
                }
            }
        }
    }

    private static func gatherValues(
        from b: Buffers, window: KeyValueRingWindow, into destination: inout MutableTensor
    ) {
        let cap = b.shape.capacity
        let length = window.length
        let o = b.offsets
        let plane = window.layer * b.shape.keyValueHeadCount + window.head
        let mask = UInt8((1 << o.bits) - 1)
        let vBase = unsafe b.values.contents().assumingMemoryBound(to: UInt8.self)
        let vParams = unsafe b.values.contents().advanced(by: o.valParamsOffset)
            .assumingMemoryBound(to: Float16.self)
        destination.withMutableSpan(of: Float.self) { out in
            for pos in 0 ..< length {
                let slot = (window.start + pos) % cap
                let bBase = (plane * cap + slot) * o.bytesPerValHead
                let pBase = (plane * cap + slot) * o.headGroups * 2
                for g in 0 ..< o.headGroups {
                    let sc = Float(unsafe vParams[pBase + g * 2])
                    let mn = Float(unsafe vParams[pBase + g * 2 + 1])
                    let gOff = bBase + g * o.bytesPerChan
                    for i in 0 ..< groupSize {
                        let c = g * groupSize + i
                        let bv = unsafe vBase[gOff + i / o.valuesPerByte]
                        let sh = (i % o.valuesPerByte) * o.bits
                        out[c * length + pos] = Float((bv >> sh) & mask) * sc + mn
                    }
                }
            }
        }
    }
}
