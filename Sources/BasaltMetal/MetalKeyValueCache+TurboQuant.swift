import AemiKernels
import AemiVector
import BasaltCore
import Metal

/// Arena byte geometry and host-side scatter/gather for device-resident TurboQuant (`tq4` / `tq2`) caches,
/// matching `kv_append_tq4` / `kv_append_tq2` and `attention_split_tq4` / `attention_split_tq2` byte-for-byte.
enum MetalTurboQuantLayout {
    static func align16(_ n: Int) -> Int { (n + 15) & ~15 }

    struct Offsets: Sendable {
        let bits: Int
        let valuesPerByte: Int
        let totalPlanes: Int
        let bytesPerSlot: Int
        let scalesOffset: Int
        let arenaBytes: Int
    }

    struct Buffers {
        let shape: KeyValueCacheShape
        let offsets: Offsets
        let keys: any MTLBuffer
        let values: any MTLBuffer
    }

    static func offsets(of shape: KeyValueCacheShape, bits: Int) -> Offsets {
        let vpb = 8 / bits
        let totalPlanes = shape.layerCount * shape.keyValueHeadCount
        let bytesPerSlot = shape.headDimension / vpb
        let scalesOff = align16(totalPlanes * shape.capacity * bytesPerSlot)
        let total = align16(scalesOff + totalPlanes * shape.capacity * 2)
        return Offsets(
            bits: bits, valuesPerByte: vpb, totalPlanes: totalPlanes,
            bytesPerSlot: bytesPerSlot, scalesOffset: scalesOff, arenaBytes: total)
    }

    @inline(__always)
    private static func rademacher(_ i: Int) -> Float {
        var x = (UInt32(i) &* 0x9E37_79B9) ^ 0x5451_4B56
        x = (x ^ (x >> 16)) &* 0x85EB_CA6B
        x = (x ^ (x >> 13)) &* 0xC2B2_AE35
        x ^= (x >> 16)
        return (x & 1) == 0 ? 1.0 : -1.0
    }

    private static func whtInPlace(_ buf: inout [Float]) {
        let n = buf.count
        let inv = 1.0 / Float(n).squareRoot()
        buf.withUnsafeMutableBufferPointer { ptr in
            guard let base = ptr.baseAddress else { return }
            unsafe AemiKernels.whtBlockFloat(base, block: n, invSqrtBlock: inv)
        }
    }

    static func scatter(
        keys: [Float], values: [Float], into buffers: Buffers, span: KeyValueRingSpan
    ) {
        let dim = buffers.shape.headDimension
        let heads = buffers.shape.keyValueHeadCount
        let cap = buffers.shape.capacity
        let off = buffers.offsets
        guard let cb = try? BetaLloydMaxCodebook.make(bits: off.bits, dimension: dim) else { return }

        let signs = (0 ..< dim).map { rademacher($0) }
        let kRawPtr = unsafe buffers.keys.contents().assumingMemoryBound(to: UInt8.self)
        let kScPtr = unsafe buffers.keys.contents().advanced(by: off.scalesOffset)
            .assumingMemoryBound(to: Float16.self)
        let vRawPtr = unsafe buffers.values.contents().assumingMemoryBound(to: UInt8.self)
        let vScPtr = unsafe buffers.values.contents().advanced(by: off.scalesOffset)
            .assumingMemoryBound(to: Float16.self)

        func encodeOne(
            _ src: [Float], rowOffset: Int, codesDst: UnsafeMutablePointer<UInt8>,
            scaleDst: UnsafeMutablePointer<Float16>, slotIndex: Int
        ) {
            var normSq: Float = 0
            for i in 0 ..< dim {
                let v = src[rowOffset + i]
                normSq += v * v
            }
            let norm = normSq.squareRoot()
            let packedBase = slotIndex * off.bytesPerSlot
            guard norm > 1e-12 else {
                for b in 0 ..< off.bytesPerSlot { unsafe codesDst[packedBase + b] = 0 }
                unsafe scaleDst[slotIndex] = 0
                return
            }
            let inv = 1.0 / norm
            var rot = [Float](repeating: 0, count: dim)
            for i in 0 ..< dim { rot[i] = src[rowOffset + i] * inv * signs[i] }
            whtInPlace(&rot)
            var codes = [UInt8](repeating: 0, count: dim)
            var align: Float = 0
            for i in 0 ..< dim {
                let c = cb.encodeScalar(rot[i])
                codes[i] = UInt8(c)
                align += rot[i] * cb.centroids[c]
            }
            if off.bits == 4 {
                for b in 0 ..< off.bytesPerSlot {
                    unsafe codesDst[packedBase + b] = (codes[b * 2] & 0x0F) | ((codes[b * 2 + 1] & 0x0F) << 4)
                }
            } else {
                for b in 0 ..< off.bytesPerSlot {
                    let i = b * 4
                    unsafe codesDst[packedBase + b] =
                        (codes[i] & 3) | ((codes[i + 1] & 3) << 2)
                        | ((codes[i + 2] & 3) << 4) | ((codes[i + 3] & 3) << 6)
                }
            }
            unsafe scaleDst[slotIndex] = Float16(norm / max(align, 1e-6))
        }

        let width = heads * dim
        for tok in 0 ..< span.count {
            let slot = (span.start + tok) % cap
            for h in 0 ..< heads {
                let plane = span.layer * heads + h
                let slotIndex = plane * cap + slot
                let rowOffset = tok * width + h * dim
                unsafe encodeOne(keys, rowOffset: rowOffset, codesDst: kRawPtr, scaleDst: kScPtr, slotIndex: slotIndex)
                unsafe encodeOne(
                    values, rowOffset: rowOffset, codesDst: vRawPtr, scaleDst: vScPtr, slotIndex: slotIndex)
            }
        }
    }

    static func gather(
        _ plane: KeyValuePlane, from buffers: Buffers, window: KeyValueRingWindow, into destination: inout MutableTensor
    ) {
        let dim = buffers.shape.headDimension
        let cap = buffers.shape.capacity
        let off = buffers.offsets
        guard let cb = try? BetaLloydMaxCodebook.make(bits: off.bits, dimension: dim) else { return }

        let signs = (0 ..< dim).map { rademacher($0) }
        let buf = (plane == .keys) ? buffers.keys : buffers.values
        let codePtr = unsafe buf.contents().assumingMemoryBound(to: UInt8.self)
        let scPtr = unsafe buf.contents().advanced(by: off.scalesOffset).assumingMemoryBound(to: Float16.self)
        let planeIdx = window.layer * buffers.shape.keyValueHeadCount + window.head

        destination.withMutableSpan(of: Float.self) { dst in
            var vec = [Float](repeating: 0, count: dim)
            for pos in 0 ..< window.length {
                let slot = (window.start + pos) % cap
                let slotIndex = planeIdx * cap + slot
                let scale = Float(unsafe scPtr[slotIndex])
                let packedBase = slotIndex * off.bytesPerSlot
                if off.bits == 4 {
                    for b in 0 ..< off.bytesPerSlot {
                        let byte = unsafe codePtr[packedBase + b]
                        vec[b * 2] = cb.centroids[Int(byte & 0x0F)] * scale
                        vec[b * 2 + 1] = cb.centroids[Int((byte >> 4) & 0x0F)] * scale
                    }
                } else {
                    for b in 0 ..< off.bytesPerSlot {
                        let byte = unsafe codePtr[packedBase + b]
                        let i = b * 4
                        vec[i] = cb.centroids[Int(byte & 3)] * scale
                        vec[i + 1] = cb.centroids[Int((byte >> 2) & 3)] * scale
                        vec[i + 2] = cb.centroids[Int((byte >> 4) & 3)] * scale
                        vec[i + 3] = cb.centroids[Int((byte >> 6) & 3)] * scale
                    }
                }
                whtInPlace(&vec)
                if plane == .keys {
                    let dstBase = pos * dim
                    for i in 0 ..< dim { dst[dstBase + i] = vec[i] * signs[i] }
                } else {
                    for i in 0 ..< dim { dst[i * window.length + pos] = vec[i] * signs[i] }
                }
            }
        }
    }
}
