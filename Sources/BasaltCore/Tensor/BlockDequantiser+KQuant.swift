import Foundation

#if canImport(al_bundle)
    internal import al_bundle
#endif

/// The K-quant super-block layouts: 256 weights under one fp16 pair, subdivided into sub-blocks with their own small scales.
extension BlockDequantiser {
    /// `get_scale_min_k4` from `ggml-quants.c`, reproduced exactly: the first four 6-bit scale/minimum pairs are plain in the low six bits of bytes 0-7, the last four are split across bytes 8-11 and the top of bytes 0-7.
    @inline(__always)
    static func scaleAndMinimum(
        _ index: Int, _ source: RawSpan, _ base: Int
    ) -> (scale: Int, minimum: Int) {
        if index < 4 {
            let scale = Int(byte(source, base + index) & 63)
            let minimum = Int(byte(source, base + index + 4) & 63)
            return (scale, minimum)
        }
        let low = byte(source, base + index + 4)
        let scale = Int(low & 0x0F) | (Int(byte(source, base + index - 4) >> 6) << 4)
        let minimum = Int(low >> 4) | (Int(byte(source, base + index) >> 6) << 4)
        return (scale, minimum)
    }

    /// `block_q2_K`: `{ uint8 scales[16]; uint8 qs[64]; half d; half dmin; }`, 84 bytes. Two bits a weight, and the only K-quant whose sub-block scale and minimum are a plain nibble pair rather than a 6-bit packing — so ``scaleAndMinimum(_:_:_:)`` does not apply here. Reconstruction is `d * (sc & 0xF) * q - dmin * (sc >> 4)`.
    ///
    /// The walk order is load-bearing and is `ggml`'s: two 128-weight halves, each advancing `qs` by 32 bytes; within a half, four shifts of two bits, each consuming *two* scale bytes and emitting two runs of sixteen taken from `q[l]` and `q[l + 16]`. Sixteen scale bytes are exactly `2 halves x 4 shifts x 2 runs`. A transposed order still fills every output and still looks like text.
    static func dequantiseQ2_K(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 16_384 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_q2_k_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 84
            let scalesBase = base
            let quantsBase = base + 16
            let d = half(source, base + 80)
            let minimum = half(source, base + 82)

            var out = block * 256
            var scaleIndex = 0
            for half in 0 ..< 2 {
                var shift: UInt8 = 0
                for _ in 0 ..< 4 {
                    for run in 0 ..< 2 {
                        let packed = byte(source, scalesBase + scaleIndex)
                        scaleIndex += 1
                        let dl = d * Float(packed & 0x0F)
                        let ml = minimum * Float(packed >> 4)
                        for index in 0 ..< 16 {
                            let position = run * 16 + index
                            let quant = Int(
                                (byte(source, quantsBase + half * 32 + position) >> shift) & 3)
                            destination[out] = dl * Float(quant) - ml
                            out += 1
                        }
                    }
                    shift += 2
                }
            }
        }
    }

    /// `block_q3_K`: `{ uint8 hmask[32]; uint8 qs[64]; uint8 scales[12]; half d; }`, 110 bytes. The only K-quant assembled from two planes: two bits from `qs` and a third, subtractive bit from `hmask` (set = add nothing, clear = subtract four) — inverting the mask shifts every weight by one step rather than crashing. The sixteen 6-bit scales pack across the twelve `scales` bytes in a scheme unrelated to ``scaleAndMinimum(_:_:_:)``.
    static func dequantiseQ3_K(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 16_384 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_q3_k_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        let lowNibbles: UInt32 = 0x0f0f_0f0f
        let topPairs: UInt32 = 0x0303_0303
        for block in 0 ..< blocks {
            let base = block * 110
            let maskBase = base
            let quantsBase = base + 32
            let scalesBase = base + 96
            let d = half(source, base + 108)

            let first = word(source, scalesBase)
            let second = word(source, scalesBase + 4)
            let third = word(source, scalesBase + 8)
            let unpacked: [UInt32] = [
                (first & lowNibbles) | (((third >> 0) & topPairs) << 4),
                (second & lowNibbles) | (((third >> 2) & topPairs) << 4),
                ((first >> 4) & lowNibbles) | (((third >> 4) & topPairs) << 4),
                ((second >> 4) & lowNibbles) | (((third >> 6) & topPairs) << 4)
            ]
            /// The `is`-th 6-bit scale, as `ggml`'s `(const int8_t *)aux` reads it.
            func scale(_ index: Int) -> Float {
                let byte = UInt8(truncatingIfNeeded: unpacked[index / 4] >> (8 * (index % 4)))
                return d * Float(Int(Int8(bitPattern: byte)) - 32)
            }

            var out = block * 256
            var scaleIndex = 0
            var maskBit: UInt8 = 1
            for half in 0 ..< 2 {
                var shift: UInt8 = 0
                for _ in 0 ..< 4 {
                    for run in 0 ..< 2 {
                        let dl = scale(scaleIndex)
                        scaleIndex += 1
                        for index in 0 ..< 16 {
                            let position = run * 16 + index
                            let low = Int(
                                (byte(source, quantsBase + half * 32 + position) >> shift) & 3)
                            let high = byte(source, maskBase + position) & maskBit
                            destination[out] = dl * Float(low - (high != 0 ? 0 : 4))
                            out += 1
                        }
                    }
                    shift += 2
                    maskBit <<= 1
                }
            }
        }
    }

    /// `block_q4_K`: `{ half d; half dmin; uint8 scales[12]; uint8 qs[128]; }`, 144 bytes. Reconstruction is `d * scale * q - dmin * minimum`: unlike `Q4_0` the zero point is learned per sub-block.
    static func dequantiseQ4_K(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 16_384 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_q4_k_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 144
            let d = half(source, base)
            let dmin = half(source, base + 2)
            let scalesBase = base + 4
            let quantsBase = base + 16
            var out = block * 256
            for pair in 0 ..< 4 {
                let (scaleLow, minimumLow) = scaleAndMinimum(pair * 2, source, scalesBase)
                let (scaleHigh, minimumHigh) = scaleAndMinimum(
                    pair * 2 + 1, source, scalesBase)
                let d1 = d * Float(scaleLow)
                let m1 = dmin * Float(minimumLow)
                let d2 = d * Float(scaleHigh)
                let m2 = dmin * Float(minimumHigh)
                let quants = quantsBase + pair * 32
                for index in 0 ..< 32 {
                    let packed = byte(source, quants + index)
                    destination[out + index] = d1 * Float(packed & 0x0F) - m1
                    destination[out + 32 + index] = d2 * Float(packed >> 4) - m2
                }
                out += 64
            }
        }
    }

    /// `block_q5_K`: `Q4_K` plus a 32-byte plane holding each weight's fifth bit, 176 bytes. The high-bit plane is indexed by position within the 32-weight run and selected by a mask stepping two bits per 64-weight group, so the same byte serves all eight runs (hence the mask shifts rather than the pointer advancing).
    static func dequantiseQ5_K(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 16_384 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_q5_k_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 176
            let d = half(source, base)
            let dmin = half(source, base + 2)
            let scalesBase = base + 4
            let highBase = base + 16
            let lowBase = base + 48
            var out = block * 256
            var maskLow: UInt8 = 1
            var maskHigh: UInt8 = 2
            for pair in 0 ..< 4 {
                let (scaleLow, minimumLow) = scaleAndMinimum(pair * 2, source, scalesBase)
                let (scaleHigh, minimumHigh) = scaleAndMinimum(
                    pair * 2 + 1, source, scalesBase)
                let d1 = d * Float(scaleLow)
                let m1 = dmin * Float(minimumLow)
                let d2 = d * Float(scaleHigh)
                let m2 = dmin * Float(minimumHigh)
                let quants = lowBase + pair * 32
                for index in 0 ..< 32 {
                    let packed = byte(source, quants + index)
                    let high = byte(source, highBase + index)
                    let lowBit: Float = (high & maskLow) != 0 ? 16 : 0
                    let highBit: Float = (high & maskHigh) != 0 ? 16 : 0
                    destination[out + index] = d1 * (Float(packed & 0x0F) + lowBit) - m1
                    destination[out + 32 + index] = d2 * (Float(packed >> 4) + highBit) - m2
                }
                out += 64
                maskLow <<= 2
                maskHigh <<= 2
            }
        }
    }

    /// `block_q6_K`: `{ uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d; }`, 210 bytes, biased by -32. Output ordering interleaves in strides of 32 across a 128-weight half-block — the detail a naive re-implementation gets wrong.
    static func dequantiseQ6_K(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 16_384 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_q6_k_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 210
            let d = half(source, base + 208)
            for part in 0 ..< 2 {
                let low = base + part * 64
                let high = base + 128 + part * 32
                let scales = base + 192 + part * 8
                let out = block * 256 + part * 128
                for index in 0 ..< 32 {
                    let group = index / 16
                    let lowByte0 = byte(source, low + index)
                    let lowByte1 = byte(source, low + 32 + index)
                    let highByte = byte(source, high + index)
                    let q1 = Int(lowByte0 & 0x0F) | (Int((highByte >> 0) & 3) << 4)
                    let q2 = Int(lowByte1 & 0x0F) | (Int((highByte >> 2) & 3) << 4)
                    let q3 = Int(lowByte0 >> 4) | (Int((highByte >> 4) & 3) << 4)
                    let q4 = Int(lowByte1 >> 4) | (Int((highByte >> 6) & 3) << 4)
                    let s0 = Float(Int8(bitPattern: byte(source, scales + group)))
                    let s1 = Float(Int8(bitPattern: byte(source, scales + group + 2)))
                    let s2 = Float(Int8(bitPattern: byte(source, scales + group + 4)))
                    let s3 = Float(Int8(bitPattern: byte(source, scales + group + 6)))
                    destination[out + index] = d * s0 * Float(q1 - 32)
                    destination[out + 32 + index] = d * s1 * Float(q2 - 32)
                    destination[out + 64 + index] = d * s2 * Float(q3 - 32)
                    destination[out + 96 + index] = d * s3 * Float(q4 - 32)
                }
            }
        }
    }

    /// `w = q * scale + bias`. Weights are packed low-order-first into 32-bit words (at 4 bits, weight 0 is the low nibble) — the opposite of `Q4_0`'s split-plane arrangement, which is why an MLX 4-bit tensor and a GGUF one cannot share a kernel.
    static func dequantiseMLXAffine(
        _ source: RawSpan,
        scales: RawSpan,
        biases: RawSpan,
        into destination: inout MutableSpan<Float>,
        layout: (bits: Int, groupSize: Int, groups: Int)
    ) {
        let (bits, groupSize, groups) = layout
        let mask = UInt32((1 << bits) - 1)
        let packedBytesPerGroup = (groupSize * bits) / 8
        for group in 0 ..< groups {
            let base = group * packedBytesPerGroup
            let scale = half(scales, group * 2)
            let bias = half(biases, group * 2)
            let out = group * groupSize
            for index in 0 ..< groupSize {
                let bitOffset = index * bits
                let word = unsafe source.unsafeLoadUnaligned(
                    fromByteOffset: base + (bitOffset / 32) * 4, as: UInt32.self)
                let quant = (word >> UInt32(bitOffset % 32)) & mask
                destination[out + index] = Float(quant) * scale + bias
            }
        }
    }
}
