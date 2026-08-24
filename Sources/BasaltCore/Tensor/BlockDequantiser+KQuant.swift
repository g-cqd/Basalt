import Foundation

/// The K-quant super-block layouts, split from ``BlockDequantiser`` only to
/// keep either file readable.
///
/// All three share the same idea: 256 weights under one fp16 pair, subdivided
/// into sub-blocks with their own small scales, which is where the quality at
/// four and a half bits per weight comes from and also where every
/// re-implementation goes wrong.
extension BlockDequantiser {
    // MARK: - K-quant 256-weight super-blocks

    /// Unpacks one of the eight 6-bit scale/minimum pairs from a K-quant's
    /// twelve-byte scale field.
    ///
    /// The first four pairs are stored plainly in the low six bits of bytes 0-7;
    /// the last four are split, taking four bits from bytes 8-11 and two more
    /// from the top of bytes 0-7. This is `get_scale_min_k4` in `ggml-quants.c`
    /// and it is reproduced exactly, because an off-by-one in the packing shows
    /// up as a model that is fluent and subtly wrong rather than as a crash.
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

    /// `block_q3_K`: `{ uint8 hmask[32]; uint8 qs[64]; uint8 scales[12];
    /// half d; }`, 110 bytes.
    ///
    /// The only K-quant whose weight is assembled from two *planes* rather than
    /// from one field: two bits from `qs` and a third from a bitmask, and the
    /// third bit is subtractive — set means add nothing, clear means subtract
    /// four. Reading that mask the right way round matters more than usual,
    /// because inverting it leaves the magnitudes and the scales untouched and
    /// shifts every weight by one step.
    ///
    /// The sixteen 6-bit scales are packed across twelve bytes in a scheme of
    /// their own, unrelated to ``scaleAndMinimum(_:_:_:)``: four bits in the
    /// low nibbles of bytes 0-7 and the top two bits gathered from bytes 8-11.
    /// `ggml` unpacks it with four `uint32` masks, and that is reproduced here
    /// rather than rewritten byte-wise, so the two can be compared by eye.
    ///
    /// - Complexity: O(*n*), one pass.
    static func dequantiseQ3_K(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        let lowNibbles: UInt32 = 0x0f0f_0f0f
        let topPairs: UInt32 = 0x0303_0303
        for block in 0..<blocks {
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
                ((second >> 4) & lowNibbles) | (((third >> 6) & topPairs) << 4),
            ]
            /// The `is`-th 6-bit scale, as `ggml`'s `(const int8_t *)aux` reads it.
            func scale(_ index: Int) -> Float {
                let byte = UInt8(truncatingIfNeeded: unpacked[index / 4] >> (8 * (index % 4)))
                return d * Float(Int(Int8(bitPattern: byte)) - 32)
            }

            var out = block * 256
            var scaleIndex = 0
            var maskBit: UInt8 = 1
            for half in 0..<2 {
                var shift: UInt8 = 0
                for _ in 0..<4 {
                    for run in 0..<2 {
                        let dl = scale(scaleIndex)
                        scaleIndex += 1
                        for index in 0..<16 {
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

    /// `block_q4_K`: `{ half d; half dmin; uint8 scales[12]; uint8 qs[128]; }`,
    /// 144 bytes.
    ///
    /// Reconstruction is `d * scale * q - dmin * minimum`: unlike `Q4_0` the
    /// zero point is learned per sub-block, which is where most of the quality
    /// at 4.5 bits per weight comes from.
    static func dequantiseQ4_K(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 144
            let d = half(source, base)
            let dmin = half(source, base + 2)
            let scalesBase = base + 4
            let quantsBase = base + 16
            var out = block * 256
            for pair in 0..<4 {
                let (scaleLow, minimumLow) = scaleAndMinimum(pair * 2, source, scalesBase)
                let (scaleHigh, minimumHigh) = scaleAndMinimum(
                    pair * 2 + 1, source, scalesBase)
                let d1 = d * Float(scaleLow), m1 = dmin * Float(minimumLow)
                let d2 = d * Float(scaleHigh), m2 = dmin * Float(minimumHigh)
                let quants = quantsBase + pair * 32
                for index in 0..<32 {
                    let packed = byte(source, quants + index)
                    destination[out + index] = d1 * Float(packed & 0x0F) - m1
                    destination[out + 32 + index] = d2 * Float(packed >> 4) - m2
                }
                out += 64
            }
        }
    }

    /// `block_q5_K`: `Q4_K` plus a 32-byte plane holding each weight's fifth
    /// bit, 176 bytes.
    ///
    /// The high-bit plane is indexed by position within the 32-weight run and
    /// selected by a mask that steps two bits per 64-weight group — so the same
    /// byte serves all eight runs, which is why `u1`/`u2` shift rather than the
    /// pointer advancing.
    static func dequantiseQ5_K(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 176
            let d = half(source, base)
            let dmin = half(source, base + 2)
            let scalesBase = base + 4
            let highBase = base + 16
            let lowBase = base + 48
            var out = block * 256
            var maskLow: UInt8 = 1
            var maskHigh: UInt8 = 2
            for pair in 0..<4 {
                let (scaleLow, minimumLow) = scaleAndMinimum(pair * 2, source, scalesBase)
                let (scaleHigh, minimumHigh) = scaleAndMinimum(
                    pair * 2 + 1, source, scalesBase)
                let d1 = d * Float(scaleLow), m1 = dmin * Float(minimumLow)
                let d2 = d * Float(scaleHigh), m2 = dmin * Float(minimumHigh)
                let quants = lowBase + pair * 32
                for index in 0..<32 {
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

    /// `block_q6_K`: `{ uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d; }`,
    /// 210 bytes.
    ///
    /// Six bits per weight, assembled from a nibble plane and a two-bit plane,
    /// biased by -32, with a *signed* 8-bit scale per sixteen weights under one
    /// fp16. The output ordering interleaves in strides of 32 across a
    /// 128-weight half-block, which is the detail that makes a naive
    /// re-implementation produce plausible garbage.
    static func dequantiseQ6_K(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 210
            let d = half(source, base + 208)
            for part in 0..<2 {
                let low = base + part * 64
                let high = base + 128 + part * 32
                let scales = base + 192 + part * 8
                let out = block * 256 + part * 128
                for index in 0..<32 {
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

    // MARK: - MLX affine

    /// MLX's affine quantisation: `w = q * scale + bias`, with an fp16 scale
    /// and bias per group, both from planes stored beside the weights.
    ///
    /// Weights are packed low-order-first into 32-bit words, so at 4 bits a
    /// word holds eight consecutive weights with weight 0 in the low nibble.
    /// That is the opposite of `Q4_0`'s split-plane arrangement, and together
    /// with the separate scale tensors it is why an MLX 4-bit tensor and a GGUF
    /// one cannot share a kernel even though both are "4-bit".
    ///
    /// At the popular settings — 4 bits, group 64 — this is 4 bits of weight
    /// plus 4 bytes per 64 weights, exactly 4.5 bits per weight, which is the
    /// same true rate as GGUF's `Q4_0`.
    static func dequantiseMLXAffine(
        _ source: RawSpan,
        scales: RawSpan,
        biases: RawSpan,
        into destination: inout MutableSpan<Float>,
        bits: Int, groupSize: Int, groups: Int
    ) {
        let mask = UInt32((1 << bits) - 1)
        let packedBytesPerGroup = (groupSize * bits) / 8
        for group in 0..<groups {
            let base = group * packedBytesPerGroup
            let scale = half(scales, group * 2)
            let bias = half(biases, group * 2)
            let out = group * groupSize
            for index in 0..<groupSize {
                let bitOffset = index * bits
                let word = unsafe source.unsafeLoadUnaligned(
                    fromByteOffset: base + (bitOffset / 32) * 4, as: UInt32.self)
                let quant = (word >> UInt32(bitOffset % 32)) & mask
                destination[out + index] = Float(quant) * scale + bias
            }
        }
    }
}
