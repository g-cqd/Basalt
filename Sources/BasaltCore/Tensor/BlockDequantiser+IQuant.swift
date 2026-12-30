#if canImport(al_bundle)
    internal import al_bundle
#endif

/// The lattice-codebook super-blocks, `IQ2_S` through `IQ4_XS`. Unlike a K-quant (arithmetic on its own bits), an i-quant weight is a lookup into an offline-fitted table, so nothing in a block can be checked against anything else in it — which is why ``IQuantDequantiserTests`` compares bit patterns against `ggml`'s own output rather than asserting properties. The regularity most likely to be got backwards: the *sign bytes of `IQ2_S` live inside `qs`* (64 bytes = 32 indices + 32 signs), so a reader that treats `qs` as 64 indices decodes the second half of every super-block as noise.
extension BlockDequantiser {
    @inline(__always)
    static func word(_ source: RawSpan, _ offset: Int) -> UInt32 {
        UInt32(
            littleEndian: unsafe source.unsafeLoadUnaligned(
                fromByteOffset: offset, as: UInt32.self))
    }

    @inline(__always)
    static func halfWord(_ source: RawSpan, _ offset: Int) -> UInt16 {
        UInt16(
            littleEndian: unsafe source.unsafeLoadUnaligned(
                fromByteOffset: offset, as: UInt16.self))
    }

    /// A multiplication by `±1` rather than a negation, matching `ggml`: the two differ at zero magnitude (product gives `-0.0`), and golden vectors are compared bit for bit.
    @inline(__always)
    static func signed(_ magnitude: Float, _ signs: UInt8, _ lane: Int) -> Float {
        magnitude * (IQuantCodebook.isNegative(signs, lane) ? -1 : 1)
    }

    /// `block_iq2_s`: `{ half d; uint8 qs[64]; uint8 qh[8]; uint8 scales[8]; }`, 82 bytes. Scale is a nibble per sixteen weights read as `(s + 0.5)/4` of the fp16 — an offset quantiser, so a zero nibble is still a non-zero scale.
    static func dequantiseIQ2_S(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0 ..< blocks {
            let base = block * 82
            let d = half(source, base)
            let quantsBase = base + 2
            let signsBase = base + 2 + 32
            let highBase = base + 66
            let scalesBase = base + 74
            var out = block * 256
            for group in 0 ..< 8 {
                let packedScale = byte(source, scalesBase + group)
                let low = d * (0.5 + Float(packedScale & 0x0F)) * 0.25
                let high = d * (0.5 + Float(packedScale >> 4)) * 0.25
                let highBits = Int(byte(source, highBase + group))
                for quarter in 0 ..< 4 {
                    let scale = quarter < 2 ? low : high
                    let index =
                        Int(byte(source, quantsBase + group * 4 + quarter))
                        | ((highBits << (8 - 2 * quarter)) & 0x300)
                    let point = IQuantCodebook.iq2sGrid[index]
                    let signs = byte(source, signsBase + group * 4 + quarter)
                    for lane in 0 ..< 8 {
                        destination[out + lane] = signed(
                            scale * IQuantCodebook.lane(point, lane), signs, lane)
                    }
                    out += 8
                }
            }
        }
    }

    /// `block_iq3_xxs`: `{ half d; uint8 qs[96]; }`, 98 bytes. `qs` is 64 lattice indices followed by eight 32-bit words, each carrying four seven-bit sign codes plus the group's four-bit scale in its top nibble (the eighth sign is implied, see ``IQuantCodebook/signExpansion``).
    static func dequantiseIQ3_XXS(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0 ..< blocks {
            let base = block * 98
            let d = half(source, base)
            let quantsBase = base + 2
            let codesBase = base + 2 + 64
            var out = block * 256
            for group in 0 ..< 8 {
                let code = word(source, codesBase + group * 4)
                let scale = d * (0.5 + Float(code >> 28)) * 0.5
                for quarter in 0 ..< 4 {
                    let signs = IQuantCodebook.signExpansion[Int((code >> (7 * quarter)) & 127)]
                    let first = IQuantCodebook.iq3xxsGrid[
                        Int(byte(source, quantsBase + group * 8 + quarter * 2))]
                    let second = IQuantCodebook.iq3xxsGrid[
                        Int(byte(source, quantsBase + group * 8 + quarter * 2 + 1))]
                    for lane in 0 ..< 4 {
                        destination[out + lane] = signed(
                            scale * IQuantCodebook.lane(first, lane), signs, lane)
                        destination[out + 4 + lane] = signed(
                            scale * IQuantCodebook.lane(second, lane), signs, lane + 4)
                    }
                    out += 8
                }
            }
        }
    }

    /// `block_iq3_s`: `{ half d; uint8 qs[64]; uint8 qh[8]; uint8 signs[32]; uint8 scales[4]; }`, 110 bytes. Scale is a nibble per *sixty-four* weights, a plain odd integer `1 + 2s` — unlike the offset form `IQ2_S`/`IQ3_XXS` use.
    static func dequantiseIQ3_S(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0 ..< blocks {
            let base = block * 110
            let d = half(source, base)
            let quantsBase = base + 2
            let highBase = base + 66
            let signsBase = base + 74
            let scalesBase = base + 106
            var out = block * 256
            for group in 0 ..< 8 {
                let packedScale = byte(source, scalesBase + group / 2)
                let nibble = group % 2 == 0 ? packedScale & 0x0F : packedScale >> 4
                let scale = d * Float(1 + 2 * Int(nibble))
                let highBits = Int(byte(source, highBase + group))
                for quarter in 0 ..< 4 {
                    let pair = quantsBase + group * 8 + quarter * 2
                    let first = IQuantCodebook.iq3sGrid[
                        Int(byte(source, pair)) | ((highBits << (8 - 2 * quarter)) & 256)]
                    let second = IQuantCodebook.iq3sGrid[
                        Int(byte(source, pair + 1)) | ((highBits << (7 - 2 * quarter)) & 256)]
                    let signs = byte(source, signsBase + group * 4 + quarter)
                    for lane in 0 ..< 4 {
                        destination[out + lane] = signed(
                            scale * IQuantCodebook.lane(first, lane), signs, lane)
                        destination[out + 4 + lane] = signed(
                            scale * IQuantCodebook.lane(second, lane), signs, lane + 4)
                    }
                    out += 8
                }
            }
        }
    }

    /// `block_iq4_nl`: `{ half d; uint8 qs[16]; }`, 18 bytes (32 weights). Identical layout to `q4_0`
    /// (low nibbles = weights `0..<16`, high nibbles = weights `16..<32`), but each 4-bit nibble indexes
    /// the 16 non-uniform bell-fitted `nonLinearLevels` (`kvalues_iq4nl`) instead of linear `q - 8`.
    static func dequantiseIQ4_NL(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        #if canImport(al_bundle)
            if blocks > 0, blocks <= 131_072 {
                let ok: Bool = source.withUnsafeBytes { sRaw in
                    destination.withUnsafeMutableBufferPointer { dBuf in
                        guard let sPtr = unsafe sRaw.baseAddress?.assumingMemoryBound(to: UInt8.self),
                            let dPtr = dBuf.baseAddress
                        else { return false }
                        var outLen = 0
                        return unsafe al_basalt_dequant_iq4_nl_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 18
            let d = half(source, base)
            let quants = base + 2
            let out = block * 32
            for index in 0 ..< 16 {
                let nibbles = byte(source, quants + index)
                destination[out + index] =
                    d * Float(IQuantCodebook.nonLinearLevels[Int(nibbles & 0x0F)])
                destination[out + 16 + index] =
                    d * Float(IQuantCodebook.nonLinearLevels[Int(nibbles >> 4)])
            }
        }
    }

    /// `block_iq4_xs`: `{ half d; uint16 scales_h; uint8 scales_l[4]; uint8 qs[128]; }`, 136 bytes. No lattice or signs — a nibble per weight indexes sixteen non-uniformly spaced levels. The six-bit scale per 32 weights splits across two fields (four bits low, two high) and is biased by 32, like `Q6_K`'s.
    static func dequantiseIQ4_XS(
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
                        return unsafe al_basalt_dequant_iq4_xs_f32(
                            sPtr, sRaw.count, dPtr, dBuf.count, &outLen, blocks) == 1
                    }
                }
                if ok { return }
            }
        #endif
        for block in 0 ..< blocks {
            let base = block * 136
            let d = half(source, base)
            let highScales = Int(halfWord(source, base + 2))
            let lowBase = base + 4
            let quantsBase = base + 8
            for group in 0 ..< 8 {
                let packed = byte(source, lowBase + group / 2)
                let low = Int((packed >> UInt8(4 * (group % 2))) & 0x0F)
                let level = low | (((highScales >> (2 * group)) & 3) << 4)
                let scale = d * Float(level - 32)
                let quants = quantsBase + group * 16
                let out = block * 256 + group * 32
                for index in 0 ..< 16 {
                    let nibbles = byte(source, quants + index)
                    destination[out + index] =
                        scale * Float(IQuantCodebook.nonLinearLevels[Int(nibbles & 0x0F)])
                    destination[out + 16 + index] =
                        scale * Float(IQuantCodebook.nonLinearLevels[Int(nibbles >> 4)])
                }
            }
        }
    }
}
