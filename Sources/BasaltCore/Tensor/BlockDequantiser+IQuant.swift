/// The lattice-codebook super-blocks, `IQ2_S` through `IQ4_XS`.
///
/// **Why these are here at all.** The package declined the i-quants on the
/// grounds that they decode slowly and that their advantage lies below three
/// bits, where a 16 GiB machine is bound by its KV cache rather than by its
/// weights. That reasoning holds for choosing a quantisation and says nothing
/// about reading one: a file quantised this way is quantised this way, and a
/// checkpoint whose 720 tensors are 143 `IQ2_S`, 49 `IQ3_S`, 15 `IQ3_XXS` and
/// three `IQ4_XS` does not load at all without them. `IQ2_M` — the label on the
/// file — is not a `ggml_type`; it is a *recipe* that mixes these four with
/// `Q3_K` and `Q4_K`, which is why implementing "IQ2_M" means implementing five
/// decoders and no type of that name exists.
///
/// **What makes them different from a K-quant.** A K-quant weight is arithmetic
/// on its own bits. An i-quant weight is a *lookup*: groups of four or eight
/// weights share one index into a table of lattice points fitted offline to the
/// distribution of real transformer weights, and the bits in the file are that
/// index, a sign pattern, and a scale. Nothing in a block can be checked against
/// anything else in the block, so there is no arrangement of the arithmetic that
/// is self-evidently right and none that fails loudly when it is wrong. That is
/// the whole reason ``IQuantDequantiserTests`` compares bit patterns against
/// `ggml`'s own output rather than asserting properties.
///
/// The one structural regularity worth naming, because it is the thing most
/// likely to be got backwards: the *sign bytes of `IQ2_S` live inside `qs`*. The
/// field is 64 bytes for 32 lattice indices, and the second 32 bytes are signs.
/// A reader that treats `qs` as 64 indices decodes the first half of every
/// super-block correctly and the second half as noise.
extension BlockDequantiser {
    /// Reads a little-endian `UInt32` from an arbitrary byte offset.
    @inline(__always)
    static func word(_ source: RawSpan, _ offset: Int) -> UInt32 {
        UInt32(
            littleEndian: unsafe source.unsafeLoadUnaligned(
                fromByteOffset: offset, as: UInt32.self))
    }

    /// Reads a little-endian `UInt16` from an arbitrary byte offset.
    @inline(__always)
    static func halfWord(_ source: RawSpan, _ offset: Int) -> UInt16 {
        UInt16(
            littleEndian: unsafe source.unsafeLoadUnaligned(
                fromByteOffset: offset, as: UInt16.self))
    }

    /// Applies a sign byte's bit `lane` to a magnitude.
    ///
    /// Written as a multiplication by `±1` rather than as a negation because
    /// that is what `ggml` writes, and the two differ for a zero magnitude: the
    /// product carries the sign, so a lattice point of zero under a negative
    /// sign is `-0.0`. No i-quant lattice contains a zero, so today the two
    /// agree — but the golden vectors are compared bit for bit, and matching
    /// `ggml`'s expression is cheaper than proving it can never matter.
    @inline(__always)
    static func signed(_ magnitude: Float, _ signs: UInt8, _ lane: Int) -> Float {
        magnitude * (IQuantCodebook.isNegative(signs, lane) ? -1 : 1)
    }

    // MARK: - IQ2_S

    /// `block_iq2_s`: `{ half d; uint8 qs[64]; uint8 qh[8]; uint8 scales[8]; }`,
    /// 82 bytes — 2.5625 bits per weight.
    ///
    /// Each 32-weight group holds four lattice indices; each index is eight bits
    /// from `qs` plus two more from `qh`, reaching a 1024-point table of eight
    /// values. The scale is a nibble per sixteen weights, read as `(s + 0.5)/4`
    /// of the super-block's fp16 — an offset quantiser, so a nibble of zero is
    /// still a non-zero scale and dropping the `0.5` would not be visible as a
    /// dead block.
    ///
    /// - Complexity: O(*n*), one dependent load per eight weights.
    static func dequantiseIQ2_S(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 82
            let d = half(source, base)
            let quantsBase = base + 2
            let signsBase = base + 2 + 32
            let highBase = base + 66
            let scalesBase = base + 74
            var out = block * 256
            for group in 0..<8 {
                let packedScale = byte(source, scalesBase + group)
                let low = d * (0.5 + Float(packedScale & 0x0F)) * 0.25
                let high = d * (0.5 + Float(packedScale >> 4)) * 0.25
                let highBits = Int(byte(source, highBase + group))
                for quarter in 0..<4 {
                    let scale = quarter < 2 ? low : high
                    let index =
                        Int(byte(source, quantsBase + group * 4 + quarter))
                        | ((highBits << (8 - 2 * quarter)) & 0x300)
                    let point = IQuantCodebook.iq2sGrid[index]
                    let signs = byte(source, signsBase + group * 4 + quarter)
                    for lane in 0..<8 {
                        destination[out + lane] = signed(
                            scale * IQuantCodebook.lane(point, lane), signs, lane)
                    }
                    out += 8
                }
            }
        }
    }

    // MARK: - IQ3_XXS

    /// `block_iq3_xxs`: `{ half d; uint8 qs[96]; }`, 98 bytes — 3.0625 bits per
    /// weight.
    ///
    /// The densest packing here. `qs` is 64 lattice indices followed by eight
    /// 32-bit words, and each word carries *both* four seven-bit sign codes and
    /// the group's four-bit scale in its top nibble. Seven bits for eight signs
    /// works because the eighth is implied: see
    /// ``IQuantCodebook/signExpansion``.
    ///
    /// - Complexity: O(*n*), two dependent loads per eight weights.
    static func dequantiseIQ3_XXS(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 98
            let d = half(source, base)
            let quantsBase = base + 2
            let codesBase = base + 2 + 64
            var out = block * 256
            for group in 0..<8 {
                let code = word(source, codesBase + group * 4)
                let scale = d * (0.5 + Float(code >> 28)) * 0.5
                for quarter in 0..<4 {
                    let signs = IQuantCodebook.signExpansion[Int((code >> (7 * quarter)) & 127)]
                    let first = IQuantCodebook.iq3xxsGrid[
                        Int(byte(source, quantsBase + group * 8 + quarter * 2))]
                    let second = IQuantCodebook.iq3xxsGrid[
                        Int(byte(source, quantsBase + group * 8 + quarter * 2 + 1))]
                    for lane in 0..<4 {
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

    // MARK: - IQ3_S

    /// `block_iq3_s`: `{ half d; uint8 qs[64]; uint8 qh[8]; uint8 signs[32];
    /// uint8 scales[4]; }`, 110 bytes — 3.4375 bits per weight.
    ///
    /// `IQ3_XXS` with the sign code spent out to a full byte per eight weights
    /// and the lattice doubled to 512 points, the ninth index bit coming from
    /// `qh`. The scale is a nibble per *sixty-four* weights and is a plain odd
    /// integer — `1 + 2s` — rather than the offset form the other two use.
    ///
    /// The `qh` indexing is the part worth reading twice: the eight sub-groups
    /// of a 64-weight half take bits 0 through 7 of one `qh` byte in order,
    /// which `ggml` expresses as two different shift schedules — `8 - 2l` for
    /// the even lanes and `7 - 2l` for the odd — that interleave to exactly
    /// that.
    ///
    /// - Complexity: O(*n*), two dependent loads per eight weights.
    static func dequantiseIQ3_S(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 110
            let d = half(source, base)
            let quantsBase = base + 2
            let highBase = base + 66
            let signsBase = base + 74
            let scalesBase = base + 106
            var out = block * 256
            for group in 0..<8 {
                let packedScale = byte(source, scalesBase + group / 2)
                let nibble = group % 2 == 0 ? packedScale & 0x0F : packedScale >> 4
                let scale = d * Float(1 + 2 * Int(nibble))
                let highBits = Int(byte(source, highBase + group))
                for quarter in 0..<4 {
                    let pair = quantsBase + group * 8 + quarter * 2
                    let first = IQuantCodebook.iq3sGrid[
                        Int(byte(source, pair)) | ((highBits << (8 - 2 * quarter)) & 256)]
                    let second = IQuantCodebook.iq3sGrid[
                        Int(byte(source, pair + 1)) | ((highBits << (7 - 2 * quarter)) & 256)]
                    let signs = byte(source, signsBase + group * 4 + quarter)
                    for lane in 0..<4 {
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

    // MARK: - IQ4_XS

    /// `block_iq4_xs`: `{ half d; uint16 scales_h; uint8 scales_l[4];
    /// uint8 qs[128]; }`, 136 bytes — 4.25 bits per weight.
    ///
    /// The odd one out: no lattice and no signs, just a nibble per weight
    /// indexing sixteen non-uniformly spaced levels. What it shares with the
    /// others is the codebook's *shape* — the levels are fitted, not spaced —
    /// so a decoder that replaced them with a linear ramp would produce weights
    /// of the right magnitude and the wrong distribution.
    ///
    /// The six-bit scale per 32 weights is split across two fields, four bits
    /// low and two high, and is biased by 32 like `Q6_K`'s.
    ///
    /// - Complexity: O(*n*), no dependent loads beyond a sixteen-entry table.
    static func dequantiseIQ4_XS(
        _ source: RawSpan, into destination: inout MutableSpan<Float>,
        blocks: Int
    ) {
        for block in 0..<blocks {
            let base = block * 136
            let d = half(source, base)
            let highScales = Int(halfWord(source, base + 2))
            let lowBase = base + 4
            let quantsBase = base + 8
            for group in 0..<8 {
                let packed = byte(source, lowBase + group / 2)
                let low = Int((packed >> UInt8(4 * (group % 2))) & 0x0F)
                let level = low | (((highScales >> (2 * group)) & 3) << 4)
                let scale = d * Float(level - 32)
                let quants = quantsBase + group * 16
                let out = block * 256 + group * 32
                for index in 0..<16 {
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
