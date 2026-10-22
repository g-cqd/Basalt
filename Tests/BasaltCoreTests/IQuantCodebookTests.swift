import Testing

@testable import BasaltCore

/// Proof that the transcribed lattice tables are `ggml`'s tables.
///
/// **Why a digest and not spot checks.** The golden vectors in
/// ``IQuantDequantiserTests`` decode two real blocks per packing, which reaches
/// perhaps sixty of `iq2s_grid`'s thousand entries. A typo in any of the other
/// nine hundred and forty would decode a plausible weight of the right
/// magnitude for some *other* group of eight, pass every test in this package,
/// and show up only as a model that is slightly less itself. Covering the table
/// by golden vector would take thirty-two blocks per packing and a hundred
/// kilobytes of fixture.
///
/// A hash covers all of it in one line — but only if the expected value does not
/// come from the same transcription it is checking. These constants were
/// computed from `ggml-common.h` directly, by a script that parses the C
/// literals and hashes their little-endian bytes, and never from the Swift. That
/// is what makes the check non-circular, and it is the whole reason it is worth
/// having.
@Suite("i-quant codebooks")
struct IQuantCodebookTests {
    /// FNV-1a 64 over a table's bytes as `ggml` lays them out in memory.
    private func digest<Element: FixedWidthInteger>(_ table: [Element]) -> UInt64 {
        var hash: UInt64 = 0xcbf2_9ce4_8422_2325
        for entry in table {
            let value = entry.littleEndian
            for lane in 0 ..< (Element.bitWidth / 8) {
                hash ^= UInt64(UInt8(truncatingIfNeeded: value >> (lane * 8)))
                hash &*= 0x0000_0100_0000_01b3
            }
        }
        return hash
    }

    @Test func `iq2s_grid is ggml's thousand and twenty-four lattice points`() {
        #expect(IQuantCodebook.iq2sGrid.count == 1024)
        #expect(digest(IQuantCodebook.iq2sGrid) == 0x123e_dd38_a3b6_2b90)
    }

    @Test func `iq3s_grid is ggml's five hundred and twelve lattice points`() {
        #expect(IQuantCodebook.iq3sGrid.count == 512)
        #expect(digest(IQuantCodebook.iq3sGrid) == 0xfa37_020c_25b4_4829)
    }

    @Test func `iq3xxs_grid is ggml's two hundred and fifty-six lattice points`() {
        #expect(IQuantCodebook.iq3xxsGrid.count == 256)
        #expect(digest(IQuantCodebook.iq3xxsGrid) == 0xdfa5_dc83_d6a1_55d5)
    }

    @Test func `the sign expansion and the non-linear levels are ggml's`() {
        #expect(IQuantCodebook.signExpansion.count == 128)
        #expect(digest(IQuantCodebook.signExpansion) == 0xf19b_a8f8_c329_2ba5)
        #expect(IQuantCodebook.nonLinearLevels.count == 16)
        #expect(digest(IQuantCodebook.nonLinearLevels) == 0x055d_06d2_d8fa_0f75)
    }

    /// The table is transcribed, but what the decoder *relies* on is that it
    /// means "the seven stored signs plus the parity that makes the number of
    /// negative lanes even". Asserting the identity says the decoder's
    /// assumption and the data agree, which a digest alone does not.
    @Test func `the sign expansion is the low seven bits plus a parity bit`() {
        for code in 0 ..< 128 {
            let parity = UInt8(code.nonzeroBitCount % 2)
            #expect(IQuantCodebook.signExpansion[code] == UInt8(code) | (parity << 7))
        }
    }

    /// `IQ4_XS`'s levels are a fitted curve, not a ramp: the check is that they
    /// rise monotonically and are *not* evenly spaced, since an even sixteen
    /// would mean someone had replaced the codebook with a linear one and every
    /// other test in this file would still pass.
    @Test func `the non-linear levels rise and are not evenly spaced`() {
        let levels = IQuantCodebook.nonLinearLevels
        for index in 1 ..< levels.count {
            #expect(levels[index] > levels[index - 1])
        }
        #expect(Int(levels[1]) - Int(levels[0]) != Int(levels[15]) - Int(levels[14]))
    }

    /// Every lane of every lattice point is drawn from a tiny per-grid
    /// alphabet, and each grid's alphabet is its own.
    ///
    /// This says what a lattice point *is* in a way a hash cannot: the table is
    /// not arbitrary numbers, it is every combination of a handful of
    /// magnitudes that the fitting kept. So a grid replaced wholesale by
    /// plausible noise, or one grid pasted where another belongs, fails here
    /// with a readable message instead of as an opaque digest mismatch — and
    /// the three alphabets being different is what makes the second of those
    /// detectable at all.
    @Test func `each grid's lanes are drawn from its own small alphabet`() {
        func alphabet<Element: FixedWidthInteger>(_ table: [Element]) -> Set<UInt8> {
            var seen: Set<UInt8> = []
            for entry in table {
                for lane in 0 ..< (Element.bitWidth / 8) {
                    seen.insert(UInt8(truncatingIfNeeded: entry.littleEndian >> (lane * 8)))
                }
            }
            return seen
        }
        // Three magnitudes for a two-bit format.
        #expect(alphabet(IQuantCodebook.iq2sGrid) == [8, 25, 43])
        // The eight odd numbers below sixteen.
        #expect(alphabet(IQuantCodebook.iq3sGrid) == [1, 3, 5, 7, 9, 11, 13, 15])
        // Eight steps of eight from four — except the last, which is 62 rather
        // than 60: the largest magnitude is pulled outward, which is exactly
        // the kind of detail a hand-typed table loses.
        #expect(alphabet(IQuantCodebook.iq3xxsGrid) == [4, 12, 20, 28, 36, 44, 52, 62])
    }
}
