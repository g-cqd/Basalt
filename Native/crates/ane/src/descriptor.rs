//! Observed h14g dense task text for a 1x1 convolution or matmul, not a general ANE assembler.
//!
//! Generates the 408-byte `__TEXT,__text` section from (Cin, Cout, sequence). 44 words are closed-form
//! rules recovered from 202 compiler outputs; word 0x14 is a compiler cost estimate whose rule is not
//! recovered, so the caller supplies it. The remaining 45 non-zero words are a copied constant skeleton.
//! Reference-checked only: edited-HWX loading is refused by the system, so no generated text is executed.

use crate::{Error, malformed};

/// Length of the observed task text for every supported shape.
pub const TEXT_BYTES: usize = 408;
const SKELETON: &[u8] = include_bytes!("../tests/descriptor/skeleton-h14g.bin");
const MAX_PRODUCT: u64 = 524_288;

/// Whether the output tensor's name sorts before the input's. Two descriptor words (0x180, 0x18c) flip
/// with it and nothing else does; the ordinary JIT names its output `race_...`-style, which sorts first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoOrder {
    /// Output name sorts after the input name (the captured `x` to `y` form).
    OutputAfterInput,
    /// Output name sorts before the input name (the captured `x` to `a` form).
    OutputBeforeInput,
}

/// A supported dense shape: Y[Cout,S] = W[Cout,Cin] * X[Cin,S], fp16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseShape {
    cin: u64,
    cout: u64,
    sequence: u64,
}

impl DenseShape {
    /// Validate the domain the rules were fitted and held-out on. Outside it the compiler tiles
    /// differently (Cout=128 gives 404 bytes; Cin*Cout above 524288 changes several words).
    ///
    /// # Errors
    /// Refuses channels that are not multiples of 64 in 64...1024, Cout of 128, a product above 524288,
    /// or a sequence that is not a multiple of 16 in 16...256.
    pub fn new(cin: u32, cout: u32, sequence: u32) -> Result<Self, Error> {
        let (cin, cout, sequence) = (u64::from(cin), u64::from(cout), u64::from(sequence));
        let channels = |n: u64| n.is_multiple_of(64) && (64..=1024).contains(&n);
        let product = cin.checked_mul(cout).ok_or_else(|| malformed("dense shape", "product overflow"))?;
        if !channels(cin) || !channels(cout) || cout == 128 || product > MAX_PRODUCT {
            return Err(malformed("dense shape", "channels outside the verified domain"));
        }
        if !sequence.is_multiple_of(16) || !(16..=256).contains(&sequence) {
            return Err(malformed("dense shape", "sequence must be a multiple of 16 in 16...256"));
        }
        Ok(Self { cin, cout, sequence })
    }

    /// Generate the task text. `estimate` fills word 0x14 (a compiler cost estimate, rule unknown).
    ///
    /// # Errors
    /// Refuses an embedded skeleton of the wrong length or a value that does not fit a 32-bit word.
    pub fn text(&self, estimate: u32, order: IoOrder) -> Result<Vec<u8>, Error> {
        if SKELETON.len() != TEXT_BYTES {
            return Err(malformed("dense task text", "skeleton length changed"));
        }
        let stride = mul(self.cin, self.cout)? / 8;
        let tile = self.sequence.min(128);
        let rounded = mul(add(mul(self.sequence, 2)?, 63)? / 64, 64)?;
        let low_sequence = self.sequence <= 64;
        let cap = if low_sequence { 5 } else { 4 };
        let log = u64::from((self.cout / 16).saturating_sub(1).bit_width());
        let row_bytes = mul(tile, 2)?;
        let plane = mul(row_bytes, self.cin)?;
        let mut words: Vec<(usize, u64)> = vec![(0x14, u64::from(estimate))];
        let mut offset = 0x80_usize;
        for bank in 1..=15_u64 {
            words.push((offset, mul(bank, stride)?));
            offset = offset.checked_add(4).ok_or_else(overflow)?;
        }
        for _ in 0..16 {
            words.push((offset, stride));
            offset = offset.checked_add(4).ok_or_else(overflow)?;
        }
        words.extend([
            (0x100, 0x1_0000 | self.sequence),
            (0x104, self.cin),
            (0x108, self.cout),
            (0x10c, 0x1_0000 | self.sequence),
            (0x110, log.min(cap)),
            (0x118, if low_sequence { 0x20_0005 } else { 0x20_0001 }),
            (0x12c, rounded),
            (0x140, row_bytes),
            (0x144, plane),
            (0x148, plane),
            (0x14c, plane),
            (0x154, plane),
            (0x16c, rounded),
        ]);
        let (first, second) = match order {
            // Observed byte patterns 44 84 00 22 / 42 85 80 22 and 44 84 80 22 / 42 85 00 22.
            IoOrder::OutputAfterInput => (0x2200_8444_u64, 0x2280_8542_u64),
            IoOrder::OutputBeforeInput => (0x2280_8444_u64, 0x2200_8542_u64),
        };
        words.extend([(0x180, first), (0x18c, second)]);
        let mut text = SKELETON.to_vec();
        for (position, value) in words {
            let value = u32::try_from(value).map_err(|_| malformed("dense task text", "field overflows 32 bits"))?;
            let end = position.checked_add(4).ok_or_else(overflow)?;
            text.get_mut(position..end)
                .ok_or_else(|| malformed("dense task text", "field leaves the section"))?
                .copy_from_slice(&value.to_le_bytes());
        }
        Ok(text)
    }
}

fn overflow() -> Error {
    malformed("dense task text", "arithmetic overflow")
}
fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or_else(overflow)
}
fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or_else(overflow)
}
