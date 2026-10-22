//! Decoding G13/G14 machine code.

use super::agx2_table::DESCRIPTORS;
use super::table::Descriptor;

/// The longest instruction, and how many bytes are read to recognise one (the reference's `MAX_OPCODE_LEN`).
pub const MAX_LENGTH: usize = 12;

/// One decoded instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instruction {
    /// Where it starts in the decoded buffer.
    pub offset: usize,
    /// Its length in bytes.
    pub length: usize,
    /// Its form.
    pub descriptor: &'static Descriptor,
    /// The instruction word, masked to its length.
    pub word: u128,
}

/// What occupies a position in a code buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Item {
    /// An instruction.
    Instruction(Instruction),
    /// Zero halfwords between functions, skipped the way the reference skips them.
    Padding {
        /// Where the run starts.
        offset: usize,
        /// Its length in bytes.
        length: usize,
    },
    /// Two bytes no form recognises.
    Unknown {
        /// Where.
        offset: usize,
    },
}

/// The little-endian word at `offset`, zero-extended past the end of `code`.
#[must_use]
pub fn word_at(code: &[u8], offset: usize) -> u128 {
    let mut value: u128 = 0;
    for (index, byte) in code.iter().skip(offset).take(MAX_LENGTH).enumerate() {
        // `index` is below 12, so the shift stays below 96.
        let shift = u32::try_from(index).unwrap_or(0).saturating_mul(8);
        value |= u128::from(*byte) << shift;
    }
    value
}

fn low_bits(width_bytes: u32) -> u128 {
    match width_bytes.checked_mul(8) {
        Some(bits) if bits < 128 => (1_u128 << bits).wrapping_sub(1),
        _ => u128::MAX,
    }
}

/// The length a descriptor gives `word`.
#[must_use]
pub fn length_of(descriptor: &Descriptor, word: u128) -> u32 {
    if (word >> descriptor.length_bit) & 1 == 1 { descriptor.sizes.1 } else { descriptor.sizes.0 }
}

/// The first form that recognises `word`, the rule the reference applies.
#[must_use]
pub fn recognise(word: u128) -> Option<(&'static Descriptor, u32)> {
    DESCRIPTORS.iter().find_map(|descriptor| {
        let length = length_of(descriptor, word);
        let masked = word & low_bits(length);
        (masked & descriptor.mask == descriptor.bits).then_some((descriptor, length))
    })
}

/// Decodes a buffer from its start to its end.
///
/// Mirrors the reference: when the next four bytes are zero a padding run begins, and it continues over zero
/// halfwords; two bytes no form recognises are reported and stepped over.
#[must_use]
pub fn decode(code: &[u8]) -> Vec<Item> {
    let mut items = Vec::new();
    let mut offset = 0_usize;
    while offset < code.len() {
        let word = word_at(code, offset);
        // The low 32 bits are zero: a padding run starts (the reference's rule).
        if word.trailing_zeros() >= 32 {
            let start = offset;
            while offset < code.len() && word_at(code, offset).trailing_zeros() >= 16 {
                offset = offset.saturating_add(2);
            }
            items.push(Item::Padding { offset: start, length: offset.saturating_sub(start) });
            continue;
        }
        if let Some((descriptor, length)) = recognise(word) {
            let length = usize::try_from(length).unwrap_or(2);
            items.push(Item::Instruction(Instruction {
                offset,
                length,
                descriptor,
                word: word & low_bits(u32::try_from(length).unwrap_or(2)),
            }));
            offset = offset.saturating_add(length.max(2));
        } else {
            items.push(Item::Unknown { offset });
            offset = offset.saturating_add(2);
        }
    }
    items
}

impl Instruction {
    /// A raw field's value.
    #[must_use]
    pub fn raw(&self, name: &str) -> Option<u128> {
        self.descriptor
            .fields
            .iter()
            .find(|field| field.name == name)
            .map(|field| (self.word >> field.start) & low_bits_of_width(field.size))
    }

    /// Every logical field's value, in the descriptor's order.
    #[must_use]
    pub fn merged_fields(&self) -> Vec<(&'static str, u128)> {
        self.descriptor
            .merged
            .iter()
            .map(|merged| {
                let value = merged.parts.iter().fold(0_u128, |value, part| {
                    let raw = self.raw(part.field).unwrap_or(0);
                    value | raw.checked_shl(part.shift).unwrap_or(0)
                });
                (merged.name, value)
            })
            .collect()
    }
}

fn low_bits_of_width(bits: u32) -> u128 {
    if bits >= 128 { u128::MAX } else { (1_u128 << bits).wrapping_sub(1) }
}
