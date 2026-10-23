//! Lossless, fixed-length AGX2 field edits. This is not a semantic assembler or an archive rewriter.
//!
//! Only fields declared by the reference table may change. Unnamed bits survive; edits that change the
//! recognised form or length, overflow a field, or require bytes not present in the input are refused.

use super::agx2::{length_of, recognise, word_at};
use super::agx2_table::DESCRIPTORS;
use super::table::{Descriptor, Field};
use crate::Error;

/// One complete, recognised AGX2 instruction, retaining every original bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoding {
    descriptor: &'static Descriptor,
    word: u128,
    length: usize,
}

impl Encoding {
    /// Reads exactly one instruction, refusing truncated instructions and trailing bytes.
    ///
    /// Recognition is structural: it does not prove that an operand combination is executable.
    ///
    /// # Errors
    /// Returns an error for unknown forms, incomplete instructions or extra input.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let word = word_at(bytes, 0);
        let (descriptor, length) = recognise(word).ok_or_else(|| malformed("unrecognised instruction"))?;
        let length = usize::try_from(length).map_err(|_| malformed("instruction length overflow"))?;
        if bytes.len() < length {
            return Err(Error::Truncated { what: "AGX2 instruction", offset: 0, length });
        }
        if bytes.len() != length {
            return Err(malformed("expected exactly one instruction"));
        }
        Ok(Self { descriptor, word, length })
    }

    /// Encodes a form from its complete logical field list, with unnamed bits set to zero.
    ///
    /// The reference class identifies the form unambiguously (mnemonics alone need not). The caller
    /// chooses one of its declared lengths; no automatic shortening or instruction relaxation occurs.
    ///
    /// # Errors
    /// Returns an error for an unknown class, missing/duplicate fields, invalid length or invalid edits.
    /// As with edits, this checks encoding structure, not the semantics of operand combinations.
    pub fn from_fields(class: &str, length: usize, fields: &[(&str, u128)]) -> Result<Self, Error> {
        let descriptor = DESCRIPTORS
            .iter()
            .find(|descriptor| descriptor.class == class)
            .ok_or_else(|| malformed(format!("unknown instruction class {class}")))?;
        let size = u32::try_from(length).map_err(|_| malformed("invalid instruction length"))?;
        if size != descriptor.sizes.0 && size != descriptor.sizes.1 {
            return Err(malformed("length is not declared for this form"));
        }
        if fields.len() != descriptor.merged.len() {
            return Err(malformed("every logical field must be supplied exactly once"));
        }
        let mut word = descriptor.bits;
        if descriptor.sizes.0 != descriptor.sizes.1 && size == descriptor.sizes.1 {
            word |= 1_u128 << descriptor.length_bit;
        }
        Self { descriptor, word, length }.with_fields(fields)
    }

    /// The recognised form; its field names are those accepted by [`Self::with_fields`].
    #[must_use]
    pub fn descriptor(&self) -> &'static Descriptor {
        self.descriptor
    }

    /// Every input bit, in its original little-endian byte order.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.word.to_le_bytes().into_iter().take(self.length).collect()
    }

    /// A logical field assembled from the table's scattered raw pieces.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<u128> {
        let merged = self.descriptor.merged.iter().find(|field| field.name == name)?;
        merged.parts.iter().try_fold(0, |value, part| {
            let field = self.descriptor.fields.iter().find(|field| field.name == part.field)?;
            let raw = self.word.checked_shr(field.start)? & mask(field.size)?;
            Some(value | raw.checked_shl(part.shift)?)
        })
    }

    /// Produces a fixed-length copy with the requested logical fields changed, or no result on failure.
    ///
    /// Unknown, repeated or overlapping fields are errors, as are values outside the field's exact
    /// bit mask. All edits apply to the original word together; unmentioned bits are preserved.
    ///
    /// # Errors
    /// Returns an error if an edit does not fit or changes recognition/length. Operand semantics are
    /// deliberately not validated: callers must independently establish register, binding and ISA rules.
    pub fn with_fields(&self, edits: &[(&str, u128)]) -> Result<Self, Error> {
        let mut word = self.word;
        let mut touched = 0_u128;
        for &(name, value) in edits {
            let merged = self
                .descriptor
                .merged
                .iter()
                .find(|field| field.name == name)
                .ok_or_else(|| malformed(format!("unknown field {name}")))?;
            let mut allowed = 0_u128;
            for part in merged.parts {
                let field = self
                    .descriptor
                    .fields
                    .iter()
                    .find(|field| field.name == part.field)
                    .ok_or_else(|| malformed("invalid descriptor field"))?;
                let low = mask(field.size).ok_or_else(|| malformed("invalid field width"))?;
                allowed |= low.checked_shl(part.shift).ok_or_else(|| malformed("invalid merged field shift"))?;
                let physical = field_mask(field)?;
                if touched & physical != 0 {
                    return Err(malformed(format!("repeated or overlapping field {name}")));
                }
                touched |= physical;
                let raw = value.checked_shr(part.shift).ok_or_else(|| malformed("invalid field shift"))? & low;
                let placed = raw.checked_shl(field.start).ok_or_else(|| malformed("invalid field position"))?;
                word = (word & !physical) | placed;
            }
            if value & !allowed != 0 {
                return Err(malformed(format!("value {value:#x} does not fit field {name}")));
            }
        }
        let length = length_of(self.descriptor, word);
        if usize::try_from(length).ok() != Some(self.length) || word >> self.length.saturating_mul(8) != 0 {
            return Err(malformed("edit would change the instruction length"));
        }
        let same_form = recognise(word).is_some_and(|(descriptor, _)| std::ptr::eq(descriptor, self.descriptor));
        if !same_form {
            return Err(malformed("edit would change the recognised instruction form"));
        }
        Ok(Self { word, ..self.clone() })
    }
}

fn mask(bits: u32) -> Option<u128> {
    if bits == 128 { Some(u128::MAX) } else { 1_u128.checked_shl(bits).map(|limit| limit.wrapping_sub(1)) }
}

fn field_mask(field: &Field) -> Result<u128, Error> {
    mask(field.size)
        .and_then(|low| low.checked_shl(field.start))
        .ok_or_else(|| malformed("invalid field position or width"))
}

fn malformed(detail: impl Into<String>) -> Error {
    Error::Malformed { what: "AGX2 encoding", detail: detail.into() }
}
