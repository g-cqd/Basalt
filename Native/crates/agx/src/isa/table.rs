//! The shape of a generated descriptor table.

/// A raw bit field of an instruction word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Field {
    /// The lowest bit.
    pub start: u32,
    /// Its width in bits.
    pub size: u32,
    /// The reference's name for it.
    pub name: &'static str,
}

/// One piece of a merged field: a raw field, shifted into place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Part {
    /// The raw field.
    pub field: &'static str,
    /// Where its bits land in the merged value.
    pub shift: u32,
}

/// A logical field assembled from raw fields scattered over the word, low part first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergedField {
    /// The logical name.
    pub name: &'static str,
    /// Its pieces.
    pub parts: &'static [Part],
}

/// How one instruction form is recognised and laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Descriptor {
    /// The reference's mnemonic for the form.
    pub name: &'static str,
    /// The reference's class, which says how the operands are read.
    pub class: &'static str,
    /// The bits that identify the form.
    pub mask: u128,
    /// Their required values.
    pub bits: u128,
    /// The short and long length in bytes; equal for a fixed-length form.
    pub sizes: (u32, u32),
    /// The bit that selects the long length.
    pub length_bit: u32,
    /// Every raw field.
    pub fields: &'static [Field],
    /// Every logical field.
    pub merged: &'static [MergedField],
    /// The reference's operand classes, in operand order.
    pub operand_classes: &'static [&'static str],
}
