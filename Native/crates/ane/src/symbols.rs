//! The HWX symbol table uses 16-byte nlist records and a separately bounded string table.

use basalt_binary::bytes::to_usize;

use crate::{Bytes, Error, table};

/// A symbol or debug record, without interpreting the n_type-specific value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol<'a> {
    /// Symbol name (possibly empty), borrowed so shared string offsets do not amplify allocation.
    pub name: &'a str,
    /// `n_type`.
    pub kind: u8,
    /// One-based section ordinal, or zero.
    pub section: u8,
    /// Raw `n_desc`.
    pub descriptor: u16,
    /// Raw `n_value`; not necessarily an address for debug records.
    pub value: u64,
}

pub(crate) fn parse<'a>(image: Bytes<'a>, command: Bytes<'_>) -> Result<Vec<Symbol<'a>>, Error> {
    let offset = to_usize(u64::from(command.u32_le(8, "symoff")?), "symoff")?;
    let count = command.u32_le(12, "nsyms")?;
    let strings = to_usize(u64::from(command.u32_le(16, "stroff")?), "stroff")?;
    let size = to_usize(u64::from(command.u32_le(20, "strsize")?), "strsize")?;
    let names = image.sub(strings, size, "string table")?;
    table(image, offset, count, 16)?
        .as_slice()
        .as_chunks::<16>()
        .0
        .iter()
        .map(|raw| {
            let entry = Bytes::new(raw);
            let name_offset = to_usize(u64::from(entry.u32_le(0, "n_strx")?), "n_strx")?;
            let fields = entry.u32_le(4, "n_type/n_sect/n_desc")?.to_le_bytes();
            let [kind, section, low, high] = fields;
            Ok(Symbol {
                name: names.c_str(name_offset, "symbol name")?,
                kind,
                section,
                descriptor: u16::from_le_bytes([low, high]),
                value: entry.u64_le(8, "n_value")?,
            })
        })
        .collect()
}
