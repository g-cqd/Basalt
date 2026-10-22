//! HWX uses the 64-bit Mach-O segment and section record shapes, with ANE-specific section flags.

use basalt_binary::bytes::to_usize;

use crate::{Bytes, Error, malformed, table};

/// A section. A virtual section has no file payload, even if its offset field is zero.
#[derive(Debug, Clone)]
pub struct Section<'a> {
    /// Section name.
    pub name: String,
    /// Segment name stored in the section record.
    pub segment: String,
    /// Virtual address.
    pub address: u64,
    /// Virtual size (may be larger than the file payload).
    pub size: u64,
    /// Raw file-offset field.
    pub offset: u32,
    /// Raw alignment field.
    pub alignment: u32,
    /// ANE-specific flags, uninterpreted.
    pub flags: u32,
    /// File payload, absent for a section in a segment with no file bytes.
    pub bytes: Option<Bytes<'a>>,
}

/// A command with ID 0x19.
#[derive(Debug, Clone)]
pub struct Segment<'a> {
    /// Segment name.
    pub name: String,
    /// Virtual address.
    pub address: u64,
    /// Virtual size.
    pub size: u64,
    /// File offset.
    pub offset: u64,
    /// File size.
    pub file_size: u64,
    /// Raw maximum protection.
    pub max_protection: u32,
    /// Raw initial protection.
    pub protection: u32,
    /// Segment flags.
    pub flags: u32,
    /// Sections in original order.
    pub sections: Vec<Section<'a>>,
}

impl<'a> Segment<'a> {
    pub(crate) fn parse(image: Bytes<'a>, command: Bytes<'_>) -> Result<Self, Error> {
        let mut segment = Self {
            name: command.fixed_name(8, 16, "segname")?,
            address: command.u64_le(24, "vmaddr")?,
            size: command.u64_le(32, "vmsize")?,
            offset: command.u64_le(40, "fileoff")?,
            file_size: command.u64_le(48, "filesize")?,
            max_protection: command.u32_le(56, "maxprot")?,
            protection: command.u32_le(60, "initprot")?,
            flags: command.u32_le(68, "segment flags")?,
            sections: vec![],
        };
        let payload = image.sub(
            to_usize(segment.offset, "fileoff")?,
            to_usize(segment.file_size, "filesize")?,
            "segment payload",
        )?;
        let records = table(command, 72, command.u32_le(64, "nsects")?, 80)?;
        for raw in records.as_slice().as_chunks::<80>().0 {
            let section = Section::parse(Bytes::new(raw), &segment, payload)?;
            segment.sections.push(section);
        }
        Ok(segment)
    }
}

impl<'a> Section<'a> {
    fn parse(record: Bytes<'_>, segment: &Segment<'_>, payload: Bytes<'a>) -> Result<Self, Error> {
        let address = record.u64_le(32, "section addr")?;
        let size = record.u64_le(40, "section size")?;
        let offset = record.u32_le(48, "section offset")?;
        let relative_address =
            address.checked_sub(segment.address).ok_or_else(|| malformed("section address", "before segment"))?;
        if relative_address.checked_add(size).is_none_or(|end| end > segment.size) {
            return Err(malformed("section size", "leaves virtual segment"));
        }
        let bytes = if segment.file_size == 0 {
            None
        } else {
            let relative = u64::from(offset)
                .checked_sub(segment.offset)
                .ok_or_else(|| malformed("section offset", "before file segment"))?;
            Some(payload.sub(
                to_usize(relative, "section offset")?,
                to_usize(size, "section size")?,
                "section bytes",
            )?)
        };
        let name = record.fixed_name(0, 16, "sectname")?;
        let owner = record.fixed_name(16, 16, "section segname")?;
        if owner != segment.name {
            return Err(malformed("section segname", "differs from parent segment"));
        }
        Ok(Self {
            name,
            segment: owner,
            address,
            size,
            offset,
            alignment: record.u32_le(52, "section align")?,
            flags: record.u32_le(64, "section flags")?,
            bytes,
        })
    }
}
