//! The GPU Mach-O: 64-bit, little-endian, with GPU-specific segments, notes and nested objects.
//!
//! Observed (`docs/domain/agx/0001`): an executable slice (`MH_EXECUTE`-like file type 13 from `metal-tt`)
//! carries `LC_NOTE` records named `AIR_*` and a `__TEXT` segment whose `__compute` (and render-stage)
//! sections each hold a complete nested relocatable object. The machine code is that nested object's
//! `__TEXT,__text`; its other sections are GPU metadata in segments named `__GPU_*`.

use crate::Error;
use crate::bytes::{Bytes, to_usize};

/// `MH_MAGIC_64`.
pub const MH_MAGIC_64: u32 = 0xFEED_FACF;
const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x2;
const LC_NOTE: u32 = 0x31;
const HEADER_SIZE: usize = 32;
const SEGMENT_SIZE: usize = 72;
const SECTION_SIZE: usize = 80;
const NLIST_SIZE: usize = 16;
/// A bound on counts read from the file, so corruption is an error and not an allocation.
const MAX_COUNT: u32 = 1 << 20;

/// A section, with its bytes.
#[derive(Debug, Clone)]
pub struct Section<'a> {
    /// The segment name, `__TEXT` or `__GPU_METADATA`.
    pub segment: String,
    /// The section name, `__text` or `__compute`.
    pub name: String,
    /// The section's address in its image.
    pub address: u64,
    /// Where it starts in the containing Mach-O.
    pub offset: usize,
    /// The section's bytes; empty for a zero-fill section.
    pub bytes: Bytes<'a>,
}

/// An `LC_NOTE`: a named range of the file.
#[derive(Debug, Clone)]
pub struct Note<'a> {
    /// The owner, `AIR_METALLIB` or `AIR_PIPELINE`.
    pub owner: String,
    /// The bytes it names.
    pub bytes: Bytes<'a>,
}

/// A symbol-table entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    /// The name.
    pub name: String,
    /// `n_type`.
    pub kind: u8,
    /// One-based section ordinal, zero for none.
    pub section: u8,
    /// The value, an address for a defined symbol.
    pub value: u64,
}

/// One parsed Mach-O.
#[derive(Debug, Clone)]
pub struct MachO<'a> {
    /// `cputype`.
    pub cpu_type: u32,
    /// `cpusubtype`.
    pub cpu_subtype: u32,
    /// `filetype`.
    pub file_type: u32,
    /// Every section of every segment, in load-command order.
    pub sections: Vec<Section<'a>>,
    /// Every `LC_NOTE`.
    pub notes: Vec<Note<'a>>,
    /// The symbol table, when there is one.
    pub symbols: Vec<Symbol>,
}

fn add(left: usize, right: usize, what: &'static str) -> Result<usize, Error> {
    left.checked_add(right).ok_or(Error::Malformed { what, detail: "offset arithmetic overflowed".into() })
}

impl<'a> MachO<'a> {
    /// Parses a 64-bit little-endian Mach-O.
    ///
    /// # Errors
    /// [`Error::Malformed`] for another magic or an inconsistent load command; [`Error::Truncated`].
    pub fn parse(bytes: Bytes<'a>) -> Result<Self, Error> {
        let magic = bytes.u32_le(0, "Mach-O magic")?;
        if magic != MH_MAGIC_64 {
            return Err(Error::Malformed { what: "Mach-O magic", detail: format!("{magic:#010x}") });
        }
        let cpu_type = bytes.u32_le(4, "cputype")?;
        let cpu_subtype = bytes.u32_le(8, "cpusubtype")?;
        let file_type = bytes.u32_le(12, "filetype")?;
        let count = bytes.u32_le(16, "ncmds")?;
        if count > MAX_COUNT {
            return Err(Error::Malformed { what: "ncmds", detail: format!("{count}") });
        }
        let mut parsed = Self { cpu_type, cpu_subtype, file_type, sections: vec![], notes: vec![], symbols: vec![] };
        let mut command = HEADER_SIZE;
        for _ in 0..count {
            let kind = bytes.u32_le(command, "load command")?;
            let size = to_usize(u64::from(bytes.u32_le(add(command, 4, "load command")?, "cmdsize")?), "cmdsize")?;
            if size < 8 {
                return Err(Error::Malformed { what: "cmdsize", detail: format!("{size} at {command:#x}") });
            }
            match kind {
                LC_SEGMENT_64 => parsed.read_segment(bytes, command)?,
                LC_NOTE => parsed.read_note(bytes, command)?,
                LC_SYMTAB => parsed.read_symbols(bytes, command)?,
                _ => {}
            }
            command = add(command, size, "load commands")?;
        }
        Ok(parsed)
    }

    fn read_segment(&mut self, bytes: Bytes<'a>, command: usize) -> Result<(), Error> {
        let count = bytes.u32_le(add(command, 64, "segment")?, "nsects")?;
        if count > MAX_COUNT {
            return Err(Error::Malformed { what: "nsects", detail: format!("{count}") });
        }
        let mut header = add(command, SEGMENT_SIZE, "segment")?;
        for _ in 0..count {
            let name = bytes.fixed_name(header, 16, "sectname")?;
            let segment = bytes.fixed_name(add(header, 16, "section")?, 16, "segname")?;
            let address = bytes.u64_le(add(header, 32, "section")?, "section addr")?;
            let size = to_usize(bytes.u64_le(add(header, 40, "section")?, "section size")?, "section size")?;
            let offset = to_usize(u64::from(bytes.u32_le(add(header, 48, "section")?, "section offset")?), "offset")?;
            let flags = bytes.u32_le(add(header, 64, "section")?, "section flags")?;
            // S_ZEROFILL and its thread-local twin occupy no file bytes.
            let zero_fill = matches!(flags & 0xff, 0x1 | 0xc | 0x12);
            let section_bytes =
                if zero_fill || size == 0 { Bytes::new(&[]) } else { bytes.sub(offset, size, "section bytes")? };
            self.sections.push(Section { segment, name, address, offset, bytes: section_bytes });
            header = add(header, SECTION_SIZE, "sections")?;
        }
        Ok(())
    }

    fn read_note(&mut self, bytes: Bytes<'a>, command: usize) -> Result<(), Error> {
        let owner = bytes.fixed_name(add(command, 8, "note")?, 16, "note owner")?;
        let offset = to_usize(bytes.u64_le(add(command, 24, "note")?, "note offset")?, "note offset")?;
        let size = to_usize(bytes.u64_le(add(command, 32, "note")?, "note size")?, "note size")?;
        self.notes.push(Note { owner, bytes: bytes.sub(offset, size, "note bytes")? });
        Ok(())
    }

    fn read_symbols(&mut self, bytes: Bytes<'a>, command: usize) -> Result<(), Error> {
        let table = to_usize(u64::from(bytes.u32_le(add(command, 8, "symtab")?, "symoff")?), "symoff")?;
        let count = bytes.u32_le(add(command, 12, "symtab")?, "nsyms")?;
        let strings = to_usize(u64::from(bytes.u32_le(add(command, 16, "symtab")?, "stroff")?), "stroff")?;
        let string_size = to_usize(u64::from(bytes.u32_le(add(command, 20, "symtab")?, "strsize")?), "strsize")?;
        if count > MAX_COUNT {
            return Err(Error::Malformed { what: "nsyms", detail: format!("{count}") });
        }
        let names = bytes.sub(strings, string_size, "string table")?;
        let mut entry = table;
        for _ in 0..count {
            let name_offset = to_usize(u64::from(bytes.u32_le(entry, "n_strx")?), "n_strx")?;
            let kind = *bytes.slice(add(entry, 4, "nlist")?, 1, "n_type")?.first().unwrap_or(&0);
            let section = *bytes.slice(add(entry, 5, "nlist")?, 1, "n_sect")?.first().unwrap_or(&0);
            let value = bytes.u64_le(add(entry, 8, "nlist")?, "n_value")?;
            let name = names.c_string(name_offset, "symbol name")?;
            self.symbols.push(Symbol { name, kind, section, value });
            entry = add(entry, NLIST_SIZE, "symbols")?;
        }
        Ok(())
    }

    /// The first section named `segment,name`.
    #[must_use]
    pub fn section(&self, segment: &str, name: &str) -> Option<&Section<'a>> {
        self.sections.iter().find(|section| section.segment == segment && section.name == name)
    }

    /// The objects nested in this image: every `__TEXT` section that itself starts with a Mach-O header, with
    /// the section that holds it. Render pipelines use one section per stage; compute uses `__compute`.
    ///
    /// # Errors
    /// Whatever parsing a nested object reports.
    pub fn nested(&self) -> Result<Vec<(String, MachO<'a>)>, Error> {
        let mut out = Vec::new();
        for section in &self.sections {
            if section.segment == "__TEXT"
                && section.bytes.len() >= HEADER_SIZE
                && section.bytes.u32_le(0, "nested magic")? == MH_MAGIC_64
            {
                out.push((section.name.clone(), MachO::parse(section.bytes)?));
            }
        }
        Ok(out)
    }
}
