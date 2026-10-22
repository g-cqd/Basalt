//! HWX header and load commands. Offsets in notes are command-relative, unlike Mach-O `LC_NOTE`.

use basalt_binary::bytes::to_usize;

use crate::{Bytes, Error, Section, Segment, Symbol, add, malformed, symbols};

/// The 32-byte header, with uninterpreted fields retained by their Mach-O counterparts' names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
    /// Observed as 0x80. Not an ARM CPU type.
    pub cpu_type: u32,
    /// Observed as 4 for h13g, 5 for h14g, 6 for h15g.
    pub cpu_subtype: u32,
    /// Observed as 2.
    pub file_type: u32,
    /// Number of load commands.
    pub command_count: u32,
    /// Length of the command area, not including the 32-byte header.
    pub command_size: u32,
    /// Header flags; semantics not established.
    pub flags: u32,
    /// The final header word.
    pub reserved: u32,
}

/// One bounded load command. Unknown kinds are preserved, not rejected.
#[derive(Debug, Clone)]
pub struct Command<'a> {
    /// File offset of this command.
    pub offset: usize,
    /// Numeric command ID.
    pub kind: u32,
    /// Complete bytes, including kind and size.
    pub bytes: Bytes<'a>,
}

/// Inline payload in a command with ID 0x31.
#[derive(Debug, Clone)]
pub struct Note<'a> {
    /// Fixed-width owner name.
    pub owner: String,
    /// Payload, bounded by the command rather than the whole image.
    pub bytes: Bytes<'a>,
}

/// An HWX container. No instruction semantics are inferred from section names.
#[derive(Debug, Clone)]
pub struct Image<'a> {
    /// Header fields.
    pub header: Header,
    /// Commands in original order.
    pub commands: Vec<Command<'a>>,
    /// Segments and sections.
    pub segments: Vec<Segment<'a>>,
    /// Inline notes.
    pub notes: Vec<Note<'a>>,
    /// Symbol-table records in original order, including debug records.
    pub symbols: Vec<Symbol<'a>>,
    /// Command 0x8's compiler identification text, if present.
    pub compiler: Option<String>,
}

impl<'a> Image<'a> {
    /// Parses the observed little-endian HWX format with magic 0xBEEFFACE.
    ///
    /// # Errors
    /// Truncation, invalid names, inconsistent command sizes or out-of-range file data.
    pub fn parse(data: &'a [u8]) -> Result<Self, Error> {
        let bytes = Bytes::new(data);
        let header = Header::parse(bytes)?;
        let area = bytes.sub(32, to_usize(u64::from(header.command_size), "sizeofcmds")?, "commands")?;
        if u64::from(header.command_count) > u64::from(header.command_size) / 8 {
            return Err(malformed("ncmds", "more commands than fit in sizeofcmds"));
        }
        let mut image =
            Self { header, commands: vec![], segments: vec![], notes: vec![], symbols: vec![], compiler: None };
        let mut offset = 0;
        let mut has_symbols = false;
        for _ in 0..image.header.command_count {
            let kind = area.u32_le(offset, "cmd")?;
            let size = to_usize(u64::from(area.u32_le(add(offset, 4)?, "cmdsize")?), "cmdsize")?;
            if size < 8 || size % 8 != 0 {
                return Err(malformed("cmdsize", format!("{size} at {offset:#x}")));
            }
            let command = Command { offset: add(32, offset)?, kind, bytes: area.sub(offset, size, "command")? };
            match kind {
                0x19 => image.segments.push(Segment::parse(bytes, command.bytes)?),
                0x31 => image.notes.push(Note::parse(command.bytes)?),
                0x2 => {
                    if has_symbols {
                        return Err(malformed("symbol table", "duplicate command"));
                    }
                    has_symbols = true;
                    image.symbols = symbols::parse(bytes, command.bytes)?;
                }
                0x8 => image.compiler = Some(command.bytes.c_string(8, "compiler identification")?),
                _ => {}
            }
            image.commands.push(command);
            offset = add(offset, size)?;
        }
        if offset != area.len() {
            return Err(malformed("sizeofcmds", "commands do not consume the declared area"));
        }
        Ok(image)
    }

    /// Finds a section by both names.
    #[must_use]
    pub fn section(&self, segment: &str, name: &str) -> Option<&Section<'a>> {
        self.segments
            .iter()
            .filter(|item| item.name == segment)
            .flat_map(|item| &item.sections)
            .find(|item| item.name == name)
    }
}

impl Header {
    fn parse(bytes: Bytes<'_>) -> Result<Self, Error> {
        if bytes.u32_le(0, "HWX magic")? != 0xBEEF_FACE {
            return Err(malformed("HWX magic", "expected little-endian 0xBEEFFACE"));
        }
        Ok(Self {
            cpu_type: bytes.u32_le(4, "cputype")?,
            cpu_subtype: bytes.u32_le(8, "cpusubtype")?,
            file_type: bytes.u32_le(12, "filetype")?,
            command_count: bytes.u32_le(16, "ncmds")?,
            command_size: bytes.u32_le(20, "sizeofcmds")?,
            flags: bytes.u32_le(24, "flags")?,
            reserved: bytes.u32_le(28, "reserved")?,
        })
    }
}

impl<'a> Note<'a> {
    fn parse(command: Bytes<'a>) -> Result<Self, Error> {
        let owner = command.fixed_name(8, 16, "note owner")?;
        let offset = to_usize(command.u64_le(24, "note offset")?, "note offset")?;
        let size = to_usize(command.u64_le(32, "note size")?, "note size")?;
        if offset < 40 {
            return Err(malformed("note offset", "payload overlaps note header"));
        }
        Ok(Self { owner, bytes: command.sub(offset, size, "note payload")? })
    }
}
