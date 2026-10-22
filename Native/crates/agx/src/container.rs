//! The Metal binary archive: a fat file of per-architecture slices.
//!
//! Observed (`docs/domain/agx/0001`): `MTLBinaryArchive.serialize(to:)` writes magic `0xCBFEBABE`, big-endian,
//! one more than the CPU fat magic `0xCAFEBABE`, followed by 32-bit `fat_arch` records. `metal-tt` writes a thin
//! GPU Mach-O when asked for one architecture. Both are accepted here, and so is the CPU fat magic, which
//! carries the same record layout.

use crate::Error;
use crate::arch::{CPU_TYPE_AIR64, CPU_TYPE_APPLE_GPU};
use crate::bytes::Bytes;
use crate::macho::{self, MachO};

/// The fat magic Metal writes for a binary archive.
pub const METAL_FAT_MAGIC: u32 = 0xCBFE_BABE;
/// The CPU fat magic, accepted because the layout is the same.
pub const FAT_MAGIC: u32 = 0xCAFE_BABE;

/// What one slice holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceKind {
    /// GPU machine code for one architecture.
    Gpu,
    /// The portable intermediate representation (a metallib).
    Air,
    /// A CPU type this reader does not interpret.
    Other,
}

/// One architecture's bytes in the file.
#[derive(Debug, Clone)]
pub struct Slice<'a> {
    /// The CPU type the record declares.
    pub cpu_type: u32,
    /// The CPU subtype the record declares.
    pub cpu_subtype: u32,
    /// What the type says the slice holds.
    pub kind: SliceKind,
    /// Where the slice starts in the file.
    pub offset: usize,
    /// The slice.
    pub bytes: Bytes<'a>,
}

impl<'a> Slice<'a> {
    /// The slice as a GPU Mach-O, when it is one.
    ///
    /// # Errors
    /// Whatever [`MachO::parse`] reports.
    pub fn macho(&self) -> Result<MachO<'a>, Error> {
        MachO::parse(self.bytes)
    }
}

/// Splits a file into its slices: one per fat record, or the whole file when it is a thin Mach-O.
///
/// # Errors
/// [`Error::Malformed`] for an unknown magic or a record that leaves the file; [`Error::Truncated`].
pub fn slices(data: &[u8]) -> Result<Vec<Slice<'_>>, Error> {
    let bytes = Bytes::new(data);
    let magic = bytes.u32_be(0, "magic")?;
    if magic == METAL_FAT_MAGIC || magic == FAT_MAGIC {
        return fat_slices(bytes);
    }
    if bytes.u32_le(0, "magic")? == macho::MH_MAGIC_64 {
        let header = MachO::parse(bytes)?;
        return Ok(vec![Slice {
            cpu_type: header.cpu_type,
            cpu_subtype: header.cpu_subtype,
            kind: kind_of(header.cpu_type),
            offset: 0,
            bytes,
        }]);
    }
    Err(Error::Malformed { what: "magic", detail: format!("{magic:#010x} is neither fat nor Mach-O") })
}

fn kind_of(cpu_type: u32) -> SliceKind {
    match cpu_type {
        CPU_TYPE_APPLE_GPU => SliceKind::Gpu,
        CPU_TYPE_AIR64 => SliceKind::Air,
        _ => SliceKind::Other,
    }
}

/// The record size of a 32-bit `fat_arch`: type, subtype, offset, size, alignment.
const FAT_ARCH_SIZE: usize = 20;
/// A bound on the record count, so a corrupt count cannot ask for gigabytes of records.
const MAX_SLICES: u32 = 4096;

fn fat_slices(bytes: Bytes<'_>) -> Result<Vec<Slice<'_>>, Error> {
    let count = bytes.u32_be(4, "fat record count")?;
    if count > MAX_SLICES {
        return Err(Error::Malformed { what: "fat record count", detail: format!("{count} records") });
    }
    let mut out = Vec::new();
    let mut record = 8_usize;
    for _ in 0..count {
        let cpu_type = bytes.u32_be(record, "fat cputype")?;
        let cpu_subtype = bytes.u32_be(record.checked_add(4).ok_or(overflow())?, "fat cpusubtype")?;
        let offset = bytes.u32_be(record.checked_add(8).ok_or(overflow())?, "fat offset")?;
        let size = bytes.u32_be(record.checked_add(12).ok_or(overflow())?, "fat size")?;
        let offset = crate::bytes::to_usize(u64::from(offset), "fat offset")?;
        let size = crate::bytes::to_usize(u64::from(size), "fat size")?;
        out.push(Slice {
            cpu_type,
            cpu_subtype,
            kind: kind_of(cpu_type),
            offset,
            bytes: bytes.sub(offset, size, "fat slice")?,
        });
        record = record.checked_add(FAT_ARCH_SIZE).ok_or(overflow())?;
    }
    Ok(out)
}

fn overflow() -> Error {
    Error::Malformed { what: "fat header", detail: "offset arithmetic overflowed".into() }
}
