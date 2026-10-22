//! Apple GPU binaries, read without Apple's tools.
//!
//! - [`container`]: the Metal binary-archive file, a fat file of per-architecture slices.
//! - [`macho`]: the GPU Mach-O in each slice, its sections, notes and symbols, and the objects nested in it.
//! - [`arch`]: which GPU an `applegpu_*` CPU subtype names, and which instruction set it runs.
//!
//! Every statement these modules rely on is recorded, with the probe that established it, in
//! `docs/domain/agx/` of the Basalt repository. Nothing here executes the input.

pub mod arch;
pub mod bytes;
pub mod container;
pub mod isa;
pub mod macho;

use std::fmt;

/// Why an input could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A read left the input.
    Truncated {
        /// What was being read.
        what: &'static str,
        /// Where.
        offset: usize,
        /// How much.
        length: usize,
    },
    /// The bytes are present and do not mean anything this reader knows.
    Malformed {
        /// What was being read.
        what: &'static str,
        /// What was wrong with it.
        detail: String,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { what, offset, length } => {
                write!(formatter, "{what}: {length} bytes at {offset:#x} leave the input")
            }
            Self::Malformed { what, detail } => write!(formatter, "{what}: {detail}"),
        }
    }
}

impl std::error::Error for Error {}
