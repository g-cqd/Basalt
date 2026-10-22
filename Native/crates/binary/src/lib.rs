//! Bounds-checked, endian-explicit readers shared by the GPU and neural-engine container tools.

pub mod bytes;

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
