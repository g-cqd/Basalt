//! Captured Apple neural-engine HWX containers, not a neural-engine instruction decoder.
//!
//! The format is reconstructed in `docs/domain/ane/0002`. Recognised structures are decoded;
//! unknown load commands and executable bytes remain opaque. Parsing never executes the input.

mod container;
pub mod descriptor;
mod segment;
mod symbols;
pub mod weights;

pub use basalt_binary::Error;
pub use basalt_binary::bytes::Bytes;
pub use container::{Command, Header, Image, Note};
pub use segment::{Section, Segment};
pub use symbols::Symbol;

fn add(left: usize, right: usize) -> Result<usize, Error> {
    left.checked_add(right).ok_or_else(|| malformed("offset", "arithmetic overflow"))
}

fn malformed(what: &'static str, detail: impl Into<String>) -> Error {
    Error::Malformed { what, detail: detail.into() }
}

fn table(bytes: Bytes<'_>, offset: usize, count: u32, stride: usize) -> Result<Bytes<'_>, Error> {
    let count = usize::try_from(count).map_err(|_| malformed("count", "does not fit address space"))?;
    let size = count.checked_mul(stride).ok_or_else(|| malformed("table", "size overflow"))?;
    bytes.sub(offset, size, "table")
}
