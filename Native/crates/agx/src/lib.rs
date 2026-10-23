//! Apple GPU binaries, read without Apple's tools.
//!
//! - [`container`]: the Metal binary-archive file, a fat file of per-architecture slices.
//! - [`macho`]: the GPU Mach-O in each slice, its sections, notes and symbols, and the objects nested in it.
//! - [`arch`]: which GPU an `applegpu_*` CPU subtype names, and which instruction set it runs.
//!
//! Every statement these modules rely on is recorded, with the probe that established it, in
//! `docs/domain/agx/` of the Basalt repository. Nothing here executes the input.

pub mod arch;
pub use basalt_binary::{Error, bytes};
pub mod container;
pub mod envelope;
pub mod isa;
pub mod macho;
