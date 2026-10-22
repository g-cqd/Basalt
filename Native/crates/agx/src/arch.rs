//! GPU architectures, as the Mach-O CPU subtype names them.
//!
//! Observed with `metal-tt` from the Metal toolchain 32023 compiling one kernel for every architecture it
//! accepts at a macOS 27 deployment target (`docs/domain/agx/0002`). The low four bits of the subtype are the
//! instruction-set generation, the rest identifies the part.

/// `CPU_TYPE_APPLE_GPU | CPU_ARCH_ABI64`: the CPU type of every GPU slice observed.
pub const CPU_TYPE_APPLE_GPU: u32 = 0x0100_0013;

/// `CPU_TYPE_AIR64`: the slice that holds the portable intermediate representation.
pub const CPU_TYPE_AIR64: u32 = 0x0100_0017;

/// The instruction set a GPU runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Isa {
    /// G13 and G14 (M1 and M2 families): byte-identical code for the same kernel.
    Agx2,
    /// G15 and later (M3 onwards): an unrelated encoding.
    Agx3,
    /// A generation nibble not yet seen.
    Unknown(u8),
}

/// One architecture the toolchain names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Architecture {
    /// The toolchain's name, `applegpu_g14s`.
    pub name: &'static str,
    /// The Mach-O CPU subtype.
    pub subtype: u32,
}

/// Every subtype observed, sorted by name.
pub const KNOWN: &[Architecture] = &[
    Architecture { name: "applegpu_g13d", subtype: 0x252 },
    Architecture { name: "applegpu_g13g", subtype: 0x142 },
    Architecture { name: "applegpu_g13s", subtype: 0x212 },
    Architecture { name: "applegpu_g14d", subtype: 0x1f2 },
    Architecture { name: "applegpu_g14g", subtype: 0x192 },
    Architecture { name: "applegpu_g14s", subtype: 0x1b2 },
    Architecture { name: "applegpu_g15d", subtype: 0x0b3 },
    Architecture { name: "applegpu_g15g", subtype: 0x113 },
    Architecture { name: "applegpu_g15s", subtype: 0x1a3 },
    Architecture { name: "applegpu_g16g", subtype: 0x193 },
    Architecture { name: "applegpu_g16s", subtype: 0x1d3 },
    Architecture { name: "applegpu_g17d", subtype: 0x183 },
    Architecture { name: "applegpu_g17g", subtype: 0x153 },
    Architecture { name: "applegpu_g17p", subtype: 0x143 },
    Architecture { name: "applegpu_g17s", subtype: 0x163 },
    Architecture { name: "applegpu_g18g", subtype: 0x1c3 },
    Architecture { name: "applegpu_g18m", subtype: 0x1f3 },
    Architecture { name: "applegpu_g19p", subtype: 0x1e3 },
];

/// The architecture a subtype names, when it is one observed.
#[must_use]
pub fn named(subtype: u32) -> Option<&'static Architecture> {
    KNOWN.iter().find(|known| known.subtype == subtype)
}

/// The instruction set a subtype's low nibble declares.
#[must_use]
pub fn isa(subtype: u32) -> Isa {
    match subtype & 0xf {
        2 => Isa::Agx2,
        3 => Isa::Agx3,
        // The mask keeps the value below 16, so the narrowing cannot lose anything.
        other => Isa::Unknown(u8::try_from(other).unwrap_or(u8::MAX)),
    }
}
