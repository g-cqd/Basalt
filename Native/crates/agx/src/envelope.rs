//! Bounded variable-size emission using two pinned, single-kernel metadata envelopes.
//!
//! This is not a general Mach-O writer or a metadata compiler. Only the immutable captures below are
//! accepted; every changed scalar is checked against its captured preimage. Except for the listed
//! location/span fields and the explicit scratch register budget, opaque metadata and hash bytes are
//! preserved, not interpreted or recomputed. See domain/agx 0011 and 0012 for the evidence scope.

use crate::Error;
use crate::bytes::Bytes;
use crate::isa::agx2_dense::DenseKernel;
use crate::isa::agx2_kernel::{ENTRY_OFFSET, Kernel};

mod layout;

const M1: &[u8] = include_bytes!("../tests/hardware/complete/m1-26B5101f/envelope.metalar");
const M2: &[u8] = include_bytes!("../tests/hardware/complete/m2pro-26B5112a/envelope.metalar");

/// An immutable, part/build-specific envelope capture. No user-supplied metadata is guessed at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Envelope {
    /// M1 capture on macOS build 26B5101f.
    G13g26B5101f,
    /// M2 Pro capture on macOS build 26B5112a.
    G14s26B5112a,
}

impl Envelope {
    /// Exact part/build identifier accepted by the CLI.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::G13g26B5101f => "g13g-26B5101f",
            Self::G14s26B5112a => "g14s-26B5112a",
        }
    }

    /// Select an explicit, supported capture by name; there is no architecture/version fallback.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "g13g-26B5101f" => Some(Self::G13g26B5101f),
            "g14s-26B5112a" => Some(Self::G14s26B5112a),
            _ => None,
        }
    }

    /// Identify a byte-identical shipped envelope, refusing even one changed byte.
    #[must_use]
    pub fn identify(bytes: &[u8]) -> Option<Self> {
        if bytes == M1 {
            Some(Self::G13g26B5101f)
        } else if bytes == M2 {
            Some(Self::G14s26B5112a)
        } else {
            None
        }
    }

    fn template(self) -> &'static [u8] {
        match self {
            Self::G13g26B5101f => M1,
            Self::G14s26B5112a => M2,
        }
    }

    /// Retained precompiled interface library from the captured AIR slice. It supplies the original
    /// function signature to Metal; the emitted archive supplies the executable machine code.
    ///
    /// # Errors
    /// Refuses a changed library header or captured length. No source compilation is performed here.
    pub fn library(self) -> Result<&'static [u8], Error> {
        let bytes = Bytes::new(self.template()).sub(0x30, 0x13bc, "captured interface library")?;
        if bytes.slice(0, 4, "metallib magic")? != b"MTLB" || bytes.u64_le(16, "metallib length")? != 0x13bc {
            return Err(malformed("captured interface library changed"));
        }
        Ok(bytes.as_slice())
    }

    /// Emit a complete Metal archive with a validated, possibly larger or smaller executable body.
    ///
    /// Updates section/segment/container ranges, moved symbol-table offsets and the two observed AIR
    /// object-span lengths. The scratch profile changes the observed register-word budget from 4 to 8.
    /// The entry stays at 0x40; symbols and all other metadata payloads stay identical. This relies on
    /// this exact captured layout, not a general AIR schema.
    ///
    /// # Errors
    /// Refuses inconsistent shipped preimages, overflow or an incompatible allocation boundary.
    pub fn emit(self, kernel: &Kernel) -> Result<Vec<u8>, Error> {
        self.emit_body(kernel.bytes(), kernel.register_word_budget())
    }

    /// Emit a sealed dense256s16 plan with its explicit eight/twelve/twenty-word resource declaration.
    ///
    /// # Errors
    /// The same checked relocation/preimage errors as `emit`; no arbitrary code input is accepted.
    pub fn emit_dense(self, kernel: &DenseKernel) -> Result<Vec<u8>, Error> {
        self.emit_body(kernel.bytes(), kernel.register_word_budget())
    }

    fn emit_body(self, body: &[u8], register_words: u32) -> Result<Vec<u8>, Error> {
        let original = self.template();
        let text_length = ENTRY_OFFSET.checked_add(body.len()).ok_or_else(overflow)?;
        let allocation = (text_length.checked_add(15).ok_or_else(overflow)? & !15).max(layout::OLD_ALLOCATION);
        let delta = allocation.checked_sub(layout::OLD_ALLOCATION).ok_or_else(overflow)?;
        let mut header = original.to_vec();
        // Observed resource-table field 0 tracks four-word-rounded general-register usage in the
        // controlled compiler corpus. Only the explicit scratch profile changes 4 to 8 here.
        layout::RESOURCE_FIELD0.write(&mut header, u64::from(register_words))?;
        for patch in layout::GROWTH_FIELDS {
            let value =
                patch.expected.checked_add(u64::try_from(delta).map_err(|_| overflow())?).ok_or_else(overflow)?;
            patch.write(&mut header, value)?;
        }
        layout::TEXT_SIZE.write(&mut header, u64::try_from(text_length).map_err(|_| overflow())?)?;
        let old_end = layout::TEXT_START.checked_add(layout::OLD_ALLOCATION).ok_or_else(overflow)?;
        if Bytes::new(original).slice(layout::TEXT_START, ENTRY_OFFSET, "entry padding")?.iter().any(|&byte| byte != 0)
        {
            return Err(malformed("captured entry padding changed"));
        }
        let new_size = original.len().checked_add(delta).ok_or_else(overflow)?;
        let mut output = Vec::with_capacity(new_size);
        output.extend(Bytes::new(&header).slice(0, layout::TEXT_START, "archive prefix")?);
        output.resize(output.len().checked_add(ENTRY_OFFSET).ok_or_else(overflow)?, 0);
        output.extend(body);
        output.resize(layout::TEXT_START.checked_add(allocation).ok_or_else(overflow)?, 0);
        output.extend(header.get(old_end..).ok_or_else(|| malformed("archive suffix is truncated"))?);
        if output.len() != new_size {
            return Err(malformed("emitted archive size is inconsistent"));
        }
        Ok(output)
    }
}

fn overflow() -> Error {
    malformed("envelope arithmetic overflowed or shrank below its allocation boundary")
}
fn malformed(detail: impl Into<String>) -> Error {
    Error::Malformed { what: "captured AGX2 envelope", detail: detail.into() }
}
