//! Typed construction of six canonical AGX2 floating arithmetic forms.

use super::agx2_edit::Encoding;
use super::agx2_operand::{Destination, Source, error};
use crate::Error;

/// The initial assembler's arithmetic instruction set. It deliberately contains no memory/control flow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Opcode {
    /// Half-precision addition.
    FAdd16,
    /// Single-precision addition (sources/destination may also be half registers).
    FAdd32,
    /// Half-precision multiplication.
    FMul16,
    /// Single-precision multiplication.
    FMul32,
    /// Half-precision fused multiply-add.
    FMAdd16,
    /// Single-precision fused multiply-add.
    FMAdd32,
}

impl Opcode {
    pub(super) fn class(self) -> &'static str {
        match self {
            Self::FAdd16 => "FAdd16InstructionDesc",
            Self::FAdd32 => "FAdd32InstructionDesc",
            Self::FMul16 => "FMul16InstructionDesc",
            Self::FMul32 => "FMul32InstructionDesc",
            Self::FMAdd16 => "FMAdd16InstructionDesc",
            Self::FMAdd32 => "FMAdd32InstructionDesc",
        }
    }

    fn half(self) -> bool {
        matches!(self, Self::FAdd16 | Self::FMul16 | Self::FMAdd16)
    }

    pub(super) fn arity(self) -> usize {
        if matches!(self, Self::FMAdd16 | Self::FMAdd32) { 3 } else { 2 }
    }
}

/// An explicitly allocated arithmetic instruction; no register allocation or dependency scheduling occurs.
#[derive(Debug, Clone, PartialEq)]
pub struct Arithmetic {
    /// Which arithmetic form.
    pub opcode: Opcode,
    /// General destination register and cache hint.
    pub destination: Destination,
    /// Exactly two or three sources, according to the opcode.
    pub sources: Vec<Source>,
    /// Clamp the result to [0,1]; exceptional-value semantics are not established by this project.
    pub saturate: bool,
    /// Retain the long form even if the short encoding could represent the operands.
    pub long: bool,
}

impl Arithmetic {
    /// Encodes checked canonical operands, using the shortest form unless `long` is requested.
    ///
    /// # Errors
    /// Refuses wrong arity, unsupported register combinations/ranges/hints and inexact literals.
    /// Register liveness, ABI compatibility, hazards and hardware semantics remain the caller's duty.
    pub fn encode(&self) -> Result<Encoding, Error> {
        if self.sources.len() != self.opcode.arity() {
            return Err(error("wrong arithmetic source count"));
        }
        let half = self.opcode.half();
        let (destination, kind) = self.destination.fields(half)?;
        let mut fields = vec![("D", destination), ("Dt", kind), ("S", u128::from(self.saturate))];
        for (source, (number, tag, modifier)) in
            self.sources.iter().zip([("A", "At", "Am"), ("B", "Bt", "Bm"), ("C", "Ct", "Cm")])
        {
            let (value, kind, modifiers) = source.fields(half)?;
            fields.extend([(number, value), (tag, kind), (modifier, modifiers)]);
        }
        let short: usize = if self.opcode.arity() == 3 { 6 } else { 4 };
        let long = short.saturating_add(2);
        if !self.long
            && let Ok(encoding) = Encoding::from_fields(self.opcode.class(), short, &fields)
        {
            return Ok(encoding);
        }
        Encoding::from_fields(self.opcode.class(), long, &fields)
    }
}
