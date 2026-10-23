//! Canonical operands for the first AGX2 arithmetic assembler. Not a resource or hazard validator.

use super::agx2_immediate::float_bits;
use crate::Error;

/// Register file and element width. Half-register indices count 16-bit elements, not 32-bit pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Register {
    /// General 16-bit register: index 0 is r0l, index 1 is r0h.
    General16(u16),
    /// General 32-bit register rN.
    General32(u16),
    /// Uniform 16-bit register: index 0 is u0l, index 1 is u0h.
    Uniform16(u16),
    /// Uniform 32-bit register uN.
    Uniform32(u16),
}

/// Source lifetime hint, encoded separately from its register number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Hint {
    /// No cache/discard hint.
    #[default]
    None,
    /// Cache this source.
    Cache,
    /// Discard the old source after reading it.
    Discard,
}

impl Hint {
    fn bits(self) -> u128 {
        match self {
            Self::None => 1,
            Self::Cache => 2,
            Self::Discard => 3,
        }
    }
}

/// An arithmetic source before its two independent floating modifiers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    /// A general or uniform register.
    Register(Register),
    /// An exactly representable AGX2 float literal (checked when encoded).
    Literal(f32),
}

/// An arithmetic input. Absolute value is applied before negation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Source {
    /// Register or exact literal.
    pub value: Value,
    /// Only general registers may carry cache/discard hints.
    pub hint: Hint,
    /// Apply absolute value.
    pub absolute: bool,
    /// Negate after absolute value.
    pub negate: bool,
}

/// An arithmetic destination. Uniform registers and discard hints are not supported destinations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Destination {
    /// A general register of the appropriate width.
    pub register: Register,
    /// Destination cache hint.
    pub cache: bool,
}

impl Destination {
    pub(super) fn fields(self, half: bool) -> Result<(u128, u128), Error> {
        let (number, kind) = match self.register {
            Register::General16(n) if n < 256 => (u128::from(n), 0),
            Register::General32(n) if n < 128 && !half => (u128::from(n) << 1, 2),
            _ => return Err(error("destination register is out of range or has an unsupported file/width")),
        };
        Ok((number, kind | u128::from(self.cache)))
    }
}

impl Source {
    pub(super) fn fields(self, half: bool) -> Result<(u128, u128, u128), Error> {
        let (number, kind) = match self.value {
            Value::Literal(value) if self.hint == Hint::None => {
                let bits = float_bits(value).ok_or_else(|| error("literal is not exactly representable in AGX2"))?;
                (u128::from(bits), 0)
            }
            Value::Register(Register::General16(n)) if n < 256 => (u128::from(n), self.hint.bits()),
            Value::Register(Register::General32(n)) if n < 128 && !half => (u128::from(n) << 1, 8 | self.hint.bits()),
            Value::Register(Register::Uniform16(n)) if n < 512 && self.hint == Hint::None => {
                (u128::from(n & 255), 4 | u128::from(n >> 8))
            }
            Value::Register(Register::Uniform32(n)) if n < 256 && !half && self.hint == Hint::None => {
                let number = u128::from(n) << 1;
                (number & 255, 6 | (number >> 8))
            }
            _ => return Err(error("source register, width or lifetime hint is not supported")),
        };
        let modifier = u128::from(self.absolute) | (u128::from(self.negate) << 1);
        Ok((number, kind, modifier))
    }
}

pub(super) fn error(detail: impl Into<String>) -> Error {
    Error::Malformed { what: "AGX2 assembly", detail: detail.into() }
}
