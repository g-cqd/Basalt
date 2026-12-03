//! AGX3 (G15+, Apple M3 `applegpu_g15g`) instruction decoding and checked editing.
//!
//! Unlike AGX2 (G13/G14), AGX3 uses an independent variable-length encoding family (`6`, `8`, `10`, `14` B)
//! whose arithmetic, bitwise, literal, and modifier fields were recovered directly from the M3 GPU via
//! fresh-process `MTLBinaryArchive` edit-and-run probes (`docs/domain/agx/0007`, `0016`).

/// Decoded 6-bit unsigned float literal encoded in bits `6..1` (with bit 7 set and bit 0 set)
/// of an AGX3 immediate floating-point operand (`docs/domain/agx/0007`, HARDWARE-VERIFIED on M3).
///
/// Format: bit 7 = `1` (literal present), bits `6..4` = 3-bit exponent `e` (bias 3),
/// bits `3..1` = 3-bit mantissa `m`, bit 0 = `1`.
/// - When `e == 0`: value is `m / 32.0` (`0x81` = `0.0`, `0x83` = `1/32` .. `0x8f` = `7/32`).
/// - When `e > 0`: value is `(1.0 + m / 8.0) * 2^(e - 3)` (`0x91` = `0.25` .. `0xff` = `30.0`).
#[must_use]
pub fn float_literal_value(byte: u8) -> Option<f32> {
    if byte & 0x81 != 0x81 {
        return None;
    }
    let exp = u32::from((byte >> 4) & 0x7);
    let mant = f32::from((byte >> 1) & 0x7);
    let val = if exp == 0 {
        mant / 32.0
    } else {
        let exponent_bits = 124_u32.saturating_add(exp);
        let scale = f32::from_bits(exponent_bits << 23);
        (1.0 + mant / 8.0) * scale
    };
    Some(val)
}

/// Exact inverse of [`float_literal_value`]: encodes `value` only if it matches one of the 64
/// hardware-verified AGX3 6-bit float literals bit-for-bit, never approximating.
#[must_use]
pub fn encode_float_literal(value: f32) -> Option<u8> {
    if !value.is_finite() || value.is_sign_negative() {
        return None;
    }
    for idx in 0_u8..64 {
        let byte = 0x81 | (idx << 1);
        if float_literal_value(byte).is_some_and(|v| v.to_bits() == value.to_bits()) {
            return Some(byte);
        }
    }
    None
}

/// Binary floating-point operations recognised inside AGX3's 6-byte `0x09` ALU form
/// (`[0x09, src_a, op_byte, src_b, flags, modifiers]`) and `0x12` minmax form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryFloatOp {
    /// `fadd32` (`op_byte = 0x1c` register-register, `0x14` register-immediate).
    Add,
    /// `fmul32` (`op_byte = 0x1d` register-register, `0x15` register-immediate).
    Mul,
    /// `fmax32` (`b0 = 0x12`, `op_byte = 0x1e`, `byte4 = 0x00`).
    Max,
    /// `fmin32` (`b0 = 0x12`, `op_byte = 0x1e`, `byte4 = 0x01`).
    Min,
}

/// Binary bitwise operations recognised inside AGX3's 10-byte `0x0b` form
/// (`[0x0b, src_a, op_byte, src_b, sub_a, sub_b, 0x00, 0x80, 0x00, 0x00]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitwiseOp {
    /// `ixor32` (`op = 0x1e`, `(sub_a, sub_b) = (0x02, 0x08)`).
    Xor,
    /// `iand32` (`op = 0x1f`, `(sub_a, sub_b) = (0x00, 0x00)`).
    And,
    /// `ior32` (`op = 0x1f`, `(sub_a, sub_b) = (0x02, 0x08)`).
    Or,
}

/// Recognised AGX3 (G15+) instruction forms verified on Apple M3 (`applegpu_g15g`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instruction {
    /// 6-byte register-register `fadd32` / `fmul32` (`b0 = 0x09`, `op in {0x1c, 0x1d}`).
    BinaryFloatReg {
        /// Floating-point operation (`Add` or `Mul`).
        op: BinaryFloatOp,
        /// Encoded first source register byte (byte 1).
        src_a: u8,
        /// Encoded second source register byte (byte 3).
        src_b: u8,
        /// Whether bit 3 of byte 5 (`0xc8` vs `0xc0`) negates `src_b`.
        negate_src_b: bool,
    },
    /// 6-byte register-immediate `fadd32` / `fmul32` (`b0 = 0x09`, `op in {0x14, 0x15}`).
    BinaryFloatImm {
        /// Floating-point operation (`Add` or `Mul`).
        op: BinaryFloatOp,
        /// Encoded 6-bit unsigned float literal byte (byte 1).
        literal: u8,
        /// Encoded register operand byte (byte 3).
        src: u8,
    },
    /// 6-byte `fmax32` / `fmin32` (`b0 = 0x12`, `op = 0x1e`, `byte4 in {0x00, 0x01}`).
    MinMaxFloat {
        /// Min/max operation (`Max` or `Min`).
        op: BinaryFloatOp,
        /// Encoded first source register byte (byte 1).
        src_a: u8,
        /// Encoded second source register byte (byte 3).
        src_b: u8,
    },
    /// 10-byte 32-bit bitwise logic (`b0 = 0x0b`, `op in {0x1e, 0x1f}`).
    Bitwise {
        /// Bitwise operator (`Xor`, `And`, or `Or`).
        op: BitwiseOp,
        /// Encoded first source register byte (byte 1).
        src_a: u8,
        /// Encoded second source register byte (byte 3).
        src_b: u8,
    },
    /// 2-byte threadgroup/execution termination (`0x0e 0x00`).
    Stop,
}

impl Instruction {
    /// Decodes a recognised AGX3 instruction at the start of `bytes`, returning `(instruction, byte_length)`.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<(Self, usize)> {
        if let [0x0e, 0x00, ..] = bytes {
            return Some((Self::Stop, 2));
        }
        if let [0x09, b1, b2, b3, b4, b5, ..] = *bytes {
            match (b2, b4, b5 & 0xf7) {
                (0x1c, 0x00, 0xc0) => {
                    return Some((
                        Self::BinaryFloatReg {
                            op: BinaryFloatOp::Add,
                            src_a: b1,
                            src_b: b3,
                            negate_src_b: (b5 & 0x08) != 0,
                        },
                        6,
                    ));
                }
                (0x1d, 0x00, 0xc0) => {
                    return Some((
                        Self::BinaryFloatReg {
                            op: BinaryFloatOp::Mul,
                            src_a: b1,
                            src_b: b3,
                            negate_src_b: (b5 & 0x08) != 0,
                        },
                        6,
                    ));
                }
                (0x14, 0x80, 0xc0) if float_literal_value(b1).is_some() => {
                    return Some((Self::BinaryFloatImm { op: BinaryFloatOp::Add, literal: b1, src: b3 }, 6));
                }
                (0x15, 0x80, 0xc0) if float_literal_value(b1).is_some() => {
                    return Some((Self::BinaryFloatImm { op: BinaryFloatOp::Mul, literal: b1, src: b3 }, 6));
                }
                _ => {}
            }
        }
        if let [0x12, src_a, 0x1e, src_b, sel, 0xc0, ..] = *bytes {
            let op = match sel {
                0x00 => BinaryFloatOp::Max,
                0x01 => BinaryFloatOp::Min,
                _ => return None,
            };
            return Some((Self::MinMaxFloat { op, src_a, src_b }, 6));
        }
        if let [0x0b, src_a, op_byte, src_b, sub_a, sub_b, 0x00, 0x80, _, _, ..] = *bytes {
            let op = match (op_byte, sub_a, sub_b) {
                (0x1e, 0x02, 0x08) => BitwiseOp::Xor,
                (0x1f, 0x00, 0x00) => BitwiseOp::And,
                (0x1f, 0x02, 0x08) => BitwiseOp::Or,
                _ => return None,
            };
            return Some((Self::Bitwise { op, src_a, src_b }, 10));
        }
        None
    }

    /// Encodes a recognised AGX3 instruction back to its exact hardware machine-code bytes.
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        match self {
            Self::BinaryFloatReg { op, src_a, src_b, negate_src_b } => {
                let op_byte = match op {
                    BinaryFloatOp::Mul => 0x1d,
                    BinaryFloatOp::Add | BinaryFloatOp::Max | BinaryFloatOp::Min => 0x1c,
                };
                let b5 = if negate_src_b { 0xc8 } else { 0xc0 };
                vec![0x09, src_a, op_byte, src_b, 0x00, b5]
            }
            Self::BinaryFloatImm { op, literal, src } => {
                let op_byte = match op {
                    BinaryFloatOp::Mul => 0x15,
                    BinaryFloatOp::Add | BinaryFloatOp::Max | BinaryFloatOp::Min => 0x14,
                };
                vec![0x09, literal, op_byte, src, 0x80, 0xc0]
            }
            Self::MinMaxFloat { op, src_a, src_b } => {
                let sel = u8::from(op == BinaryFloatOp::Min);
                vec![0x12, src_a, 0x1e, src_b, sel, 0xc0]
            }
            Self::Bitwise { op, src_a, src_b } => {
                let (op_byte, s4, s5) = match op {
                    BitwiseOp::Xor => (0x1e, 0x02, 0x08),
                    BitwiseOp::And => (0x1f, 0x00, 0x00),
                    BitwiseOp::Or => (0x1f, 0x02, 0x08),
                };
                vec![0x0b, src_a, op_byte, src_b, s4, s5, 0x00, 0x80, 0x00, 0x00]
            }
            Self::Stop => vec![0x0e, 0x00],
        }
    }
}
