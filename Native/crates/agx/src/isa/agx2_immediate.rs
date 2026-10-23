//! The reference's 8-bit floating literal format for AGX2 arithmetic operands (not AGX3).

/// Expands an AGX2 floating literal exactly to binary32, including negative zero.
///
/// Bit 7 is sign, bits 6...4 are exponent, and bits 3...0 are fraction. There are no infinities or
/// NaNs in this format. This decodes only the literal bits, not the operand's register/immediate tag.
#[must_use]
pub fn float_value(bits: u8) -> f32 {
    let fraction = bits & 15;
    let significand = f32::from(16 | fraction);
    let magnitude = match (bits >> 4) & 7 {
        0 => f32::from(fraction) / 64.0,
        1 => significand / 64.0,
        2 => significand / 32.0,
        3 => significand / 16.0,
        4 => significand / 8.0,
        5 => significand / 4.0,
        6 => significand / 2.0,
        _ => significand,
    };
    if bits & 128 == 0 { magnitude } else { -magnitude }
}

/// Returns the exact literal encoding, refusing values that would need rounding.
///
/// The bounded 256-entry search also preserves the sign of zero. No floating-point tolerance or
/// approximate constant substitution is used.
#[must_use]
pub fn float_bits(value: f32) -> Option<u8> {
    (0..=u8::MAX).find(|&bits| float_value(bits).to_bits() == value.to_bits())
}
