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

/// Parses a decimal literal without first rounding the source through a host float parser.
///
/// Only plain decimal notation is accepted, with an optional minus sign. Trailing fractional zeros
/// are harmless; scientific/hex notation is intentionally outside this initial assembly grammar.
/// Every AGX2 literal is an integer multiple of 1/64, hence has at most six decimal fractional places.
///
/// # Errors
/// Refuses malformed or inexact literals, including decimal values that merely round to a literal.
pub fn parse_float(text: &str) -> Result<f32, crate::Error> {
    let fail = || crate::Error::Malformed {
        what: "AGX2 literal",
        detail: "expected an exact plain-decimal AGX2 literal".into(),
    };
    let (negative, magnitude) = text.strip_prefix('-').map_or((false, text), |rest| (true, rest));
    let mut parts = magnitude.split('.');
    let whole = parts.next().unwrap_or("");
    let fraction = parts.next().unwrap_or("");
    if parts.next().is_some()
        || whole.is_empty()
        || !whole.bytes().chain(fraction.bytes()).all(|byte| byte.is_ascii_digit())
    {
        return Err(fail());
    }
    let whole = whole.trim_start_matches('0');
    let fraction = fraction.trim_end_matches('0');
    if whole.len() > 2 || fraction.len() > 6 {
        return Err(fail());
    }
    let integral = if whole.is_empty() { 0 } else { whole.parse::<u32>().map_err(|_| fail())? };
    let mut units = integral.checked_mul(1_000_000).ok_or_else(fail)?;
    let mut place = 100_000_u32;
    for digit in fraction.bytes() {
        let term = u32::from(digit.saturating_sub(b'0')).checked_mul(place).ok_or_else(fail)?;
        units = units.checked_add(term).ok_or_else(fail)?;
        place /= 10;
    }
    for bits in 0..128_u8 {
        let exponent = (bits >> 4) & 7;
        let numerator = if exponent == 0 {
            u32::from(bits & 15)
        } else {
            u32::from(16 | (bits & 15)) << exponent.saturating_sub(1)
        };
        if numerator.checked_mul(15_625) == Some(units) {
            return Ok(float_value(bits | if negative { 128 } else { 0 }));
        }
    }
    Err(fail())
}
