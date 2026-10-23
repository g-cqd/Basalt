//! Integer-only binary16 multiplication oracle, restricted to normal operands and normal results.
//! The exact significand product has at most 22 bits; all work below is O(1) time and space.
#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

#[derive(Clone, Copy)]
pub enum Rounding {
    Even,
    Away,
}

pub fn multiply_normal(a: u16, b: u16, rounding: Rounding) -> Option<u16> {
    let ea = i32::from((a >> 10) & 31);
    let eb = i32::from((b >> 10) & 31);
    if !(1..=30).contains(&ea) || !(1..=30).contains(&eb) {
        return None;
    }
    let exact = u32::from((a & 1023) | 1024) * u32::from((b & 1023) | 1024);
    // Two 11-bit significands produce a 21- or 22-bit product. Keep the leading 11 bits.
    let shift = if exact >= (1 << 21) { 11 } else { 10 };
    let mut exponent = ea + eb + shift - 25;
    let mut significand = exact >> shift;
    let remainder = exact & ((1 << shift) - 1);
    let halfway = 1 << (shift - 1);
    let increase = remainder > halfway
        || (remainder == halfway
            && match rounding {
                Rounding::Even => significand & 1 != 0,
                Rounding::Away => true,
            });
    if increase {
        significand += 1;
    }
    if significand == 2048 {
        significand = 1024;
        exponent += 1;
    }
    if !(1..=30).contains(&exponent) {
        return None;
    }
    let magnitude = (u32::try_from(exponent).expect("normal exponent") << 10) | (significand & 1023);
    Some(((a ^ b) & 0x8000) | u16::try_from(magnitude).expect("normal binary16"))
}

pub fn f32_bits(normal: u16) -> u32 {
    let sign = u32::from(normal & 0x8000) << 16;
    let exponent = (u32::from((normal >> 10) & 31) + 112) << 23;
    sign | exponent | (u32::from(normal & 1023) << 13)
}

pub fn halfwords(bytes: &[u8]) -> Vec<u16> {
    assert_eq!(bytes.len() % 2, 0);
    bytes.as_chunks::<2>().0.iter().map(|&word| u16::from_le_bytes(word)).collect()
}
