//! Observed h14g dense256 FP16 operand packing, not an ANE instruction assembler.
//!
//! Sixteen banks each contain sixteen output rows transposed across 256 input columns.
//! Recovered from two independent normal-half tag captures with ANEC10.205.4 on26B5112a.
//! Other shapes, targets, quantisations and edited-HWX execution are not established.

use crate::{Bytes, Error, malformed};

/// Exact raw byte length of a256x256 FP16 tensor (sixteen8192-byte banks).
pub const DENSE256_BYTES: usize = 131_072;

/// Direction of the bit-preserving dense256 tensor transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    /// Row-major [output,input] to contiguous bank payloads.
    Pack,
    /// Bank payloads back to row-major [output,input].
    Unpack,
}

/// Pack or unpack the exact h14g dense256 operand layout, preserving every input bit.
///
/// # Errors
/// Refuses any other byte length or an inconsistent computed range. This operation creates operand
/// data only; it neither patches a container nor loads/executes a model.
pub fn dense256(input: &[u8], direction: Direction) -> Result<Vec<u8>, Error> {
    if input.len() != DENSE256_BYTES {
        return Err(malformed("dense256 weights", "expected exactly131072 bytes"));
    }
    let mut output = vec![0; DENSE256_BYTES];
    for physical in 0_usize..65_536 {
        // [bank:4][column:8][row-in-bank:4] -> [output-row:8][input-column:8].
        let logical = (physical & 0xf000) | ((physical & 0xf) << 8) | ((physical >> 4) & 0xff);
        let (source, destination) =
            if direction == Direction::Pack { (logical, physical) } else { (physical, logical) };
        let source = source.checked_mul(2).ok_or_else(|| malformed("dense256 weights", "source overflow"))?;
        let destination =
            destination.checked_mul(2).ok_or_else(|| malformed("dense256 weights", "destination overflow"))?;
        let end = destination.checked_add(2).ok_or_else(|| malformed("dense256 weights", "range overflow"))?;
        let bytes = Bytes::new(input).slice(source, 2, "weight halfword")?;
        output
            .get_mut(destination..end)
            .ok_or_else(|| malformed("dense256 weights", "destination leaves payload"))?
            .copy_from_slice(bytes);
    }
    Ok(output)
}

/// Exact packed byte length of a `256 × 256` per-channel INT8 weight bank (`constexpr_affine_dequantize`,
/// verified byte-for-byte on `h14g` and `h15g` ANEC 10.x / macOS 27.2.1 26B131):
/// 16 banks × `0x1040` (4,160) bytes = 66,560 bytes (`32 B` fp16 scales + `4,096 B` transposed int8 + `32 B` zero pad).
pub const DENSE256_INT8_PACKED_BYTES: usize = 66_560;

/// Packs a `256 × 256` row-major INT8 matrix (`weights`, 65,536 bytes) and 256 per-output-channel FP16
/// scales (`scales_fp16`, 512 bytes) into the exact 16-bank `__KERN_0` layout emitted by ANEC for
/// `constexpr_affine_dequantize` on both `h14g` (M2) and `h15g` (M3).
///
/// # Errors
/// Refuses any wrong buffer length.
pub fn pack_dense256_int8(weights: &[u8], scales_fp16: &[u8]) -> Result<Vec<u8>, Error> {
    if weights.len() != 65_536 {
        return Err(malformed("dense256 int8 weights", "expected exactly 65536 int8 weight bytes"));
    }
    if scales_fp16.len() != 512 {
        return Err(malformed("dense256 int8 scales", "expected exactly 512 fp16 scale bytes"));
    }
    let mut output = Vec::with_capacity(DENSE256_INT8_PACKED_BYTES);
    for bank in 0_usize..16 {
        let scale_start = bank.checked_mul(32).ok_or_else(|| malformed("dense256 int8 scales", "overflow"))?;
        let scale_end = scale_start.checked_add(32).ok_or_else(|| malformed("dense256 int8 scales", "overflow"))?;
        output.extend_from_slice(
            scales_fp16
                .get(scale_start..scale_end)
                .ok_or_else(|| malformed("dense256 int8 scales", "bank scale slice out of bounds"))?,
        );
        for col in 0_usize..256 {
            for r in 0_usize..16 {
                let row = bank
                    .checked_mul(16)
                    .and_then(|v| v.checked_add(r))
                    .ok_or_else(|| malformed("dense256 int8 weights", "row overflow"))?;
                let idx = row
                    .checked_mul(256)
                    .and_then(|v| v.checked_add(col))
                    .ok_or_else(|| malformed("dense256 int8 weights", "index overflow"))?;
                let b = *weights
                    .get(idx)
                    .ok_or_else(|| malformed("dense256 int8 weights", "weight index out of bounds"))?;
                output.push(b);
            }
        }
        output.extend_from_slice(&[0_u8; 32]);
    }
    Ok(output)
}
