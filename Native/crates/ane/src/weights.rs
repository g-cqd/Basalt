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
