//! Checked, equal-size replacement of an arithmetic region inside an AGX2 code buffer.
//! This does not rewrite an archive, relocate code or validate resource/hazard/ABI compatibility.

use super::agx2::{Item, decode};
use super::agx2_operand::error;
use crate::Error;

/// Maximum raw code size accepted by the initial focused-block editor.
pub const MAX_CODE_BYTES: usize = 1 << 20;

/// Replace an exact arithmetic region, preserving every other code byte.
///
/// # Errors
/// Refuses wrong preimage, growth, empty/truncated regions, noninstruction start offsets, ambiguous
/// decoding before the region, and nonarithmetic old/new instructions. Both sides must be complete
/// sequences of the six supported float arithmetic forms. No automatic padding is inserted.
pub fn replace(code: &[u8], offset: usize, expected: &[u8], replacement: &[u8]) -> Result<Vec<u8>, Error> {
    if code.len() > MAX_CODE_BYTES || expected.is_empty() || expected.len() != replacement.len() {
        return Err(error("code limit, empty region or unequal replacement length"));
    }
    let end = offset.checked_add(expected.len()).ok_or_else(|| error("region offset overflow"))?;
    if code.get(offset..end) != Some(expected) {
        return Err(error("arithmetic region preimage does not match"));
    }
    check_start(code, offset)?;
    check_arithmetic(expected)?;
    check_arithmetic(replacement)?;
    let mut output = code.to_vec();
    output.get_mut(offset..end).ok_or_else(|| error("region leaves code"))?.copy_from_slice(replacement);
    Ok(output)
}

fn check_start(code: &[u8], target: usize) -> Result<(), Error> {
    for item in decode(code) {
        match item {
            Item::Instruction(instruction) => {
                if instruction.offset == target {
                    return Ok(());
                }
                if instruction.offset > target {
                    break;
                }
            }
            Item::Padding { offset, length } => {
                if offset.saturating_add(length) > target {
                    break;
                }
            }
            Item::Unknown { .. } => break,
        }
    }
    Err(error("replacement does not start at an established instruction boundary"))
}

fn check_arithmetic(bytes: &[u8]) -> Result<(), Error> {
    for item in decode(bytes) {
        let Item::Instruction(instruction) = item else {
            return Err(error("region contains padding or unknown code"));
        };
        let end =
            instruction.offset.checked_add(instruction.length).ok_or_else(|| error("instruction offset overflow"))?;
        if end > bytes.len()
            || !matches!(
                instruction.descriptor.class,
                "FAdd16InstructionDesc"
                    | "FAdd32InstructionDesc"
                    | "FMul16InstructionDesc"
                    | "FMul32InstructionDesc"
                    | "FMAdd16InstructionDesc"
                    | "FMAdd32InstructionDesc"
            )
        {
            return Err(error("region contains incomplete or unsupported arithmetic"));
        }
    }
    Ok(())
}
