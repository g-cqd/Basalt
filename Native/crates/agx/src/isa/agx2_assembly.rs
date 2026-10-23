//! A deliberately small textual assembler for typed AGX2 arithmetic blocks.
//!
//! Syntax: `fmadd32.sat.long r0.cache, r1.discard.abs, u6, -1.5`.
//! Optional `.sat`/`.long` mnemonic suffixes, `.cache` on destinations, `.cache`/`.discard`/`.abs`/`.neg`
//! on sources, and `//` line comments. Registers are rN/rNl/rNh or uN/uNl/uNh; literals must be exact.

use super::agx2_arithmetic::{Arithmetic, Opcode};
use super::agx2_immediate::parse_float;
use super::agx2_operand::{Destination, Hint, Register, Source, Value, error};
use crate::Error;

/// Maximum UTF-8 source size accepted by the block assembler.
pub const MAX_SOURCE_BYTES: usize = 1 << 20;
const MAX_INSTRUCTIONS: usize = 65_536;

/// Assemble a nonempty block of supported arithmetic instructions, in order, without hidden padding.
///
/// # Errors
/// Refuses unknown syntax, unsupported operands and source/instruction-count limits. No memory ops,
/// labels, branches, scheduling, ABI inference or automatic padding are implemented.
pub fn assemble(source: &str) -> Result<Vec<u8>, Error> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err(error("assembly source exceeds the size limit"));
    }
    let mut output = Vec::new();
    let mut count = 0_usize;
    for (index, line) in source.lines().enumerate() {
        let code = line.split_once("//").map_or(line, |(prefix, _)| prefix).trim();
        if code.is_empty() {
            continue;
        }
        count = count.saturating_add(1);
        if count > MAX_INSTRUCTIONS {
            return Err(error("too many arithmetic instructions"));
        }
        let instruction = parse_line(code)
            .and_then(|instruction| instruction.encode())
            .map_err(|detail| error(format!("line {}: {detail}", index.saturating_add(1))))?;
        output.extend(instruction.to_bytes());
    }
    if output.is_empty() {
        return Err(error("empty arithmetic block"));
    }
    Ok(output)
}

/// Parse one arithmetic instruction, retaining explicit operand types and requested long encoding.
///
/// # Errors
/// Refuses syntax outside the documented subset. Call `encode` to validate register ranges and literals.
pub fn parse_line(line: &str) -> Result<Arithmetic, Error> {
    if line.len() > MAX_SOURCE_BYTES {
        return Err(error("instruction source exceeds the size limit"));
    }
    let (mnemonic, operands) = line.trim().split_once(char::is_whitespace).ok_or_else(|| error("missing operands"))?;
    let mut parts = mnemonic.split('.');
    let opcode = match parts.next() {
        Some("fadd16") => Opcode::FAdd16,
        Some("fadd32") => Opcode::FAdd32,
        Some("fmul16") => Opcode::FMul16,
        Some("fmul32") => Opcode::FMul32,
        Some("fmadd16") => Opcode::FMAdd16,
        Some("fmadd32") => Opcode::FMAdd32,
        _ => return Err(error("unsupported arithmetic opcode")),
    };
    let (mut saturate, mut long) = (false, false);
    for suffix in parts {
        match suffix {
            "sat" if !saturate => saturate = true,
            "long" if !long => long = true,
            _ => return Err(error("unknown or repeated mnemonic suffix")),
        }
    }
    let mut operands = operands.splitn(5, ',').map(str::trim);
    let destination = parse_destination(operands.next().ok_or_else(|| error("missing destination"))?)?;
    let sources: Result<Vec<_>, _> = operands.map(parse_source).collect();
    let sources = sources?;
    if sources.len() != opcode.arity() {
        return Err(error("wrong arithmetic source count"));
    }
    Ok(Arithmetic { opcode, destination, sources, saturate, long })
}

fn parse_destination(text: &str) -> Result<Destination, Error> {
    let mut parts = text.split('.');
    let register = parse_register(parts.next().unwrap_or(""))?;
    let mut cache = false;
    for suffix in parts {
        if suffix != "cache" || cache {
            return Err(error("invalid destination hint"));
        }
        cache = true;
    }
    Ok(Destination { register, cache })
}

fn parse_source(text: &str) -> Result<Source, Error> {
    if !text.starts_with('r') && !text.starts_with('u') {
        let value = parse_float(text)?;
        return Ok(Source { value: Value::Literal(value), hint: Hint::None, absolute: false, negate: false });
    }
    let mut parts = text.split('.');
    let register = parse_register(parts.next().unwrap_or(""))?;
    let mut source = Source { value: Value::Register(register), hint: Hint::None, absolute: false, negate: false };
    for suffix in parts {
        match suffix {
            "cache" if source.hint == Hint::None => source.hint = Hint::Cache,
            "discard" if source.hint == Hint::None => source.hint = Hint::Discard,
            "abs" if !source.absolute => source.absolute = true,
            "neg" if !source.negate => source.negate = true,
            _ => return Err(error("unknown or repeated source modifier")),
        }
    }
    Ok(source)
}

pub(super) fn parse_register(text: &str) -> Result<Register, Error> {
    let (uniform, number) = if let Some(rest) = text.strip_prefix('r') {
        (false, rest)
    } else if let Some(rest) = text.strip_prefix('u') {
        (true, rest)
    } else {
        return Err(error("expected a general/uniform register or exact float literal"));
    };
    let (number, half) = if let Some(rest) = number.strip_suffix('l') {
        (rest, Some(0))
    } else if let Some(rest) = number.strip_suffix('h') {
        (rest, Some(1))
    } else {
        (number, None)
    };
    if number.is_empty() || !number.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(error("invalid register number"));
    }
    let index: u16 = number.parse().map_err(|_| error("register index overflow"))?;
    let register = if let Some(part) = half {
        let index = index
            .checked_mul(2)
            .and_then(|value| value.checked_add(part))
            .ok_or_else(|| error("half register overflow"))?;
        if uniform { Register::Uniform16(index) } else { Register::General16(index) }
    } else if uniform {
        Register::Uniform32(index)
    } else {
        Register::General32(index)
    };
    Ok(register)
}
