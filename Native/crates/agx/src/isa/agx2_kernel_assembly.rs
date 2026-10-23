//! Textual complete-kernel assembly for the explicit `xy_a_v1`/`xy_a_v2` profiles.

use super::agx2_assembly::{MAX_SOURCE_BYTES, parse_line, parse_register};
use super::agx2_io::Io;
use super::agx2_kernel::{Instruction, Kernel, Profile};
use super::agx2_operand::{Register, error};
use crate::Error;

/// Parse, mechanically validate and encode a complete, explicitly profiled kernel body.
///
/// # Errors
/// Refuses unsupported ABIs, malformed I/O syntax, limits and every complete-kernel validation error.
pub fn assemble(source: &str) -> Result<Kernel, Error> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err(error("kernel source exceeds the size limit"));
    }
    let mut lines = source.lines().enumerate().filter_map(|(index, line)| {
        let code = line.split_once("//").map_or(line, |(code, _)| code).trim();
        (!code.is_empty()).then_some((index.saturating_add(1), code))
    });
    let (_, declaration) = lines.next().ok_or_else(|| error("missing ABI declaration"))?;
    let mut words = declaration.split_whitespace();
    if words.next() != Some(".abi") {
        return Err(error("missing complete-kernel ABI declaration"));
    }
    let profile = match words.next() {
        Some("xy_a_v1") => Profile::Fixed,
        Some("xy_a_v2") => Profile::Sized,
        Some("xy_a_v3") => Profile::Scratch,
        Some("xy_map_v1") => Profile::Map,
        Some("xy_map4_v1") => Profile::Map4,
        _ => return Err(error("unsupported complete-kernel ABI")),
    };
    if words.next().is_some() {
        return Err(error("extra ABI declaration fields"));
    }
    let mut instructions = Vec::new();
    for (number, line) in lines {
        if instructions.len() >= 64 {
            return Err(error("too many focused kernel instructions"));
        }
        instructions.push(parse(line).map_err(|detail| error(format!("line {number}: {detail}")))?);
    }
    Kernel::with_profile(profile, &instructions)
}

fn parse(line: &str) -> Result<Instruction, Error> {
    let (mnemonic, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let operands: Vec<_> = rest.splitn(4, ',').map(str::trim).collect();
    let io = match (mnemonic, operands.as_slice()) {
        ("grid_x", [destination]) => Io::GridX(register(destination)?),
        ("scale_index4", [index]) => Io::ScaleIndex4(register(index)?),
        ("load4_f32_native", [destination, buffer, index]) => {
            Io::Load128Native { destination: register(destination)?, base: binding(buffer)?, index: register(index)? }
        }
        ("store4_f32_native", [buffer, index, source]) => {
            Io::Store128Native { source: register(source)?, base: binding(buffer)?, index: register(index)? }
        }
        ("load4_f32", [destination, buffer, index]) => {
            Io::Load128 { destination: register(destination)?, base: binding(buffer)?, index: register(index)? }
        }
        ("store4_f32", [buffer, index, source]) => {
            Io::Store128 { source: register(source)?, base: binding(buffer)?, index: register(index)? }
        }
        ("load_f32", [destination, buffer, index]) => {
            Io::Load32 { destination: register(destination)?, base: binding(buffer)?, index: register(index)? }
        }
        ("store_f32", [buffer, index, source]) => {
            Io::Store32 { source: register(source)?, base: binding(buffer)?, index: register(index)? }
        }
        ("wait_loads", [""]) => Io::WaitLoads,
        ("stop", [""]) => Io::Stop,
        _ => return Ok(Instruction::Arithmetic(parse_line(line)?)),
    };
    Ok(Instruction::Io(io))
}

fn register(text: &str) -> Result<u16, Error> {
    if let Register::General32(index) = parse_register(text)? {
        Ok(index)
    } else {
        Err(error("I/O requires an unmodified general 32-bit register"))
    }
}

fn binding(text: &str) -> Result<u16, Error> {
    match text {
        "x" => Ok(0),
        "y" => Ok(2),
        _ => Err(error("unknown xy_a_v1 buffer binding")),
    }
}
