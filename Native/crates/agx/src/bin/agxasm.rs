//! Assemble AGX2 arithmetic, or splice an equal-size arithmetic region in a raw code buffer.
//! Does not load or execute its input, infer an ABI, or rewrite a Metal archive.

use std::io::{Read, Write};
use std::process::ExitCode;

use agx::isa::agx2_assembly::{MAX_SOURCE_BYTES, assemble};
use agx::isa::agx2_block::{MAX_CODE_BYTES, replace};
use agx::isa::agx2_kernel_assembly;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("agxasm: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let (output, bytes) = match arguments.as_slice() {
        [source, output] => (output, source_bytes(source)?),
        [command, source, output] if command == "kernel" => (output, kernel(source)?.bytes().to_vec()),
        [command, source, elements, x_bytes, y_bytes, grid_width] if command == "launch-check" => {
            kernel(source)?.validate_launch(
                elements.parse()?,
                x_bytes.parse()?,
                y_bytes.parse()?,
                grid_width.parse()?,
            )?;
            writeln!(std::io::stdout().lock(), "xy_a_v1\tok\t{elements} elements")?;
            return Ok(());
        }
        [command, code, control, source, output] if command == "kernel-splice" => {
            (output, kernel(source)?.replace_entry(&read_limited(code, MAX_CODE_BYTES)?, &kernel(control)?)?)
        }
        [command, code, offset, expected, source, output] if command == "splice" => {
            let offset = if let Some(hex) = offset.strip_prefix("0x") {
                usize::from_str_radix(hex, 16)?
            } else {
                offset.parse()?
            };
            let code = read_limited(code, MAX_CODE_BYTES)?;
            let expected = read_limited(expected, MAX_CODE_BYTES)?;
            (output, replace(&code, offset, &expected, &source_bytes(source)?)?)
        }
        _ => {
            return Err(concat!(
                "usage: agxasm SOURCE.agx NEW_OUTPUT.bin\n",
                "       agxasm splice CODE.text OFFSET EXPECTED.bin SOURCE.agx NEW_CODE.text\n",
                "       agxasm kernel SOURCE.agx NEW_BODY.bin\n",
                "       agxasm kernel-splice CODE.text CONTROL.agx SOURCE.agx NEW_CODE.text\n",
                "       agxasm launch-check SOURCE.agx ELEMENTS X_BYTES Y_BYTES GRID_WIDTH"
            )
            .into());
        }
    };
    std::fs::OpenOptions::new().write(true).create_new(true).open(output)?.write_all(&bytes)?;
    Ok(())
}

fn kernel(path: &str) -> Result<agx::isa::agx2_kernel::Kernel, Box<dyn std::error::Error>> {
    Ok(agx2_kernel_assembly::assemble(std::str::from_utf8(&read_limited(path, MAX_SOURCE_BYTES)?)?)?)
}

fn source_bytes(path: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    Ok(assemble(std::str::from_utf8(&read_limited(path, MAX_SOURCE_BYTES)?)?)?)
}

fn read_limited(path: &str, limit: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.take(u64::try_from(limit)?.saturating_add(1)).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err("input exceeds the focused assembler's size limit".into());
    }
    Ok(bytes)
}
