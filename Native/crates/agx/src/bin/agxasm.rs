//! Assemble AGX2 code, perform checked legacy splices, or emit a resized pinned-envelope archive.
//! Does not execute input or infer a general metadata/ABI schema.

use std::io::{Read, Write};
use std::process::ExitCode;

use agx::envelope::Envelope;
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
        [command, target, output] if command == "dense4-pack" => {
            let envelope = Envelope::named(target).ok_or("unsupported captured envelope")?;
            (output, envelope.emit_dense(&agx::isa::agx2_dense::DenseKernel::c256s16_four()?)?)
        }
        [command, target, output] if command == "dense-loop-pack" => {
            let envelope = Envelope::named(target).ok_or("unsupported captured envelope")?;
            (output, envelope.emit_dense(&agx::isa::agx2_dense::DenseKernel::c256s16_loop()?)?)
        }
        [command, target, output] if command == "dense4-loop-pack" => {
            let envelope = Envelope::named(target).ok_or("unsupported captured envelope")?;
            (output, envelope.emit_dense(&agx::isa::agx2_dense::DenseKernel::c256s16_four_loop()?)?)
        }
        [command, target, output] if command == "dense-tiled2-pack" => {
            let envelope = Envelope::named(target).ok_or("unsupported captured envelope")?;
            (output, envelope.emit_dense(&agx::isa::agx2_dense::DenseKernel::c256s16_tiled2_loop()?)?)
        }
        [command, output] if command == "dense-tiled2-body" => {
            (output, agx::isa::agx2_dense::DenseKernel::c256s16_tiled2_loop()?.bytes().to_vec())
        }
        [command, output] if command == "dense4-body" => {
            (output, agx::isa::agx2_dense::DenseKernel::c256s16_four()?.bytes().to_vec())
        }
        [command, target, output] if command == "dense-pack" => {
            let envelope = Envelope::named(target).ok_or("unsupported captured envelope")?;
            (output, envelope.emit_dense(&agx::isa::agx2_dense::DenseKernel::c256s16()?)?)
        }
        [command, output] if command == "dense-body" => {
            (output, agx::isa::agx2_dense::DenseKernel::c256s16()?.bytes().to_vec())
        }
        [source, output] => (output, source_bytes(source)?),
        [command, x, y, width, height, offset] if command == "dense-check" || command == "dense-tiled2-check" => {
            let validate = if command == "dense-tiled2-check" {
                agx::isa::agx2_dense::DenseKernel::validate_tiled2_launch
            } else {
                agx::isa::agx2_dense::DenseKernel::validate_launch
            };
            validate(x.parse()?, y.parse()?, width.parse()?, height.parse()?, offset.parse()?)?;
            writeln!(std::io::stdout().lock(), "dense256s16 ok")?;
            return Ok(());
        }
        [command, target, source, output] if command == "pack" => {
            let envelope = Envelope::named(target).ok_or("unsupported captured envelope")?;
            (output, envelope.emit(&kernel(source)?)?)
        }
        [command, target, output] if command == "library" => {
            let envelope = Envelope::named(target).ok_or("unsupported captured envelope")?;
            (output, envelope.library()?.to_vec())
        }
        [command, source, output] if command == "kernel" => (output, kernel(source)?.bytes().to_vec()),
        [command, source, elements, x_bytes, y_bytes, grid_width] if command == "launch-check" => {
            let kernel = kernel(source)?;
            kernel.validate_launch(elements.parse()?, x_bytes.parse()?, y_bytes.parse()?, grid_width.parse()?)?;
            writeln!(std::io::stdout().lock(), "{}\tok\t{elements} elements", kernel.profile().name())?;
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
                "       agxasm pack CAPTURED_ENVELOPE SOURCE.agx NEW_ARCHIVE.metalar\n",
                "       agxasm library CAPTURED_ENVELOPE NEW_LIBRARY.metallib\n",
                "       agxasm dense-pack CAPTURED_ENVELOPE NEW_ARCHIVE.metalar\n",
                "       agxasm dense4-pack CAPTURED_ENVELOPE NEW_ARCHIVE.metalar\n",
                "       agxasm dense-loop-pack CAPTURED_ENVELOPE NEW_ARCHIVE.metalar\n",
                "       agxasm dense4-loop-pack CAPTURED_ENVELOPE NEW_ARCHIVE.metalar\n",
                "       agxasm dense-tiled2-pack CAPTURED_ENVELOPE NEW_ARCHIVE.metalar\n",
                "       agxasm dense-tiled2-body NEW_BODY.bin\n",
                "       agxasm dense4-body NEW_BODY.bin\n",
                "       agxasm dense-body NEW_BODY.bin\n",
                "       agxasm dense-check X_BYTES Y_BYTES WIDTH HEIGHT OFFSET_WORD\n",
                "       agxasm dense-tiled2-check X_BYTES Y_BYTES WIDTH HEIGHT OFFSET_WORD\n",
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
