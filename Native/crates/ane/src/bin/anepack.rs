//! Offline ANE operand-data encoder; never loads or executes its input.
use ane::weights::{DENSE256_BYTES, Direction, dense256};
use std::io::{Read, Write};
use std::process::ExitCode;
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("anepack: {error}");
            ExitCode::FAILURE
        }
    }
}
fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [action, profile, input, output] = args.as_slice() else {
        return Err("usage: anepack pack|unpack h14g-dense256 SOURCE.raw NEW_OUTPUT.raw".into());
    };
    if profile != "h14g-dense256" {
        return Err("unsupported operand layout (no shape/target inference)".into());
    }
    let direction = match action.as_str() {
        "pack" => Direction::Pack,
        "unpack" => Direction::Unpack,
        _ => return Err("expected pack or unpack".into()),
    };
    let mut data = Vec::new();
    std::fs::File::open(input)?
        .take(u64::try_from(DENSE256_BYTES)?.checked_add(1).ok_or("length overflow")?)
        .read_to_end(&mut data)?;
    let packed = dense256(&data, direction)?;
    std::fs::OpenOptions::new().write(true).create_new(true).open(output)?.write_all(&packed)?;
    Ok(())
}
