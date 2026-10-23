//! Inspect, encode or edit AGX2 instruction fields. Never executes its input.

use std::io::Write;
use std::process::ExitCode;

use agx::isa::agx2_edit::Encoding;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("agxword: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let out = &mut std::io::stdout().lock();
    match arguments.as_slice() {
        [command, class, length, fields @ ..] if command == "--assemble" => {
            let encoding = Encoding::from_fields(class, length.parse()?, &assignments(fields)?)?;
            write_hex(&encoding, out)?;
        }
        [hex, fields @ ..] => {
            let encoding = Encoding::from_bytes(&hex_bytes(hex)?)?;
            if fields.is_empty() {
                writeln!(out, "{} ({})", encoding.descriptor().name, encoding.descriptor().class)?;
                for field in encoding.descriptor().merged {
                    if let Some(value) = encoding.field(field.name) {
                        writeln!(out, "{}={value:#x}", field.name)?;
                    }
                }
            } else {
                write_hex(&encoding.with_fields(&assignments(fields)?)?, out)?;
            }
        }
        _ => {
            return Err(concat!(
                "usage: agxword LITTLE_ENDIAN_HEX [FIELD=UNSIGNED_VALUE ...]\n",
                "       agxword --assemble REFERENCE_CLASS LENGTH FIELD=VALUE ..."
            )
            .into());
        }
    }
    Ok(())
}

fn hex_bytes(hex: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if hex.is_empty() || hex.len() > 24 || !hex.len().is_multiple_of(2) || !hex.is_ascii() {
        return Err("expected 1 to 12 bytes of hexadecimal".into());
    }
    hex.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Ok(u8::from_str_radix(std::str::from_utf8(pair)?, 16)?))
        .collect()
}

fn assignments(arguments: &[String]) -> Result<Vec<(&str, u128)>, Box<dyn std::error::Error>> {
    arguments
        .iter()
        .map(|argument| {
            let (name, value) = argument.split_once('=').ok_or("expected FIELD=VALUE")?;
            let number = if let Some(hex) = value.strip_prefix("0x") {
                u128::from_str_radix(hex, 16)?
            } else {
                value.parse()?
            };
            Ok((name, number))
        })
        .collect()
}

fn write_hex(encoding: &Encoding, out: &mut impl Write) -> std::io::Result<()> {
    for byte in encoding.to_bytes() {
        write!(out, "{byte:02x}")?;
    }
    writeln!(out)
}
