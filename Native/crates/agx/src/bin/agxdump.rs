//! `agxdump FILE`: what a Metal binary archive or GPU Mach-O contains.
//! `agxdump text FILE OUT`: writes the first GPU kernel's machine code to `OUT` and its symbols to
//! `OUT.symbols` (`name value` per line), the form the decoder's golden tests read.

use std::fmt::Write as _;
use std::process::ExitCode;

use agx::arch;
use agx::container::{self, SliceKind};

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let outcome = match arguments.as_slice() {
        [path] => run(path).map_err(|error| format!("{path}: {error}")),
        [command, path, out] if command == "text" => {
            extract_text(path, out).map_err(|error| format!("{path}: {error}"))
        }
        _ => {
            eprintln!("usage: agxdump FILE | agxdump text FILE OUT");
            return ExitCode::from(2);
        }
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("agxdump: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    match list(path, &mut std::io::stdout().lock()) {
        Err(error)
            if error.downcast_ref::<std::io::Error>().is_some_and(|io| io.kind() == std::io::ErrorKind::BrokenPipe) =>
        {
            Ok(())
        }
        other => other,
    }
}

fn list(path: &str, out: &mut impl std::io::Write) -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read(path)?;
    for slice in container::slices(&data)? {
        let name = arch::named(slice.cpu_subtype).map_or("unknown", |known| known.name);
        writeln!(
            out,
            "slice {:?} type={:#010x} subtype={:#x} ({name}, {:?}) at {:#x}, {} bytes",
            slice.kind,
            slice.cpu_type,
            slice.cpu_subtype,
            arch::isa(slice.cpu_subtype),
            slice.offset,
            slice.bytes.len()
        )?;
        if slice.kind != SliceKind::Gpu {
            continue;
        }
        let image = slice.macho()?;
        for note in &image.notes {
            writeln!(out, "  note {} ({} bytes)", note.owner, note.bytes.len())?;
        }
        for (holder, object) in image.nested()? {
            writeln!(out, "  object in {holder}: filetype {}", object.file_type)?;
            for section in &object.sections {
                writeln!(
                    out,
                    "    {},{} addr {:#x} {} bytes",
                    section.segment,
                    section.name,
                    section.address,
                    section.bytes.len()
                )?;
            }
            for symbol in &object.symbols {
                writeln!(
                    out,
                    "    symbol {} type {:#x} sect {} value {:#x}",
                    symbol.name, symbol.kind, symbol.section, symbol.value
                )?;
            }
        }
    }
    Ok(())
}

fn extract_text(path: &str, out: &str) -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read(path)?;
    for slice in container::slices(&data)? {
        if slice.kind != SliceKind::Gpu {
            continue;
        }
        for (_, object) in slice.macho()?.nested()? {
            let Some(text) = object.section("__TEXT", "__text") else { continue };
            std::fs::write(out, text.bytes.as_slice())?;
            let mut symbols: Vec<_> = object.symbols.iter().map(|symbol| (symbol.value, symbol.name.clone())).collect();
            symbols.sort();
            let mut listing = String::new();
            for (value, name) in &symbols {
                writeln!(listing, "{name} {value:#x}")?;
            }
            std::fs::write(format!("{out}.symbols"), listing)?;
            return Ok(());
        }
    }
    Err("no GPU kernel in the file".into())
}
