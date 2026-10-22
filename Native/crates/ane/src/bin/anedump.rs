//! Prints a captured HWX container, without executing or disassembling its contents.

use std::io::Write;
use std::process::ExitCode;

use ane::Image;

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path] = args.as_slice() else {
        eprintln!("usage: anedump FILE.hwx");
        return ExitCode::from(2);
    };
    let result = list(path, &mut std::io::stdout().lock());
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error)
            if error.downcast_ref::<std::io::Error>().is_some_and(|io| io.kind() == std::io::ErrorKind::BrokenPipe) =>
        {
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("anedump: {error}");
            ExitCode::FAILURE
        }
    }
}

fn list(path: &str, out: &mut impl Write) -> Result<(), Box<dyn std::error::Error>> {
    let data = std::fs::read(path)?;
    let image = Image::parse(&data)?;
    writeln!(
        out,
        "HWX cpu={:#x} subtype={} filetype={} flags={:#x} commands={}",
        image.header.cpu_type,
        image.header.cpu_subtype,
        image.header.file_type,
        image.header.flags,
        image.header.command_count
    )?;
    for command in &image.commands {
        writeln!(out, "  command {:#x} at {:#x}, {} bytes", command.kind, command.offset, command.bytes.len())?;
    }
    for segment in &image.segments {
        writeln!(
            out,
            "  segment {} vm {:#x}+{:#x} file {:#x}+{:#x}",
            segment.name, segment.address, segment.size, segment.offset, segment.file_size
        )?;
        for section in &segment.sections {
            writeln!(
                out,
                "    {},{} addr {:#x} size {:#x} offset {:#x} flags {:#x} file-backed={}",
                section.segment,
                section.name,
                section.address,
                section.size,
                section.offset,
                section.flags,
                section.bytes.is_some()
            )?;
        }
    }
    for note in &image.notes {
        writeln!(out, "  note {} ({} bytes)", note.owner, note.bytes.len())?;
    }
    for symbol in &image.symbols {
        writeln!(
            out,
            "  symbol {} type={:#x} section={} value={:#x}",
            symbol.name, symbol.kind, symbol.section, symbol.value
        )?;
    }
    if let Some(compiler) = &image.compiler {
        writeln!(out, "  compiler:\n{compiler}")?;
    }
    Ok(())
}
