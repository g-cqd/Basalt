//! Golden container boundaries from Python's struct decoder, plus hostile-input regression tests.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use std::fmt::Write as _;
use std::path::PathBuf;

use ane::Image;

fn corpus() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/corpus")
}

fn sample() -> Vec<u8> {
    std::fs::read(corpus().join("h14g/add.hwx")).expect("captured add program")
}

fn fnv1a(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3))
}

#[test]
fn every_capture_agrees_with_the_independent_struct_decoder() {
    let golden = std::fs::read_to_string(corpus().join("structure.tsv")).expect("structure golden");
    let mut count = 0;
    for line in golden.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 10);
        let path = fields[0];
        let bytes = std::fs::read(corpus().join(path)).expect("capture");
        let image = Image::parse(&bytes).expect("read captured HWX");
        assert_eq!(image.header.cpu_type.to_string(), fields[1], "{path}");
        assert_eq!(image.header.cpu_subtype.to_string(), fields[2], "{path}");
        assert_eq!(image.header.flags.to_string(), fields[3], "{path}");
        let commands: Vec<_> =
            image.commands.iter().map(|cmd| format!("{:x}:{:x}", cmd.kind, cmd.bytes.len())).collect();
        assert_eq!(commands.join(","), fields[4], "{path}");
        let sections: Vec<_> = image
            .segments
            .iter()
            .flat_map(|segment| &segment.sections)
            .map(|s| format!("{},{}:{:x}:{:x}:{:x}:{}", s.segment, s.name, s.address, s.size, s.offset, s.alignment))
            .collect();
        assert_eq!(sections.join(";"), fields[5], "{path}");
        let notes: Vec<_> = image.notes.iter().map(|note| format!("{}:{}", note.owner, note.bytes.len())).collect();
        assert_eq!(notes.join(";"), fields[6], "{path}");
        assert_eq!(image.symbols.len().to_string(), fields[7], "{path}");
        let text = image.section("__TEXT", "__text").expect("text section").bytes.expect("file-backed text");
        assert_eq!(text.len().to_string(), fields[8], "{path}");
        assert_eq!(format!("{:016x}", fnv1a(text.as_slice())), fields[9], "{path}");
        assert!(image.compiler.as_ref().expect("compiler").contains("zin_ane_compiler v10.205.4"));
        for (name, section) in [("x", 1), ("y", 2)] {
            assert!(
                image.symbols.iter().any(|s| s.name == name && s.kind == 0xf && s.section == section),
                "{path}: {name}"
            );
        }
        count += 1;
    }
    let files: usize = ["h13g", "h14g", "h15g"]
        .iter()
        .map(|arch| std::fs::read_dir(corpus().join(arch)).expect("architecture directory").count())
        .sum();
    assert_eq!(count, 27, "the corpus shrank");
    assert_eq!(count, files, "capture without a golden");
}

#[test]
fn remote_compiler_versions_keep_the_observed_layout_without_requiring_the_new_note() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/remote");
    for (name, subtype, compiler, text_size, notes) in
        [("m1-26B5101f.hwx", 4, "10.203.3", 504, 2), ("m3-25G241.hwx", 6, "9.510.0", 284, 1)]
    {
        let bytes = std::fs::read(root.join(name)).expect("remote capture");
        let image = Image::parse(&bytes).expect("remote layout");
        assert_eq!(image.header.cpu_subtype, subtype, "{name}");
        assert_eq!(image.notes.len(), notes, "{name}");
        assert!(image.compiler.as_ref().expect("compiler").contains(compiler), "{name}");
        assert_eq!(image.section("__TEXT", "__text").expect("text").size, text_size, "{name}");
    }
}

#[test]
fn virtual_sections_are_not_read_from_file_offset_zero() {
    let bytes = sample();
    let image = Image::parse(&bytes).expect("capture");
    for segment in image.segments.iter().filter(|segment| segment.file_size == 0) {
        assert!(segment.sections.iter().all(|section| section.bytes.is_none()));
    }
    let note = image.notes.iter().find(|note| note.owner == "src model info").expect("source note");
    assert!(std::str::from_utf8(note.bytes.as_slice()).expect("source info").contains("coremltools-version: 9.0"));
    assert_eq!(
        image.notes.iter().find(|note| note.owner == "rt.version").expect("version").bytes.as_slice(),
        &[1, 0, 1, 0]
    );
}

#[test]
fn every_truncation_of_a_capture_is_an_error_not_a_panic() {
    let bytes = sample();
    for end in 0..bytes.len() {
        assert!(Image::parse(&bytes[..end]).is_err(), "accepted truncation at {end:#x}");
    }
}

fn bad_word(bytes: &[u8], offset: usize, value: u32) {
    let mut mutated = bytes.to_vec();
    mutated[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    assert!(Image::parse(&mutated).is_err(), "accepted {value:#x} at {offset:#x}");
}

#[test]
fn malformed_counts_ranges_and_command_relative_notes_are_rejected() {
    let bytes = sample();
    let image = Image::parse(&bytes).expect("capture");
    for (offset, value) in [(0, 0xfeed_facf), (16, u32::MAX), (20, u32::MAX), (36, 0), (36, 8), (36, u32::MAX)] {
        bad_word(&bytes, offset, value);
    }
    bad_word(&bytes, 20, image.header.command_size + 8); // unconsumed bytes in command area
    let segment = image.commands.iter().find(|cmd| cmd.kind == 0x19 && cmd.bytes.len() > 72).expect("section");
    bad_word(&bytes, segment.offset + 64, u32::MAX);
    let text_segment = image.commands.iter().filter(|cmd| cmd.kind == 0x19).nth(3).expect("text segment");
    bad_word(&bytes, text_segment.offset + 72 + 48, 1); // section before parent file range
    let note = image.commands.iter().find(|cmd| cmd.kind == 0x31).expect("note");
    bad_word(&bytes, note.offset + 24, u32::MAX);
    bad_word(&bytes, note.offset + 32, u32::MAX);
    let symtab = image.commands.iter().find(|cmd| cmd.kind == 2).expect("symtab");
    bad_word(&bytes, symtab.offset + 12, u32::MAX);
    bad_word(&bytes, symtab.offset + 16, u32::MAX);
    let mut no_terminator = bytes.clone();
    let strings = symtab.bytes.u32_le(16, "stroff").expect("stroff") as usize;
    let size = symtab.bytes.u32_le(20, "strsize").expect("strsize") as usize;
    no_terminator[strings..strings + size].fill(b'a');
    assert!(Image::parse(&no_terminator).is_err());

    // Even empty duplicate symbol-table commands must not repeatedly expand one shared table.
    let mut duplicate = vec![0; 81];
    duplicate[..4].copy_from_slice(&0xbeef_face_u32.to_le_bytes());
    duplicate[16..20].copy_from_slice(&2_u32.to_le_bytes());
    duplicate[20..24].copy_from_slice(&48_u32.to_le_bytes());
    for offset in [32, 56] {
        for (i, word) in [2_u32, 24, 80, 0, 80, 1].iter().enumerate() {
            duplicate[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    assert!(Image::parse(&duplicate).expect_err("duplicate table").to_string().contains("duplicate"));
}

#[test]
fn unknown_commands_are_retained_without_inventing_semantics() {
    let mut bytes = sample();
    let image = Image::parse(&bytes).expect("capture");
    let offset = image.commands.iter().find(|cmd| cmd.kind == 0x40).expect("opaque command").offset;
    bytes[offset..offset + 4].copy_from_slice(&0xdead_beef_u32.to_le_bytes());
    let parsed = Image::parse(&bytes).expect("unknown ID is allowed");
    assert!(parsed.commands.iter().any(|cmd| cmd.kind == 0xdead_beef));
}

#[test]
fn arbitrary_headers_and_mutated_captures_never_panic() {
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    for length in 0..=256 {
        for _ in 0..50 {
            let mut bytes: Vec<_> = (0..length)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state.to_le_bytes()[0]
                })
                .collect();
            if length >= 32 {
                bytes[..4].copy_from_slice(&0xbeef_face_u32.to_le_bytes());
            }
            let _ = Image::parse(&bytes);
        }
    }
    let bytes = sample();
    let mut accepted = String::new();
    for offset in (0..bytes.len()).step_by(127) {
        let mut mutated = bytes.clone();
        mutated[offset] ^= 0xff;
        if Image::parse(&mutated).is_ok() {
            let _ = write!(accepted, "{offset:x},");
        }
    }
    // Payload bytes and unknown flags are deliberately not validated as an ISA or a signature.
    assert_ne!(accepted, "");
}
