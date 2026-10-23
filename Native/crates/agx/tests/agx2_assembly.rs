//! Typed arithmetic assembly against a separately generated, pinned reference.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

mod support;

use agx::isa::agx2_assembly::{MAX_SOURCE_BYTES, assemble, parse_line};
use agx::isa::agx2_immediate::{float_value, parse_float};

#[test]
fn every_canonical_assembly_case_has_the_references_exact_bytes() {
    let table = std::fs::read_to_string(support::corpus("g14s").join("assembly.tsv")).expect("assembly golden");
    let mut count = 0;
    for line in table.lines().filter(|line| !line.starts_with('#')) {
        let (source, expected) = line.split_once('\t').expect("source and bytes");
        let encoded = assemble(source).expect(source);
        assert_eq!(support::hex(&encoded), expected, "{source}");
        count += 1;
    }
    assert_eq!(count, 3936);
}

#[test]
fn decimal_parsing_never_silently_rounds_a_source_literal() {
    for bits in 0..=255_u8 {
        let expected = float_value(bits);
        let source = format!("{expected:.6}");
        assert_eq!(parse_float(&source).expect("exact literal").to_bits(), expected.to_bits());
    }
    for text in [
        "1.000000001",
        "0.50000000000000001",
        "31.00000000000000001",
        "0.1",
        "-0.1",
        "1e0",
        "0x1",
        "NaN",
        "inf",
        ".5",
        "--1",
        "1.2.3",
        "1 0",
        "",
        "-",
        "32",
    ] {
        assert!(parse_float(text).is_err(), "{text} must not become a nearby encodable float");
    }
    assert_eq!(parse_float("0001.500000000000000").expect("trailing zeros").to_bits(), 1.5_f32.to_bits());
    assert_eq!(parse_float("-000.000000000").expect("negative zero").to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn the_assembler_refuses_invalid_widths_files_hints_arity_and_unknown_syntax() {
    for source in [
        "fadd16 r0, r0l, r1l",
        "fadd16 r0l, r1, r2l",
        "fadd16 r0l, u1, r2l",
        "fadd32 u0, r0, r1",
        "fadd32 r128, r0, r1",
        "fadd32 r0, r128, r1",
        "fadd32 r0, r128l, r1",
        "fadd32 r0, u256, r1",
        "fadd32 r0, u256l, r1",
        "fadd32 r0, u1.cache, r1",
        "fadd32 r0, u1.discard, r1",
        "fadd32 r0.discard, r1, r2",
        "fadd32 r0, r1.cache.discard, r2",
        "fadd32 r0, r1.abs.abs, r2",
        "fadd32 r0, r1.neg.neg, r2",
        "fadd32 r0.cache.cache, r1, r2",
        "fadd32.sat.sat r0, r1, r2",
        "fadd32.long.long r0, r1, r2",
        "fadd32 r0, r1",
        "fmadd32 r0, r1, r2",
        "fadd32 r0, r1, r2, r3",
        "fadd32 r0, r1, r2, r3, r4, r5",
        "fadd32 r0, 1.000000001, r2",
        "fadd32 r0, r-1, r2",
        "fadd32 r0, r999999999999999999h, r2",
        "fadd32",
        "device_store 0, i32, x, r0, u2_u3, r1, unsigned, 0",
        "stop",
        "loop: fadd32 r0, r1, r2",
        "😀 r0, r1, r2",
    ] {
        assert!(assemble(source).is_err(), "refuse {source}");
    }
    assert!(assemble("// comments only\n").is_err());
    assert!(assemble(&" ".repeat(MAX_SOURCE_BYTES + 1)).is_err());
    assert!(parse_line(&" ".repeat(MAX_SOURCE_BYTES + 1)).is_err());
    let too_many = "fadd16 r0l,0,0\n".repeat(65_537);
    assert!(too_many.len() < MAX_SOURCE_BYTES);
    assert!(assemble(&too_many).expect_err("instruction count limit").to_string().contains("too many"));
}

#[test]
fn a_complete_handwritten_arithmetic_block_has_no_implicit_padding_or_original_arithmetic() {
    let source = "// Explicit register allocation; this slot is exactly 14 bytes.\n\
        fmadd32.long r0.cache, r0.abs.discard, u6, r2.neg.discard // a*abs(x)-y\n\
        fmul32.sat.long r0, r0.discard, 0.5\n";
    let code = assemble(source).expect("focused block");
    assert_eq!(code.len(), 14);
    assert_ne!(support::hex(&code), "ba818c012cc402002a81c0820300");
}

#[test]
fn arbitrary_unicode_and_truncated_valid_source_never_panic() {
    let source = "fmadd32.sat.long r127.cache, u255.abs.neg, r127h.discard, -0.015625";
    for index in 0..source.len() {
        let _ = assemble(&source[..index]);
    }
    let mut state = 0x4153_4d32_5445_5854_u64;
    for length in 0..128 {
        for _ in 0..50 {
            let text: String = (0..length)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    char::from_u32(u32::try_from(state % 0x0011_0000).expect("Unicode range")).unwrap_or('\0')
                })
                .collect();
            let _ = assemble(&text);
        }
    }
}
