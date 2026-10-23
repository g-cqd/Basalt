//! The literal codec and fixed-length encoder judged against retained, fresh-process GPU executions.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

mod support;

use std::collections::HashSet;
use std::path::PathBuf;

use agx::isa::agx2_edit::Encoding;
use agx::isa::agx2_immediate::{float_bits, float_value};

#[test]
fn all_literal_expansions_match_the_independent_reference_and_encode_without_rounding() {
    let golden = std::fs::read_to_string(support::corpus("g14s").join("immediates.tsv")).expect("reference literals");
    let mut count = 0;
    for line in golden.lines().filter(|line| !line.starts_with('#')) {
        let (encoded, expanded) = line.split_once('\t').expect("literal row");
        let bits = u8::from_str_radix(encoded, 16).expect("literal");
        let expanded = u32::from_str_radix(expanded, 16).expect("binary32 bits");
        assert_eq!(float_value(bits).to_bits(), expanded, "{line}");
        assert_eq!(float_bits(f32::from_bits(expanded)), Some(bits), "{line}");
        count += 1;
    }
    assert_eq!(count, 256);
    assert_eq!(float_bits(0.0), Some(0));
    assert_eq!(float_bits(-0.0), Some(128));
    for value in [0.1, 1.01, 32.0, f32::MIN_POSITIVE, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert_eq!(float_bits(value), None, "never approximate an unrepresentable constant");
    }
}

fn modifier(value: f32, bits: u128) -> f32 {
    let absolute = if bits & 1 != 0 { value.abs() } else { value };
    if bits & 2 != 0 { -absolute } else { absolute }
}

#[test]
fn every_literal_and_all_tested_modifier_saturation_combinations_match_both_gpus_bit_for_bit() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/hardware/agx2-edits");
    let original = Encoding::from_bytes(&[0x2a, 0x81, 0xc0, 0x82, 3, 0]).expect("controlled fadd32");
    let initial = [0.0, -0.5, 0.25, -100.0];
    let mut outputs = 0;
    for machine in ["m1-26B5101f", "m2pro-26B5112a"] {
        let results = std::fs::read_to_string(root.join(machine).join("results.tsv")).expect("hardware capture");
        let mut literals = HashSet::new();
        let mut modifiers = HashSet::new();
        for line in results.lines().filter(|line| !line.starts_with('#')) {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 8);
            let assignments: Vec<_> = fields[1]
                .split(',')
                .map(|assignment| {
                    let (name, value) = assignment.split_once('=').expect("assignment");
                    (name, value.parse::<u128>().expect("field value"))
                })
                .collect();
            let encoding = original.with_fields(&assignments).expect("encoding exercised by the GPU");
            assert_eq!(support::hex(&encoding.to_bytes()), fields[2], "{machine}/{}", fields[0]);
            assert_eq!(fields[3], "ok", "GPU completion, not merely pipeline creation");
            let literal = u8::try_from(encoding.field("B").expect("literal field")).expect("8-bit literal");
            let a = encoding.field("Am").expect("source modifier");
            let b = encoding.field("Bm").expect("literal modifier");
            let saturate = encoding.field("S").expect("saturation bit");
            if fields[0].starts_with("literal-") {
                assert!(literals.insert(literal), "no duplicate literals");
                assert_eq!((a, b, saturate), (0, 0, 0));
            } else {
                assert!(fields[0].starts_with("mod-"));
                assert!(modifiers.insert((a, b, saturate)), "no duplicate modifier cases");
                assert_eq!(literal, 0x38);
            }
            for (index, input) in initial.iter().enumerate() {
                let sum = modifier(*input, a) + modifier(float_value(literal), b);
                let expected = if saturate == 0 { sum } else { sum.clamp(0.0, 1.0) };
                let actual = u32::from_str_radix(fields[4 + index], 16).expect("captured binary32");
                assert_eq!(actual, expected.to_bits(), "{machine}/{} input={input}", fields[0]);
                outputs += 1;
            }
        }
        assert_eq!(literals.len(), 256);
        assert_eq!(modifiers.len(), 32);
    }
    assert_eq!(outputs, 2304);
}
