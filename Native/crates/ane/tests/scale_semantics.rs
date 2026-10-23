//! Hardware captures are compared bit for bit, with a separately checked integer rounding oracle.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

mod scale_support;

use std::path::PathBuf;

use scale_support::{Rounding, halfwords, multiply_normal};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/scale")
}

fn hex(text: &str) -> u16 {
    u16::from_str_radix(text, 16).expect("hex halfword")
}

#[test]
fn the_integer_oracle_agrees_with_python_and_refuses_domains_it_does_not_model() {
    let golden = std::fs::read_to_string(root().join("normal-products.tsv")).expect("independent golden");
    let mut count = 0;
    for line in golden.lines().filter(|line| !line.starts_with('#')) {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 4);
        let (a, b) = (hex(fields[0]), hex(fields[1]));
        assert_eq!(multiply_normal(a, b, Rounding::Even), Some(hex(fields[2])), "{line}");
        assert_eq!(multiply_normal(a, b, Rounding::Away), Some(hex(fields[3])), "{line}");
        count += 1;
    }
    assert_eq!(count, 4096);
    for (a, b) in [(0, 0x3c00), (1, 0x3c00), (0x7c00, 0x3c00), (0x7e00, 0x3c00), (0x7bff, 0x4000), (0x400, 0x400)] {
        assert_eq!(multiply_normal(a, b, Rounding::Away), None);
    }
}

#[test]
fn captured_scalar_products_match_nearest_away_not_nearest_even_on_all_three_machines() {
    let mut total = 0;
    for machine in ["m1-26B5101f", "m2pro-26B5112a", "m3-25G241"] {
        let directory = root().join("hardware").join(machine);
        let cases = std::fs::read_to_string(directory.join("cases.tsv")).expect("hardware cases");
        let mut count = 0;
        for line in cases.lines().filter(|line| !line.starts_with('#')) {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 3);
            let (case, coefficient) = (fields[0], hex(fields[2]));
            let input = halfwords(&std::fs::read(directory.join(format!("{case}.input.bin"))).expect("input"));
            let output = halfwords(&std::fs::read(directory.join(format!("{case}.output.bin"))).expect("output"));
            assert_eq!(input.len(), 4096);
            assert_eq!(output.len(), input.len());
            let mut even_mismatches = 0;
            for (i, (&x, &actual)) in input.iter().zip(&output).enumerate() {
                let expected_input = 0x3000 + i % 2048 + if i >= 2048 { 0x8000 } else { 0 };
                assert_eq!(usize::from(x), expected_input, "{machine}: input grid");
                let away = multiply_normal(x, coefficient, Rounding::Away).expect("normal product");
                let even = multiply_normal(x, coefficient, Rounding::Even).expect("normal product");
                assert_eq!(actual, away, "{machine}/{case} x={x:04x} expected={away:04x} actual={actual:04x}");
                even_mismatches += usize::from(actual != even);
                total += 1;
            }
            let expected_even_mismatches = match case {
                "three" | "negative_three" => 684,
                "onepointone" => 4,
                "fraction" | "negative_fraction" | "nearone" => 0,
                _ => panic!("unexpected case {case}"),
            };
            assert_eq!(even_mismatches, expected_even_mismatches, "{machine}/{case}");
            count += 1;
        }
        assert_eq!(count, 6);
    }
    assert_eq!(total, 73_728);
}

#[test]
fn the_compilers_scalar_field_matches_the_typed_half_constant_but_is_not_a_general_instruction_decoder() {
    for (target, offset, width, length) in [("h13g", 0x1b6, 2, 504), ("h14g", 0x9a, 2, 196), ("h15g", 0x98, 4, 232)] {
        let directory = root().join("compiler").join(target);
        let baseline = std::fs::read(directory.join("three.hwx")).expect("baseline");
        let baseline_image = ane::Image::parse(&baseline).expect("HWX");
        let baseline_text = baseline_image.section("__TEXT", "__text").expect("text").bytes.expect("payload");
        for (case, bits) in [
            ("three", 0x4200),
            ("fraction", 0x4233),
            ("onepointone", 0x3c66),
            ("nearone", 0x3c01),
            ("negative_fraction", 0xc233),
            ("negative_three", 0xc200),
        ] {
            let data = std::fs::read(directory.join(format!("{case}.hwx"))).expect("compiler capture");
            let image = ane::Image::parse(&data).expect("HWX");
            let text = image.section("__TEXT", "__text").expect("text").bytes.expect("payload").as_slice();
            assert_eq!(text.len(), length, "{target}/{case}");
            let expected =
                if width == 2 { u32::from(bits).to_le_bytes() } else { scale_support::f32_bits(bits).to_le_bytes() };
            assert_eq!(&text[offset..offset + width], &expected[..width], "{target}/{case}");
            assert_eq!(&text[..offset], &baseline_text.as_slice()[..offset], "{target}/{case}");
            assert_eq!(&text[offset + width..], &baseline_text.as_slice()[offset + width..], "{target}/{case}");
        }
        let control = std::fs::read(directory.join("unit-control.hwx")).expect("unit control");
        let control_image = ane::Image::parse(&control).expect("control HWX");
        let control_text = control_image.section("__TEXT", "__text").expect("text").bytes.expect("payload");
        let changed = control_text.as_slice().iter().zip(baseline_text.as_slice()).filter(|(a, b)| a != b).count();
        assert!(changed > width, "unit multiplication changed the lowering; don't infer a universal operand site");
    }
}
