//! Generated dense task text against every compiler capture, plus domain refusals.
#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
use ane::descriptor::{DenseShape, IoOrder, TEXT_BYTES};

type Golden = (u32, u32, u32, u32, Vec<u8>);

fn goldens(file: &str) -> Vec<Golden> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/descriptor").join(file);
    std::fs::read_to_string(path)
        .expect("goldens")
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| {
            let f: Vec<_> = line.split('\t').collect();
            let hex = f[4]
                .as_bytes()
                .chunks(2)
                .map(|p| u8::from_str_radix(std::str::from_utf8(p).expect("hex"), 16).expect("byte"))
                .collect();
            (
                f[0].parse().expect("cin"),
                f[1].parse().expect("cout"),
                f[2].parse().expect("s"),
                f[3].parse().expect("est"),
                hex,
            )
        })
        .collect()
}

fn check(file: &str, order: IoOrder, count: usize) {
    let all = goldens(file);
    assert_eq!(all.len(), count);
    for (cin, cout, s, estimate, expected) in all {
        let text = DenseShape::new(cin, cout, s).expect("in domain").text(estimate, order).expect("text");
        assert_eq!(text.len(), TEXT_BYTES);
        assert_eq!(text, expected, "shape {cin}x{cout} seq {s}");
    }
}

#[test]
fn all_202_output_after_input_captures_are_reproduced_byte_for_byte() {
    check("dense-shapes-h14g.tsv", IoOrder::OutputAfterInput, 202);
}

#[test]
fn all_64_output_before_input_captures_are_reproduced_byte_for_byte() {
    check("dense-shapes-h14g-output-first.tsv", IoOrder::OutputBeforeInput, 64);
}

#[test]
fn shape_changes_alter_only_modelled_words_and_the_estimate_and_io_order_are_the_callers() {
    let make = |s: u32, estimate: u32, order| {
        DenseShape::new(256, 256, s).expect("shape").text(estimate, order).expect("text")
    };
    let words = |a: &[u8], b: &[u8]| -> Vec<usize> {
        (0..TEXT_BYTES).step_by(4).filter(|&i| a[i..i + 4] != b[i..i + 4]).collect()
    };
    let a = make(16, 2, IoOrder::OutputAfterInput);
    assert_eq!(words(&a, &make(32, 2, IoOrder::OutputAfterInput)), [0x100, 0x10c, 0x140, 0x144, 0x148, 0x14c, 0x154]);
    assert_eq!(words(&a, &make(16, 9, IoOrder::OutputAfterInput)), [0x14]);
    assert_eq!(words(&a, &make(16, 2, IoOrder::OutputBeforeInput)), [0x180, 0x18c]);
}

#[test]
fn shapes_outside_the_verified_domain_are_refused_not_extrapolated() {
    for (cin, cout, s) in [
        (256, 128, 16),
        (1024, 1024, 16),
        (768, 768, 16),
        (100, 256, 16),
        (256, 256, 24),
        (256, 256, 0),
        (256, 256, 272),
        (0, 256, 16),
        (2048, 64, 16),
        (u32::MAX, u32::MAX, 16),
    ] {
        assert!(DenseShape::new(cin, cout, s).is_err(), "{cin}x{cout} s{s}");
    }
}
