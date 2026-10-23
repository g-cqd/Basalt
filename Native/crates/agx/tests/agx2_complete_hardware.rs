//! Complete-body execution over guarded buffers; the compiler supplies metadata, not executable bytes.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use agx::isa::agx2_kernel::{BODY_BYTES, ENTRY_OFFSET};
use agx::isa::agx2_kernel_assembly::assemble;
use std::collections::HashSet;
use std::path::Path;
use std::path::PathBuf;

const COUNTS: [usize; 19] =
    [1, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 65535, 65536];
const GUARD: usize = 256;

fn floats(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.len().is_multiple_of(4));
    bytes.as_chunks::<4>().0.iter().map(|&word| f32::from_le_bytes(word)).collect()
}

fn guards(bytes: &[u8], prefix: u8, suffix: u8, elements: usize) -> bool {
    bytes.len() == GUARD * 2 + elements * 4
        && bytes[..GUARD].iter().all(|&byte| byte == prefix)
        && bytes[bytes.len() - GUARD..].iter().all(|&byte| byte == suffix)
}

fn verify_inputs(x: &[u8], y: &[u8]) {
    let seeds = [
        (-0.0_f32, 0.0_f32),
        (0.0, -0.0),
        (-0.0, -0.0),
        (0.0, 0.0),
        (0.5, -0.25),
        (0.5, -0.5),
        (0.5, -1.25),
        (16.0, -6.0),
        (-16.0, 6.0),
    ];
    let (xs, ys) = (floats(x), floats(y));
    assert_eq!((xs.len(), ys.len()), (65536, 65536));
    for (i, (&x, &y)) in xs.iter().zip(&ys).enumerate() {
        let (expected_x, expected_y) = if let Some(pair) = seeds.get(i) {
            (f64::from(pair.0), f64::from(pair.1))
        } else {
            (
                f64::from(i32::try_from(i * 37 % 257).expect("grid") - 128) / 8.0,
                f64::from(i32::try_from(i * 13 % 97).expect("grid") - 48) / 8.0,
            )
        };
        assert_eq!(f64::from(x).to_bits(), expected_x.to_bits());
        assert_eq!(f64::from(y).to_bits(), expected_y.to_bits());
    }
}

fn verify_programs(root: &Path) {
    let control_source = std::fs::read_to_string(root.join("control.agx")).expect("control source");
    let control = assemble(&control_source).expect("typed control");
    let text = std::fs::read(root.join("compiler.text")).expect("compiler code");
    assert_eq!(&text[ENTRY_OFFSET..], control.bytes());
    let archive = std::fs::read(root.join("envelope.metalar")).expect("envelope");
    let offsets: Vec<_> =
        archive.windows(BODY_BYTES).enumerate().filter(|(_, word)| *word == control.bytes()).map(|(i, _)| i).collect();
    assert_eq!(offsets.len(), 1);
    for name in ["abs-affine-clip", "product-affine"] {
        let source = std::fs::read_to_string(root.join(format!("{name}.agx"))).expect("captured source");
        let current = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../kernels/agx2/complete/{name}.agx"));
        assert_eq!(source, std::fs::read_to_string(current).expect("current complete source"));
        let kernel = assemble(&source).expect("complete typed body");
        assert_eq!(kernel.bytes(), std::fs::read(root.join(format!("{name}.bin"))).expect("body bytes"));
        assert_eq!(
            kernel.replace_entry(&text, &control).expect("whole entry"),
            std::fs::read(root.join(format!("{name}.text"))).expect("complete code")
        );
        let patched = std::fs::read(root.join(format!("{name}.metalar"))).expect("patched archive");
        let offset = offsets[0];
        assert_eq!(patched.len(), archive.len());
        assert_eq!(&patched[..offset], &archive[..offset], "metadata/prefix unchanged");
        assert_eq!(&patched[offset..offset + BODY_BYTES], kernel.bytes());
        assert_eq!(&patched[offset + BODY_BYTES..], &archive[offset + BODY_BYTES..], "metadata/suffix unchanged");
    }
}

fn oracle(program: &str, x: f32, y: f32, scale: f32) -> f64 {
    let (x, y, a) = (f64::from(x), f64::from(y), f64::from(scale));
    // Every operation is exact on this bounded dyadic domain. Saturation canonicalizes <=0 to +0,
    // as the separately inspected reference saturate64 specifies; no tolerance or NaN folding.
    match program {
        "control" => a * x + y + 1.5,
        "product-affine" => a * x * y - 1.5,
        "abs-affine-clip" => {
            let value = 0.5 * (a * x.abs() - y);
            if value <= 0.0 { 0.0 } else { value.min(1.0) }
        }
        _ => panic!("unsupported oracle {program}"),
    }
}

#[test]
fn every_complete_body_launch_preserves_guards_and_matches_exactly_on_both_gpus() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/hardware/complete");
    let mut total = 0;
    for machine in ["m1-26B5101f", "m2pro-26B5112a"] {
        let directory = root.join(machine);
        verify_programs(&directory);
        let x = std::fs::read(directory.join("x.bin")).expect("input x");
        let y = std::fs::read(directory.join("y.bin")).expect("input y");
        verify_inputs(&x, &y);
        let (xs, ys) = (floats(&x), floats(&y));
        let cases = std::fs::read_to_string(directory.join("cases.tsv")).expect("hardware cases");
        let mut seen = HashSet::new();
        for line in cases.lines().filter(|line| !line.starts_with('#')) {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 7);
            let (label, program, n, scale) = (
                fields[0],
                fields[1],
                fields[2].parse::<usize>().expect("count"),
                fields[3].parse::<f32>().expect("scale"),
            );
            assert!(seen.insert((program, n, scale.to_bits())), "duplicate case");
            assert_eq!((fields[4], fields[5]), ("guarded", "ok"));
            assert_eq!(fields[6], format!("{n} outputs"));
            let path = directory.join("cases").join(label);
            let after_x = std::fs::read(path.join("x.after.bin")).expect("all x bytes");
            let after_y = std::fs::read(path.join("y.after.bin")).expect("all y bytes");
            assert!(guards(&after_x, 0xa5, 0x3c, n), "{machine}/{label} x guards");
            assert!(guards(&after_y, 0x5a, 0xc3, n), "{machine}/{label} y guards");
            assert_eq!(&after_x[GUARD..GUARD + n * 4], &x[..n * 4], "input is read only");
            let values = floats(&after_y[GUARD..GUARD + n * 4]);
            for (i, actual) in values.iter().enumerate() {
                let expected = oracle(program, xs[i], ys[i], scale);
                assert_eq!(f64::from(*actual).to_bits(), expected.to_bits(), "{machine}/{label} index={i}");
                total += 1;
            }
        }
        let mut expected = HashSet::new();
        for program in ["abs-affine-clip", "product-affine"] {
            for n in COUNTS {
                expected.insert((program, n, 1.5_f32.to_bits()));
            }
            for scale in [0.0_f32, -1.5, 3.0] {
                expected.insert((program, 33, scale.to_bits()));
            }
        }
        expected.insert(("control", 4096, 1.5_f32.to_bits()));
        for scale in [0.0_f32, -1.5, 3.0] {
            expected.insert(("control", 33, scale.to_bits()));
        }
        assert_eq!(seen, expected, "complete coverage, not merely a matching subset");
    }
    assert_eq!(total, 587_998);
}

#[test]
fn a_controlled_raw_write_to_x_is_rejected_statically_and_detected_after_gpu_execution() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/hardware/complete");
    for machine in ["m1-26B5101f", "m2pro-26B5112a"] {
        let directory = root.join(machine);
        let negative = directory.join("negative");
        let invalid = std::fs::read_to_string(negative.join("invalid.agx")).expect("invalid source");
        assert!(assemble(&invalid).is_err(), "the supported assembler never emits this store");
        assert!(!negative.join("must-not-exist.bin").exists());
        let static_result = std::fs::read_to_string(negative.join("static-result.txt")).expect("static rejection");
        assert!(static_result.starts_with("exit=1\n"));
        let dynamic_result = std::fs::read_to_string(negative.join("dynamic-result.txt")).expect("dynamic rejection");
        assert!(dynamic_result.starts_with("exit=1\n"));
        assert!(dynamic_result.contains("GPU buffer/guard corruption; snapshots retained"));
        let raw = std::fs::read(negative.join("raw.bin")).expect("intentional validator bypass");
        let good = std::fs::read(directory.join("product-affine.bin")).expect("valid body");
        assert_eq!(raw.len(), BODY_BYTES);
        assert_eq!(&raw[..BODY_BYTES - 10], &good[..BODY_BYTES - 10]);
        let store =
            agx::isa::agx2_io::Io::Store32 { source: 0, base: 0, index: 1 }.encode().expect("raw wrong-buffer store");
        assert_eq!(&raw[BODY_BYTES - 10..BODY_BYTES - 2], store.to_bytes());
        let guards_dir = negative.join("guards");
        let x = std::fs::read(guards_dir.join("x.after.bin")).expect("actual GPU x snapshot");
        let y = std::fs::read(guards_dir.join("y.after.bin")).expect("actual GPU y snapshot");
        assert!(guards(&x, 0xa5, 0x3c, 3));
        assert!(guards(&y, 0x5a, 0xc3, 3));
        for value in floats(&x[GUARD..GUARD + 12]) {
            assert_eq!(value.to_bits(), (-1.5_f32).to_bits());
        }
        assert_eq!(&y[GUARD..GUARD + 12], &std::fs::read(directory.join("y.bin")).expect("original y")[..12]);
        let checks = std::fs::read_to_string(guards_dir.join("checks.tsv")).expect("live gate");
        assert!(checks.contains("x_unchanged\tfalse"));
    }
}

#[test]
fn guard_checks_detect_changed_prefix_suffix_or_allocation_size() {
    let mut valid = vec![0x5a; GUARD];
    valid.extend([0; 12]);
    valid.extend([0xc3; GUARD]);
    assert!(guards(&valid, 0x5a, 0xc3, 3));
    for index in [0, GUARD - 1, GUARD + 12, valid.len() - 1] {
        let mut corrupted = valid.clone();
        corrupted[index] ^= 1;
        assert!(!guards(&corrupted, 0x5a, 0xc3, 3));
    }
    assert!(!guards(&valid[..valid.len() - 1], 0x5a, 0xc3, 3));
}
