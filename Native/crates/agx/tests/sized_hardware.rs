//! Variable-size archives executed using a precompiled interface library, not runtime source compilation.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use agx::envelope::Envelope;
use agx::isa::agx2_kernel_assembly::assemble;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const COUNTS: [usize; 19] =
    [1, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 65535, 65536];
const GUARD: usize = 256;
fn floats(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.len().is_multiple_of(4));
    bytes.as_chunks::<4>().0.iter().map(|&word| f32::from_le_bytes(word)).collect()
}
fn payload(bytes: &[u8], head: u8, tail: u8, n: usize) -> &[u8] {
    assert_eq!(bytes.len(), 2 * GUARD + n * 4);
    assert!(bytes[..GUARD].iter().all(|&byte| byte == head));
    assert!(bytes[bytes.len() - GUARD..].iter().all(|&byte| byte == tail));
    &bytes[GUARD..GUARD + n * 4]
}

fn verify_image(directory: &Path, envelope: Envelope, name: &str, body_length: usize, image_length: usize) {
    let source = std::fs::read_to_string(directory.join(format!("{name}.agx"))).expect("captured source");
    let kernel = assemble(&source).expect("validated source");
    assert_eq!(kernel.bytes().len(), body_length);
    assert_eq!(std::fs::read(directory.join(format!("{name}.bin"))).expect("raw body"), kernel.bytes());
    let image = std::fs::read(directory.join(format!("{name}.metalar"))).expect("archive");
    assert_eq!(image.len(), image_length);
    assert_eq!(image, envelope.emit(&kernel).expect("current emitter"));
    let text = std::fs::read(directory.join(format!("{name}.text"))).expect("extracted text");
    assert_eq!(&text[..64], &[0; 64]);
    assert_eq!(&text[64..], kernel.bytes());
    if matches!(name, "affine-short" | "product-chain" | "fma-chain-max") {
        let current = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../kernels/agx2/sized/{name}.agx"));
        assert_eq!(source, std::fs::read_to_string(current).expect("current source"));
    }
}

fn oracle(name: &str, x: f32, y: f32, a: f32) -> f64 {
    let (x, y, a) = (f64::from(x), f64::from(y), f64::from(a));
    match name {
        "affine-short" => a * x + 1.5,
        "fma-chain-max" => {
            assert_eq!(a.to_bits(), 1.0_f64.to_bits());
            x + 29.0
        }
        "control" => a * x + y + 1.5,
        other => {
            let steps = if other == "product-chain" {
                10
            } else {
                other.strip_prefix("product-chain-").expect("chain case").parse::<u32>().expect("steps")
            };
            a * x * y - 1.5 + f64::from(steps) * 0.5
        }
    }
}

#[test]
fn resized_bodies_match_exactly_with_opaque_metadata_preserved_on_both_parts() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/hardware");
    let mut outputs = 0;
    for (machine, envelope) in [("m1-26B5101f", Envelope::G13g26B5101f), ("m2pro-26B5112a", Envelope::G14s26B5112a)] {
        let directory = root.join("sized").join(machine);
        assert_eq!(
            std::fs::read(directory.join("interface.metallib")).expect("precompiled library"),
            envelope.library().expect("shipped interface")
        );
        let x = std::fs::read(directory.join("x.bin")).expect("x");
        let y = std::fs::read(directory.join("y.bin")).expect("y");
        // The complete-kernel suite independently checks this same entire signed dyadic grid and seeds.
        assert_eq!(x, std::fs::read(root.join("complete").join(machine).join("x.bin")).expect("verified x grid"));
        assert_eq!(y, std::fs::read(root.join("complete").join(machine).join("y.bin")).expect("verified y grid"));
        let (xs, ys) = (floats(&x), floats(&y));
        for (name, body, image) in [
            ("affine-short", 40, 14016),
            ("product-chain", 106, 14080),
            ("fma-chain-max", 496, 14464),
            ("product-chain-1", 52, 14032),
            ("product-chain-3", 64, 14032),
            ("product-chain-4", 70, 14048),
            ("product-chain-30", 226, 14208),
            ("control", 46, 14016),
        ] {
            verify_image(&directory, envelope, name, body, image);
        }
        let cases = std::fs::read_to_string(directory.join("cases.tsv")).expect("cases");
        let mut seen = HashSet::new();
        for line in cases.lines().filter(|line| !line.starts_with('#')) {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 7);
            let (label, name, n, a) = (
                fields[0],
                fields[1],
                fields[2].parse::<usize>().expect("count"),
                fields[3].parse::<f32>().expect("scalar"),
            );
            assert!(seen.insert((name, n, a.to_bits())));
            assert_eq!((fields[4], fields[5]), ("guarded", "ok"));
            assert_eq!(fields[6], format!("{n} outputs"));
            let path = directory.join("cases").join(label);
            let after_x = std::fs::read(path.join("x.after.bin")).expect("x allocation");
            let after_y = std::fs::read(path.join("y.after.bin")).expect("y allocation");
            assert_eq!(payload(&after_x, 0xa5, 0x3c, n), &x[..n * 4], "input unchanged");
            let actual = floats(payload(&after_y, 0x5a, 0xc3, n));
            for (i, value) in actual.iter().enumerate() {
                assert_eq!(
                    f64::from(*value).to_bits(),
                    oracle(name, xs[i], ys[i], a).to_bits(),
                    "{machine}/{label} index={i}"
                );
                outputs += 1;
            }
        }
        let mut expected = HashSet::new();
        for name in ["affine-short", "product-chain", "fma-chain-max"] {
            let a = if name == "fma-chain-max" { 1.0_f32 } else { 1.5_f32 };
            for n in COUNTS {
                expected.insert((name, n, a.to_bits()));
            }
            if name != "fma-chain-max" {
                for a in [0.0_f32, -1.5, 3.0] {
                    expected.insert((name, 33, a.to_bits()));
                }
            }
        }
        for name in ["product-chain-1", "product-chain-3", "product-chain-4", "product-chain-30", "control"] {
            expected.insert((name, 65, 1.5_f32.to_bits()));
        }
        assert_eq!(seen, expected);
    }
    assert_eq!(outputs, 869_864);
}
