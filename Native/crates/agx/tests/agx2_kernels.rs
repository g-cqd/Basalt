//! Two assembly-authored arithmetic blocks, executed behind the compiler's I/O and metadata shell.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing, clippy::arithmetic_side_effects)]

mod support;

use std::path::PathBuf;

use agx::isa::agx2_assembly::assemble;
use agx::isa::agx2_block::replace;

fn floats(bytes: &[u8]) -> Vec<f32> {
    assert!(bytes.len().is_multiple_of(4));
    bytes.as_chunks::<4>().0.iter().map(|&word| f32::from_le_bytes(word)).collect()
}

#[test]
fn handwritten_blocks_replace_all_original_arithmetic_and_match_both_gpus_exactly() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.join("tests/hardware/handwritten");
    let mut hand_outputs = 0;
    for machine in ["m1-26B5101f", "m2pro-26B5112a"] {
        let directory = root.join(machine);
        let x = floats(&std::fs::read(directory.join("x.bin")).expect("x inputs"));
        let y = floats(&std::fs::read(directory.join("y.bin")).expect("y inputs"));
        let baseline = floats(&std::fs::read(directory.join("baseline.output.bin")).expect("baseline"));
        assert_eq!((x.len(), y.len(), baseline.len()), (4096, 4096, 4096));
        for (i, ((&x, &y), &actual)) in x.iter().zip(&y).zip(&baseline).enumerate() {
            let expected_x = f64::from(i32::try_from(i * 37 % 257).expect("grid") - 128) / 8.0;
            let expected_y = f64::from(i32::try_from(i * 13 % 97).expect("grid") - 48) / 8.0;
            assert_eq!(f64::from(x).to_bits(), expected_x.to_bits());
            assert_eq!(f64::from(y).to_bits(), expected_y.to_bits());
            // These bounded dyadic inputs/products/sums are exact in both binary32 and binary64.
            assert_eq!(f64::from(actual).to_bits(), (1.5 * expected_x + expected_y + 1.5).to_bits());
        }
        let shell = std::fs::read(directory.join("shell.text")).expect("original code");
        let original = std::fs::read(directory.join("expected.bin")).expect("entire original arithmetic block");
        assert_eq!(original.len(), 14);
        let offsets: Vec<_> =
            shell.windows(original.len()).enumerate().filter(|(_, part)| *part == original).map(|(i, _)| i).collect();
        assert_eq!(offsets.len(), 1);
        for name in ["abs-affine-clip", "product-affine"] {
            let captured_source =
                std::fs::read_to_string(directory.join(format!("{name}.agx"))).expect("captured source");
            let source = std::fs::read_to_string(manifest.join(format!("../../kernels/agx2/{name}.agx")))
                .expect("current source");
            assert_eq!(captured_source, source, "source identity");
            let code = assemble(&source).expect("typed assembly");
            assert_eq!(code, std::fs::read(directory.join(format!("{name}.bin"))).expect("machine code"));
            assert_eq!(code.len(), original.len());
            assert_ne!(code, original, "both compiler-produced arithmetic instructions are replaced");
            let patched = replace(&shell, offsets[0], &original, &code).expect("checked splice");
            assert_eq!(patched, std::fs::read(directory.join(format!("{name}.text"))).expect("complete patched code"));
            let output =
                floats(&std::fs::read(directory.join(format!("{name}.output.bin"))).expect("hardware outputs"));
            assert_eq!(output.len(), 4096);
            let mut changed = 0;
            for (i, ((&x, &y), &actual)) in x.iter().zip(&y).zip(&output).enumerate() {
                let (x, y) = (f64::from(x), f64::from(y));
                let expected = if name == "abs-affine-clip" {
                    (0.5 * (1.5 * x.abs() - y)).clamp(0.0, 1.0)
                } else {
                    1.5 * x * y - 1.5
                };
                assert_eq!(f64::from(actual).to_bits(), expected.to_bits(), "{machine}/{name} index={i}");
                changed += usize::from(actual.to_bits() != baseline[i].to_bits());
                hand_outputs += 1;
            }
            assert!(changed > 4000, "not an unedited source recompile");
        }
    }
    assert_eq!(hand_outputs, 16_384);
}

#[test]
fn bounded_splicing_preserves_neighbors_and_refuses_unsafe_boundaries_or_growth() {
    let old = assemble("fadd32.long r0, r0.discard, 1.5").expect("old");
    let new = assemble("fmul32.long r0, r0.discard, 0.5").expect("new");
    let mut code = vec![0; 64];
    code.extend(&old);
    code.extend([0x88, 0]); // stop
    let edited = replace(&code, 64, &old, &new).expect("replace arithmetic only");
    assert_eq!(&edited[..64], &code[..64]);
    assert_eq!(&edited[70..], &code[70..]);
    assert!(replace(&code, 65, &old, &new).is_err());
    assert!(replace(&code, usize::MAX, &old, &new).is_err());
    assert!(replace(&code, 64, &new, &old).is_err());
    assert!(replace(&code, 64, &old, &new[..4]).is_err());
    assert!(replace(&code, 64, &[], &[]).is_err());
    let mut stop = old.clone();
    stop[..2].copy_from_slice(&[0x88, 0]);
    assert!(replace(&code, 64, &old, &stop).is_err(), "not a control-flow editor");
    let mut unknown_prefix = code.clone();
    unknown_prefix[0] = 0xff;
    unknown_prefix[1] = 0xff;
    assert!(replace(&unknown_prefix, 64, &old, &new).is_err());
    assert!(replace(&code, 64, &old[..5], &new[..5]).is_err(), "no truncated instructions");
    // A word beginning inside a preceding instruction is not an established boundary, even if it decodes.
    let mut inside = vec![0x62, 0x81];
    inside.extend(&old);
    inside.extend([0x88, 0]);
    assert!(replace(&inside, 2, &old, &new).is_err());
}
