//! Fixed dense plans match independent assembly and refuse mismatched launches.
#![allow(clippy::expect_used, clippy::arithmetic_side_effects)]
use agx::envelope::Envelope;
use agx::isa::agx2_dense::{DenseKernel, INPUT_BYTES, OUTPUT_BYTES};
#[test]
fn generated_dense_bodies_match_independent_reference_and_relocate_without_touching_symbols() {
    for (name, kernel, words) in [
        ("scalar", DenseKernel::c256s16().expect("scalar"), 8),
        ("blocked4", DenseKernel::c256s16_four().expect("blocked"), 12),
        ("scalar-loop", DenseKernel::c256s16_loop().expect("scalar loop"), 8),
        ("blocked4-loop", DenseKernel::c256s16_four_loop().expect("blocked loop"), 12),
    ] {
        let golden = std::fs::read(
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/corpus/dense-plan/{name}.bin")),
        )
        .expect("reference");
        assert_eq!(kernel.bytes(), golden);
        assert_eq!(kernel.register_word_budget(), words);
        let archive = Envelope::G14s26B5112a.emit_dense(&kernel).expect("archive");
        let slices = agx::container::slices(&archive).expect("slices");
        let image =
            slices.iter().find(|s| s.kind == agx::container::SliceKind::Gpu).expect("GPU").macho().expect("macho");
        let objects = image.nested().expect("nested");
        let (_, object) = objects.first().expect("compute");
        let text = object.section("__TEXT", "__text").expect("text");
        assert_eq!(text.bytes.as_slice().get(64..), Some(kernel.bytes()));
        assert_eq!(object.symbols.iter().find(|s| s.name == "_agc.main").expect("entry").value, 64);
    }
}
#[test]
fn packed_dense_launch_contract_rejects_wrong_scalar_bits_spans_and_geometry() {
    assert!(DenseKernel::validate_launch(INPUT_BYTES, OUTPUT_BYTES, 16, 256, 4096).is_ok());
    for args in [
        (INPUT_BYTES - 4, OUTPUT_BYTES, 16, 256, 4096),
        (INPUT_BYTES, OUTPUT_BYTES, 4096, 1, 4096),
        (INPUT_BYTES, OUTPUT_BYTES, 16, 256, 4096_f32.to_bits()),
        (INPUT_BYTES, OUTPUT_BYTES + 4, 16, 256, 4096),
    ] {
        assert!(DenseKernel::validate_launch(args.0, args.1, args.2, args.3, args.4).is_err());
    }
}
