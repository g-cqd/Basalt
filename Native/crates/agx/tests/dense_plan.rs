//! Fixed dense plans match independent assembly and refuse mismatched launches.
#![allow(clippy::expect_used, clippy::panic, clippy::arithmetic_side_effects)]
use agx::envelope::Envelope;
use agx::isa::agx2_dense::{DenseKernel, INPUT_BYTES, OUTPUT_BYTES};
#[test]
fn generated_dense_bodies_match_independent_reference_and_relocate_without_touching_symbols() {
    for (name, kernel, words) in [
        ("scalar", DenseKernel::c256s16().expect("scalar"), 8),
        ("blocked4", DenseKernel::c256s16_four().expect("blocked"), 12),
        ("scalar-loop", DenseKernel::c256s16_loop().expect("scalar loop"), 8),
        ("blocked4-loop", DenseKernel::c256s16_four_loop().expect("blocked loop"), 12),
        ("tiled2-loop", DenseKernel::c256s16_tiled2_loop().expect("tiled2 loop"), 20),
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
fn loop_accumulators_never_alias_the_execution_mask_register() {
    use agx::isa::agx2::{Item, decode};
    for kernel in [
        DenseKernel::c256s16_loop().expect("scalar loop"),
        DenseKernel::c256s16_four_loop().expect("blocked loop"),
        DenseKernel::c256s16_tiled2_loop().expect("tiled loop"),
    ] {
        let mut arithmetic = 0;
        for item in decode(kernel.bytes()) {
            let Item::Instruction(instruction) = item else { panic!("non-instruction in sealed loop") };
            if matches!(instruction.descriptor.name, "fadd32" | "fmadd32") {
                arithmetic += 1;
                assert_eq!(instruction.raw("Dt"), Some(2), "accumulators are uncached FP32");
                assert_ne!(instruction.raw("D"), Some(0), "r0l belongs to control flow");
            }
        }
        assert!(arithmetic > 0);
    }
}

#[test]
fn tiled_launch_does_not_accept_the_one_output_grid() {
    assert!(DenseKernel::validate_tiled2_launch(INPUT_BYTES, OUTPUT_BYTES, 8, 256, 4096).is_ok());
    for args in [
        (INPUT_BYTES, OUTPUT_BYTES, 16, 256, 4096),
        (INPUT_BYTES, OUTPUT_BYTES, 8, 255, 4096),
        (INPUT_BYTES, OUTPUT_BYTES, 7, 256, 4096),
        (INPUT_BYTES - 4, OUTPUT_BYTES, 8, 256, 4096),
        (INPUT_BYTES, OUTPUT_BYTES + 4, 8, 256, 4096),
        (INPUT_BYTES, OUTPUT_BYTES, 8, 256, 4096_f32.to_bits()),
    ] {
        assert!(DenseKernel::validate_tiled2_launch(args.0, args.1, args.2, args.3, args.4).is_err());
    }
}

#[test]
fn packed_dense_launch_contract_rejects_wrong_scalar_bits_spans_and_geometry() {
    assert!(DenseKernel::validate_launch(INPUT_BYTES, OUTPUT_BYTES, 16, 256, 4096).is_ok());
    for args in [
        (INPUT_BYTES, OUTPUT_BYTES, 8, 256, 4096),
        (INPUT_BYTES - 4, OUTPUT_BYTES, 16, 256, 4096),
        (INPUT_BYTES, OUTPUT_BYTES, 4096, 1, 4096),
        (INPUT_BYTES, OUTPUT_BYTES, 16, 256, 4096_f32.to_bits()),
        (INPUT_BYTES, OUTPUT_BYTES + 4, 16, 256, 4096),
    ] {
        assert!(DenseKernel::validate_launch(args.0, args.1, args.2, args.3, args.4).is_err());
    }
}
