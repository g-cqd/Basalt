//! Literal-only unary and four-word maps: encoding, liveness and launch bounds.
#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
use agx::envelope::Envelope;
use agx::isa::agx2_io::Io;
use agx::isa::agx2_kernel_assembly::assemble;
fn source(name: &str) -> String {
    std::fs::read_to_string(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("../../../Benchmarks/KernelRace/{name}.agx")),
    )
    .expect("source")
}
#[test]
fn wide_io_and_index_scale_match_the_independent_reference() {
    for (io, hex) in [
        (Io::ScaleIndex4(1), "0e05002024001000"),
        (Io::Load128 { destination: 4, base: 0, index: 1 }, "0521200e00c0f200"),
        (Io::Store128 { source: 4, base: 2, index: 1 }, "4521240e00c0f200"),
        (Io::Load128Native { destination: 4, base: 0, index: 1 }, "0521200e00c8f200"),
        (Io::Store128Native { source: 4, base: 2, index: 1 }, "4521240e00c8f200"),
    ] {
        let expected: Vec<_> = hex
            .as_bytes()
            .chunks(2)
            .map(|s| u8::from_str_radix(std::str::from_utf8(s).expect("hex"), 16).expect("byte"))
            .collect();
        assert_eq!(io.encode().expect("typed IO").to_bytes(), expected);
    }
    assert!(Io::Load128 { destination: 125, base: 0, index: 1 }.encode().is_err());
}
#[test]
fn map_profiles_refuse_extra_loads_implicit_scalars_missing_scale_and_uninitialized_words() {
    for name in ["scale-map-f32", "scale-map-f16", "scale-wide-f32", "scale-wide-f16"] {
        assert!(assemble(&source(name)).is_ok());
    }
    let native = source("scale-native-f32");
    assert_eq!(assemble(&native).expect("native address mode").bytes().len(), 48);
    for invalid in [
        native.replace("store4_f32_native", "store4_f32"),
        native.replace("load4_f32_native", "scale_index4 r1\nload4_f32_native"),
    ] {
        assert!(assemble(&invalid).is_err(), "mixed address modes");
    }
    let scalar = source("scale-map-f32");
    for invalid in [
        scalar.replace("wait_loads", "load_f32 r2, y, r1\nwait_loads"),
        scalar.replace("1.5", "u6"),
        scalar.replace("r0.discard", "r2.discard"),
    ] {
        assert!(assemble(&invalid).is_err(), "{invalid}");
    }
    let wide = source("scale-wide-f32");
    for invalid in [
        wide.replace("scale_index4 r1", ""),
        wide.replace("scale_index4 r1", "scale_index4 r1\nscale_index4 r1"),
        wide.replace("r4.discard", "r0.discard"),
        wide.replace("fmul32 r7, r7.discard, 1.5", "fmul16 r7l, r7l.discard, 1.5"),
    ] {
        assert!(assemble(&invalid).is_err(), "{invalid}");
    }
}
#[test]
fn short_map_bodies_preserve_the_allocation_floor_and_wide_launches_prove_the_last_word() {
    let map = assemble(&source("scale-map-f32")).expect("map");
    let wide = assemble(&source("scale-wide-f32")).expect("wide");
    for e in [Envelope::G13g26B5101f, Envelope::G14s26B5112a] {
        assert_eq!(e.emit(&map).expect("shorter").len(), 14016);
    }
    assert_eq!(map.bytes().len(), 30);
    assert_eq!(wide.bytes().len(), 56);
    assert!(map.validate_launch(16_777_216, 67_108_864, 67_108_864, 16_777_216).is_ok());
    assert!(wide.validate_launch(4_194_304, 67_108_864, 67_108_864, 4_194_304).is_ok());
    assert!(wide.validate_launch(4_194_305, 67_108_880, 67_108_880, 4_194_305).is_err());
    assert!(wide.validate_launch(1024, 4096, 4096, 1024).is_err(), "four words per lane");
}
