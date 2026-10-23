//! Compiler-derived dense operand goldens, not edited-ANE execution evidence.
#![allow(clippy::expect_used, clippy::indexing_slicing, clippy::arithmetic_side_effects)]
use ane::{
    Image,
    weights::{DENSE256_BYTES, Direction, dense256},
};
fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/dense256/{name}")))
        .expect("fixture")
}
#[test]
fn encoder_matches_both_unique_tagged_compiler_payloads_without_copying_a_permutation_table() {
    for (name, shift) in [("low", 0), ("high", 10)] {
        let data = fixture(&format!("{name}.hwx"));
        let image = Image::parse(&data).expect("HWX");
        let raw = image.section("__KERN_0", "__kern_0").expect("banks").bytes.expect("file-backed");
        let source: Vec<_> =
            (0_u16..=u16::MAX).flat_map(|word| (0x3000 + ((word >> shift) & 1023)).to_le_bytes()).collect();
        let packed = dense256(&source, Direction::Pack).expect("encode");
        assert_eq!(packed, raw.as_slice());
        assert_eq!(dense256(&packed, Direction::Unpack).expect("decode"), source);
    }
}
#[test]
fn real_weight_payloads_and_executable_sections_match_for_equivalent_matmul_and_convolution() {
    let a = fixture("matmul.hwx");
    let b = fixture("conv.hwx");
    let a = Image::parse(&a).expect("matmul");
    let b = Image::parse(&b).expect("conv");
    assert_eq!(
        a.section("__TEXT", "__text").expect("text").bytes.expect("payload").as_slice(),
        b.section("__TEXT", "__text").expect("text").bytes.expect("payload").as_slice()
    );
    let source = fixture("weight.bin");
    let packed = dense256(&source[4096..], Direction::Pack).expect("pack");
    for image in [a, b] {
        assert_eq!(image.section("__KERN_0", "__kern_0").expect("banks").bytes.expect("file").as_slice(), packed);
    }
    for bad in [0, 1, DENSE256_BYTES - 1, DENSE256_BYTES + 1] {
        assert!(dense256(&vec![0; bad], Direction::Pack).is_err());
    }
}
