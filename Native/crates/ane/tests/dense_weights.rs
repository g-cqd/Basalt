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

#[test]
fn dense256_int8_bank_packing_matches_h15g_anec_format_and_rejects_bad_lengths() {
    use ane::weights::{DENSE256_INT8_PACKED_BYTES, pack_dense256_int8};

    let mut weights = vec![0_u8; 65_536];
    for r in 0_usize..256 {
        for c in 0_usize..256 {
            weights[r * 256 + c] = u8::try_from((r + c) & 0x7f).expect("7-bit value fits u8");
        }
    }
    let mut scales = Vec::with_capacity(512);
    for _ in 0..256 {
        scales.extend_from_slice(&0x3400_u16.to_le_bytes());
    }
    let packed = pack_dense256_int8(&weights, &scales).expect("pack int8");
    assert_eq!(packed.len(), DENSE256_INT8_PACKED_BYTES);
    // Bank 0 starts with 16 fp16 scales (`0x3400`), followed by column 0 rows 0..15, ending with 32 zero pad bytes!
    assert_eq!(&packed[0..4], &[0x00, 0x34, 0x00, 0x34]);
    assert_eq!(&packed[32..48], &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    assert_eq!(&packed[4128..4160], &[0_u8; 32]);
    // Bank 15 starts at 15 * 0x1040 = 62,400: row 240, col 0 has `(240+0)&0x7f = 112`
    let b15 = 15 * 0x1040;
    assert_eq!(packed[b15 + 32], 112);

    assert!(pack_dense256_int8(&[0; 10], &scales).is_err());
    assert!(pack_dense256_int8(&weights, &[0; 10]).is_err());
}
