//! Hardware-verified AGX3 (`applegpu_g15g`, Apple M3) instruction decoding and round-trip tests.
#![allow(clippy::expect_used, clippy::panic, clippy::indexing_slicing)]

use agx::isa::agx3::{
    ArchiveAudit, BinaryFloatOp, BitwiseOp, Instruction, MatrixDtype, audit_text, encode_float_literal,
    float_literal_value,
};

#[test]
fn agx3_six_bit_float_literals_round_trip_without_approximation() {
    let exact_cases = [
        (0x81_u8, 0.0_f32),
        (0x83, 0.03125),
        (0x8f, 0.21875),
        (0x91, 0.25),
        (0xa1, 0.5),
        (0xb1, 1.0),
        (0xb9, 1.5),
        (0xc1, 2.0),
        (0xc9, 3.0),
        (0xe1, 8.0),
        (0xff, 30.0),
    ];
    for (byte, want) in exact_cases {
        assert_eq!(float_literal_value(byte), Some(want), "byte 0x{byte:02x}");
        assert_eq!(encode_float_literal(want), Some(byte), "value {want}");
    }
    // All 64 encodings round-trip uniquely
    for idx in 0_u8..64 {
        let b = 0x81 | (idx << 1);
        let v = float_literal_value(b).expect("valid literal");
        assert_eq!(encode_float_literal(v), Some(b));
    }
    // Unrepresentable values refuse cleanly
    for bad in [-1.0_f32, 0.1, 32.0, f32::INFINITY, f32::NAN] {
        assert_eq!(encode_float_literal(bad), None);
    }
    assert_eq!(float_literal_value(0x00), None);
    assert_eq!(float_literal_value(0x7f), None);
}

#[test]
fn hardware_verified_g15g_instructions_decode_and_reencode_byte_for_byte() {
    let cases: &[(&[u8], Instruction)] = &[
        (
            &[0x09, 0x05, 0x1c, 0x01, 0x00, 0xc0],
            Instruction::BinaryFloatReg { op: BinaryFloatOp::Add, src_a: 0x05, src_b: 0x01, negate_src_b: false },
        ),
        (
            &[0x09, 0x05, 0x1d, 0x01, 0x00, 0xc0],
            Instruction::BinaryFloatReg { op: BinaryFloatOp::Mul, src_a: 0x05, src_b: 0x01, negate_src_b: false },
        ),
        (
            &[0x09, 0x05, 0x1c, 0x01, 0x00, 0xc8],
            Instruction::BinaryFloatReg { op: BinaryFloatOp::Add, src_a: 0x05, src_b: 0x01, negate_src_b: true },
        ),
        (
            &[0x09, 0x05, 0x1d, 0x01, 0x00, 0xc8],
            Instruction::BinaryFloatReg { op: BinaryFloatOp::Mul, src_a: 0x05, src_b: 0x01, negate_src_b: true },
        ),
        (
            &[0x09, 0xb9, 0x14, 0x01, 0x80, 0xc0],
            Instruction::BinaryFloatImm { op: BinaryFloatOp::Add, literal: 0xb9, src: 0x01 },
        ),
        (
            &[0x09, 0xc9, 0x15, 0x01, 0x80, 0xc0],
            Instruction::BinaryFloatImm { op: BinaryFloatOp::Mul, literal: 0xc9, src: 0x01 },
        ),
        (
            &[0x12, 0x03, 0x1e, 0x05, 0x00, 0xc0],
            Instruction::MinMaxFloat { op: BinaryFloatOp::Max, src_a: 0x03, src_b: 0x05 },
        ),
        (
            &[0x12, 0x03, 0x1e, 0x05, 0x01, 0xc0],
            Instruction::MinMaxFloat { op: BinaryFloatOp::Min, src_a: 0x03, src_b: 0x05 },
        ),
        (
            &[0x0b, 0x05, 0x1e, 0x01, 0x02, 0x08, 0x00, 0x80, 0x00, 0x00],
            Instruction::Bitwise { op: BitwiseOp::Xor, src_a: 0x05, src_b: 0x01 },
        ),
        (
            &[0x0b, 0x05, 0x1f, 0x01, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00],
            Instruction::Bitwise { op: BitwiseOp::And, src_a: 0x05, src_b: 0x01 },
        ),
        (
            &[0x0b, 0x05, 0x1f, 0x01, 0x02, 0x08, 0x00, 0x80, 0x00, 0x00],
            Instruction::Bitwise { op: BitwiseOp::Or, src_a: 0x05, src_b: 0x01 },
        ),
        (&[0x0e, 0x00], Instruction::Stop),
        (&[0x06, 0x80], Instruction::Wait { mask: 0x80 }),
        (&[0x06, 0x00], Instruction::Wait { mask: 0x00 }),
        (
            &[0x09, 0x01, 0x1e, 0x05, 0x81, 0x08, 0x02, 0xc0],
            Instruction::Fma32 { payload: [0x01, 0x1e, 0x05, 0x81, 0x08, 0x02] },
        ),
        (
            &[0xcf, 0x02, 0x56, 0x02, 0x01, 0x88, 0x0b, 0x01, 0x4a, 0x42, 0x24, 0x01],
            Instruction::SimdgroupMma {
                dtype: MatrixDtype::HalfToFloat,
                raw: [0xcf, 0x02, 0x56, 0x02, 0x01, 0x88, 0x0b, 0x01, 0x4a, 0x42, 0x24, 0x01],
            },
        ),
        (
            &[0xcf, 0x00, 0x56, 0x04, 0x02, 0x08, 0x04, 0x06, 0x10, 0x62, 0x8c, 0x00],
            Instruction::SimdgroupMma {
                dtype: MatrixDtype::HalfToHalf,
                raw: [0xcf, 0x00, 0x56, 0x04, 0x02, 0x08, 0x04, 0x06, 0x10, 0x62, 0x8c, 0x00],
            },
        ),
        (
            &[0xcf, 0x02, 0x56, 0x02, 0x00, 0x04, 0x08, 0x09, 0xd4, 0x43, 0x24, 0x01],
            Instruction::SimdgroupMma {
                dtype: MatrixDtype::FloatToFloat,
                raw: [0xcf, 0x02, 0x56, 0x02, 0x00, 0x04, 0x08, 0x09, 0xd4, 0x43, 0x24, 0x01],
            },
        ),
    ];

    for (raw, expected) in cases {
        let (decoded, len) = Instruction::decode(raw).expect("recognised AGX3 instruction");
        assert_eq!(len, raw.len());
        assert_eq!(decoded, *expected);
        assert_eq!(decoded.encode(), *raw);
    }

    let mut stream = Vec::new();
    stream.extend_from_slice(&[0x06, 0x80, 0x06, 0x00, 0x06, 0x00]);
    stream.extend_from_slice(&[0xcf, 0x02, 0x56, 0x02, 0x01, 0x88, 0x0b, 0x01, 0x4a, 0x42, 0x24, 0x01]);
    stream.extend_from_slice(&[0xcf, 0x02, 0x54, 0x02, 0x00, 0x08, 0x0a, 0x01, 0xca, 0x43, 0x24, 0x01]);
    stream.extend_from_slice(&[0x0e, 0x00]);
    assert_eq!(audit_text(&stream), ArchiveAudit { hmma_count: 2, wait_mem_count: 1, nop_count: 2 });
}
