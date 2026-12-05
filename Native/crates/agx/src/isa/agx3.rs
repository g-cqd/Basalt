//! AGX3 (G15+, Apple M3 `applegpu_g15g`) instruction decoding and checked editing.
//!
//! Unlike AGX2 (G13/G14), AGX3 uses an independent variable-length encoding family (`6`, `8`, `10`, `14` B)
//! whose arithmetic, bitwise, literal, and modifier fields were recovered directly from the M3 GPU via
//! fresh-process `MTLBinaryArchive` edit-and-run probes (`docs/domain/agx/0007`, `0016`).

/// Decoded 6-bit unsigned float literal encoded in bits `6..1` (with bit 7 set and bit 0 set)
/// of an AGX3 immediate floating-point operand (`docs/domain/agx/0007`, HARDWARE-VERIFIED on M3).
///
/// Format: bit 7 = `1` (literal present), bits `6..4` = 3-bit exponent `e` (bias 3),
/// bits `3..1` = 3-bit mantissa `m`, bit 0 = `1`.
/// - When `e == 0`: value is `m / 32.0` (`0x81` = `0.0`, `0x83` = `1/32` .. `0x8f` = `7/32`).
/// - When `e > 0`: value is `(1.0 + m / 8.0) * 2^(e - 3)` (`0x91` = `0.25` .. `0xff` = `30.0`).
#[must_use]
pub fn float_literal_value(byte: u8) -> Option<f32> {
    if byte & 0x81 != 0x81 {
        return None;
    }
    let exp = u32::from((byte >> 4) & 0x7);
    let mant = f32::from((byte >> 1) & 0x7);
    let val = if exp == 0 {
        mant / 32.0
    } else {
        let exponent_bits = 124_u32.saturating_add(exp);
        let scale = f32::from_bits(exponent_bits << 23);
        (1.0 + mant / 8.0) * scale
    };
    Some(val)
}

/// Exact inverse of [`float_literal_value`]: encodes `value` only if it matches one of the 64
/// hardware-verified AGX3 6-bit float literals bit-for-bit, never approximating.
#[must_use]
pub fn encode_float_literal(value: f32) -> Option<u8> {
    if !value.is_finite() || value.is_sign_negative() {
        return None;
    }
    for idx in 0_u8..64 {
        let byte = 0x81 | (idx << 1);
        if float_literal_value(byte).is_some_and(|v| v.to_bits() == value.to_bits()) {
            return Some(byte);
        }
    }
    None
}

/// Binary floating-point operations recognised inside AGX3's 6-byte `0x09` ALU form
/// (`[0x09, src_a, op_byte, src_b, flags, modifiers]`) and `0x12` minmax form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryFloatOp {
    /// `fadd32` (`op_byte = 0x1c` register-register, `0x14` register-immediate).
    Add,
    /// `fmul32` (`op_byte = 0x1d` register-register, `0x15` register-immediate).
    Mul,
    /// `fmax32` (`b0 = 0x12`, `op_byte = 0x1e`, `byte4 = 0x00`).
    Max,
    /// `fmin32` (`b0 = 0x12`, `op_byte = 0x1e`, `byte4 = 0x01`).
    Min,
}

/// Binary bitwise operations recognised inside AGX3's 10-byte `0x0b` form
/// (`[0x0b, src_a, op_byte, src_b, sub_a, sub_b, 0x00, 0x80, 0x00, 0x00]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitwiseOp {
    /// `ixor32` (`op = 0x1e`, `(sub_a, sub_b) = (0x02, 0x08)`).
    Xor,
    /// `iand32` (`op = 0x1f`, `(sub_a, sub_b) = (0x00, 0x00)`).
    And,
    /// `ior32` (`op = 0x1f`, `(sub_a, sub_b) = (0x02, 0x08)`).
    Or,
}

/// Matrix multiply-accumulate (`simdgroup_multiply_accumulate`, 8×8 tile) precision combination
/// in AGX3's 12-byte `0xcf` HMMA instruction (`docs/domain/agx/0017-agx3-hmma-and-scoreboard-waits.md`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixDtype {
    /// `half8x8 × half8x8 + float8x8 → float8x8` (`b1 = 0x02`, `b5_low = 0x08`, `b11 = 0x01`).
    HalfToFloat,
    /// `half8x8 × half8x8 + half8x8 → half8x8` (`b1 = 0x00`, `b5_low = 0x08`, `b11 = 0x00`).
    HalfToHalf,
    /// `float8x8 × float8x8 + float8x8 → float8x8` (`b1 = 0x02`, `b5_low = 0x04`, `b11 = 0x01`).
    FloatToFloat,
}

/// SIMD-wide reduction operator in AGX3's 8-byte reduction instruction
/// (`docs/domain/agx/0018-agx3-simd-barriers-memory-and-rt.md`, HARDWARE-VERIFIED on M3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdReduceOp {
    /// `simd_sum` (`b0 = 0x3f`, `b1 = 0x06`, `b6 = 0x14`).
    Sum,
    /// `simd_product` (`b0 = 0xbf`, `b1 = 0x06`, `b6 = 0x14`).
    Product,
    /// `simd_min` (`b0 = 0xbf`, `b1 = 0x05`, `b6 = 0x08`).
    Min,
    /// `simd_max` (`b0 = 0xbf`, `b1 = 0x07`, `b6 = 0x08`).
    Max,
}

/// Lane-exchange mode in AGX3's 10-byte shuffle/broadcast instruction
/// (`docs/domain/agx/0018-agx3-simd-barriers-memory-and-rt.md`, HARDWARE-VERIFIED on M3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdShuffleMode {
    /// `simd_shuffle_xor(x, lane)` (`b0 = 0xc7`, `b1 = 0x04`).
    SimdXor,
    /// `quad_shuffle_xor(x, lane)` (`b0 = 0xc7`, `b1 = 0x00`).
    QuadXor,
    /// `simd_broadcast(x, lane)` (`b0 = 0x47`, `b1 = 0x04`).
    Broadcast,
}

/// Threadgroup/device synchronization barrier in AGX3's 6-byte `0x07` barrier form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BarrierScope {
    /// `threadgroup_barrier(mem_flags::mem_threadgroup)` (`07 04 54 61 09 00`).
    Threadgroup,
    /// `threadgroup_barrier(mem_flags::mem_device)` (`07 04 54 85 08 00`).
    Device,
}

/// Recognised AGX3 (G15+) instruction forms verified on Apple M3 (`applegpu_g15g`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instruction {
    /// 6-byte register-register `fadd32` / `fmul32` (`b0 = 0x09`, `op in {0x1c, 0x1d}`).
    BinaryFloatReg {
        /// Floating-point operation (`Add` or `Mul`).
        op: BinaryFloatOp,
        /// Encoded first source register byte (byte 1).
        src_a: u8,
        /// Encoded second source register byte (byte 3).
        src_b: u8,
        /// Whether bit 3 of byte 5 (`0xc8` vs `0xc0`) negates `src_b`.
        negate_src_b: bool,
    },
    /// 6-byte register-immediate `fadd32` / `fmul32` (`b0 = 0x09`, `op in {0x14, 0x15}`).
    BinaryFloatImm {
        /// Floating-point operation (`Add` or `Mul`).
        op: BinaryFloatOp,
        /// Encoded 6-bit unsigned float literal byte (byte 1).
        literal: u8,
        /// Encoded register operand byte (byte 3).
        src: u8,
    },
    /// 8-byte 32-bit fused multiply-add `fma32` (`b0 = 0x09`, `b2 = 0x1e`, `b7 = 0xc0`).
    Fma32 {
        /// Exact 6 payload bytes (`b1..=b6`) carrying destination, sources, and operand modifiers.
        payload: [u8; 6],
    },
    /// 6-byte `fmax32` / `fmin32` (`b0 = 0x12`, `op = 0x1e`, `byte4 in {0x00, 0x01}`).
    MinMaxFloat {
        /// Min/max operation (`Max` or `Min`).
        op: BinaryFloatOp,
        /// Encoded first source register byte (byte 1).
        src_a: u8,
        /// Encoded second source register byte (byte 3).
        src_b: u8,
    },
    /// 10-byte 32-bit bitwise logic (`b0 = 0x0b`, `op in {0x1e, 0x1f}`).
    Bitwise {
        /// Bitwise operator (`Xor`, `And`, or `Or`).
        op: BitwiseOp,
        /// Encoded first source register byte (byte 1).
        src_a: u8,
        /// Encoded second source register byte (byte 3).
        src_b: u8,
    },
    /// 12-byte 8×8 hardware matrix multiply-accumulate (`b0 = 0xcf`, `b2 & 0xfc == 0x54`),
    /// hardware-verified on Apple M3 (`applegpu_g15g`) by live `MTLBinaryArchive` patching
    /// (replacing a second HMMA with `6 × Wait(0)` reduced `16.0 → 8.0`).
    SimdgroupMma {
        /// Input/accumulator data-type combination (`HalfToFloat`, `HalfToHalf`, or `FloatToFloat`).
        dtype: MatrixDtype,
        /// Exact 12-byte encoding for lossless round-trip and checked patching.
        raw: [u8; 12],
    },
    /// 8-byte SIMD-wide floating-point reduction (`simd_sum` / `simd_product` / `simd_min` / `simd_max`),
    /// hardware-verified on Apple M3 (`applegpu_g15g`) by live `MTLBinaryArchive` patching.
    SimdReduce {
        /// Reduction operator.
        op: SimdReduceOp,
        /// Operand/register routing bytes `b2..=b5` (e.g. `[0x56, 0x00, 0x02, 0x00]`).
        routing: [u8; 4],
    },
    /// 10-byte SIMD/quad lane exchange (`simd_shuffle_xor` / `quad_shuffle_xor` / `simd_broadcast`),
    /// hardware-verified on Apple M3 (`applegpu_g15g`) by live `MTLBinaryArchive` patching.
    SimdShuffle {
        /// Exchange mode (`SimdXor`, `QuadXor`, or `Broadcast`).
        mode: SimdShuffleMode,
        /// Operand/register routing bytes `b2..=b5`.
        routing: [u8; 4],
        /// Lane mask / source lane (`0..31`), encoded in byte 6 as `lane << 1`.
        lane: u8,
    },
    /// 6-byte hardware execution/memory barrier (`07 04 54 <scope_hi> <scope_lo> 00`).
    Barrier {
        /// Memory scope (`Threadgroup` or `Device`).
        scope: BarrierScope,
    },
    /// 14-byte AGX3 device memory load (`b0 = 0x67`, width byte `b5 in {1, 2, 4}`).
    DeviceLoad {
        /// Vector width in 32-bit words (`1` = f32, `2` = f16x4/f32x2, `4` = f32x4).
        words: u8,
        /// Full 14-byte encoding for lossless round-trip.
        raw: [u8; 14],
    },
    /// 14-byte AGX3 device memory store (`b0 = 0xe7`, width byte `b5 in {1, 2, 4}`).
    DeviceStore {
        /// Vector width in 32-bit words (`1` = f32, `2` = f16x4/f32x2, `4` = f32x4).
        words: u8,
        /// Full 14-byte encoding for lossless round-trip.
        raw: [u8; 14],
    },
    /// 14-byte AGX3 hardware raytracing intersection/traversal unit request (`b0 = 0x5f`),
    /// unique to G15+ (Apple M3+; absent on M1/M2 AGX2 where Metal compiles a 3.6 KB software BVH loop).
    RayTrace {
        /// Full 14-byte encoding for lossless round-trip and auditing.
        raw: [u8; 14],
    },
    /// 2-byte scoreboard wait / pipeline sync (`0x06 <mask>`; `0x06 0x00` is a 2-byte hardware no-op,
    /// `0x06 0x80` waits on memory/load scoreboard completion before dependent ALU/HMMA).
    Wait {
        /// Scoreboard wait mask byte (`0x00` = nop/clear, `0x80` = wait memory scoreboard).
        mask: u8,
    },
    /// 2-byte threadgroup/execution termination (`0x0e 0x00`).
    Stop,
}

impl Instruction {
    /// Decodes a recognised AGX3 instruction at the start of `bytes`, returning `(instruction, byte_length)`.
    #[must_use]
    pub fn decode(bytes: &[u8]) -> Option<(Self, usize)> {
        Self::decode_control_and_simd(bytes)
            .or_else(|| Self::decode_memory_and_matrix(bytes))
            .or_else(|| Self::decode_alu(bytes))
    }

    fn decode_control_and_simd(bytes: &[u8]) -> Option<(Self, usize)> {
        if let [0x0e, 0x00, ..] = bytes {
            return Some((Self::Stop, 2));
        }
        if let [0x06, mask, ..] = *bytes {
            return Some((Self::Wait { mask }, 2));
        }
        if let [0x07, 0x04, 0x54, b3, b4, 0x00, ..] = *bytes {
            let scope = match (b3, b4) {
                (0x61, 0x09) => Some(BarrierScope::Threadgroup),
                (0x85, 0x08) => Some(BarrierScope::Device),
                _ => None,
            };
            if let Some(scope) = scope {
                return Some((Self::Barrier { scope }, 6));
            }
        }
        if let [b0, b1, b2, b3, b4, b5, b6, 0x12, ..] = *bytes {
            let op = match (b0, b1, b6) {
                (0x3f, 0x06, 0x14) => Some(SimdReduceOp::Sum),
                (0xbf, 0x06, 0x14) => Some(SimdReduceOp::Product),
                (0xbf, 0x05, 0x08) => Some(SimdReduceOp::Min),
                (0xbf, 0x07, 0x08) => Some(SimdReduceOp::Max),
                _ => None,
            };
            if let Some(op) = op {
                return Some((Self::SimdReduce { op, routing: [b2, b3, b4, b5] }, 8));
            }
        }
        if let [b0, b1, b2, b3, b4, b5, b6, 0x2c, 0x04, 0x00, ..] = *bytes
            && (b6 & 1) == 0
        {
            let mode = match (b0, b1) {
                (0xc7, 0x04) => Some(SimdShuffleMode::SimdXor),
                (0xc7, 0x00) => Some(SimdShuffleMode::QuadXor),
                (0x47, 0x04) => Some(SimdShuffleMode::Broadcast),
                _ => None,
            };
            if let Some(mode) = mode {
                return Some((Self::SimdShuffle { mode, routing: [b2, b3, b4, b5], lane: b6 >> 1 }, 10));
            }
        }
        None
    }

    fn decode_memory_and_matrix(bytes: &[u8]) -> Option<(Self, usize)> {
        if let [0x67, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, ..] = *bytes
            && matches!(b5, 1 | 2 | 4)
            && b6 == 0x20
        {
            return Some((
                Self::DeviceLoad { words: b5, raw: [0x67, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13] },
                14,
            ));
        }
        if let [0xe7, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, ..] = *bytes
            && matches!(b5, 1 | 2 | 4)
            && b6 == 0x21
        {
            return Some((
                Self::DeviceStore { words: b5, raw: [0xe7, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13] },
                14,
            ));
        }
        if let [0x5f, 0x02, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, ..] = *bytes
            && matches!(b2, 0x04 | 0x54 | 0x56)
        {
            return Some((
                Self::RayTrace { raw: [0x5f, 0x02, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13] },
                14,
            ));
        }
        if let [0xcf, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, ..] = *bytes
            && (b2 & 0xfc) == 0x54
        {
            let dtype = match (b1, b5 & 0x0c, b11) {
                (0x02, 0x08, 0x01) => Some(MatrixDtype::HalfToFloat),
                (0x00, 0x08, 0x00) => Some(MatrixDtype::HalfToHalf),
                (0x02, 0x04, 0x01) => Some(MatrixDtype::FloatToFloat),
                _ => None,
            };
            if let Some(dtype) = dtype {
                return Some((
                    Self::SimdgroupMma { dtype, raw: [0xcf, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11] },
                    12,
                ));
            }
        }
        None
    }

    fn decode_alu(bytes: &[u8]) -> Option<(Self, usize)> {
        if let [0x09, b1, 0x1e, b3, b4, b5, b6, 0xc0, ..] = *bytes {
            return Some((Self::Fma32 { payload: [b1, 0x1e, b3, b4, b5, b6] }, 8));
        }
        if let [0x09, b1, b2, b3, b4, b5, ..] = *bytes {
            match (b2, b4, b5 & 0xf7) {
                (0x1c, 0x00, 0xc0) => {
                    return Some((
                        Self::BinaryFloatReg {
                            op: BinaryFloatOp::Add,
                            src_a: b1,
                            src_b: b3,
                            negate_src_b: (b5 & 0x08) != 0,
                        },
                        6,
                    ));
                }
                (0x1d, 0x00, 0xc0) => {
                    return Some((
                        Self::BinaryFloatReg {
                            op: BinaryFloatOp::Mul,
                            src_a: b1,
                            src_b: b3,
                            negate_src_b: (b5 & 0x08) != 0,
                        },
                        6,
                    ));
                }
                (0x14, 0x80, 0xc0) if float_literal_value(b1).is_some() => {
                    return Some((Self::BinaryFloatImm { op: BinaryFloatOp::Add, literal: b1, src: b3 }, 6));
                }
                (0x15, 0x80, 0xc0) if float_literal_value(b1).is_some() => {
                    return Some((Self::BinaryFloatImm { op: BinaryFloatOp::Mul, literal: b1, src: b3 }, 6));
                }
                _ => {}
            }
        }
        if let [0x12, src_a, 0x1e, src_b, sel, 0xc0, ..] = *bytes {
            let op = match sel {
                0x00 => BinaryFloatOp::Max,
                0x01 => BinaryFloatOp::Min,
                _ => return None,
            };
            return Some((Self::MinMaxFloat { op, src_a, src_b }, 6));
        }
        if let [0x0b, src_a, op_byte, src_b, sub_a, sub_b, 0x00, 0x80, _, _, ..] = *bytes {
            let op = match (op_byte, sub_a, sub_b) {
                (0x1e, 0x02, 0x08) => BitwiseOp::Xor,
                (0x1f, 0x00, 0x00) => BitwiseOp::And,
                (0x1f, 0x02, 0x08) => BitwiseOp::Or,
                _ => return None,
            };
            return Some((Self::Bitwise { op, src_a, src_b }, 10));
        }
        None
    }

    /// Encodes a recognised AGX3 instruction back to its exact hardware machine-code bytes.
    #[must_use]
    pub fn encode(self) -> Vec<u8> {
        match self {
            Self::BinaryFloatReg { op, src_a, src_b, negate_src_b } => {
                let op_byte = match op {
                    BinaryFloatOp::Mul => 0x1d,
                    BinaryFloatOp::Add | BinaryFloatOp::Max | BinaryFloatOp::Min => 0x1c,
                };
                let b5 = if negate_src_b { 0xc8 } else { 0xc0 };
                vec![0x09, src_a, op_byte, src_b, 0x00, b5]
            }
            Self::BinaryFloatImm { op, literal, src } => {
                let op_byte = match op {
                    BinaryFloatOp::Mul => 0x15,
                    BinaryFloatOp::Add | BinaryFloatOp::Max | BinaryFloatOp::Min => 0x14,
                };
                vec![0x09, literal, op_byte, src, 0x80, 0xc0]
            }
            Self::Fma32 { payload } => {
                vec![0x09, payload[0], payload[1], payload[2], payload[3], payload[4], payload[5], 0xc0]
            }
            Self::MinMaxFloat { op, src_a, src_b } => {
                let sel = u8::from(op == BinaryFloatOp::Min);
                vec![0x12, src_a, 0x1e, src_b, sel, 0xc0]
            }
            Self::Bitwise { op, src_a, src_b } => {
                let (op_byte, s4, s5) = match op {
                    BitwiseOp::Xor => (0x1e, 0x02, 0x08),
                    BitwiseOp::And => (0x1f, 0x00, 0x00),
                    BitwiseOp::Or => (0x1f, 0x02, 0x08),
                };
                vec![0x0b, src_a, op_byte, src_b, s4, s5, 0x00, 0x80, 0x00, 0x00]
            }
            Self::SimdgroupMma { raw, .. } => raw.to_vec(),
            Self::SimdReduce { op, routing } => {
                let (b0, b1, b6) = match op {
                    SimdReduceOp::Sum => (0x3f, 0x06, 0x14),
                    SimdReduceOp::Product => (0xbf, 0x06, 0x14),
                    SimdReduceOp::Min => (0xbf, 0x05, 0x08),
                    SimdReduceOp::Max => (0xbf, 0x07, 0x08),
                };
                vec![b0, b1, routing[0], routing[1], routing[2], routing[3], b6, 0x12]
            }
            Self::SimdShuffle { mode, routing, lane } => {
                let (b0, b1) = match mode {
                    SimdShuffleMode::SimdXor => (0xc7, 0x04),
                    SimdShuffleMode::QuadXor => (0xc7, 0x00),
                    SimdShuffleMode::Broadcast => (0x47, 0x04),
                };
                vec![b0, b1, routing[0], routing[1], routing[2], routing[3], lane << 1, 0x2c, 0x04, 0x00]
            }
            Self::Barrier { scope } => match scope {
                BarrierScope::Threadgroup => vec![0x07, 0x04, 0x54, 0x61, 0x09, 0x00],
                BarrierScope::Device => vec![0x07, 0x04, 0x54, 0x85, 0x08, 0x00],
            },
            Self::DeviceLoad { raw, .. } | Self::DeviceStore { raw, .. } | Self::RayTrace { raw } => raw.to_vec(),
            Self::Wait { mask } => vec![0x06, mask],
            Self::Stop => vec![0x0e, 0x00],
        }
    }
}

/// Counts hardware-verified AGX3 HMMA (`0xcf`), SIMD reduction/shuffle, barrier, raytracing (`0x5f`),
/// memory scoreboard wait (`0x06 0x80`), and 2-byte nop (`0x06 0x00`) patterns across a compiled
/// `__TEXT,__text` slice for binary-archive auditing.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ArchiveAudit {
    /// Count of 12-byte `SimdgroupMma` (`0xcf`) instructions decoded.
    pub hmma_count: usize,
    /// Count of 14-byte hardware `RayTrace` (`0x5f`) instructions decoded (G15+ only).
    pub raytrace_count: usize,
    /// Count of 8-byte `SimdReduce` / 10-byte `SimdShuffle` instructions decoded.
    pub simd_count: usize,
    /// Count of 6-byte `Barrier` (`0x07`) instructions decoded.
    pub barrier_count: usize,
    /// Count of 2-byte `Wait { mask: 0x80 }` scoreboard barriers decoded.
    pub wait_mem_count: usize,
    /// Count of 2-byte `Wait { mask: 0x00 }` padding/nop slots decoded.
    pub nop_count: usize,
}

/// Scans an AGX3 `__TEXT,__text` byte stream for HMMA, RT, SIMD, barrier, and scoreboard-wait density.
#[must_use]
pub fn audit_text(text: &[u8]) -> ArchiveAudit {
    let mut audit = ArchiveAudit::default();
    let mut i = 0_usize;
    while let Some(slice) = text.get(i..) {
        if slice.is_empty() {
            break;
        }
        if let Some((inst, len)) = Instruction::decode(slice) {
            match inst {
                Instruction::SimdgroupMma { .. } => audit.hmma_count = audit.hmma_count.saturating_add(1),
                Instruction::RayTrace { .. } => audit.raytrace_count = audit.raytrace_count.saturating_add(1),
                Instruction::SimdReduce { .. } | Instruction::SimdShuffle { .. } => {
                    audit.simd_count = audit.simd_count.saturating_add(1);
                }
                Instruction::Barrier { .. } => audit.barrier_count = audit.barrier_count.saturating_add(1),
                Instruction::Wait { mask: 0x80 } => audit.wait_mem_count = audit.wait_mem_count.saturating_add(1),
                Instruction::Wait { mask: 0x00 } => audit.nop_count = audit.nop_count.saturating_add(1),
                _ => {}
            }
            i = i.saturating_add(len.max(2));
        } else {
            i = i.saturating_add(2);
        }
    }
    audit
}
