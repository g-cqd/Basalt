//! A sealed, fully unrolled C256/S16 dense plan using packed [X,W] input and eight general words.
//! No arbitrary instructions, branches, pointer operands or shapes enter this constructor.
use super::agx2_arithmetic::{Arithmetic, Opcode};
use super::agx2_edit::Encoding;
use super::agx2_io::Io;
use super::agx2_operand::{Destination, Hint, Register, Source, Value, error};
use crate::Error;

/// Number of activation/output words for the fixed dense plan.
pub const ELEMENTS: usize = 4096;
/// Activation followed by256x256 row-major FP32 weights.
pub const INPUT_BYTES: usize = 278_528;
/// Dense output is256x16 FP32.
pub const OUTPUT_BYTES: usize = 16_384;

/// Validated generated executable for Y[256,16] = W[256,256] * X[256,16].
/// x/u0 points at [X,W], y/u2 at Y, and u6 contains integer4096 (raw bits, not float4096).
#[derive(Debug, Clone)]
pub struct DenseKernel {
    bytes: Vec<u8>,
    register_words: u32,
}

impl DenseKernel {
    /// Construct every instruction from typed fields. There are no copied executable bytes.
    ///
    /// # Errors
    /// Refuses any encoding inconsistency or a body exceeding the fixed12KiB generation bound.
    pub fn c256s16() -> Result<Self, Error> {
        let mut code = Vec::new();
        emit(&mut code, &Io::GridX(2).encode()?); // s
        emit(&mut code, &Encoding::from_fields("MovFromSrInstructionDesc", 4, &[("D", 12), ("Dt", 2), ("SR", 81)])?); // o
        emit(&mut code, &add(1, IntSource::General(2), IntSource::General(6), 4)?); // output o*16+s
        emit(&mut code, &add(7, IntSource::Immediate(0), IntSource::General(6), 4)?); // o*16
        emit(&mut code, &add(3, IntSource::Uniform(6), IntSource::General(7), 4)?); // W start4096+o*256
        emit(&mut code, &float(Opcode::FAdd32, vec![literal(0.0), literal(0.0)])?);
        for channel in 0..256 {
            emit(&mut code, &Io::Load32 { destination: 4, base: 0, index: 2 }.encode()?);
            emit(&mut code, &Io::Load32 { destination: 5, base: 0, index: 3 }.encode()?);
            emit(&mut code, &Io::WaitLoads.encode()?);
            emit(
                &mut code,
                &float(
                    Opcode::FMAdd32,
                    vec![general(4, Hint::Discard), general(5, Hint::Discard), general(0, Hint::Cache)],
                )?,
            );
            if channel != 255 {
                emit(&mut code, &add(2, IntSource::General(2), IntSource::Immediate(16), 0)?);
                emit(&mut code, &add(3, IntSource::General(3), IntSource::Immediate(1), 0)?);
            }
        }
        emit(&mut code, &Io::Store32 { source: 0, base: 2, index: 1 }.encode()?);
        emit(&mut code, &Io::Stop.encode()?);
        if code.len() > 12 * 1024 {
            return Err(error("dense plan exceeds its12KiB bound"));
        }
        Ok(Self { bytes: code, register_words: 8 })
    }
    /// Four-channel blocked plan. X is packed as [channel-block64,sequence16,channel-lane4].
    /// Each thread loads four adjacent X and W words, then performs four fused accumulations.
    ///
    /// # Errors
    /// Refuses inconsistent encodings or a body above12KiB. Twelve general words are declared.
    pub fn c256s16_four() -> Result<Self, Error> {
        let mut code = Vec::new();
        emit(&mut code, &Io::GridX(2).encode()?);
        emit(&mut code, &Encoding::from_fields("MovFromSrInstructionDesc", 4, &[("D", 12), ("Dt", 2), ("SR", 81)])?);
        emit(&mut code, &add(1, IntSource::General(2), IntSource::General(6), 4)?);
        emit(&mut code, &add(7, IntSource::Immediate(0), IntSource::General(6), 4)?);
        emit(&mut code, &add(3, IntSource::Uniform(6), IntSource::General(7), 4)?);
        emit(&mut code, &add(2, IntSource::Immediate(0), IntSource::General(2), 2)?);
        emit(&mut code, &float(Opcode::FAdd32, vec![literal(0.0), literal(0.0)])?);
        for block in 0..64 {
            emit(&mut code, &Io::Load128 { destination: 4, base: 0, index: 2 }.encode()?);
            emit(&mut code, &Io::Load128 { destination: 8, base: 0, index: 3 }.encode()?);
            emit(&mut code, &Io::WaitLoads.encode()?);
            for lane in 0_u16..4 {
                emit(
                    &mut code,
                    &float(
                        Opcode::FMAdd32,
                        vec![
                            general(4_u16.saturating_add(lane), Hint::Discard),
                            general(8_u16.saturating_add(lane), Hint::Discard),
                            general(0, Hint::Cache),
                        ],
                    )?,
                );
            }
            if block != 63 {
                emit(&mut code, &add(2, IntSource::General(2), IntSource::Immediate(64), 0)?);
                emit(&mut code, &add(3, IntSource::General(3), IntSource::Immediate(4), 0)?);
            }
        }
        emit(&mut code, &Io::Store32 { source: 0, base: 2, index: 1 }.encode()?);
        emit(&mut code, &Io::Stop.encode()?);
        if code.len() > 12 * 1024 {
            return Err(error("blocked dense plan exceeds12KiB"));
        }
        Ok(Self { bytes: code, register_words: 12 })
    }

    /// Explicit general-register word budget for the generated plan.
    #[must_use]
    pub fn register_word_budget(&self) -> u32 {
        self.register_words
    }

    /// Executable body only; no hidden prologue or epilogue.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Check exact packed input/output sizes, two-dimensional grid, and the raw u6 word.
    /// Last addressed words are X4095, W69631, and Y4095; no index exceeds17 bits.
    ///
    /// # Errors
    /// Refuses a wrong span, grid, or offset word, including float4096 bit patterns.
    pub fn validate_launch(
        x_bytes: usize,
        y_bytes: usize,
        width: usize,
        height: usize,
        offset_word: u32,
    ) -> Result<(), Error> {
        if (x_bytes, y_bytes, width, height, offset_word) != (INPUT_BYTES, OUTPUT_BYTES, 16, 256, 4096) {
            return Err(error(
                "dense256s16 requires packed278528-byte input,16384-byte output,16x256 grid and integer4096 offset",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum IntSource {
    General(u16),
    Uniform(u16),
    Immediate(u8),
}
impl IntSource {
    fn fields(self) -> (u128, u128) {
        match self {
            Self::General(n) => (u128::from(n) << 1, 9),
            Self::Uniform(n) => (u128::from(n) << 1, 6),
            Self::Immediate(n) => (u128::from(n), 0),
        }
    }
}
fn add(destination: u16, a: IntSource, b: IntSource, shift: u8) -> Result<Encoding, Error> {
    if destination > 7 || shift > 4 {
        return Err(error("dense integer operand exceeds fixed resource plan"));
    }
    let (a, at) = a.fields();
    let (b, bt) = b.fields();
    Encoding::from_fields(
        "IAddInstructionDesc",
        8,
        &[
            ("S", 0),
            ("N", 0),
            ("Dt", 2),
            ("D", u128::from(destination) << 1),
            ("At", at),
            ("As", 0),
            ("A", a),
            ("Bt", bt),
            ("Bs", 0),
            ("B", b),
            ("s", u128::from(shift)),
        ],
    )
}
fn emit(code: &mut Vec<u8>, encoding: &Encoding) {
    code.extend(encoding.to_bytes());
}
fn literal(value: f32) -> Source {
    Source { value: Value::Literal(value), hint: Hint::None, absolute: false, negate: false }
}
fn general(register: u16, hint: Hint) -> Source {
    Source { value: Value::Register(Register::General32(register)), hint, absolute: false, negate: false }
}
fn float(opcode: Opcode, sources: Vec<Source>) -> Result<Encoding, Error> {
    Arithmetic {
        opcode,
        destination: Destination { register: Register::General32(0), cache: true },
        sources,
        saturate: false,
        long: false,
    }
    .encode()
}
