//! Experimental two-output tile: same reduction order, shared weights, distinct launch contract.
use super::{
    DenseKernel, Encoding, Error, Hint, INPUT_BYTES, IntSource, Io, OUTPUT_BYTES, Opcode, add, emit, error, float_to,
    general, literal, looped,
};

impl DenseKernel {
    /// 2-output tiled blocked plan (2 sequence positions per thread) running in a hardware loop.
    /// Halves the number of weight loads by reusing loaded W[o, c..c+3] across s0 and s1.
    /// Grid dimensions are width=8, height=256 (2048 threads). Twenty general words are declared.
    ///
    /// # Errors
    /// Refuses any encoding inconsistency.
    pub fn c256s16_tiled2_loop() -> Result<Self, Error> {
        let mut head = Vec::new();
        emit(&mut head, &Io::GridX(2).encode()?);
        emit(&mut head, &Encoding::from_fields("MovFromSrInstructionDesc", 4, &[("D", 12), ("Dt", 2), ("SR", 81)])?);
        emit(&mut head, &add(7, IntSource::Immediate(0), IntSource::General(6), 4)?);
        emit(&mut head, &add(3, IntSource::Uniform(6), IntSource::General(7), 4)?);
        emit(&mut head, &add(2, IntSource::Immediate(0), IntSource::General(2), 3)?);
        // r0l belongs to the execution-mask frame: neither accumulator may alias it.
        emit(&mut head, &float_to(1, false, Opcode::FAdd32, vec![literal(0.0), literal(0.0)])?);
        emit(&mut head, &float_to(16, false, Opcode::FAdd32, vec![literal(0.0), literal(0.0)])?);
        let mut body = Vec::new();
        emit(&mut body, &Io::Load128 { destination: 4, base: 0, index: 2 }.encode()?);
        emit(&mut body, &add(17, IntSource::General(2), IntSource::Immediate(4), 0)?);
        emit(&mut body, &Io::Load128 { destination: 12, base: 0, index: 17 }.encode()?);
        emit(&mut body, &Io::Load128 { destination: 8, base: 0, index: 3 }.encode()?);
        emit(&mut body, &Io::WaitLoads.encode()?);
        for lane in 0_u16..4 {
            emit(
                &mut body,
                &float_to(
                    1,
                    false,
                    Opcode::FMAdd32,
                    vec![
                        general(4_u16.saturating_add(lane), Hint::Discard),
                        general(8_u16.saturating_add(lane), Hint::None),
                        general(1, Hint::None),
                    ],
                )?,
            );
        }
        for lane in 0_u16..4 {
            emit(
                &mut body,
                &float_to(
                    16,
                    false,
                    Opcode::FMAdd32,
                    vec![
                        general(12_u16.saturating_add(lane), Hint::Discard),
                        general(8_u16.saturating_add(lane), Hint::Discard),
                        general(16, Hint::None),
                    ],
                )?,
            );
        }
        emit(&mut body, &add(2, IntSource::General(2), IntSource::Immediate(64), 0)?);
        emit(&mut body, &add(3, IntSource::General(3), IntSource::Immediate(4), 0)?);
        let mut tail = Vec::new();
        emit(&mut tail, &Io::GridX(4).encode()?);
        emit(&mut tail, &Encoding::from_fields("MovFromSrInstructionDesc", 4, &[("D", 10), ("Dt", 2), ("SR", 81)])?);
        emit(&mut tail, &add(5, IntSource::Immediate(0), IntSource::General(5), 4)?);
        emit(&mut tail, &add(4, IntSource::General(5), IntSource::General(4), 1)?);
        emit(&mut tail, &Io::Store32 { source: 1, base: 2, index: 4 }.encode()?);
        emit(&mut tail, &add(4, IntSource::General(4), IntSource::Immediate(1), 0)?);
        emit(&mut tail, &Io::Store32 { source: 16, base: 2, index: 4 }.encode()?);
        emit(&mut tail, &Io::Stop.encode()?);
        let code = looped(&head, &body, &tail)?;
        Ok(Self { bytes: code, register_words: 20 })
    }

    /// Check the exact two-output launch without relaxing the one-output plan's contract.
    ///
    /// # Errors
    /// Refuses the 16-wide grid (which would overrun X and Y), wrong spans or a non-integer offset.
    pub fn validate_tiled2_launch(
        x_bytes: usize,
        y_bytes: usize,
        width: usize,
        height: usize,
        offset_word: u32,
    ) -> Result<(), Error> {
        if (x_bytes, y_bytes, width, height, offset_word) != (INPUT_BYTES, OUTPUT_BYTES, 8, 256, 4096) {
            return Err(error(
                "two-output dense plan requires packed278528-byte input,16384-byte output,8x256 grid and integer4096 offset",
            ));
        }
        Ok(())
    }
}
