/// Candidate GEMV geometries, written against the engine's own decoders so the
/// only thing that differs is the shape of the work.
///
/// Two axes, and they are independent:
///
///   * **Rows per simdgroup.** The shipping kernel gives one output row to one
///     simdgroup, so a lane has exactly one weight stream in flight and the
///     whole loop stalls on it. `R` rows per simdgroup gives a lane `R`
///     independent streams — the same memory-level parallelism llama.cpp gets
///     from `N_R0`, which is 4 for `q4_0` and 2 for `q4_K` against our 1.
///   * **Unit width.** The shipping unit is four packed bytes, sized so that a
///     warp-wide access is contiguous. It is contiguous, and it also means a
///     K-quant lane re-derives the super-block's scale pair for every four
///     bytes it reads. A sixteen-byte unit amortises that over four times the
///     weights and issues one load where there were four.
enum Variants {
    static let source = """
    // ------------------------------------------------------- R rows per simdgroup

    #define GEMV_ROWS_KERNEL(name, decoder, R)                                      \\
        kernel void name(                                                           \\
            device const uchar *weightBytes [[buffer(0)]],                          \\
            device const float *x [[buffer(1)]],                                    \\
            device float *y [[buffer(2)]],                                          \\
            constant GEMVParams &p [[buffer(3)]],                                   \\
            device const float *residual [[buffer(6)]],                             \\
            uint group [[threadgroup_position_in_grid]],                            \\
            uint simdgroup [[simdgroup_index_in_threadgroup]],                      \\
            uint lane [[thread_index_in_simdgroup]]) {                              \\
            const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * R;       \\
            if (base >= p.rowCount) { return; }                                     \\
            device const uchar *w =                                                 \\
                weightBytes + p.weightOffset + (ulong)base * p.rowStride;           \\
            DotSink sinks[R] = { };                                                 \\
            for (short r = 0; r < R; ++r) { sinks[r].x = x; sinks[r].total = 0; }   \\
            for (uint u = lane; u < p.unitsPerRow; u += 32) {                       \\
                for (short r = 0; r < R; ++r) {                                     \\
                    decoder(w + (ulong)r * p.rowStride, u, sinks[r]);               \\
                }                                                                   \\
            }                                                                       \\
            for (short r = 0; r < R; ++r) {                                         \\
                const float total = simd_sum(sinks[r].total);                       \\
                if (lane == 0 && base + r < p.rowCount) {                           \\
                    y[base + r] = add_residual(total, residual, base + r,            \\
                                               p.hasResidual);                      \\
                }                                                                   \\
            }                                                                       \\
        }

    GEMV_ROWS_KERNEL(gemv_q4_0_r2, decodeQ4_0, 2)
    GEMV_ROWS_KERNEL(gemv_q4_0_r4, decodeQ4_0, 4)
    GEMV_ROWS_KERNEL(gemv_q5_0_r2, decodeQ5_0, 2)
    GEMV_ROWS_KERNEL(gemv_q5_0_r4, decodeQ5_0, 4)
    GEMV_ROWS_KERNEL(gemv_q5_1_r2, decodeQ5_1, 2)
    GEMV_ROWS_KERNEL(gemv_q5_1_r4, decodeQ5_1, 4)
    GEMV_ROWS_KERNEL(gemv_q8_0_r2, decodeQ8_0, 2)
    GEMV_ROWS_KERNEL(gemv_q8_0_r4, decodeQ8_0, 4)
    GEMV_ROWS_KERNEL(gemv_q4_K_r2, decodeQ4_K, 2)
    GEMV_ROWS_KERNEL(gemv_q4_K_r4, decodeQ4_K, 4)
    GEMV_ROWS_KERNEL(gemv_q5_K_r2, decodeQ5_K, 2)
    GEMV_ROWS_KERNEL(gemv_q6_K_r2, decodeQ6_K, 2)
    GEMV_ROWS_KERNEL(gemv_q6_K_r4, decodeQ6_K, 4)

    // ------------------------------------------------------------ wide units

    /// `block_q4_K` at sixteen bytes per unit: eight lanes cover a super-block
    /// instead of thirty-two, and the scale pair is unpacked once per sixteen
    /// bytes rather than once per four.
    template <typename Sink>
    inline void decodeQ4_K_wide(device const uchar *row, uint unit, thread Sink &sink) {
        const uint block = unit >> 3, slot = unit & 7;
        const uint pair = slot >> 1, offset = (slot & 1) * 16;
        device const uchar *b = row + (ulong)block * 144;
        const float d = loadHalf(b), dmin = loadHalf(b + 2);
        device const uchar *scales = b + 4;
        float s0, m0, s1, m1;
        scaleAndMinimum(pair * 2, scales, s0, m0);
        scaleAndMinimum(pair * 2 + 1, scales, s1, m1);
        const uint4 raw = uint4(*(device const packed_uint4 *)(b + 16 + pair * 32 + offset));
        const uint out = block * 256 + pair * 64 + offset;
        const float lowScale = d * s0, highScale = d * s1;
        const float lowBias = dmin * m0, highBias = dmin * m1;
        for (short j = 0; j < 4; ++j) {
            const uchar4 packed = as_type<uchar4>(raw[j]);
            sink.emit4(out + j * 4, float4(packed & 0x0F) * lowScale - lowBias);
            sink.emit4(out + 32 + j * 4, float4(packed >> 4) * highScale - highBias);
        }
    }

    /// `block_q8_0` at sixteen bytes per unit: two lanes cover a block, so the
    /// scale is read twice per block instead of eight times.
    ///
    /// Four `packed_char4` loads rather than one `packed_uint4`: a block is
    /// thirty-four bytes and its `qs` starts at byte two, so the address is
    /// four-byte aligned only for odd blocks. `packed_char4` has an alignment
    /// of one and is the only legal way to read it.
    template <typename Sink>
    inline void decodeQ8_0_wide(device const uchar *row, uint unit, thread Sink &sink) {
        const uint block = unit >> 1, part = unit & 1;
        device const uchar *b = row + (ulong)block * 34;
        const float d = loadHalf(b);
        device const uchar *q = b + 2 + part * 16;
        const uint out = block * 32 + part * 16;
        for (short j = 0; j < 4; ++j) {
            const char4 packed = char4(*(device const packed_char4 *)(q + j * 4));
            sink.emit4(out + j * 4, float4(packed) * d);
        }
    }

    /// `block_q5_0` at sixteen bytes per unit: one lane covers a whole block's
    /// nibble plane, so the four-byte high-bit plane is read once instead of
    /// four times.
    template <typename Sink>
    inline void decodeQ5_0_wide(device const uchar *row, uint unit, thread Sink &sink) {
        device const uchar *b = row + (ulong)unit * 22;
        const float d = loadHalf(b);
        const uchar4 plane = load4(b + 2);
        const uint bits = (uint)plane.x | ((uint)plane.y << 8) | ((uint)plane.z << 16)
            | ((uint)plane.w << 24);
        const uint out = unit * 32;
        for (short j = 0; j < 4; ++j) {
            const uchar4 packed = load4(b + 6 + j * 4);
            const uint base = j * 4;
            const uint4 index = uint4(base, base + 1, base + 2, base + 3);
            const float4 low =
                float4(uint4(packed & 0x0F) | (((uint4(bits) >> index) & 1) << 4));
            const float4 high =
                float4(uint4(packed >> 4) | (((uint4(bits) >> (index + 16)) & 1) << 4));
            sink.emit4(out + base, (low - 16.0f) * d);
            sink.emit4(out + 16 + base, (high - 16.0f) * d);
        }
    }

    // ------------------------------------ the normalised row, staged once

    /// A dot-product sink reading its operand out of threadgroup memory.
    ///
    /// The same arithmetic as `NormDotSink` with the normalisation lifted out:
    /// there the operand is `rms_apply(x[i], scale, gain[i])` evaluated at the
    /// point of use, here it is a value the threadgroup already computed with
    /// the same call. `fma(weight, operand, total)` is then bit-identical, which
    /// is the whole claim — see the note in `Normalisation.h`.
    struct StagedDotSink {
        threadgroup const float *x;
        float total;
        inline void emit(uint index, float weight) {
            total = fma(weight, x[index], total);
        }
        inline void emit4(uint index, float4 weights) {
            const float4 values = *(threadgroup const float4 *)(x + index);
            total = fma(weights.x, values.x, total);
            total = fma(weights.y, values.y, total);
            total = fma(weights.z, values.z, total);
            total = fma(weights.w, values.w, total);
        }
    };

    /// `y = W · rms_norm(x)`, normalising the row **once per threadgroup**.
    ///
    /// The shipping twin evaluates the normalisation at the point of use, and
    /// every one of a threadgroup's eight simdgroups walks the whole operand —
    /// so `x[i]` is loaded eight times, `gain[i]` is loaded eight times, and
    /// `value * scale * gain` is evaluated eight times, for every element of
    /// every row. At a head projection of 49152 rows that is 6144 threadgroups
    /// each doing the same row eight ways.
    ///
    /// Here the reduction is unchanged — it was already threadgroup-wide and was
    /// never the redundant part — and the *application* is done once by the same
    /// 256 threads that reduced, into threadgroup memory, behind one more
    /// barrier. What the simdgroups then read is a threadgroup load instead of
    /// two device loads and two multiplies.
    ///
    /// The price is `columns * 4` bytes of threadgroup memory, which is what
    /// decides whether this can pay: the M1 gives a threadgroup 32 KB, so a
    /// 4864-wide operand takes 19.5 KB of it and leaves room for one resident
    /// threadgroup per core, which is fewer than the memory system needs in
    /// flight. Narrow rows cost 2.3 KB and leave thirteen.
    #define GEMV_NORM_STAGED_KERNEL(name, decoder)                                  \\
        kernel void name(                                                           \\
            device const uchar *weightBytes [[buffer(0)]],                          \\
            device const float *x [[buffer(1)]],                                    \\
            device float *y [[buffer(2)]],                                          \\
            constant GEMVParams &p [[buffer(3)]],                                   \\
            device const float *residual [[buffer(6)]],                             \\
            device const float *gain [[buffer(7)]],                                 \\
            threadgroup float *staged [[threadgroup(0)]],                           \\
            uint group [[threadgroup_position_in_grid]],                            \\
            uint tid [[thread_index_in_threadgroup]],                               \\
            uint simdgroup [[simdgroup_index_in_threadgroup]],                       \\
            uint lane [[thread_index_in_simdgroup]]) {                              \\
            threadgroup float partial[RMS_SIMDGROUPS];                              \\
            const float scale = rms_scale(                                          \\
                rms_total(rms_sum(x, p.columns, tid), lane, simdgroup, partial),    \\
                p.columns, p.epsilon);                                              \\
            for (uint i = tid; i < p.columns; i += RMS_THREADS) {                   \\
                staged[i] = rms_apply(x[i], scale, rms_gain(gain, i, p.hasGain));   \\
            }                                                                       \\
            threadgroup_barrier(mem_flags::mem_threadgroup);                        \\
            const uint row = group * ROWS_PER_THREADGROUP + simdgroup;              \\
            if (row >= p.rowCount) { return; }                                      \\
            device const uchar *w =                                                 \\
                weightBytes + p.weightOffset + (ulong)row * p.rowStride;            \\
            StagedDotSink sink{staged, 0.0f};                                       \\
            for (uint u = lane; u < p.unitsPerRow; u += 32) { decoder(w, u, sink); }\\
            const float total = simd_sum(sink.total);                               \\
            if (lane == 0) {                                                        \\
                y[row] = add_residual(total, residual, row, p.hasResidual);          \\
            }                                                                       \\
        }

    GEMV_NORM_STAGED_KERNEL(gemv_q4_0_norm_staged, decodeQ4_0)
    GEMV_NORM_STAGED_KERNEL(gemv_q5_0_norm_staged, decodeQ5_0)
    GEMV_NORM_STAGED_KERNEL(gemv_q5_1_norm_staged, decodeQ5_1)
    GEMV_NORM_STAGED_KERNEL(gemv_q8_0_norm_staged, decodeQ8_0)
    GEMV_NORM_STAGED_KERNEL(gemv_q4_K_norm_staged, decodeQ4_K)
    GEMV_NORM_STAGED_KERNEL(gemv_q5_K_norm_staged, decodeQ5_K)
    GEMV_NORM_STAGED_KERNEL(gemv_q6_K_norm_staged, decodeQ6_K)

    GEMV_KERNEL(gemv_q4_K_wide, decodeQ4_K_wide)
    GEMV_KERNEL(gemv_q8_0_wide, decodeQ8_0_wide)
    GEMV_KERNEL(gemv_q5_0_wide, decodeQ5_0_wide)
    GEMV_ROWS_KERNEL(gemv_q4_K_wide_r2, decodeQ4_K_wide, 2)
    GEMV_ROWS_KERNEL(gemv_q4_K_wide_r4, decodeQ4_K_wide, 4)
    GEMV_ROWS_KERNEL(gemv_q8_0_wide_r2, decodeQ8_0_wide, 2)
    GEMV_ROWS_KERNEL(gemv_q8_0_wide_r4, decodeQ8_0_wide, 4)
    GEMV_ROWS_KERNEL(gemv_q5_0_wide_r2, decodeQ5_0_wide, 2)
    GEMV_ROWS_KERNEL(gemv_q5_0_wide_r4, decodeQ5_0_wide, 4)
    """
}
