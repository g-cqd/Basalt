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
        ///
        /// Four `packed_uchar4` loads rather than one `packed_uint4`, for the
        /// reason `decodeQ8_0_wide` gives below and this decoder originally
        /// ignored: the nibble plane is four-byte aligned *relative to the row*,
        /// but a row begins at `weightOffset + index * rowStride` and
        /// `weightOffset` is whatever remains after `bytesNoCopy` rounds the
        /// buffer down to a page. `packed_uint4` wants four; `packed_uchar4` wants
        /// one and is the only load that is legal at every offset a real
        /// checkpoint produces.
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
            device const uchar *q = b + 16 + pair * 32 + offset;
            const uint out = block * 256 + pair * 64 + offset;
            const float lowScale = d * s0, highScale = d * s1;
            const float lowBias = dmin * m0, highBias = dmin * m1;
            for (short j = 0; j < 4; ++j) {
                const uchar4 packed = load4(q + j * 4);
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

        // ------------------------------------- R rows sharing one loaded activation

        /// The same accumulation ``DotSink`` performs, against activations already
        /// in registers rather than against `x`.
        ///
        /// **`LOAD` is which of `R` rows this is.** The first row of a simdgroup's
        /// group loads the unit's activations and keeps them; the rest read the
        /// registers. Every packing works, whatever its output indices look like,
        /// because the sink is driven by the decoder's *emit order* rather than by
        /// an index — which is what lets `Q6_K`, whose four outputs are 32 apart,
        /// and `Q4_0`, whose two halves are 16 apart, use the same machinery as a
        /// contiguous one.
        ///
        /// A `cursor` and not an index: a decoder emits the same sequence of
        /// positions for a given unit whatever row it is reading, so the *n*-th
        /// emit of row `r` is always the *n*-th emit of row 0.
        template <bool LOAD>
        struct SharedDotSink {
            device const float *x;
            thread float *cache;
            short cursor;
            float total;
            inline float value(uint index) {
                if (LOAD) { cache[cursor] = x[index]; }
                return cache[cursor];
            }
            inline void emit(uint index, float weight) {
                total = fma(weight, value(index), total);
                cursor += 1;
            }
            inline void emit4(uint index, float4 weights) {
                float4 v;
                if (LOAD) {
                    v = *(device const float4 *)(x + index);
                    cache[cursor] = v.x; cache[cursor + 1] = v.y;
                    cache[cursor + 2] = v.z; cache[cursor + 3] = v.w;
                } else {
                    v = float4(cache[cursor], cache[cursor + 1], cache[cursor + 2],
                               cache[cursor + 3]);
                }
                total = fma(weights.x, v.x, total);
                total = fma(weights.y, v.y, total);
                total = fma(weights.z, v.z, total);
                total = fma(weights.w, v.w, total);
                cursor += 4;
            }
        };

        /// `R` output rows per simdgroup, loading each unit's activations once.
        ///
        /// This is `GEMV_ROWS_KERNEL` with the two loops swapped. That kernel gave a
        /// lane `R` weight streams and `R` times the activation loads with them, and
        /// measured a wash on every GGUF packing but `Q4_0`; this one gives the same
        /// `R` weight streams and *one* set of activation loads, which is the shape
        /// MLX's `qmv` has and the shape that turned out to be worth 1.4x on the MLX
        /// packing. Whether it carries to a packing whose scales live inside the
        /// block is exactly what this exists to measure.
        ///
        /// Eight floats of cache: the widest unit any decoder here emits is two
        /// `emit4`s, which `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q4_K` and `Q5_K` all
        /// have; `Q8_0` and `Q6_K` emit four values and use half of it.
        ///
        /// Bit-identical to `GEMV_KERNEL` per row: the same decoder emits the same
        /// weights against the same activations in the same order, and `simd_sum`
        /// folds the same lanes.
        #define GEMV_SHARED_KERNEL(name, decoder, R)                                \\
            kernel void name(                                                       \\
                device const uchar *weightBytes [[buffer(0)]],                      \\
                device const float *x [[buffer(1)]],                                \\
                device float *y [[buffer(2)]],                                      \\
                constant GEMVParams &p [[buffer(3)]],                               \\
                device const float *residual [[buffer(6)]],                         \\
                uint group [[threadgroup_position_in_grid]],                        \\
                uint simdgroup [[simdgroup_index_in_threadgroup]],                  \\
                uint lane [[thread_index_in_simdgroup]]) {                          \\
                const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * R;   \\
                if (base >= p.rowCount) { return; }                                 \\
                device const uchar *w =                                             \\
                    weightBytes + p.weightOffset + (ulong)base * p.rowStride;       \\
                const uint spare = p.rowCount - 1 - base;                           \\
                float totals[R];                                                    \\
                for (short r = 0; r < R; ++r) { totals[r] = 0.0f; }                 \\
                float cache[8];                                                     \\
                for (uint u = lane; u < p.unitsPerRow; u += 32) {                   \\
                    SharedDotSink<true> first{x, cache, 0, totals[0]};              \\
                    decoder(w, u, first);                                           \\
                    totals[0] = first.total;                                        \\
                    for (short r = 1; r < R; ++r) {                                 \\
                        SharedDotSink<false> next{x, cache, 0, totals[r]};          \\
                        decoder(w + (ulong)min((uint)r, spare) * p.rowStride, u,    \\
                                next);                                              \\
                        totals[r] = next.total;                                     \\
                    }                                                               \\
                }                                                                   \\
                for (short r = 0; r < R; ++r) {                                     \\
                    const float total = simd_sum(totals[r]);                        \\
                    if (lane == 0 && base + r < p.rowCount) {                       \\
                        y[base + r] = add_residual(total, residual, base + r,        \\
                                                   p.hasResidual);                  \\
                    }                                                               \\
                }                                                                   \\
            }

        GEMV_SHARED_KERNEL(gemv_q8_0_s2, decodeQ8_0, 2)
        GEMV_SHARED_KERNEL(gemv_q8_0_s4, decodeQ8_0, 4)
        GEMV_SHARED_KERNEL(gemv_q4_0_s2, decodeQ4_0, 2)
        GEMV_SHARED_KERNEL(gemv_q4_0_s4, decodeQ4_0, 4)
        GEMV_SHARED_KERNEL(gemv_q5_0_s2, decodeQ5_0, 2)
        GEMV_SHARED_KERNEL(gemv_q5_0_s4, decodeQ5_0, 4)
        GEMV_SHARED_KERNEL(gemv_q5_1_s2, decodeQ5_1, 2)
        GEMV_SHARED_KERNEL(gemv_q5_1_s4, decodeQ5_1, 4)
        GEMV_SHARED_KERNEL(gemv_q4_K_s2, decodeQ4_K, 2)
        GEMV_SHARED_KERNEL(gemv_q4_K_s4, decodeQ4_K, 4)
        GEMV_SHARED_KERNEL(gemv_q5_K_s2, decodeQ5_K, 2)
        GEMV_SHARED_KERNEL(gemv_q5_K_s4, decodeQ5_K, 4)
        GEMV_SHARED_KERNEL(gemv_q6_K_s2, decodeQ6_K, 2)
        GEMV_SHARED_KERNEL(gemv_q6_K_s4, decodeQ6_K, 4)

        // The q6_K super-block kernel ships in `Quantised.metal` now too, so its
        // prototype here would be a redefinition. Two rows a simdgroup measured
        // slower than one at every shape for that packing, so nothing is left to
        // price.


        /// `q4_K` at sixteen lanes a super-block — `q6_K`'s proven geometry — with
        /// two streams in flight instead of four. Two things this changes against
        /// the shipping eight-lane form: k = 1536's six super-blocks split 3:3
        /// across the streams instead of 2:1, and the live state drops to about
        /// thirty floats a lane (four activation `float4`s, two accumulators, one
        /// scale pair), which is the register footprint at which `gemv_q6_K_blk`
        /// keeps `maxTotalThreadsPerThreadgroup` at 1024 where the shipping `q4_K`
        /// form sits at 832. Each lane owns eight bytes of one sub-block pair, so
        /// it derives exactly one scale/minimum pair per super-block.
        #define GEMV_Q4K_PAIR_KERNEL(name, R)                                       \\
            kernel void name(                                                       \\
                device const uchar *weightBytes [[buffer(0)]],                      \\
                device const float *x [[buffer(1)]],                                \\
                device float *y [[buffer(2)]],                                      \\
                constant GEMVParams &p [[buffer(3)]],                               \\
                device const float *residual [[buffer(6)]],                         \\
                uint group [[threadgroup_position_in_grid]],                        \\
                uint simdgroup [[simdgroup_index_in_threadgroup]],                  \\
                uint lane [[thread_index_in_simdgroup]]) {                          \\
                const uint base = (group * ROWS_PER_THREADGROUP + simdgroup) * (R); \\
                if (base >= p.rowCount) { return; }                                 \\
                const uint spare = p.rowCount - 1 - base;                           \\
                const ushort tid = lane / 2, stream = lane % 2;                     \\
                const ushort pp = tid / 4, off = (tid % 4) * 8;                     \\
                const uint blocks = p.unitsPerRow / 32;                             \\
                device const uchar *rows[R];                                        \\
                for (short r = 0; r < (R); ++r) {                                   \\
                    const uint row = base + min((uint)r, spare);                    \\
                    rows[r] = weightBytes + p.weightOffset                          \\
                        + (ulong)row * p.rowStride;                                 \\
                }                                                                   \\
                float sumf[R];                                                      \\
                for (short r = 0; r < (R); ++r) { sumf[r] = 0.0f; }                 \\
                for (uint ib = stream; ib < blocks; ib += 2) {                      \\
                    device const float *yb = x + (ulong)ib * 256 + 64 * pp + off;   \\
                    const float4 y0 = *(device const float4 *)(yb + 0);             \\
                    const float4 y1 = *(device const float4 *)(yb + 4);             \\
                    const float4 y2 = *(device const float4 *)(yb + 32);            \\
                    const float4 y3 = *(device const float4 *)(yb + 36);            \\
                    const float sumyLow = dot(y0, 1.0f) + dot(y1, 1.0f);            \\
                    const float sumyHigh = dot(y2, 1.0f) + dot(y3, 1.0f);           \\
                    for (short r = 0; r < (R); ++r) {                               \\
                        device const uchar *b = rows[r] + (ulong)ib * 144;          \\
                        const float d = loadHalf(b), dmin = loadHalf(b + 2);        \\
                        float s0, m0, s1, m1;                                       \\
                        scaleAndMinimum(pp * 2, b + 4, s0, m0);                     \\
                        scaleAndMinimum(pp * 2 + 1, b + 4, s1, m1);                 \\
                        device const uchar *q = b + 16 + 32 * pp + off;             \\
                        const uchar4 a0 = load4(q), a1 = load4(q + 4);              \\
                        float4 lo = float4(a0 & 0x0F) * y0;                         \\
                        lo = fma(float4(a1 & 0x0F), y1, lo);                        \\
                        float4 hi = float4(a0 >> 4) * y2;                           \\
                        hi = fma(float4(a1 >> 4), y3, hi);                          \\
                        sumf[r] += d * (dot(lo, 1.0f) * s0 + dot(hi, 1.0f) * s1)    \\
                            - dmin * (sumyLow * m0 + sumyHigh * m1);                \\
                    }                                                               \\
                }                                                                   \\
                for (short r = 0; r < (R); ++r) {                                   \\
                    const float total = simd_sum(sumf[r]);                          \\
                    const uint row = base + (uint)r;                                \\
                    if (lane == 0 && row < p.rowCount) {                            \\
                        y[row] = add_residual(total, residual, row, p.hasResidual); \\
                    }                                                               \\
                }                                                                   \\
            }

        GEMV_Q4K_PAIR_KERNEL(gemv_q4_K_pair, 1)
        GEMV_Q4K_PAIR_KERNEL(gemv_q4_K_pair_r2, 2)

        // The two-row super-block arm won its race — 50.4 against 46.3 GB/s at
        // 8960x1536, and ahead at every other shape including 256 rows — and is
        // now the body of the shipping `gemv_q4_K_blk` itself, so its prototype
        // here would be a redefinition of a slower thing.


        // The q4_K super-block kernel now ships in `Quantised.metal`, which this
        // library already includes, so defining it again here is a redefinition.
        // Its two- and four-row arms measured 1.37x and 1.33x against its own
        // 1.25x on the wide shapes and lost 7% at 256 rows; that trade is recorded
        // on the shipping kernel and is unspent.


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
