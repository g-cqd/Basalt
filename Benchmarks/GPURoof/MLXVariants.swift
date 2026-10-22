/// Candidate geometries for the MLX 4-bit affine GEMV, written against the
/// engine's own parameter block so the only thing that differs is the shape of
/// the work.
///
/// **Why this packing gets its own family, and one hypothesis it disproved.**
/// The GGUF sweep in ``Variants`` found `R > 1` rows per simdgroup a wash, and
/// the obvious explanation was that `GEMV_ROWS_KERNEL` re-reads the activation
/// once per row where MLX's `qmv` shares one register-resident copy across its
/// four. The `SHARE` axis below exists to test that, and **it is false**: the
/// `_ns` arms nest the row loop the losing way and measure 1.655x against the
/// sharing form's 1.656x. The compiler common-subexpressions the activation
/// loads whichever way the loops are nested, because nothing inside the loop
/// stores through `y`. So the GGUF result was not an artefact of the nesting,
/// and it reproduces here (see the `shared` mode).
///
/// What actually differs is *what fraction of a kernel's loads the activation
/// is*. Per four packed bytes, `gemv_mlx4` issues one weight load, four
/// sibling-plane byte loads and two `float4` activation loads — so the
/// activation is two of five. `gemv_q4_K` issues thirteen loads for its four
/// bytes, of which the activation is two, and `gemv_q8_0` is already at the
/// DRAM roof and has nothing to give. Four rows per simdgroup takes the
/// activation term to a quarter of itself, which is 1.41x of five loads and
/// 1.06x of thirteen.
///
/// Four axes, spelled as template parameters so that every arm is a separately
/// compiled kernel with its loops unrolled and nothing left as a runtime knob:
///
///   * **`BYTES`** — packed bytes one lane reads per row per iteration. Four is
///     what ships: eight weights. Sixteen is thirty-two weights, which at a
///     group size of sixty-four is half a group, so the scale and the bias are
///     fetched once per thirty-two weights instead of once per eight.
///   * **`ROWS`** — output rows one simdgroup produces, sharing one loaded
///     activation between them.
///   * **`SIMDGROUPS`** — simdgroups per threadgroup. Eight is what ships (256
///     threads); MLX runs two (64 threads) and four rows each, which is the
///     same eight rows per threadgroup and therefore the same grid.
///   * **`WIDE`** — whether the packed bytes arrive in one vector load or in
///     four-byte pieces. Separates "one load instead of four" from "one scale
///     fetch instead of four", which `BYTES` alone conflates.
///
/// and two booleans:
///
///   * **`ALIGNED`** — the sibling planes read as `half` rather than as two
///     `uchar`s. ``loadHalf`` exists because a `ggml` block puts its fp16 scale
///     at an odd byte offset; an MLX sibling plane is a dense fp16 array whose
///     base is a buffer base, so the reason does not apply and the cost — two
///     loads per scale, two per bias, per unit — does.
///   * **`FACTOR`** — `scale * Σ(x·q) + bias * Σx` instead of
///     `Σ(x · (q·scale + bias))`. **This reassociates**; see the note on
///     ``MLXVariants/reassociating``.
enum MLXVariants {
    /// Arms whose result is not bit-identical to the shipping kernel's, and the
    /// reason for each.
    ///
    /// `BYTES > 4` changes which weights a lane accumulates — lane `l` takes
    /// units `l, l+32, …` and a unit is now four times as wide — so the partial
    /// sums fed to `simd_sum` are different partial sums of the same terms.
    /// `FACTOR` distributes the group's bias out of the per-element product.
    /// Both are exact in real arithmetic and neither is in floating point, so an
    /// arm carrying either is held to token identity against mlx-lm rather than
    /// to bit identity against what ships.
    static let reassociating = ["BYTES > 4", "FACTOR"]

    static let source = """
        // ------------------------------------------------- MLX 4-bit candidates

        /// `gemv_mlx4` and `gemv_mlx8` as they stood before this sweep: one output
        /// row per simdgroup, and a weight address derived from a group and a part
        /// rather than from the unit.
        ///
        /// **Preserved here because the shipping kernels are no longer the
        /// baseline.** `GEMV_MLX_KERNEL` now generates the four-row form, so
        /// `gemv_mlx4` measures the *new* geometry and a race against it would
        /// report 1.00x and prove nothing. A benchmark that cannot still produce
        /// the number it was used to justify is a benchmark that has to be taken on
        /// trust; these two kernels are what keep the 1.65x re-derivable.
        template <typename Sink>
        inline void decodeMLX4Legacy(device const uchar *row, device const uchar *scales,
                                     device const uchar *biases, uint groupBase,
                                     uint groupSize, uint unit, thread Sink &sink) {
            const uint unitsPerGroup = groupSize >> 3;
            const uint group = unit / unitsPerGroup, part = unit % unitsPerGroup;
            device const uchar *q = row + (ulong)group * (groupSize >> 1) + part * 4;
            const float scale = loadHalf(scales + (ulong)(groupBase + group) * 2);
            const float bias = loadHalf(biases + (ulong)(groupBase + group) * 2);
            const uchar4 packed = load4(q);
            const uint out = group * groupSize + part * 8;
            const float4 low = float4(packed & 0x0F) * scale + bias;
            const float4 high = float4(packed >> 4) * scale + bias;
            sink.emit4(out, float4(low.x, high.x, low.y, high.y));
            sink.emit4(out + 4, float4(low.z, high.z, low.w, high.w));
        }

        template <typename Sink>
        inline void decodeMLX8Legacy(device const uchar *row, device const uchar *scales,
                                     device const uchar *biases, uint groupBase,
                                     uint groupSize, uint unit, thread Sink &sink) {
            const uint unitsPerGroup = groupSize >> 2;
            const uint group = unit / unitsPerGroup, part = unit % unitsPerGroup;
            device const uchar *q = row + (ulong)group * groupSize + part * 4;
            const float scale = loadHalf(scales + (ulong)(groupBase + group) * 2);
            const float bias = loadHalf(biases + (ulong)(groupBase + group) * 2);
            sink.emit4(group * groupSize + part * 4, float4(load4(q)) * scale + bias);
        }

        #define GEMV_MLX_LEGACY_KERNEL(name, decoder)                               \\
            kernel void name(                                                       \\
                device const uchar *weightBytes [[buffer(0)]],                      \\
                device const float *x [[buffer(1)]],                                \\
                device float *y [[buffer(2)]],                                      \\
                constant GEMVParams &p [[buffer(3)]],                               \\
                device const uchar *scales [[buffer(4)]],                           \\
                device const uchar *biases [[buffer(5)]],                           \\
                device const float *residual [[buffer(6)]],                         \\
                uint group [[threadgroup_position_in_grid]],                        \\
                uint simdgroup [[simdgroup_index_in_threadgroup]],                  \\
                uint lane [[thread_index_in_simdgroup]]) {                          \\
                const uint row = group * ROWS_PER_THREADGROUP + simdgroup;          \\
                if (row >= p.rowCount) { return; }                                  \\
                device const uchar *w =                                             \\
                    weightBytes + p.weightOffset + (ulong)row * p.rowStride;        \\
                DotSink sink{x, 0.0f};                                              \\
                const uint groupBase = row * p.groupsPerRow;                        \\
                for (uint u = lane; u < p.unitsPerRow; u += 32) {                   \\
                    decoder(w, scales, biases, groupBase, p.groupSize, u, sink);    \\
                }                                                                   \\
                const float total = simd_sum(sink.total);                           \\
                if (lane == 0) {                                                    \\
                    y[row] = add_residual(total, residual, row, p.hasResidual);     \\
                }                                                                   \\
            }

        GEMV_MLX_LEGACY_KERNEL(mlx4_legacy, decodeMLX4Legacy)
        GEMV_MLX_LEGACY_KERNEL(mlx8_legacy, decodeMLX8Legacy)

        /// One arm of the MLX 4-bit GEMV.
        ///
        /// The loop body is ordered so that the activation is loaded once and
        /// consumed `ROWS` times: the packed weights for all `ROWS` rows are pulled
        /// into registers first, then the unit is walked in chunks of eight weights
        /// and each chunk's eight activations are read once for every row.
        ///
        /// At `BYTES == 4`, `WIDE == false`, `ROWS == 1` and `FACTOR == false` this
        /// is the shipping kernel term for term, including the order the eight
        /// products are added in.
        template <int BYTES, int ROWS, int SIMDGROUPS, bool WIDE, bool ALIGNED, bool FACTOR,
                  bool SHARE = true>
        inline void mlx4_arm(
            device const uchar *weightBytes, device const float *x, device float *y,
            constant GEMVParams &p, device const uchar *scales, device const uchar *biases,
            device const float *residual, uint group, uint simdgroup, uint lane)
        {
            constexpr int WORDS = BYTES / 4;
            constexpr uint VALUES = (uint)BYTES * 2;
            const uint base = (group * SIMDGROUPS + simdgroup) * ROWS;
            if (base >= p.rowCount) { return; }

            const uint unitsPerRow = p.columns / VALUES;
            const uint unitsPerGroup = p.groupSize / VALUES;
            device const half *scalePlane = (device const half *)scales;
            device const half *biasPlane = (device const half *)biases;

            // A threadgroup that overhangs the matrix still reads bytes the matrix
            // owns: the row index is clamped and the *store* is what the guard
            // removes. Reading a row twice is free; reading past the tensor is not.
            device const uchar *rowBase[ROWS];
            uint groupBase[ROWS];
            for (short r = 0; r < ROWS; ++r) {
                const uint row = min(base + (uint)r, p.rowCount - 1);
                rowBase[r] = weightBytes + p.weightOffset + (ulong)row * p.rowStride;
                groupBase[r] = row * p.groupsPerRow;
            }

            float acc[ROWS];
            for (short r = 0; r < ROWS; ++r) { acc[r] = 0.0f; }

            for (uint u = lane; u < unitsPerRow; u += 32) {
                const uint g = u / unitsPerGroup;
                const uint out = u * VALUES;

                uint packed[ROWS][WORDS];
                float scale[ROWS], bias[ROWS];
                for (short r = 0; r < ROWS; ++r) {
                    device const uchar *q = rowBase[r] + (ulong)u * BYTES;
                    if (WIDE && WORDS == 4) {
                        const uint4 v = uint4(*(device const packed_uint4 *)q);
                        packed[r][0] = v.x; packed[r][1] = v.y;
                        packed[r][2] = v.z; packed[r][3] = v.w;
                    } else if (WIDE && WORDS == 2) {
                        const uint2 v = uint2(*(device const packed_uint2 *)q);
                        packed[r][0] = v.x; packed[r][1] = v.y;
                    } else {
                        for (short c = 0; c < WORDS; ++c) {
                            packed[r][c] = as_type<uint>(load4(q + c * 4));
                        }
                    }
                    const uint index = groupBase[r] + g;
                    scale[r] = ALIGNED ? (float)scalePlane[index]
                                       : loadHalf(scales + (ulong)index * 2);
                    bias[r] = ALIGNED ? (float)biasPlane[index]
                                      : loadHalf(biases + (ulong)index * 2);
                }

                // Eight weights at a time: one four-byte word, one pair of `float4`
                // activation loads, and `ROWS` accumulations against them.
                float partial[ROWS];
                if (FACTOR) { for (short r = 0; r < ROWS; ++r) { partial[r] = 0.0f; } }
                float xtotal = 0.0f;
                // `SHARE` decides which of the two loops is outer, and that is the
                // whole difference between this and ``Variants``' `GEMV_ROWS_KERNEL`.
                // Rows outside means one activation load feeds `ROWS` accumulations;
                // rows inside means each row loads the activation for itself, which
                // is what the GGUF sweep measured when it called `R > 1` a wash.
                for (short rc = 0; rc < (SHARE ? WORDS : WORDS * ROWS); ++rc) {
                    const short c = SHARE ? rc : (rc % WORDS);
                    const float4 v0 = *(device const float4 *)(x + out + c * 8);
                    const float4 v1 = *(device const float4 *)(x + out + c * 8 + 4);
                    if (FACTOR && (SHARE || rc < WORDS)) {
                        xtotal += v0.x + v0.y + v0.z + v0.w + v1.x + v1.y + v1.z + v1.w;
                    }
                    for (short rr = 0; rr < (SHARE ? ROWS : 1); ++rr) {
                        const short r = SHARE ? rr : (rc / WORDS);
                        const uchar4 b = as_type<uchar4>(packed[r][c]);
                        const float4 low = float4(b & 0x0F);
                        const float4 high = float4(b >> 4);
                        // Even weights are the low nibbles, odd the high, so the two
                        // float4s interleave rather than sitting 32 apart the way
                        // Q4_0's do.
                        const float4 w0 = float4(low.x, high.x, low.y, high.y);
                        const float4 w1 = float4(low.z, high.z, low.w, high.w);
                        if (FACTOR) {
                            float t = partial[r];
                            t = fma(w0.x, v0.x, t); t = fma(w0.y, v0.y, t);
                            t = fma(w0.z, v0.z, t); t = fma(w0.w, v0.w, t);
                            t = fma(w1.x, v1.x, t); t = fma(w1.y, v1.y, t);
                            t = fma(w1.z, v1.z, t); t = fma(w1.w, v1.w, t);
                            partial[r] = t;
                        } else {
                            const float4 d0 = w0 * scale[r] + bias[r];
                            const float4 d1 = w1 * scale[r] + bias[r];
                            float t = acc[r];
                            t = fma(d0.x, v0.x, t); t = fma(d0.y, v0.y, t);
                            t = fma(d0.z, v0.z, t); t = fma(d0.w, v0.w, t);
                            t = fma(d1.x, v1.x, t); t = fma(d1.y, v1.y, t);
                            t = fma(d1.z, v1.z, t); t = fma(d1.w, v1.w, t);
                            acc[r] = t;
                        }
                    }
                }
                if (FACTOR) {
                    for (short r = 0; r < ROWS; ++r) {
                        acc[r] = fma(scale[r], partial[r], fma(bias[r], xtotal, acc[r]));
                    }
                }
            }

            for (short r = 0; r < ROWS; ++r) {
                const float total = simd_sum(acc[r]);
                const uint row = base + (uint)r;
                if (lane == 0 && row < p.rowCount) {
                    y[row] = add_residual(total, residual, row, p.hasResidual);
                }
            }
        }

        #define MLX4_ARM_S(name, BYTES, ROWS, SIMDGROUPS, WIDE, ALIGNED, FACTOR, SHARE) \\
            kernel void name(                                                       \\
                device const uchar *weightBytes [[buffer(0)]],                      \\
                device const float *x [[buffer(1)]],                                \\
                device float *y [[buffer(2)]],                                      \\
                constant GEMVParams &p [[buffer(3)]],                               \\
                device const uchar *scales [[buffer(4)]],                           \\
                device const uchar *biases [[buffer(5)]],                           \\
                device const float *residual [[buffer(6)]],                         \\
                uint group [[threadgroup_position_in_grid]],                        \\
                uint simdgroup [[simdgroup_index_in_threadgroup]],                  \\
                uint lane [[thread_index_in_simdgroup]]) {                          \\
                mlx4_arm<BYTES, ROWS, SIMDGROUPS, WIDE, ALIGNED, FACTOR, SHARE>(    \\
                    weightBytes, x, y, p, scales, biases, residual, group,          \\
                    simdgroup, lane);                                               \\
            }

        #define MLX4_ARM(name, BYTES, ROWS, SIMDGROUPS, WIDE, ALIGNED, FACTOR)      \\
            MLX4_ARM_S(name, BYTES, ROWS, SIMDGROUPS, WIDE, ALIGNED, FACTOR, true)

        // The shipping geometry, restated through the template — the control that
        // says the template itself costs nothing.
        MLX4_ARM(mlx4_b4_r1_sg8, 4, 1, 8, false, false, false)
        // One axis at a time, from the shipping geometry.
        MLX4_ARM(mlx4_b4_r1_sg8_al, 4, 1, 8, false, true, false)
        MLX4_ARM(mlx4_b4_r2_sg8_al, 4, 2, 8, false, true, false)
        MLX4_ARM(mlx4_b4_r4_sg8_al, 4, 4, 8, false, true, false)
        MLX4_ARM(mlx4_b8_r1_sg8_al, 8, 1, 8, true, true, false)
        MLX4_ARM(mlx4_b16_r1_sg8_al, 16, 1, 8, true, true, false)
        // Wide unit with narrow loads: the scale amortisation without the vector
        // load, which is what separates the two.
        MLX4_ARM(mlx4_b16_r1_sg8_al_nw, 16, 1, 8, false, true, false)
        // Both axes together.
        MLX4_ARM(mlx4_b8_r2_sg8_al, 8, 2, 8, true, true, false)
        MLX4_ARM(mlx4_b8_r4_sg8_al, 8, 4, 8, true, true, false)
        MLX4_ARM(mlx4_b16_r2_sg8_al, 16, 2, 8, true, true, false)
        MLX4_ARM(mlx4_b16_r4_sg8_al, 16, 4, 8, true, true, false)
        // MLX's own threadgroup: two simdgroups of four rows, so eight rows per
        // threadgroup and the same grid as what ships, at a quarter of the threads.
        MLX4_ARM(mlx4_b8_r4_sg2_al, 8, 4, 2, true, true, false)
        MLX4_ARM(mlx4_b16_r4_sg2_al, 16, 4, 2, true, true, false)
        MLX4_ARM(mlx4_b16_r2_sg4_al, 16, 2, 4, true, true, false)
        // The factorised sum, on the two shapes most likely to want it.
        MLX4_ARM(mlx4_b16_r4_sg8_al_f, 16, 4, 8, true, true, true)
        MLX4_ARM(mlx4_b8_r4_sg8_al_f, 8, 4, 8, true, true, true)
        // Four rows *without* the sharing — the row loop outside the chunk loop, so
        // every row reloads the activation. This is `GEMV_ROWS_KERNEL`'s shape, and
        // it is here to say whether the GGUF sweep's null result was about `R` or
        // about the loop nesting.
        MLX4_ARM_S(mlx4_b4_r4_sg8_al_ns, 4, 4, 8, false, true, false, false)
        MLX4_ARM_S(mlx4_b8_r4_sg8_al_ns, 8, 4, 8, true, true, false, false)
        // Eight rows, to find where the sharing stops paying: it divides the
        // activation loads by eight instead of four and divides the threadgroup
        // count by eight as well, and one of those runs out first.
        MLX4_ARM(mlx4_b4_r8_sg8_al, 4, 8, 8, false, true, false)
        MLX4_ARM(mlx4_b8_r8_sg8_al, 8, 8, 8, true, true, false)
        MLX4_ARM(mlx4_b4_r8_sg2_al, 4, 8, 2, false, true, false)
        // The four-byte unit at MLX's threadgroup width: eight rows per threadgroup
        // as now, so the grid is unchanged, at 64 threads instead of 256. Bit
        // identical, and the only arm that is both.
        MLX4_ARM(mlx4_b4_r4_sg2_al, 4, 4, 2, false, true, false)
        // The exact kernel this ends up shipping: four rows, eight simdgroups,
        // and the sibling planes still read as two `uchar`s — because the gather
        // shares the decoder and cannot promise its planes are two-byte aligned.
        MLX4_ARM(mlx4_b4_r4_sg8, 4, 4, 8, false, false, false)
        MLX4_ARM(mlx4_b4_r2_sg4_al, 4, 2, 4, false, true, false)
        MLX4_ARM(mlx4_b4_r4_sg4_al, 4, 4, 4, false, true, false)

        // ------------------------------------------------- MLX 8-bit candidates
        //
        // **Eight bits is not four bits with a different mask, and the reason `R`
        // paid at four is exactly the reason it might not here.** A four-byte unit
        // is eight weights at four bits and *four* at eight, so an eight-bit unit
        // reads one `float4` of activation where a four-bit one reads two — the
        // activation is one load of four rather than two of five, and there is a
        // quarter as much to save. Meanwhile the packing moves twice the bytes per
        // weight, which puts it where `Q8_0` already is: at the roof, with nothing
        // to give. `Q8_0` measured 0.96 at `R = 4`. This says whether MLX8 does too.

        template <int ROWS, int SIMDGROUPS>
        inline void mlx8_arm(
            device const uchar *weightBytes, device const float *x, device float *y,
            constant GEMVParams &p, device const uchar *scales, device const uchar *biases,
            device const float *residual, uint group, uint simdgroup, uint lane)
        {
            const uint base = (group * SIMDGROUPS + simdgroup) * ROWS;
            if (base >= p.rowCount) { return; }
            const uint unitsPerGroup = p.groupSize >> 2;

            device const uchar *rowBase[ROWS];
            uint groupBase[ROWS];
            for (short r = 0; r < ROWS; ++r) {
                const uint row = min(base + (uint)r, p.rowCount - 1);
                rowBase[r] = weightBytes + p.weightOffset + (ulong)row * p.rowStride;
                groupBase[r] = row * p.groupsPerRow;
            }
            float acc[ROWS];
            for (short r = 0; r < ROWS; ++r) { acc[r] = 0.0f; }

            for (uint u = lane; u < p.unitsPerRow; u += 32) {
                const uint g = u / unitsPerGroup;
                const float4 v = *(device const float4 *)(x + u * 4);
                for (short r = 0; r < ROWS; ++r) {
                    const uchar4 packed = load4(rowBase[r] + (ulong)u * 4);
                    const float scale = loadHalf(scales + (ulong)(groupBase[r] + g) * 2);
                    const float bias = loadHalf(biases + (ulong)(groupBase[r] + g) * 2);
                    const float4 d = float4(packed) * scale + bias;
                    float t = acc[r];
                    t = fma(d.x, v.x, t); t = fma(d.y, v.y, t);
                    t = fma(d.z, v.z, t); t = fma(d.w, v.w, t);
                    acc[r] = t;
                }
            }
            for (short r = 0; r < ROWS; ++r) {
                const float total = simd_sum(acc[r]);
                const uint row = base + (uint)r;
                if (lane == 0 && row < p.rowCount) {
                    y[row] = add_residual(total, residual, row, p.hasResidual);
                }
            }
        }

        #define MLX8_ARM(name, ROWS, SIMDGROUPS)                                    \\
            kernel void name(                                                       \\
                device const uchar *weightBytes [[buffer(0)]],                      \\
                device const float *x [[buffer(1)]],                                \\
                device float *y [[buffer(2)]],                                      \\
                constant GEMVParams &p [[buffer(3)]],                               \\
                device const uchar *scales [[buffer(4)]],                           \\
                device const uchar *biases [[buffer(5)]],                           \\
                device const float *residual [[buffer(6)]],                         \\
                uint group [[threadgroup_position_in_grid]],                        \\
                uint simdgroup [[simdgroup_index_in_threadgroup]],                  \\
                uint lane [[thread_index_in_simdgroup]]) {                          \\
                mlx8_arm<ROWS, SIMDGROUPS>(weightBytes, x, y, p, scales, biases,    \\
                                           residual, group, simdgroup, lane);       \\
            }

        MLX8_ARM(mlx8_r1_sg8, 1, 8)
        MLX8_ARM(mlx8_r2_sg8, 2, 8)
        MLX8_ARM(mlx8_r4_sg8, 4, 8)
        """
}
