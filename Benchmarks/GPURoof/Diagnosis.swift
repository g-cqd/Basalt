/// Probes that ask *why* the MLX 4-bit GEMV is slow per dispatch, rather than
/// racing more geometries against each other.
///
/// **The question the `mlx` mode cannot answer.** That mode races twenty-seven
/// MLX arms and reports the winner, so every number in it is relative to another
/// MLX arm. It has no bare read at the same grid over the same bytes, so it
/// cannot say whether the winner is at its shape's roof or a factor off it — and
/// at 896 rows the shape's roof is not the part's roof.
///
/// Four things are separated here, one arm each, all at the *shipping* grid so
/// that nothing but the load stream differs:
///
///   * **`roof_w`** — the packed plane alone, read at the shipping geometry with
///     no arithmetic. This is the one-stream bound for the shape.
///   * **`roof_wp`** — the same plus both sibling planes, read exactly as
///     ``loadHalf`` reads them: two `uchar` loads each, per row, per unit. Three
///     streams, no arithmetic.
///   * **`roof_wpa`** — the same with the planes read as `half`. The difference
///     between this and `roof_wp` is the *load count*; the difference between it
///     and `roof_w` is the *stream count*.
///   * **`roof_wpax`** — the above plus the activation reads. Every load the
///     shipping kernel issues, and none of its arithmetic.
///
/// and the shipping kernel itself closes the ladder. Whatever is missing between
/// two consecutive rungs is what that rung buys.
///
/// **`SHIFT` prices the divide.** ``decodeMLX4`` computes `unit / (groupSize >>
/// 3)` with `groupSize` a runtime field, and an Apple GPU has no integer divide.
/// Every arm here takes the units-per-group as a template parameter and a
/// negative value restores the runtime division, so the divide can be switched
/// off without any other change.
enum Diagnosis {
    /// The interleaved layout the repack produces, as a row stride.
    ///
    /// One group becomes `[scale: 2][bias: 2][packed: groupSize / 2]` bytes, so
    /// a row of `columns` weights at group size 64 is `columns * 9 / 16` bytes —
    /// **exactly what the three separate planes occupied**, because 32 + 2 + 2 is
    /// 36 either way. The repack moves bytes; it does not add any.
    static func fusedRowStride(columns: Int, groupSize: Int) -> Int {
        columns / groupSize * (groupSize / 2 + 4)
    }

    static let source = """
        // ------------------------------------------------- MLX 4-bit diagnosis

        /// A bare read at the four-row MLX geometry.
        ///
        /// `PLANES`: 0 none, 1 as two `uchar`s each, 2 as one `half` each.
        /// `XREAD`: whether the two `float4` activation loads a unit needs are made.
        /// `SHIFT`: `log2(unitsPerGroup)`, or negative to divide at runtime.
        template <int R, int PLANES, int XREAD, int SHIFT>
        inline void mlx_roof_arm(
            device const uchar *w, device const float *x, device float *y,
            constant GEMVParams &p, device const uchar *scales, device const uchar *biases,
            uint group, uint sg, uint lane)
        {
            const uint base = (group * 8 + sg) * R;
            if (base >= p.rowCount) { return; }
            const uint spare = p.rowCount - 1 - base;
            device const uchar *rowBase[R];
            uint groupBase[R];
            for (short r = 0; r < R; ++r) {
                const uint row = base + min((uint)r, spare);
                rowBase[r] = w + p.weightOffset + (ulong)row * p.rowStride;
                groupBase[r] = row * p.groupsPerRow;
            }
            device const half *scalePlane = (device const half *)scales;
            device const half *biasPlane = (device const half *)biases;
            const uint unitsPerGroup = p.groupSize >> 3;
            uint acc = 0;
            float facc = 0.0f;
            for (uint u = lane; u < p.unitsPerRow; u += 32) {
                const uint g = SHIFT >= 0 ? (u >> SHIFT) : (u / unitsPerGroup);
                if (XREAD) {
                    const float4 v0 = *(device const float4 *)(x + u * 8);
                    const float4 v1 = *(device const float4 *)(x + u * 8 + 4);
                    facc += v0.x + v0.y + v0.z + v0.w + v1.x + v1.y + v1.z + v1.w;
                }
                for (short r = 0; r < R; ++r) {
                    acc += as_type<uint>(load4(rowBase[r] + (ulong)u * 4));
                    const uint index = groupBase[r] + g;
                    if (PLANES == 1) {
                        facc += loadHalf(scales + (ulong)index * 2)
                            + loadHalf(biases + (ulong)index * 2);
                    } else if (PLANES == 2) {
                        facc += (float)scalePlane[index] + (float)biasPlane[index];
                    }
                }
            }
            const float t = simd_sum(float(acc) + facc);
            if (lane == 0) { y[base] = t; }
        }

        #define MLX_ROOF_ARM(name, R, PLANES, XREAD, SHIFT)                         \\
            kernel void name(                                                       \\
                device const uchar *w [[buffer(0)]],                                \\
                device const float *x [[buffer(1)]],                                \\
                device float *y [[buffer(2)]],                                      \\
                constant GEMVParams &p [[buffer(3)]],                               \\
                device const uchar *scales [[buffer(4)]],                           \\
                device const uchar *biases [[buffer(5)]],                           \\
                uint group [[threadgroup_position_in_grid]],                        \\
                uint sg [[simdgroup_index_in_threadgroup]],                         \\
                uint lane [[thread_index_in_simdgroup]]) {                          \\
                mlx_roof_arm<R, PLANES, XREAD, SHIFT>(                              \\
                    w, x, y, p, scales, biases, group, sg, lane);                   \\
            }

        MLX_ROOF_ARM(roof_mlx_w,     4, 0, 0, -1)
        MLX_ROOF_ARM(roof_mlx_wp,    4, 1, 0, -1)
        MLX_ROOF_ARM(roof_mlx_wpa,   4, 2, 0, -1)
        MLX_ROOF_ARM(roof_mlx_wpax,  4, 2, 1, -1)
        MLX_ROOF_ARM(roof_mlx_wpax3, 4, 2, 1,  3)

        /// A bare read at the *one-row* geometry a GGUF GEMV uses, over a row stride
        /// the caller sets — the cross-packing control, so `Q8_0`'s rate at a shape
        /// can be compared against a bare read of `Q8_0`'s own bytes at `Q8_0`'s own
        /// grid rather than against a four-bit kernel's.
        kernel void roof_rows_r1(device const uchar *w [[buffer(0)]],
                                 device float *y [[buffer(2)]],
                                 constant GEMVParams &p [[buffer(3)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
            const uint row = group * 8 + sg;
            if (row >= p.rowCount) { return; }
            device const uchar *r = w + p.weightOffset + (ulong)row * p.rowStride;
            uint acc = 0;
            for (uint u = lane; u < p.unitsPerRow; u += 32) {
                acc += as_type<uint>(load4(r + (ulong)u * 4));
            }
            const float t = simd_sum(float(acc));
            if (lane == 0) { y[row] = t; }
        }

        // ------------------------------------------- the interleaved MLX packing
        //
        // **One stream instead of three, at the same byte count.** A group's fp16
        // scale and fp16 bias are moved to sit immediately before the 32 packed
        // bytes they govern, so a row is `groups * 36` bytes of one buffer — the
        // same 36 bytes per 64 weights the three planes cost between them, in one
        // ascending run.
        //
        // The lane geometry is unchanged: lane `l` takes unit `l` and strides 32, a
        // unit is still four packed bytes and eight weights, and the eight lanes of
        // a group read the same four header bytes, which is a broadcast. What
        // changes is that a warp-wide iteration now touches one contiguous 144-byte
        // run of one buffer instead of a 128-byte run of one and two eight-byte runs
        // of two others.
        //
        // **It changes no bit.** The same scale and the same bias multiply the same
        // nibble in the same order; only the address they were read from moves.
        //
        // `USHIFT` is `log2(units per group)` — 3 at four bits and group size 64 —
        // and `GBYTES` is the group's stride including its header.
        template <int USHIFT, int GBYTES, typename Sink>
        inline void decodeMLX4Fused(device const uchar *row, uint unit, thread Sink &sink) {
            device const uchar *b = row + (ulong)(unit >> USHIFT) * GBYTES;
            const float scale = loadHalf(b);
            const float bias = loadHalf(b + 2);
            const uchar4 packed = load4(b + 4 + (unit & ((1 << USHIFT) - 1)) * 4);
            const uint out = unit * 8;
            const float4 low = float4(packed & 0x0F) * scale + bias;
            const float4 high = float4(packed >> 4) * scale + bias;
            sink.emit4(out, float4(low.x, high.x, low.y, high.y));
            sink.emit4(out + 4, float4(low.z, high.z, low.w, high.w));
        }

        template <int R, int USHIFT, int GBYTES>
        inline void mlx4_fused_arm(
            device const uchar *w, device const float *x, device float *y,
            constant GEMVParams &p, device const float *residual,
            uint group, uint sg, uint lane)
        {
            const uint base = (group * 8 + sg) * R;
            if (base >= p.rowCount) { return; }
            const uint spare = p.rowCount - 1 - base;
            device const uchar *rowBase[R];
            for (short r = 0; r < R; ++r) {
                rowBase[r] = w + p.weightOffset
                    + (ulong)(base + min((uint)r, spare)) * p.rowStride;
            }
            DotSink sinks[R];
            for (short r = 0; r < R; ++r) { sinks[r] = DotSink{x, 0.0f}; }
            for (uint u = lane; u < p.unitsPerRow; u += 32) {
                for (short r = 0; r < R; ++r) {
                    decodeMLX4Fused<USHIFT, GBYTES>(rowBase[r], u, sinks[r]);
                }
            }
            for (short r = 0; r < R; ++r) {
                const float total = simd_sum(sinks[r].total);
                const uint row = base + (uint)r;
                if (lane == 0 && row < p.rowCount) {
                    y[row] = add_residual(total, residual, row, p.hasResidual);
                }
            }
        }

        #define MLX4_FUSED_ARM(name, R, USHIFT, GBYTES)                             \\
            kernel void name(                                                       \\
                device const uchar *w [[buffer(0)]],                                \\
                device const float *x [[buffer(1)]],                                \\
                device float *y [[buffer(2)]],                                      \\
                constant GEMVParams &p [[buffer(3)]],                               \\
                device const float *residual [[buffer(6)]],                         \\
                uint group [[threadgroup_position_in_grid]],                        \\
                uint sg [[simdgroup_index_in_threadgroup]],                         \\
                uint lane [[thread_index_in_simdgroup]]) {                          \\
                mlx4_fused_arm<R, USHIFT, GBYTES>(                                  \\
                    w, x, y, p, residual, group, sg, lane);                         \\
            }

        MLX4_FUSED_ARM(mlx4_fused_r1, 1, 3, 36)
        MLX4_FUSED_ARM(mlx4_fused_r2, 2, 3, 36)
        MLX4_FUSED_ARM(mlx4_fused_r4, 4, 3, 36)
        MLX4_FUSED_ARM(mlx4_fused_r8, 8, 3, 36)

        /// A bare read of the interleaved row — the one-stream roof for the same
        /// bytes at the same grid, so the fused kernel can be told from its own
        /// bound the way the three-plane one now can.
        template <int R>
        inline void mlx4_fused_roof_arm(
            device const uchar *w, device float *y, constant GEMVParams &p,
            uint group, uint sg, uint lane)
        {
            const uint base = (group * 8 + sg) * R;
            if (base >= p.rowCount) { return; }
            const uint spare = p.rowCount - 1 - base;
            device const uchar *rowBase[R];
            for (short r = 0; r < R; ++r) {
                rowBase[r] = w + p.weightOffset
                    + (ulong)(base + min((uint)r, spare)) * p.rowStride;
            }
            uint acc = 0;
            for (uint u = lane; u < p.unitsPerRow; u += 32) {
                for (short r = 0; r < R; ++r) {
                    device const uchar *b = rowBase[r] + (ulong)(u >> 3) * 36;
                    acc += as_type<uint>(load4(b + 4 + (u & 7) * 4));
                    acc += (uint)b[0] + (uint)b[1] + (uint)b[2] + (uint)b[3];
                }
            }
            const float t = simd_sum(float(acc));
            if (lane == 0) { y[base] = t; }
        }

        #define MLX4_FUSED_ROOF(name, R)                                            \\
            kernel void name(                                                       \\
                device const uchar *w [[buffer(0)]],                                \\
                device float *y [[buffer(2)]],                                      \\
                constant GEMVParams &p [[buffer(3)]],                               \\
                uint group [[threadgroup_position_in_grid]],                        \\
                uint sg [[simdgroup_index_in_threadgroup]],                         \\
                uint lane [[thread_index_in_simdgroup]]) {                          \\
                mlx4_fused_roof_arm<R>(w, y, p, group, sg, lane);                   \\
            }

        MLX4_FUSED_ROOF(roof_mlx_fused_r4, 4)
        """
}
