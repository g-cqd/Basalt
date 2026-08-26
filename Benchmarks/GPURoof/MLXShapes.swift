/// The MLX checkpoint the three-engine table races, laid out as the decode step
/// it actually is.
///
/// `/tmp/basalt-models/mlx-qwen` is Qwen2.5-0.5B-Instruct quantised by
/// `mlx_lm.convert` at four bits with a group size of sixty-four, and its
/// embedding is tied — so the output head is the embedding matrix read as a
/// projection, 151936 rows of 896, and it is 28% of the model's bytes on its
/// own.
///
/// **A row is not one contiguous run here.** An MLX affine tensor is three
/// planes: `k/2` packed bytes, `k/64` fp16 scales and `k/64` fp16 biases, the
/// last two in sibling tensors of their own. So a projection streams
/// `rows * (k/2 + k/16)` bytes and this file reports both parts, because a
/// candidate that reads the sibling planes fewer times moves fewer bytes as
/// well as issuing fewer loads.
struct MLXProjection {
    let rows: Int
    let columns: Int

    /// Packed weight bytes for one row: four bits each.
    var rowStride: Int { columns / 2 }
    /// Scale-plane *and* bias-plane groups for one row.
    func groups(_ groupSize: Int) -> Int { columns / groupSize }
}

/// One MLX model's decode step, in graph order.
struct MLXModelShape {
    let name: String
    let groupSize: Int
    let block: [MLXProjection]
    let layers: Int
    let head: MLXProjection

    var dispatches: [MLXProjection] {
        var all: [MLXProjection] = []
        for _ in 0..<layers { all.append(contentsOf: block) }
        all.append(head)
        return all
    }

    /// Packed weight bytes one decode step streams.
    var weightBytes: Int { dispatches.reduce(0) { $0 + $1.rows * $1.rowStride } }

    /// Scale and bias bytes one decode step streams — two fp16 planes.
    var planeBytes: Int {
        dispatches.reduce(0) { $0 + $1.rows * $1.groups(groupSize) * 4 }
    }

    var streamedBytes: Int { weightBytes + planeBytes }
}

/// Qwen2.5-0.5B-Instruct at four bits, group size sixty-four, tied embedding.
///
/// hidden 896, intermediate 4864, 24 layers, 14 query heads and 2 key/value
/// heads at a head width of 64 — so `k` and `v` are 128 rows and everything
/// else reduces over 896.
func mlxQwen25() -> MLXModelShape {
    MLXModelShape(
        name: "Qwen2.5-0.5B MLX4-g64",
        groupSize: 64,
        block: [
            MLXProjection(rows: 896, columns: 896),    // q
            MLXProjection(rows: 128, columns: 896),    // k
            MLXProjection(rows: 128, columns: 896),    // v
            MLXProjection(rows: 896, columns: 896),    // o
            MLXProjection(rows: 4864, columns: 896),   // gate
            MLXProjection(rows: 4864, columns: 896),   // up
            MLXProjection(rows: 896, columns: 4864),   // down
        ],
        layers: 24,
        head: MLXProjection(rows: 151_936, columns: 896))
}

/// One candidate MLX GEMV: which shader, how many rows a simdgroup takes and
/// how many simdgroups a threadgroup holds.
///
/// The two together decide the grid — `rows / (rowsPerSimdgroup *
/// simdgroups)` threadgroups — and `simdgroups * 32` is the threadgroup width,
/// which is the axis a fixed 256-thread dispatch cannot express.
struct MLXArm: Sendable {
    let function: String
    let rowsPerSimdgroup: Int
    let simdgroups: Int
    /// Whether the arm's answer is bit-identical to the shipping kernel's.
    let exact: Bool

    var threadsPerThreadgroup: Int { simdgroups * 32 }
    func threadgroups(rows: Int) -> Int {
        (rows + rowsPerSimdgroup * simdgroups - 1) / (rowsPerSimdgroup * simdgroups)
    }
}

enum MLXArms {
    /// The four-bit MLX GEMV as it stood before this sweep — one output row per
    /// simdgroup — kept as a kernel of its own because `gemv_mlx4` is now the
    /// four-row form and racing that against itself proves nothing.
    static let baseline = MLXArm(
        function: "mlx4_legacy", rowsPerSimdgroup: 1, simdgroups: 8, exact: true)

    /// Every candidate, in the order the axes were opened.
    static let all: [MLXArm] = [
        baseline,
        // What ships, so the sweep says whether the kernel in the library is
        // still the one the sweep chose.
        MLXArm(function: "gemv_mlx4", rowsPerSimdgroup: 4, simdgroups: 8, exact: true),
        MLXArm(function: "mlx4_b4_r1_sg8", rowsPerSimdgroup: 1, simdgroups: 8, exact: true),
        MLXArm(function: "mlx4_b4_r1_sg8_al", rowsPerSimdgroup: 1, simdgroups: 8, exact: true),
        MLXArm(function: "mlx4_b4_r2_sg8_al", rowsPerSimdgroup: 2, simdgroups: 8, exact: true),
        MLXArm(function: "mlx4_b4_r4_sg8_al", rowsPerSimdgroup: 4, simdgroups: 8, exact: true),
        MLXArm(function: "mlx4_b8_r1_sg8_al", rowsPerSimdgroup: 1, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b16_r1_sg8_al", rowsPerSimdgroup: 1, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b16_r1_sg8_al_nw", rowsPerSimdgroup: 1, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b8_r2_sg8_al", rowsPerSimdgroup: 2, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b8_r4_sg8_al", rowsPerSimdgroup: 4, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b16_r2_sg8_al", rowsPerSimdgroup: 2, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b16_r4_sg8_al", rowsPerSimdgroup: 4, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b8_r4_sg2_al", rowsPerSimdgroup: 4, simdgroups: 2, exact: false),
        MLXArm(function: "mlx4_b16_r4_sg2_al", rowsPerSimdgroup: 4, simdgroups: 2, exact: false),
        MLXArm(function: "mlx4_b16_r2_sg4_al", rowsPerSimdgroup: 2, simdgroups: 4, exact: false),
        MLXArm(function: "mlx4_b16_r4_sg8_al_f", rowsPerSimdgroup: 4, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b8_r4_sg8_al_f", rowsPerSimdgroup: 4, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b4_r4_sg8_al_ns", rowsPerSimdgroup: 4, simdgroups: 8, exact: true),
        MLXArm(function: "mlx4_b8_r4_sg8_al_ns", rowsPerSimdgroup: 4, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b4_r8_sg8_al", rowsPerSimdgroup: 8, simdgroups: 8, exact: true),
        MLXArm(function: "mlx4_b8_r8_sg8_al", rowsPerSimdgroup: 8, simdgroups: 8, exact: false),
        MLXArm(function: "mlx4_b4_r8_sg2_al", rowsPerSimdgroup: 8, simdgroups: 2, exact: true),
        MLXArm(function: "mlx4_b4_r4_sg2_al", rowsPerSimdgroup: 4, simdgroups: 2, exact: true),
        MLXArm(function: "mlx4_b4_r4_sg8", rowsPerSimdgroup: 4, simdgroups: 8, exact: true),
        MLXArm(function: "mlx4_b4_r2_sg4_al", rowsPerSimdgroup: 2, simdgroups: 4, exact: true),
        MLXArm(function: "mlx4_b4_r4_sg4_al", rowsPerSimdgroup: 4, simdgroups: 4, exact: true),
    ]

    /// The eight-bit family, whose baseline is the pre-sweep one-row kernel for
    /// the same reason the four-bit one is.
    ///
    /// **This exists because the four-bit result was applied to eight bits
    /// without being measured there.** `GEMV_MLX_KERNEL` generates both, so
    /// giving `gemv_mlx4` four rows gave `gemv_mlx8` four rows as well — on a
    /// packing whose GGUF analogue, `Q8_0`, measured **0.96** at `R = 4`
    /// because it is already at the DRAM roof. No MLX 8-bit checkpoint is in
    /// the default set, so nothing else in this project would have caught it.
    ///
    /// It did lose: 64.3 GB/s at one row against 63.6 at four, with the gap
    /// widening to 58.9 against 56.0 under a barrier between every launch. So
    /// `gemv_mlx8` keeps one row and takes only the address arithmetic, which
    /// is 1.15x on its own.
    static let eightBit: [MLXArm] = [
        MLXArm(function: "mlx8_legacy", rowsPerSimdgroup: 1, simdgroups: 8, exact: true),
        MLXArm(function: "gemv_mlx8", rowsPerSimdgroup: 1, simdgroups: 8, exact: true),
        MLXArm(function: "mlx8_r1_sg8", rowsPerSimdgroup: 1, simdgroups: 8, exact: true),
        MLXArm(function: "mlx8_r2_sg8", rowsPerSimdgroup: 2, simdgroups: 8, exact: true),
        MLXArm(function: "mlx8_r4_sg8", rowsPerSimdgroup: 4, simdgroups: 8, exact: true),
    ]
}
