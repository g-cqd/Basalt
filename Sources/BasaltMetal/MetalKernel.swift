import BasaltCore
import Synchronization

/// Every kernel in this module's `default.metallib`, named once.
///
/// An enum rather than string literals at the call sites so that a kernel
/// renamed in the shader fails to compile here instead of failing to load at
/// probe time on a user's machine.
enum MetalKernel: String, CaseIterable, Hashable, Sendable {
    case gemvFloat16 = "gemv_f16"
    case gemvFloat32 = "gemv_f32"
    case gemmFloat16 = "gemm_f16"
    case gemmFloat32 = "gemm_f32"
    /// fp16 weights against fp32 activations. The GEMM a compiled prefill
    /// region runs; see `Dense.metal`.
    case gemmFloat16Weights = "gemm_f16w_f32a"

    // The same three staging one element at a time, for the shapes a vector load
    // cannot reach. A separate kernel rather than a branch inside the one above:
    // both staging widths compiled into one body cost every dispatch the
    // register budget of the wider, which measured 10 ms of a 148 ms prefill.
    // ``TiledGEMM`` is where the choice is made. See `Tiled.metal`.
    case gemmFloat16Narrow = "gemm_f16_narrow"
    case gemmFloat32Narrow = "gemm_f32_narrow"
    case gemmFloat16WeightsNarrow = "gemm_f16w_f32a_narrow"

    /// The mixed-precision GEMM with the staging's bounds tests compiled away,
    /// for a shape whose tiles all lie wholly inside both operands.
    ///
    /// A third kernel for the same reason there is a second: the test guards a
    /// device load and so costs a predicated load rather than a select, eight of
    /// them per thread per k-block. See `Tiled.metal`.
    case gemmFloat16WeightsExact = "gemm_f16w_f32a_exact"

    // The same three against an activation that is *already* fp16, for the
    // values ``MetalNarrowing`` found are read by nothing but projections. The
    // staging widened those to `half` anyway, so this family multiplies the same
    // bits from half the bytes and four fewer conversions a thread a k-block.
    case gemmFloat16Activation = "gemm_f16w_f16a"
    case gemmFloat16ActivationNarrow = "gemm_f16w_f16a_narrow"
    case gemmFloat16ActivationExact = "gemm_f16w_f16a_exact"

    // And all six again, each scaling its accumulator by an activation of a
    // value the region already computed before it stores — the epilogue that
    // lets a gated feed-forward's multiply stop being a launch and stop
    // materialising the up projection. See
    // ``MetalGraphFusion/Fold/Kind/gatedProjection``.
    case gemmFloat16WeightsGated = "gemm_f16w_f32a_gated"
    case gemmFloat16WeightsNarrowGated = "gemm_f16w_f32a_narrow_gated"
    case gemmFloat16WeightsExactGated = "gemm_f16w_f32a_exact_gated"
    case gemmFloat16ActivationGated = "gemm_f16w_f16a_gated"
    case gemmFloat16ActivationNarrowGated = "gemm_f16w_f16a_narrow_gated"
    case gemmFloat16ActivationExactGated = "gemm_f16w_f16a_exact_gated"
    case gemmFloat32Gated = "gemm_f32_gated"
    case gemmFloat32NarrowGated = "gemm_f32_narrow_gated"

    case gemvQ4_0 = "gemv_q4_0"
    case gemvQ4_1 = "gemv_q4_1"
    case gemvQ5_0 = "gemv_q5_0"
    case gemvQ5_1 = "gemv_q5_1"
    case gemvQ8_0 = "gemv_q8_0"
    case gemvQ4_K = "gemv_q4_K"
    case gemvQ5_K = "gemv_q5_K"
    case gemvQ6_K = "gemv_q6_K"
    case gemvMLX4 = "gemv_mlx4"
    case gemvMLX8 = "gemv_mlx8"

    /// The four-bit MLX GEMV at one row a simdgroup — the control for the four
    /// rows ``rowsPerSimdgroup`` gives it. See
    /// ``mlxFourBitRowsPerSimdgroup``.
    case gemvMLX4OneRow = "gemv_mlx4_r1"

    // And all twelve again, normalising the activation as they read it, for a
    // projection that absorbed the `rms_norm` standing in front of it. See
    // ``MetalGraphFusion/Fold/Kind/normalisedProjection``.
    //
    // **Twelve kernels rather than one shared normalisation, and the difference
    // is 60 barriers.** A single launch that normalised once and stored the row
    // for its siblings to read was priced at 361 launches in 301 groups against
    // this form's 361 in 241: a value one launch writes and two others read is
    // still a read-against-write, so the group that held `rms_norm` alone would
    // simply hold the query projection alone. See ``MetalFoldPricingTests``.
    case gemvQ4_0Normalising = "gemv_q4_0_norm"
    case gemvQ4_1Normalising = "gemv_q4_1_norm"
    case gemvQ5_0Normalising = "gemv_q5_0_norm"
    case gemvQ5_1Normalising = "gemv_q5_1_norm"
    case gemvQ8_0Normalising = "gemv_q8_0_norm"
    case gemvQ4_KNormalising = "gemv_q4_K_norm"
    case gemvQ5_KNormalising = "gemv_q5_K_norm"
    case gemvQ6_KNormalising = "gemv_q6_K_norm"
    case gemvMLX4Normalising = "gemv_mlx4_norm"
    case gemvMLX4OneRowNormalising = "gemv_mlx4_r1_norm"
    case gemvMLX8Normalising = "gemv_mlx8_norm"
    case gemvFloat16Normalising = "gemv_f16_norm"
    case gemvFloat32Normalising = "gemv_f32_norm"

    // And seven of those twelve a third time, applying the normalisation once
    // per threadgroup into threadgroup memory instead of once per simdgroup at
    // the point of use. Seven and not twelve: see
    // ``MetalKernel/stagedNormalising``.
    case gemvQ4_0Staged = "gemv_q4_0_norm_staged"
    case gemvQ4_1Staged = "gemv_q4_1_norm_staged"
    case gemvQ5_0Staged = "gemv_q5_0_norm_staged"
    case gemvQ5_1Staged = "gemv_q5_1_norm_staged"
    case gemvQ4_KStaged = "gemv_q4_K_norm_staged"
    case gemvQ5_KStaged = "gemv_q5_K_norm_staged"
    case gemvQ6_KStaged = "gemv_q6_K_norm_staged"

    case dequantiseQ4_0 = "dequantise_q4_0"
    case dequantiseQ4_1 = "dequantise_q4_1"
    case dequantiseQ5_0 = "dequantise_q5_0"
    case dequantiseQ5_1 = "dequantise_q5_1"
    case dequantiseQ8_0 = "dequantise_q8_0"
    case dequantiseQ4_K = "dequantise_q4_K"
    case dequantiseQ5_K = "dequantise_q5_K"
    case dequantiseQ6_K = "dequantise_q6_K"
    case dequantiseMLX4 = "dequantise_mlx4"
    case dequantiseMLX8 = "dequantise_mlx8"

    // The same decoders writing fp16, for a compiled prefill region's resident
    // weights. Half the bytes of the fp32 family and the element type
    // ``gemmFloat16Weights`` reads, so unpacking and consuming agree.
    case dequantiseHalfQ4_0 = "dequantise_half_q4_0"
    case dequantiseHalfQ4_1 = "dequantise_half_q4_1"
    case dequantiseHalfQ5_0 = "dequantise_half_q5_0"
    case dequantiseHalfQ5_1 = "dequantise_half_q5_1"
    case dequantiseHalfQ8_0 = "dequantise_half_q8_0"
    case dequantiseHalfQ4_K = "dequantise_half_q4_K"
    case dequantiseHalfQ5_K = "dequantise_half_q5_K"
    case dequantiseHalfQ6_K = "dequantise_half_q6_K"
    case dequantiseHalfMLX4 = "dequantise_half_mlx4"
    case dequantiseHalfMLX8 = "dequantise_half_mlx8"

    // The kernels a compiled region needs beyond its matrix multiplies. They are
    // absent from ``BackendCapabilities/supportedKinds`` deliberately: driven one
    // at a time they would each cost a 145-193 µs round trip to save arithmetic
    // that was never the bottleneck, and they earn their place only inside a
    // shared command buffer. See `Fused.metal`.
    case rmsNorm = "rms_norm"
    /// A residual add and the normalisation that reads it, in one launch. See
    /// ``MetalGraphFusion/Fold/Kind/residualNorm``.
    case rmsNormResidual = "rms_norm_residual"
    // The same two storing the normalised row as `half`, for a value
    // ``MetalNarrowing`` found nothing but a tiled GEMM reads. Byte-identical:
    // the GEMM's staging rounded that fp32 product to `half` before multiplying
    // it, and this rounds the same product with the same conversion one step
    // earlier.
    case rmsNormHalf = "rms_norm_half"
    case rmsNormResidualHalf = "rms_norm_residual_half"
    case rope = "rope_apply"
    case elementwise = "elementwise"
    case appendCacheFloat16 = "kv_append_f16"
    case appendCacheFloat32 = "kv_append_f32"
    /// The run-layout four-bit GEMV experiment. Compiled and raced by
    /// `MetalGEMVRunsTests`; wired into no region until the race says so.
    case gemvMLX4Runs = "gemv_mlx4_runs"
    /// The qmv-arithmetic experiment on the shipping mapping, raced beside it.
    case gemvMLX4QDot = "gemv_mlx4_qdot"
    case attentionFloat16 = "attention_split_f16"
    case attentionFloat32 = "attention_split_f32"
    // The same reduction with its accumulator in registers and four positions
    // scored per pass, specialised on the head dimension the way the flash
    // pair is. The unspecialised pair above stays as the fallback for a shape
    // the specialisation declines — and as the oracle the A/B runs against.
    case attentionSplitFloat16 = "attention_split2_f16"
    case attentionSplitFloat32 = "attention_split2_f32"
    case attentionCombine = "attention_combine"

    // The same contraction on the matrix units, for a chunk of positions rather
    // than one. A different kernel and not a wider dispatch of the two above:
    // those put a simdgroup on one cached position, which leaves
    // `simdgroup_matrix` idle. See `Flash.metal`.
    case attentionFlashFloat16 = "attention_flash_f16"
    case attentionFlashFloat32 = "attention_flash_f32"

    // The two kernels that let a decode step's output feed the next one without
    // the host between them. Absent from the graph IR on purpose: they are not
    // operations a lowering emits but the device-side form of what
    // ``CompiledDecoder`` used to do around a submission. See `Sampling.metal`.
    case argmax = "argmax_f32"
    case gatherQ4_0 = "gather_q4_0"
    case gatherQ4_1 = "gather_q4_1"
    case gatherQ5_0 = "gather_q5_0"
    case gatherQ5_1 = "gather_q5_1"
    case gatherQ8_0 = "gather_q8_0"
    case gatherQ4_K = "gather_q4_K"
    case gatherQ5_K = "gather_q5_K"
    case gatherQ6_K = "gather_q6_K"
    /// The two that bind the sibling planes as well, at 4 and 5 — the same
    /// indices the MLX GEMVs use, so one convention covers both.
    case gatherMLX4 = "gather_mlx4"
    case gatherMLX8 = "gather_mlx8"
    case gatherFloat32 = "gather_f32"
    case gatherFloat16 = "gather_f16"

    /// Threads one threadgroup of this kernel runs with.
    ///
    /// Three geometries, and the numbers are load-bearing rather than tuning
    /// knobs. Every GEMV puts one simdgroup on one output row and eight rows in
    /// a threadgroup, so 256 is `8 * 32` and changing it silently changes which
    /// row a lane reduces. The tiled GEMMs run 128 threads as four simdgroups in
    /// a 2x2 arrangement over a 64x64 tile, and the flash attention kernel runs
    /// 128 as four simdgroups of eight query rows each. The dequantise kernels
    /// are flat and 256 is simply a good occupancy. The fused kernels are 256
    /// for the first reason again: `rms_norm` and the two split attention
    /// kernels carve threadgroup memory by simdgroup and assume eight of them.
    var threadsPerThreadgroup: Int {
        switch self {
        case .gemmFloat16, .gemmFloat32, .gemmFloat16Weights,
            .gemmFloat16Narrow, .gemmFloat32Narrow, .gemmFloat16WeightsNarrow,
            .gemmFloat16WeightsExact,
            .gemmFloat16Activation, .gemmFloat16ActivationNarrow,
            .gemmFloat16ActivationExact,
            .gemmFloat16WeightsGated, .gemmFloat16WeightsNarrowGated,
            .gemmFloat16WeightsExactGated,
            .gemmFloat16ActivationGated, .gemmFloat16ActivationNarrowGated,
            .gemmFloat16ActivationExactGated,
            .gemmFloat32Gated, .gemmFloat32NarrowGated: 128
        case .attentionFlashFloat16, .attentionFlashFloat32:
            FlashAttentionLayout.simdgroups * 32
        default: 256
        }
    }

    /// Whether this kernel's pipeline depends on the head dimension.
    ///
    /// The flash pair and the registered split pair. Their accumulators are
    /// register arrays, which need compile-time trip counts, which is the head
    /// — so they are the kernels a *model* rather than the library decides the
    /// code of. ``MetalContext`` therefore skips them at probe time; a pipeline
    /// built with the constant undefined is refused outright. See
    /// ``FlashPipelineCache``.
    var specialisesOnHeadDimension: Bool {
        self == .attentionFlashFloat16 || self == .attentionFlashFloat32
            || self == .attentionSplitFloat16 || self == .attentionSplitFloat32
    }

    /// The function-constant index this kernel reads its head dimension at.
    ///
    /// Two indices because a function constant's index is one namespace per
    /// *library*: `Flash.metal` holds 0, so `Attention.metal` declares its
    /// `SPLIT_HEAD` at 1.
    var headDimensionConstantIndex: Int {
        self == .attentionSplitFloat16 || self == .attentionSplitFloat32 ? 1 : 0
    }

    /// Buffer indices a GEMV dispatch must bind something at even when it has
    /// nothing to put there.
    ///
    /// **Index 6 is the residual, and every GEMV kernel declares it whether or
    /// not the step folding a residual add exists.** A compute encoder tolerates
    /// an index no dispatch names — the slot simply keeps whatever the step
    /// before left in it — so a missing binding here changes no result and is
    /// invisible in every test that checks one. What it does do is fail Metal's
    /// validation layer, which means the layer cannot be left on; and validation
    /// is the only automatic check that a kernel's arguments and its dispatch
    /// still agree, on a project whose correctness claim is byte-exactness.
    ///
    /// So the placeholder is bound, and this is the list the dispatch iterates
    /// rather than a literal at the call site — because the failure mode is a
    /// kernel gaining an argument that the call site is never updated for, and a
    /// list is something a test can compare against what the kernels declare.
    static let gemvPlaceholderBufferIndices = [6]

    /// Output rows one threadgroup covers, for the GEMV geometry.
    ///
    /// Eight — one per simdgroup — for every packing whose scale lives inside
    /// the block *and for MLX at eight bits*, and **thirty-two for the MLX
    /// four-bit pair**, which gives a simdgroup four rows apiece. See
    /// `MLX4_ROWS_PER_SIMDGROUP` in `Quantised.metal` for why four is 1.65x at
    /// four bits and a loss at eight.
    ///
    /// A property rather than a constant because the two dispatch sites — the
    /// standalone GEMV and the compiled region's projection step — must both ask
    /// the kernel rather than assume, and a kernel whose grid disagrees with its
    /// geometry writes some rows twice and others not at all.
    ///
    /// - Complexity: O(1).
    var rowsPerThreadgroup: Int {
        Self.rowsPerThreadgroup * rowsPerSimdgroup
    }

    /// Output rows one simdgroup covers.
    ///
    /// Must agree with `MLX4_ROWS_PER_SIMDGROUP` and `MLX8_ROWS_PER_SIMDGROUP`
    /// in `Quantised.metal`; ``MetalQuantisedGEMVTests`` is what says so on the
    /// device, by checking every row of a matrix whose height is not a multiple
    /// of either geometry.
    ///
    /// - Complexity: O(1).
    var rowsPerSimdgroup: Int {
        switch self {
        case .gemvMLX4, .gemvMLX4Normalising: 4
        default: 1
        }
    }

    /// Rows the MLX four-bit GEMV gives one simdgroup: four, or one for the
    /// control.
    ///
    /// **Four rows was chosen in isolation and the engine was never asked.** The
    /// sweep that adopted it raced shapes of 4864, 49152 and 151936 rows, where
    /// dividing the threadgroup count by four still leaves 152, 1536 and 4748. A
    /// decode step's projections are 896 rows and 128, which four rows turns into
    /// 28 threadgroups and 4, on a part with eight cores; and this project has
    /// already had one kernel that measured 0.64–0.94 in isolation and 1.018
    /// inside the region.
    ///
    /// Setting this to `false` compiles every MLX four-bit projection at one row
    /// a simdgroup instead, so ``MetalCompiledGraph/race(_:passes:warm:)`` can
    /// submit both regions alternately. A `Mutex` and not a build flag for that
    /// reason: two consecutive windows of this machine differ by more than the
    /// effect.
    static let mlxFourBitRowsPerSimdgroup = Mutex(4)

    /// Simdgroups one GEMV threadgroup holds.
    static let rowsPerThreadgroup = 8

    /// The square tile edge the GEMMs cover, in output elements.
    static let tileEdge = 64
}

/// Which pair of operand types a tiled GEMM multiplies, and at which staging
/// width.
///
/// **The staging width is a kernel and not a branch**, which is the whole reason
/// this type exists. `Tiled.metal` stages a tile either four elements at a time
/// or one, and compiling both into one body costs every dispatch the register
/// budget of the wider — measured at 10 ms of a 148 ms prefill, because the
/// allocator drops `maxTotalThreadsPerThreadgroup` from 704 to 640. So the
/// choice is taken here, on the host, where the two facts it needs are already
/// known and cost nothing to check.
enum TiledGEMM: Sendable {
    /// fp16 activations against fp16 weights.
    case float16
    /// fp32 throughout.
    case float32
    /// fp16 weights against fp32 activations — what a compiled prefill region
    /// runs for a value it keeps wide.
    case float16Weights
    /// fp16 weights against an activation ``MetalNarrowing`` already narrowed.
    /// The same arithmetic as ``float16Weights``, staged without a conversion.
    case float16Activation

    /// Bytes the weight side's vector load must start on.
    private var weightVectorBytes: Int {
        switch self {
        case .float32: 16  // float4
        case .float16, .float16Weights, .float16Activation: 8  // half4
        }
    }

    /// The unchecked twin, and how deep a pass down the reduction it takes.
    ///
    /// Only the families a compiled region runs have one. The per-operation
    /// path's two dispatch a single GEMM per call at whatever shape the caller
    /// brought, so a third pipeline each would be two more translations every
    /// process loading this backend pays for and almost nothing would reach.
    private var exact: (kernel: MetalKernel, reductionBlock: Int)? {
        switch self {
        case .float16Weights: (.gemmFloat16WeightsExact, 32)
        case .float16Activation: (.gemmFloat16ActivationExact, 32)
        case .float16, .float32: nil
        }
    }

    /// The gated twin of each of this family's staging widths, and the
    /// unchecked one where it has one.
    ///
    /// **Every family a compiled region can reach has one**, which is not
    /// tidiness: ``MetalGraphFusion`` plans the fold from the graph, and a
    /// family that answered `nil` here would be handed an *ungated* kernel and
    /// would drop the gate entirely — a fluent wrong answer rather than a
    /// failure. ``float16`` is the per-operation path's own kernel and no region
    /// dispatches it; ``MetalGraphBuilder`` refuses rather than guessing if that
    /// ever changes.
    ///
    /// - Complexity: O(1).
    private var gated: (wide: MetalKernel, narrow: MetalKernel, exact: MetalKernel?)? {
        switch self {
        case .float16Weights:
            (.gemmFloat16WeightsGated, .gemmFloat16WeightsNarrowGated,
                .gemmFloat16WeightsExactGated)
        case .float16Activation:
            (.gemmFloat16ActivationGated, .gemmFloat16ActivationNarrowGated,
                .gemmFloat16ActivationExactGated)
        case .float32: (.gemmFloat32Gated, .gemmFloat32NarrowGated, nil)
        case .float16: nil
        }
    }

    /// Whether a gated epilogue exists for this family at all.
    ///
    /// - Complexity: O(1).
    var hasGatedTwin: Bool { gated != nil }

    /// The kernel for a projection of `rows` positions by `columns` output
    /// features and inner extent `inner`, whose weights begin `weightOffset`
    /// bytes into their buffer.
    ///
    /// **The staging width.** A vector load needs a run of four elements
    /// beginning on a boundary, and both halves of that are decided here. The
    /// inner extent must be a multiple of four, so that every row of both
    /// operands starts where the one before ended without straddling; and a
    /// weight tensor wrapped in place at an arbitrary offset must itself begin on
    /// a boundary for its element type. The activation side needs no offset test
    /// — it is always a whole buffer, and an `MTLBuffer`'s contents are
    /// page-aligned. Anything that fails either test takes the one-at-a-time
    /// twin, which is correct at every shape and slower.
    ///
    /// **And whether the tiles have an edge at all.** The unchecked twin reads
    /// every address its staging loop forms, so this is the one place that
    /// promises it will form none the operands do not have: both extents a whole
    /// number of tiles, and the reduction a whole number of k-blocks. All three
    /// are needed and none implies another — a 512x576 projection over a
    /// reduction of 570 would stage four elements past the end of a row on its
    /// last k-block, and past the end of the *buffer* on its last row.
    ///
    /// - Parameter gating: whether the epilogue scales the accumulator by an
    ///   activation of buffer 5. A kernel property rather than a flag, because a
    ///   kernel that declares an argument no dispatch binds fails Metal's
    ///   validation layer — the only automatic check that this module's kernels
    ///   and its call sites still agree.
    /// - Complexity: O(1).
    func kernel(
        inner: Int, weightOffset: Int, rows: Int, columns: Int, gating: Bool = false
    ) -> MetalKernel {
        let wide = inner % 4 == 0 && weightOffset % weightVectorBytes == 0
        let unchecked =
            wide && rows % MetalKernel.tileEdge == 0 && columns % MetalKernel.tileEdge == 0
        if gating, let gated {
            if unchecked, let exact, let uncheckedGate = gated.exact,
                inner % exact.reductionBlock == 0
            {
                return uncheckedGate
            }
            return wide ? gated.wide : gated.narrow
        }
        if unchecked, let exact, inner % exact.reductionBlock == 0 { return exact.kernel }
        switch self {
        case .float16: return wide ? .gemmFloat16 : .gemmFloat16Narrow
        case .float32: return wide ? .gemmFloat32 : .gemmFloat32Narrow
        case .float16Weights: return wide ? .gemmFloat16Weights : .gemmFloat16WeightsNarrow
        case .float16Activation:
            return wide ? .gemmFloat16Activation : .gemmFloat16ActivationNarrow
        }
    }

    /// Whether this family reads an activation that is already `half`.
    ///
    /// - Complexity: O(1).
    var readsHalfActivation: Bool { self == .float16 || self == .float16Activation }
}
