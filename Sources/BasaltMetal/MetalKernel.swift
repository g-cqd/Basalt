import BasaltCore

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
    case gemvMLX8Normalising = "gemv_mlx8_norm"
    case gemvFloat16Normalising = "gemv_f16_norm"
    case gemvFloat32Normalising = "gemv_f32_norm"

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
    case attentionFloat16 = "attention_split_f16"
    case attentionFloat32 = "attention_split_f32"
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
    /// Only the flash pair. Their output accumulator is a register array, which
    /// needs a compile-time fragment count, which is the head — so they are the
    /// two kernels a *model* rather than the library decides the code of. See
    /// ``FlashPipelineCache``.
    var specialisesOnHeadDimension: Bool {
        self == .attentionFlashFloat16 || self == .attentionFlashFloat32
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

    /// The index a normalising GEMV takes its gain row at, which the twelve
    /// plain ones do not declare at all.
    static let gemvGainBufferIndex = 7

    /// The same list for this kernel, which for a normalising twin is one longer.
    ///
    /// A gain is bound whether or not the normalisation carries one, for the
    /// reason index 6 always is: the kernel declares it either way. Where there
    /// is none the binding points at the activation, which is why
    /// ``rms_gain(_:_:_:)`` may load from it unconditionally and select
    /// afterwards.
    ///
    /// - Complexity: O(1).
    var placeholderBufferIndices: [Int] {
        normalisesItsActivation
            ? Self.gemvPlaceholderBufferIndices + [Self.gemvGainBufferIndex]
            : Self.gemvPlaceholderBufferIndices
    }

    /// The twin of this GEMV that evaluates its operand's normalisation, or
    /// `nil` for every other kernel.
    ///
    /// **Stated as a mapping rather than derived from the name.** A
    /// normalisation folded into the wrong packing's kernel would decode the
    /// right bytes into the wrong outputs — fluent text, not a failure — so the
    /// pair is written down and ``MetalNormalisedGEMVTests`` checks both halves:
    /// that every plain GEMV has a twin, and that each twin agrees with
    /// `rms_norm` followed by *its own* plain form on the device, bit for bit.
    ///
    /// - Complexity: O(1).
    var normalising: MetalKernel? {
        switch self {
        case .gemvQ4_0: .gemvQ4_0Normalising
        case .gemvQ4_1: .gemvQ4_1Normalising
        case .gemvQ5_0: .gemvQ5_0Normalising
        case .gemvQ5_1: .gemvQ5_1Normalising
        case .gemvQ8_0: .gemvQ8_0Normalising
        case .gemvQ4_K: .gemvQ4_KNormalising
        case .gemvQ5_K: .gemvQ5_KNormalising
        case .gemvQ6_K: .gemvQ6_KNormalising
        case .gemvMLX4: .gemvMLX4Normalising
        case .gemvMLX8: .gemvMLX8Normalising
        case .gemvFloat16: .gemvFloat16Normalising
        case .gemvFloat32: .gemvFloat32Normalising
        default: nil
        }
    }

    /// Whether this kernel normalises the activation it reads, and so declares
    /// ``gemvGainBufferIndex``.
    ///
    /// - Complexity: O(*kernels*), at compile time only.
    var normalisesItsActivation: Bool {
        Self.normalisingKernels.contains(self)
    }

    /// Every twin ``normalising`` names, built once.
    private static let normalisingKernels: Set<MetalKernel> = Set(
        MetalKernel.allCases.compactMap(\.normalising))

    /// Output rows one threadgroup covers, for the GEMV geometry.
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
