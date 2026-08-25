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
    /// ``MetalGraphFusion/Action/residualNorm``.
    case rmsNormResidual = "rms_norm_residual"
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
            .gemmFloat16WeightsExact: 128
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
    /// runs.
    case float16Weights

    /// Bytes the weight side's vector load must start on.
    private var weightVectorBytes: Int {
        switch self {
        case .float32: 16  // float4
        case .float16, .float16Weights: 8  // half4
        }
    }

    /// The unchecked twin, and how deep a pass down the reduction it takes.
    ///
    /// Only the family a compiled region runs has one. The per-operation path's
    /// two dispatch a single GEMM per call at whatever shape the caller brought,
    /// so a third pipeline each would be two more translations every process
    /// loading this backend pays for and almost nothing would reach.
    private var exact: (kernel: MetalKernel, reductionBlock: Int)? {
        switch self {
        case .float16Weights: (.gemmFloat16WeightsExact, 32)
        case .float16, .float32: nil
        }
    }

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
    /// - Complexity: O(1).
    func kernel(inner: Int, weightOffset: Int, rows: Int, columns: Int) -> MetalKernel {
        let wide = inner % 4 == 0 && weightOffset % weightVectorBytes == 0
        if wide, let exact, rows % MetalKernel.tileEdge == 0,
            columns % MetalKernel.tileEdge == 0, inner % exact.reductionBlock == 0
        {
            return exact.kernel
        }
        switch self {
        case .float16: return wide ? .gemmFloat16 : .gemmFloat16Narrow
        case .float32: return wide ? .gemmFloat32 : .gemmFloat32Narrow
        case .float16Weights: return wide ? .gemmFloat16Weights : .gemmFloat16WeightsNarrow
        }
    }
}

/// How one quantisation scheme is decoded on the GPU.
///
/// The mapping is a type rather than two switches because the GEMV kernel, the
/// dequantise kernel and the unit count must agree: `Q6_K`'s unit is one
/// interleave position and `Q4_K`'s is a 64-weight sub-block pair, and a kernel
/// dispatched with the other's unit count would read the right bytes into the
/// wrong outputs — the failure that looks like a working model with a subtly
/// wrong vocabulary.
struct MetalPacking: Sendable {
    let gemv: MetalKernel
    let dequantise: MetalKernel

    /// The same decoder writing fp16, for a compiled prefill region's resident
    /// weights. Named beside the fp32 one so a packing cannot ship one without
    /// the other.
    let dequantiseHalf: MetalKernel

    /// The same decoder reading the one row a token identifier names, or `nil`
    /// for a packing whose scale and bias arrive in sibling tensors.
    ///
    /// **`nil` is a refusal with a reason and not an omission.** A sibling plane
    /// is indexed by group rather than by byte, so a gather from an MLX table
    /// needs two more offsets computed on the device from a token the host has
    /// not seen — which is a second kernel family, not a parameter. A chained
    /// decode declines such a checkpoint by name and it runs exactly as it did.
    let gather: MetalKernel?

    /// Weights one unit of work decodes.
    let weightsPerUnit: Int

    /// Whether the scale and bias arrive in sibling tensors rather than in the
    /// block, which decides how many buffers the kernel is bound.
    let hasSiblingPlanes: Bool

    /// Units needed to cover `elements` weights.
    ///
    /// - Complexity: O(1).
    func unitCount(forElements elements: Int) -> Int { elements / weightsPerUnit }

    /// The packing for `scheme`, or `nil` when no kernel here reads it.
    ///
    /// **Every `weightsPerUnit` here is the number of weights four packed bytes
    /// decode to**, and that is the whole reason the numbers look arbitrary.
    /// Sizing the unit at four bytes is what makes lane `l` read the bytes
    /// immediately after lane `l-1`: one warp-wide access becomes one contiguous
    /// 128-byte run instead of thirty-two scattered ones. The first version of
    /// this file used a whole block per unit — the obvious decomposition, and
    /// correct — and ran Q4_K decode at 10 GB/s against a 55 GB/s roof.
    ///
    /// `nil` is not a failure: ``BackendCapabilities/supportedQuantisations``
    /// reports exactly the schemes this returns a value for, so the dispatcher
    /// routes an unreadable packing to a backend that can unpack it first.
    ///
    /// - Complexity: O(1).
    static func of(_ scheme: QuantisationScheme) -> MetalPacking? {
        switch scheme {
        // Four nibble bytes: four low nibbles and the four high nibbles that are
        // sixteen output positions further on.
        case .q4_0:
            MetalPacking(gemv: .gemvQ4_0, dequantise: .dequantiseQ4_0,
                dequantiseHalf: .dequantiseHalfQ4_0, gather: .gatherQ4_0, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q4_1:
            MetalPacking(gemv: .gemvQ4_1, dequantise: .dequantiseQ4_1,
                dequantiseHalf: .dequantiseHalfQ4_1, gather: .gatherQ4_1, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q5_0:
            MetalPacking(gemv: .gemvQ5_0, dequantise: .dequantiseQ5_0,
                dequantiseHalf: .dequantiseHalfQ5_0, gather: .gatherQ5_0, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q5_1:
            MetalPacking(gemv: .gemvQ5_1, dequantise: .dequantiseQ5_1,
                dequantiseHalf: .dequantiseHalfQ5_1, gather: .gatherQ5_1, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        // One byte per weight, so four bytes are four weights.
        case .q8_0:
            MetalPacking(gemv: .gemvQ8_0, dequantise: .dequantiseQ8_0,
                dequantiseHalf: .dequantiseHalfQ8_0, gather: .gatherQ8_0, weightsPerUnit: 4,
                hasSiblingPlanes: false)
        // Four of the 128 nibble bytes, so one simdgroup covers a whole
        // super-block's nibble plane in a single contiguous read.
        case .q4_K:
            MetalPacking(gemv: .gemvQ4_K, dequantise: .dequantiseQ4_K,
                dequantiseHalf: .dequantiseHalfQ4_K, gather: .gatherQ4_K, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q5_K:
            MetalPacking(gemv: .gemvQ5_K, dequantise: .dequantiseQ5_K,
                dequantiseHalf: .dequantiseHalfQ5_K, gather: .gatherQ5_K, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        // One interleave position: four outputs at strides of 32 inside a
        // 128-weight half-block. The only decoder whose outputs are not a
        // contiguous run, which is why it alone emits scalars.
        case .q6_K:
            MetalPacking(gemv: .gemvQ6_K, dequantise: .dequantiseQ6_K,
                dequantiseHalf: .dequantiseHalfQ6_K, gather: .gatherQ6_K, weightsPerUnit: 4,
                hasSiblingPlanes: false)
        case .mlxAffine(let bits, let groupSize):
            switch bits {
            // A group must divide into whole four-byte units, which every group
            // size MLX actually writes — 32, 64, 128 — does.
            case 4 where groupSize % 8 == 0:
                MetalPacking(gemv: .gemvMLX4, dequantise: .dequantiseMLX4,
                    dequantiseHalf: .dequantiseHalfMLX4, gather: nil, weightsPerUnit: 8,
                    hasSiblingPlanes: true)
            case 8 where groupSize % 4 == 0:
                MetalPacking(gemv: .gemvMLX8, dequantise: .dequantiseMLX8,
                    dequantiseHalf: .dequantiseHalfMLX8, gather: nil, weightsPerUnit: 4,
                    hasSiblingPlanes: true)
            default: nil
            }
        // Decoded on the CPU only, for now. `nil` here is the documented way to
        // say that: the dispatcher routes these to a backend that unpacks them
        // rather than failing, so the checkpoint runs. A lattice decoder is a
        // dependent load per group of weights — a scattered read into an 8 KiB
        // table, not the contiguous four-byte run the comment above is built
        // around — so the packing that makes the K-quant kernels fast does not
        // carry over and a GPU version is its own piece of work, with its own
        // measurement.
        case .q3_K, .iq2_S, .iq3_XXS, .iq3_S, .iq4_XS: nil
        case .none, .opaque: nil
        }
    }

    /// The schemes these kernels read directly.
    ///
    /// Spelled as a stored set rather than derived by filtering every possible
    /// scheme because ``QuantisationScheme/mlxAffine(bits:groupSize:)`` carries
    /// free integers and so has no finite case list.
    static let supported: Set<QuantisationScheme> = [
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_K, .q5_K, .q6_K,
        .mlxAffine(bits: 4, groupSize: 32),
        .mlxAffine(bits: 4, groupSize: 64),
        .mlxAffine(bits: 4, groupSize: 128),
        .mlxAffine(bits: 8, groupSize: 32),
        .mlxAffine(bits: 8, groupSize: 64),
        .mlxAffine(bits: 8, groupSize: 128),
        .none(.float16), .none(.float32),
    ]
}
