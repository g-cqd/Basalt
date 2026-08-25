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
        case .gemmFloat16, .gemmFloat32, .gemmFloat16Weights: 128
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

    /// Output rows one threadgroup covers, for the GEMV geometry.
    static let rowsPerThreadgroup = 8

    /// The square tile edge the GEMMs cover, in output elements.
    static let tileEdge = 64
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
                dequantiseHalf: .dequantiseHalfQ4_0, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q4_1:
            MetalPacking(gemv: .gemvQ4_1, dequantise: .dequantiseQ4_1,
                dequantiseHalf: .dequantiseHalfQ4_1, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q5_0:
            MetalPacking(gemv: .gemvQ5_0, dequantise: .dequantiseQ5_0,
                dequantiseHalf: .dequantiseHalfQ5_0, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q5_1:
            MetalPacking(gemv: .gemvQ5_1, dequantise: .dequantiseQ5_1,
                dequantiseHalf: .dequantiseHalfQ5_1, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        // One byte per weight, so four bytes are four weights.
        case .q8_0:
            MetalPacking(gemv: .gemvQ8_0, dequantise: .dequantiseQ8_0,
                dequantiseHalf: .dequantiseHalfQ8_0, weightsPerUnit: 4,
                hasSiblingPlanes: false)
        // Four of the 128 nibble bytes, so one simdgroup covers a whole
        // super-block's nibble plane in a single contiguous read.
        case .q4_K:
            MetalPacking(gemv: .gemvQ4_K, dequantise: .dequantiseQ4_K,
                dequantiseHalf: .dequantiseHalfQ4_K, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        case .q5_K:
            MetalPacking(gemv: .gemvQ5_K, dequantise: .dequantiseQ5_K,
                dequantiseHalf: .dequantiseHalfQ5_K, weightsPerUnit: 8,
                hasSiblingPlanes: false)
        // One interleave position: four outputs at strides of 32 inside a
        // 128-weight half-block. The only decoder whose outputs are not a
        // contiguous run, which is why it alone emits scalars.
        case .q6_K:
            MetalPacking(gemv: .gemvQ6_K, dequantise: .dequantiseQ6_K,
                dequantiseHalf: .dequantiseHalfQ6_K, weightsPerUnit: 4,
                hasSiblingPlanes: false)
        case .mlxAffine(let bits, let groupSize):
            switch bits {
            // A group must divide into whole four-byte units, which every group
            // size MLX actually writes — 32, 64, 128 — does.
            case 4 where groupSize % 8 == 0:
                MetalPacking(gemv: .gemvMLX4, dequantise: .dequantiseMLX4,
                    dequantiseHalf: .dequantiseHalfMLX4, weightsPerUnit: 8,
                    hasSiblingPlanes: true)
            case 8 where groupSize % 4 == 0:
                MetalPacking(gemv: .gemvMLX8, dequantise: .dequantiseMLX8,
                    dequantiseHalf: .dequantiseHalfMLX8, weightsPerUnit: 4,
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

/// `GEMVParams` in the shaders, field for field.
///
/// Laid out by hand rather than shared through a bridging header because the
/// package compiles its shaders as SwiftPM resources; the fields are checked
/// against the shader by every GEMV test, which would fail on any disagreement.
///
/// `unitsPerRow` is computed here rather than in the shader so that one dispatch
/// skeleton serves every packing: the kernel loops to a number it is handed and
/// never needs to know that Q4_K's unit is eight weights and Q6_K's is four.
struct GEMVParams: Sendable {
    var columns: UInt32
    var rowCount: UInt32
    var rowStride: UInt32
    var weightOffset: UInt32
    var unitsPerRow: UInt32
    var groupSize: UInt32
    var groupsPerRow: UInt32

    /// Whether buffer 6 holds a row this projection adds to its product.
    ///
    /// Last in the struct rather than beside `rowCount` because `Dense.metal`
    /// and `Quantised.metal` both declare this layout and a field inserted in
    /// the middle silently reinterprets every one after it.
    var hasResidual: UInt32 = 0
}

/// `DequantiseParams` in the shaders.
struct DequantiseParams: Sendable {
    var unitCount: UInt32
    var weightOffset: UInt32
    var groupSize: UInt32
    var groupsPerRow: UInt32
}

/// `GEMMParams` in the shaders.
struct GEMMParams: Sendable {
    var rows: UInt32
    var columns: UInt32
    var inner: UInt32
}

/// `NormParams` in `Fused.metal`.
struct NormParams: Sendable {
    var rowLength: UInt32
    var rowCount: UInt32
    var hasGain: UInt32
    var epsilon: Float
}

/// `RopeParams` in `Fused.metal`.
struct RopeParams: Sendable {
    var headDimension: UInt32
    var headCount: UInt32
    var tokenCount: UInt32
    var interleaved: UInt32
}

/// `ElementwiseParams` in `Fused.metal`.
///
/// ``mode`` is an index into the kernel's `switch`, not a ``GraphOperation``:
/// the mapping lives in ``MetalGraphProgram`` where both ends can be read at
/// once, and a case added on one side without the other fails there rather than
/// producing the wrong non-linearity.
struct ElementwiseParams: Sendable {
    var count: UInt32
    var mode: UInt32

    /// Width of a right operand that is one row applied to every row of the
    /// left. Equal to ``count`` where nothing is broadcast, which is every node
    /// of a decode step.
    var rowLength: UInt32

    /// The pointwise operations one kernel covers.
    ///
    /// The two gated forms are not ``GraphOperation``s. They are what
    /// ``MetalGraphFusion`` turns an activation immediately followed by a
    /// multiply into, which is the shape every gated feed-forward has.
    enum Mode: UInt32, Sendable {
        case add = 0
        case multiply = 1
        case subtract = 2
        case silu = 3
        case gelu = 4
        case identity = 5
        case siluGated = 6
        case geluGated = 7
    }
}

/// `CacheParams` in `Fused.metal`.
struct CacheParams: Sendable {
    var headCount: UInt32
    var headDimension: UInt32
    var capacity: UInt32
    var slot: UInt32
    var layer: UInt32
    var tokenCount: UInt32
}

/// `AttentionParams` in `Fused.metal`.
struct AttentionParams: Sendable {
    var headCount: UInt32
    var keyValueHeadCount: UInt32
    var headDimension: UInt32
    var length: UInt32
    var tokenCount: UInt32
    var capacity: UInt32
    var start: UInt32
    var layer: UInt32
    var chunkCount: UInt32
    var scale: Float

    /// Threadgroups the cached positions are split across.
    ///
    /// **Eight, fixed, and the number is a measurement rather than a guess.** A
    /// decode step has one token, so one threadgroup per query head is nine of
    /// them for this model — on a GPU with tens of cores, and the reduction
    /// measured 8 GB/s against a 68 GB/s roof at that shape, which is latency,
    /// not bandwidth. Eight chunks makes it 72 threadgroups. It is fixed rather
    /// than chosen per token because the grid is resolved when the region is
    /// compiled, and an empty chunk costs one threadgroup that reads its
    /// parameters and returns.
    static let chunks = 8
}
