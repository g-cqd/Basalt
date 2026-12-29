// Every struct here must match its C twin in the shader headers field for field; the tests that dispatch each kernel are what say so.

import BasaltCore

/// unitsPerRow is computed on the host so one dispatch skeleton serves every packing.
struct GEMVParams: Sendable {
    var columns: UInt32
    var rowCount: UInt32
    var rowStride: UInt32
    var weightOffset: UInt32
    var unitsPerRow: UInt32
    var groupSize: UInt32
    var groupsPerRow: UInt32

    /// Appended, never inserted — Dense.metal and Quantised.metal both declare this layout; zero doesn't mean buffer 6 may be left unbound, which fails Metal's validation layer.
    var hasResidual: UInt32 = 0

    var hasGain: UInt32 = 0

    /// Never defaulted where used: 1e-5 and 1e-6 give visibly different logits.
    var epsilon: Float = 0

    /// SwiGLU/GeGLU twins only: bytes from buffer 8's start to the up projection's weight element 0.
    var upWeightOffset: UInt32 = 0

    /// Gated-FFN GEMV twins only: `0 = silu`, `1 = geluTanh`, `2 = gelu`.
    var gateActivation: UInt32 = 0
}

/// Parameters for `SkinnyGEMV.metal` (`gemv_multi_*`, `M = 1..8` single weight-read per batch).
struct SkinnyGEMVParams: Sendable {
    var columns: UInt32
    var rowCount: UInt32
    var rowStride: UInt32
    var weightOffset: UInt32
    var batch: UInt32
}

struct DequantiseParams: Sendable {
    var unitCount: UInt32
    var weightOffset: UInt32
    var groupSize: UInt32
    var groupsPerRow: UInt32
}

struct GEMMParams: Sendable {
    var rows: UInt32
    var columns: UInt32
    var inner: UInt32
    /// Rows below this are the chunk's positions; the rest of `rows` is tile padding, which the packed GEMM stores as zeros
    /// without multiplying. Equal to `rows` when nothing is padded.
    var liveRows: UInt32
}

struct NormParams: Sendable {
    var rowLength: UInt32
    var rowCount: UInt32
    var hasGain: UInt32
    var epsilon: Float
}

struct RopeParams: Sendable {
    var headDimension: UInt32
    var headCount: UInt32
    var tokenCount: UInt32
    var interleaved: UInt32

    var tableOffset: UInt32 = 0
}

struct ArgmaxParams: Sendable {
    var count: UInt32
    var slot: UInt32
    var forbiddenCount: UInt32
}

struct GatherParams: Sendable {
    var unitCount: UInt32
    var weightOffset: UInt32
    var rowStride: UInt32
    var slot: UInt32
    var scale: Float
    var scaleOffset: UInt32 = 0
    var biasOffset: UInt32 = 0
    var groupsPerRow: UInt32 = 0
    var groupSize: UInt32 = 0
}

/// mode indexes the kernel's switch; the mapping lives in MetalGraphProgram where both ends are read at once.
struct ElementwiseParams: Sendable {
    var count: UInt32
    var mode: UInt32

    var rowLength: UInt32

    enum Mode: UInt32, Sendable {
        case add = 0
        case multiply = 1
        case subtract = 2
        case silu = 3
        case gelu = 4
        case identity = 5
        case siluGated = 6
        case geluGated = 7
        case sigmoid = 8
        case sigmoidGated = 9
        case geluTanh = 10
        case geluTanhGated = 11
        case multiplyPerRowScalar = 12
    }
}

/// slot is patched per token.
struct CacheParams: Sendable {
    var headCount: UInt32
    var headDimension: UInt32
    var capacity: UInt32
    var slot: UInt32
    var layer: UInt32
    var tokenCount: UInt32

    /// Zero doesn't mean buffers 5 and 6 may be left unbound — same validation rule as GEMVParams.hasResidual.
    var hasRope: UInt32 = 0

    /// Interleaved `(i, i+1)` rather than halved `(i, i + headDimension/2)`.
    var interleaved: UInt32 = 0

    var tableOffset: UInt32 = 0

    /// Total layers in the bound cache (patched per submission; read by KIVI sub-arena offsets).
    var layerCount: UInt32 = 0

    /// Stride per cached position in elements (0 means `headDimension`; patched from cache.shape.headDimension).
    var cacheHeadStride: UInt32 = 0

    /// Cumulative slot offset `sum_{j < layer} cap[j]` for per-layer SWA rings (0 for layer 0 or uniform legacy).
    var layerSlotOffset: UInt32 = 0
}

/// length, start, capacity and layerCount are patched per token; the rest is fixed when the region is compiled.
struct AttentionParams: Sendable {
    var headCount: UInt32
    var keyValueHeadCount: UInt32
    var headDimension: UInt32
    var length: UInt32
    var tokenCount: UInt32
    var capacity: UInt32
    var start: UInt32
    var layer: UInt32
    var scale: Float
    var layerCount: UInt32 = 0
    var splitCount: UInt32 = 1
    var bidirectional: UInt32 = 0
    var slidingWindow: UInt32 = 0
    var cacheHeadStride: UInt32 = 0
    var layerSlotOffset: UInt32 = 0
}

/// Parameters for single-dispatch fused decode attention (`attention_fused_decode_{f16,f32}`).
/// Must match `FusedDecodeAttentionParams` in `AttentionParams.h` field for field.
struct FusedDecodeAttentionParams: Sendable {
    var headCount: UInt32
    var keyValueHeadCount: UInt32
    var headDimension: UInt32
    var length: UInt32 = 0
    var capacity: UInt32 = 0
    var start: UInt32 = 0
    var appendSlot: UInt32 = 0
    var layer: UInt32
    var scale: Float
    var slidingWindow: UInt32 = 0
    var cacheHeadStride: UInt32 = 0
    var hasQueryRope: UInt32 = 0
    var hasKeyRope: UInt32 = 0
    var interleaved: UInt32 = 0
    var queryTableOffset: UInt32 = 0
    var keyTableOffset: UInt32 = 0
    var splitCount: UInt32 = 1
    var layerSlotOffset: UInt32 = 0
}

/// The hybrid kernels' parameters, each the C twin of a struct in `Hybrid.metal`, field for field.
struct ConvolutionParams: Sendable {
    var channels: UInt32
    var tokens: UInt32
    /// Taps, the newest input included.
    var width: UInt32
    /// Floats into the history plane at which this block's history starts.
    var stateOffset: UInt32
    /// The token after which the history is also written to the save buffer; `none` for no token.
    var saveAfter: UInt32 = ConvolutionParams.none

    static let none = UInt32.max
}

struct L2NormParams: Sendable {
    var headDimension: UInt32
    /// Query heads then key heads.
    var headCount: UInt32
    /// The first this many heads are queries.
    var keyHeadCount: UInt32
    var tokens: UInt32
    var inputStride: UInt32
    var outputStride: UInt32
    var epsilon: Float
    var queryScale: Float
}

struct DeltaParams: Sendable {
    var keyHeadCount: UInt32
    var valueHeadCount: UInt32
    var keyHeadDimension: UInt32
    var valueHeadDimension: UInt32
    var tokens: UInt32
    /// Value head `h` reads key head `h / ratio` rather than `h % keyHeads`.
    var grouped: UInt32
    /// Floats into the delta plane at which this block's matrices start.
    var stateOffset: UInt32
    /// Floats between one token's row and the next in the convolution output.
    var valueStride: UInt32
    /// The token after which the matrices are also written to the save buffer; `ConvolutionParams.none` for no token.
    var saveAfter: UInt32 = ConvolutionParams.none
}

extension DeltaParams {
    /// Rows of a head's matrix one threadgroup covers: eight simdgroups of `DELTA_SIMDGROUP_ROWS` in `Hybrid.metal`.
    static let rowsPerThreadgroup = 8
    /// Rows of a head's matrix one threadgroup covers in `delta_rule_chunked` (`HybridChunked.metal`, 4 × 8).
    static let chunkedRowsPerThreadgroup = 32

    /// The parameters of block `slot` over `tokens` positions, in a delta plane that holds one block's matrices after another.
    init(geometry: LinearAttentionGeometry, slot: Int, tokens: Int, saveAfter: UInt32 = ConvolutionParams.none) {
        self.init(
            keyHeadCount: UInt32(geometry.keyHeadCount),
            valueHeadCount: UInt32(geometry.valueHeadCount),
            keyHeadDimension: UInt32(geometry.keyHeadDimension),
            valueHeadDimension: UInt32(geometry.valueHeadDimension), tokens: UInt32(tokens),
            grouped: geometry.valueHeadOrder == .grouped ? 1 : 0,
            stateOffset: UInt32(slot * geometry.deltaStateCount),
            valueStride: UInt32(geometry.convolutionChannels), saveAfter: saveAfter)
    }
}

struct SplitParams: Sendable {
    var headDimension: UInt32
    var headCount: UInt32
    var tokens: UInt32
    /// 0 ..< strideParts (0 for queries, 1 for gate in standard 2-way split).
    var part: UInt32
    var strideParts: UInt32 = 2
}

struct PartialRopeParams: Sendable {
    var headDimension: UInt32
    var rotaryDimension: UInt32
    var headCount: UInt32
    var tokenCount: UInt32
    var tableOffset: UInt32 = 0
}

/// Parameters for `GatherMM.metal` (`moe_route_topk`, `moe_combine`, `gather_mm_*`).
struct MoERouterParams: Sendable {
    var expertCount: UInt32
    var topK: UInt32
    var tokens: UInt32
    var hasScale: UInt32
}

struct MoECombineParams: Sendable {
    var hidden: UInt32
    var topK: UInt32
    var tokens: UInt32
}

struct GatherMMParams: Sendable {
    var tokens: UInt32
    var topK: UInt32
    var outRows: UInt32
    var innerCols: UInt32
    var expertStride: UInt64
    var rowStride: UInt64
    var inputStride: UInt32
    var weightOffset: UInt32 = 0
    var routeStride: UInt32
}
