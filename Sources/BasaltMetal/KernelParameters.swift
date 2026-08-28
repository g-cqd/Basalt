// Every struct here must match its C twin in the shader headers field for field; the tests that dispatch each kernel are what say so.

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
}

/// length, start and capacity are patched per token; the rest is fixed when the region is compiled.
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
}
