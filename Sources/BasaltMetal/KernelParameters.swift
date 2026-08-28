// The argument structs the kernels read, declared by hand because the shaders
// compile as SwiftPM resources: every struct here must match its C twin in the
// shader headers field for field, and the tests that dispatch each kernel are
// what say so.

/// `GEMVParams` in the shaders. `unitsPerRow` is computed on the host so one
/// dispatch skeleton serves every packing.
struct GEMVParams: Sendable {
    var columns: UInt32
    var rowCount: UInt32
    var rowStride: UInt32
    var weightOffset: UInt32
    var unitsPerRow: UInt32
    var groupSize: UInt32
    var groupsPerRow: UInt32

    /// Appended, never inserted: `Dense.metal` and `Quantised.metal` both
    /// declare this layout, and a field added in the middle reinterprets every
    /// one after it. Zero does not mean buffer 6 may be left unbound — an
    /// argument a kernel declares and a dispatch does not bind fails Metal's
    /// validation layer.
    var hasResidual: UInt32 = 0

    /// Read by the normalising twins only; the same binding rule as above.
    var hasGain: UInt32 = 0

    /// Never defaulted where used: 1e-5 and 1e-6 give visibly different logits.
    var epsilon: Float = 0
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

    /// Element offset of this step's tables. Non-zero only for a chained
    /// decode, whose N steps stage N absolute positions end to end in one
    /// buffer the host cannot rewrite between dispatches.
    var tableOffset: UInt32 = 0
}

/// `ArgmaxParams` in `Sampling.metal`.
struct ArgmaxParams: Sendable {
    var count: UInt32
    /// Which entry of the token buffer this step's answer is written to.
    var slot: UInt32
    var forbiddenCount: UInt32
}

/// `GatherParams` in `Sampling.metal`.
struct GatherParams: Sendable {
    var unitCount: UInt32
    var weightOffset: UInt32
    var rowStride: UInt32
    /// Which entry of the token buffer names the row to read.
    var slot: UInt32
    var scale: Float
    var scaleOffset: UInt32 = 0
    var biasOffset: UInt32 = 0
    var groupsPerRow: UInt32 = 0
    var groupSize: UInt32 = 0
}

/// `ElementwiseParams` in `Fused.metal`. `mode` indexes the kernel's switch;
/// the mapping lives in `MetalGraphProgram` where both ends are read at once.
struct ElementwiseParams: Sendable {
    var count: UInt32
    var mode: UInt32

    /// Width of a broadcast right operand; equal to `count` when nothing is.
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

/// `CacheParams` in `AttentionParams.h`. `slot` is patched per token.
struct CacheParams: Sendable {
    var headCount: UInt32
    var headDimension: UInt32
    var capacity: UInt32
    var slot: UInt32
    var layer: UInt32
    var tokenCount: UInt32

    /// Whether the append rotates its keys because the key rope was folded in.
    /// Zero does not mean buffers 5 and 6 may be left unbound — the same
    /// validation rule `GEMVParams.hasResidual` states.
    var hasRope: UInt32 = 0

    /// Interleaved `(i, i+1)` rather than halved `(i, i + headDimension/2)`.
    var interleaved: UInt32 = 0

    /// Element offset of this step's rotation tables; see `RopeParams`.
    var tableOffset: UInt32 = 0
}

/// `AttentionParams` in `AttentionParams.h`. `length`, `start` and `capacity`
/// are patched per token; the rest is fixed when the region is compiled.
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
