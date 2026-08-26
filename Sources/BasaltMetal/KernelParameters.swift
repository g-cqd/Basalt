// The argument structs the kernels read, laid out by hand rather than shared
// through a bridging header because the package compiles its shaders as SwiftPM
// resources. Every field is checked against the shader by the tests that
// dispatch it, which would fail on any disagreement.
//
// Split from `MetalKernel.swift`, which names the kernels and chooses between
// them; this file says what they are handed.

import Foundation
import Synchronization

/// `GEMVParams` in the shaders, field for field.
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
    ///
    /// **Zero does not mean the buffer may be left unbound.** Every GEMV kernel
    /// declares buffer 6 whether or not this is set, and an argument a kernel
    /// declares and a dispatch does not bind fails Metal's validation layer even
    /// though no result changes. See ``MetalKernel/gemvPlaceholderBufferIndices``.
    var hasResidual: UInt32 = 0

    /// Whether buffer 7 holds the gain of the normalisation this projection
    /// absorbed.
    ///
    /// Read by the normalising twins only — the twelve plain GEMVs do not
    /// declare buffer 7 at all — and, like ``hasResidual``, zero does not mean
    /// the buffer may be left unbound. See
    /// ``MetalGraphFusion/Fold/Kind/normalisedProjection``.
    var hasGain: UInt32 = 0

    /// The normalisation's epsilon, inside the square root.
    ///
    /// Never defaulted anywhere it is used: 1e-5 and 1e-6 give visibly different
    /// logits. Zero here is what a projection that normalises nothing carries,
    /// and its kernel never reads the field.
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

    /// Where in the cosine and sine buffers this step's tables begin.
    ///
    /// Zero for every region driven one submission at a time, which is what the
    /// default spells. It is not zero for a chained decode: N steps encoded into
    /// one command buffer turn N different absolute positions, the host cannot
    /// rewrite a buffer between two dispatches of a command buffer it has
    /// already committed, and so all N tables are staged end to end and each
    /// step is told where its own starts. Carried here rather than as an encoder
    /// offset on the two bindings because a binding whose offset changed per
    /// step would have to be re-emitted per step, while a constant already is.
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
    /// Units of work one row decodes into: blocks-worth for a packed table,
    /// elements for a dense one.
    var unitCount: UInt32
    var weightOffset: UInt32
    var rowStride: UInt32
    /// Which entry of the token buffer names the row to read.
    var slot: UInt32
    /// What the row is multiplied by on its way out.
    var scale: Float
    /// Byte offset of the scale plane inside its own page-aligned buffer, and
    /// the same for the bias plane. Zero for a packing that has neither.
    var scaleOffset: UInt32 = 0
    var biasOffset: UInt32 = 0
    /// Quantisation groups one row spans, which is what turns a device-side
    /// token identifier into an index into the two sibling planes. Zero where
    /// there are none.
    var groupsPerRow: UInt32 = 0
    /// Weights sharing one scale and bias.
    var groupSize: UInt32 = 0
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

/// `CacheParams` in `AttentionParams.h`.
struct CacheParams: Sendable {
    var headCount: UInt32
    var headDimension: UInt32
    var capacity: UInt32
    var slot: UInt32
    var layer: UInt32
    var tokenCount: UInt32

    /// Whether the append turns its keys, because the rotation that used to
    /// feed it was folded into its launch.
    ///
    /// Zero for every region compiled before that fold matched, and for the
    /// per-operation path, which appends keys something else already rotated.
    /// See ``MetalGraphFusion/Fold/Kind/rotatedAppend``.
    ///
    /// **Zero does not mean buffers 5 and 6 may be left unbound.** The kernel
    /// declares them either way, and an argument a kernel declares and a
    /// dispatch does not bind fails Metal's validation layer even though no
    /// result changes — the same rule ``GEMVParams/hasResidual`` follows.
    var hasRope: UInt32 = 0

    /// Interleaved `(i, i+1)` rather than halved `(i, i + headDimension/2)`.
    var interleaved: UInt32 = 0

    /// Where in the cosine and sine buffers this step's tables begin. Non-zero
    /// only for a chained decode; see ``RopeParams/tableOffset``.
    var tableOffset: UInt32 = 0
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
    /// **Eight, and the number is a measurement rather than a guess.** A decode
    /// step has one token, so one threadgroup per query head is nine of them for
    /// this model — on a GPU with tens of cores, and the reduction measured
    /// 8 GB/s against a 68 GB/s roof at that shape, which is latency, not
    /// bandwidth. Eight chunks makes it 72 threadgroups. It is fixed rather
    /// than chosen per token because the grid is resolved when the region is
    /// compiled, and an empty chunk costs one threadgroup that reads its
    /// parameters and returns.
    ///
    /// **Overridable so the number can be re-measured against a long context,
    /// which is where it was never taken.** `MetalDecodeAttributionTests` puts
    /// the reduction at 28–34% of a SmolLM2 Q4_0 decode step's device time at
    /// 800 cached positions, for 3% of the bytes the step reads — 1.34 ms
    /// against the 0.30 ms its 18.4 MB of keys and values cost at the 62.4 GB/s
    /// roof `GPURoof` measures. That is **13.8 GB/s, 22% of roof**, and it is
    /// the worst-performing kernel in the engine by a wide margin.
    ///
    /// **Raising it does not fix that, and the sweep says why.** Attention's
    /// share, SmolLM2 Q4_0, milliseconds:
    ///
    ///     chunks     8      16      32
    ///     64 pos   0.928   0.495   0.414
    ///     800 pos  1.338   1.558   2.903
    ///
    /// The optimum moves *against* the context: more chunks is more parallelism
    /// for the split and more records for the combine, and the combine is
    /// `heads × tokens` threadgroups — nine of them, each reducing `chunks`
    /// records serially. Eight is right at 800 and wrong at 64 by half a
    /// millisecond, so the fix is not a bigger constant but a count chosen from
    /// the cached length — which the grid cannot express today because it is
    /// resolved when the region is compiled. llama.cpp fans the same reduction
    /// out to `nwg = 32` unconditionally and pays for it with a dedicated
    /// `flash_attn_ext_vec_reduce` kernel rather than a nine-threadgroup one.
    ///
    /// **That sweep priced the split alone, which is the wrong number.** A chunk
    /// count is not a property of one kernel: it decides whether the block needs
    /// a combining launch at all, and at one chunk it does not — see
    /// ``MetalGraphBuilder/emitAttention(_:rotatingKeysBy:)``, which then emits
    /// the whole reduction as `attention_single` and a block falls from ten
    /// levels to nine. The comparison that decides the constant is therefore
    /// split *plus* combine *plus* the boundary between them, which only a whole
    /// region can take.
    ///
    /// A `Mutex` for the reason ``MetalGraphFusion/replicatesNormalisation`` is
    /// one: two consecutive windows of this machine differ by more than the
    /// effect, so the arms have to be built in one process and submitted
    /// alternately. Seeded from the environment so a whole `bench.py` run can be
    /// taken at another setting without a rebuild.
    static let chunks = Mutex(
        Int(ProcessInfo.processInfo.environment["BASALT_ATTENTION_CHUNKS"] ?? "") ?? 8)
}
