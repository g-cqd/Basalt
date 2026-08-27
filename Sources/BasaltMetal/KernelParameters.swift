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

    /// Threadgroups the split's grid should reach, counting the query heads it
    /// already has.
    ///
    /// **The split exists to fill the machine, so the count that fills the
    /// machine is the count.** A decode step has one token, so one threadgroup
    /// per query head is nine of them for SmolLM2 and fourteen for Qwen2 — on a
    /// GPU with eight cores, and the reduction measured 8 GB/s against a 68 GB/s
    /// roof at that shape, which is latency, not bandwidth. Cutting the cached
    /// positions `chunkCount` ways multiplies the threadgroups by that factor.
    ///
    /// **The constant that used to be here was a chunk count, and a chunk count
    /// is the wrong unit.** It was eight, read off a sweep of the split kernel's
    /// own share that charged the combining launch to neither arm; re-priced as
    /// split *plus* combine *plus* the boundary between them, over whole regions
    /// submitted alternately, the best count is four for Qwen and eight for
    /// SmolLM2 — and `4 × 14 = 56`, `4 × 16 = 64`, `8 × 9 = 72` are the same
    /// grid. Milliseconds a region, 41 passes, minima, this machine idle
    /// (``MetalDecodeScheduleTests/attentionChunkTrade()``):
    ///
    ///     chunks                         1       2       4       8      16
    ///     mlx-qwen       14 heads @ 64  6.069   6.014   5.962   6.164   6.361
    ///                             @ 800 8.907   7.374   6.886   7.093   7.354
    ///     qwen2.5 Q8_0   14 heads @ 800 12.626 11.165  10.559  10.850  11.149
    ///     Qwen3 Q8_0     16 heads @ 800 18.490 15.356  13.917  14.173  14.701
    ///     SmolLM2 Q5_K_M  9 heads @ 800 7.438   5.461   4.676   4.625   4.900
    ///     SmolLM2 Q4_0    9 heads @ 800 6.890   4.876   4.215   3.857   4.341
    ///
    /// Ninety-six was the smallest round target that picked the winning row of
    /// every one of those: the doubling stopped before `heads × count` passed
    /// it, giving 4 at fourteen and sixteen heads and 8 at nine, in an
    /// admissible band of [72, 112).
    ///
    /// **The registered split kernel then inverted the whole trade, and the
    /// sweep was retaken.** The table above priced `attention_split_*`, whose
    /// serial chain per cached position was long enough that filling the
    /// machine with chunks paid for the partials, the combine's walk and the
    /// extra boundary. `attention_split2_*` scores four positions per pass from
    /// registers, and against it the same sweep — same harness, same 41-pass
    /// alternation, this machine idle on AC — reads the other way at every
    /// width in the set, region milliseconds relative to the count the band
    /// rule used to pick:
    ///
    ///     chunks                          1        2        4        8
    ///     mlx-qwen       14 heads @ 800  1.0286x  1.0213x  (rule)   0.9804x
    ///     qwen2.5 Q8_0   14 heads @ 800  1.0129x  1.0010x  (rule)   0.9766x
    ///     Qwen3 Q8_0     16 heads @ 800  1.0114x  1.0016x  (rule)   0.9851x
    ///     SmolLM2 Q5_K_M  9 heads @ 800  1.0750x  1.0525x  1.0362x  (rule)
    ///     SmolLM2 Q4_0    9 heads @ 800  1.1255x  1.0980x  1.0739x  (rule)
    ///
    /// One chunk wins everywhere, by 1% at fourteen heads and by 13% at nine.
    /// So the shipped count is **one**, and this target survives only as the
    /// knob the sweep's arms are priced against. What one chunk does *not*
    /// remove is the combine: it still divides by the denominator and its
    /// barrier still stands, which is what separates this from the reverted
    /// epilogue-normalising variant below.
    ///
    /// **What neither rule models is a long context.** The sweeps stop at 800
    /// cached positions because that is where the benchmark decodes; at one
    /// chunk a simdgroup walks `length / 32` position blocks serially, and
    /// nobody has measured where that chain overtakes the chunk overhead —
    /// somewhere past 800, if it does. The grid is fixed when the region is
    /// compiled and the ring's length is not known then, so a context-aware
    /// count needs grid patching, not a better constant. `BASALT_ATTENTION_CHUNKS`
    /// is the way to test one.
    ///
    /// **One chunk was built and measured rather than argued about.** Reducing a
    /// single record is dividing by it, so a variant that normalised in the
    /// split's own epilogue removed the combine, its barrier, and a whole level
    /// of every block: 314 launches in **218** groups against 338 in 242. It lost
    /// anyway, by 28% at 800 positions on `mlx-qwen` — nine threadgroups cannot
    /// fill this GPU, and 24 boundaries at ~6 µs do not buy back 2 ms. That is
    /// the measured price of being one level in attention, and it is why this
    /// engine is two. mlx-lm is one there and pays for it elsewhere: its Qwen2
    /// block is 20 dispatches in 14 barrier epochs against this engine's 14 in
    /// ten.
    ///
    /// A `Mutex` for the reason ``MetalGraphFusion/replicatesNormalisation`` is
    /// one: two consecutive windows of this machine differ by more than the
    /// effect, so the arms have to be built in one process and submitted
    /// alternately.
    static let threadgroupTarget = Mutex(96)

    /// Whether a decode region lowers its reduction to the register-accumulator
    /// kernel — `attention_split2_*` — rather than `attention_split_*`.
    ///
    /// **This selects a pipeline, and that is the whole point.** The two
    /// reverted attempts at this kernel put their knobs *inside* the shader,
    /// where a runtime trip count left the unrolled loops with runtime exits and
    /// spilled the register arrays whatever the knob said — so the "off" arm was
    /// 2.9x slower than the kernel it was meant to reproduce and every
    /// measurement taken against it was worthless. Here "off" is the old kernel,
    /// untouched and separately compiled, which is what an A/B needs.
    ///
    /// Both arms are built into one library, and this is a `Mutex` rather than
    /// a computed read of the environment so that both can be *compiled* in one
    /// process too — the discipline ``threadgroupTarget`` documents, and the
    /// reason the region A/B can alternate submissions instead of comparing two
    /// runs minutes apart.
    static let registeredSplit = Mutex(
        ProcessInfo.processInfo.environment["BASALT_ATTENTION_SPLIT2"] != "0")

    /// A chunk count forced on every attention node regardless of its width, or
    /// `nil` to use ``chunks(forQueryHeads:)``.
    ///
    /// The sweep's own knob, and the environment's: a whole `bench.py` run can
    /// be taken at a fixed count without a rebuild.
    static let forcedChunks = Mutex(
        Int(ProcessInfo.processInfo.environment["BASALT_ATTENTION_CHUNKS"] ?? ""))

    /// The most chunks a node may be split into.
    ///
    /// A ceiling and not a preference: `attention_combine` weighs the chunks
    /// through a fixed threadgroup table, so a count past this would combine a
    /// prefix and silently drop the rest — fluent output from a partial
    /// attention. Mirrors `COMBINE_MAX_CHUNKS` in `Attention.metal`, and the
    /// forced count below is clamped to it for that reason rather than trusted.
    static let mostChunks = 16

    /// Threadgroups the cached positions are split across, for a node of `heads`
    /// query heads at one token.
    ///
    /// One, since the registered split kernel: the sweep on ``threadgroupTarget``
    /// reads 1.01-1.13x in one chunk's favour at every width in the comparison
    /// set, because a register accumulator made a simdgroup's serial walk
    /// cheaper than the partials, the combine's walk and the boundary that
    /// splitting costs. The band rule this replaced is documented there, with
    /// both sweeps; the forced count remains the way to price an arm.
    ///
    /// - Complexity: O(1).
    static func chunks(forQueryHeads heads: Int) -> Int {
        if let forced = forcedChunks.withLock({ $0 }) {
            return Swift.min(Swift.max(forced, 1), mostChunks)
        }
        guard heads > 0 else { return 1 }
        return 1
    }
}
