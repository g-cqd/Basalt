import BasaltCore

/// What a compiling accelerator backend must satisfy on this machine, recorded
/// where the person writing one will find it.
///
/// No code here calls private API and nothing in this package does. These are
/// the verified constraints a future backend must encode, and they are
/// **specific to macOS 27.0 build 26A5388g** — the compiler that enforces them
/// is part of the OS, and the last release rejected a different set.
///
/// The reason to write them down rather than discover them again: every one of
/// them was found by a compile failure or an evaluate failure with no useful
/// diagnostic, and two of them silently invalidate the published examples.
public enum AcceleratorGraphContract {
    /// The OS build these constraints were verified against.
    ///
    /// A backend built on them should refuse to load, or at least warn, on a
    /// different build. They are not architectural; they are what one version
    /// of one compiler accepts.
    public static let verifiedBuild = "26A5388g"

    /// Element types permitted on a compiled region's inputs and outputs.
    ///
    /// **fp16 only.** fp32, int32, int8 and uint8 are rejected at compile.
    /// Notably, the `tensor<fp32, …>` signature followed by a `cast`, which the
    /// widely-copied community examples use, **no longer compiles on this
    /// build** — anyone working from those examples will fail at the first
    /// step and the error will not say why.
    public static let boundaryTypes: Set<TensorDataType> = [.float16]

    /// Tensor ranks that work end to end.
    ///
    /// `[1, C, S, 1]` is a trap: it compiles and then fails at evaluate, so a
    /// backend that only tests compilation will ship it.
    public static let workingRanks = [
        "[1, C, 1, S]", "[1, H, W]", "[M, N]", "[1, N]", "[N]",
    ]

    /// Graph operations the compiler accepts.
    ///
    /// The engine's ``GraphOperation`` set is the intersection of this and what
    /// a transformer needs, which is why it has no reciprocal square root and
    /// no clip: both are **rejected**, and an RMS normalisation written the
    /// obvious way needs the former. That is why ``GraphOperation/rmsNorm`` is
    /// a node in its own right rather than a composition.
    public static let acceptedOperations: Set<GraphOperation> = [
        .identity, .relu, .sigmoid, .tanh, .gelu, .silu, .add, .multiply,
        .softmax, .layerNorm, .reduceMean, .subtract, .exponential, .absolute,
        .matmul, .rmsNorm,
    ]

    /// Operations that are *not* accepted, kept explicit so a backend author
    /// does not rediscover them one compile at a time.
    public static let rejectedOperationNames = ["rsqrt", "clip"]

    /// Layout of the multi-tensor weights blob a compiled region carries.
    ///
    /// A `u32` version of 1 and a `u32` dtype of 2 at the head, then a 64-byte
    /// header per tensor at offset `64 + 64 * i` holding the magic
    /// `0xDEAD_BEEF`, a version, a `u64` size, and a `u64` **absolute** data
    /// offset.
    ///
    /// The trap: the region's `BLOBFILE(offset:)` points at the *header*, not
    /// at the data. Pointing it at the data compiles and produces wrong
    /// numbers.
    public static let weightsBlobMagic: UInt32 = 0xDEAD_BEEF

    /// Header stride in the weights blob.
    public static let weightsHeaderStride = 64

    /// A further trap: the model descriptor returns nil when the weights
    /// dictionary is nil, **even for a region with no constants at all**. An
    /// empty dictionary is required, not an absent one.
    public static let requiresNonNilWeightsDictionary = true

    /// Why a compiling backend must compile its weights in rather than pass
    /// them as inputs.
    ///
    /// Measured: 9534 GFLOP/s with weights resident as compiled constants
    /// against 5115 through the general graph API that streams them — 1.9x, and
    /// ~1003 GFLOP/J against ~327. Residency is the whole difference.
    public static let residentWeightsSpeedup = 9534.0 / 5115.0

    /// Dispatch floor in seconds, independent of shape.
    ///
    /// Measured at 0.112 ms for a 1024-wide region and 0.116 ms for a
    /// 4096-wide one: the cost is latency, not work. It is the reason
    /// ``GraphBackend`` exists — one dispatch per layer across 32 layers is
    /// 3.7 ms per token of pure floor, capping the machine near 270 tokens per
    /// second whatever the arithmetic rate, while the whole model as one region
    /// pays 0.115 ms.
    public static let dispatchFloorSeconds = 0.000_089...0.000_116
}
