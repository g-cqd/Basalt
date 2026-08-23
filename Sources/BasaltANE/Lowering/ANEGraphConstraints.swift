import BasaltCore

/// What the on-device model compiler actually accepts, established by probing it
/// rather than by reading anyone's documentation — there is none.
///
/// **Every constant here is specific to macOS 27.0 build 26A5388g.** The
/// compiler that enforces these rules ships with the OS, the previous release
/// enforced a different set, and nothing here is architectural. A backend built
/// on them checks ``verifiedBuild`` and says so when it does not match.
///
/// The reason to write them down: each one cost a compile failure whose only
/// diagnostic was `_ANECompiler : ANECCompile() FAILED`, with no line, no op
/// name and no reason. Several of them invalidate the published examples, and
/// three of them contradict the notes this backend was started from.
public enum ANEGraphConstraints {
    /// The OS build every constant in this type was verified against.
    public static let verifiedBuild = "26A5388g"

    /// The only element type permitted on a region's inputs and outputs.
    ///
    /// fp32, int32, int8 and uint8 are all rejected at compile. `bool` is
    /// accepted but useless here. The `tensor<fp32, …>` signature followed by a
    /// `cast`, which every published example uses, **no longer compiles**: the
    /// livein is rejected before the body is looked at.
    public static let boundaryDataType: TensorDataType = .float16

    /// The only element type a compiled-in constant may hold.
    ///
    /// The weights blob header carries a single dtype tag for the whole file and
    /// 2 (fp16) is the only value that compiles. A quantised weight therefore
    /// cannot be handed to this backend directly — it has to be dequantised into
    /// fp16 first, which is exactly the split ``ComputeBackend/dequantise(_:into:)``
    /// exists to allow.
    public static let constantDataType: TensorDataType = .float16

    /// Graph operations this backend can lower.
    ///
    /// **All of them.** ``GraphOperation/rope`` was the one absence, recorded
    /// here as having no MIL spelling because a composition through
    /// `slice_by_index` was believed impossible. Both halves of that were wrong:
    /// `slice_by_index` compiles, and rope does not need it. `rotate_half` is a
    /// permutation with signs — a constant matrix — and a constant matrix over
    /// `[1, C, 1, S]` is the grouped 1x1 convolution the projections already
    /// use. See ``MILLowering/emitRope(_:_:_:)``.
    ///
    /// So nothing in this set splits a transformer block any more, and what
    /// limits fusion is the resident-byte ceiling and nothing else.
    public static let supportedOperations: Set<GraphOperation> = Set(GraphOperation.allCases)

    /// Why a graph operation outside ``supportedOperations`` cannot be lowered.
    ///
    /// A reason rather than a bare "unsupported", because the planner's job when
    /// it sees one is to split the region, and whoever reads the log next wants
    /// to know whether that is permanent or a missing afternoon's work.
    ///
    /// Currently unreachable, because the set above is every case. It stays
    /// because ``MILLowering/emit(_:)`` switches exhaustively over
    /// ``GraphOperation``, so a new case is a compile error there and lands here
    /// with a sentence rather than a crash.
    public static func unsupportedReason(for operation: GraphOperation) -> String {
        "\(operation.rawValue) has no accepted MIL spelling on build \(verifiedBuild)"
    }

    /// MIL ops that are rejected at compile, with what was actually tried.
    ///
    /// Kept as data so the next person does not rediscover them one 400 ms
    /// compile at a time. The three marked *contradicts prior notes* were
    /// recorded as settled and are not:
    ///
    /// - `rsqrt(x=)` is rejected, but **`rsqrt(epsilon=…, x=…)` compiles and is
    ///   numerically correct** (worst relative error 8.8e-4 against a
    ///   double-precision reference). The prior note "rsqrt is rejected, which
    ///   is why rmsNorm is a node rather than a composition" is wrong about the
    ///   cause: the op is there, the *arity* was wrong. ``GraphOperation/rmsNorm``
    ///   being a node is still right, but for the ordinary reason that fusing it
    ///   is better than emitting five nodes.
    /// - `sqrt(x=)` compiles; `sqrt(epsilon=…, x=…)` does not. The epsilon
    ///   parameter is accepted by exactly one of the two.
    /// - `layer_norm` rejects a `gamma=` operand at every shape tried, so an
    ///   affine normalisation is `layer_norm` followed by a separate `mul`.
    public static let rejectedOperations: [String: String] = [
        "rsqrt(x=)": "compiles only as rsqrt(epsilon=,x=) — contradicts prior notes",
        "sqrt(epsilon=,x=)": "compiles only as sqrt(x=)",
        "clip(alpha=,beta=,x=)": "rejected; relu6(x=) is accepted and is the only clamp available",
        "neg(x=)": "rejected; use sub(x=zero,y=a) or mul by a -1 constant",
        "log(x=)": "rejected",
        "slice_by_index(begin=,end=,x=)": "rejected, which is what blocks a rope composition",
        "layer_norm(gamma=)": "rejected at [C], [1,C,1,1] and [C,1,1]; apply the gain as a separate mul",
        "matmul with a rank-4 operand": "rejected; a [1,C,1,S] projection must lower to a 1x1 conv",
    ]

    /// Shapes a compiled-in constant may be declared with when it broadcasts
    /// against a `[1, C, 1, S]` activation.
    ///
    /// Measured: `[1, C, 1, 1]` and `[C, 1, 1]` compile and produce correct
    /// values; **`[C]` and `[1, C]` are rejected at compile**. A per-channel gain
    /// vector therefore cannot be declared with its natural rank-1 shape, which
    /// is not something any example mentions and which silently blocks every
    /// normalisation that has a gain.
    public static let channelBroadcastDimensions = "[1, C, 1, 1]"

    /// Row stride the hardware lays a tensor out with, in bytes.
    ///
    /// **The innermost axis is padded to 64 bytes and nothing says so.** A
    /// `[1, C, 1, S]` tensor occupies `C × align(2S, 64)` bytes, not `2CS`, and
    /// getting this wrong fails in the two worst ways available:
    ///
    /// - with a surface sized to the dense tensor, `evaluate` fails with
    ///   `ANEProgramProcessRequestDirect() … Request cancelled` — the same
    ///   message a `[1, C, S, 1]` shape gives, so it looks like a shape bug;
    /// - with a surface merely large enough, `evaluate` **succeeds and returns
    ///   wrong data**, because the rows are read back at the wrong stride.
    ///
    /// It stayed invisible in every earlier measurement because they all used
    /// S ∈ {32, 64, 256, 1024, 2048}, and 32 fp16 elements is exactly 64 bytes —
    /// so the padded layout and the dense one coincided. A single-token decode
    /// step is S = 1, where they do not: at `[1, 4, 1, 1]` exactly three of the
    /// four outputs come back wrong.
    ///
    /// Verified correct for every innermost extent from 1 to 128 once the
    /// surface is laid out at this stride, on `[1, C, 1, S]`, `[M, N]` and `[N]`
    /// alike.
    public static let surfaceRowAlignmentBytes = 64

    /// Measured cost of one `evaluate`, independent of shape.
    ///
    /// 0.099 ms at C=32 and 0.156 ms at C=512 for work spanning four orders of
    /// magnitude: this is latency, not arithmetic. It is the entire reason a
    /// region rather than an operation is the unit of work here.
    public static let dispatchOverheadSeconds = 0.000_089

    /// Whether the descriptor requires a non-nil weights dictionary.
    ///
    /// `modelWithMILText:weights:optionsPlist:` returns nil when the weights
    /// dictionary is nil, **even for a region with no constants at all**. An
    /// empty blob is required, not an absent one, so ``MILProgram`` always
    /// carries a blob.
    public static let requiresWeightsDictionary = true

    /// Whether the MIL text and weights blob must also exist on disk.
    ///
    /// **They must.** Compiling without writing `model.mil` and
    /// `weights/weight.bin` into a directory named by the model's
    /// `hexStringIdentifier` fails with `verifyBundleAtPath: invalid model`. The
    /// in-memory descriptor is not self-sufficient despite its name; it is a
    /// handle to a bundle the caller is expected to have materialised. Nothing
    /// on file said so, and the failure names a path the caller never supplied.
    public static let requiresOnDiskBundle = true

    /// How much of a model actually fits in one procedure, measured.
    ///
    /// **The limit is resident weight bytes, not graph size.** 64 stacked
    /// transformer feed-forward blocks — 448 nodes, 192 of them weight-bearing —
    /// compile, load and evaluate as a single procedure in 3.5 seconds at 258
    /// MiB of constants. Node count never became the constraint at any width
    /// tried.
    ///
    /// The byte ceiling is a cliff rather than a slope: 352 chained projections
    /// at 704 MiB compile, and 384 at 768 MiB kill the compiler's helper process
    /// with "Couldn't communicate with a helper application".
    /// ``ANEGraphBackend/maximumCompiledConstantBytes`` sits at 512 MiB to stay
    /// clear of it.
    ///
    /// So what limits fusion here is not this. It is
    /// ``GraphOperation/rope``, which has no MIL spelling and splits every block
    /// of every model that uses rotary embedding.
    public static let verifiedFusedNodeCount = 448
    public static let verifiedResidentConstantBytes = 258 << 20
}
