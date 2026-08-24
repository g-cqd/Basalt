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
/// name and no reason.
///
/// ### The mistake this table has now made twice
/// A missing *required argument* and a missing *op* produce the identical
/// diagnostic. Both times a spelling was recorded here as "rejected", the op was
/// present and the arity was wrong — first `rsqrt`, then `slice_by_index`, and
/// the second one was written down as the reason rotary embedding could not be
/// lowered at all. It could. So the tables below carry **full signatures**, not
/// op names, and ``MILOperationSurfaceTests`` re-measures every one of them
/// against the machine rather than trusting this file.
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
    /// **All but one.** ``GraphOperation/rope`` was the one absence, recorded
    /// here as having no MIL spelling because a composition through
    /// `slice_by_index` was believed impossible. Both halves of that were wrong:
    /// `slice_by_index` compiles, and rope does not need it. `rotate_half` is a
    /// permutation with signs — a constant matrix — and a constant matrix over
    /// `[1, C, 1, S]` is the grouped 1x1 convolution the projections already
    /// use. See ``MILLowering/emitRope(_:_:_:)``.
    ///
    /// ``GraphOperation/attention`` is excluded, and not because the arithmetic
    /// is unreachable — the contraction, the softmax and the weighted sum all
    /// compile, and ``MILLowering/emitAttention`` already runs them. What is
    /// missing is the *state*: that node appends to a key/value cache and reduces
    /// over everything the cache holds, which needs the cache resident on the
    /// same side of the boundary as the computation. This backend's boundary is
    /// a set of fp16 surfaces written per evaluate, so a cache handed to it
    /// would be streamed in and out per token — the exact arrangement whose 1.9x
    /// penalty is measured at the top of ``ANEGraphBackend``. Excluding it makes
    /// the planner split around it rather than compile something slower than the
    /// per-operation path.
    ///
    /// Nothing else in this set splits a transformer block, and what limits
    /// fusion is the resident-byte ceiling and nothing else.
    public static let supportedOperations: Set<GraphOperation> =
        Set(GraphOperation.allCases).subtracting([.attention])

    /// Why a graph operation outside ``supportedOperations`` cannot be lowered.
    ///
    /// A reason rather than a bare "unsupported", because the planner's job when
    /// it sees one is to split the region, and whoever reads the log next wants
    /// to know whether that is permanent or a missing afternoon's work.
    ///
    /// Reached only for ``GraphOperation/attention``, and by a hand-built region
    /// rather than by the planner, which reads ``supportedOperations`` first. It
    /// stays general because ``MILLowering/emit(_:)`` switches exhaustively over
    /// ``GraphOperation``, so a new case is a compile error there and lands here
    /// with a sentence rather than a crash.
    public static func unsupportedReason(for operation: GraphOperation) -> String {
        guard operation == .attention else {
            return "\(operation.rawValue) has no accepted MIL spelling on build \(verifiedBuild)"
        }
        return
            "attention appends to a key/value cache and reduces over everything the cache holds, "
            + "so it needs the cache resident where the arithmetic runs. This backend writes every "
            + "boundary value into an fp16 surface per evaluate, which is the streaming "
            + "arrangement that measured 5115 GFLOP/s against 9534 for resident constants"
    }

    /// MIL spellings that compile **and** evaluate, with what each is for.
    ///
    /// Kept as data next to ``rejectedOperations`` because the pairs are the
    /// point: three of these differ from a rejected spelling by exactly one
    /// argument, and one of them differs by *removing* an argument.
    public static let acceptedOperations: [String: String] = [
        "sqrt(x=)": "the epsilon form is the one that is rejected — the opposite of rsqrt",
        "rsqrt(epsilon=,x=)": "rmsNorm's inverse root; rsqrt(x=) alone is rejected",
        "log(epsilon=,x=)": "same arity pattern as rsqrt; log(x=) alone is rejected",
        "clip(alpha=,beta=,x=)": "clamps to both bounds, exactly — contradicts prior notes, "
            + "which recorded it rejected and relu6 as the only clamp available",
        "clamped_relu(alpha=,beta=,x=)": "a clamp with a floor and a ceiling",
        "threshold(alpha=,x=)": "a one-sided clamp",
        "relu6(x=)": "the clamp the prior notes thought was the only one",
        "slice_by_index(begin=,end=,x=)": "**accepted**, and exact on both the channel axis and "
            + "the padded innermost one. Recorded here as rejected, and named as the reason rope "
            + "could not be lowered; both were wrong",
        "slice_by_index(begin=,end=,stride=,x=)": "strided, which picks alternate channels",
        "slice_by_index(begin=,begin_mask=,end=,end_mask=,squeeze_mask=,stride=,x=)":
            "the full seven-argument form",
        "concat(axis=,interleave=,values=)": "interleave is required; without it, rejected",
        "split(axis=,num_splits=,x=)": "declared as two named results on one statement",
        "reshape(shape=,x=)": "between accepted ranks",
        "transpose(perm=,x=)": "a full permutation of a rank-4 shape",
        "expand_dims(axes=,x=)": "[1, C, S] to [1, C, 1, S], and [C, S] to [1, C, 1, S]",
        "squeeze(axes=,x=)": "the inverse; how attention's contractions reach rank 2",
        "tile(reps=,x=)": "repeats along an axis",
        "conv(dilations=,groups=,pad=,pad_type=,strides=,weight=,x=)": "groups > 1 is accepted, "
            + "including depthwise. It is what makes a per-head rotation one statement",
        "matmul(transpose_x=,transpose_y=,x=,y=)": "rank-2 only, and **both operands may be "
            + "liveins** — nothing but attention needed that, and nothing had tried it",
        "gelu(mode=,x=)": "TANH_APPROXIMATION and EXACT both compile",
        "layer_norm(axes=,epsilon=,x=)": "without a gain; see the rejected table for why",
        "mul(y=,x=)": "arguments out of alphabetical order, and it compiles — so a rejection is "
            + "about which arguments a signature requires, never about their order",
        "a constant declared [1, C, 1, 1] or [C, 1, 1]": "the only shapes a per-channel vector "
            + "may take against a [1, C, 1, S] activation",
        "a constant declared [1, C, 1, S]": "a constant may be the activation's own full shape, "
            + "so a region whose positions never change could compile its rotary tables in",
    ]

    /// MIL spellings that are rejected at compile, with the exact arity tried.
    ///
    /// A rejection here means *this signature*, not this op. Every entry was
    /// re-measured on build 26A5388g; the four the prior notes got wrong have
    /// moved to ``acceptedOperations``.
    public static let rejectedOperations: [String: String] = [
        "rsqrt(x=)": "compiles only as rsqrt(epsilon=,x=)",
        "sqrt(epsilon=,x=)": "compiles only as sqrt(x=) — the reverse of rsqrt, so this is a "
            + "per-op signature and not a rule about epsilons",
        "log(x=)": "compiles only as log(epsilon=,x=)",
        "neg(x=)": "genuinely absent; use mul by a -1 constant, which is what rotate_half's "
            + "constant-free form does",
        "sin(x=)": "absent, so a rope cannot build its own tables on device",
        "cos(x=)": "absent, for the same reason — the tables are liveins",
        "gather(axis=,indices=,x=)": "absent",
        "gather(axis=,batch_dims=,indices=,validate_indices=,x=)": "absent at full arity too",
        "gather_along_axis(axis=,indices=,x=)": "absent",
        "band_part(lower=,upper=,x=)": "absent, which is why a causal mask cannot be built here",
        "concat(axis=,values=)": "needs interleave=",
        "layer_norm(gamma=)": "rejected at [C], [1, C, 1, 1] and [C, 1, 1]; apply the gain as a "
            + "separate mul",
        "matmul with a rank-4 operand": "rejected; a [1, C, 1, S] projection must lower to a 1x1 "
            + "conv, and a contraction between two of them must squeeze to rank 2 first",
        "a constant declared [C] or [1, C]": "rejected against a [1, C, 1, S] activation; see "
            + "``channelBroadcastDimensions``",
    ]

    /// Shapes a compiled-in constant may be declared with when it broadcasts
    /// against a `[1, C, 1, S]` activation.
    ///
    /// Measured: `[1, C, 1, 1]` and `[C, 1, 1]` compile and produce correct
    /// values; **`[C]` and `[1, C]` are rejected at compile**. A per-channel gain
    /// vector therefore cannot be declared with its natural rank-1 shape, which
    /// is not something any example mentions and which silently blocks every
    /// normalisation that has a gain.
    ///
    /// A constant at the activation's own full shape — `[1, C, 1, S]` — also
    /// compiles, so a region whose positions never change may compile its rotary
    /// tables in rather than take them as liveins.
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
    /// alike — and again for a rotary embedding and a whole fused block at
    /// S = 1, where a wrong stride was the first thing that would show.
    public static let surfaceRowAlignmentBytes = 64

    /// Measured cost of one `evaluate`, independent of shape.
    ///
    /// 0.099 ms at C=32 and 0.156 ms at C=512 for work spanning four orders of
    /// magnitude: this is latency, not arithmetic. It is the entire reason a
    /// region rather than an operation is the unit of work here, and the reason
    /// splitting a block at its rotary embedding cost what it did.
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
    ///
    /// A consequence worth knowing before benchmarking: SwiftPM's plugin sandbox
    /// denies that write, so a benchmark that compiles a region has to be run
    /// with `--disable-sandbox` or it silently measures nothing.
    public static let requiresOnDiskBundle = true

    /// How much of a model actually fits in one procedure, measured.
    ///
    /// **The limit is resident weight bytes, not graph size.** 80 stacked *whole
    /// transformer blocks* — 1440 nodes, 560 of them weight-bearing, both rotary
    /// embeddings and the attention core in each — compile, load and evaluate as
    /// a single procedure in 12.3 seconds at 480 MiB of constants. Compile time
    /// is linear in the stack. Node count has never become the constraint at any
    /// width tried, and 1440 is three times the 448 previously verified.
    ///
    /// The byte ceiling is a cliff rather than a slope: 352 chained projections
    /// at 704 MiB compile, and 384 at 768 MiB kill the compiler's helper process
    /// with "Couldn't communicate with a helper application".
    /// ``ANEGraphBackend/maximumCompiledConstantBytes`` sits at 512 MiB to stay
    /// clear of it, and 480 MiB is where the sweep above stopped — at this
    /// backend's own limit, not at anything the hardware refused.
    ///
    /// **This file used to say fusion was limited by ``GraphOperation/rope``
    /// instead. It is not, and was not.** A 32-layer model 512 wide is 192 MiB
    /// and fits in one procedure whole. What is still outside a single region is
    /// narrower than a block: multi-head attention needs a per-head slice, and a
    /// causal mask needs `band_part` — the first is expressible in MIL but has no
    /// ``GraphOperation`` to ask for it, and the second is genuinely absent.
    /// Neither affects a single-token decode step.
    public static let verifiedFusedNodeCount = 1440
    public static let verifiedResidentConstantBytes = 480 << 20
}
