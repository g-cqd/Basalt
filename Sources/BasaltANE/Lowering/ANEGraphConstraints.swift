public import BasaltCore

public enum ANEGraphConstraints {
    /// Verified only against macOS 27.0 build 26A5388g; compiler is undocumented.
    public static let verifiedBuild = "26A5388g"

    /// Only element type accepted on a region boundary; fp32/int32/int8/uint8 are rejected at compile.
    public static let boundaryDataType: TensorDataType = .float16

    /// Only element type a compiled-in constant may hold; quantised weights must be dequantised to fp16 first.
    public static let constantDataType: TensorDataType = .float16

    /// All operations except the ones that own state — `attention`'s key/value cache, and a hybrid block's convolution history and delta-rule matrices — which must stay resident where the arithmetic runs; not because the arithmetic itself is unreachable.
    public static let supportedOperations: Set<GraphOperation> =
        Set(GraphOperation.allCases).subtracting(stateful)

    /// The operations that read or rewrite state the arithmetic must sit beside.
    public static let stateful: Set<GraphOperation> = [
        .attention, .convolution, .l2Norm, .deltaRule, .querySplit, .moeRouter, .moeGatherMatmul, .moeCombine
    ]

    public static func unsupportedReason(for operation: GraphOperation) -> String {
        guard stateful.contains(operation) else {
            return "\(operation.rawValue) has no accepted MIL spelling on build \(verifiedBuild)"
        }
        guard operation == .attention else {
            return
                "\(operation.rawValue) belongs to a linear-attention block, whose recurrent state "
                + "must stay resident where the arithmetic runs; this backend streams every "
                + "boundary value into an fp16 surface per evaluate"
        }
        return
            "attention appends to a key/value cache and reduces over everything the cache holds, "
            + "so it needs the cache resident where the arithmetic runs. This backend writes every "
            + "boundary value into an fp16 surface per evaluate, which is the streaming "
            + "arrangement that measured 5115 GFLOP/s against 9534 for resident constants"
    }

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
            + "so a region whose positions never change could compile its rotary tables in"
    ]

    /// Operations whose acceptance depends on the ANE silicon generation / OS compiler build:
    /// rejected on M1/M2 (`h13g`/`h14g`, macOS 27.0 26A5388g), accepted and numerically exact on M3 (`h15g`, macOS 27.2 26B131).
    /// The emitter continues to pass precomputed rotary tables as liveins so lowering stays portable across M1–M3+.
    public static let generationDependentOperations: [String: String] = [
        "sin(x=)": "absent on M1/M2 (26A5388g); compiles and evaluates on M3 h15g (26B131)",
        "cos(x=)": "absent on M1/M2 (26A5388g); compiles and evaluates on M3 h15g (26B131)"
    ]

    public static let rejectedOperations: [String: String] = [
        "rsqrt(x=)": "compiles only as rsqrt(epsilon=,x=)",
        "sqrt(epsilon=,x=)": "compiles only as sqrt(x=) — the reverse of rsqrt, so this is a "
            + "per-op signature and not a rule about epsilons",
        "log(x=)": "compiles only as log(epsilon=,x=)",
        "neg(x=)": "genuinely absent; use mul by a -1 constant, which is what rotate_half's "
            + "constant-free form does",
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
            + "``channelBroadcastDimensions``"
    ]

    /// Shapes that broadcast against a `[1, C, 1, S]` activation: `[1, C, 1, 1]`/`[C, 1, 1]` compile, `[C]`/`[1, C]` are rejected at compile.
    public static let channelBroadcastDimensions = "[1, C, 1, 1]"

    /// Hardware pads a tensor's innermost axis to 64 bytes (`C × align(2S, 64)`, not `2CS`); assuming dense layout compiles and silently returns wrong data at S = 1.
    public static let surfaceRowAlignmentBytes = 64

    /// Measured per-`evaluate` latency (0.099 ms at C=32, 0.156 ms at C=512) independent of shape — why a region, not an operation, is the unit of work.
    public static let dispatchOverheadSeconds = 0.000_089

    /// `modelWithMILText:weights:optionsPlist:` returns nil for a nil weights dictionary even with no constants — an empty blob is required, never an absent one.
    public static let requiresWeightsDictionary = true

    /// Compiling without writing `model.mil`/`weights/weight.bin` to a directory named by the model's `hexStringIdentifier` fails with `verifyBundleAtPath: invalid model`, despite the in-memory descriptor's name.
    public static let requiresOnDiskBundle = true

    /// Measured ceiling: 1440 nodes (80 transformer blocks, 480 MiB constants) compile and evaluate as one procedure; the limit is resident bytes, not node or graph size.
    public static let verifiedFusedNodeCount = 1440
    public static let verifiedResidentConstantBytes = 480 << 20
}
