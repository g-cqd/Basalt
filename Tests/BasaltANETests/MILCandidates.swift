import BasaltCore

/// One MIL spelling, with everything it needs to stand alone.
///
/// The `signature` is the spelling as tried, argument names and all, because
/// that is the unit the compiler accepts or rejects: three ops in this table
/// differ from a rejected form by exactly one argument.
struct MILCandidate: Sendable, CustomStringConvertible {
    let signature: String

    /// The entry in ``ANEGraphConstraints`` this candidate is the evidence for.
    ///
    /// Named explicitly rather than matched against ``signature``, because a
    /// candidate's label sometimes says what is being varied — the groups of a
    /// convolution, the declared shape of a constant — where the constraint
    /// entry names the spelling. A test checks that every one of these resolves.
    var constraintKey: String?

    var inputs: [RawMILProbe.Edge] = [RawMILProbe.Edge("x", [1, 8, 1, 32])]
    var constants: [RawMILProbe.Constant] = []
    var statements: [String]
    var output = RawMILProbe.Edge("y", [1, 8, 1, 32])

    var description: String { signature }

    /// The constraint entry this candidate belongs under.
    var recordedAs: String { constraintKey ?? signature }

    /// Compiles and runs this candidate.
    func probe() throws -> RawMILProbe.Outcome {
        try RawMILProbe.run(
            statements: statements, inputs: inputs, outputs: [output], constants: constants)
    }
}

/// The measured op surface of the on-device compiler on build 26A5388g.
///
/// **This table is a measurement, not a belief.** Every entry was compiled on
/// the machine, and the accepted ones were also evaluated. Several contradict
/// what ``ANEGraphConstraints/rejectedOperations`` records, and the pattern
/// behind most of the contradictions is the same one that was already found once
/// for `rsqrt`: the op is present and the *arity* was wrong. `log`, `slice_by_index`
/// and `concat` all follow it.
extension MILCandidate {
    static let full = [1, 8, 1, 32]
    static let half = [1, 4, 1, 32]

    /// One constraint entry covers every convolution arity; the candidates below
    /// vary only its `groups`.
    static let convolutionKey = "conv(dilations=,groups=,pad=,pad_type=,strides=,weight=,x=)"

    /// Spellings that compile and evaluate.
    static var accepted: [MILCandidate] {
        [
            MILCandidate(
                signature: "log(epsilon=,x=)",
                statements: [
                    RawMILProbe.scalar("fp32", "leps", "0.001"),
                    RawMILProbe.statement(full, "y", "log(epsilon=leps,x=x)")
                ]),
            MILCandidate(
                signature: "clip(alpha=,beta=,x=)",
                statements: [
                    RawMILProbe.scalar("fp16", "clo", "-1.0"),
                    RawMILProbe.scalar("fp16", "chi", "1.0"),
                    RawMILProbe.statement(full, "y", "clip(alpha=clo,beta=chi,x=x)")
                ]),
            MILCandidate(
                signature: "clamped_relu(alpha=,beta=,x=)",
                statements: [
                    RawMILProbe.scalar("fp16", "clo", "0.5"),
                    RawMILProbe.scalar("fp16", "chi", "1.0"),
                    RawMILProbe.statement(full, "y", "clamped_relu(alpha=clo,beta=chi,x=x)")
                ]),
            MILCandidate(
                signature: "threshold(alpha=,x=)",
                statements: [
                    RawMILProbe.scalar("fp16", "clo", "0.5"),
                    RawMILProbe.statement(full, "y", "threshold(alpha=clo,x=x)")
                ]),
            MILCandidate(
                signature: "relu6(x=)",
                statements: [RawMILProbe.statement(full, "y", "relu6(x=x)")]),
            MILCandidate(
                signature: "sqrt(x=)",
                statements: [RawMILProbe.statement(full, "y", "sqrt(x=x)")]),
            MILCandidate(
                signature: "rsqrt(epsilon=,x=)",
                statements: [
                    RawMILProbe.scalar("fp32", "reps", "0.00001"),
                    RawMILProbe.statement(full, "y", "rsqrt(epsilon=reps,x=x)")
                ]),
            // The op the prior notes recorded as rejected, and as the reason
            // rope could not be lowered. It compiles in three arities.
            MILCandidate(
                signature: "slice_by_index(begin=,end=,x=)",
                statements: [
                    RawMILProbe.int32Vector("sbg", [0, 2, 0, 0]),
                    RawMILProbe.int32Vector("sen", [1, 6, 1, 32]),
                    RawMILProbe.statement(half, "y", "slice_by_index(begin=sbg,end=sen,x=x)")
                ],
                output: RawMILProbe.Edge("y", half)),
            MILCandidate(
                signature: "slice_by_index(begin=,end=,stride=,x=)",
                statements: [
                    RawMILProbe.int32Vector("sbg", [0, 0, 0, 0]),
                    RawMILProbe.int32Vector("sen", [1, 8, 1, 32]),
                    RawMILProbe.int32Vector("sst", [1, 2, 1, 1]),
                    RawMILProbe.statement(
                        half, "y", "slice_by_index(begin=sbg,end=sen,stride=sst,x=x)")
                ],
                output: RawMILProbe.Edge("y", half)),
            MILCandidate(
                signature:
                    "slice_by_index(begin=,begin_mask=,end=,end_mask=,squeeze_mask=,stride=,x=)",
                statements: [
                    RawMILProbe.int32Vector("sbg", [0, 2, 0, 0]),
                    RawMILProbe.int32Vector("sen", [1, 6, 1, 32]),
                    RawMILProbe.int32Vector("sst", [1, 1, 1, 1]),
                    RawMILProbe.boolVector("sbm", [false, false, false, false]),
                    RawMILProbe.boolVector("sem", [false, false, false, false]),
                    RawMILProbe.boolVector("ssm", [false, false, false, false]),
                    RawMILProbe.statement(
                        half, "y",
                        "slice_by_index(begin=sbg,begin_mask=sbm,end=sen,end_mask=sem,"
                            + "squeeze_mask=ssm,stride=sst,x=x)")
                ],
                output: RawMILProbe.Edge("y", half)),
            MILCandidate(
                signature: "concat(axis=,interleave=,values=)",
                statements: [
                    RawMILProbe.scalar("int32", "cax", "1"),
                    RawMILProbe.scalar("bool", "cil", "false"),
                    RawMILProbe.statement(
                        [1, 16, 1, 32], "y", "concat(axis=cax,interleave=cil,values=(x, x))")
                ],
                output: RawMILProbe.Edge("y", [1, 16, 1, 32])),
            MILCandidate(
                signature: "split(axis=,num_splits=,x=) into two named results",
                constraintKey: "split(axis=,num_splits=,x=)",
                statements: [
                    RawMILProbe.scalar("int32", "pax", "1"),
                    RawMILProbe.scalar("int32", "pns", "2"),
                    "tensor<fp16, [1, 4, 1, 32]> y, tensor<fp16, [1, 4, 1, 32]> yb = "
                        + "split(axis=pax,num_splits=pns,x=x)[name=string(\"sp\")];"
                ],
                output: RawMILProbe.Edge("y", half)),
            MILCandidate(
                signature: "reshape(shape=,x=)",
                statements: [
                    RawMILProbe.int32Vector("rsh", [1, 4, 1, 64]),
                    RawMILProbe.statement([1, 4, 1, 64], "y", "reshape(shape=rsh,x=x)")
                ],
                output: RawMILProbe.Edge("y", [1, 4, 1, 64])),
            MILCandidate(
                signature: "transpose(perm=,x=)",
                statements: [
                    RawMILProbe.int32Vector("tpm", [0, 3, 2, 1]),
                    RawMILProbe.statement([1, 32, 1, 8], "y", "transpose(perm=tpm,x=x)")
                ],
                output: RawMILProbe.Edge("y", [1, 32, 1, 8])),
            MILCandidate(
                signature: "expand_dims(axes=,x=)",
                inputs: [RawMILProbe.Edge("x", [1, 8, 32])],
                statements: [
                    RawMILProbe.int32Vector("eax", [2]),
                    RawMILProbe.statement(full, "y", "expand_dims(axes=eax,x=x)")
                ]),
            MILCandidate(
                signature: "squeeze(axes=,x=)",
                statements: [
                    RawMILProbe.int32Vector("qax", [2]),
                    RawMILProbe.statement([1, 8, 32], "y", "squeeze(axes=qax,x=x)")
                ],
                output: RawMILProbe.Edge("y", [1, 8, 32])),
            MILCandidate(
                signature: "tile(reps=,x=)",
                statements: [
                    RawMILProbe.int32Vector("trp", [1, 2, 1, 1]),
                    RawMILProbe.statement([1, 16, 1, 32], "y", "tile(reps=trp,x=x)")
                ],
                output: RawMILProbe.Edge("y", [1, 16, 1, 32])),
            // Grouped and depthwise 1x1 convolution. The grouped form is what a
            // per-head rotation costs one statement instead of one per head.
            MILCandidate(
                signature: "conv(groups=2) with a [Cout, Cin/2, 1, 1] kernel",
                constraintKey: Self.convolutionKey,
                constants: [
                    RawMILProbe.Constant(
                        "kw", [8, 4, 1, 1], (0 ..< 32).map { Float($0 % 5) / 4 - 0.5 })
                ],
                statements: Self.convolution(groups: 2)),
            MILCandidate(
                signature: "conv(groups=C) with a [Cout, 1, 1, 1] kernel (depthwise)",
                constraintKey: Self.convolutionKey,
                constants: [
                    RawMILProbe.Constant("kw", [8, 1, 1, 1], (0 ..< 8).map { Float($0 % 5) / 4 })
                ],
                statements: Self.convolution(groups: 8)),
            // Argument order is not what the arities are about: this reverses it
            // and compiles.
            MILCandidate(
                signature: "mul(y=,x=) — arguments out of alphabetical order",
                constraintKey: "mul(y=,x=)",
                statements: [RawMILProbe.statement(full, "y", "mul(y=x,x=x)")]),
            MILCandidate(
                signature: "a per-channel constant declared [1, C, 1, 1]",
                constraintKey: "a constant declared [1, C, 1, 1] or [C, 1, 1]",
                constants: [
                    RawMILProbe.Constant("gm", [1, 8, 1, 1], (0 ..< 8).map { Float($0) / 8 + 0.5 })
                ],
                statements: [RawMILProbe.statement(full, "y", "mul(x=x,y=gm)")]),
            // A whole cos/sin table can be compiled in, for a region whose
            // positions are fixed. Not what the rope lowering does — positions
            // change per token — but it bounds what a constant may be.
            MILCandidate(
                signature: "a compiled-in constant declared [1, C, 1, S]",
                constraintKey: "a constant declared [1, C, 1, S]",
                constants: [
                    RawMILProbe.Constant("tb", full, (0 ..< 256).map { Float($0 % 5) / 4 })
                ],
                statements: [RawMILProbe.statement(full, "y", "mul(x=x,y=tb)")])
        ]
    }

    /// Spellings whose acceptance varies by ANE generation / OS build (refused on M1/M2 26A5388g, accepted on M3 26B131).
    static var generationDependent: [MILCandidate] {
        [
            MILCandidate(
                signature: "sin(x=)",
                statements: [RawMILProbe.statement(full, "y", "sin(x=x)")]),
            MILCandidate(
                signature: "cos(x=)",
                statements: [RawMILProbe.statement(full, "y", "cos(x=x)")])
        ]
    }

    /// Spellings the compiler refuses across all tested Apple Silicon generations, with the arity that was tried.
    static var rejected: [MILCandidate] {
        [
            MILCandidate(
                signature: "neg(x=)",
                statements: [RawMILProbe.statement(full, "y", "neg(x=x)")]),
            MILCandidate(
                signature: "log(x=)",
                statements: [RawMILProbe.statement(full, "y", "log(x=x)")]),
            MILCandidate(
                signature: "rsqrt(x=)",
                statements: [RawMILProbe.statement(full, "y", "rsqrt(x=x)")]),
            MILCandidate(
                signature: "sqrt(epsilon=,x=)",
                statements: [
                    RawMILProbe.scalar("fp32", "seps", "0.00001"),
                    RawMILProbe.statement(full, "y", "sqrt(epsilon=seps,x=x)")
                ]),
            MILCandidate(
                signature: "gather(axis=,indices=,x=)",
                statements: [
                    RawMILProbe.scalar("int32", "gax", "1"),
                    RawMILProbe.int32Vector("gix", [4, 5, 6, 7, 0, 1, 2, 3]),
                    RawMILProbe.statement(full, "y", "gather(axis=gax,indices=gix,x=x)")
                ]),
            MILCandidate(
                signature: "gather(axis=,batch_dims=,indices=,validate_indices=,x=)",
                statements: [
                    RawMILProbe.scalar("int32", "gax", "1"),
                    RawMILProbe.scalar("int32", "gbd", "0"),
                    RawMILProbe.scalar("bool", "gvi", "false"),
                    RawMILProbe.int32Vector("gix", [4, 5, 6, 7, 0, 1, 2, 3]),
                    RawMILProbe.statement(
                        full, "y",
                        "gather(axis=gax,batch_dims=gbd,indices=gix,validate_indices=gvi,x=x)")
                ]),
            MILCandidate(
                signature: "gather_along_axis(axis=,indices=,x=)",
                statements: [
                    RawMILProbe.scalar("int32", "gax", "1"),
                    RawMILProbe.int32Vector("gix", [4, 5, 6, 7, 0, 1, 2, 3]),
                    RawMILProbe.statement(
                        full, "y", "gather_along_axis(axis=gax,indices=gix,x=x)")
                ]),
            MILCandidate(
                signature: "band_part(lower=,upper=,x=)",
                statements: [
                    RawMILProbe.scalar("int32", "blo", "-1"),
                    RawMILProbe.scalar("int32", "bup", "0"),
                    RawMILProbe.statement(full, "y", "band_part(lower=blo,upper=bup,x=x)")
                ]),
            MILCandidate(
                signature: "concat(axis=,values=) — without interleave",
                constraintKey: "concat(axis=,values=)",
                statements: [
                    RawMILProbe.scalar("int32", "cax", "1"),
                    RawMILProbe.statement([1, 16, 1, 32], "y", "concat(axis=cax,values=(x, x))")
                ],
                output: RawMILProbe.Edge("y", [1, 16, 1, 32])),
            MILCandidate(
                signature: "layer_norm(axes=,epsilon=,gamma=,x=) with gamma [1, C, 1, 1]",
                constraintKey: "layer_norm(gamma=)",
                constants: [
                    RawMILProbe.Constant("gm", [1, 8, 1, 1], (0 ..< 8).map { Float($0) / 8 + 0.5 })
                ],
                statements: [
                    RawMILProbe.int32Vector("nax", [1]),
                    RawMILProbe.scalar("fp32", "neps", "0.00001"),
                    RawMILProbe.statement(
                        full, "y", "layer_norm(axes=nax,epsilon=neps,gamma=gm,x=x)")
                ]),
            MILCandidate(
                signature: "layer_norm(axes=,epsilon=,gamma=,x=) with gamma [C]",
                constraintKey: "layer_norm(gamma=)",
                constants: [
                    RawMILProbe.Constant("gm", [8], (0 ..< 8).map { Float($0) / 8 + 0.5 })
                ],
                statements: [
                    RawMILProbe.int32Vector("nax", [1]),
                    RawMILProbe.scalar("fp32", "neps", "0.00001"),
                    RawMILProbe.statement(
                        full, "y", "layer_norm(axes=nax,epsilon=neps,gamma=gm,x=x)")
                ]),
            MILCandidate(
                signature: "matmul(transpose_x=,transpose_y=,x=,y=) with a rank-4 operand",
                constraintKey: "matmul with a rank-4 operand",
                constants: [
                    RawMILProbe.Constant("wm", [1, 8, 1, 8], (0 ..< 64).map { Float($0 % 3) - 1 })
                ],
                statements: [
                    RawMILProbe.scalar("bool", "mtx", "false"),
                    RawMILProbe.scalar("bool", "mty", "true"),
                    RawMILProbe.statement(
                        full, "y", "matmul(transpose_x=mtx,transpose_y=mty,x=x,y=wm)")
                ]),
            MILCandidate(
                signature: "a per-channel constant declared [1, C]",
                constraintKey: "a constant declared [C] or [1, C]",
                constants: [
                    RawMILProbe.Constant("gm", [1, 8], (0 ..< 8).map { Float($0) / 8 + 0.5 })
                ],
                statements: [RawMILProbe.statement(full, "y", "mul(x=x,y=gm)")])
        ]
    }

    /// The five-line preamble a 1x1 convolution needs, plus the call.
    private static func convolution(groups: Int) -> [String] {
        [
            RawMILProbe.scalar("string", "cpt", "\"valid\""),
            RawMILProbe.int32Vector("csd", [1, 1]),
            RawMILProbe.int32Vector("cpd", [0, 0, 0, 0]),
            RawMILProbe.int32Vector("cdl", [1, 1]),
            RawMILProbe.scalar("int32", "cgp", "\(groups)"),
            RawMILProbe.statement(
                full, "y",
                "conv(dilations=cdl,groups=cgp,pad=cpd,pad_type=cpt,strides=csd,weight=kw,x=x)")
        ]
    }
}
