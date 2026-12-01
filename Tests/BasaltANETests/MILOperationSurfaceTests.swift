import BasaltCore
import Testing

@testable import BasaltANE

/// What the on-device compiler actually accepts, re-measured on the machine.
///
/// **Why this suite exists rather than a comment.** Every constraint this
/// backend encodes was found by compiling something and reading a six-word
/// diagnostic, and the constraints are specific to one OS build. Written down as
/// prose they rot silently; written down as this, the next build says which of
/// them moved in about a second per spelling.
///
/// It also exists because the prose was wrong. The inherited notes record
/// `slice_by_index` as rejected and name it as the reason ``GraphOperation/rope``
/// could not be lowered. It is not rejected. Neither is `clip`. The pattern is
/// the one already found once for `rsqrt` and recorded there as a warning: the op
/// is present and the *arity* was wrong, and the compiler answers a missing
/// required argument with exactly the same message as a missing op.
///
/// Three ops here differ from a rejected spelling by one argument:
/// `rsqrt(epsilon=,x=)` compiles where `rsqrt(x=)` does not, `log(epsilon=,x=)`
/// where `log(x=)` does not, and `concat(axis=,interleave=,values=)` where
/// `concat(axis=,values=)` does not. In the other direction `sqrt(x=)` compiles
/// and `sqrt(epsilon=,x=)` does not, so it is not a rule about epsilons — it is
/// the signature, one op at a time.
@Suite("MIL operation surface")
struct MILOperationSurfaceTests {
    @Test(.enabled(if: ANERuntime.isAvailable), arguments: MILCandidate.accepted)
    func `each accepted spelling compiles and evaluates`(candidate: MILCandidate) throws {
        let outcome = try candidate.probe()
        #expect(outcome.values != nil, "\(candidate.signature) was refused: \(outcome)")
    }

    @Test func `every spelling this suite probes is written down in the constraints`() throws {
        // The two are maintained separately on purpose — one is what the machine
        // said, the other is what a reader of the backend is told — so they are
        // compared rather than derived from each other. Guarded in one direction:
        // every probed spelling must appear, and must appear on the side the
        // machine put it. A constraint entry with no probe is a claim this suite
        // does not cover, which is why the entries are signatures and not names.
        for candidate in MILCandidate.accepted {
            #expect(
                ANEGraphConstraints.acceptedOperations[candidate.recordedAs] != nil,
                "\(candidate.signature) compiles, but nothing records \(candidate.recordedAs)")
            #expect(
                ANEGraphConstraints.rejectedOperations[candidate.recordedAs] == nil,
                "\(candidate.recordedAs) compiles and is recorded as rejected")
        }
        for candidate in MILCandidate.rejected {
            #expect(
                ANEGraphConstraints.rejectedOperations[candidate.recordedAs] != nil,
                "\(candidate.signature) is refused, but nothing records \(candidate.recordedAs)")
        }
        for candidate in MILCandidate.generationDependent {
            #expect(
                ANEGraphConstraints.generationDependentOperations[candidate.recordedAs] != nil,
                "\(candidate.signature) is generation-dependent, but nothing records \(candidate.recordedAs)")
        }
        // The four the prior notes had on the wrong side, named so that putting
        // any of them back is a failing test rather than a quiet regression —
        // and so that the one that cost the most, `slice_by_index`, cannot be
        // used to justify giving up on rope a third time.
        for signature in [
            "slice_by_index(begin=,end=,x=)", "clip(alpha=,beta=,x=)", "sqrt(x=)",
            "rsqrt(epsilon=,x=)"
        ] {
            #expect(ANEGraphConstraints.acceptedOperations[signature] != nil)
            #expect(ANEGraphConstraints.rejectedOperations[signature] == nil)
        }
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: MILCandidate.rejected)
    func `each rejected spelling fails at compile, not inside a token`(
        candidate: MILCandidate
    ) throws {
        // Failing at compile is the good case: it happens at model load, names
        // the region, and the planner turns it into a split. A spelling that
        // compiled and then failed at evaluate would be met for the first time
        // inside a token, which is what `[1, C, S, 1]` does and why the layout
        // check exists.
        let outcome = try candidate.probe()
        #expect(!outcome.compiles, "\(candidate.signature) was accepted after all: \(outcome)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: MILCandidate.generationDependent)
    func `generation-dependent spellings either fail at compile or evaluate cleanly`(
        candidate: MILCandidate
    ) throws {
        // Never compile-then-crash at evaluate: either the compiler refuses (M1/M2) or it evaluates cleanly (M3+).
        let outcome = try candidate.probe()
        if outcome.compiles {
            #expect(outcome.values != nil, "\(candidate.signature) compiled but failed to evaluate: \(outcome)")
        }
    }

    // MARK: - The corrections, checked numerically

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `slice_by_index returns the elements it names, on both axes`() throws {
        // The op the inherited notes call "rejected, which is what blocks a rope
        // composition". It is accepted, and it is exact.
        let values = RawMILProbe.ramp(8 * 32)
        let channels = try RawMILProbe.run(
            statements: [
                RawMILProbe.int32Vector("sbg", [0, 2, 0, 0]),
                RawMILProbe.int32Vector("sen", [1, 6, 1, 32]),
                RawMILProbe.statement([1, 4, 1, 32], "y", "slice_by_index(begin=sbg,end=sen,x=x)")
            ],
            inputs: [RawMILProbe.Edge("x", [1, 8, 1, 32], values: values)],
            outputs: [RawMILProbe.Edge("y", [1, 4, 1, 32])])
        #expect(
            RawMILProbe.worstError(
                try #require(channels.values?["y"]), Array(values[(2 * 32) ..< (6 * 32)])) == 0)

        // And on the innermost axis, which is the one padded to a 64-byte row
        // stride — so a slice there is also a check that the padding is not
        // being read back as data.
        let sequence = try RawMILProbe.run(
            statements: [
                RawMILProbe.int32Vector("sbg", [0, 0, 0, 8]),
                RawMILProbe.int32Vector("sen", [1, 8, 1, 24]),
                RawMILProbe.statement([1, 8, 1, 16], "y", "slice_by_index(begin=sbg,end=sen,x=x)")
            ],
            inputs: [RawMILProbe.Edge("x", [1, 8, 1, 32], values: values)],
            outputs: [RawMILProbe.Edge("y", [1, 8, 1, 16])])
        var expected: [Float] = []
        for channel in 0 ..< 8 { expected += values[(channel * 32 + 8) ..< (channel * 32 + 24)] }
        #expect(RawMILProbe.worstError(try #require(sequence.values?["y"]), expected) == 0)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `clip clamps to both bounds, so relu6 is not the only clamp available`() throws {
        let values = RawMILProbe.ramp(8 * 32)
        let outcome = try RawMILProbe.run(
            statements: [
                RawMILProbe.scalar("fp16", "clo", "-0.5"),
                RawMILProbe.scalar("fp16", "chi", "0.75"),
                RawMILProbe.statement(MILCandidate.full, "y", "clip(alpha=clo,beta=chi,x=x)")
            ],
            inputs: [RawMILProbe.Edge("x", MILCandidate.full, values: values)],
            outputs: [RawMILProbe.Edge("y", MILCandidate.full)])
        let expected = values.map { Swift.min(Swift.max($0, -0.5), 0.75) }
        #expect(RawMILProbe.worstError(try #require(outcome.values?["y"]), expected) == 0)
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `concat joins on the channel axis when it is told whether to interleave`() throws {
        let values = RawMILProbe.ramp(8 * 32)
        let outcome = try RawMILProbe.run(
            statements: [
                RawMILProbe.scalar("int32", "cax", "1"),
                RawMILProbe.scalar("bool", "cil", "false"),
                RawMILProbe.statement(
                    [1, 16, 1, 32], "y", "concat(axis=cax,interleave=cil,values=(x, x))")
            ],
            inputs: [RawMILProbe.Edge("x", MILCandidate.full, values: values)],
            outputs: [RawMILProbe.Edge("y", [1, 16, 1, 32])])
        #expect(RawMILProbe.worstError(try #require(outcome.values?["y"]), values + values) == 0)
    }

    // MARK: - Rotary embedding, which is what all of this was for

    /// Largest tolerated disagreement, as a fraction of the output's range.
    ///
    /// Every edge is fp16, whose relative epsilon is 2⁻¹¹ ≈ 4.9e-4. A rope is
    /// two multiplies and an add deep, so 3e-3 is about six times the floor and
    /// the measured worst across every shape below is 1.1e-3.
    static let tolerance = 3e-3

    /// `out = x·cos + (P·x)·sin`, with `P` the rotation as a **grouped** 1x1
    /// convolution kernel — one statement however many heads there are.
    ///
    /// - Returns: the worst error against the CPU definition.
    private func convolutionRope(
        headDimension: Int, heads: Int, sequence: Int, positions: [Int],
        pairing: RotaryPairing, theta: Float = 10000
    ) throws -> Double {
        let channels = headDimension * heads
        let shape = [1, channels, 1, sequence]
        let block = RotaryFixture.rotation(headDimension: headDimension, pairing: pairing)
        var kernel: [Float] = []
        for _ in 0 ..< heads { kernel += block }
        let values = RawMILProbe.ramp(channels * sequence)
        let tables = RotaryFixture.tables(
            headDimension: headDimension, heads: heads, positions: positions, theta: theta,
            pairing: pairing)
        let outcome = try RawMILProbe.run(
            statements: [
                RawMILProbe.scalar("string", "cpt", "\"valid\""),
                RawMILProbe.int32Vector("csd", [1, 1]),
                RawMILProbe.int32Vector("cpd", [0, 0, 0, 0]),
                RawMILProbe.scalar("int32", "cgp", "\(heads)"),
                RawMILProbe.statement(
                    shape, "rot",
                    "conv(dilations=csd,groups=cgp,pad=cpd,pad_type=cpt,strides=csd,weight=pm,x=x)"),
                RawMILProbe.statement(shape, "ta", "mul(x=x,y=rcos)"),
                RawMILProbe.statement(shape, "tb", "mul(x=rot,y=rsin)"),
                RawMILProbe.statement(shape, "y", "add(x=ta,y=tb)")
            ],
            inputs: [
                RawMILProbe.Edge("x", shape, values: values),
                RawMILProbe.Edge("rcos", shape, values: tables.cosines),
                RawMILProbe.Edge("rsin", shape, values: tables.sines)
            ],
            outputs: [RawMILProbe.Edge("y", shape)],
            constants: [
                RawMILProbe.Constant("pm", [channels, headDimension, 1, 1], kernel)
            ])
        let expected = RotaryFixture.rope(
            values, headDimension: headDimension, heads: heads, sequence: sequence,
            positions: positions, theta: theta, pairing: pairing)
        guard let produced = outcome.values?["y"] else {
            Issue.record("the convolution rope was refused: \(outcome)")
            return .infinity
        }
        return RawMILProbe.worstError(produced, expected)
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: [RotaryPairing.halved, .interleaved])
    func `a rope built from a constant rotation kernel matches the definition`(
        pairing: RotaryPairing
    ) throws {
        // One head, the simplest case: the kernel is the whole [C, C] map.
        let error = try convolutionRope(
            headDimension: 64, heads: 1, sequence: 16, positions: Array(0 ..< 16), pairing: pairing)
        #expect(error < Self.tolerance, "\(pairing.rawValue) drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: [RotaryPairing.halved, .interleaved])
    func `a grouped kernel rotates every head independently`(pairing: RotaryPairing) throws {
        // The form that makes this affordable. Dense, the kernel for a 4096-wide
        // activation would be 32 MiB; grouped by head it is 1 MiB, because every
        // head rotates the same way and `groups` says so.
        let error = try convolutionRope(
            headDimension: 128, heads: 8, sequence: 4, positions: Array(0 ..< 4), pairing: pairing)
        #expect(error < Self.tolerance, "\(pairing.rawValue) drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable), arguments: [1, 3, 16])
    func `the rope holds at decode width, where the row stride diverges`(
        sequence: Int
    ) throws {
        // S = 1 is the shape a decode step spends its life in and the one where
        // the padded 64-byte row stride and the dense layout disagree. Positions
        // are non-contiguous, because a cache with eviction does not produce
        // contiguous ones.
        let positions = (0 ..< sequence).map { 37 + $0 * 5 }
        let error = try convolutionRope(
            headDimension: 128, heads: 4, sequence: sequence, positions: positions,
            pairing: .halved)
        #expect(error < Self.tolerance, "S=\(sequence) drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `the constant-free rope also works, and is why the kernel form was chosen`() throws {
        // `rotate_half` spelled structurally: slice the halves, negate one by
        // multiplying, concatenate back. It is correct and costs no resident
        // bytes at all — but it needs two slices, a multiply and a concat
        // operand *per head*, where the grouped kernel needs one statement for
        // any number of heads. At 32 heads that is 97 statements against 1.
        let (headDimension, heads, sequence) = (64, 1, 16)
        let channels = headDimension * heads
        let shape = [1, channels, 1, sequence]
        let halfShape = [1, channels / 2, 1, sequence]
        let values = RawMILProbe.ramp(channels * sequence)
        let positions = Array(0 ..< sequence)
        let tables = RotaryFixture.tables(
            headDimension: headDimension, heads: heads, positions: positions, theta: 10000,
            pairing: .halved)
        let outcome = try RawMILProbe.run(
            statements: [
                RawMILProbe.scalar("fp16", "mone", "-1.0"),
                RawMILProbe.scalar("int32", "cax", "1"),
                RawMILProbe.scalar("bool", "cil", "false"),
                RawMILProbe.int32Vector("sb0", [0, 0, 0, 0]),
                RawMILProbe.int32Vector("se0", [1, channels / 2, 1, sequence]),
                RawMILProbe.int32Vector("sb1", [0, channels / 2, 0, 0]),
                RawMILProbe.int32Vector("se1", [1, channels, 1, sequence]),
                RawMILProbe.statement(halfShape, "lo", "slice_by_index(begin=sb0,end=se0,x=x)"),
                RawMILProbe.statement(halfShape, "hi", "slice_by_index(begin=sb1,end=se1,x=x)"),
                RawMILProbe.statement(halfShape, "nhi", "mul(x=hi,y=mone)"),
                RawMILProbe.statement(
                    shape, "rot", "concat(axis=cax,interleave=cil,values=(nhi, lo))"),
                RawMILProbe.statement(shape, "ta", "mul(x=x,y=rcos)"),
                RawMILProbe.statement(shape, "tb", "mul(x=rot,y=rsin)"),
                RawMILProbe.statement(shape, "y", "add(x=ta,y=tb)")
            ],
            inputs: [
                RawMILProbe.Edge("x", shape, values: values),
                RawMILProbe.Edge("rcos", shape, values: tables.cosines),
                RawMILProbe.Edge("rsin", shape, values: tables.sines)
            ],
            outputs: [RawMILProbe.Edge("y", shape)])
        let expected = RotaryFixture.rope(
            values, headDimension: headDimension, heads: heads, sequence: sequence,
            positions: positions, theta: 10000, pairing: .halved)
        let error = RawMILProbe.worstError(try #require(outcome.values?["y"]), expected)
        #expect(error < Self.tolerance, "the slice/concat rope drifted by \(error)")
    }

    @Test(.enabled(if: ANERuntime.isAvailable))
    func `the rotation also works as a rank-2 matmul, for a region shaped that way`() throws {
        // `matmul` refuses a rank-4 operand, so this form cannot serve a
        // [1, C, 1, S] activation — but a genuinely two-dimensional region can
        // use it, and it establishes that the constant matrix itself is right
        // independently of the convolution.
        let (channels, tokens) = (64, 16)
        let shape = [tokens, channels]
        let matrix = RotaryFixture.rotation(headDimension: channels, pairing: .halved)
        let positions = Array(0 ..< tokens)
        let tables = RotaryFixture.tables(
            headDimension: channels, heads: 1, positions: positions, theta: 10000,
            pairing: .halved)
        // This layout is [token][channel]; the tables are built channel-major.
        func transposed(_ values: [Float]) -> [Float] {
            var result = [Float](repeating: 0, count: values.count)
            for channel in 0 ..< channels {
                for token in 0 ..< tokens {
                    result[token * channels + channel] = values[channel * tokens + token]
                }
            }
            return result
        }
        let values = RawMILProbe.ramp(channels * tokens)
        let outcome = try RawMILProbe.run(
            statements: [
                RawMILProbe.scalar("bool", "mtx", "false"),
                RawMILProbe.scalar("bool", "mty", "true"),
                RawMILProbe.statement(
                    shape, "rot", "matmul(transpose_x=mtx,transpose_y=mty,x=x,y=pm)"),
                RawMILProbe.statement(shape, "ta", "mul(x=x,y=rcos)"),
                RawMILProbe.statement(shape, "tb", "mul(x=rot,y=rsin)"),
                RawMILProbe.statement(shape, "y", "add(x=ta,y=tb)")
            ],
            inputs: [
                RawMILProbe.Edge("x", shape, values: values),
                RawMILProbe.Edge("rcos", shape, values: transposed(tables.cosines)),
                RawMILProbe.Edge("rsin", shape, values: transposed(tables.sines))
            ],
            outputs: [RawMILProbe.Edge("y", shape)],
            constants: [RawMILProbe.Constant("pm", [channels, channels], matrix)])
        var channelMajor = [Float](repeating: 0, count: values.count)
        for channel in 0 ..< channels {
            for token in 0 ..< tokens {
                channelMajor[channel * tokens + token] = values[token * channels + channel]
            }
        }
        let expected = transposed(
            RotaryFixture.rope(
                channelMajor, headDimension: channels, heads: 1, sequence: tokens,
                positions: positions, theta: 10000, pairing: .halved))
        let error = RawMILProbe.worstError(try #require(outcome.values?["y"]), expected)
        #expect(error < Self.tolerance, "the matmul rope drifted by \(error)")
    }
}
