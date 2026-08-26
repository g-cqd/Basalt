// Which GEMV a folded normalisation turns a projection into, and how.
//
// Split out of `MetalKernel.swift` because it is one subject rather than part of
// a list: the fold that let `rms_norm` stop being a launch produced twelve
// twins, and the staging that removes those twins' eightfold redundancy
// produces eight more. Each mapping is a table someone can get wrong silently —
// a normalisation folded into the wrong packing's kernel decodes the right bytes
// into the wrong outputs, which is fluent text and not a failure — so they are
// written down together, next to the tests that check them.

extension MetalKernel {
    /// The index a normalising GEMV takes its gain row at, which the twelve
    /// plain ones do not declare at all.
    static let gemvGainBufferIndex = 7

    /// The same list for this kernel, which for a normalising twin is one longer.
    ///
    /// A gain is bound whether or not the normalisation carries one, for the
    /// reason index 6 always is: the kernel declares it either way. Where there
    /// is none the binding points at the activation, which is why
    /// ``rms_gain(_:_:_:)`` may load from it unconditionally and select
    /// afterwards.
    ///
    /// - Complexity: O(1).
    var placeholderBufferIndices: [Int] {
        normalisesItsActivation
            ? Self.gemvPlaceholderBufferIndices + [Self.gemvGainBufferIndex]
            : Self.gemvPlaceholderBufferIndices
    }

    /// The twin of this GEMV that evaluates its operand's normalisation, or
    /// `nil` for every other kernel.
    ///
    /// **Stated as a mapping rather than derived from the name.** A
    /// normalisation folded into the wrong packing's kernel would decode the
    /// right bytes into the wrong outputs — fluent text, not a failure — so the
    /// pair is written down and ``MetalNormalisedGEMVTests`` checks both halves:
    /// that every plain GEMV has a twin, and that each twin agrees with
    /// `rms_norm` followed by *its own* plain form on the device, bit for bit.
    ///
    /// - Complexity: O(1).
    var normalising: MetalKernel? {
        switch self {
        case .gemvQ4_0: .gemvQ4_0Normalising
        case .gemvQ4_1: .gemvQ4_1Normalising
        case .gemvQ5_0: .gemvQ5_0Normalising
        case .gemvQ5_1: .gemvQ5_1Normalising
        case .gemvQ8_0: .gemvQ8_0Normalising
        case .gemvQ4_K: .gemvQ4_KNormalising
        case .gemvQ5_K: .gemvQ5_KNormalising
        case .gemvQ6_K: .gemvQ6_KNormalising
        case .gemvMLX4: .gemvMLX4Normalising
        case .gemvMLX4OneRow: .gemvMLX4OneRowNormalising
        case .gemvMLX8: .gemvMLX8Normalising
        case .gemvFloat16: .gemvFloat16Normalising
        case .gemvFloat32: .gemvFloat32Normalising
        default: nil
        }
    }

    /// Whether turning this GEMV into its twin is worth the launch and the
    /// barrier that buys.
    ///
    /// **Five of a block's seven projections take the twin, and on four packings
    /// that is a loss the fold's own accounting could not see.**
    /// ``MetalGraphFusion/Fold/Kind/normalisedProjection`` was priced as every
    /// other fold is — a launch removed, a value no longer written — and those
    /// are both real. What it also does is change the *kernel*: a twin has to
    /// read the whole activation row and reduce it before its first weight load
    /// can issue, and whether that reduction is hidden depends on what the
    /// packing was bound by.
    ///
    /// Measured in the engine, two whole regions compiled from one checkpoint
    /// and submitted alternately, minima over nine passes at 800 cached
    /// positions. **Below one means the region that did *not* fold is faster**:
    ///
    ///     Q4_0   0.848     Q4_K   0.938     Q6_K   0.996     f16    0.999
    ///     MLX4   0.887     Q5_K   0.941     Q8_0   1.024
    ///
    ///     Q8_0 again, on the two architectures that are Q8_0 throughout:
    ///     Qwen2.5-0.5B 0.995      Qwen3-0.6B 0.995
    ///
    /// The fingerprint is the one ``stagedNormalising`` already found and it is
    /// the same mechanism read from the other end: the twin's prologue competes
    /// for *issue slots*, so it costs where the decoder is busy — Q4_0, the
    /// K-quants, MLX four-bit — and vanishes where the kernel is sitting on the
    /// memory roof waiting for DRAM, which is Q8_0 and fp16. Q6_K is the
    /// exception that confirms the size of the effect rather than its direction:
    /// its decoder is the busiest of all, and it reads as a wash because the
    /// dispatch and barrier the fold saves are worth as much as the prologue it
    /// costs.
    ///
    /// Q4_1, Q5_0 and Q5_1 have no checkpoint in the benchmark set and follow
    /// Q4_0 on structure, exactly as they do above: they are Q4_0 with a bias or
    /// a fifth bit, decoded by the same loop, and `GPURoof`'s `norm` mode puts
    /// Q5_0's twin at 1.28–1.35× the plain kernel against Q4_0's 1.28–1.58×.
    /// MLX eight-bit follows Q8_0 for the same reason it took one row a
    /// simdgroup where MLX four-bit took four: it is already at the roof.
    ///
    /// - Complexity: O(1).
    var normalisingFoldPays: Bool {
        switch self {
        case .gemvQ4_0, .gemvQ4_1, .gemvQ5_0, .gemvQ5_1, .gemvQ4_K, .gemvQ5_K, .gemvMLX4,
            .gemvMLX4OneRow:
            false
        default: true
        }
    }

    /// Whether this kernel normalises the activation it reads, and so declares
    /// ``gemvGainBufferIndex``.
    ///
    /// - Complexity: O(*kernels*), at compile time only.
    var normalisesItsActivation: Bool {
        Self.normalisingKernels.contains(self)
    }

    /// Every twin ``normalising`` names and every staged form
    /// ``stagedNormalising`` names, built once.
    ///
    /// **The staged forms belong in this set and leaving them out would be a
    /// live bug rather than an untidiness.** What the set decides is whether a
    /// kernel declares a gain at ``gemvGainBufferIndex``, and a staged form
    /// declares one exactly as the twin it replaces does — so omitting it would
    /// leave index 7 unbound on a kernel that reads it, which Metal defines as
    /// undefined rather than as zero.
    private static let normalisingKernels: Set<MetalKernel> = Set(
        MetalKernel.allCases.compactMap(\.normalising)
            + MetalKernel.allCases.compactMap(\.stagedNormalising))

    // MARK: - Staging the normalised row

    /// The form of this normalising twin that applies the normalisation once per
    /// threadgroup rather than once per simdgroup, or `nil` where there is none.
    ///
    /// **Seven of the twelve twins have one, and the five that do not are a
    /// finding rather than an omission.** Staging only pays where the kernel is
    /// *decoder*-bound: the redundant work it removes is operand loads and two
    /// multiplies per element, and a kernel already sitting on the memory roof
    /// has no issue slots to give back. Measured on an M1 at the shapes a decode
    /// step runs, one kernel at a time over cold weights, the staged form
    /// against the shipping twin:
    ///
    ///     columns   Q4_0    Q5_0    Q4_K    Q5_K    Q6_K    Q8_0
    ///     576       1.092   1.066   -       -       -       0.996
    ///     896       1.092   1.060   -       -       -       1.004
    ///     1536      1.057   1.058   1.083   1.034   1.069   0.990
    ///
    /// Q8_0 is the control and reads as a wash at every width — the same
    /// fingerprint the fold itself left, largest where the decoder is busiest
    /// and absent where the kernel is already memory-bound. fp16 sits further
    /// onto the roof than Q8_0 does (63.6 GB/s of 62.4 for a plain read), so
    /// there is less than nothing there. Q4_1 and Q5_1 have no checkpoint in the
    /// benchmark set and are included on structure rather than on a measurement:
    /// they are Q4_0 and Q5_0 with a bias, decoded by the same loop.
    ///
    /// **Q8_0 had a staged form and it was taken out on the engine's own
    /// evidence.** One kernel at a time it reads as parity; inside a compiled
    /// region it is a small loss. Two BasaltRun binaries differing in nothing
    /// else, interleaved pass by pass with the order alternating, minima over
    /// eight passes:
    ///
    ///     Qwen2.5-0.5B Q8_0    device 11.863 ms staged / 11.653 twin = 1.018
    ///     SmolLM2 Q4_0         device  4.164 ms staged /  4.240 twin = 0.982
    ///
    /// Qwen2.5 and Qwen3 are Q8_0 throughout, so a rule that staged Q8_0 cost
    /// them 1.8% of device time to buy nothing. With the form removed the same
    /// comparison on Qwen2.5 returns 1.002, which is the noise floor of the
    /// experiment, and Q4_0 keeps its 0.981.
    ///
    /// - Complexity: O(1).
    var stagedNormalising: MetalKernel? {
        switch self {
        case .gemvQ4_0Normalising: .gemvQ4_0Staged
        case .gemvQ4_1Normalising: .gemvQ4_1Staged
        case .gemvQ5_0Normalising: .gemvQ5_0Staged
        case .gemvQ5_1Normalising: .gemvQ5_1Staged
        case .gemvQ4_KNormalising: .gemvQ4_KStaged
        case .gemvQ5_KNormalising: .gemvQ5_KStaged
        case .gemvQ6_KNormalising: .gemvQ6_KStaged
        default: nil
        }
    }

    /// Whether this kernel reads its operand out of threadgroup memory, and so
    /// needs a dynamic length set before it is dispatched.
    ///
    /// - Complexity: O(*kernels*), at compile time only.
    var stagesItsActivation: Bool { Self.stagedKernels.contains(self) }

    /// Every kernel ``stagedNormalising`` names, built once.
    private static let stagedKernels: Set<MetalKernel> = Set(
        MetalKernel.allCases.compactMap(\.stagedNormalising))

    /// The widest operand worth staging, in bytes of threadgroup memory.
    ///
    /// **This is an occupancy limit and not a correctness one.** The M1 gives a
    /// threadgroup 32 KB, and `columns * 4` bytes of it decides how many
    /// threadgroups a core can hold at once — thirteen at 576 columns, five at
    /// 1536, two at 3072, one at 4864. Past about 8 KB the memory system no
    /// longer has enough in flight to cover its own latency and the staged form
    /// loses badly: measured 0.85x at 3072 columns and 0.76x at 4864, against
    /// 1.06x at 1536. Six kilobytes is the last width where every packing
    /// measured at or above parity.
    ///
    /// It is rarely the binding constraint in practice, and that is worth
    /// stating because it explains why so blunt a rule is enough: the one wide
    /// operand in a transformer block belongs to the down projection, which
    /// consumes a gated activation and normalises nothing. Every *normalising*
    /// GEMV in the three checkpoints this engine is measured on is under four
    /// kilobytes — SmolLM2 at 576 columns, Qwen2.5 at 896, Qwen3 at 1024.
    static let stagedNormalisingByteLimit = 6144
}
