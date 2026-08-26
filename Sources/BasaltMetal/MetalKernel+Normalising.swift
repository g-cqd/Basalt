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
        case .gemvMLX8: .gemvMLX8Normalising
        case .gemvFloat16: .gemvFloat16Normalising
        case .gemvFloat32: .gemvFloat32Normalising
        default: nil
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
    /// **Eight of the twelve twins have one, and the four that do not are a
    /// finding rather than an omission.** The two fp16/fp32 twins and the two
    /// MLX twins are left alone because staging only pays where the kernel is
    /// *decoder*-bound: the redundant work it removes is operand loads and two
    /// multiplies per element, and a kernel already sitting on the memory roof
    /// has no issue slots to give back. Measured on an M1 at the shapes a decode
    /// step runs, the staged form against the shipping twin:
    ///
    ///     columns   Q4_0    Q5_0    Q4_K    Q5_K    Q6_K    Q8_0
    ///     576       1.092   1.066   -       -       -       0.996
    ///     896       1.092   1.060   -       -       -       1.004
    ///     1536      1.057   1.058   1.083   1.034   1.069   0.990
    ///
    /// Q8_0 is the control and reads as a wash at every width, which is the same
    /// fingerprint the fold itself left — largest where the decoder is busiest,
    /// absent where the kernel is already memory-bound. fp16 sits further onto
    /// the roof than Q8_0 does (63.6 GB/s of 62.4 for a plain read), so there is
    /// less than nothing there, and a kernel that cannot pay for itself is a
    /// kernel that still has to be kept correct.
    ///
    /// Q8_0 *is* here despite reading as a wash, because Qwen2.5 and Qwen3 are
    /// Q8_0 checkpoints and excluding it would mean the rule had a packing in it
    /// as well as a width. One table is easier to keep true than two.
    ///
    /// - Complexity: O(1).
    var stagedNormalising: MetalKernel? {
        switch self {
        case .gemvQ4_0Normalising: .gemvQ4_0Staged
        case .gemvQ4_1Normalising: .gemvQ4_1Staged
        case .gemvQ5_0Normalising: .gemvQ5_0Staged
        case .gemvQ5_1Normalising: .gemvQ5_1Staged
        case .gemvQ8_0Normalising: .gemvQ8_0Staged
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
