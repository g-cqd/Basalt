import BasaltCore

/// The `ggml_type` tag a GGUF tensor descriptor carries.
///
/// Only the tags this engine can actually decode are named. An unnamed tag is
/// not a parse failure — the header still reads, and a caller may only want the
/// architecture — so the raw value survives in ``GGMLType/unsupported(_:)`` and
/// the failure happens when someone asks for that tensor's weights. A model
/// that uses an unimplemented packing for one tensor and a known one for the
/// rest is then diagnosable rather than opaque.
///
/// Four of the i-quants are here and three are not, and the line between them
/// is which ones a checkpoint on this machine actually contains. `IQ2_S`,
/// `IQ3_XXS`, `IQ3_S` and `IQ4_XS` are the packings an `IQ2_M` mix is built
/// from — the label names a *recipe*, not a `ggml_type`, and no type of that
/// name exists — so a file labelled `IQ2_M` needs all four plus `Q3_K` and
/// `Q4_K` before a single tensor of it can be read. `IQ2_XXS`, `IQ2_XS` and
/// `IQ1_S`/`IQ1_M` remain sized-but-undecoded for the same reason the whole
/// family used to be: nothing here needs them yet, and an unimplemented tag is
/// diagnosable rather than silent.
public enum GGMLType: Sendable, Hashable {
    case f32
    case f16
    case bf16
    case q4_0
    case q4_1
    case q5_0
    case q5_1
    case q8_0
    case q3_K
    case q4_K
    case q5_K
    case q6_K
    case iq3_XXS
    case iq3_S
    case iq2_S
    case iq4_XS

    /// A tag whose block *size* is known but whose decoding is not
    /// implemented — the i-quants and the odd corners of `ggml.h`.
    case known(tag: UInt32, name: String, blockElements: Int, blockBytes: Int)

    /// A tag this build has never heard of.
    case unknown(UInt32)

    /// - Parameter raw: the `ggml_type` enumerator as written in the file.
    ///
    /// The legacy 32-weight types are not optional extras. A file named
    /// `Q4_0` mixes `Q4_1` into its token embedding and a `Q5_K_M` mixes
    /// `Q5_1`, so a loader that implements only the type on the label cannot
    /// read files carrying that label — which is exactly what the first run
    /// against the real fixtures showed.
    public init(raw: UInt32) {
        switch raw {
        case 0: self = .f32
        case 1: self = .f16
        case 2: self = .q4_0
        case 3: self = .q4_1
        case 6: self = .q5_0
        case 7: self = .q5_1
        case 8: self = .q8_0
        case 11: self = .q3_K
        case 12: self = .q4_K
        case 13: self = .q5_K
        case 14: self = .q6_K
        case 18: self = .iq3_XXS
        case 21: self = .iq3_S
        case 22: self = .iq2_S
        case 23: self = .iq4_XS
        case 30: self = .bf16
        default:
            if let (name, elements, bytes) = Self.knownSizes[raw] {
                self = .known(tag: raw, name: name, blockElements: elements, blockBytes: bytes)
            } else {
                self = .unknown(raw)
            }
        }
    }

    /// Block geometry for the types this build can *measure* but not decode.
    ///
    /// Having the sizes is what keeps a file with one exotic tensor loadable:
    /// offsets stay verifiable, every other tensor stays readable, and the
    /// failure moves to the moment someone asks for that tensor's values.
    ///
    /// The remaining i-quants are absent by choice, not oversight: the two-bit
    /// pair and the one-bit pair index lattices this build does not carry, and
    /// no checkpoint here uses them. Sizing them keeps such a file loadable and
    /// moves the failure to whoever asks for that tensor's values.
    private static let knownSizes: [UInt32: (String, Int, Int)] = [
        9: ("ggml_type 9 (Q8_1)", 32, 36),
        10: ("ggml_type 10 (Q2_K)", 256, 84),
        15: ("ggml_type 15 (Q8_K)", 256, 292),
        16: ("ggml_type 16 (IQ2_XXS)", 256, 66),
        17: ("ggml_type 17 (IQ2_XS)", 256, 74),
        19: ("ggml_type 19 (IQ1_S)", 256, 50),
        20: ("ggml_type 20 (IQ4_NL)", 32, 18),
        24: ("ggml_type 24 (I8)", 1, 1),
        25: ("ggml_type 25 (I16)", 1, 2),
        26: ("ggml_type 26 (I32)", 1, 4),
        27: ("ggml_type 27 (I64)", 1, 8),
        28: ("ggml_type 28 (F64)", 1, 8),
        29: ("ggml_type 29 (IQ1_M)", 256, 56),
    ]

    /// The tag as written in the file.
    public var rawTag: UInt32 {
        switch self {
        case .f32: 0
        case .f16: 1
        case .q4_0: 2
        case .q4_1: 3
        case .q5_0: 6
        case .q5_1: 7
        case .q8_0: 8
        case .q3_K: 11
        case .q4_K: 12
        case .q5_K: 13
        case .q6_K: 14
        case .iq3_XXS: 18
        case .iq3_S: 21
        case .iq2_S: 22
        case .iq4_XS: 23
        case .bf16: 30
        case .known(let tag, _, _, _): tag
        case .unknown(let raw): raw
        }
    }

    /// The engine's packing description.
    ///
    /// - Throws: ``EngineError/unsupportedQuantisation(_:)`` only for a tag
    ///   whose *size* is unknown, since without that the file's own offsets
    ///   cannot be checked and nothing after this tensor can be trusted.
    public func quantisation() throws(EngineError) -> QuantisationScheme {
        switch self {
        case .f32: .none(.float32)
        case .f16: .none(.float16)
        case .bf16: .none(.bfloat16)
        case .q4_0: .q4_0
        case .q4_1: .q4_1
        case .q5_0: .q5_0
        case .q5_1: .q5_1
        case .q8_0: .q8_0
        case .q3_K: .q3_K
        case .q4_K: .q4_K
        case .q5_K: .q5_K
        case .q6_K: .q6_K
        case .iq3_XXS: .iq3_XXS
        case .iq3_S: .iq3_S
        case .iq2_S: .iq2_S
        case .iq4_XS: .iq4_XS
        case .known(_, let name, let elements, let bytes):
            .opaque(name: name, blockElementCount: elements, blockByteCount: bytes)
        case .unknown(let raw):
            throw EngineError.unsupportedQuantisation("ggml_type \(raw) has no known block size")
        }
    }
}
