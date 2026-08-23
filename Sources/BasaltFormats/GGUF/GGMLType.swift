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
/// The i-quants (`IQ2_XXS` through `IQ4_XS`) are deliberately absent. They
/// depend on lookup tables of learned lattice points, they are slower to decode
/// than the K-quants, and their value is at bit rates below 3 — which on a
/// 16 GiB machine means a model large enough that the KV cache is the binding
/// constraint anyway.
public enum GGMLType: Sendable, Hashable {
    case f32
    case f16
    case bf16
    case q4_0
    case q4_1
    case q5_0
    case q5_1
    case q8_0
    case q4_K
    case q5_K
    case q6_K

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
        case 12: self = .q4_K
        case 13: self = .q5_K
        case 14: self = .q6_K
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
    /// The i-quants are absent by choice, not oversight: they need lookup
    /// tables of learned lattice points, they decode more slowly than the
    /// K-quants, and their advantage appears below 3 bits per weight — a rate
    /// at which, on a 16 GiB machine, the KV cache binds before the weights do.
    private static let knownSizes: [UInt32: (String, Int, Int)] = [
        9: ("ggml_type 9 (Q8_1)", 32, 36),
        10: ("ggml_type 10 (Q2_K)", 256, 84),
        11: ("ggml_type 11 (Q3_K)", 256, 110),
        15: ("ggml_type 15 (Q8_K)", 256, 292),
        16: ("ggml_type 16 (IQ2_XXS)", 256, 66),
        17: ("ggml_type 17 (IQ2_XS)", 256, 74),
        18: ("ggml_type 18 (IQ3_XXS)", 256, 98),
        19: ("ggml_type 19 (IQ1_S)", 256, 50),
        20: ("ggml_type 20 (IQ4_NL)", 32, 18),
        21: ("ggml_type 21 (IQ3_S)", 256, 110),
        22: ("ggml_type 22 (IQ2_S)", 256, 82),
        23: ("ggml_type 23 (IQ4_XS)", 256, 136),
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
        case .q4_K: 12
        case .q5_K: 13
        case .q6_K: 14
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
        case .q4_K: .q4_K
        case .q5_K: .q5_K
        case .q6_K: .q6_K
        case .known(_, let name, let elements, let bytes):
            .opaque(name: name, blockElementCount: elements, blockByteCount: bytes)
        case .unknown(let raw):
            throw EngineError.unsupportedQuantisation("ggml_type \(raw) has no known block size")
        }
    }
}
