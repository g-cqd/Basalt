public import BasaltCore

/// An unnamed `ggml_type` is not a parse failure — the header still reads — so it survives as ``GGMLType/unknown(_:)`` and decoding fails only when that tensor's weights are read.
/// `IQ2_M` names a recipe, not a `ggml_type`: decoding it needs `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q3_K` and `Q4_K` together, which is why exactly those four i-quants are cases here.
public enum GGMLType: Sendable, Hashable {
    case f32
    case f16
    case bf16
    case q4_0
    case q4_1
    case q5_0
    case q5_1
    case q8_0
    case q2_K
    case q3_K
    case q4_K
    case q5_K
    case q6_K
    case iq3_XXS
    case iq4_NL
    case iq3_S
    case iq2_S
    case iq4_XS
    case tq1_0
    case tq2_0
    case mxfp4
    case nvfp4

    case known(tag: UInt32, name: String, blockElements: Int, blockBytes: Int)

    case unknown(UInt32)

    /// A file labelled `Q4_0` mixes `Q4_1` into its token embedding, and `Q5_K_M` mixes in `Q5_1` — a loader implementing only the label's own type cannot read files carrying that label.
    public init(raw: UInt32) {
        switch raw {
            case 0: self = .f32
            case 1: self = .f16
            case 2: self = .q4_0
            case 3: self = .q4_1
            case 6: self = .q5_0
            case 7: self = .q5_1
            case 8: self = .q8_0
            case 10: self = .q2_K
            case 11: self = .q3_K
            case 12: self = .q4_K
            case 13: self = .q5_K
            case 14: self = .q6_K
            case 18: self = .iq3_XXS
            case 20: self = .iq4_NL
            case 21: self = .iq3_S
            case 22: self = .iq2_S
            case 23: self = .iq4_XS
            case 30: self = .bf16
            case 34: self = .tq1_0
            case 35: self = .tq2_0
            case 39: self = .mxfp4
            case 40: self = .nvfp4
            default:
                if let (name, elements, bytes) = Self.knownSizes[raw] {
                    self = .known(tag: raw, name: name, blockElements: elements, blockBytes: bytes)
                } else {
                    self = .unknown(raw)
                }
        }
    }

    /// Sizes (not decoders) for types this build can measure but not read — without them a file with one exotic tensor could not even have its later tensor offsets verified.
    static let knownSizes: [UInt32: (String, Int, Int)] = [
        9: ("ggml_type 9 (Q8_1)", 32, 36),
        10: ("ggml_type 10 (Q2_K)", 256, 84),
        15: ("ggml_type 15 (Q8_K)", 256, 292),
        16: ("ggml_type 16 (IQ2_XXS)", 256, 66),
        17: ("ggml_type 17 (IQ2_XS)", 256, 74),
        19: ("ggml_type 19 (IQ1_S)", 256, 50),
        24: ("ggml_type 24 (I8)", 1, 1),
        25: ("ggml_type 25 (I16)", 1, 2),
        26: ("ggml_type 26 (I32)", 1, 4),
        27: ("ggml_type 27 (I64)", 1, 8),
        28: ("ggml_type 28 (F64)", 1, 8),
        29: ("ggml_type 29 (IQ1_M)", 256, 56),
        43: ("ggml_type 43 (F8_E4M3)", 1, 1),
        44: ("ggml_type 44 (PTQ1_0)", 128, 28)
    ]

    public var rawTag: UInt32 {
        switch self {
            case .f32: 0
            case .f16: 1
            case .q4_0: 2
            case .q4_1: 3
            case .q5_0: 6
            case .q5_1: 7
            case .q8_0: 8
            case .q2_K: 10
            case .q3_K: 11
            case .q4_K: 12
            case .q5_K: 13
            case .q6_K: 14
            case .iq3_XXS: 18
            case .iq4_NL: 20
            case .iq3_S: 21
            case .iq2_S: 22
            case .iq4_XS: 23
            case .bf16: 30
            case .tq1_0: 34
            case .tq2_0: 35
            case .mxfp4: 39
            case .nvfp4: 40
            case .known(let tag, _, _, _): tag
            case .unknown(let raw): raw
        }
    }

    /// Throws only when the tag's size is unknown — without it the file's offsets can't be checked and nothing after this tensor can be trusted.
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
            case .q2_K: .q2_K
            case .q3_K: .q3_K
            case .q4_K: .q4_K
            case .q5_K: .q5_K
            case .q6_K: .q6_K
            case .iq3_XXS: .iq3_XXS
            case .iq4_NL: .iq4_NL
            case .iq3_S: .iq3_S
            case .iq2_S: .iq2_S
            case .iq4_XS: .iq4_XS
            case .tq1_0: .tq1_0
            case .tq2_0: .tq2_0
            case .mxfp4: .mxfp4
            case .nvfp4: .nvfp4
            case .known(_, let name, let elements, let bytes):
                .opaque(name: name, blockElementCount: elements, blockByteCount: bytes)
            case .unknown(let raw):
                throw EngineError.unsupportedQuantisation("ggml_type \(raw) has no known block size")
        }
    }
}
