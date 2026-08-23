/// How a tensor's weights are packed on disk.
///
/// This lives in the core rather than in either format target because both
/// halves of the plugin system need it: a loader *reports* a scheme and a
/// backend *declares* which schemes it can consume. Keeping it here is what
/// lets a GGUF file be executed by a backend that has never heard of GGUF.
///
/// Every case knows its own block layout, and every derived quantity —
/// bits per weight, byte count, block count — is computed from that layout
/// rather than stated separately. There is no second place for the two to
/// disagree.
public enum QuantisationScheme: Sendable, Hashable, Codable {
    /// Not quantised: raw elements of the given type.
    case none(TensorDataType)

    /// llama.cpp `Q4_0`: 32 weights, one fp16 scale, 4 bits each.
    case q4_0
    /// llama.cpp `Q4_1`: `Q4_0` with a learned fp16 offset as well as a scale.
    case q4_1
    /// llama.cpp `Q5_0`: 32 weights at 5 bits, the fifth in a packed plane.
    case q5_0
    /// llama.cpp `Q5_1`: `Q5_0` with an offset.
    case q5_1
    /// llama.cpp `Q8_0`: 32 weights, one fp16 scale, 8 bits each.
    case q8_0
    /// llama.cpp `Q4_K`: a 256-weight super-block of eight 32-weight sub-blocks,
    /// each with a 6-bit scale and a 6-bit minimum, under one fp16 pair.
    case q4_K
    /// llama.cpp `Q5_K`: `Q4_K` plus a separate plane holding each weight's
    /// fifth bit.
    case q5_K
    /// llama.cpp `Q6_K`: 256 weights at 6 bits, with per-16 int8 scales under
    /// one fp16.
    case q6_K

    /// MLX affine quantisation: `bits` per weight, one fp16 scale and one fp16
    /// bias per `groupSize` weights.
    ///
    /// The parameters are carried rather than enumerated because MLX writes
    /// them into `config.json` as free integers; pinning the popular pair as a
    /// case would make an unusual export unloadable for no gain.
    case mlxAffine(bits: Int, groupSize: Int)

    /// A packing whose *size* is known but whose decoding is not implemented.
    ///
    /// This is what lets a model with one exotic tensor still load. GGUF states
    /// a block size for every `ggml_type`, so offsets and lengths stay
    /// verifiable and every other tensor stays readable; only asking for this
    /// one's values fails, and it fails naming the type. Refusing the whole
    /// file instead would make a 272-tensor model unusable because of one.
    case opaque(name: String, blockElementCount: Int, blockByteCount: Int)

    /// The schemes that arrive from a GGUF file, for a backend that wants to
    /// declare "all of GGUF" without spelling the list.
    public static let ggufSchemes: Set<QuantisationScheme> = [
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_K, .q5_K, .q6_K,
        .none(.float16), .none(.float32),
    ]

    /// How many weights share one block header.
    public var blockElementCount: Int {
        switch self {
        case .none: 1
        case .q4_0, .q4_1, .q5_0, .q5_1, .q8_0: 32
        case .q4_K, .q5_K, .q6_K: 256
        case .mlxAffine(_, let groupSize): groupSize
        case .opaque(_, let elements, _): elements
        }
    }

    /// Bytes one block occupies, header included.
    ///
    /// These are the exact `ggml` struct sizes. They are asserted against the
    /// real tensor sizes in every GGUF file the loader opens, so a wrong number
    /// here fails a test rather than producing quiet garbage.
    public var blockByteCount: Int {
        switch self {
        case .none(let type): type.byteWidth
        // d(fp16) + 32 nibbles
        case .q4_0: 2 + 16
        // d(fp16) + m(fp16) + 32 nibbles
        case .q4_1: 2 + 2 + 16
        // d(fp16) + a 32-bit high-bit plane + 32 nibbles
        case .q5_0: 2 + 4 + 16
        // Q5_0 plus m(fp16)
        case .q5_1: 2 + 2 + 4 + 16
        // d(fp16) + 32 int8
        case .q8_0: 2 + 32
        // d(fp16) + dmin(fp16) + 12 packed 6-bit scale/min pairs + 256 nibbles
        case .q4_K: 2 + 2 + 12 + 128
        // Q4_K plus a 256-bit high plane
        case .q5_K: 2 + 2 + 12 + 32 + 128
        // 256 low nibbles + 256 high 2-bit pairs + 16 int8 scales + d(fp16)
        case .q6_K: 128 + 64 + 16 + 2
        // Packed weights only. MLX stores the scale and the bias as *separate
        // tensors* — `layer.weight`, `layer.scales`, `layer.biases` — rather
        // than inside the block the way ggml does, so the block here is the
        // packed plane and the rest is counted by ``auxiliaryBytesPerBlock``.
        case .mlxAffine(let bits, let groupSize): (groupSize * bits) / 8
        case .opaque(_, _, let bytes): bytes
        }
    }

    /// Bytes per block held in planes stored *outside* the weight tensor.
    ///
    /// Zero for every ggml packing, which interleaves its scales. Four for MLX
    /// affine: one fp16 scale and one fp16 bias per group, in two sibling
    /// tensors. The distinction matters in two places and they pull opposite
    /// ways — a tensor's own length must exclude these bytes or the file will
    /// not validate, and the roofline must include them or a decode step is
    /// priced 11% cheap.
    public var auxiliaryBytesPerBlock: Int {
        switch self {
        case .mlxAffine: 4
        default: 0
        }
    }

    /// The true storage cost per weight, header amortised.
    ///
    /// Worth computing rather than naming: "4-bit" quantisations are all 4.5
    /// bpw or more once the scale is counted, and since decode is purely
    /// bandwidth-bound the extra half bit is a direct 12% tax on token rate.
    /// The dispatcher's roofline needs the honest number.
    public var bitsPerWeight: Double {
        Double((blockByteCount + auxiliaryBytesPerBlock) * 8) / Double(blockElementCount)
    }

    /// Bytes needed to store `count` weights in this scheme.
    ///
    /// - Throws: ``EngineError/misalignedTensor(elements:blockSize:)`` when the
    ///   count is not a whole number of blocks. Every producer pads to a whole
    ///   block, so a partial one means the shape and the scheme disagree — a
    ///   condition that must surface at load time, not as drift in the output.
    public func byteCount(forElements count: Int) throws(EngineError) -> Int {
        let elementsPerBlock = blockElementCount
        guard count % elementsPerBlock == 0 else {
            throw EngineError.misalignedTensor(elements: count, blockSize: elementsPerBlock)
        }
        return (count / elementsPerBlock) * blockByteCount
    }

    /// The type dequantisation produces.
    ///
    /// Everything block-quantised carries fp16 scales, so fp32 is the natural
    /// accumulator and the natural output; saying so here keeps each backend
    /// from inventing its own answer.
    public var dequantisedType: TensorDataType {
        switch self {
        case .none(let type): type
        default: .float32
        }
    }

    /// Whether weights need unpacking before arithmetic.
    public var isQuantised: Bool {
        if case .none = self { false } else { true }
    }
}
