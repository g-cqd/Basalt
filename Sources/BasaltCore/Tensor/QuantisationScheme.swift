/// How a tensor's weights are packed on disk. Lives in the core because both a loader (which reports a scheme) and a backend (which declares what it consumes) need it, letting a GGUF file run on a backend that has never heard of GGUF.
public enum QuantisationScheme: Sendable, Hashable, Codable {
    case none(TensorDataType)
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
    case iq2_S
    case iq3_XXS
    case iq3_S
    case iq4_NL
    case iq4_XS
    /// OCP MXFP4 microscaling FP4 E2M1 (32 elements / 17 bytes: 1× E8M0 shared exponent + 16 B nibbles).
    case mxfp4
    /// NVIDIA FP4 E2M1 with four 16-element UE4M3 sub-block scales (64 elements / 36 bytes).
    case nvfp4
    /// Ternary 1.6875 bpw packing (256 elements / 54 bytes: base-3 packed trits + fp16 scale).
    case tq1_0
    /// Ternary 2.0625 bpw packing (256 elements / 66 bytes: 2-bit trits + fp16 scale).
    case tq2_0

    /// Parameters carried rather than enumerated: MLX writes them into `config.json` as free integers, and pinning the popular pair as a case would make an unusual export unloadable for no gain.
    case mlxAffine(bits: Int, groupSize: Int)

    /// KIVI asymmetric KV-cache packing (Liu et al., ICML 2024): 4-bit (16 B + fp16 scale + fp16 min = 20 B per 32 elements)
    /// and 2-bit (8 B + fp16 scale + fp16 min = 12 B per 32 elements), with per-channel residual window for keys and per-token groups for values.
    case kivi4
    case kivi2

    /// TurboQuant + Extended RaBitQ KV-cache packing (Zandieh et al., ICLR 2026; Gao et al., SIGMOD 2025):
    /// orthogonal Walsh-Hadamard preconditioning + exact finite-d Beta Lloyd-Max codebook + single FP16
    /// length-renormalization scalar per head-slot (4-bit: D/2 + 2 B/slot = 3.88x vs FP16; 2-bit: D/4 + 2 B/slot = 7.53x).
    case tq4
    case tq2

    /// A packing whose size is known but not implemented: the file still loads, and only reading this tensor's values fails (naming the type), rather than refusing a whole model over one exotic tensor.
    case opaque(name: String, blockElementCount: Int, blockByteCount: Int)

    public static let ggufSchemes: Set<QuantisationScheme> = [
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_K, .q5_K, .q6_K,
        .none(.float16), .none(.float32)
    ]

    /// How many weights share one block header.
    public var blockElementCount: Int {
        switch self {
            case .none: 1
            case .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .iq4_NL, .mxfp4, .kivi4, .kivi2, .tq4, .tq2: 32
            case .nvfp4: 64
            case .q2_K, .q3_K, .q4_K, .q5_K, .q6_K: 256
            case .iq2_S, .iq3_XXS, .iq3_S, .iq4_XS, .tq1_0, .tq2_0: 256
            case .mlxAffine(_, let groupSize): groupSize
            case .opaque(_, let elements, _): elements
        }
    }

    /// Exact `ggml` struct sizes, header included (see ``BlockDequantiser`` for the field-by-field layout); asserted against real tensor sizes in every GGUF file opened.
    public var blockByteCount: Int {
        switch self {
            case .none(let type): type.byteWidth
            case .q4_0: 2 + 16
            case .q4_1: 2 + 2 + 16
            case .q5_0: 2 + 4 + 16
            case .q5_1: 2 + 2 + 4 + 16
            case .q8_0: 2 + 32
            case .kivi4: 2 + 2 + 16
            case .kivi2: 2 + 2 + 8
            case .tq4: 1 + 16
            case .tq2: 1 + 8
            case .q2_K: 16 + 64 + 2 + 2
            case .q3_K: 32 + 64 + 12 + 2
            case .q4_K: 2 + 2 + 12 + 128
            case .q5_K: 2 + 2 + 12 + 32 + 128
            case .q6_K: 128 + 64 + 16 + 2
            case .iq2_S: 2 + 64 + 8 + 8
            case .iq3_XXS: 2 + 96
            case .iq3_S: 2 + 64 + 8 + 32 + 4
            case .iq4_NL: 2 + 16
            case .iq4_XS: 2 + 2 + 4 + 128
            case .mxfp4: 1 + 16
            case .nvfp4: 4 + 32
            case .tq1_0: 48 + 4 + 2
            case .tq2_0: 64 + 2
            // MLX stores scale/bias as separate sibling tensors, counted by ``auxiliaryBytesPerBlock`` instead.
            case .mlxAffine(let bits, let groupSize): (groupSize * bits) / 8
            case .opaque(_, _, let bytes): bytes
        }
    }

    /// Zero for every ggml packing (scales interleaved); 4 for MLX affine (sibling tensors). Matters in two opposite ways: a tensor's own length must exclude these bytes or the file won't validate, and the roofline must include them or decode is priced too cheap.
    public var auxiliaryBytesPerBlock: Int {
        switch self {
            case .mlxAffine: 4
            default: 0
        }
    }

    public var bitsPerWeight: Double {
        Double((blockByteCount + auxiliaryBytesPerBlock) * 8) / Double(blockElementCount)
    }

    /// Every producer pads to a whole block, so a partial one means the shape and scheme disagree — must surface at load time, not as drift in the output.
    /// Negative counts, invalid block geometry and storage-size overflow are refused before use as allocation lengths.
    public func byteCount(forElements count: Int) throws(EngineError) -> Int {
        guard count >= 0 else { throw EngineError.invalidShape(dimensions: [count]) }
        let elementsPerBlock = blockElementCount
        guard elementsPerBlock > 0 else {
            throw EngineError.unsupportedQuantisation("block element count must be positive")
        }
        let bytesPerBlock = try checkedBlockByteCount()
        guard count % elementsPerBlock == 0 else {
            throw EngineError.misalignedTensor(elements: count, blockSize: elementsPerBlock)
        }
        let (bytes, overflow) = (count / elementsPerBlock).multipliedReportingOverflow(by: bytesPerBlock)
        guard !overflow else { throw EngineError.malformedField("tensor byte count overflows Int") }
        return bytes
    }

    private func checkedBlockByteCount() throws(EngineError) -> Int {
        if case .mlxAffine(let bits, let groupSize) = self {
            let (packedBits, overflow) = groupSize.multipliedReportingOverflow(by: bits)
            guard bits > 0, !overflow, packedBits > 0, packedBits % 8 == 0 else {
                throw EngineError.unsupportedQuantisation("MLX block size is not a representable whole byte count")
            }
            return packedBits / 8
        }
        let bytes = blockByteCount
        guard bytes > 0 else {
            throw EngineError.unsupportedQuantisation("block byte count must be positive")
        }
        return bytes
    }

    public var dequantisedType: TensorDataType {
        switch self {
            case .none(let type): type
            default: .float32
        }
    }

    public var isQuantised: Bool {
        if case .none = self { false } else { true }
    }
}
