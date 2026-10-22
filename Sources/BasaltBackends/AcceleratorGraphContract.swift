public import BasaltCore

public enum AcceleratorGraphContract {
    public static let verifiedBuild = "26A5388g"

    public static let boundaryTypes: Set<TensorDataType> = [.float16]

    public static let workingRanks = [
        "[1, C, 1, S]", "[1, H, W]", "[M, N]", "[1, N]", "[N]",
    ]

    public static let acceptedOperations: Set<GraphOperation> = [
        .identity, .relu, .sigmoid, .tanh, .gelu, .silu, .add, .multiply,
        .softmax, .layerNorm, .reduceMean, .subtract, .exponential, .absolute,
        .matmul, .rmsNorm,
    ]

    public static let rejectedOperationNames = [
        "rsqrt(x=) — but rsqrt(epsilon=,x=) is accepted",
        "sqrt(epsilon=,x=) — but sqrt(x=) is accepted",
        "clip", "neg", "log", "slice_by_index", "layer_norm(gamma=)",
    ]

    /// Weights blob layout: u32 version=1, u32 dtype=2 at the head, then a 64-byte header per tensor at offset `64 + 64*i` holding this magic, a version, a u64 size, and a u64 **absolute** data offset — `BLOBFILE(offset:)` must point at the header, not the data, or it silently compiles and returns wrong numbers.
    public static let weightsBlobMagic: UInt32 = 0xDEAD_BEEF

    public static let weightsHeaderStride = 64

    public static let requiresNonNilWeightsDictionary = true

    public static let residentWeightsSpeedup = 9534.0 / 5115.0

    public static let dispatchFloorSeconds = 0.000_089...0.000_116
}
