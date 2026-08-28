/// Layout contract for the whole engine: weights are `n` rows of `k` (GGUF/safetensors convention), input `m` rows of `k`, output `m` rows of `n` — `C = A · Bᵀ`, contiguous on both operands. Every backend must honour this; a backend preferring the other orientation transposes internally, not the model loaders.
public struct MatrixMultiplyRequest: Sendable {
    public let input: TensorView

    /// `n` rows of `k`, possibly quantised.
    public let weights: TensorView

    public let bias: TensorView?

    public let accumulatorType: TensorDataType

    public let descriptor: OperationDescriptor

    public let outputShape: TensorShape

    public init(
        input: TensorView, weights: TensorView, bias: TensorView? = nil,
        accumulatorType: TensorDataType = .float32
    ) throws(EngineError) {
        let inner = input.shape.leadingDimension
        guard weights.shape.leadingDimension == inner else {
            throw EngineError.shapeMismatch(
                expected: [inner], actual: [weights.shape.leadingDimension])
        }
        // Taken from outer extents, not by dividing element counts: at k==0 the division is meaningless (0 elements either way), but the output width still must be right.
        let rows = input.shape.dimensions.dropFirst().reduce(1, *)
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
        if let bias, bias.elementCount != columns {
            throw EngineError.shapeMismatch(expected: [columns], actual: [bias.elementCount])
        }
        self.input = input
        self.weights = weights
        self.bias = bias
        self.accumulatorType = accumulatorType
        // A single row is a GEMV — priced differently since GEMV and GEMM sit on different sides of the roofline.
        self.descriptor = OperationDescriptor(
            kind: rows == 1 ? .gemv : .gemm,
            rows: rows, columns: columns, inner: inner,
            activationType: input.quantisation.dequantisedType,
            weightQuantisation: weights.quantisation,
            accumulatorType: accumulatorType)
        self.outputShape = try TensorShape([columns, rows])
    }
}

public struct NormalisationRequest: Sendable {
    public let input: TensorView

    public let gain: TensorView?

    /// Models state this in their config and it matters — 1e-5 vs 1e-6 gives visibly different logits.
    public let epsilon: Float

    public let rowLength: Int

    public let descriptor: OperationDescriptor

    public init(
        input: TensorView, gain: TensorView?, epsilon: Float
    ) throws(EngineError) {
        let rowLength = input.shape.leadingDimension
        guard rowLength > 0, input.elementCount % rowLength == 0 else {
            throw EngineError.shapeMismatch(
                expected: [rowLength], actual: [input.elementCount])
        }
        if let gain, gain.elementCount != rowLength {
            throw EngineError.shapeMismatch(expected: [rowLength], actual: [gain.elementCount])
        }
        self.input = input
        self.gain = gain
        self.epsilon = epsilon
        self.rowLength = rowLength
        self.descriptor = OperationDescriptor(
            kind: .rmsNorm, rows: input.elementCount / rowLength, columns: rowLength,
            inner: rowLength, activationType: input.quantisation.dequantisedType)
    }
}

public struct SoftmaxRequest: Sendable {
    public let input: TensorView

    /// Multiplied into every score before the exponential — attention's `1/sqrt(headDim)`.
    public let scale: Float

    /// Order is the whole contract, non-negotiable: `cap · tanh(scale · x / cap)` — scale first, then the cap, then mask and exponential. Capping before the scale squashes at the wrong magnitude and produces a finite, plausible, wrong distribution.
    public let softcap: Float?

    /// Masks position `i` of row `r` for `i > r + offset` — expressed this way rather than as a materialised mask tensor, which for a 4096-token prefill would be 32 MiB of fp16 added to zero.
    public let causalOffset: Int?

    public let rowLength: Int
    public let descriptor: OperationDescriptor

    public init(
        input: TensorView, scale: Float = 1, softcap: Float? = nil, causalOffset: Int? = nil
    ) throws(EngineError) {
        let rowLength = input.shape.leadingDimension
        guard rowLength > 0, input.elementCount % rowLength == 0 else {
            throw EngineError.shapeMismatch(expected: [rowLength], actual: [input.elementCount])
        }
        self.input = input
        self.scale = scale
        // A cap of zero would produce a NaN (`0 · tanh(x/0)`); every reference treats a zero header field as "no capping", so this does too.
        self.softcap = (softcap ?? 0) != 0 ? softcap : nil
        self.causalOffset = causalOffset
        self.rowLength = rowLength
        self.descriptor = OperationDescriptor(
            kind: .softmax, rows: input.elementCount / rowLength, columns: rowLength,
            inner: rowLength, activationType: input.quantisation.dequantisedType)
    }
}

public struct RotaryRequest: Sendable {
    public let input: TensorView

    /// Width of one head. Must be even: RoPE rotates pairs.
    public let headDimension: Int

    public let headCount: Int

    /// Explicit per-token, not a start index — a KV cache with eviction doesn't produce contiguous positions.
    public let positions: [Int]

    public let theta: Float

    /// `nil` derives from `theta` in-kernel (what every hand-built test wants); passing a table avoids a per-token `powf` and lets every long-context scaling scheme (interpolation, frequency correction, precomputed multipliers) be expressed without the kernel knowing their names.
    public let inverseFrequencies: [Float]?

    /// Getting this wrong produces fluent text that silently ignores word order — carried explicitly, never inferred.
    public let pairing: RotaryPairing

    public let descriptor: OperationDescriptor

    /// The frequency table's length is checked, not trusted — a table sized for another head width would rotate the wrong pairs by the wrong angles and still produce fluent output.
    public init(
        input: TensorView, headDimension: Int, headCount: Int, positions: [Int],
        theta: Float, pairing: RotaryPairing, inverseFrequencies: [Float]? = nil
    ) throws(EngineError) {
        guard headDimension > 0, headDimension % 2 == 0 else {
            throw EngineError.invalidShape(dimensions: [headDimension])
        }
        let expected = positions.count * headCount * headDimension
        guard input.elementCount == expected else {
            throw EngineError.shapeMismatch(expected: [expected], actual: [input.elementCount])
        }
        if let inverseFrequencies, inverseFrequencies.count != headDimension / 2 {
            throw EngineError.shapeMismatch(
                expected: [headDimension / 2], actual: [inverseFrequencies.count])
        }
        self.input = input
        self.headDimension = headDimension
        self.headCount = headCount
        self.positions = positions
        self.theta = theta
        self.pairing = pairing
        self.inverseFrequencies = inverseFrequencies
        self.descriptor = OperationDescriptor(
            kind: .rope, rows: positions.count * headCount, columns: headDimension,
            inner: headDimension, activationType: input.quantisation.dequantisedType)
    }
}

public enum RotaryPairing: String, Sendable, Hashable, Codable {
    /// `(2i, 2i+1)` — GGUF's `rope_type = norm`.
    case interleaved
    /// `(i, i + headDim/2)` — Hugging Face and MLX.
    case halved
}

public struct ActivationRequest: Sendable {
    public let input: TensorView

    /// The other half of a gated feed-forward: output is `f(gate) * input`; `nil` for a plain activation.
    public let gate: TensorView?

    public let kind: ActivationFunction
    public let descriptor: OperationDescriptor

    public init(
        input: TensorView, gate: TensorView? = nil, kind: ActivationFunction
    ) throws(EngineError) {
        if let gate, gate.elementCount != input.elementCount {
            throw EngineError.shapeMismatch(
                expected: [input.elementCount], actual: [gate.elementCount])
        }
        self.input = input
        self.gate = gate
        self.kind = kind
        self.descriptor = OperationDescriptor(
            kind: .activation, rows: 1, columns: input.elementCount, inner: 1,
            activationType: input.quantisation.dequantisedType)
    }
}

public enum ActivationFunction: String, Sendable, Hashable, Codable, CaseIterable {
    /// `x * sigmoid(x)` — Llama, Mistral, Qwen.
    case silu
    case gelu
    /// Some models were trained against this approximation specifically — not interchangeable with the exact form.
    case geluTanh
}
