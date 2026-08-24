/// The operands of a linear projection.
///
/// **Layout contract, stated once for the whole engine.** Weights are stored
/// the way both GGUF and safetensors store a linear layer: `n` rows of `k`
/// contiguous values, row `j` holding every input weight for output `j`. Input
/// is `m` rows of `k`. Output is `m` rows of `n`. In matrix terms that is
/// `C = A · Bᵀ`, and in memory terms it means the reduction always walks
/// contiguous bytes on both operands — which is the only layout in which a
/// decode GEMV can reach the 54-59 GB/s the hardware is capable of.
///
/// Every backend must honour this. A backend whose hardware prefers the other
/// orientation transposes internally and pays for it in its own calibration
/// numbers, rather than pushing a second convention into the model loaders.
public struct MatrixMultiplyRequest: Sendable {
    /// `m` rows of `k`.
    public let input: TensorView

    /// `n` rows of `k`, possibly quantised.
    public let weights: TensorView

    /// `n` values added to each output row, or `nil`. Most transformer
    /// projections have none.
    public let bias: TensorView?

    /// Precision the sum is accumulated in.
    public let accumulatorType: TensorDataType

    /// What this request costs, for the dispatcher.
    public let descriptor: OperationDescriptor

    /// The shape the output must have: `m` rows of `n`.
    public let outputShape: TensorShape

    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when the two
    ///   operands disagree on `k`, or the bias is not `n` long.
    public init(
        input: TensorView, weights: TensorView, bias: TensorView? = nil,
        accumulatorType: TensorDataType = .float32
    ) throws(EngineError) {
        let inner = input.shape.leadingDimension
        guard weights.shape.leadingDimension == inner else {
            throw EngineError.shapeMismatch(
                expected: [inner], actual: [weights.shape.leadingDimension])
        }
        // Taken from the outer extents rather than by dividing element counts,
        // because at `k == 0` the division says nothing: a [0, 3] weight matrix
        // and a [0, 7] one both have no elements, and the output still has to
        // be 3 or 7 wide.
        let rows = input.shape.dimensions.dropFirst().reduce(1, *)
        let columns = weights.shape.dimensions.dropFirst().reduce(1, *)
        if let bias, bias.elementCount != columns {
            throw EngineError.shapeMismatch(expected: [columns], actual: [bias.elementCount])
        }
        self.input = input
        self.weights = weights
        self.bias = bias
        self.accumulatorType = accumulatorType
        // A single row is a GEMV, and the two kinds are priced differently
        // because they sit on different sides of the roofline.
        self.descriptor = OperationDescriptor(
            kind: rows == 1 ? .gemv : .gemm,
            rows: rows, columns: columns, inner: inner,
            activationType: input.quantisation.dequantisedType,
            weightQuantisation: weights.quantisation,
            accumulatorType: accumulatorType)
        self.outputShape = try TensorShape([columns, rows])
    }
}

/// Root-mean-square normalisation with a learned per-feature gain.
public struct NormalisationRequest: Sendable {
    /// `rowCount` rows of `rowLength`.
    public let input: TensorView

    /// `rowLength` gains, or `nil` for a bare normalisation.
    public let gain: TensorView?

    /// Added under the square root. Models state this in their config and the
    /// value matters: 1e-5 and 1e-6 give visibly different logits.
    public let epsilon: Float

    /// Length of the axis being normalised over — the contiguous one.
    public let rowLength: Int

    public let descriptor: OperationDescriptor

    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when the gain
    ///   is not `rowLength` long or the input is not a whole number of rows.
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

/// Row-wise softmax, as attention needs it.
public struct SoftmaxRequest: Sendable {
    /// `rowCount` rows of `rowLength`.
    public let input: TensorView

    /// Multiplied into every score before the exponential — attention's
    /// `1/sqrt(headDim)`.
    public let scale: Float

    /// The value the scores are squashed towards, or `nil` for a checkpoint
    /// that does not cap them.
    ///
    /// **The order is the whole of the contract and it is not negotiable.** The
    /// term is `cap · tanh(scale · x / cap)`: the scale goes on *first*, the cap
    /// squashes what the scale produced, and the mask and the exponential come
    /// after. Both references agree — llama.cpp's `build_attn_mha` scales the
    /// queries, then `ggml_scale`/`ggml_tanh`/`ggml_scale` the scores, then
    /// `ggml_soft_max_ext` with a unit scale; `transformers`' Gemma2 attention
    /// multiplies by `self.scaling`, divides by the cap, takes `tanh`,
    /// multiplies by the cap, adds the causal mask, and only then normalises.
    /// Capping before the scale is the same three operations in an order that
    /// squashes at the wrong magnitude, and it produces a distribution that is
    /// finite, plausible and not the checkpoint's.
    ///
    /// Why this is a field on the request rather than a term the caller folds
    /// into its input: the squash sits *inside* the reduction, between the
    /// scores and their maximum, so there is nowhere outside a softmax to put
    /// it. A backend that ignores this field computes an uncapped attention,
    /// which is fluent and wrong — so it belongs where every implementation of
    /// ``ComputeBackend/softmax(_:into:)`` has to look at it.
    public let softcap: Float?

    /// When set, position `i` of row `r` is masked out for `i > r + offset`.
    /// This is causal masking expressed without materialising a mask tensor,
    /// which for a 4096-token prefill would be 32 MiB of fp16 that exists only
    /// to be added to zero.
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
        // A cap of zero is not a cap: `0 · tanh(x/0)` is a NaN, and a header
        // that states it means "no capping" in every reference that reads one.
        self.softcap = (softcap ?? 0) != 0 ? softcap : nil
        self.causalOffset = causalOffset
        self.rowLength = rowLength
        self.descriptor = OperationDescriptor(
            kind: .softmax, rows: input.elementCount / rowLength, columns: rowLength,
            inner: rowLength, activationType: input.quantisation.dequantisedType)
    }
}

/// Rotary position embedding.
public struct RotaryRequest: Sendable {
    /// `positions.count * headCount` rows of `headDimension`.
    public let input: TensorView

    /// Width of one head. Must be even: RoPE rotates pairs.
    public let headDimension: Int

    /// Heads per token.
    public let headCount: Int

    /// Absolute position of each token, in order. Explicit rather than a start
    /// index because a KV cache with eviction does not produce contiguous
    /// positions.
    public let positions: [Int]

    /// Base of the frequency geometric series — `rope_theta`, 10000 for the
    /// original formulation and 500000 for Llama 3.
    public let theta: Float

    /// The inverse frequency of each rotated pair, `headDimension / 2` of them,
    /// or `nil` to derive them from ``theta``.
    ///
    /// Two things ride on this one optional.
    ///
    /// The first is speed. Deriving the series costs a `powf` per rotated pair
    /// per head per token — measured as the dominant cost of the rotation, which
    /// is itself named as the dominant cost of a fused block — and it depends on
    /// nothing that changes during a generation. A caller that hands the table
    /// over turns that into a load.
    ///
    /// The second is expressiveness, and it is the reason the table is here
    /// rather than hidden inside a backend. Every long-context scheme — linear
    /// interpolation, llama3's frequency correction, llama.cpp's precomputed
    /// per-pair multipliers — is a *different frequency series* and nothing else.
    /// Passing the series makes all of them expressible without a kernel
    /// learning any of their names, and makes ``ArchitectureSupport`` the single
    /// place that decides which one a checkpoint gets.
    ///
    /// `nil` keeps the derivation in the kernel, which is what
    /// ``RotaryScaling/none`` amounts to and what every test that builds a
    /// request by hand wants.
    public let inverseFrequencies: [Float]?

    /// Whether the rotated pairs are `(i, i+1)` — the interleaved layout GGUF
    /// calls `NORM` — or `(i, i + headDimension/2)`, the halved layout used by
    /// Hugging Face and therefore by MLX. Getting this wrong produces fluent
    /// text that ignores word order, so it is carried explicitly rather than
    /// inferred.
    public let pairing: RotaryPairing

    public let descriptor: OperationDescriptor

    /// - Throws: ``EngineError/invalidShape(dimensions:)`` for an odd head width,
    ///   or ``EngineError/shapeMismatch(expected:actual:)`` when the input is not
    ///   `positions.count * headCount * headDimension` elements or the frequency
    ///   table is not one value per rotated pair. The table's length is checked
    ///   here rather than trusted, because a table sized for another head width
    ///   would rotate the wrong pairs by the wrong angles and produce fluent
    ///   output.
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

/// Which elements RoPE rotates together.
public enum RotaryPairing: String, Sendable, Hashable, Codable {
    /// `(2i, 2i+1)` — GGUF's `rope_type = norm`.
    case interleaved
    /// `(i, i + headDim/2)` — Hugging Face and MLX.
    case halved
}

/// A pointwise non-linearity, optionally gated.
public struct ActivationRequest: Sendable {
    public let input: TensorView

    /// The other half of a gated feed-forward: output is `f(gate) * input`.
    /// `nil` for a plain activation.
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

/// The non-linearities decoder-only transformers actually use.
public enum ActivationFunction: String, Sendable, Hashable, Codable, CaseIterable {
    /// `x * sigmoid(x)` — Llama, Mistral, Qwen.
    case silu
    /// The exact error-function form.
    case gelu
    /// The tanh approximation, which some models were trained against and are
    /// not interchangeable with the exact one.
    case geluTanh
}
