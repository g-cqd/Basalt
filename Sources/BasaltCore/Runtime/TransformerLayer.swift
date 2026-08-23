/// One transformer block, executed through the dispatcher.
///
/// The proof that the stack holds: weights arrive from either loader, every
/// primitive is chosen per operation and per shape by
/// ``BackendDispatcher/backend(for:)``, and the block runs without knowing
/// which file it came from or which silicon ran it.
///
/// ### What this is not, yet
/// There is no KV cache, so a call attends only to the positions it is given.
/// That is the seam the generation loop plugs into and it is deliberate rather
/// than unfinished: the cache is the largest thing a decode step reads —
/// ``ArchitectureMetadata/keyValueCacheBytesPerToken(dataType:)`` says how much
/// per token — and since decode runs at 96-104% of the memory roof, the cache's
/// layout decides the token rate more than any kernel does. Designing it
/// alongside the compiled-region backend, which wants the cache resident rather
/// than passed in, is the point at which it should be designed.
///
/// The seam is: ``forward(hidden:positions:)`` becomes
/// `forward(hidden:positions:cache:)`, the two projections that build keys and
/// values append to the cache instead of feeding attention directly, and the
/// attention reduction runs over the cache's length. Nothing else in this type
/// changes.
public struct TransformerLayer: Sendable {
    private let dispatcher: BackendDispatcher
    private let architecture: ArchitectureMetadata
    private let names: LayerTensorNames
    private let weights: ModelWeights

    /// - Throws: ``EngineError/missingTensor(name:)`` when the block's tensors
    ///   are not present under either naming convention.
    public init(
        layer index: Int, of weights: ModelWeights, dispatcher: BackendDispatcher
    ) throws(EngineError) {
        self.dispatcher = dispatcher
        self.architecture = weights.architecture
        self.names = try LayerTensorNames(layer: index, in: weights)
        self.weights = weights
    }

    /// Runs the block.
    ///
    /// - Parameters:
    ///   - hidden: `positions.count` rows of `embeddingDimension`, fp32.
    ///   - positions: absolute position of each row, for the rotary embedding.
    /// - Returns: the block's output, same shape as `hidden`.
    /// - Throws: whatever a loader or a backend throws; nothing here fails on
    ///   its own account.
    /// - Complexity: O(*t* · *d* · (*d* + *f*)) for *t* tokens, *d* wide, with
    ///   a feed-forward of *f*, plus O(*t*² · *d*) for the attention.
    public func forward(
        hidden: TensorView, positions: [Int]
    ) throws(EngineError) -> MutableTensor {
        let width = architecture.embeddingDimension
        let heads = architecture.headCount
        let keyValueHeads = architecture.keyValueHeadCount
        let headDimension = architecture.headDimension
        let tokens = positions.count

        // --- Attention ---
        let normalised = try normalise(hidden, gain: names.attentionNorm)
        var queries = try project(normalised, by: names.query)
        var keys = try project(normalised, by: names.key)
        let values = try project(normalised, by: names.value)

        queries = try rotate(queries, positions: positions, heads: heads, dim: headDimension)
        keys = try rotate(keys, positions: positions, heads: keyValueHeads, dim: headDimension)

        let attended = try attend(
            queries: queries, keys: keys, values: values, tokens: tokens,
            heads: heads, keyValueHeads: keyValueHeads, headDimension: headDimension)
        let projected = try project(try view(attended), by: names.attentionOutput)
        let afterAttention = try add(hidden, projected)

        // --- Feed-forward ---
        let normalisedAgain = try normalise(try view(afterAttention), gain: names.feedForwardNorm)
        let gate = try project(normalisedAgain, by: names.gate)
        let up = try project(normalisedAgain, by: names.up)

        let activationRequest = try ActivationRequest(
            input: try view(up), gate: try view(gate), kind: architecture.activation)
        var activated = MutableTensor(dataType: .float32, shape: up.shape)
        try dispatcher.backend(for: activationRequest.descriptor)
            .activation(activationRequest, into: &activated)

        let down = try project(try view(activated), by: names.down)
        _ = width
        return try add(try view(afterAttention), down)
    }

    // MARK: - Steps

    private func normalise(
        _ input: TensorView, gain name: String
    ) throws(EngineError) -> TensorView {
        let request = try NormalisationRequest(
            input: input, gain: try weights.view(of: name), epsilon: architecture.normEpsilon)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        return try view(output)
    }

    private func project(
        _ input: TensorView, by name: String
    ) throws(EngineError) -> MutableTensor {
        let request = try MatrixMultiplyRequest(
            input: input, weights: try weights.view(of: name))
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try dispatcher.backend(for: request.descriptor).matrixMultiply(request, into: &output)
        return output
    }

    private func rotate(
        _ input: MutableTensor, positions: [Int], heads: Int, dim: Int
    ) throws(EngineError) -> MutableTensor {
        let request = try RotaryRequest(
            input: try view(input), headDimension: dim, headCount: heads,
            positions: positions, theta: architecture.ropeTheta,
            pairing: architecture.ropePairing)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rotaryEmbedding(request, into: &output)
        return output
    }

    /// Scaled dot-product attention with grouped queries and causal masking.
    ///
    /// Written against the primitives rather than as one fused kernel, because
    /// that is what a per-operation backend can run. A compiling backend takes
    /// the same computation as one region instead, which is where the
    /// dispatch floor stops mattering.
    ///
    /// - Complexity: O(*heads* · *tokens*² · *headDim*).
    private func attend(
        queries: MutableTensor, keys: MutableTensor, values: MutableTensor,
        tokens: Int, heads: Int, keyValueHeads: Int, headDimension: Int
    ) throws(EngineError) -> MutableTensor {
        let queryValues = try queries.toFloat32Array()
        let keyValues = try keys.toFloat32Array()
        let valueValues = try values.toFloat32Array()
        let scale = 1 / Float(headDimension).squareRoot()
        let group = heads / max(keyValueHeads, 1)

        var output = MutableTensor(
            dataType: .float32, shape: try TensorShape([heads * headDimension, tokens]))
        var scores = [Float](repeating: 0, count: tokens * tokens)

        for head in 0..<heads {
            let keyHead = head / max(group, 1)
            for query in 0..<tokens {
                for key in 0..<tokens {
                    var total: Float = 0
                    for element in 0..<headDimension {
                        let q = queryValues[query * heads * headDimension
                            + head * headDimension + element]
                        let k = keyValues[key * keyValueHeads * headDimension
                            + keyHead * headDimension + element]
                        total += q * k
                    }
                    scores[query * tokens + key] = total
                }
            }
            let scoreView = try floatView(scores, shape: [tokens, tokens])
            let softmaxRequest = try SoftmaxRequest(
                input: scoreView, scale: scale, causalOffset: 0)
            var weightsTensor = MutableTensor(
                dataType: .float32, shape: try TensorShape([tokens, tokens]))
            try dispatcher.backend(for: softmaxRequest.descriptor)
                .softmax(softmaxRequest, into: &weightsTensor)
            let attentionWeights = try weightsTensor.toFloat32Array()

            output.withMutableSpan(of: Float.self) { destination in
                for query in 0..<tokens {
                    for element in 0..<headDimension {
                        var total: Float = 0
                        for key in 0..<tokens {
                            total += attentionWeights[query * tokens + key]
                                * valueValues[key * keyValueHeads * headDimension
                                    + keyHead * headDimension + element]
                        }
                        destination[query * heads * headDimension
                            + head * headDimension + element] = total
                    }
                }
            }
        }
        return output
    }

    private func add(
        _ lhs: TensorView, _ rhs: MutableTensor
    ) throws(EngineError) -> MutableTensor {
        let left = try lhs.materialisedFloat32()
        var output = rhs
        output.withMutableSpan(of: Float.self) { destination in
            for index in 0..<destination.count { destination[index] += left[index] }
        }
        return output
    }

    private func view(_ tensor: MutableTensor) throws(EngineError) -> TensorView {
        let descriptor = try TensorDescriptor(
            name: "intermediate", shape: tensor.shape,
            quantisation: .none(tensor.dataType), dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: tensor.bytes)
    }

    private func floatView(
        _ values: [Float], shape: [Int]
    ) throws(EngineError) -> TensorView {
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape(shape))
        tensor.withMutableSpan(of: Float.self) { destination in
            for index in 0..<destination.count { destination[index] = values[index] }
        }
        return try view(tensor)
    }
}

extension TensorView {
    /// The tensor's values as fp32, unpacking if needed.
    ///
    /// - Complexity: O(*n*) time and space.
    public func materialisedFloat32() throws(EngineError) -> [Float] {
        var buffer = MutableTensor(dataType: .float32, shape: shape)
        try BlockDequantiser.dequantise(self, into: &buffer)
        return try buffer.toFloat32Array()
    }
}
