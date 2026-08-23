/// One transformer block, executed through the dispatcher and over a cache.
///
/// The proof that the stack holds: weights arrive from either loader, every
/// primitive is chosen per operation and per shape by
/// ``BackendDispatcher/backend(for:)``, and the block runs without knowing
/// which file it came from or which silicon ran it.
///
/// ### The cache is not an optimisation here
/// A block attends over a ``KeyValueCache`` rather than over the tokens it was
/// handed, and there is no second path that does not. Decode reads the whole
/// cache every token at 96-104% of the memory roof, so at long context the cache
/// is the same size as the weights and its layout decides the token rate more
/// than any kernel does. That makes "attention over a cache" the only shape this
/// block has, and a single-token call simply the case where the cache holds one
/// more position than it did.
///
/// The two projections that build keys and values append; the reduction runs
/// over ``KeyValueCache/length(ofLayer:)``. The rotary embedding is applied to
/// keys *before* they are cached, which is what lets a rolling window drop the
/// oldest positions without invalidating the ones that remain.
///
/// ### What a compiling backend would do instead
/// The reductions below are the oracle's own loops, scalar and unfused, because
/// that is what a per-operation backend can be checked against. A backend that
/// compiles takes the whole region — score, softmax, weighted sum — as one
/// ``ComputeGraph``, with the cache among the values it holds resident rather
/// than streams. Nothing here changes when it arrives: it is a second
/// conformance to ``KeyValueCache`` and a region the planner already knows how
/// to hand over.
public struct TransformerLayer: Sendable {
    private let dispatcher: BackendDispatcher
    private let architecture: ArchitectureMetadata
    private let names: LayerTensorNames
    private let weights: ModelWeights

    /// Which block this is, and therefore which slice of the cache it owns.
    private let index: Int

    /// - Throws: ``EngineError/missingTensor(name:)`` when the block's tensors
    ///   are not present under either naming convention.
    public init(
        layer index: Int, of weights: ModelWeights, dispatcher: BackendDispatcher
    ) throws(EngineError) {
        self.dispatcher = dispatcher
        self.architecture = weights.architecture
        self.names = try LayerTensorNames(layer: index, in: weights)
        self.weights = weights
        self.index = index
    }

    /// Runs the block, appending this step's keys and values to `cache` and
    /// attending over everything the cache holds.
    ///
    /// - Parameters:
    ///   - hidden: `positions.count` rows of `embeddingDimension`, fp32.
    ///   - positions: absolute position of each row, for the rotary embedding.
    ///   - cache: this sequence's cache. A cache shaped for another model is
    ///     refused rather than written into.
    /// - Returns: the block's output, same shape as `hidden`.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a cache of
    ///   the wrong shape,
    ///   ``EngineError/cacheCapacityExceeded(requested:capacity:)`` when the step
    ///   will not fit, ``EngineError/noBackendAvailable(operation:)`` when no
    ///   backend can hold the cache at this length, and whatever a loader or a
    ///   backend throws.
    /// - Complexity: O(*t* · *d* · (*d* + *f*)) for *t* tokens, *d* wide, with a
    ///   feed-forward of *f*, plus O(*t* · *n* · *d*) for the attention over a
    ///   cache holding *n* positions. The second term is the one that grows
    ///   through a conversation.
    public func forward(
        hidden: TensorView, positions: [Int], cache: any KeyValueCache
    ) throws(EngineError) -> MutableTensor {
        let heads = architecture.headCount
        let keyValueHeads = architecture.keyValueHeadCount
        let headDimension = architecture.headDimension
        let tokens = positions.count
        guard cache.shape.layerCount > index,
            cache.shape.keyValueHeadCount == keyValueHeads,
            cache.shape.headDimension == headDimension
        else {
            throw EngineError.shapeMismatch(
                expected: [architecture.layerCount, keyValueHeads, headDimension],
                actual: [
                    cache.shape.layerCount, cache.shape.keyValueHeadCount,
                    cache.shape.headDimension,
                ])
        }

        // --- Attention ---
        let normalised = try normalise(hidden, gain: names.attentionNorm)
        var queries = try project(normalised, by: names.query)
        var keys = try project(normalised, by: names.key)
        let values = try project(normalised, by: names.value)

        queries = try rotate(queries, positions: positions, heads: heads, dim: headDimension)
        keys = try rotate(keys, positions: positions, heads: keyValueHeads, dim: headDimension)
        try cache.append(
            keys: try keys.view(named: "keys"), values: try values.view(named: "values"),
            layer: index, tokenCount: tokens)

        let attended = try attend(
            queries: queries, cache: cache, tokens: tokens,
            heads: heads, headDimension: headDimension)
        let projected = try project(try attended.view(), by: names.attentionOutput)
        let afterAttention = try add(hidden, projected)

        // --- Feed-forward ---
        let normalisedAgain = try normalise(try afterAttention.view(), gain: names.feedForwardNorm)
        let gate = try project(normalisedAgain, by: names.gate)
        let up = try project(normalisedAgain, by: names.up)

        let activationRequest = try ActivationRequest(
            input: try up.view(), gate: try gate.view(), kind: architecture.activation)
        var activated = MutableTensor(dataType: .float32, shape: up.shape)
        try dispatcher.backend(for: activationRequest.descriptor)
            .activation(activationRequest, into: &activated)

        let down = try project(try activated.view(), by: names.down)
        return try add(try afterAttention.view(), down)
    }

    // MARK: - Steps

    private func normalise(
        _ input: TensorView, gain name: String
    ) throws(EngineError) -> TensorView {
        let request = try NormalisationRequest(
            input: input, gain: try weights.view(of: name), epsilon: architecture.normEpsilon)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        return try output.view()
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
            input: try input.view(), headDimension: dim, headCount: heads,
            positions: positions, theta: architecture.ropeTheta,
            pairing: architecture.ropePairing)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rotaryEmbedding(request, into: &output)
        return output
    }

    /// Scaled dot-product attention over the cache, with grouped queries and
    /// causal masking.
    ///
    /// Iterated over *key/value* heads on the outside and the query heads that
    /// share each of them on the inside, so a plane is read once per group
    /// rather than once per query head. That is what grouped-query attention is
    /// for, and it is also what makes the bytes this block moves equal the
    /// number the roofline was given for it.
    ///
    /// Causal masking is an offset rather than a mask tensor: row *r* of this
    /// step sits at cache index `length - tokens + r`, so everything at or
    /// before that index is visible and everything after it is not. A
    /// single-token step therefore masks nothing, which is correct — a cache
    /// holds only the past.
    ///
    /// - Complexity: O(*heads* · *tokens* · *length* · *headDim*).
    private func attend(
        queries: MutableTensor, cache: any KeyValueCache, tokens: Int,
        heads: Int, headDimension: Int
    ) throws(EngineError) -> MutableTensor {
        var output = MutableTensor(
            dataType: .float32, shape: try TensorShape([heads * headDimension, tokens]))
        let length = cache.length(ofLayer: index)
        guard length > 0, tokens > 0 else { return output }

        // Priced before it is run. The reduction's cost is dominated by the
        // cache rather than by its arithmetic, so a backend whose working set
        // cannot hold the cache at this length declines here instead of part-way
        // through a block. Selection only — the loops below are the oracle's,
        // and a backend that wants to *run* this asks for the whole region.
        _ = try dispatcher.backend(
            for: OperationDescriptor(
                kind: tokens == 1 ? .gemv : .gemm,
                rows: tokens, columns: length, inner: headDimension, batchCount: heads,
                weightQuantisation: cache.shape.storage,
                keyValueCacheByteCount: cache.shape.bytesReadBesideOnePlane(length: length)))

        let queryValues = try queries.toFloat32Array()
        let scale = 1 / Float(headDimension).squareRoot()
        var keyScratch = MutableTensor(
            dataType: .float32, shape: try TensorShape([headDimension, length]))
        var valueScratch = MutableTensor(
            dataType: .float32, shape: try TensorShape([length, headDimension]))
        var scores = [Float](repeating: 0, count: tokens * length)

        for keyValueHead in 0..<cache.shape.keyValueHeadCount {
            try cache.read(.keys, layer: index, head: keyValueHead, into: &keyScratch)
            try cache.read(.values, layer: index, head: keyValueHead, into: &valueScratch)
            let keyValues = try keyScratch.toFloat32Array()
            let valueValues = try valueScratch.toFloat32Array()

            for head in 0..<heads
            where architecture.keyValueHead(forQueryHead: head) == keyValueHead {
                for query in 0..<tokens {
                    for key in 0..<length {
                        var total: Float = 0
                        for element in 0..<headDimension {
                            let q = queryValues[
                                query * heads * headDimension + head * headDimension + element]
                            total += q * keyValues[key * headDimension + element]
                        }
                        scores[query * length + key] = total
                    }
                }
                let attentionWeights = try weightScores(
                    scores, tokens: tokens, length: length, scale: scale)

                output.withMutableSpan(of: Float.self) { destination in
                    for query in 0..<tokens {
                        for element in 0..<headDimension {
                            var total: Float = 0
                            for key in 0..<length {
                                // Values are stored element-major, so this walk
                                // over positions is contiguous.
                                total += attentionWeights[query * length + key]
                                    * valueValues[element * length + key]
                            }
                            destination[
                                query * heads * headDimension + head * headDimension + element] =
                                total
                        }
                    }
                }
            }
        }
        return output
    }

    /// - Complexity: O(*tokens* · *length*).
    private func weightScores(
        _ scores: [Float], tokens: Int, length: Int, scale: Float
    ) throws(EngineError) -> [Float] {
        let request = try SoftmaxRequest(
            input: try floatView(scores, shape: [length, tokens]),
            scale: scale, causalOffset: length - tokens)
        var weighted = MutableTensor(
            dataType: .float32, shape: try TensorShape([length, tokens]))
        try dispatcher.backend(for: request.descriptor).softmax(request, into: &weighted)
        return try weighted.toFloat32Array()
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

    private func floatView(
        _ values: [Float], shape: [Int]
    ) throws(EngineError) -> TensorView {
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape(shape))
        tensor.withMutableSpan(of: Float.self) { destination in
            for index in 0..<destination.count { destination[index] = values[index] }
        }
        return try tensor.view()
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
