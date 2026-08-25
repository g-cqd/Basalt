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
/// ### What this block will and will not do
/// It runs the llama shape — two normalisations, four attention projections
/// with no bias, a gated feed-forward, one rotation of the whole head — plus
/// the extra terms a checkpoint announces by shipping a tensor for them, which
/// ``LayerTensorNames`` resolves and this block computes when they are there:
/// a second normalisation on each sub-block's output, a per-head normalisation
/// of the queries and keys, a bias on any projection — and the two terms the
/// header announces instead, YaRN's temperature on the attention logits and
/// Gemma 2's `tanh` cap on them. Everything a checkpoint
/// might ask for beyond that is refused at construction by
/// ``ArchitectureSupport``, which is built here when the caller does not supply
/// one. A block that quietly dropped a term would produce fluent output and
/// there is no test downstream that would notice.
///
/// ### The reduction is this block's own, and it is not the oracle's
/// The two contractions in `TransformerLayer+Attention.swift` used to be
/// transcribed scalar loops, on the reasoning that a per-operation backend needs
/// something unfused to be checked against. That reasoning was about the wrong
/// code: ``ReferenceBackend`` is the oracle, this is not, and profiling a real
/// 795-token prefill found **93.7% of it inside those loops** — thirty times the
/// GPU matmuls they were feeding. They are now vectorised, and what checks them
/// is a dot product written out in the test suite at head widths and cache
/// lengths no checkpoint on disk exercises.
///
/// ### What a compiling backend would do instead
/// A backend that compiles takes the whole region — score, softmax, weighted sum
/// — as one ``ComputeGraph``, with the cache among the values it holds resident
/// rather than streams. Nothing here changes when it arrives: it is a second
/// conformance to ``KeyValueCache`` and a region the planner already knows how
/// to hand over. On a small model that backend has to earn its place against a
/// vectorised host reduction now costing about ten milliseconds a token at 795
/// positions, against a measured 145-193 µs for every synchronous GPU round trip
/// it would add.
public struct TransformerLayer: Sendable {
    // The three the attention reduction needs are not `private`, because it
    // lives in `TransformerLayer+Attention.swift` and Swift's `private` does
    // not cross a file. Everything only the projections touch stays private.
    let dispatcher: BackendDispatcher
    let architecture: ArchitectureMetadata
    private let names: LayerTensorNames
    private let weights: ModelWeights

    /// The frequency series *this block* rotates by, resolved once.
    ///
    /// This block's rather than the model's, because Gemma 3 and Gemma 4 give
    /// their local blocks a base of 10 000 and their global blocks 1 000 000.
    /// The series is picked out of ``ArchitectureSupport/rotary`` at
    /// construction, so the per-token path still reads one array and knows
    /// nothing about patterns.
    private let inverseFrequencies: [Float]

    /// The base ``inverseFrequencies`` was derived from, carried so that the
    /// request states the same rotation twice rather than a table from one base
    /// and a fallback from another.
    private let ropeTheta: Float

    /// What the checkpoint's RoPE scaling multiplies the attention logits by —
    /// YaRN's attention temperature, and 1 for every other scheme.
    let attentionScale: Float

    /// What the attention scores are squashed towards inside the softmax, and
    /// `nil` for the checkpoints that do not cap them.
    let attentionSoftcap: Float?

    /// Which block this is, and therefore which slice of the cache it owns.
    let index: Int

    /// - Parameter support: what the runtime has decided it can honour about
    ///   this checkpoint. Supplied by ``LanguageModel`` so that a thirty-block
    ///   model resolves it once; built here when absent, so a block used on its
    ///   own is refused for the same reasons a whole model would be.
    /// - Throws: ``EngineError/missingTensor(name:)`` when the block's tensors
    ///   are not present under either naming convention, or
    ///   ``EngineError/unsupportedArchitecture(feature:detail:)`` when the
    ///   checkpoint needs a term this block does not compute.
    public init(
        layer index: Int, of weights: ModelWeights, dispatcher: BackendDispatcher,
        support: ArchitectureSupport? = nil
    ) throws(EngineError) {
        let resolved: ArchitectureSupport
        if let support {
            resolved = support
        } else {
            resolved = try ArchitectureSupport(of: weights)
        }
        self.dispatcher = dispatcher
        self.architecture = weights.architecture
        self.names = try LayerTensorNames(layer: index, in: weights)
        self.weights = weights
        self.inverseFrequencies = resolved.rotary.table(ofLayer: index)
        self.ropeTheta = resolved.rotary.base(ofLayer: index)
        self.attentionScale = resolved.attentionScale
        self.attentionSoftcap = resolved.attentionLogitSoftcap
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
    ///   - scratch: where the dozen intermediate buffers this block needs come
    ///     from. Optional because the arithmetic does not depend on it; supplied
    ///     by a generation loop, which is the only caller that runs this often
    ///     enough for the allocator to show up in a profile.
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
        hidden: TensorView, positions: [Int], cache: any KeyValueCache,
        scratch: ScratchArena? = nil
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
        let normalised = try normalise(hidden, gain: names.attentionNorm, scratch: scratch)
        let normalisedView = try normalised.view()
        let projectedQueries = try project(
            normalisedView, by: names.query, bias: names.queryBias, scratch: scratch)
        let projectedKeys = try project(
            normalisedView, by: names.key, bias: names.keyBias, scratch: scratch)
        let values = try project(
            normalisedView, by: names.value, bias: names.valueBias, scratch: scratch)

        // Between the projection and the rotation, which is where Gemma3 and
        // Qwen3 put it and the only place it can go: RoPE preserves each head's
        // norm, so with a uniform gain the two orders agree and with the
        // non-uniform gains these checkpoints actually ship they do not.
        let normalisedQueries = try normalisePerHead(
            projectedQueries, gain: names.queryNorm, heads: heads, headDimension: headDimension,
            tokens: tokens, scratch: scratch)
        let normalisedKeys = try normalisePerHead(
            projectedKeys, gain: names.keyNorm, heads: keyValueHeads, headDimension: headDimension,
            tokens: tokens, scratch: scratch)

        let queries = try rotate(
            normalisedQueries, positions: positions, heads: heads, dim: headDimension,
            scratch: scratch)
        let keys = try rotate(
            normalisedKeys, positions: positions, heads: keyValueHeads, dim: headDimension,
            scratch: scratch)
        try cache.append(
            keys: try keys.view(named: "keys"), values: try values.view(named: "values"),
            layer: index, tokenCount: tokens)
        scratch?.give(keys)
        scratch?.give(values)

        let attended = try attend(
            queries: queries, cache: cache, tokens: tokens,
            heads: heads, headDimension: headDimension, scratch: scratch)
        scratch?.give(queries)
        let projected = try project(
            try attended.view(), by: names.attentionOutput, bias: names.attentionOutputBias,
            scratch: scratch)
        scratch?.give(attended)
        // `add` writes into its right-hand operand and returns it, so the
        // residual stream now lives in the buffer handed to it and must not be
        // recycled.
        let afterAttention = try add(
            hidden,
            try postNormalise(projected, gain: names.attentionPostNorm, scratch: scratch))

        // --- Feed-forward ---
        let normalisedAgain = try normalise(
            try afterAttention.view(), gain: names.feedForwardNorm, scratch: scratch)
        let againView = try normalisedAgain.view()
        // The gate's bias is added by the projection and therefore *before* the
        // activation below, which is the one ordering point in the feed-forward:
        // `silu(Wx + b)` and `silu(Wx) + b` have the same shape and the same
        // magnitude and are different models.
        let gate = try project(againView, by: names.gate, bias: names.gateBias, scratch: scratch)
        let up = try project(againView, by: names.up, bias: names.upBias, scratch: scratch)
        scratch?.give(normalisedAgain)

        let activationRequest = try ActivationRequest(
            input: try up.view(), gate: try gate.view(), kind: architecture.activation)
        var activated = scratch?.take(dataType: .float32, shape: up.shape)
            ?? MutableTensor(dataType: .float32, shape: up.shape)
        try dispatcher.backend(for: activationRequest.descriptor)
            .activation(activationRequest, into: &activated)
        scratch?.give(gate)
        scratch?.give(up)

        let down = try project(
            try activated.view(), by: names.down, bias: names.downBias, scratch: scratch)
        scratch?.give(activated)
        let output = try add(
            try afterAttention.view(),
            try postNormalise(down, gain: names.feedForwardPostNorm, scratch: scratch))
        scratch?.give(afterAttention)
        scratch?.give(normalised)
        return output
    }

    // MARK: - Steps

    private func normalise(
        _ input: TensorView, gain name: String, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let request = try NormalisationRequest(
            input: input, gain: try weights.view(of: name), epsilon: architecture.normEpsilon)
        var output = scratch?.take(dataType: .float32, shape: input.shape)
            ?? MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        return output
    }

    /// Normalises each head of a projection over its own width, or hands it
    /// back untouched when the checkpoint has no such gain.
    ///
    /// **The axis is the whole difficulty.** A projected query is
    /// `[heads · headDimension, tokens]`, and ``NormalisationRequest`` takes the
    /// axis it reduces over from ``TensorShape/leadingDimension`` — so the
    /// obvious call normalises over every head at once and produces one scale
    /// where there should be `heads` of them. It would not even fail loudly: a
    /// `headDimension`-long gain against a `heads · headDimension`-long row is
    /// a shape mismatch, but a single-head model has the two the same and every
    /// other model gets a head with an unusual magnitude quietly flattened into
    /// its neighbours.
    ///
    /// The fix is a *view*, not a copy. `MutableTensor` is `Data`-backed and
    /// the projection is already laid out head-major within each token, so
    /// re-describing the same bytes as `[headDimension, heads · tokens]` is a
    /// retain and makes each row exactly one head of one token. The result is
    /// re-described back the same way.
    ///
    /// - Complexity: O(*tokens* · *heads* · *headDimension*), no copy.
    private func normalisePerHead(
        _ input: consuming MutableTensor, gain name: String?, heads: Int, headDimension: Int,
        tokens: Int, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        guard let name else { return input }
        let shape = input.shape
        let perHead = try TensorShape([headDimension, heads * tokens])
        let reinterpreted = try MutableTensor(
            dataType: input.dataType, shape: perHead, bytes: input.bytes)
        let request = try NormalisationRequest(
            input: try reinterpreted.view(named: name), gain: try weights.view(of: name),
            epsilon: architecture.normEpsilon)
        var output = scratch?.take(dataType: .float32, shape: perHead)
            ?? MutableTensor(dataType: .float32, shape: perHead)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        scratch?.give(input)
        return try MutableTensor(dataType: .float32, shape: shape, bytes: output.bytes)
    }

    /// Normalises a sub-block's output on its way back to the residual stream,
    /// or hands it back untouched when the checkpoint has no such gain.
    ///
    /// **Why the placement is the whole point.** Gemma2, Gemma3 and OLMo2
    /// compute `x + norm_post(f(norm_pre(x)))`, not `norm_post(x + f(...))` and
    /// not `x + f(...)`. All three are finite, all three keep the residual
    /// stream in range — the *pre*-normalisations see to that — and all three
    /// produce fluent text. Only one of them is the model the checkpoint holds,
    /// so the term goes here, between the projection and the addition, and
    /// nowhere else.
    ///
    /// The row length is already the residual width, so this is the same
    /// primitive the block's two pre-normalisations use with no reshaping.
    ///
    /// - Complexity: O(*tokens* · *width*).
    private func postNormalise(
        _ input: consuming MutableTensor, gain name: String?, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        guard let name else { return input }
        let normalised = try normalise(
            try input.view(named: "sub-block output"), gain: name, scratch: scratch)
        scratch?.give(input)
        return normalised
    }

    /// One linear projection, with whatever bias the checkpoint ships beside it.
    ///
    /// ``MatrixMultiplyRequest`` has always carried a bias and every backend
    /// has always applied it; what was missing was a name to look it up by.
    /// That is the whole of what a Qwen2's attention biases needed, and it is
    /// why they were refused rather than approximated: the arithmetic was
    /// already here and the resolution was not.
    ///
    /// - Complexity: O(*rows* · *columns* · *inner*) in the backend, unchanged
    ///   by the bias — it is one add per output, not one per multiply.
    private func project(
        _ input: TensorView, by name: String, bias biasName: String? = nil,
        scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        // `Optional.map` cannot carry a typed throw, so the bias is fetched
        // with a plain branch rather than widening the error type for one
        // optional.
        var bias: TensorView?
        if let biasName { bias = try weights.view(of: biasName) }
        let request = try MatrixMultiplyRequest(
            input: input, weights: try weights.view(of: name), bias: bias)
        var output = scratch?.take(dataType: .float32, shape: request.outputShape)
            ?? MutableTensor(dataType: .float32, shape: request.outputShape)
        try dispatcher.backend(for: request.descriptor).matrixMultiply(request, into: &output)
        return output
    }

    private func rotate(
        _ input: consuming MutableTensor, positions: [Int], heads: Int, dim: Int,
        scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let shape = input.shape
        let request = try RotaryRequest(
            input: try input.view(), headDimension: dim, headCount: heads,
            positions: positions, theta: ropeTheta,
            pairing: architecture.ropePairing, inverseFrequencies: inverseFrequencies)
        var output = scratch?.take(dataType: .float32, shape: shape)
            ?? MutableTensor(dataType: .float32, shape: shape)
        try dispatcher.backend(for: request.descriptor).rotaryEmbedding(request, into: &output)
        scratch?.give(input)
        return output
    }

    private func add(
        _ lhs: TensorView, _ rhs: consuming MutableTensor
    ) throws(EngineError) -> MutableTensor {
        let left = try lhs.materialisedFloat32()
        var output = rhs
        output.withMutableSpan(of: Float.self) { destination in
            for index in 0..<destination.count { destination[index] += left[index] }
        }
        return output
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
