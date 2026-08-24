import func Foundation.tanhf

/// A whole decoder-only transformer: token identifiers in, logits out.
///
/// **Why this exists as a type.** ``TransformerLayer`` is enough to check that
/// the stack is arithmetically right, and not enough to measure anything: a
/// token rate is a property of the model, not of a block, and speculation is a
/// claim about *distributions over the vocabulary*, which only exist once the
/// output projection has run. Everything this engine wants to prove about decode
/// needs the whole forward pass, so the whole forward pass is a type.
///
/// It owns no arithmetic of its own. The embedding is a row gather, the blocks
/// are ``TransformerLayer``, and the head is one more
/// ``MatrixMultiplyRequest`` through the same dispatcher — so the model is
/// format-blind and backend-blind for exactly the reasons its parts are.
///
/// ### Tied embeddings are the normal case, not an exception
/// A model that reuses its embedding matrix as its output projection has no
/// `output.weight` tensor at all, so the difference surfaces as a *missing
/// tensor* rather than as bad output. It is resolved once, here, by what the
/// metadata declares and by presence, and never again.
///
/// The transpose the tying implies costs nothing, and it is worth saying why.
/// The embedding table is stored as one row of `embeddingDimension` per token,
/// and ``MatrixMultiplyRequest`` documents the engine's weight layout as `n` rows
/// of `k` computing `C = A · Bᵀ`. Those are the same layout: the table read as a
/// projection *is* its own transpose. So a tied head is the embedding tensor
/// handed to the same GEMM, with no repacking and no second copy of a matrix
/// that at 49152 by 576 is 28.3M weights. The layout is checked at construction
/// rather than assumed, because a converter that stored it the other way round
/// would produce a plausible logit row of the wrong width or, worse, the right
/// width and the wrong values.
///
/// ### Concurrency
/// A `Sendable` value holding immutable weights and a dispatcher. Two tasks may
/// call ``forward(tokens:positions:cache:scratch:)`` at once provided they pass
/// different caches — the mutable state of a generation lives entirely in the
/// cache, which is what lets a draft model and a target model be two values of
/// this type sharing nothing.
public struct LanguageModel: Sendable {
    /// The model's shape, for a caller sizing a cache or a budget.
    public let architecture: ArchitectureMetadata

    /// What the runtime decided it could honour about this checkpoint.
    public let support: ArchitectureSupport

    let weights: ModelWeights
    let dispatcher: BackendDispatcher
    private let layers: [TransformerLayer]

    /// `[embeddingDimension, vocabularySize]`, one row per token.
    let embeddingName: String

    /// The gain of the normalisation that precedes the head.
    let outputNormName: String

    /// The head's weights — the embedding matrix itself when the model ties
    /// them.
    let outputName: String

    /// The whole decode step compiled into one region, or `nil` when the model
    /// is running one operation at a time.
    ///
    /// Set by ``preparingDecode(over:)`` and readable so a caller can say which
    /// path it got without a profiler. Absent is not a failure: it is the state
    /// every model is constructed in, and the state a checkpoint or a machine
    /// that cannot be compiled stays in.
    public internal(set) var compiledDecoder: CompiledDecoder?

    /// Whether the head and the embedding are the same tensor, which is worth
    /// reporting: it halves what a caller must budget for the output projection
    /// and it is the difference a "missing" `output.weight` actually means.
    public var tiesWordEmbeddings: Bool { outputName == embeddingName }

    /// Candidate spellings for the three tensors outside the blocks, most
    /// specific first. Resolved by presence rather than by
    /// ``ModelWeights/format``, for the same reason ``LayerTensorNames`` is: a
    /// converter that mixes conventions then still loads.
    private static let conventions: [(embedding: String, norm: String, head: String)] = [
        ("token_embd.weight", "output_norm.weight", "output.weight"),
        ("model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"),
    ]

    /// Resolves every tensor the model needs and builds its blocks.
    ///
    /// Everything is resolved up front rather than per token: a missing tensor
    /// must fail before a generation starts, not thirty tokens into one with the
    /// user's cache already half full. The same is true of the architectural
    /// refusals — a checkpoint this runtime cannot honour is refused here, with
    /// the feature named.
    ///
    /// - Parameters:
    ///   - layerCount: how many of the checkpoint's blocks to run, counted from
    ///     the first. `nil` runs all of them, which is the only configuration
    ///     that computes what the checkpoint means.
    ///
    ///     A prefix is offered for one reason: it is how a draft model is built
    ///     when no smaller checkpoint sharing the vocabulary exists. Speculation
    ///     needs a *cheap* proposer, not a correct one — every proposal is
    ///     verified against the full model and a wrong one is discarded — so a
    ///     truncated stack is a legitimate draft in a way it is never a
    ///     legitimate model. Anything else built on a prefix is reading the
    ///     residual stream half way through and calling it an answer.
    ///   - scaling: the RoPE scaling to use, overriding the checkpoint's own
    ///     declaration. The escape hatch for a header whose `rope_scaling`
    ///     object did not survive its loader: the runtime refuses to guess, and
    ///     this is how a caller that knows tells it.
    /// - Throws: ``EngineError/missingTensor(name:)`` when the embedding or the
    ///   final normalisation is absent under either convention,
    ///   ``EngineError/shapeMismatch(expected:actual:)`` when the embedding
    ///   table is not `vocabularySize` rows of `embeddingDimension`,
    ///   ``EngineError/unsupportedArchitecture(feature:detail:)`` naming a term
    ///   the forward pass does not compute, or
    ///   ``EngineError/invalidShape(dimensions:)`` for a layer count outside
    ///   `1 ... architecture.layerCount`.
    /// - Complexity: O(*layers*) dictionary lookups. No tensor bytes are
    ///   touched, so this stays a header-only operation on a mapped file.
    public init(
        weights: ModelWeights, dispatcher: BackendDispatcher, layerCount: Int? = nil,
        scaling: RotaryScaling? = nil
    ) throws(EngineError) {
        let depth = layerCount ?? weights.architecture.layerCount
        guard depth > 0, depth <= weights.architecture.layerCount else {
            throw EngineError.invalidShape(dimensions: [depth, weights.architecture.layerCount])
        }
        let support = try ArchitectureSupport(of: weights, scaling: scaling)

        var resolved: (embedding: String, norm: String, head: String)?
        for convention in Self.conventions where weights.contains(convention.embedding) {
            resolved = convention
            break
        }
        guard let convention = resolved else {
            throw EngineError.missingTensor(name: Self.conventions[0].embedding)
        }
        guard weights.contains(convention.norm) else {
            throw EngineError.missingTensor(name: convention.norm)
        }
        // Two independent signals, and both are needed.
        //
        // The head's *absence* says the embeddings are tied in both conventions:
        // llama.cpp emits no `output.weight` for a tied model and a Hugging Face
        // export omits `lm_head.weight`. That alone cannot be required to be the
        // only signal, because ``ArchitectureMetadata/tiesWordEmbeddings``
        // defaults to `false` and a defaulted `false` is indistinguishable from
        // a stated one — insisting on the flag rejects real models. The SmolLM2
        // fixtures are exactly that case: tied, and silent about it.
        //
        // The flag, when a converter did propagate it, is authoritative in the
        // other direction: a checkpoint that says it ties and also ships a head
        // tensor is honoured as tied, which is what `transformers` does with the
        // same pair of facts. Preferring the tensor there would run a head the
        // model was not trained with.
        let head =
            weights.contains(convention.head) && !weights.architecture.tiesWordEmbeddings
            ? convention.head : convention.embedding
        try Self.checkHeadLayout(of: head, in: weights)

        var layers: [TransformerLayer] = []
        layers.reserveCapacity(depth)
        for index in 0..<depth {
            layers.append(
                try TransformerLayer(
                    layer: index, of: weights, dispatcher: dispatcher, support: support))
        }

        self.architecture = weights.architecture
        self.support = support
        self.weights = weights
        self.dispatcher = dispatcher
        self.layers = layers
        self.embeddingName = convention.embedding
        self.outputNormName = convention.norm
        self.outputName = head
        // Never compiled here: compiling runs a lowering, wires weights, and on
        // some backends invokes a model compiler, none of which belongs in a
        // synchronous initialiser. ``preparingDecode(over:)`` is the hook.
        self.compiledDecoder = nil
    }

    /// Checks the head tensor is `vocabularySize` rows of `embeddingDimension`.
    ///
    /// The one place the free transpose could go wrong. Both formats store a
    /// linear layer as output rows of input weights, and this engine's GEMM
    /// contracts over the leading axis — so an embedding table stored that way
    /// is a usable head and one stored the other way is not. Checked, because
    /// the wrong orientation at a square-ish shape produces a full logit row of
    /// nonsense rather than an error.
    ///
    /// - Complexity: O(1).
    private static func checkHeadLayout(
        of name: String, in weights: ModelWeights
    ) throws(EngineError) {
        let descriptor = try weights.descriptor(of: name)
        let width = weights.architecture.embeddingDimension
        let vocabulary = weights.architecture.vocabularySize
        let rows = descriptor.shape.dimensions.dropFirst().reduce(1, *)
        guard descriptor.shape.leadingDimension == width, rows == vocabulary else {
            throw EngineError.shapeMismatch(
                expected: [width, vocabulary],
                actual: [descriptor.shape.leadingDimension, rows])
        }
    }

    /// How many blocks the model has, which is what a cache must cover.
    public var layerCount: Int { layers.count }

    // MARK: - Forward

    /// Runs `tokens` through the whole model, appending to `cache`.
    ///
    /// **Every position gets logits, not just the last one.** That is what makes
    /// verification possible: a speculative round hands the target *k + 1*
    /// positions and needs the distribution at each of them, from one pass over
    /// the weights. Returning only the final row would mean *k* passes and no
    /// speculation.
    ///
    /// A prefill wants the opposite and should call
    /// ``logitsOfLastPosition(tokens:positions:cache:scratch:)``: at 49152 tokens
    /// wide, a 512-position chunk's logits are 100 MB that exist to have all but
    /// one row discarded.
    ///
    /// - Parameters:
    ///   - tokens: identifiers, in order. One for decode, the prompt for
    ///     prefill, `k + 1` for a speculative verification.
    ///   - positions: the absolute position of each token, for the rotary
    ///     embedding. Explicit rather than derived from the cache's length
    ///     because a rolled-back cache and a fresh one at the same length mean
    ///     different absolute positions.
    ///   - cache: this sequence's cache, which must cover every block.
    ///   - scratch: where intermediates come from, when a caller is running this
    ///     often enough to care.
    /// - Returns: `tokens.count` rows of `vocabularySize`, fp32 — logits, not
    ///   probabilities. Normalising is the sampler's decision and it needs the
    ///   raw values to apply a temperature.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when `tokens`
    ///   and `positions` disagree in length or a token is outside the
    ///   vocabulary, ``EngineError/missingTensor(name:)``, and whatever a block
    ///   or a backend throws.
    /// - Complexity: O(*t* · *layers* · *d* · (*d* + *f*)) for the blocks, plus
    ///   O(*t* · *d* · *vocabulary*) for the head, plus O(*t* · *layers* · *n* ·
    ///   *d*) for attention over a cache holding *n* positions. The head is not
    ///   a rounding error: at 49152 tokens against 576 wide it is 28.3M
    ///   multiply-accumulates, comparable to several blocks.
    public func forward(
        tokens: [Int], positions: [Int], cache: any KeyValueCache,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> MutableTensor {
        let normalised = try normalisedStates(
            tokens: tokens, positions: positions, cache: cache, scratch: scratch)
        return try project(try normalised.view(named: "normalised"), scratch: scratch)
    }

    /// The residual stream after every block and the final normalisation.
    ///
    /// Split out from ``forward(tokens:positions:cache:scratch:)`` so that the
    /// head can be run over a *row range* rather than over everything. That is
    /// the difference between a chunked prefill costing one GEMM per token and
    /// costing one, and between it allocating 100 MB of logits per chunk and
    /// allocating 200 KB.
    private func normalisedStates(
        tokens: [Int], positions: [Int], cache: any KeyValueCache, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        guard tokens.count == positions.count, !tokens.isEmpty else {
            throw EngineError.shapeMismatch(
                expected: [positions.count], actual: [tokens.count])
        }
        guard cache.shape.layerCount >= layers.count else {
            throw EngineError.shapeMismatch(
                expected: [layers.count], actual: [cache.shape.layerCount])
        }
        var hidden = try embed(tokens, scratch: scratch)
        for layer in layers {
            let next = try layer.forward(
                hidden: try hidden.view(named: "hidden"), positions: positions, cache: cache,
                scratch: scratch)
            scratch?.give(hidden)
            hidden = next
        }
        let normalised = try normalise(try hidden.view(named: "hidden"), scratch: scratch)
        scratch?.give(hidden)
        return normalised
    }

    // MARK: - Steps

    /// Gathers one row of the embedding matrix per token.
    ///
    /// A gather rather than a one-hot matrix product, which is the whole reason
    /// an embedding table is not priced as a projection: reading 576 weights per
    /// token instead of 28.3M is the difference between the table being free and
    /// being the most expensive thing in the model.
    ///
    /// - Complexity: O(*t* · *d*), touching only the pages of the rows named.
    private func embed(
        _ tokens: [Int], scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let width = architecture.embeddingDimension
        let table = try weights.view(of: embeddingName)
        let shape = try TensorShape([width, tokens.count])
        var hidden = scratch?.take(dataType: .float32, shape: shape)
            ?? MutableTensor(dataType: .float32, shape: shape)
        var row = MutableTensor(dataType: .float32, shape: try TensorShape([width]))
        for (index, token) in tokens.enumerated() {
            guard token >= 0, token < architecture.vocabularySize else {
                throw EngineError.shapeMismatch(
                    expected: [architecture.vocabularySize], actual: [token])
            }
            try Self.gather(
                token: token, from: table, width: width, scale: support.embeddingScale,
                index: index, into: &hidden, row: &row)
        }
        return hidden
    }

    private func normalise(
        _ input: TensorView, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let request = try NormalisationRequest(
            input: input, gain: try weights.view(of: outputNormName),
            epsilon: architecture.normEpsilon)
        var output = scratch?.take(dataType: .float32, shape: input.shape)
            ?? MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        return output
    }

    private func project(
        _ input: TensorView, scratch: ScratchArena?
    ) throws(EngineError) -> MutableTensor {
        let request = try MatrixMultiplyRequest(
            input: input, weights: try weights.view(of: outputName))
        var output = scratch?.take(dataType: .float32, shape: request.outputShape)
            ?? MutableTensor(dataType: .float32, shape: request.outputShape)
        try dispatcher.backend(for: request.descriptor).matrixMultiply(request, into: &output)
        softcap(&output)
        return output
    }

    /// Squashes the logits towards the checkpoint's cap, if it declared one.
    ///
    /// Host-side and after the projection, rather than as a backend operation,
    /// because it is two multiplies and a `tanh` over one row of the vocabulary
    /// and it must happen for *every* backend — including one whose kernel this
    /// package does not own. Pushing it into ``OperationKind`` would make it a
    /// term a backend could forget, which is the failure this whole area is
    /// organised against.
    ///
    /// The reciprocal is multiplied rather than the cap divided, matching
    /// llama.cpp's `ggml_scale(cur, 1/cap)`; at fp32 the two differ in the last
    /// bit and this package is measured against llama.cpp.
    ///
    /// - Complexity: O(*rows* · *vocabulary*), a no-op when uncapped.
    private func softcap(_ logits: inout MutableTensor) {
        guard let cap = support.finalLogitSoftcap, cap != 0 else { return }
        let reciprocal = 1 / cap
        logits.withMutableSpan(of: Float.self) { values in
            for index in 0..<values.count {
                values[index] = cap * tanhf(values[index] * reciprocal)
            }
        }
    }
}

extension LanguageModel {
    /// The logits of the last position, which is what a plain decode step and
    /// every prefill chunk want.
    ///
    /// The head runs over one row rather than over all of them. For a decode
    /// step the two are the same thing; for a 512-token prefill chunk the
    /// difference is 512 output projections against one, and 100 MB of logits
    /// against 200 KB. That is why a long prompt does not have to be fed to the
    /// model in one enormous batch to be cheap.
    ///
    /// - Complexity: O(*d* · *vocabulary*) on top of the blocks, independent of
    ///   how many tokens were fed.
    public func logitsOfLastPosition(
        tokens: [Int], positions: [Int], cache: any KeyValueCache,
        scratch: ScratchArena? = nil
    ) throws(EngineError) -> [Float] {
        // The compiled region is a *decode* region: one token, one submission.
        // A prefill chunk falls through to the loop below, where 211 round trips
        // are 4% of the wall time rather than 95%.
        if tokens.count == 1, let decoder = compiledDecoder, decoder.accepts(cache) {
            return try decoder.logits(
                token: tokens[0], position: positions[0], cache: cache)
        }
        let normalised = try normalisedStates(
            tokens: tokens, positions: positions, cache: cache, scratch: scratch)
        let last = try normalised.view(named: "normalised")
            .rows((tokens.count - 1)..<tokens.count)
        let logits = try project(last, scratch: scratch)
        return try logits.toFloat32Array()
    }
}
