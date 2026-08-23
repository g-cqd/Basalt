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
/// tensor* rather than as bad output. It is resolved once, here, by presence
/// and by what the metadata declares, and never again.
///
/// ### Concurrency
/// A `Sendable` value holding immutable weights and a dispatcher. Two tasks may
/// call ``forward(tokens:positions:cache:)`` at once provided they pass
/// different caches — the mutable state of a generation lives entirely in the
/// cache, which is what lets a draft model and a target model be two values of
/// this type sharing nothing.
public struct LanguageModel: Sendable {
    /// The model's shape, for a caller sizing a cache or a budget.
    public let architecture: ArchitectureMetadata

    private let weights: ModelWeights
    private let dispatcher: BackendDispatcher
    private let layers: [TransformerLayer]

    /// `[embeddingDimension, vocabularySize]`, one row per token.
    private let embeddingName: String

    /// The gain of the normalisation that precedes the head.
    private let outputNormName: String

    /// The head's weights — the embedding matrix itself when the model ties
    /// them.
    private let outputName: String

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
    /// user's cache already half full.
    ///
    /// - Parameter layerCount: how many of the checkpoint's blocks to run,
    ///   counted from the first. `nil` runs all of them, which is the only
    ///   configuration that computes what the checkpoint means.
    ///
    ///   A prefix is offered for one reason: it is how a draft model is built
    ///   when no smaller checkpoint sharing the vocabulary exists. Speculation
    ///   needs a *cheap* proposer, not a correct one — every proposal is
    ///   verified against the full model and a wrong one is discarded — so a
    ///   truncated stack is a legitimate draft in a way it is never a
    ///   legitimate model. Anything else built on a prefix is reading the
    ///   residual stream half way through and calling it an answer.
    /// - Throws: ``EngineError/missingTensor(name:)`` when the embedding or the
    ///   final normalisation is absent under either convention, or
    ///   ``EngineError/invalidShape(dimensions:)`` for a layer count outside
    ///   `1 ... architecture.layerCount`.
    /// - Complexity: O(*layers*) dictionary lookups. No tensor bytes are
    ///   touched, so this stays a header-only operation on a mapped file.
    public init(
        weights: ModelWeights, dispatcher: BackendDispatcher, layerCount: Int? = nil
    ) throws(EngineError) {
        let depth = layerCount ?? weights.architecture.layerCount
        guard depth > 0, depth <= weights.architecture.layerCount else {
            throw EngineError.invalidShape(dimensions: [depth, weights.architecture.layerCount])
        }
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
        // The head's *absence* is what says the embeddings are tied, in both
        // conventions: llama.cpp emits no `output.weight` for a tied model and
        // a Hugging Face export omits `lm_head.weight`. The metadata flag is
        // corroboration when a converter propagated it and cannot be required,
        // because ``ArchitectureMetadata/tiesWordEmbeddings`` defaults to
        // `false` and a defaulted `false` is indistinguishable from a stated
        // one — insisting on it rejects real models. The SmolLM2 fixtures are
        // exactly that case: tied, and silent about it.
        let head = weights.contains(convention.head) ? convention.head : convention.embedding

        var layers: [TransformerLayer] = []
        layers.reserveCapacity(depth)
        for index in 0..<depth {
            layers.append(
                try TransformerLayer(layer: index, of: weights, dispatcher: dispatcher))
        }

        self.architecture = weights.architecture
        self.weights = weights
        self.dispatcher = dispatcher
        self.layers = layers
        self.embeddingName = convention.embedding
        self.outputNormName = convention.norm
        self.outputName = head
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
    /// - Parameters:
    ///   - tokens: identifiers, in order. One for decode, the prompt for
    ///     prefill, `k + 1` for a speculative verification.
    ///   - positions: the absolute position of each token, for the rotary
    ///     embedding. Explicit rather than derived from the cache's length
    ///     because a rolled-back cache and a fresh one at the same length mean
    ///     different absolute positions.
    ///   - cache: this sequence's cache, which must cover every block.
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
        tokens: [Int], positions: [Int], cache: any KeyValueCache
    ) throws(EngineError) -> MutableTensor {
        guard tokens.count == positions.count, !tokens.isEmpty else {
            throw EngineError.shapeMismatch(
                expected: [positions.count], actual: [tokens.count])
        }
        guard cache.shape.layerCount >= layers.count else {
            throw EngineError.shapeMismatch(
                expected: [layers.count], actual: [cache.shape.layerCount])
        }
        var hidden = try embed(tokens)
        for layer in layers {
            hidden = try layer.forward(
                hidden: try hidden.view(named: "hidden"), positions: positions, cache: cache)
        }
        let normalised = try normalise(try hidden.view(named: "hidden"))
        return try project(normalised)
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
    private func embed(_ tokens: [Int]) throws(EngineError) -> MutableTensor {
        let width = architecture.embeddingDimension
        let table = try weights.view(of: embeddingName)
        var hidden = MutableTensor(
            dataType: .float32, shape: try TensorShape([width, tokens.count]))
        var row = MutableTensor(dataType: .float32, shape: try TensorShape([width]))
        for (index, token) in tokens.enumerated() {
            guard token >= 0, token < architecture.vocabularySize else {
                throw EngineError.shapeMismatch(
                    expected: [architecture.vocabularySize], actual: [token])
            }
            try BlockDequantiser.dequantise(try table.rows(token..<(token + 1)), into: &row)
            let values = try row.toFloat32Array()
            hidden.withMutableSpan(of: Float.self) { destination in
                for element in 0..<width {
                    destination[index * width + element] = values[element]
                }
            }
        }
        return hidden
    }

    private func normalise(_ input: TensorView) throws(EngineError) -> TensorView {
        let request = try NormalisationRequest(
            input: input, gain: try weights.view(of: outputNormName),
            epsilon: architecture.normEpsilon)
        var output = MutableTensor(dataType: .float32, shape: input.shape)
        try dispatcher.backend(for: request.descriptor).rmsNorm(request, into: &output)
        return try output.view(named: "normalised")
    }

    private func project(_ input: TensorView) throws(EngineError) -> MutableTensor {
        let request = try MatrixMultiplyRequest(
            input: input, weights: try weights.view(of: outputName))
        var output = MutableTensor(dataType: .float32, shape: request.outputShape)
        try dispatcher.backend(for: request.descriptor).matrixMultiply(request, into: &output)
        return output
    }
}

extension LanguageModel {
    /// The logits of the last position, which is what a plain decode step wants.
    ///
    /// - Complexity: O(*vocabulary*) on top of the forward pass.
    public func logitsOfLastPosition(
        tokens: [Int], positions: [Int], cache: any KeyValueCache
    ) throws(EngineError) -> [Float] {
        let all = try forward(tokens: tokens, positions: positions, cache: cache)
        let vocabulary = architecture.vocabularySize
        let values = try all.toFloat32Array()
        return Array(values[((tokens.count - 1) * vocabulary)..<(tokens.count * vocabulary)])
    }
}
