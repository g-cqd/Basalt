import Synchronization

/// A whole prompt chunk compiled into one region: `n` embedding rows in, `n`
/// normalised residual rows out.
///
/// **The same region as ``CompiledDecoder`` at a different width, and the reason
/// it exists is not the reason that one does.** A decode step is compiled to stop
/// paying 211 submissions per token, because submission is 95% of its wall time.
/// Prefill spends about 4% there, and compiling it buys something else entirely:
/// on the per-operation path a prompt's attention reduction runs on the *host* —
/// 45% of a 2.6-second prefill, vectorised and still two orders of magnitude
/// below the machine — and its normalisations, rotations and activations run on
/// the scalar oracle for another 26%. Neither has a Metal primitive to be routed
/// to, because ``MetalBackend`` deliberately ships none: they earn their place
/// only inside a shared command buffer. So a region is not how prefill is
/// *batched*. It is how prefill reaches the GPU at all.
///
/// **The head is outside**, and that is the one structural difference from a
/// decode region. A prompt wants the logits of its last position and nothing
/// else, so keeping the output projection inside would run it over every
/// position — 45 GFLOP of the 214 a 795-token prompt costs, to discard 794 rows
/// of the answer. The region therefore ends at the final normalisation and the
/// caller runs the head over one row, which is exactly what
/// ``LanguageModel/logitsOfLastPosition(tokens:positions:cache:scratch:)`` was
/// already doing.
///
/// **One width per region.** Every step's threadgroup count and every payload is
/// resolved when the region is compiled — that is what makes encoding it cost a
/// pipeline switch and four setters — so a region is compiled for the number of
/// positions it will be handed. A caller prefilling a 795-token prompt in chunks
/// of 512 wants two of these, and gets them: the weights behind them are wrapped
/// once and shared through ``WeightBufferCache``, so the second costs its
/// activation buffers and nothing else.
///
/// ### Concurrency
/// `Sendable` by way of a `Mutex`, for the reason ``CompiledDecoder`` gives: the
/// staging buffers are shared, so two concurrent chunks would overwrite each
/// other's rotation tables, and `execute` is synchronous so an actor would add a
/// hop and no safety.
public final class CompiledPrefill: Sendable {
    /// Which backend compiled the region.
    public let backend: BackendIdentifier

    /// Positions this region runs. A chunk of a different length needs a
    /// different region.
    public let tokenCount: Int

    /// Nodes in the compiled region.
    public let nodeCount: Int

    /// What the *device's* own clock says one chunk through this region costs,
    /// as a mean over the ones it has run.
    ///
    /// Forwarded from the region for the reason ``CompiledGraph`` gives: a
    /// chunk's wall time is host encode plus device execution plus the round
    /// trip that joins them, those three are removed by entirely different
    /// means, and a wall clock on a machine that is not idle cannot tell them
    /// apart. Summed across the regions a prompt is fed through — one per chunk
    /// width — this is the GPU time of one whole prefill, because every region
    /// runs once per pass.
    ///
    /// - Complexity: O(1).
    public var averageDeviceSeconds: Double { compiled.averageDeviceSeconds }

    private let compiled: any CompiledGraph
    private let weights: ModelWeights
    private let embeddingName: String
    private let architecture: ArchitectureMetadata
    private let support: ArchitectureSupport
    private let state: Mutex<Staging>

    /// Everything a chunk writes into, allocated once.
    private struct Staging: ~Copyable {
        var hidden: MutableTensor
        /// One embedding row, widened out of whatever packing the table holds.
        var row: MutableTensor
        var queryCosine: MutableTensor
        var querySine: MutableTensor
        var keyCosine: MutableTensor
        var keySine: MutableTensor
        var outputs: [String: MutableTensor]
    }

    /// - Parameters:
    ///   - compiled: the region, covering every node of the prefill lowering.
    ///   - tokenCount: the width it was lowered at.
    /// - Throws: ``EngineError/invalidShape(dimensions:)`` from a staging shape.
    /// - Complexity: O(1) allocations, all of them here.
    init(
        compiled: any CompiledGraph, weights: ModelWeights, embedding: String,
        support: ArchitectureSupport, tokenCount: Int, nodeCount: Int
    ) throws(EngineError) {
        let architecture = weights.architecture
        self.compiled = compiled
        self.backend = compiled.backend
        self.tokenCount = tokenCount
        self.nodeCount = nodeCount
        self.weights = weights
        self.embeddingName = embedding
        self.architecture = architecture
        self.support = support

        func buffer(_ width: Int) throws(EngineError) -> MutableTensor {
            MutableTensor(dataType: .float32, shape: try TensorShape([width, tokenCount]))
        }
        let queryWidth = architecture.headCount * architecture.headDimension
        let keyWidth = architecture.keyValueHeadCount * architecture.headDimension
        self.state = Mutex(
            Staging(
                hidden: try buffer(architecture.embeddingDimension),
                row: MutableTensor(
                    dataType: .float32,
                    shape: try TensorShape([architecture.embeddingDimension])),
                queryCosine: try buffer(queryWidth), querySine: try buffer(queryWidth),
                keyCosine: try buffer(keyWidth), keySine: try buffer(keyWidth),
                outputs: [
                    DecodeGraph.normalisedName: try buffer(architecture.embeddingDimension)
                ]))
    }

    /// Whether this region can run over `cache`.
    ///
    /// - Complexity: O(1).
    public func accepts(_ cache: any KeyValueCache) -> Bool {
        compiled.accepts(cache)
            && cache.shape.layerCount >= 1
            && cache.shape.keyValueHeadCount == architecture.keyValueHeadCount
            && cache.shape.headDimension == architecture.headDimension
    }

    /// Runs one chunk through the region.
    ///
    /// - Parameters:
    ///   - tokens: exactly ``tokenCount`` identifiers, in order.
    ///   - positions: their absolute positions, for the rotation. Explicit
    ///     rather than derived from the cache's length, because a rolled-back
    ///     cache and a fresh one at the same length mean different absolute
    ///     positions.
    ///   - cache: the sequence's cache, which the region's attention nodes
    ///     append to and reduce over. Causal masking inside the chunk is a bound
    ///     on the reduction's own loop: row *r* sees cached positions up to
    ///     `length - tokens + r`, so a position never attends to one after it.
    /// - Returns: `[embeddingDimension, tokens]` fp32 — the residual stream
    ///   after every block and the final normalisation.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a chunk of
    ///   the wrong length, a token outside the vocabulary, or a cache of the
    ///   wrong shape, and whatever the region throws.
    /// - Complexity: one submission, plus O(*tokens* · *d*) for the gather and
    ///   the rotation tables.
    public func normalisedStates(
        tokens: [Int], positions: [Int], cache: any KeyValueCache
    ) throws(EngineError) -> MutableTensor {
        guard tokens.count == tokenCount, positions.count == tokenCount else {
            throw EngineError.shapeMismatch(expected: [tokenCount], actual: [tokens.count])
        }
        for token in tokens where token < 0 || token >= architecture.vocabularySize {
            throw EngineError.shapeMismatch(
                expected: [architecture.vocabularySize], actual: [token])
        }
        let table = try weights.view(of: embeddingName)
        let tables = DecodeGraphBuilder.RotaryTables.standard
        let outcome: Result<MutableTensor, EngineError> = state.withLock { state in
            do throws(EngineError) {
                for (index, token) in tokens.enumerated() {
                    try LanguageModel.gather(
                        token: token, from: table, width: architecture.embeddingDimension,
                        scale: support.embeddingScale, index: index, into: &state.hidden,
                        row: &state.row)
                }
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &state.queryCosine, sine: &state.querySine, positions: positions,
                    heads: architecture.headCount, headDimension: architecture.headDimension,
                    pairing: architecture.ropePairing,
                    inverseFrequencies: support.inverseFrequencies)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &state.keyCosine, sine: &state.keySine, positions: positions,
                    heads: architecture.keyValueHeadCount,
                    headDimension: architecture.headDimension,
                    pairing: architecture.ropePairing,
                    inverseFrequencies: support.inverseFrequencies)
                let inputs: [String: TensorView] = [
                    DecodeGraph.hiddenName: try state.hidden.view(named: DecodeGraph.hiddenName),
                    tables.queryCosine: try state.queryCosine.view(named: tables.queryCosine),
                    tables.querySine: try state.querySine.view(named: tables.querySine),
                    tables.keyCosine: try state.keyCosine.view(named: tables.keyCosine),
                    tables.keySine: try state.keySine.view(named: tables.keySine),
                ]
                try compiled.execute(inputs: inputs, outputs: &state.outputs, cache: cache)
                guard let produced = state.outputs[DecodeGraph.normalisedName] else {
                    throw EngineError.missingTensor(name: DecodeGraph.normalisedName)
                }
                return .success(produced)
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }
}
