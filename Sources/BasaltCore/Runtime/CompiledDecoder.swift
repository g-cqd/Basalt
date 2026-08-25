import Synchronization

import func Foundation.tanhf

/// A whole decode step compiled into one region, with everything a token needs
/// allocated once.
///
/// **What this replaces, and by how much.** The per-operation path submits 211
/// matmuls per token, each `commit(); waitUntilCompleted()`, at a measured
/// 145–193 µs per round trip — 25.9 ms of submission for arithmetic whose memory
/// roof is 1.55 ms. Encoding the same 211 kernels into one command buffer
/// measured 0.47 ms. This type is what makes that shape reachable: one
/// ``CompiledGraph/execute(inputs:outputs:cache:)`` per token, five inputs in,
/// one logit row out.
///
/// **Everything per-token is preallocated.** The embedding row, the four
/// rotation tables and the logit row are allocated at construction and reused,
/// because at 0.47 ms per token an allocation of the 196 KB logit row is a
/// measurable share of the budget rather than a rounding error.
///
/// ### Concurrency
/// `Sendable` by way of a `Mutex`, not an actor, for the reason
/// ``ANECompiledGraph`` gives: `execute` is synchronous and there is nothing to
/// `await`, so an actor would add a hop to a path whose whole budget is under a
/// millisecond. The lock is also genuinely required — the staging buffers are
/// shared, so two concurrent tokens would overwrite each other's rotation
/// tables.
public final class CompiledDecoder: Sendable {
    /// Which backend compiled the region, so a caller can say what it is running
    /// on without a profiler.
    public let backend: BackendIdentifier

    /// Nodes in the compiled region — 482 for a 30-layer llama-shaped model,
    /// against the 211 submissions the per-operation path makes for the matmuls
    /// alone. A node is not a kernel launch: a backend may need more than one,
    /// and the GPU's attention node needs three.
    public let nodeCount: Int

    /// Measured cost of the one submission this makes per token.
    public var dispatchOverheadSeconds: Double { compiled.dispatchOverheadSeconds }

    /// What the device's own clock says a token's region costs, averaged.
    ///
    /// Against the wall time of ``logits(token:position:cache:)`` this says how
    /// much of a token is arithmetic and how much is the host describing it.
    public var averageDeviceSeconds: Double { compiled.averageDeviceSeconds }

    /// What the host spent on the same submissions — staging, encoding,
    /// committing and waiting — averaged.
    ///
    /// Subtract ``averageDeviceSeconds`` from this and what is left is the cost
    /// of *describing* a token rather than computing it. That difference is the
    /// budget an indirect command buffer or a cheaper binding competes for, and
    /// it is the one number that says whether the next win is in Swift or in a
    /// kernel.
    public var averageSubmissionSeconds: Double { compiled.averageSubmissionSeconds }

    /// What the host spends describing one token, averaged.
    public var averageEncodeSeconds: Double { compiled.averageEncodeSeconds }

    /// Tokens this region has run, which is what the means are means over.
    public var submissionCount: Int { compiled.submissionCount }

    let compiled: any CompiledGraph
    let weights: ModelWeights
    let embeddingName: String
    let architecture: ArchitectureMetadata
    let support: ArchitectureSupport
    let state: Mutex<Staging>

    /// Everything a token writes into, allocated once.
    struct Staging: ~Copyable {
        var hidden: MutableTensor
        /// One embedding row, widened out of whatever packing the table holds.
        var row: MutableTensor
        var queryCosine: MutableTensor
        var querySine: MutableTensor
        var keyCosine: MutableTensor
        var keySine: MutableTensor
        /// Held here rather than rebuilt per call so the logit row is written in
        /// place: a second reference to a copy-on-write `MutableTensor` would
        /// make the region's first write allocate 196 KB per token.
        var outputs: [String: MutableTensor]

        /// Positions the four tables below hold, or zero before a chain has been
        /// asked for.
        ///
        /// **Held beside the single-step tables rather than replacing them.** The
        /// unchained path is still what a non-greedy, penalised or constrained
        /// run takes, and it must cost exactly what it cost before — so it keeps
        /// its own tables at their own width, and these start as empty
        /// allocations that a model which never chains never grows.
        var chainSteps = 0

        /// The rotation tables a chained submission stages, at ``chainSteps``
        /// positions rather than one.
        ///
        /// Four stored properties rather than one optional struct, and the
        /// reason is copy-on-write: lifting them out of the lock to fill them
        /// would put a second reference on each, and the fill would then
        /// allocate the whole table again every batch.
        var chainQueryCosine: MutableTensor
        var chainQuerySine: MutableTensor
        var chainKeyCosine: MutableTensor
        var chainKeySine: MutableTensor
    }

    /// - Parameters:
    ///   - compiled: the region, covering every node of ``DecodeGraph``.
    ///   - embedding: the embedding table's tensor name.
    /// - Throws: ``EngineError/invalidShape(dimensions:)`` from a staging shape.
    /// - Complexity: O(1) allocations, all of them here.
    init(
        compiled: any CompiledGraph, weights: ModelWeights, embedding: String,
        support: ArchitectureSupport, nodeCount: Int
    ) throws(EngineError) {
        let architecture = weights.architecture
        self.compiled = compiled
        self.backend = compiled.backend
        self.nodeCount = nodeCount
        self.weights = weights
        self.embeddingName = embedding
        self.architecture = architecture
        self.support = support

        func buffer(_ width: Int) throws(EngineError) -> MutableTensor {
            MutableTensor(dataType: .float32, shape: try TensorShape([width, 1]))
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
                    DecodeGraph.logitsName: try buffer(architecture.vocabularySize)
                ],
                // Empty until a chain is prepared, so a decoder that never
                // chains allocates nothing for one.
                chainQueryCosine: try buffer(0), chainQuerySine: try buffer(0),
                chainKeyCosine: try buffer(0), chainKeySine: try buffer(0)))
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

    /// Runs one token through the region and returns its logits.
    ///
    /// - Parameters:
    ///   - token: the identifier to embed.
    ///   - position: its absolute position, for the rotation. Explicit rather
    ///     than derived from the cache's length, because a rolled-back cache and
    ///     a fresh one at the same length mean different absolute positions.
    ///   - cache: the sequence's cache, which the region's attention nodes
    ///     append to and reduce over.
    /// - Returns: `vocabularySize` fp32 logits, softcapped if the checkpoint
    ///   declared a cap.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a token
    ///   outside the vocabulary or a cache of the wrong shape, and whatever the
    ///   region throws.
    /// - Complexity: one submission, plus O(*d*) for the gather and O(*heads* ·
    ///   *headDim*) for the rotation tables.
    public func logits(
        token: Int, position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> [Float] {
        guard token >= 0, token < architecture.vocabularySize else {
            throw EngineError.shapeMismatch(
                expected: [architecture.vocabularySize], actual: [token])
        }
        let table = try weights.view(of: embeddingName)
        let tables = DecodeGraphBuilder.RotaryTables.standard
        let outcome: Result<[Float], EngineError> = state.withLock { state in
            do throws(EngineError) {
                try LanguageModel.gather(
                    token: token, from: table, width: architecture.embeddingDimension,
                    scale: support.embeddingScale, index: 0, into: &state.hidden,
                    row: &state.row)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &state.queryCosine, sine: &state.querySine, positions: [position],
                    heads: architecture.headCount, headDimension: architecture.headDimension,
                    pairing: architecture.ropePairing,
                    inverseFrequencies: support.inverseFrequencies)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &state.keyCosine, sine: &state.keySine, positions: [position],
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
                guard let produced = state.outputs[DecodeGraph.logitsName] else {
                    throw EngineError.missingTensor(name: DecodeGraph.logitsName)
                }
                return .success(try produced.toFloat32Array())
            } catch {
                return .failure(error)
            }
        }
        var values = try outcome.get()
        softcap(&values)
        return values
    }

    /// Squashes the logits towards the checkpoint's cap, if it declared one.
    ///
    /// Here rather than in the region for the reason ``LanguageModel`` gives:
    /// it must happen for every backend, including one whose kernels this
    /// package does not own, so it is not a term a backend can forget.
    ///
    /// - Complexity: O(*vocabulary*), a no-op when uncapped.
    private func softcap(_ logits: inout [Float]) {
        guard let cap = support.finalLogitSoftcap, cap != 0 else { return }
        let reciprocal = 1 / cap
        for index in logits.indices {
            logits[index] = cap * tanhf(logits[index] * reciprocal)
        }
    }
}
