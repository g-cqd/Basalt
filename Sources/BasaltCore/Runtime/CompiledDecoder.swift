import Synchronization

import func Foundation.tanhf

/// A whole decode step compiled into one region. `Sendable` via a `Mutex`, not an actor, since `execute` is synchronous with no `await` and the lock exists because concurrent tokens would overwrite each other's shared staging buffers.
public final class CompiledDecoder: Sendable {
    public let backend: BackendIdentifier

    /// Nodes in the compiled region, not kernel launches — a backend may need more than one per node (the GPU's attention node needs three).
    public let nodeCount: Int

    public var dispatchOverheadSeconds: Double { compiled.dispatchOverheadSeconds }

    public var averageDeviceSeconds: Double { compiled.averageDeviceSeconds }

    public var averageSubmissionSeconds: Double { compiled.averageSubmissionSeconds }

    public var averageEncodeSeconds: Double { compiled.averageEncodeSeconds }

    public var submissionCount: Int { compiled.submissionCount }

    let compiled: any CompiledGraph
    let weights: ModelWeights
    let embeddingName: String
    let architecture: ArchitectureMetadata
    let support: ArchitectureSupport
    let state: Mutex<Staging>

    struct Staging: ~Copyable {
        var hidden: MutableTensor
        var row: MutableTensor
        var queryCosine: MutableTensor
        var querySine: MutableTensor
        var keyCosine: MutableTensor
        var keySine: MutableTensor
        // Reused rather than rebuilt per call: a fresh copy-on-write reference here would force a 196 KB allocation on every token's first write.
        var outputs: [String: MutableTensor]

        /// Zero until a chain is requested; kept separate from the single-step tables so the unchained path's cost is unchanged.
        var chainSteps = 0

        // Four stored properties, not one optional struct: lifting them out of the lock to fill would add a COW reference and reallocate the whole table every batch.
        var chainQueryCosine: MutableTensor
        var chainQuerySine: MutableTensor
        var chainKeyCosine: MutableTensor
        var chainKeySine: MutableTensor
    }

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
                chainQueryCosine: try buffer(0), chainQuerySine: try buffer(0),
                chainKeyCosine: try buffer(0), chainKeySine: try buffer(0)))
    }

    public func accepts(_ cache: any KeyValueCache) -> Bool {
        compiled.accepts(cache)
            && cache.shape.layerCount >= 1
            && cache.shape.keyValueHeadCount == architecture.keyValueHeadCount
            && cache.shape.headDimension == architecture.headDimension
    }

    /// `position` must be explicit, not derived from the cache's length — a rolled-back cache and a fresh one can share a length but mean different absolute positions.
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

    // Applied here, not in the region, so it happens for every backend — including ones whose kernels this package doesn't own.
    private func softcap(_ logits: inout [Float]) {
        guard let cap = support.finalLogitSoftcap, cap != 0 else { return }
        let reciprocal = 1 / cap
        for index in logits.indices {
            logits[index] = cap * tanhf(logits[index] * reciprocal)
        }
    }
}
