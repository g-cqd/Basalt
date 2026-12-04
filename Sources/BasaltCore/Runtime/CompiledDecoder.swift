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
        var queryCosines: [MutableTensor]
        var querySines: [MutableTensor]
        var keyCosines: [MutableTensor]
        var keySines: [MutableTensor]
        /// Reusable staging buffer for per-layer token embeddings (`[pleWidth * layerCount, 1]`), empty when PLE is absent.
        var pleTokens: MutableTensor
        var pleRow: MutableTensor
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

    let rotarySpecs: [RotaryTableSpec]
    let dispatcher: BackendDispatcher?

    init(
        compiled: any CompiledGraph, weights: ModelWeights, embedding: String,
        support: ArchitectureSupport, nodeCount: Int,
        dispatcher: BackendDispatcher? = nil
    ) throws(EngineError) {
        let architecture = weights.architecture
        self.compiled = compiled
        self.backend = compiled.backend
        self.nodeCount = nodeCount
        self.weights = weights
        self.embeddingName = embedding
        self.architecture = architecture
        self.support = support
        self.dispatcher = dispatcher
        let (specs, _) = try RotaryTableSpec.resolve(
            architecture: architecture, support: support, layerCount: architecture.layerCount)
        self.rotarySpecs = specs

        func buffer(_ width: Int) throws(EngineError) -> MutableTensor {
            MutableTensor(dataType: .float32, shape: try TensorShape([width, 1]))
        }
        var qCos: [MutableTensor] = []
        var qSin: [MutableTensor] = []
        var kCos: [MutableTensor] = []
        var kSin: [MutableTensor] = []
        for spec in specs {
            qCos.append(try buffer(spec.queryWidth))
            qSin.append(try buffer(spec.queryWidth))
            kCos.append(try buffer(spec.keyWidth))
            kSin.append(try buffer(spec.keyWidth))
        }
        let pleTotalWidth = (support.perLayerEmbedding?.width ?? 0) * architecture.layerCount
        self.state = Mutex(
            Staging(
                hidden: try buffer(architecture.embeddingDimension),
                row: MutableTensor(
                    dataType: .float32,
                    shape: try TensorShape([architecture.embeddingDimension])),
                queryCosines: qCos, querySines: qSin,
                keyCosines: kCos, keySines: kSin,
                pleTokens: try buffer(pleTotalWidth),
                pleRow: MutableTensor(
                    dataType: .float32, shape: try TensorShape([pleTotalWidth])),
                outputs: [
                    DecodeGraph.logitsName: try buffer(architecture.vocabularySize)
                ],
                chainQueryCosine: try buffer(0), chainQuerySine: try buffer(0),
                chainKeyCosine: try buffer(0), chainKeySine: try buffer(0)))
    }

    public func accepts(_ cache: any KeyValueCache) -> Bool {
        let maxHeadDim = rotarySpecs.map(\.headDimension).max() ?? architecture.headDimension
        let headMatch =
            rotarySpecs.count > 1
            ? cache.shape.headDimension >= maxHeadDim
            : cache.shape.headDimension == architecture.headDimension
        return compiled.accepts(cache)
            && cache.shape.layerCount >= 1
            && cache.shape.keyValueHeadCount == architecture.keyValueHeadCount
            && headMatch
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
        let specs = rotarySpecs
        let pleConfig = support.perLayerEmbedding
        let outcome: Result<[Float], EngineError> = state.withLock { state in
            do throws(EngineError) {
                try LanguageModel.gather(
                    token: token, from: table, scale: support.embeddingScale, index: 0,
                    into: &state.hidden, row: &state.row)
                var inputs: [String: TensorView] = [
                    DecodeGraph.hiddenName: try state.hidden.view(named: DecodeGraph.hiddenName)
                ]
                for (i, spec) in specs.enumerated() {
                    let schedule = DecodeGraphBuilder.RotaryTables.Schedule(
                        headDimension: spec.headDimension, pairing: architecture.ropePairing,
                        inverseFrequencies: spec.inverseFrequencies)
                    DecodeGraphBuilder.RotaryTables.fill(
                        cosine: &state.queryCosines[i], sine: &state.querySines[i],
                        positions: [position], heads: spec.queryHeads, schedule: schedule)
                    DecodeGraphBuilder.RotaryTables.fill(
                        cosine: &state.keyCosines[i], sine: &state.keySines[i],
                        positions: [position], heads: spec.keyValueHeads, schedule: schedule)
                    inputs[spec.queryCosineName] = try state.queryCosines[i]
                        .view(
                            named: spec.queryCosineName)
                    inputs[spec.querySineName] = try state.querySines[i]
                        .view(
                            named: spec.querySineName)
                    inputs[spec.keyCosineName] = try state.keyCosines[i]
                        .view(
                            named: spec.keyCosineName)
                    inputs[spec.keySineName] = try state.keySines[i]
                        .view(
                            named: spec.keySineName)
                }
                if let pleConfig {
                    try PerLayerEmbeddings.gatherTokenRows(
                        tokens: [token], config: pleConfig, weights: weights,
                        layerRange: 0 ..< architecture.layerCount,
                        into: &state.pleTokens, rowBuffer: &state.pleRow)
                    inputs[DecodeGraph.perLayerTokenInputName] = try state.pleTokens.view(
                        named: DecodeGraph.perLayerTokenInputName)
                }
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
