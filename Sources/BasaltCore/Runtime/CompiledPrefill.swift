import Synchronization

/// A whole prompt chunk compiled into one region: `n` embedding rows in, `n` normalised residual rows out. `Sendable` via a `Mutex` for the reason `CompiledDecoder` gives: shared staging buffers, and `execute` is synchronous so an actor would add a hop and no safety.
public final class CompiledPrefill: Sendable {
    public let backend: BackendIdentifier

    /// Fixed at compile time — a chunk of a different length needs a different region.
    public let tokenCount: Int

    public let nodeCount: Int

    public var averageDeviceSeconds: Double { compiled.averageDeviceSeconds }

    let compiled: any CompiledGraph
    private let weights: ModelWeights
    private let embeddingName: String
    private let architecture: ArchitectureMetadata
    private let support: ArchitectureSupport
    private let state: Mutex<Staging>

    private struct Staging: ~Copyable {
        var hidden: MutableTensor
        var row: MutableTensor
        var queryCosine: MutableTensor
        var querySine: MutableTensor
        var keyCosine: MutableTensor
        var keySine: MutableTensor
        var outputs: [String: MutableTensor]
    }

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

    public func accepts(_ cache: any KeyValueCache) -> Bool {
        compiled.accepts(cache)
            && cache.shape.layerCount >= 1
            && cache.shape.keyValueHeadCount == architecture.keyValueHeadCount
            && cache.shape.headDimension == architecture.headDimension
    }

    /// `positions` must be explicit, not derived from the cache's length — a rolled-back cache and a fresh one can share a length but mean different absolute positions.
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
