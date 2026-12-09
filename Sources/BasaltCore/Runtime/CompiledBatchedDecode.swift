import Synchronization

/// Multi-sequence batched decode compiled into one region: `B` independent sequences' embedding rows in, `B`
/// vocabulary logit rows out, reading every model weight tensor once across all `B` sequences (`SkinnyGEMV` /
/// `gemv2_`) while each sequence attends over and updates its own `KeyValueCache` (and recurrent state).
public final class CompiledBatchedDecode: Sendable {
    public let backend: BackendIdentifier
    public let batchSize: Int
    public let nodeCount: Int

    public var averageDeviceSeconds: Double { compiled.averageDeviceSeconds }

    let compiled: any BatchedCompiledGraph
    private let weights: ModelWeights
    private let embeddingName: String
    private let architecture: ArchitectureMetadata
    private let support: ArchitectureSupport
    private let rotarySpecs: [RotaryTableSpec]
    private let state: Mutex<Staging>

    private struct Staging: ~Copyable {
        var hidden: MutableTensor
        var row: MutableTensor
        var queryCosines: [MutableTensor]
        var querySines: [MutableTensor]
        var keyCosines: [MutableTensor]
        var keySines: [MutableTensor]
        var pleTokens: MutableTensor
        var pleRow: MutableTensor
        var outputs: [String: MutableTensor]
    }

    init(
        compiled: any BatchedCompiledGraph, weights: ModelWeights, embedding: String,
        support: ArchitectureSupport, batchSize: Int, nodeCount: Int
    ) throws(EngineError) {
        let architecture = weights.architecture
        self.compiled = compiled
        self.backend = compiled.backend
        self.batchSize = batchSize
        self.nodeCount = nodeCount
        self.weights = weights
        self.embeddingName = embedding
        self.architecture = architecture
        self.support = support
        let (specs, _) = try RotaryTableSpec.resolve(
            architecture: architecture, support: support, layerCount: architecture.layerCount)
        self.rotarySpecs = specs

        func buffer(_ width: Int) throws(EngineError) -> MutableTensor {
            MutableTensor(dataType: .float32, shape: try TensorShape([width, batchSize]))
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
        let pleWidth = support.perLayerEmbedding?.width ?? 0
        self.state = Mutex(
            Staging(
                hidden: try buffer(architecture.embeddingDimension),
                row: MutableTensor(
                    dataType: .float32, shape: try TensorShape([architecture.embeddingDimension])),
                queryCosines: qCos, querySines: qSin, keyCosines: kCos, keySines: kSin,
                pleTokens: try buffer(pleWidth * architecture.layerCount),
                pleRow: MutableTensor(
                    dataType: .float32, shape: try TensorShape([pleWidth * architecture.layerCount])),
                outputs: [DecodeGraph.logitsName: try buffer(architecture.vocabularySize)]))
    }

    public func accepts(_ caches: [any KeyValueCache]) -> Bool {
        guard caches.count == batchSize else { return false }
        let maxHeadDim = rotarySpecs.map(\.headDimension).max() ?? architecture.headDimension
        let headOK: (any KeyValueCache) -> Bool = { cache in
            let headMatch =
                self.rotarySpecs.count > 1
                ? cache.shape.headDimension >= maxHeadDim
                : cache.shape.headDimension == self.architecture.headDimension
            return cache.shape.layerCount >= 1
                && cache.shape.keyValueHeadCount == self.architecture.keyValueHeadCount
                && headMatch
        }
        return caches.allSatisfy(headOK) && compiled.acceptsBatched(caches)
    }

    /// Steps all `batchSize` independent sequences by one token in a single GPU submission, returning one
    /// `vocabularySize`-element logit vector per sequence.
    public func logits(
        tokens: [Int], positions: [Int], caches: [any KeyValueCache]
    ) throws(EngineError) -> [[Float]] {
        guard tokens.count == batchSize, positions.count == batchSize, caches.count == batchSize else {
            throw EngineError.shapeMismatch(expected: [batchSize], actual: [tokens.count])
        }
        for token in tokens where token < 0 || token >= architecture.vocabularySize {
            throw EngineError.shapeMismatch(expected: [architecture.vocabularySize], actual: [token])
        }
        let table = try weights.view(of: embeddingName)
        let vocab = architecture.vocabularySize
        let outcome: Result<[[Float]], EngineError> = state.withLock { state in
            do throws(EngineError) {
                for (index, token) in tokens.enumerated() {
                    try LanguageModel.gather(
                        token: token, from: table, scale: support.embeddingScale, index: index,
                        into: &state.hidden, row: &state.row)
                }
                var inputs: [String: TensorView] = [
                    DecodeGraph.hiddenName: try state.hidden.view(named: DecodeGraph.hiddenName)
                ]
                for (i, spec) in rotarySpecs.enumerated() {
                    let schedule = DecodeGraphBuilder.RotaryTables.Schedule(
                        headDimension: spec.headDimension, pairing: architecture.ropePairing,
                        inverseFrequencies: spec.inverseFrequencies)
                    DecodeGraphBuilder.RotaryTables.fill(
                        cosine: &state.queryCosines[i], sine: &state.querySines[i],
                        positions: positions, heads: spec.queryHeads, schedule: schedule)
                    DecodeGraphBuilder.RotaryTables.fill(
                        cosine: &state.keyCosines[i], sine: &state.keySines[i],
                        positions: positions, heads: spec.keyValueHeads, schedule: schedule)
                    inputs[spec.queryCosineName] = try state.queryCosines[i].view(named: spec.queryCosineName)
                    inputs[spec.querySineName] = try state.querySines[i].view(named: spec.querySineName)
                    inputs[spec.keyCosineName] = try state.keyCosines[i].view(named: spec.keyCosineName)
                    inputs[spec.keySineName] = try state.keySines[i].view(named: spec.keySineName)
                }
                if let pleConfig = support.perLayerEmbedding {
                    try PerLayerEmbeddings.gatherTokenRows(
                        tokens: tokens, config: pleConfig, weights: weights,
                        layerRange: 0 ..< architecture.layerCount,
                        into: &state.pleTokens, rowBuffer: &state.pleRow)
                    inputs[DecodeGraph.perLayerTokenInputName] = try state.pleTokens.view(
                        named: DecodeGraph.perLayerTokenInputName)
                }
                try compiled.executeBatched(inputs: inputs, outputs: &state.outputs, caches: caches)
                guard let produced = state.outputs[DecodeGraph.logitsName] else {
                    throw EngineError.missingTensor(name: DecodeGraph.logitsName)
                }
                var rows: [[Float]] = []
                rows.reserveCapacity(batchSize)
                produced.withSpan(of: Float.self) { span in
                    for seq in 0 ..< batchSize {
                        let base = seq * vocab
                        var row = [Float](repeating: 0, count: vocab)
                        for j in 0 ..< vocab { row[j] = span[base + j] }
                        rows.append(row)
                    }
                }
                return .success(rows)
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }
}
