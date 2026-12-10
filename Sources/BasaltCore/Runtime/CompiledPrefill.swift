import Synchronization

/// A whole prompt chunk compiled into one region: `n` embedding rows in, `n` normalised residual rows out. `Sendable` via a `Mutex` for the reason `CompiledDecoder` gives: shared staging buffers, and `execute` is synchronous so an actor would add a hop and no safety.
public final class CompiledPrefill: Sendable {
    public let backend: BackendIdentifier

    /// Fixed at compile time — a chunk of a different length needs a different region.
    public let tokenCount: Int

    public let nodeCount: Int
    /// Logical layer indices whose pre-layer hidden states (`layer_inp.<i>`) are exported alongside `output_norm`.
    public let capturedLayers: [Int]

    public var averageDeviceSeconds: Double {
        compiled.averageDeviceSeconds + (sharedTail?.averageDeviceSeconds ?? 0)
    }

    let compiled: any CompiledGraph
    /// Optional 1-token tail region for KV-shared layers (`sharedSplit ..< layerCount`), executed only on the last
    /// prompt row once the KV-owning prefix (`0 ..< sharedSplit`) has populated all KV caches.
    let sharedTail: (any CompiledGraph)?
    let sharedSplitLayer: Int?
    private let weights: ModelWeights
    private let embeddingName: String
    private let architecture: ArchitectureMetadata
    private let support: ArchitectureSupport
    private let state: Mutex<Staging>

    private struct Staging: ~Copyable {
        var hidden: MutableTensor
        var row: MutableTensor
        var queryCosines: [MutableTensor]
        var querySines: [MutableTensor]
        var keyCosines: [MutableTensor]
        var keySines: [MutableTensor]
        var plePrefixTokens: MutableTensor
        var pleTailTokens: MutableTensor
        var pleRow: MutableTensor
        var outputs: [String: MutableTensor]
        // 1-token staging buffers used only when `sharedTail != nil` (KV-shared prefill pruning).
        var tailHidden: MutableTensor
        var tailInitialHidden: MutableTensor
        var tailQueryCosines: [MutableTensor]
        var tailQuerySines: [MutableTensor]
        var tailKeyCosines: [MutableTensor]
        var tailKeySines: [MutableTensor]
        var tailOutputs: [String: MutableTensor]
    }

    private let rotarySpecs: [RotaryTableSpec]
    private let dispatcher: BackendDispatcher?

    init(
        compiled: any CompiledGraph, weights: ModelWeights, embedding: String,
        support: ArchitectureSupport, tokenCount: Int, nodeCount: Int,
        dispatcher: BackendDispatcher? = nil,
        sharedTail: (any CompiledGraph)? = nil, sharedSplitLayer: Int? = nil,
        capturedLayers: [Int] = []
    ) throws(EngineError) {
        let architecture = weights.architecture
        self.compiled = compiled
        self.sharedTail = sharedTail
        self.sharedSplitLayer = sharedSplitLayer
        self.capturedLayers = capturedLayers
        self.backend = compiled.backend
        self.tokenCount = tokenCount
        self.nodeCount = nodeCount
        self.weights = weights
        self.embeddingName = embedding
        self.architecture = architecture
        self.support = support
        self.dispatcher = dispatcher
        let (specs, _) = try RotaryTableSpec.resolve(
            architecture: architecture, support: support, layerCount: architecture.layerCount)
        self.rotarySpecs = specs

        func buffer(_ width: Int, rows: Int = tokenCount) throws(EngineError) -> MutableTensor {
            MutableTensor(dataType: .float32, shape: try TensorShape([width, rows]))
        }
        var qCos: [MutableTensor] = []
        var qSin: [MutableTensor] = []
        var kCos: [MutableTensor] = []
        var kSin: [MutableTensor] = []
        var tqCos: [MutableTensor] = []
        var tqSin: [MutableTensor] = []
        var tkCos: [MutableTensor] = []
        var tkSin: [MutableTensor] = []
        let tailRows = sharedTail != nil ? 1 : 0
        for spec in specs {
            qCos.append(try buffer(spec.queryWidth))
            qSin.append(try buffer(spec.queryWidth))
            kCos.append(try buffer(spec.keyWidth))
            kSin.append(try buffer(spec.keyWidth))
            tqCos.append(try buffer(spec.queryWidth, rows: tailRows))
            tqSin.append(try buffer(spec.queryWidth, rows: tailRows))
            tkCos.append(try buffer(spec.keyWidth, rows: tailRows))
            tkSin.append(try buffer(spec.keyWidth, rows: tailRows))
        }
        let pleWidth = support.perLayerEmbedding?.width ?? 0
        let prefixLayers = sharedSplitLayer ?? architecture.layerCount
        let tailLayers = sharedTail != nil ? (architecture.layerCount - prefixLayers) : 0
        var outputsMap: [String: MutableTensor] = [
            DecodeGraph.normalisedName: try buffer(architecture.embeddingDimension)
        ]
        for layer in capturedLayers {
            outputsMap[DecodeGraph.layerInputName(layer)] = try buffer(architecture.embeddingDimension)
        }
        self.state = Mutex(
            Staging(
                hidden: try buffer(architecture.embeddingDimension),
                row: MutableTensor(
                    dataType: .float32,
                    shape: try TensorShape([architecture.embeddingDimension])),
                queryCosines: qCos, querySines: qSin,
                keyCosines: kCos, keySines: kSin,
                plePrefixTokens: try buffer(pleWidth * prefixLayers),
                pleTailTokens: try buffer(pleWidth * tailLayers, rows: tailRows),
                pleRow: MutableTensor(
                    dataType: .float32,
                    shape: try TensorShape([pleWidth * architecture.layerCount])),
                outputs: outputsMap,
                tailHidden: try buffer(architecture.embeddingDimension, rows: tailRows),
                tailInitialHidden: try buffer(architecture.embeddingDimension, rows: tailRows),
                tailQueryCosines: tqCos, tailQuerySines: tqSin,
                tailKeyCosines: tkCos, tailKeySines: tkSin,
                tailOutputs: [
                    DecodeGraph.normalisedName: try buffer(
                        architecture.embeddingDimension, rows: tailRows)
                ]))
    }

    public func accepts(_ cache: any KeyValueCache) -> Bool {
        let maxHeadDim = rotarySpecs.map(\.headDimension).max() ?? architecture.headDimension
        let headMatch =
            rotarySpecs.count > 1
            ? cache.shape.headDimension >= maxHeadDim
            : cache.shape.headDimension == architecture.headDimension
        let tailOk = sharedTail?.accepts(cache) ?? true
        return compiled.accepts(cache) && tailOk
            && cache.shape.layerCount >= 1
            && cache.shape.keyValueHeadCount == architecture.keyValueHeadCount
            && headMatch
    }

    /// `positions` must be explicit, not derived from the cache's length — a rolled-back cache and a fresh one can share a length but mean different absolute positions.
    /// When KV-shared prefill pruning is active (`sharedTail != nil`), returns a 1-row tensor holding the last position's normalised state.
    public func normalisedStates(
        tokens: [Int], positions: [Int], cache: any KeyValueCache
    ) throws(EngineError) -> MutableTensor {
        try normalisedStatesAndTaps(tokens: tokens, positions: positions, cache: cache).normalised
    }

    /// Executes the compiled prefill/verify region and returns both `output_norm` and any requested
    /// `capturedLayers` input hidden states (`t_layer_inp[layer]`) from the same GPU command buffer.
    public func normalisedStatesAndTaps(
        tokens: [Int], positions: [Int], cache: any KeyValueCache
    ) throws(EngineError) -> (normalised: MutableTensor, taps: [Int: MutableTensor]) {
        guard tokens.count == tokenCount, positions.count == tokenCount else {
            throw EngineError.shapeMismatch(expected: [tokenCount], actual: [tokens.count])
        }
        for token in tokens where token < 0 || token >= architecture.vocabularySize {
            throw EngineError.shapeMismatch(
                expected: [architecture.vocabularySize], actual: [token])
        }
        let table = try weights.view(of: embeddingName)
        let outcome: Result<(MutableTensor, [Int: MutableTensor]), EngineError> = state.withLock { state in
            do throws(EngineError) {
                for (index, token) in tokens.enumerated() {
                    try LanguageModel.gather(
                        token: token, from: table, scale: support.embeddingScale, index: index,
                        into: &state.hidden, row: &state.row)
                }
                var inputs: [String: TensorView] = [
                    DecodeGraph.hiddenName: try state.hidden.view(named: DecodeGraph.hiddenName)
                ]
                try fillRotaryInputs(
                    positions: positions, queryCos: &state.queryCosines, querySin: &state.querySines,
                    keyCos: &state.keyCosines, keySin: &state.keySines, into: &inputs)
                if let pleConfig = support.perLayerEmbedding {
                    let prefixEnd = sharedSplitLayer ?? architecture.layerCount
                    try PerLayerEmbeddings.gatherTokenRows(
                        tokens: tokens, config: pleConfig, weights: weights,
                        layerRange: 0 ..< prefixEnd,
                        into: &state.plePrefixTokens, rowBuffer: &state.pleRow)
                    inputs[DecodeGraph.perLayerTokenInputName] = try state.plePrefixTokens.view(
                        named: DecodeGraph.perLayerTokenInputName)
                }
                try compiled.execute(inputs: inputs, outputs: &state.outputs, cache: cache)
                guard let produced = state.outputs[DecodeGraph.normalisedName] else {
                    throw EngineError.missingTensor(name: DecodeGraph.normalisedName)
                }
                var taps: [Int: MutableTensor] = [:]
                for layer in capturedLayers {
                    if let tap = state.outputs[DecodeGraph.layerInputName(layer)] {
                        taps[layer] = tap
                    }
                }
                guard let tailGraph = sharedTail, let splitLayer = sharedSplitLayer else {
                    return .success((produced, taps))
                }
                let finalState = try runSharedTail(
                    tailGraph, splitLayer: splitLayer, produced: produced,
                    prompt: (tokens, positions), cache: cache, state: &state)
                return .success((finalState, taps))
            } catch {
                return .failure(error)
            }
        }
        let pair = try outcome.get()
        return (pair.0, pair.1)
    }

    private func fillRotaryInputs(
        positions: [Int], queryCos: inout [MutableTensor], querySin: inout [MutableTensor],
        keyCos: inout [MutableTensor], keySin: inout [MutableTensor],
        into inputs: inout [String: TensorView]
    ) throws(EngineError) {
        for (i, spec) in rotarySpecs.enumerated() {
            let schedule = DecodeGraphBuilder.RotaryTables.Schedule(
                headDimension: spec.headDimension, pairing: architecture.ropePairing,
                inverseFrequencies: spec.inverseFrequencies)
            DecodeGraphBuilder.RotaryTables.fill(
                cosine: &queryCos[i], sine: &querySin[i],
                positions: positions, heads: spec.queryHeads, schedule: schedule)
            DecodeGraphBuilder.RotaryTables.fill(
                cosine: &keyCos[i], sine: &keySin[i],
                positions: positions, heads: spec.keyValueHeads, schedule: schedule)
            inputs[spec.queryCosineName] = try queryCos[i].view(named: spec.queryCosineName)
            inputs[spec.querySineName] = try querySin[i].view(named: spec.querySineName)
            inputs[spec.keyCosineName] = try keyCos[i].view(named: spec.keyCosineName)
            inputs[spec.keySineName] = try keySin[i].view(named: spec.keySineName)
        }
    }

    private func runSharedTail(
        _ tailGraph: any CompiledGraph, splitLayer: Int, produced: borrowing MutableTensor,
        prompt: (tokens: [Int], positions: [Int]), cache: any KeyValueCache, state: inout Staging
    ) throws(EngineError) -> MutableTensor {
        let width = architecture.embeddingDimension
        let lastIdx = tokenCount - 1
        Self.copyLastRow(from: produced, row: lastIdx, width: width, into: &state.tailHidden)
        var tailInputs: [String: TensorView] = [
            DecodeGraph.hiddenName: try state.tailHidden.view(named: DecodeGraph.hiddenName)
        ]
        try fillRotaryInputs(
            positions: [prompt.positions[lastIdx]], queryCos: &state.tailQueryCosines,
            querySin: &state.tailQuerySines, keyCos: &state.tailKeyCosines,
            keySin: &state.tailKeySines, into: &tailInputs)
        if let pleConfig = support.perLayerEmbedding {
            try PerLayerEmbeddings.gatherTokenRows(
                tokens: [prompt.tokens[lastIdx]], config: pleConfig, weights: weights,
                layerRange: splitLayer ..< architecture.layerCount,
                into: &state.pleTailTokens, rowBuffer: &state.pleRow)
            Self.copyLastRow(
                from: state.hidden, row: lastIdx, width: width, into: &state.tailInitialHidden)
            tailInputs[DecodeGraph.perLayerTokenInputName] = try state.pleTailTokens.view(
                named: DecodeGraph.perLayerTokenInputName)
            tailInputs[DecodeGraph.perLayerInitialHiddenName] =
                try state.tailInitialHidden.view(named: DecodeGraph.perLayerInitialHiddenName)
        }
        try tailGraph.execute(inputs: tailInputs, outputs: &state.tailOutputs, cache: cache)
        guard let tailOut = state.tailOutputs[DecodeGraph.normalisedName] else {
            throw EngineError.missingTensor(name: DecodeGraph.normalisedName)
        }
        return tailOut
    }

    private static func copyLastRow(
        from source: borrowing MutableTensor, row: Int, width: Int, into destination: inout MutableTensor
    ) {
        source.withSpan(of: Float.self) { src in
            destination.withMutableSpan(of: Float.self) { dst in
                let base = row * width
                for j in 0 ..< width { dst[j] = src[base + j] }
            }
        }
    }
}
