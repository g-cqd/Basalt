import Synchronization

import func Foundation.tanhf

/// The trunk's verify pass for speculation as one compiled region: two embedding rows in, both rows' logits and both rows'
/// normalised states out. The output projection is inside the region, so the vocabulary matrix is read once a round for
/// both positions (under the Metal backend's two-position GEMV) instead of once a row by a separate pass outside it.
public final class CompiledHybridVerify: Sendable {
    public static let width = 2

    let compiled: any CompiledGraph
    let model: LanguageModel
    let staging: Mutex<Staging>

    struct Staging: ~Copyable {
        var hidden: MutableTensor
        var row: MutableTensor
        var queryCosine: MutableTensor
        var querySine: MutableTensor
        var keyCosine: MutableTensor
        var keySine: MutableTensor
        var outputs: [String: MutableTensor]
    }

    init(compiled: any CompiledGraph, model: LanguageModel) throws(EngineError) {
        self.compiled = compiled
        self.model = model
        let architecture = model.architecture
        func buffer(_ width: Int) throws(EngineError) -> MutableTensor {
            MutableTensor(dataType: .float32, shape: try TensorShape([width, Self.width]))
        }
        let queryWidth = architecture.headCount * architecture.headDimension
        let keyWidth = architecture.keyValueHeadCount * architecture.headDimension
        staging = Mutex(
            Staging(
                hidden: try buffer(architecture.embeddingDimension),
                row: MutableTensor(dataType: .float32, shape: try TensorShape([architecture.embeddingDimension])),
                queryCosine: try buffer(queryWidth), querySine: try buffer(queryWidth),
                keyCosine: try buffer(keyWidth), keySine: try buffer(keyWidth),
                outputs: [
                    DecodeGraph.logitsName: try buffer(architecture.vocabularySize),
                    DecodeGraph.normalisedName: try buffer(architecture.embeddingDimension)
                ]))
    }

    public func accepts(_ cache: any KeyValueCache) -> Bool { compiled.accepts(cache) }

    /// The decode graph at two positions, with the normalised rows it already computes for the head as a second output.
    static func lower(_ model: LanguageModel) throws(EngineError) -> ComputeGraph {
        let graph = try DecodeGraph.lower(
            of: model.weights, support: model.support, layerCount: model.layerCount,
            outputNorm: model.outputNormName, head: model.outputName, tokenCount: width)
        let normalised = GraphValue(
            name: DecodeGraph.normalisedName,
            shape: try TensorShape([model.architecture.embeddingDimension, width]), dataType: .float32)
        let verify = ComputeGraph(
            name: "verify.\(graph.name)", inputs: graph.inputs, outputs: graph.outputs + [normalised],
            constants: graph.constants, nodes: graph.nodes)
        try verify.validate()
        return verify
    }

    /// Both rows' logits, and both rows' normalised states, for `tokens` at `position` and the one after.
    func verify(
        _ tokens: [Int], from position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> (logits: [[Float]], states: MutableTensor) {
        guard tokens.count == Self.width else {
            throw EngineError.shapeMismatch(expected: [Self.width], actual: [tokens.count])
        }
        let architecture = model.architecture
        let support = model.support
        let table = try model.weights.view(of: model.embeddingName)
        let names = DecodeGraphBuilder.RotaryTables.standard
        let positions = [position, position + 1]
        let outcome: Result<([[Float]], MutableTensor), EngineError> = staging.withLock { staging in
            do throws(EngineError) {
                for (index, token) in tokens.enumerated() {
                    try LanguageModel.gather(
                        token: token, from: table, scale: support.embeddingScale, index: index,
                        into: &staging.hidden, row: &staging.row)
                }
                let schedule = DecodeGraphBuilder.RotaryTables.Schedule(
                    headDimension: architecture.headDimension, pairing: architecture.ropePairing,
                    inverseFrequencies: support.inverseFrequencies)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &staging.queryCosine, sine: &staging.querySine, positions: positions,
                    heads: architecture.headCount, schedule: schedule)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &staging.keyCosine, sine: &staging.keySine, positions: positions,
                    heads: architecture.keyValueHeadCount, schedule: schedule)
                let inputs: [String: TensorView] = [
                    DecodeGraph.hiddenName: try staging.hidden.view(named: DecodeGraph.hiddenName),
                    names.queryCosine: try staging.queryCosine.view(named: names.queryCosine),
                    names.querySine: try staging.querySine.view(named: names.querySine),
                    names.keyCosine: try staging.keyCosine.view(named: names.keyCosine),
                    names.keySine: try staging.keySine.view(named: names.keySine)
                ]
                try compiled.execute(inputs: inputs, outputs: &staging.outputs, cache: cache)
                guard let logits = staging.outputs[DecodeGraph.logitsName],
                    let states = staging.outputs[DecodeGraph.normalisedName]
                else {
                    throw EngineError.missingTensor(name: DecodeGraph.logitsName)
                }
                let values = try logits.toFloat32Array()
                let vocabulary = architecture.vocabularySize
                // The head's softcap, where a checkpoint has one, as `LanguageModel.project` applies it.
                let rows = (0 ..< Self.width).map { Array(values[($0 * vocabulary) ..< (($0 + 1) * vocabulary)]) }
                return .success((rows.map(softcapped), states))
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }

    /// `LanguageModel.project`'s final softcap, the same expression: the reciprocal multiplied, as llama.cpp's `ggml_scale`.
    private func softcapped(_ row: [Float]) -> [Float] {
        guard let cap = model.support.finalLogitSoftcap, cap != 0 else { return row }
        let reciprocal = 1 / cap
        return row.map { cap * tanhf($0 * reciprocal) }
    }

    /// The verify region compiled by whichever backend takes the whole of it, or the reason none did.
    public static func compiled(
        for model: LanguageModel, over cache: any KeyValueCache
    ) async -> (verify: CompiledHybridVerify?, declined: String?) {
        let graph: ComputeGraph
        do {
            graph = try lower(model)
        } catch {
            return (nil, "the verify pass could not be lowered: \(error)")
        }
        let plan = model.dispatcher.plan(graph)
        guard plan.fallbackNodes.isEmpty, plan.regions.count == 1, let region = plan.regions.first,
            region.nodes.count == graph.nodes.count,
            let compiler = model.dispatcher.backends.lazy
                .compactMap({ $0 as? any GraphBackend })
                .first(where: { $0.identifier == region.backend })
        else {
            return (nil, "no backend takes the whole verify pass")
        }
        do {
            let compiled = try await compiler.compile(graph)
            guard compiled.accepts(cache) else {
                return (nil, "\(region.backend) compiled the verify pass and will not drive this cache")
            }
            return (try CompiledHybridVerify(compiled: compiled, model: model), nil)
        } catch {
            return (nil, "\(region.backend) refused the verify pass: \(error)")
        }
    }
}
