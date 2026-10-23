import Synchronization

import func Foundation.sqrtf

/// The draft head as one compiled region: `eh_proj`, the head's block, the shared normalisation and the output projection,
/// written by the trunk's own `TransformerBlockLowering`. The two normalisations in front of `eh_proj` and the concatenation
/// they feed run on the host: two rows of the model's width, and a region has no concatenation node.
public final class CompiledDraftHead: Sendable {
    let compiled: any CompiledGraph
    let head: HybridDraftHead
    let model: LanguageModel
    let staging: Mutex<Staging>

    struct Staging: ~Copyable {
        var joined: MutableTensor
        var queryCosine: MutableTensor
        var querySine: MutableTensor
        var keyCosine: MutableTensor
        var keySine: MutableTensor
        var outputs: [String: MutableTensor]
    }

    static let joinedName = "draft.joined"

    init(compiled: any CompiledGraph, head: HybridDraftHead, model: LanguageModel) throws(EngineError) {
        self.compiled = compiled
        self.head = head
        self.model = model
        let architecture = model.architecture
        func buffer(_ width: Int) throws(EngineError) -> MutableTensor {
            MutableTensor(dataType: .float32, shape: try TensorShape([width, 1]))
        }
        let queryWidth = architecture.headCount * architecture.headDimension
        let keyWidth = architecture.keyValueHeadCount * architecture.headDimension
        staging = Mutex(
            Staging(
                joined: try buffer(2 * architecture.embeddingDimension),
                queryCosine: try buffer(queryWidth), querySine: try buffer(queryWidth),
                keyCosine: try buffer(keyWidth), keySine: try buffer(keyWidth),
                outputs: [DecodeGraph.logitsName: try buffer(architecture.vocabularySize)]))
    }

    public func accepts(_ cache: any KeyValueCache) -> Bool { compiled.accepts(cache) }

    /// The region: the joined row in, the head's logits out.
    static func lower(_ head: HybridDraftHead, of model: LanguageModel) throws(EngineError) -> ComputeGraph {
        let weights = model.weights
        let architecture = model.architecture
        let support = model.support
        let width = architecture.embeddingDimension
        let tables = DecodeGraphBuilder.RotaryTables.standard
        let rotary = try DecodeGraph.inputValues(of: architecture).dropFirst()
        let joined = GraphValue(
            name: joinedName, shape: try TensorShape([2 * width, 1]), dataType: .float32)
        let inputs = [joined] + rotary
        var builder = DecodeGraphBuilder(tokenCount: 1, inputs: inputs.map(\.name))
        let projected = try builder.emit(
            .matmul, [joinedName, builder.constant(head.projection)], named: "draft.eh_proj",
            shape: [width, 1], attributes: GraphAttributes(transposeRight: true))
        let lowering = TransformerBlockLowering(
            index: head.blockIndex, names: try LayerTensorNames(layer: head.blockIndex, in: weights),
            architecture: architecture, attentionScale: support.attentionScale,
            attentionSoftcap: support.attentionLogitSoftcap)
        let stream = try lowering.emit(into: &builder, reading: projected, rotary: tables, of: weights)
        let normalised = try builder.emit(
            .rmsNorm, [stream, builder.constant(head.outputNorm)], named: "draft.norm", shape: [width, 1],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))
        try builder.emit(
            .matmul, [normalised, builder.constant(try weights.view(of: model.outputName))],
            named: DecodeGraph.logitsName, shape: [architecture.vocabularySize, 1],
            attributes: GraphAttributes(transposeRight: true))
        let output = GraphValue(
            name: DecodeGraph.logitsName, shape: try TensorShape([architecture.vocabularySize, 1]),
            dataType: .float32)
        let graph = ComputeGraph(
            name: "draft.\(architecture.architecture)", inputs: inputs, outputs: [output],
            constants: builder.constants, nodes: builder.nodes)
        try graph.validate()
        return graph
    }

    /// `rmsnorm(x) · gain` on the host, the expression the trunk's normalisation evaluates.
    private static func normalise(_ values: [Float], _ gain: [Float], epsilon: Float) -> [Float] {
        var sum: Float = 0
        for value in values { sum += value * value }
        let scale = 1 / sqrtf(sum / Float(values.count) + epsilon)
        return values.indices.map { values[$0] * scale * gain[$0] }
    }

    /// The head's logits for the token after `token`, given the trunk's normalised `hidden` state before it.
    func logits(
        hidden: TensorView, token: Int, position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> [Float] {
        let architecture = model.architecture
        let width = architecture.embeddingDimension
        var embedded = MutableTensor(dataType: .float32, shape: try TensorShape([width, 1]))
        var row = MutableTensor(dataType: .float32, shape: try TensorShape([width]))
        try LanguageModel.gather(
            token: token, from: try model.weights.view(of: model.embeddingName),
            scale: model.support.embeddingScale, index: 0, into: &embedded, row: &row)
        let epsilon = architecture.normEpsilon
        let joined =
            Self.normalise(
                try embedded.toFloat32Array(), try head.embeddingNorm.materialisedFloat32(), epsilon: epsilon)
            + Self.normalise(
                try hidden.materialisedFloat32(), try head.hiddenNorm.materialisedFloat32(), epsilon: epsilon)
        let names = DecodeGraphBuilder.RotaryTables.standard
        let support = model.support
        let outcome: Result<[Float], EngineError> = staging.withLock { staging in
            do throws(EngineError) {
                staging.joined.withMutableSpan(of: Float.self) { span in
                    for index in joined.indices { span[index] = joined[index] }
                }
                let schedule = DecodeGraphBuilder.RotaryTables.Schedule(
                    headDimension: architecture.headDimension, pairing: architecture.ropePairing,
                    inverseFrequencies: support.inverseFrequencies)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &staging.queryCosine, sine: &staging.querySine, positions: [position],
                    heads: architecture.headCount, schedule: schedule)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &staging.keyCosine, sine: &staging.keySine, positions: [position],
                    heads: architecture.keyValueHeadCount, schedule: schedule)
                let inputs: [String: TensorView] = [
                    Self.joinedName: try staging.joined.view(named: Self.joinedName),
                    names.queryCosine: try staging.queryCosine.view(named: names.queryCosine),
                    names.querySine: try staging.querySine.view(named: names.querySine),
                    names.keyCosine: try staging.keyCosine.view(named: names.keyCosine),
                    names.keySine: try staging.keySine.view(named: names.keySine)
                ]
                try compiled.execute(inputs: inputs, outputs: &staging.outputs, cache: cache)
                guard let produced = staging.outputs[DecodeGraph.logitsName] else {
                    throw EngineError.missingTensor(name: DecodeGraph.logitsName)
                }
                return .success(try produced.toFloat32Array())
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }
}

extension HybridDraftHead {
    /// The head compiled into one region by whichever backend takes the whole of it, or the reason none did.
    public func compiled(
        for model: LanguageModel, over cache: any KeyValueCache
    ) async -> (head: CompiledDraftHead?, declined: String?) {
        let graph: ComputeGraph
        do {
            graph = try CompiledDraftHead.lower(self, of: model)
        } catch {
            return (nil, "the draft head could not be lowered: \(error)")
        }
        let plan = model.dispatcher.plan(graph)
        guard plan.fallbackNodes.isEmpty, plan.regions.count == 1, let region = plan.regions.first,
            region.nodes.count == graph.nodes.count,
            let compiler = model.dispatcher.backends.lazy
                .compactMap({ $0 as? any GraphBackend })
                .first(where: { $0.identifier == region.backend })
        else {
            return (nil, "no backend takes the whole draft head")
        }
        do {
            let compiled = try await compiler.compile(graph)
            guard compiled.accepts(cache) else {
                return (nil, "\(region.backend) compiled the draft head and will not drive this cache")
            }
            return (try CompiledDraftHead(compiled: compiled, head: self, model: model), nil)
        } catch {
            return (nil, "\(region.backend) refused the draft head: \(error)")
        }
    }
}
