import Synchronization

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
        var rotary: RotaryStaging
        var outputs: [String: MutableTensor]
    }

    static let joinedName = "draft.joined"

    init(compiled: any CompiledGraph, head: HybridDraftHead, model: LanguageModel) throws(EngineError) {
        self.compiled = compiled
        self.head = head
        self.model = model
        let architecture = model.architecture
        staging = Mutex(
            Staging(
                joined: MutableTensor(
                    dataType: .float32, shape: try TensorShape([2 * architecture.embeddingDimension, 1])),
                rotary: try RotaryStaging(architecture, tokens: 1),
                outputs: [
                    DecodeGraph.logitsName: MutableTensor(
                        dataType: .float32, shape: try TensorShape([architecture.vocabularySize, 1]))
                ]))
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

    /// The head's logits for the token after `token`, given the trunk's normalised `hidden` state before it.
    func logits(
        hidden: TensorView, token: Int, position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> [Float] {
        let joined = try head.joined(hidden: hidden, token: token, model: model)
        let outcome: Result<[Float], EngineError> = staging.withLock { staging in
            do throws(EngineError) {
                staging.joined.withMutableSpan(of: Float.self) { span in
                    for index in joined.indices { span[index] = joined[index] }
                }
                let inputs = try staging.rotary.inputs(
                    at: [position], model: model,
                    adding: [Self.joinedName: try staging.joined.view(named: Self.joinedName)])
                let logits = try compiled.outputs(
                    [DecodeGraph.logitsName], of: inputs, into: &staging.outputs, cache: cache)
                return .success(try logits[0].toFloat32Array())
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
        do {
            let graph = try CompiledDraftHead.lower(self, of: model)
            let built = await HybridRegions.compileWhole(graph, model: model, over: cache, named: "draft head")
            guard let compiled = built.compiled else { return (nil, built.declined) }
            return (try CompiledDraftHead(compiled: compiled, head: self, model: model), nil)
        } catch {
            return (nil, "the draft head could not be compiled: \(error)")
        }
    }
}
