import AemiKernel

/// The draft head as one compiled region: `eh_proj`, the head's block, the shared normalisation and the output projection,
/// written by the trunk's own `TransformerBlockLowering`. Also optionally holds a headless `advance` region (without
/// `output.weight`) so catching up the head's KV cache on accepted speculative tokens skips the 248K vocabulary projection.
public final class CompiledDraftHead: Sendable {
    let compiled: any CompiledGraph
    let advanceCompiled: (any CompiledGraph)?
    let head: HybridDraftHead
    let model: LanguageModel
    let staging: Lock<Staging>

    struct Staging: ~Copyable {
        var joined: MutableTensor
        var rotary: RotaryStaging
        var outputs: [String: MutableTensor]
        var advanceOutputs: [String: MutableTensor]
    }

    static let joinedName = "draft.joined"
    static let normName = "draft.norm"

    init(
        compiled: any CompiledGraph, advanceCompiled: (any CompiledGraph)? = nil,
        head: HybridDraftHead, model: LanguageModel
    ) throws(EngineError) {
        self.compiled = compiled
        self.advanceCompiled = advanceCompiled
        self.head = head
        self.model = model
        let architecture = model.architecture
        staging = Lock(
            Staging(
                joined: MutableTensor(
                    dataType: .float32, shape: try TensorShape([2 * architecture.embeddingDimension, 1])),
                rotary: try RotaryStaging(architecture, tokens: 1),
                outputs: [
                    DecodeGraph.logitsName: MutableTensor(
                        dataType: .float32, shape: try TensorShape([architecture.vocabularySize, 1]))
                ],
                advanceOutputs: [
                    Self.normName: MutableTensor(
                        dataType: .float32, shape: try TensorShape([architecture.embeddingDimension, 1]))
                ]))
    }

    public func accepts(_ cache: any KeyValueCache) -> Bool { compiled.accepts(cache) }

    /// The region: the joined row in, the head's logits out.
    static func lower(_ head: HybridDraftHead, of model: LanguageModel) throws(EngineError) -> ComputeGraph {
        try lowerGraph(head, of: model, includeOutputHead: true)
    }

    /// Headless region for KV cache catch-up after an accepted speculative token: skips the vocabulary projection.
    static func lowerAdvance(_ head: HybridDraftHead, of model: LanguageModel) throws(EngineError) -> ComputeGraph {
        try lowerGraph(head, of: model, includeOutputHead: false)
    }

    private static func lowerGraph(
        _ head: HybridDraftHead, of model: LanguageModel, includeOutputHead: Bool
    ) throws(EngineError) -> ComputeGraph {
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
            attentionSoftcap: support.attentionLogitSoftcap, cacheLayer: 0)
        let stream = try lowering.emit(into: &builder, reading: projected, rotary: tables, of: weights)
        let normalised = try builder.emit(
            .rmsNorm, [stream, builder.constant(head.outputNorm)], named: normName, shape: [width, 1],
            attributes: GraphAttributes(epsilon: architecture.normEpsilon))
        let output: GraphValue
        if includeOutputHead {
            try builder.emit(
                .matmul, [normalised, builder.constant(try weights.view(of: model.outputName))],
                named: DecodeGraph.logitsName, shape: [architecture.vocabularySize, 1],
                attributes: GraphAttributes(transposeRight: true))
            output = GraphValue(
                name: DecodeGraph.logitsName, shape: try TensorShape([architecture.vocabularySize, 1]),
                dataType: .float32)
        } else {
            output = GraphValue(
                name: normName, shape: try TensorShape([width, 1]), dataType: .float32)
        }
        let name =
            includeOutputHead ? "draft.\(architecture.architecture)" : "draft.advance.\(architecture.architecture)"
        let graph = ComputeGraph(
            name: name, inputs: inputs, outputs: [output],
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

    /// The head's greedy next-token proposal, reduced directly on the GPU when `compiled` supports ``GreedyLogitGraph``.
    func greedy(
        hidden: TensorView, token: Int, position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> Int {
        guard let argmaxGraph = compiled as? any GreedyLogitGraph else {
            return SamplingPolicy.argmax(try logits(hidden: hidden, token: token, position: position, cache: cache))
        }
        let joined = try head.joined(hidden: hidden, token: token, model: model)
        let vocabulary = model.architecture.vocabularySize
        let outcome: Result<Int, EngineError> = staging.withLock { staging in
            do throws(EngineError) {
                staging.joined.withMutableSpan(of: Float.self) { span in
                    for index in joined.indices { span[index] = joined[index] }
                }
                let inputs = try staging.rotary.inputs(
                    at: [position], model: model,
                    adding: [Self.joinedName: try staging.joined.view(named: Self.joinedName)])
                var extra: [String: MutableTensor] = [:]
                let ids = try argmaxGraph.executeArgmax(
                    inputs: inputs, logitsOutput: DecodeGraph.logitsName, rows: 1,
                    vocabulary: vocabulary, extraOutputs: &extra, cache: cache)
                return .success(ids[0])
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }

    /// Advances the head's KV cache by one skipped position without evaluating the vocabulary output projection.
    func advance(
        hidden: TensorView, token: Int, position: Int, cache: any KeyValueCache
    ) throws(EngineError) {
        guard let advanceCompiled, advanceCompiled.accepts(cache) else {
            _ = try greedy(hidden: hidden, token: token, position: position, cache: cache)
            return
        }
        let joined = try head.joined(hidden: hidden, token: token, model: model)
        let outcome: Result<Void, EngineError> = staging.withLock { staging in
            do throws(EngineError) {
                staging.joined.withMutableSpan(of: Float.self) { span in
                    for index in joined.indices { span[index] = joined[index] }
                }
                let inputs = try staging.rotary.inputs(
                    at: [position], model: model,
                    adding: [Self.joinedName: try staging.joined.view(named: Self.joinedName)])
                _ = try advanceCompiled.outputs(
                    [Self.normName], of: inputs, into: &staging.advanceOutputs, cache: cache)
                return .success(())
            } catch {
                return .failure(error)
            }
        }
        try outcome.get()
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
            let advGraph = try? CompiledDraftHead.lowerAdvance(self, of: model)
            let advBuilt: (compiled: (any CompiledGraph)?, declined: String?) =
                if let advGraph {
                    await HybridRegions.compileWhole(advGraph, model: model, over: cache, named: "draft head advance")
                } else {
                    (nil, nil)
                }
            return (
                try CompiledDraftHead(
                    compiled: compiled, advanceCompiled: advBuilt.compiled, head: self, model: model),
                nil
            )
        } catch {
            return (nil, "the draft head could not be compiled: \(error)")
        }
    }
}
