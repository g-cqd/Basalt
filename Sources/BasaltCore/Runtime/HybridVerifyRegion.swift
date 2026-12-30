import AemiKernel

import func Foundation.tanhf

/// The trunk's verify pass for speculation as one compiled region: two embedding rows in, both rows' logits and both rows'
/// normalised states out. The output projection is inside the region, so the vocabulary matrix is read once a round for
/// both positions (under the Metal backend's two-position GEMV) instead of once a row by a separate pass outside it.
public final class CompiledHybridVerify: Sendable {
    public static let width = 2

    let compiled: any CompiledGraph
    let model: LanguageModel
    let staging: Lock<Staging>

    struct Staging: ~Copyable {
        var hidden: MutableTensor
        var rotary: RotaryStaging
        var outputs: [String: MutableTensor]
        var normalisedOnly: [String: MutableTensor]
    }

    init(compiled: any CompiledGraph, model: LanguageModel) throws(EngineError) {
        self.compiled = compiled
        self.model = model
        let architecture = model.architecture
        let width = architecture.embeddingDimension
        staging = Lock(
            Staging(
                hidden: MutableTensor(dataType: .float32, shape: try TensorShape([width, Self.width])),
                rotary: try RotaryStaging(architecture, tokens: Self.width),
                outputs: [
                    DecodeGraph.logitsName: MutableTensor(
                        dataType: .float32,
                        shape: try TensorShape([architecture.vocabularySize, Self.width])),
                    DecodeGraph.normalisedName: MutableTensor(
                        dataType: .float32, shape: try TensorShape([width, Self.width]))
                ],
                normalisedOnly: [
                    DecodeGraph.normalisedName: MutableTensor(
                        dataType: .float32, shape: try TensorShape([width, Self.width]))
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
        let vocabulary = model.architecture.vocabularySize
        let rows = try tokens.map { (token) throws(EngineError) in
            try HybridDraftHead.embedding(of: token, model: model)
        }
        let outcome: Result<([[Float]], MutableTensor), EngineError> = staging.withLock { staging in
            do throws(EngineError) {
                staging.hidden.withMutableSpan(of: Float.self) { span in
                    for (position, row) in rows.enumerated() {
                        for (element, value) in row.enumerated() { span[position * row.count + element] = value }
                    }
                }
                let inputs = try staging.rotary.inputs(
                    at: [position, position + 1], model: model,
                    adding: [DecodeGraph.hiddenName: try staging.hidden.view(named: DecodeGraph.hiddenName)])
                let produced = try compiled.outputs(
                    [DecodeGraph.logitsName, DecodeGraph.normalisedName], of: inputs, into: &staging.outputs,
                    cache: cache)
                let (logits, states) = (produced[0], produced[1])
                let values = try logits.toFloat32Array()
                // The head's softcap, where a checkpoint has one, as `LanguageModel.project` applies it.
                let rows = (0 ..< Self.width).map { Array(values[($0 * vocabulary) ..< (($0 + 1) * vocabulary)]) }
                return .success((rows.map(softcapped), states))
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }

    /// Device-side greedy verification: reduces both rows' logits on the GPU via ``GreedyLogitGraph``,
    /// avoiding multi-megabyte logit copies and CPU argmax scans. Positive `logitScale` and `tanh` softcap
    /// are strictly monotonic, preserving argmax; negative scales fall back to full logit readback.
    func verifyGreedy(
        _ tokens: [Int], from position: Int, cache: any KeyValueCache
    ) throws(EngineError) -> (choices: [Int], states: MutableTensor) {
        guard model.support.logitScale > 0, let argmaxGraph = compiled as? any GreedyLogitGraph else {
            let (logits, states) = try verify(tokens, from: position, cache: cache)
            return (logits.map(SamplingPolicy.argmax), states)
        }
        guard tokens.count == Self.width else {
            throw EngineError.shapeMismatch(expected: [Self.width], actual: [tokens.count])
        }
        let vocabulary = model.architecture.vocabularySize
        let rows = try tokens.map { (token) throws(EngineError) in
            try HybridDraftHead.embedding(of: token, model: model)
        }
        let outcome: Result<([Int], MutableTensor), EngineError> = staging.withLock { staging in
            do throws(EngineError) {
                staging.hidden.withMutableSpan(of: Float.self) { span in
                    for (position, row) in rows.enumerated() {
                        for (element, value) in row.enumerated() { span[position * row.count + element] = value }
                    }
                }
                let inputs = try staging.rotary.inputs(
                    at: [position, position + 1], model: model,
                    adding: [DecodeGraph.hiddenName: try staging.hidden.view(named: DecodeGraph.hiddenName)])
                let choices = try argmaxGraph.executeArgmax(
                    inputs: inputs, logitsOutput: DecodeGraph.logitsName, rows: Self.width,
                    vocabulary: vocabulary, extraOutputs: &staging.normalisedOnly, cache: cache)
                guard let states = staging.normalisedOnly[DecodeGraph.normalisedName] else {
                    throw EngineError.unsupportedOperation(
                        backend: "verify", operation: "missing normalised states output")
                }
                return .success((choices, states))
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }

    /// `LanguageModel.project`'s logit post-processing (`logit_scale` then `final_logit_softcapping`).
    private func softcapped(_ row: [Float]) -> [Float] {
        guard model.support.logitScale != 1 || (model.support.finalLogitSoftcap ?? 0) != 0 else { return row }
        var copy = row
        model.support.postprocessLogits(&copy)
        return copy
    }

    /// The verify region compiled by whichever backend takes the whole of it, or the reason none did.
    public static func compiled(
        for model: LanguageModel, over cache: any KeyValueCache
    ) async -> (verify: CompiledHybridVerify?, declined: String?) {
        do {
            let built = await HybridRegions.compileWhole(
                try lower(model), model: model, over: cache, named: "verify pass")
            guard let compiled = built.compiled else { return (nil, built.declined) }
            return (try CompiledHybridVerify(compiled: compiled, model: model), nil)
        } catch {
            return (nil, "the verify pass could not be compiled: \(error)")
        }
    }
}
