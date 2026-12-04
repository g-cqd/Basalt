import Synchronization

import func Foundation.cosf
import func Foundation.sinf

/// Running several decode steps per submission. Chaining is only valid when no sampler/penalty/mask can change the answer — the caller must establish that; this type does not check it.
extension CompiledDecoder {
    public var chainedSteps: Int {
        (compiled as? any ChainedDecodeGraph)?.chainedSteps ?? 0
    }

    public var chainedForbiddenCapacity: Int {
        (compiled as? any ChainedDecodeGraph)?.chainedForbiddenCapacity ?? 0
    }

    /// `steps == 1` means "do not chain" (not a refusal) — the unchained path is unchanged, so this is neutral at N = 1.
    public func preparingChain(steps: Int) -> String? {
        guard steps >= 2 else { return nil }
        guard let chainable = compiled as? any ChainedDecodeGraph else {
            return "\(backend) compiled this decode step and cannot chain it: sampling and the "
                + "embedding gather have no device-side form there"
        }
        // Softcap saturates near the cap, so a host argmax over the capped row and a device argmax over the raw row can break a tie differently — monotonicity alone isn't enough to allow chaining.
        if let cap = support.finalLogitSoftcap, cap != 0 {
            return "this checkpoint softcaps its logits at \(cap), which saturates: a device "
                + "argmax over the raw row and a host argmax over the capped one can break a "
                + "tie differently"
        }
        if rotarySpecs.count > 1 || support.perLayerEmbedding != nil {
            return "this checkpoint carries per-layer rotary tables or per-layer embeddings, "
                + "which are staged per step rather than chained on device"
        }
        let table: TensorView
        do {
            table = try weights.view(of: embeddingName)
        } catch {
            return "the embedding table \(embeddingName) is unreadable: \(error)"
        }
        if let reason = chainable.prepareChain(
            steps: steps, residualInput: DecodeGraph.hiddenName, embedding: table,
            embeddingScale: support.embeddingScale)
        {
            return reason
        }
        // The N-wide rotation tables, allocated here so that no token allocates.
        let queryWidth = architecture.headCount * architecture.headDimension
        let keyWidth = architecture.keyValueHeadCount * architecture.headDimension
        let failure: String? = state.withLock { state in
            do throws(EngineError) {
                func table(_ width: Int) throws(EngineError) -> MutableTensor {
                    MutableTensor(dataType: .float32, shape: try TensorShape([width, steps]))
                }
                state.chainQueryCosine = try table(queryWidth)
                state.chainQuerySine = try table(queryWidth)
                state.chainKeyCosine = try table(keyWidth)
                state.chainKeySine = try table(keyWidth)
                state.chainSteps = steps
                return nil
            } catch {
                return "the chained rotation tables could not be allocated: \(error)"
            }
        }
        return failure
    }

    /// Every step after the first embeds whichever token the previous step chose, which the host never sees. If the caller keeps fewer than `steps` answers, it must truncate `cache` back to match.
    public func chained(
        firstToken: Int, firstPosition: Int, steps: Int, forbidding forbidden: [Int],
        cache: any KeyValueCache
    ) throws(EngineError) -> [Int] {
        guard let chainable = compiled as? any ChainedDecodeGraph else {
            throw EngineError.unsupportedOperation(
                backend: backend.rawValue, operation: "this region cannot chain decode steps")
        }
        guard steps >= 1, steps <= chainable.chainedSteps else {
            throw EngineError.shapeMismatch(
                expected: [chainable.chainedSteps], actual: [steps])
        }
        guard firstToken >= 0, firstToken < architecture.vocabularySize else {
            throw EngineError.shapeMismatch(
                expected: [architecture.vocabularySize], actual: [firstToken])
        }
        let table = try weights.view(of: embeddingName)
        let names = DecodeGraphBuilder.RotaryTables.standard
        let positions = Array(firstPosition ..< (firstPosition + steps))
        let outcome: Result<[Int], EngineError> = state.withLock { state in
            do throws(EngineError) {
                guard state.chainSteps >= steps else {
                    throw EngineError.unsupportedOperation(
                        backend: backend.rawValue,
                        operation: "this decoder was never prepared for chained decoding")
                }
                try LanguageModel.gather(
                    token: firstToken, from: table, scale: support.embeddingScale, index: 0, into: &state.hidden,
                    row: &state.row)
                let rotarySchedule = DecodeGraphBuilder.RotaryTables.Schedule(
                    headDimension: architecture.headDimension, pairing: architecture.ropePairing,
                    inverseFrequencies: support.inverseFrequencies)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &state.chainQueryCosine, sine: &state.chainQuerySine,
                    positions: positions, heads: architecture.headCount,
                    schedule: rotarySchedule)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &state.chainKeyCosine, sine: &state.chainKeySine,
                    positions: positions, heads: architecture.keyValueHeadCount,
                    schedule: rotarySchedule)
                let inputs: [String: TensorView] = [
                    DecodeGraph.hiddenName: try state.hidden.view(named: DecodeGraph.hiddenName),
                    names.queryCosine: try state.chainQueryCosine.view(
                        named: names.queryCosine),
                    names.querySine: try state.chainQuerySine.view(named: names.querySine),
                    names.keyCosine: try state.chainKeyCosine.view(named: names.keyCosine),
                    names.keySine: try state.chainKeySine.view(named: names.keySine)
                ]
                return .success(
                    try chainable.executeChain(
                        inputs: inputs, steps: steps, forbidding: forbidden, cache: cache))
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }
}
