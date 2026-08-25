import func Foundation.cosf
import func Foundation.sinf

/// Running several decode steps per submission.
///
/// **The arithmetic this exists for.** A decode step on this machine costs the
/// device 4.05 ms and the host 1.33 ms. Of that host time ~690 µs is encoding
/// 452 dispatches and ~460 µs is the round trip — commit to GPU start, GPU end
/// to this thread waking. The first falls when the region is described more
/// cheaply. The second does not fall at all, because it is a property of *a
/// submission* rather than of what is in one; the only thing that removes it is
/// making fewer submissions, and the only reason there is one per token is that
/// the host holds the argmax and the embedding gather between them.
///
/// ``ChainedDecodeGraph`` moves both onto the device. This is the decode step's
/// side of it: the rotation tables for all N positions staged at once — their
/// positions are known in advance, since they do not depend on which token is
/// chosen — the first residual stream gathered on the host as before, and N
/// identifiers back instead of N logit rows.
///
/// **What is not here, deliberately.** No sampler, no penalties, no mask.
/// Chaining is available exactly when none of those can change the answer, and
/// the caller establishes that before asking; see ``TokenStream``. This type
/// will not check a policy it was not given.
extension CompiledDecoder {
    /// Steps this decoder runs per submission, or zero when it runs unchained.
    ///
    /// - Complexity: O(1).
    public var chainedSteps: Int {
        (compiled as? any ChainedDecodeGraph)?.chainedSteps ?? 0
    }

    /// The most identifiers one chained submission will suppress, or zero when
    /// this decoder does not chain.
    ///
    /// - Complexity: O(1).
    public var chainedForbiddenCapacity: Int {
        (compiled as? any ChainedDecodeGraph)?.chainedForbiddenCapacity ?? 0
    }

    /// Prepares this decoder to chain up to `steps` decode steps, or says why it
    /// will not.
    ///
    /// - Parameter steps: the widest batch. One means "do not chain", and is not
    ///   a refusal: the unchained path is the same code it always was, which is
    ///   what makes the change provably neutral at N = 1.
    /// - Returns: `nil` when prepared, or the sentence explaining why not.
    /// - Complexity: O(`steps` · *region steps*), once per model.
    public func preparingChain(steps: Int) -> String? {
        guard steps >= 2 else { return nil }
        guard let chainable = compiled as? any ChainedDecodeGraph else {
            return "\(backend) compiled this decode step and cannot chain it: sampling and the "
                + "embedding gather have no device-side form there"
        }
        // Monotonic is not enough. `cap · tanh(x/cap)` cannot reorder finite
        // values, but it saturates: two logits far above the cap are both
        // exactly `cap` in fp32 afterwards, and a host argmax over the capped
        // row then breaks that tie by the lower identifier where a device argmax
        // over the raw row breaks it by the true maximum. Rare, and a divergence
        // is a divergence.
        if let cap = support.finalLogitSoftcap, cap != 0 {
            return "this checkpoint softcaps its logits at \(cap), which saturates: a device "
                + "argmax over the raw row and a host argmax over the capped one can break a "
                + "tie differently"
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

    /// Runs `steps` chained decode steps and returns the identifier each chose.
    ///
    /// - Parameters:
    ///   - firstToken: what the first step embeds. Every step after it embeds
    ///     what the step before it chose, which the host never sees.
    ///   - firstPosition: the first step's absolute position; the rest follow it.
    ///   - steps: `1 ... chainedSteps`.
    ///   - forbidden: identifiers the argmax may not choose — what an invariant
    ///     constraint's `-infinity` mask amounts to.
    ///   - cache: the sequence's cache, which advances by `steps` positions. A
    ///     caller that keeps fewer than `steps` of the answers must wind it back;
    ///     see ``KeyValueCache/truncate(toLength:)``.
    /// - Returns: `steps` identifiers, oldest first.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a token
    ///   outside the vocabulary or a `steps` this decoder was not prepared for,
    ///   and whatever the region throws.
    /// - Complexity: one submission of `steps` forward passes, plus O(`steps` ·
    ///   *heads* · *headDim*) for the rotation tables.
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
        let positions = Array(firstPosition..<(firstPosition + steps))
        let outcome: Result<[Int], EngineError> = state.withLock { state in
            do throws(EngineError) {
                guard state.chainSteps >= steps else {
                    throw EngineError.unsupportedOperation(
                        backend: backend.rawValue,
                        operation: "this decoder was never prepared for chained decoding")
                }
                try LanguageModel.gather(
                    token: firstToken, from: table, width: architecture.embeddingDimension,
                    scale: support.embeddingScale, index: 0, into: &state.hidden,
                    row: &state.row)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &state.chainQueryCosine, sine: &state.chainQuerySine,
                    positions: positions, heads: architecture.headCount,
                    headDimension: architecture.headDimension,
                    pairing: architecture.ropePairing,
                    inverseFrequencies: support.inverseFrequencies)
                DecodeGraphBuilder.RotaryTables.fill(
                    cosine: &state.chainKeyCosine, sine: &state.chainKeySine,
                    positions: positions, heads: architecture.keyValueHeadCount,
                    headDimension: architecture.headDimension,
                    pairing: architecture.ropePairing,
                    inverseFrequencies: support.inverseFrequencies)
                let inputs: [String: TensorView] = [
                    DecodeGraph.hiddenName: try state.hidden.view(named: DecodeGraph.hiddenName),
                    names.queryCosine: try state.chainQueryCosine.view(
                        named: names.queryCosine),
                    names.querySine: try state.chainQuerySine.view(named: names.querySine),
                    names.keyCosine: try state.chainKeyCosine.view(named: names.keyCosine),
                    names.keySine: try state.chainKeySine.view(named: names.keySine),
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
