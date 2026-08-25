/// A compiled decode region that can run several steps per submission, each
/// step's chosen token feeding the next one **on the device**.
///
/// **Why this is a protocol beside ``CompiledGraph`` rather than a method on
/// it.** The three terms of a token — host encode, device execution, and the
/// round trip that joins them — are removed by three different means, and by the
/// time this was written only the third was left. On this machine a decode
/// step's device time is already below the entire per-token budget of the engine
/// it is measured against; what remains is 460 µs of commit-to-GPU-start plus
/// GPU-end-to-thread-wake, paid **once per submission**. Nothing about a
/// submission makes it cheaper. The only thing that removes it is submitting
/// less often, and the only reason the host is in the loop at all is that it
/// holds two pieces of arithmetic: the argmax that turns a logit row into a
/// token, and the gather that turns that token back into an embedding row.
///
/// Move both onto the device and N steps fit in one command buffer, so the round
/// trip is paid once per N tokens instead of once per token.
///
/// **It is a separate protocol because most backends cannot do it and should not
/// have to say so.** A conformance means the region owns kernels for the argmax
/// and the gather, can address the embedding table where it computes, and can
/// state N different ring positions in one submission. That is a property of one
/// backend's compiled form, not of compilation.
///
/// ### What a caller must guarantee before using it
/// A chained step's token is chosen on the device, so everything the host used
/// to do to a logit row between the region and the sampler has to be either
/// absent or provably unable to change the answer:
///
/// - **The policy must be greedy.** A draw needs the distribution and a random
///   stream, and neither is on the device.
/// - **Penalties must be neutral.** They change the row and therefore the
///   argmax.
/// - **A constraint must be invariant** — the same forbidden identifiers at
///   every step — because a mask that depends on what has been emitted cannot be
///   computed before the batch runs. See
///   ``DecodingConstraint/invariantlyForbidden``.
/// - **The checkpoint must not softcap its logits.** `cap · tanh(x/cap)` is
///   monotonic, so it cannot reorder finite values — but it *saturates*: two
///   logits far above the cap both become exactly `cap` in fp32, and the host
///   would then break that tie by the lower identifier where the device breaks
///   it by the true maximum. Rare, and a divergence is a divergence.
public protocol ChainedDecodeGraph: CompiledGraph {
    /// Steps this region has been prepared to run in one submission, or zero
    /// when it has not been prepared.
    ///
    /// A prepared chain may be run for **fewer** steps than this, which is what
    /// lets a generation with three tokens of budget left run three rather than
    /// eight. It can never be run for more: the encoding, the constants and the
    /// staging buffers were all sized here.
    var chainedSteps: Int { get }

    /// Prepares this region to run `steps` decode steps per submission, or
    /// reports why it will not.
    ///
    /// - Parameters:
    ///   - steps: the most steps one submission will chain. One is legal and
    ///     means "prepare nothing"; the unchained path is not merely equivalent
    ///     to a chain of one, it is the same code it always was.
    ///   - residualInput: which of the region's inputs the gather writes — the
    ///     residual stream entering the first block. Every *other* input is
    ///     staged once per chained step and so is allocated N times over.
    ///   - embedding: the table the gather reads a row of.
    ///   - embeddingScale: what that row is multiplied by, which is Gemma's
    ///     `sqrt(d)` and one everywhere else.
    /// - Returns: `nil` when the region is prepared, and otherwise a sentence
    ///   saying what stopped it — returned rather than thrown for the reason
    ///   ``LanguageModel/preparingDecode(over:chaining:)`` returns its own: "why
    ///   is this slow" is usually answered by "the path you assumed was running
    ///   isn't", and that answer has to reach a caller.
    /// - Complexity: O(*steps* · *region steps*), once per model.
    func prepareChain(
        steps: Int, residualInput: String, embedding: TensorView, embeddingScale: Float
    ) -> String?

    /// The most identifiers ``executeChain(inputs:steps:forbidding:cache:)``
    /// will suppress in one call.
    ///
    /// Fixed when the chain is prepared, because the suppressed set belongs to a
    /// *generation* and the chain belongs to a *model*: one region serves many
    /// streams, and each may forbid something different. Anything longer is
    /// refused rather than truncated — a terminator that silently stopped being
    /// suppressed would end a run that was asked to keep going.
    var chainedForbiddenCapacity: Int { get }

    /// Runs `steps` chained decode steps in one submission.
    ///
    /// - Parameters:
    ///   - inputs: the residual stream for the **first** step only, and every
    ///     other input at `steps` times its single-step width — the rotation
    ///     tables for all `steps` absolute positions, laid end to end in the
    ///     order they will be used. They are staged before the commit because
    ///     the host cannot write into a command buffer it has already handed
    ///     over.
    ///   - steps: how many to run, `1 ... chainedSteps`.
    ///   - forbidden: identifiers the argmax may not choose, at most
    ///     ``chainedForbiddenCapacity`` of them. Skipping them in the reduction
    ///     is what the host's `-infinity` mask amounts to, and it avoids writing
    ///     to a logit row the next step is about to overwrite anyway.
    ///   - cache: the sequence's cache, which advances by `steps` positions.
    /// - Returns: the identifier each step chose, oldest first — `steps` of
    ///   them. The residual stream of step *k+1* is the row named by entry *k*,
    ///   so the caller has already been given every token that entered the cache
    ///   plus the one that did not.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a missing or
    ///   mis-sized input, ``EngineError/cacheCapacityExceeded(requested:capacity:)``
    ///   when `steps` positions will not fit, or
    ///   ``EngineError/unsupportedOperation(backend:operation:)`` when the region
    ///   was never prepared or the submission failed.
    /// - Complexity: one submission of `steps` forward passes.
    func executeChain(
        inputs: [String: TensorView], steps: Int, forbidding forbidden: [Int],
        cache: (any KeyValueCache)?
    ) throws(EngineError) -> [Int]
}
