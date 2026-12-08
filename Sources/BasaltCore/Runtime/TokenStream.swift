import Synchronization

/// A generation, delivered one token at a time. Cancellation ends the stream (returns `nil`, records `FinishReason.cancelled`) rather than throwing, since already-delivered tokens are real. `Sendable`, but its iterator is not — two iterators would share one cache and random stream, which `DecoderCache`'s contract forbids.
/// Undelivered chained work is rolled back on cancellation; a backend failure during recovery is surfaced like any other execution failure.
public struct TokenStream: AsyncSequence, Sendable {
    public typealias Element = Int
    public typealias Failure = EngineError

    private let model: LanguageModel
    private let cache: any DecoderCache
    private let prompt: [Int]
    private let options: GenerationOptions
    private let constraint: (any DecodingConstraint)?
    private let arena: ScratchArena
    private let start: StreamStart

    /// Why the generation ended, once it has.
    public let outcome: GenerationOutcome

    init(
        model: LanguageModel,
        cache: any DecoderCache,
        prompt: [Int],
        options: GenerationOptions,
        constraint: (any DecodingConstraint)?,
        arena: ScratchArena,
        start: StreamStart = StreamStart()
    ) {
        self.model = model
        self.cache = cache
        self.prompt = prompt
        self.options = options
        self.constraint = constraint
        self.arena = arena
        self.start = start
        self.outcome = GenerationOutcome()
    }

    public func makeAsyncIterator() -> Iterator {
        Iterator(
            model: model, cache: cache, tokens: prompt, options: options,
            constraint: constraint, arena: arena, outcome: outcome, start: start)
    }

    /// Drives one generation to its end.
    public struct Iterator: AsyncIteratorProtocol {
        public typealias Element = Int
        public typealias Failure = EngineError

        private let model: LanguageModel
        private let cache: any DecoderCache
        private let options: GenerationOptions
        private let arena: ScratchArena
        private let outcome: GenerationOutcome
        private let start: StreamStart

        /// Prompt plus everything emitted — the penalty window and the stop-sequence check both read it.
        private var tokens: [Int]

        /// How much of `tokens` the cache has seen — tracked here, not read back, because a cache reports *resident* positions and eviction makes the two differ.
        private var covered = 0

        private var emitted = 0
        private var constraint: (any DecodingConstraint)?
        private var pending: FinishReason?
        private var finished = false

        /// Held, not yielded together — the contract is one token per `next()` regardless of internal batching; chaining changes when tokens are computed, not when they're delivered.
        private var buffered: [Int] = []
        private var delivered = 0

        /// Original submission width, including any suffix the stop check removed from the delivery buffer.
        private var batchSteps = 0

        /// The log-probability of the token the last `next()` returned, when `GenerationOptions.logprobs` asks for it.
        public private(set) var lastLogprob: TokenLogprob?

        /// How many tokens *this* call's submission produced (0 if it returned one an earlier submission already computed) — batching breaks "one `next()` = one decode step", so a caller wanting a per-token time divides its own measurement by this.
        public private(set) var batchTokens = 0

        init(
            model: LanguageModel, cache: any DecoderCache, tokens: [Int],
            options: GenerationOptions, constraint: (any DecodingConstraint)?,
            arena: ScratchArena, outcome: GenerationOutcome, start: StreamStart
        ) {
            self.model = model
            self.cache = cache
            self.tokens = tokens
            self.options = options
            self.constraint = constraint
            self.arena = arena
            self.outcome = outcome
            self.start = start
            self.covered = start.resumingAt
            self.generator = SeededGenerator(seed: options.seed)
        }

        private var generator: SeededGenerator

        public mutating func next() async throws(EngineError) -> Int? {
            try await next(isolation: nil)
        }

        public mutating func next(
            isolation actor: isolated (any Actor)? = #isolation
        ) async throws(EngineError) -> Int? {
            if finished { return nil }
            // `pending` is only consumed once `buffered` is empty — concluding earlier would swallow tokens a chained submission already produced but hasn't handed out yet.
            if buffered.isEmpty, let pending { return conclude(pending) }
            // Unconditional yield, before any work: a decode step never suspends on its own, so without this a whole generation could starve the caller's other work and never notice a `cancel()` — one yield per token makes the non-suspending quantum exactly one token.
            await Task.yield()
            if Task.isCancelled { return try cancel() }
            batchTokens = 0
            lastLogprob = nil
            // Construction and iteration may be separated by other cache use; check again before the first write.
            try validateStart()
            if let token = try dequeue() { return token }
            guard emitted < options.maximumTokens else { return conclude(.budgetReached) }
            if try runBatch() { return try dequeue() }

            // One loop feeds whatever the cache hasn't seen (the whole prompt in chunks, then one token at a time) — prefill/decode equivalence is a property of sharing this cache-driven loop, not of two paths agreeing.
            var logits: [Float] = []
            while covered < tokens.count {
                if Task.isCancelled { return try cancel() }
                let end = start.chunkEnd(from: covered, chunk: options.prefillChunk, count: tokens.count)
                logits = try model.logitsOfLastPosition(
                    tokens: Array(tokens[covered ..< end]),
                    positions: Array(covered ..< end), cache: cache, scratch: arena)
                covered = end
                if covered == start.checkpointAt { try start.saveCheckpoint(of: cache) }
                if covered < tokens.count { await Task.yield() }
            }
            guard !logits.isEmpty else { return conclude(.budgetReached) }
            let raw = options.logprobs == nil ? [] : logits

            try adjust(&logits)

            let token = options.policy.token(from: logits, using: &generator)
            lastLogprob = options.logprobs.map { TokenLogprob.of(token, in: raw, top: $0) }
            tokens.append(token)
            emitted += 1
            batchTokens = 1
            try constraint?.advance(to: token)

            // The stop token itself is always delivered; the reason is taken on the *next* call — swallowing it here would make this stream disagree with `LanguageModel.generate` about what a generation is.
            if constraint?.isComplete == true {
                pending = .constraintSatisfied
            } else if options.stopTokens.contains(token) {
                pending = .stopToken(token)
            } else if let matched = matchedStopSequence(within: tokens.count, emitted: emitted) {
                pending = .stopSequence(matched)
            } else if emitted >= options.maximumTokens {
                pending = .budgetReached
            }
            return token
        }

        private func validateStart() throws(EngineError) {
            guard covered == start.resumingAt, tokens.count == start.promptCount else { return }
            try start.validate(cache, layers: model.architecture.attentionLayerCount(upTo: model.layerCount))
        }

        /// Everything done to a row of logits before the policy sees it, in order: the bias, the repetition penalties, DRY, then the bias's bans once more (a penalty below one revives a banned logit, so a ban is a mask applied last, not arithmetic on infinity), and last the constraint's mask, so that nothing after it can lift a forbidden token back above negative infinity. Throws `noTokenAllowed` if that leaves nothing to choose: a policy always returns something, and with every logit banned that is token 0, which a ban or a mask has just removed.
        private func adjust(_ logits: inout [Float]) throws(EngineError) {
            options.logitBias.apply(to: &logits)
            options.penalties.apply(to: &logits, history: tokens)
            options.dry.apply(to: &logits, history: tokens)
            options.logitBias.enforceBans(on: &logits)
            if let constraint { try constraint.mask(&logits) }
            let strict = options.logitBias.hasBans || constraint != nil
            guard LogitBias.leavesAChoice(in: logits, strict: strict) else { throw EngineError.noTokenAllowed }
        }

        /// `emitted` counts only the model's own tokens, not the prompt's, so a prompt that happens to end with a stop sequence doesn't stop the generation before it starts.
        private func matchedStopSequence(within count: Int, emitted: Int) -> [Int]? {
            for sequence in options.stopSequences
            where !sequence.isEmpty && sequence.count <= emitted && sequence.count <= count {
                if Array(tokens[(count - sequence.count) ..< count]) == sequence { return sequence }
            }
            return nil
        }

        /// `emitted` increments here (on hand-out), not when the batch lands, so budget and stop-sequence accounting count what the caller was actually given.
        private mutating func dequeue() throws(EngineError) -> Int? {
            guard delivered < buffered.count else { return nil }
            let token = buffered[delivered]
            delivered += 1
            emitted += 1
            try constraint?.advance(to: token)
            if delivered == buffered.count {
                try rollbackBatch(keeping: delivered)
                buffered = []
                delivered = 0
                batchSteps = 0
            }
            return token
        }

        /// Every guard condition here exists so the device's on-chip argmax is provably the host's answer (greedy, no penalties, a fixed-or-no constraint) — a chained step picks its token before the host ever sees the row, so any future post-processing added to `next()` must also gate this path or chained decode silently diverges.
        private mutating func runBatch() throws(EngineError) -> Bool {
            guard options.decodeBatch > 1, options.logprobs == nil, covered >= 1, covered == tokens.count - 1,
                options.policy == .greedy, !options.penalties.isActive, !options.logitBias.isActive,
                !options.dry.isActive,
                let uniform = cache as? any KeyValueCache,
                let decoder = model.compiledDecoder, decoder.accepts(uniform), decoder.chainedSteps >= 1
            else { return false }
            let forbidden: [Int]
            if let constraint {
                guard let fixed = constraint.invariantlyForbidden, !constraint.isComplete,
                    fixed.count <= decoder.chainedForbiddenCapacity
                else { return false }
                forbidden = fixed.sorted()
            } else {
                forbidden = []
            }
            // Sized to the slots still free under every eviction policy: a batch that evicted the oldest positions to
            // make room has overwritten what a stop token inside it would need back, and cannot be wound back past
            // what it wrote.
            let room = uniform.shape.capacity - uniform.length(ofLayer: 0)
            let steps = Swift.min(
                decoder.chainedSteps, options.decodeBatch, options.maximumTokens - emitted,
                room)
            guard steps >= 1 else { return false }

            let produced = try decoder.chained(
                firstToken: tokens[covered], firstPosition: covered, steps: steps,
                forbidding: forbidden, cache: uniform)
            covered += steps
            batchSteps = steps
            tokens.append(contentsOf: produced)
            bufferBatch(steps)
            batchTokens = buffered.count
            return true
        }

        /// Buffers only the prefix through the first stop. Cache rollback waits until delivery finishes or cancellation occurs: replaying a stop prefix immediately would consume the recurrent snapshot a cancellation inside that prefix still needs.
        private mutating func bufferBatch(_ steps: Int) {
            let first = tokens.count - steps
            var kept = steps
            var reason: FinishReason?
            for offset in 0 ..< steps {
                let token = tokens[first + offset]
                let count = emitted + offset + 1
                if options.stopTokens.contains(token) {
                    reason = .stopToken(token)
                } else if let matched = matchedStopSequence(
                    within: first + offset + 1, emitted: count)
                {
                    reason = .stopSequence(matched)
                } else if count >= options.maximumTokens {
                    reason = .budgetReached
                }
                if reason != nil {
                    kept = offset + 1
                    break
                }
            }
            let dropped = steps - kept
            if dropped > 0 { tokens.removeLast(dropped) }
            buffered = Array(tokens[first...])
            delivered = 0
            pending = reason
        }

        private mutating func cancel() throws(EngineError) -> Int? {
            batchTokens = 0
            if !buffered.isEmpty {
                tokens.removeLast(buffered.count - delivered)
                try rollbackBatch(keeping: delivered)
                buffered = []
                delivered = 0
                batchSteps = 0
            }
            return conclude(.cancelled)
        }

        /// The cache still holds the whole submission, not just the stop prefix in `buffered`.
        private mutating func rollbackBatch(keeping kept: Int) throws(EngineError) {
            let dropped = batchSteps - kept
            guard dropped > 0 else { return }
            covered -= dropped
            if cache.recurrentShape != nil {
                try rewindAndReplay(keeping: kept)
            } else {
                try cache.truncate(
                    toPosition: covered, layerCount: model.architecture.attentionLayerCount(upTo: model.layerCount))
            }
        }

        /// A recurrent state cannot be cut back by `dropped` tokens, so the batch is undone whole and its kept steps run again: the state goes back to the batch's start, the keys and values are truncated by every step the batch took, and the first `kept` steps are replayed through the single-step path. The result is the state a run that never batched would have, by construction and not by argument.
        private mutating func rewindAndReplay(keeping kept: Int) throws(EngineError) {
            guard let rewinding = cache as? any RecurrentStateRewinding,
                rewinding.holdsBatchStartState, let decoder = model.compiledDecoder
            else {
                throw EngineError.unsupportedArchitecture(
                    feature: "discarding undelivered tokens from a chained recurrent batch",
                    detail:
                        "the state has folded every token of the batch into one matrix and this "
                        + "cache holds no copy of it from before the batch")
            }
            try rewinding.rewindRecurrentStateToBatchStart()
            // `covered` is already where the kept steps end; rewind only the model's active KV slots.
            // Extra allocated slots were never appended by the submission and have no batch to undo.
            let first = covered - kept
            try cache.truncate(
                toPosition: first, layerCount: model.architecture.attentionLayerCount(upTo: model.layerCount))
            for offset in 0 ..< kept {
                _ = try decoder.logits(
                    token: tokens[first + offset], position: first + offset, cache: rewinding)
            }
        }

        private mutating func conclude(_ reason: FinishReason) -> Int? {
            finished = true
            outcome.record(reason)
            arena.drain()
            return nil
        }
    }
}
