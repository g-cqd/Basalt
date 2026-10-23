import Synchronization

/// A generation, delivered one token at a time. Cancellation ends the stream (returns `nil`, records `FinishReason.cancelled`) rather than throwing, since already-delivered tokens are real. `Sendable`, but its iterator is not — two iterators would share one cache and random stream, which `KeyValueCache`'s contract forbids.
public struct TokenStream: AsyncSequence, Sendable {
    public typealias Element = Int
    public typealias Failure = EngineError

    private let model: LanguageModel
    private let cache: any KeyValueCache
    private let prompt: [Int]
    private let options: GenerationOptions
    private let constraint: (any DecodingConstraint)?
    private let arena: ScratchArena

    /// Why the generation ended, once it has.
    public let outcome: GenerationOutcome

    init(
        model: LanguageModel,
        cache: any KeyValueCache,
        prompt: [Int],
        options: GenerationOptions,
        constraint: (any DecodingConstraint)?,
        arena: ScratchArena
    ) {
        self.model = model
        self.cache = cache
        self.prompt = prompt
        self.options = options
        self.constraint = constraint
        self.arena = arena
        self.outcome = GenerationOutcome()
    }

    public func makeAsyncIterator() -> Iterator {
        Iterator(
            model: model, cache: cache, tokens: prompt, options: options,
            constraint: constraint, arena: arena, outcome: outcome)
    }

    /// Drives one generation to its end.
    public struct Iterator: AsyncIteratorProtocol {
        public typealias Element = Int
        public typealias Failure = EngineError

        private let model: LanguageModel
        private let cache: any KeyValueCache
        private let options: GenerationOptions
        private let arena: ScratchArena
        private let outcome: GenerationOutcome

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

        /// How many tokens *this* call's submission produced (0 if it returned one an earlier submission already computed) — batching breaks "one `next()` = one decode step", so a caller wanting a per-token time divides its own measurement by this.
        public private(set) var batchTokens = 0

        init(
            model: LanguageModel, cache: any KeyValueCache, tokens: [Int],
            options: GenerationOptions, constraint: (any DecodingConstraint)?,
            arena: ScratchArena, outcome: GenerationOutcome
        ) {
            self.model = model
            self.cache = cache
            self.tokens = tokens
            self.options = options
            self.constraint = constraint
            self.arena = arena
            self.outcome = outcome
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
            if Task.isCancelled { return conclude(.cancelled) }
            batchTokens = 0
            // Construction and iteration may be separated by other cache use; check again before the first write.
            try validateStart()
            if let token = dequeue() { return token }
            guard emitted < options.maximumTokens else { return conclude(.budgetReached) }
            if try runBatch() { return dequeue() }

            // One loop feeds whatever the cache hasn't seen (the whole prompt in chunks, then one token at a time) — prefill/decode equivalence is a property of sharing this cache-driven loop, not of two paths agreeing.
            var logits: [Float] = []
            while covered < tokens.count {
                if Task.isCancelled { return conclude(.cancelled) }
                let end = Swift.min(covered + options.prefillChunk, tokens.count)
                logits = try model.logitsOfLastPosition(
                    tokens: Array(tokens[covered ..< end]),
                    positions: Array(covered ..< end), cache: cache, scratch: arena)
                covered = end
                if covered < tokens.count { await Task.yield() }
            }
            guard !logits.isEmpty else { return conclude(.budgetReached) }

            options.penalties.apply(to: &logits, history: tokens)
            // Applied last, so nothing after it can lift a grammar-forbidden token back above negative infinity.
            if let constraint { try constraint.mask(&logits) }

            let token = options.policy.token(from: logits, using: &generator)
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
            if covered == 0 { try cache.requireEmptyForGeneration() }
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
        private mutating func dequeue() -> Int? {
            guard delivered < buffered.count else { return nil }
            let token = buffered[delivered]
            delivered += 1
            emitted += 1
            if delivered == buffered.count {
                buffered = []
                delivered = 0
            }
            return token
        }

        /// Every guard condition here exists so the device's on-chip argmax is provably the host's answer (greedy, no penalties, a fixed-or-no constraint) — a chained step picks its token before the host ever sees the row, so any future post-processing added to `next()` must also gate this path or chained decode silently diverges.
        private mutating func runBatch() throws(EngineError) -> Bool {
            guard options.decodeBatch > 1, covered >= 1, covered == tokens.count - 1,
                options.policy == .greedy, !options.penalties.isActive,
                let decoder = model.compiledDecoder, decoder.chainedSteps >= 1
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
            let room = cache.shape.capacity - cache.length(ofLayer: 0)
            let steps = Swift.min(
                decoder.chainedSteps, options.decodeBatch, options.maximumTokens - emitted,
                room)
            guard steps >= 1 else { return false }

            let produced = try decoder.chained(
                firstToken: tokens[covered], firstPosition: covered, steps: steps,
                forbidding: forbidden, cache: cache)
            covered += steps
            tokens.append(contentsOf: produced)
            try trim(steps)
            batchTokens = buffered.count
            return true
        }

        /// Truncates the cache back to the first stopping token, so a mid-batch stop leaves the same cache state (and emitted tokens) the one-at-a-time path would have — a batch is generated before any of it can be checked.
        private mutating func trim(_ steps: Int) throws(EngineError) {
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
            if dropped > 0 {
                tokens.removeLast(dropped)
                covered -= dropped
                if cache.shape.recurrent != nil {
                    try rewindAndReplay(steps: steps, kept: kept)
                } else {
                    try cache.truncate(toLength: cache.length(ofLayer: 0) - dropped)
                }
            }
            // Called even though this constraint was already known to be unaffected by these tokens — the protocol requires every emitted token to be advanced past, and a future constraint that isn't always invariant must not silently miss them.
            for token in tokens[first...] { try constraint?.advance(to: token) }
            buffered = Array(tokens[first...])
            delivered = 0
            pending = reason
        }

        /// A recurrent state cannot be cut back by `dropped` tokens, so the batch is undone whole and its kept steps run again: the state goes back to the batch's start, the keys and values are truncated by every step the batch took, and the first `kept` steps are replayed through the single-step path. The result is the state a run that never batched would have, by construction and not by argument.
        private mutating func rewindAndReplay(steps: Int, kept: Int) throws(EngineError) {
            guard let rewinding = cache as? any RecurrentStateRewinding,
                rewinding.holdsBatchStartState, let decoder = model.compiledDecoder
            else {
                throw EngineError.unsupportedArchitecture(
                    feature: "a stop inside a chained batch over a recurrent state",
                    detail:
                        "the state has folded every token of the batch into one matrix and this "
                        + "cache holds no copy of it from before the batch")
            }
            try rewinding.rewindRecurrentStateToBatchStart()
            for layer in 0 ..< cache.shape.layerCount {
                try cache.truncate(toLength: cache.length(ofLayer: layer) - steps, layer: layer)
            }
            // `covered` is already where the kept steps end; their inputs are the tokens from the batch's start.
            let start = covered - kept
            for offset in 0 ..< kept {
                _ = try decoder.logits(
                    token: tokens[start + offset], position: start + offset, cache: cache)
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
