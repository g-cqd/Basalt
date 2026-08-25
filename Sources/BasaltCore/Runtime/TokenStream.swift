import Synchronization

/// A generation, delivered one token at a time.
///
/// **Why an `AsyncSequence` and not a callback or an array.** The only reason a
/// local engine is worth building is that the first token arrives in
/// milliseconds and the rest arrive while the reader is reading. A function that
/// returns `[Int]` throws that away. A callback keeps it and gives the caller no
/// way to stop, no back-pressure, and no place to put an error. An async sequence
/// is the shape where "stop reading" and "stop generating" are the same act.
///
/// ### Cancellation
/// Checked before every step and between every prefill chunk, so the longest a
/// cancelled generation keeps running is one chunk of prefill or one decode step.
/// A cancelled stream **ends** rather than throwing: it returns `nil` and records
/// ``FinishReason/cancelled`` on ``outcome``. That is deliberate — the tokens
/// already delivered are real and a caller should not have to catch an error to
/// keep them — and it is why the reason is worth reading even on a run that
/// looked like it finished.
///
/// ### What this does not do
/// It does not run on a thread of its own. A decode step is synchronous,
/// CPU-bound, and bounded: the work between two suspension points is one chunk
/// of prefill or one token. Handing it to a detached task would buy nothing but
/// a hop, and would take the caller's ability to stop it by simply not asking
/// for the next token. A caller that must not block its own executor should
/// drive the stream from a task it is willing to have busy.
///
/// ### Concurrency
/// `Sendable`, and its iterator is not. Two iterators over one stream would
/// share a cache and a random stream, which the ``KeyValueCache`` contract
/// already forbids — one stream, one iteration.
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

        /// Prompt plus everything emitted — the penalty window's history and the
        /// stop-sequence tail both read it.
        private var tokens: [Int]

        /// How many of ``tokens`` the cache has been shown. Tracked rather than
        /// read back from the cache because a cache reports *resident*
        /// positions and eviction makes the two differ.
        private var covered = 0

        private var emitted = 0
        private var constraint: (any DecodingConstraint)?
        private var pending: FinishReason?
        private var finished = false

        /// Tokens one chained submission produced and this iterator has not
        /// handed out yet, and how many of them it has.
        ///
        /// **Held rather than yielded together, and that is the contract.** A
        /// caller renders as it reads; the stream promises one token per
        /// `next()` and goes on promising it. What chaining changes is when the
        /// tokens are *computed*, not when they are delivered — eight steps at
        /// ~5 ms is 40 ms of granularity against a screen that redraws at 16.
        private var buffered: [Int] = []
        private var delivered = 0

        /// Tokens the submission made by *this* call produced, or zero when the
        /// call returned one that an earlier submission had already computed.
        ///
        /// **Readable because a wall clock per `next()` stops meaning what it
        /// meant.** With one submission per token the two coincide and a caller
        /// timing `next()` is timing a token. With eight, one call pays for
        /// eight and seven pay for an array read, so a median over those calls
        /// reports the array read — which is not a decode step, and is not
        /// comparable to an engine that decodes one at a time. A caller that
        /// wants a per-token figure divides its own measurement by this.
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

        /// - Complexity: one forward pass per call after the first; the first
        ///   also runs the prompt, in `ceil(prompt / prefillChunk)` passes.
        public mutating func next(
            isolation actor: isolated (any Actor)? = #isolation
        ) async throws(EngineError) -> Int? {
            if finished { return nil }
            // The reason is taken only once the batch that discovered it has
            // been handed over. A run that stops half way through a chained
            // submission still owes the caller every token up to the one that
            // stopped it, and concluding here would swallow them.
            if buffered.isEmpty, let pending { return conclude(pending) }
            // Unconditionally, before the work rather than after it. A decode
            // step is synchronous from end to end, so without this a whole
            // generation could run without ever suspending — which starves
            // whatever else the caller is running and, worse, means a `cancel()`
            // raised while the loop is running is only noticed because the flag
            // is read below rather than because the loop ever gave way. One
            // yield per token is nothing against a pass over the weights, and it
            // makes the non-suspending quantum exactly one token.
            await Task.yield()
            if Task.isCancelled { return conclude(.cancelled) }
            // Before the budget test and before any work: these were computed by
            // a submission that has already happened, and the budget was
            // enforced on the batch when it was sized.
            batchTokens = 0
            if let token = dequeue() { return token }
            guard emitted < options.maximumTokens else { return conclude(.budgetReached) }
            if try runBatch() { return dequeue() }

            // Feed whatever the cache has not seen. On the first call that is
            // the whole prompt, a chunk at a time; afterwards it is the single
            // token emitted last. One loop for both, because they are the same
            // operation at different widths — which is also why the equivalence
            // between prefilling and decoding one at a time is a property of the
            // cache rather than of two code paths agreeing.
            var logits: [Float] = []
            while covered < tokens.count {
                if Task.isCancelled { return conclude(.cancelled) }
                let end = Swift.min(covered + options.prefillChunk, tokens.count)
                logits = try model.logitsOfLastPosition(
                    tokens: Array(tokens[covered..<end]),
                    positions: Array(covered..<end), cache: cache, scratch: arena)
                covered = end
                if covered < tokens.count { await Task.yield() }
            }
            guard !logits.isEmpty else { return conclude(.budgetReached) }

            options.penalties.apply(to: &logits, history: tokens)
            // The mask is applied last, so nothing can lift a token the grammar
            // forbids back above negative infinity.
            if let constraint { try constraint.mask(&logits) }

            let token = options.policy.token(from: logits, using: &generator)
            tokens.append(token)
            emitted += 1
            batchTokens = 1
            try constraint?.advance(to: token)

            // The token is delivered whatever ends the run, and the reason is
            // taken on the *next* call. A stop token that were swallowed here
            // would make this stream disagree with
            // ``LanguageModel/generate(prompt:maximumTokens:cache:policy:seed:stopTokens:)``
            // about what a generation is, and the equivalence between them is
            // the evidence that either is right.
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

        /// The stop sequence the first `count` tokens end with, if any.
        ///
        /// - Parameter emitted: how many of those are the model's rather than
        ///   the prompt's, so a prompt that happens to end with a stop sequence
        ///   does not stop a generation before it starts.
        /// - Complexity: O(Σ sequence lengths), which is a handful of
        ///   comparisons against a few short arrays.
        private func matchedStopSequence(within count: Int, emitted: Int) -> [Int]? {
            for sequence in options.stopSequences
            where !sequence.isEmpty && sequence.count <= emitted && sequence.count <= count {
                if Array(tokens[(count - sequence.count)..<count]) == sequence { return sequence }
            }
            return nil
        }

        /// The next token a chained submission already computed.
        ///
        /// ``emitted`` moves here rather than when the batch lands, so that the
        /// budget, the stop-sequence window and ``FinishReason/budgetReached``
        /// all count what the caller has actually been handed.
        ///
        /// - Complexity: O(1) amortised.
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

        /// Computes up to ``GenerationOptions/decodeBatch`` decode steps in one
        /// submission, and buffers what a one-at-a-time run would have kept.
        ///
        /// **Every condition here is about whether the device's argmax is the
        /// host's.** A chained step chooses its token before the host has seen
        /// the row it chose from, so everything the host used to do to that row
        /// has to be provably unable to change the answer: greedy, no penalties,
        /// and a constraint that is a fixed forbidden set or none at all.
        /// Anything else falls through to the path below, which is the code it
        /// always was.
        ///
        /// - Returns: `false` when there is no chained path to take.
        /// - Throws: whatever the region throws.
        /// - Complexity: one submission of up to `decodeBatch` forward passes.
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
            // A batch cannot be wound back past what it wrote, so under a policy
            // that refuses to evict it is sized to what will fit.
            let room =
                cache.shape.eviction == .refuse
                ? cache.shape.capacity - cache.length(ofLayer: 0)
                : Int.max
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

        /// Keeps the batch up to and including its first stopping token, and
        /// winds the cache back over everything after it.
        ///
        /// **What this preserves is which tokens are produced.** A batch is
        /// generated before any of it can be checked, so a stop token half way
        /// through leaves positions in the cache that a run stopping there would
        /// never have written. Truncation removes them from the newest end,
        /// which is exactly the state the one-at-a-time path leaves behind — so
        /// the two agree on the emitted tokens *and* on what a caller may do
        /// with the cache afterwards.
        ///
        /// - Throws: whatever the cache or the constraint throws.
        /// - Complexity: O(`steps` · Σ stop-sequence lengths).
        private mutating func trim(_ steps: Int) throws(EngineError) {
            let first = tokens.count - steps
            var kept = steps
            var reason: FinishReason?
            for offset in 0..<steps {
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
                try cache.truncate(toLength: cache.length(ofLayer: 0) - dropped)
            }
            // A constraint that got this far declared itself invariant, so this
            // changes nothing — it is called because the protocol says a token
            // that was emitted was advanced past, and a constraint that later
            // stops being invariant should not silently miss them.
            for token in tokens[first...] { try constraint?.advance(to: token) }
            buffered = Array(tokens[first...])
            delivered = 0
            pending = reason
        }

        private mutating func conclude(_ reason: FinishReason) -> Int? {
            finished = true
            outcome.record(reason)
            arena.drain()
            return nil
        }
    }
}
