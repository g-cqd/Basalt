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
            if let pending { return conclude(pending) }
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
            guard emitted < options.maximumTokens else { return conclude(.budgetReached) }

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

            let token = SamplingPolicy.draw(
                from: options.policy.distribution(from: logits), using: &generator)
            tokens.append(token)
            emitted += 1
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
            } else if let matched = matchedStopSequence() {
                pending = .stopSequence(matched)
            } else if emitted >= options.maximumTokens {
                pending = .budgetReached
            }
            return token
        }

        /// The stop sequence the emitted tail ends with, if any.
        ///
        /// - Complexity: O(Σ sequence lengths), which is a handful of
        ///   comparisons against a few short arrays.
        private func matchedStopSequence() -> [Int]? {
            for sequence in options.stopSequences
            where !sequence.isEmpty && sequence.count <= emitted {
                if Array(tokens.suffix(sequence.count)) == sequence { return sequence }
            }
            return nil
        }

        private mutating func conclude(_ reason: FinishReason) -> Int? {
            finished = true
            outcome.record(reason)
            arena.drain()
            return nil
        }
    }
}

/// Why a generation ended, readable once it has.
///
/// A reference type because the stream is a value and the reason is discovered
/// by whoever iterates it — a caller holding the stream and a caller holding the
/// iterator have to see the same answer. `Mutex` rather than an actor because
/// reading it is a load and an actor hop to do that would be the most expensive
/// thing in the loop.
public final class GenerationOutcome: Sendable {
    private let state = Mutex<FinishReason?>(nil)

    init() {}

    /// `nil` while the generation is still running.
    public var reason: FinishReason? { state.withLock { $0 } }

    /// Records the first reason and ignores any later one, so a stream that is
    /// cancelled after it already finished still reports why it finished.
    func record(_ reason: FinishReason) {
        state.withLock { if $0 == nil { $0 = reason } }
    }
}

extension LanguageModel {
    /// Starts a generation, delivered as tokens arrive.
    ///
    /// - Parameters:
    ///   - prompt: tokens to condition on, at least one. There is no
    ///     distribution to sample from before something has been run.
    ///   - options: budget, policy, penalties, seed, stopping.
    ///   - cache: this sequence's cache, covering every block. Reused across
    ///     steps, which is the whole reason decode is bandwidth-bound rather
    ///     than quadratic.
    ///   - constraint: what the sampler is allowed to choose at each step, or
    ///     `nil` for a free generation.
    ///   - arena: where intermediates come from. One per generation by default,
    ///     so the buffers a token allocates are the buffers the next token
    ///     reuses; share one across generations to reuse across them too.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for an empty
    ///   prompt, a prompt longer than the cache can hold, or a cache that does
    ///   not cover the model.
    /// - Complexity: `ceil(prompt / prefillChunk)` forward passes before the
    ///   first token and one per token after it.
    public func stream(
        prompt: [Int],
        options: GenerationOptions,
        cache: any KeyValueCache,
        constraint: (any DecodingConstraint)? = nil,
        arena: ScratchArena = ScratchArena()
    ) throws(EngineError) -> TokenStream {
        guard !prompt.isEmpty else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        guard cache.shape.layerCount >= layerCount else {
            throw EngineError.shapeMismatch(
                expected: [layerCount], actual: [cache.shape.layerCount])
        }
        // Refused here rather than discovered part-way through the prompt, when
        // the cache is already half written and the caller has already waited.
        if cache.shape.eviction == .refuse, prompt.count > cache.shape.capacity {
            throw EngineError.cacheCapacityExceeded(
                requested: prompt.count, capacity: cache.shape.capacity)
        }
        return TokenStream(
            model: self, cache: cache, prompt: prompt, options: options,
            constraint: constraint, arena: arena)
    }
}
