import Synchronization

// How a generation is started and how it reports why it ended.
//
// Split from `TokenStream.swift`, which is about what a stream *is*, because
// that file's iterator now carries a batch of tokens a chained submission
// produced and the bookkeeping that keeps one `next()` yielding one of them.
// Neither of the two types here has anything to do with that.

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
