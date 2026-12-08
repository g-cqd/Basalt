import Synchronization

/// Why a generation ended, readable once it has — a reference type (not a value) so the stream holder and the iterator holder observe the same answer; `Mutex` not an actor because reading it is a load, and an actor hop would be the most expensive thing in the loop.
public final class GenerationOutcome: Sendable {
    private let state = Mutex<FinishReason?>(nil)

    init() {}

    /// `nil` while the generation is still running.
    public var reason: FinishReason? { state.withLock { $0 } }

    /// First reason wins — a stream cancelled after it already finished still reports why it finished.
    func record(_ reason: FinishReason) {
        state.withLock { if $0 == nil { $0 = reason } }
    }
}

extension LanguageModel {
    /// Starts a new sequence, delivered as tokens arrive. `cache` must be empty and exclusively used by this generation; call `reset()` before reusing it. A non-empty cache throws `EngineError.cacheNotEmpty` without resetting the caller's context.
    /// `resumingAt` continues a sequence instead: the cache already holds exactly `prompt[..<resumingAt]` (every attention slot that long, none evicted, the recurrent state at that position), and only the rest is prefilled, so a reused prefix decodes through the same chained path as a fresh prompt. `checkpointAt` ends a prefill chunk at that prompt position and saves the cache's prefix checkpoint there (`RecurrentStateRewinding.savePrefixCheckpoint()`, recurrent caches only): what a later request sharing that prefix restores.
    /// Each refusing slot must hold the whole prompt. Rolling slots may consume longer prompts in fitting prefill chunks; heterogeneous rolling histories are not supported. Compiled chaining requires a cache accepted by that decoder, otherwise the ordinary host path runs.
    /// `arena` defaults to a fresh pool per call; pass a shared `ScratchArena` to pool buffers across generations too.
    public func stream(
        prompt: [Int],
        options: GenerationOptions,
        cache: any DecoderCache,
        constraint: (any DecodingConstraint)? = nil,
        arena: ScratchArena = ScratchArena(),
        resumingAt: Int = 0,
        checkpointAt: Int? = nil
    ) throws(EngineError) -> TokenStream {
        guard !prompt.isEmpty else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        guard resumingAt >= 0, resumingAt < prompt.count else {
            throw EngineError.shapeMismatch(expected: [prompt.count - 1], actual: [resumingAt])
        }
        let slots = cacheRequirements.attention.count
        guard cache.layerCount >= slots else {
            throw EngineError.shapeMismatch(expected: [slots], actual: [cache.layerCount])
        }
        let start = StreamStart(
            resumingAt: resumingAt, checkpointAt: checkpointAt.flatMap { $0 > resumingAt ? $0 : nil },
            promptCount: prompt.count)
        try start.validate(cache, layers: architecture.attentionLayerCount(upTo: layerCount))
        try cacheRequirements.validate(cache, tokenCount: 0)
        // Refusing slots must fit the entire prompt, even when prefill is chunked. Rolling slots
        // can consume a longer prompt in chunks; a forward still validates each actual chunk.
        for layer in 0 ..< slots where try cache.eviction(ofLayer: layer) == .refuse {
            let capacity = try cache.layerShape(at: layer).capacity
            guard prompt.count <= capacity else {
                throw EngineError.cacheCapacityExceeded(requested: prompt.count, capacity: capacity)
            }
        }
        return TokenStream(
            model: self, cache: cache, prompt: prompt, options: options,
            constraint: constraint, arena: arena, start: start)
    }
}

/// Where a stream begins in its prompt, and where it saves a checkpoint on the way.
struct StreamStart: Sendable {
    /// Prompt positions the cache already holds.
    var resumingAt = 0
    /// The prompt position after which the cache's checkpoint is saved; `nil` for none.
    var checkpointAt: Int?
    var promptCount = 0

    /// The end of the next prefill chunk: `chunk` tokens on, cut short at the checkpoint position.
    func chunkEnd(from covered: Int, chunk: Int, count: Int) -> Int {
        let end = Swift.min(covered + Swift.max(1, chunk), count)
        if let mark = checkpointAt, covered < mark, mark < end { return mark }
        return end
    }

    func saveCheckpoint(of cache: any DecoderCache) throws(EngineError) {
        guard cache.recurrentShape != nil, let rewinding = cache as? any RecurrentStateRewinding else { return }
        try rewinding.savePrefixCheckpoint()
    }

    func validate(_ cache: any DecoderCache, layers: Int) throws(EngineError) {
        if resumingAt == 0 {
            try cache.requireEmptyForGeneration()
        } else {
            try cache.requirePrefix(resumingAt, layers: layers)
        }
    }
}
