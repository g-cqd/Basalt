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
    /// Each refusing slot must hold the whole prompt. Rolling slots may consume longer prompts in fitting prefill chunks; heterogeneous rolling histories are not supported. Compiled chaining requires a cache accepted by that decoder, otherwise the ordinary host path runs.
    /// `arena` defaults to a fresh pool per call; pass a shared `ScratchArena` to pool buffers across generations too.
    public func stream(
        prompt: [Int],
        options: GenerationOptions,
        cache: any DecoderCache,
        constraint: (any DecodingConstraint)? = nil,
        arena: ScratchArena = ScratchArena()
    ) throws(EngineError) -> TokenStream {
        guard !prompt.isEmpty else {
            throw EngineError.shapeMismatch(expected: [1], actual: [0])
        }
        let slots = architecture.attentionLayerCount(upTo: layerCount)
        guard cache.layerCount >= slots else {
            throw EngineError.shapeMismatch(expected: [slots], actual: [cache.layerCount])
        }
        try cache.requireEmptyForGeneration()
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
            constraint: constraint, arena: arena)
    }
}
