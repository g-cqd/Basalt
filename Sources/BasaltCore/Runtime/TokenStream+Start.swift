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
    /// `arena` defaults to a fresh pool per call; pass a shared `ScratchArena` to pool buffers across generations too.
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
        let slots = architecture.attentionLayerCount(upTo: layerCount)
        guard cache.shape.layerCount >= slots else {
            throw EngineError.shapeMismatch(
                expected: [slots], actual: [cache.shape.layerCount])
        }
        try cache.requireEmptyForGeneration()
        if cache.shape.eviction == .refuse, prompt.count > cache.shape.capacity {
            throw EngineError.cacheCapacityExceeded(
                requested: prompt.count, capacity: cache.shape.capacity)
        }
        return TokenStream(
            model: self, cache: cache, prompt: prompt, options: options,
            constraint: constraint, arena: arena)
    }
}
