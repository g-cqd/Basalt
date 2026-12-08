/// Sequence state with explicit geometry and retention per KV slot. Synchronisation is per call;
/// a forward/generation still requires exclusive ownership, and unrelated sequences require reset.
/// Retention policies do not implement a model's local attention mask.
public protocol DecoderCache: AnyObject, Sendable {
    var layerCount: Int { get }
    var storage: QuantisationScheme { get }
    var recurrentShape: RecurrentStateShape? { get }
    var recurrentState: RecurrentStateStore? { get }

    func layerShape(at layer: Int) throws(EngineError) -> KeyValueLayerShape
    func eviction(ofLayer layer: Int) throws(EngineError) -> KeyValueCacheEviction
    func length(ofLayer layer: Int) -> Int
    func evictedCount(ofLayer layer: Int) -> Int

    /// Token-major rows, with each plane's own heads * dimension width. Keys are already rotated.
    func append(keys: TensorView, values: TensorView, layer: Int, tokenCount: Int) throws(EngineError)
    /// Oldest-first: keys [position][element], values [element][position]; destination is fp32.
    func read(_ plane: KeyValuePlane, layer: Int, head: Int, into destination: inout MutableTensor) throws(EngineError)
    /// Keeps a resident count in one slot. Does not restore overwritten bytes or recurrent history.
    func truncate(toLength length: Int, layer: Int) throws(EngineError)
    /// Keeps one absolute sequence end across slots whose resident counts/evicted prefixes may differ.
    /// The default preflights every slot, but requires exclusive ownership across its constituent calls.
    func truncate(toPosition position: Int) throws(EngineError)
    /// False after a forward pass fails mid-flight (leaving earlier KV slots mutated relative to later ones).
    /// Call `reset()` before reusing the cache for inference; defaults to `true` for custom conformers.
    var isIntact: Bool { get }
    /// Marks the cache invalid after a mid-forward failure so subsequent inference calls fail closed until `reset()`.
    func invalidateAfterFailure()
    func reset()
}

extension DecoderCache {
    public var isIntact: Bool { true }
    public func invalidateAfterFailure() {}

    func requireIntact() throws(EngineError) {
        guard isIntact, recurrentState?.isIntact != false else { throw EngineError.cacheStateInvalid }
    }

    func requireEmptyForGeneration() throws(EngineError) {
        try requireIntact()
        let recurrent = recurrentState
        guard recurrent?.consumedTokenCount ?? 0 == 0 else { throw EngineError.cacheNotEmpty }
        guard layerCount >= 0 else { throw EngineError.invalidShape(dimensions: [layerCount]) }
        for layer in 0 ..< layerCount {
            guard length(ofLayer: layer) == 0, evictedCount(ofLayer: layer) == 0 else {
                throw EngineError.cacheNotEmpty
            }
        }
    }

    /// Checks that the cache holds exactly the first `count` positions of one sequence, where a stream may resume: each
    /// of the first `layers` attention slots that long with nothing evicted, and the recurrent state, if any, at
    /// `count`. Slots past `layers` belong to no layer the model appends to and are not read.
    public func requirePrefix(_ count: Int, layers: Int) throws(EngineError) {
        try requireIntact()
        // Read `statePosition` via `recurrentPositionForTruncation()` rather than `recurrentState`: touching the host
        // store on a Metal cache copies the device state back to host and forces a re-upload on the next step.
        if let consumed = recurrentPositionForTruncation(), consumed != count {
            throw EngineError.shapeMismatch(expected: [count], actual: [consumed])
        }
        for layer in 0 ..< Swift.min(layers, layerCount) {
            guard length(ofLayer: layer) == count, evictedCount(ofLayer: layer) == 0 else {
                throw EngineError.shapeMismatch(expected: [count], actual: [length(ofLayer: layer)])
            }
        }
    }

    /// Checks every requested slot before any earlier block or recurrence can mutate.
    func requireCapacity(for tokenCount: Int, layerCount: Int) throws(EngineError) {
        guard tokenCount >= 0, layerCount >= 0, layerCount <= self.layerCount else {
            throw EngineError.invalidShape(dimensions: [tokenCount, layerCount, self.layerCount])
        }
        for layer in 0 ..< layerCount {
            let capacity = try layerShape(at: layer).capacity
            guard tokenCount <= capacity else {
                throw EngineError.cacheCapacityExceeded(requested: tokenCount, capacity: capacity)
            }
            let resident = length(ofLayer: layer)
            guard resident >= 0, resident <= capacity else {
                throw EngineError.shapeMismatch(expected: [capacity], actual: [resident])
            }
            guard try eviction(ofLayer: layer) == .refuse else { continue }
            let (requested, overflow) = resident.addingReportingOverflow(tokenCount)
            guard !overflow else { throw EngineError.invalidShape(dimensions: [resident, tokenCount]) }
            guard requested <= capacity else {
                throw EngineError.cacheCapacityExceeded(requested: requested, capacity: capacity)
            }
        }
    }

    public func truncate(toPosition position: Int) throws(EngineError) {
        try truncate(toPosition: position, layerCount: layerCount)
    }

    /// Trims only a consumer's active slot prefix. Surplus allocated slots are not sequence history.
    /// Requires exclusive ownership across the preflight and per-slot commits, like the public default.
    func truncate(toPosition position: Int, layerCount count: Int) throws(EngineError) {
        guard layerCount >= 0 else { throw EngineError.invalidShape(dimensions: [layerCount]) }
        guard count >= 0, count <= layerCount else {
            throw EngineError.invalidShape(dimensions: [count, layerCount])
        }
        let residents = (0 ..< count).map { length(ofLayer: $0) }
        let evicted = (0 ..< count).map { evictedCount(ofLayer: $0) }
        let keeping = try KeyValueCacheTruncation.validatePosition(
            position, residents: residents, evicted: evicted,
            recurrentPosition: recurrentPositionForTruncation())
        for layer in residents.indices where keeping[layer] != residents[layer] {
            try truncate(toLength: keeping[layer], layer: layer)
        }
    }

    func recurrentPositionForTruncation() -> Int? {
        if recurrentShape != nil, let rewinding = self as? any RecurrentStateRewinding {
            return rewinding.statePosition
        }
        return recurrentState?.consumedTokenCount
    }
}
