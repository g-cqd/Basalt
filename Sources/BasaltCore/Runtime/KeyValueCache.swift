/// Where a decoder keeps computed keys/values: class-bound since it's one preallocated multi-gigabyte buffer (a value type would copy-on-write on a second reference), and `Sendable` since a backend may drive it from any thread and must synchronise internally per call.
public protocol KeyValueCache: AnyObject, Sendable {
    var shape: KeyValueCacheShape { get }

    /// Positions currently resident for `layer` (0 if absent). Per layer, not per cache: layers legitimately disagree mid-forward-pass since already-run blocks hold one more position than blocks still to run.
    func length(ofLayer layer: Int) -> Int

    /// Positions dropped from `layer` by eviction; with `e` evicted and `n` resident the cache holds absolute positions `e..<e+n`. Always 0 under `.refuse`.
    func evictedCount(ofLayer layer: Int) -> Int

    /// Appends one step's keys/values to `layer`. `keys`/`values` are `tokenCount` rows of `keyValueHeadCount * headDimension`, already rotary-embedded — caching post-rotation is what makes eviction safe, since a cached key then carries its own absolute position.
    func append(
        keys: TensorView, values: TensorView, layer: Int, tokenCount: Int
    ) throws(EngineError)

    /// Reads one head's plane for `layer` into `destination`, oldest-first; writes exactly `length(ofLayer:) * headDimension` elements and leaves the rest alone. Keys land as `length` rows of `headDimension`, values as `headDimension` rows of `length`, matching the orientation the whole engine's matmuls expect (no transpose needed).
    func read(
        _ plane: KeyValuePlane, layer: Int, head: Int, into destination: inout MutableTensor
    ) throws(EngineError)

    /// Drops the newest positions of `layer`, keeping the oldest `length` currently resident. `length` is relative to `length(ofLayer:)`, not an absolute position; never un-evicts, since bytes behind an evicted position are already overwritten. A hybrid trim must end at the current absolute recurrent position: restore recurrence first. A true no-op is always permitted.
    func truncate(toLength length: Int, layer: Int) throws(EngineError)

    /// What the linear-attention blocks of a hybrid model carry between tokens; `nil` for a cache whose model has
    /// none. It lives here because the cache is the one object a generation already threads through every block.
    var recurrentState: RecurrentStateStore? { get }

    /// Forgets everything but keeps the buffer allocated; stale bytes behind the new length stay unreachable through `read`.
    func reset()
}

extension KeyValueCache {
    /// Generation entry points start a new sequence; resident, evicted and recurrent history must all be absent.
    func requireEmptyForGeneration() throws(EngineError) {
        let recurrent = recurrentState
        guard recurrent?.isIntact != false else { throw EngineError.cacheStateInvalid }
        guard recurrent?.consumedTokenCount ?? 0 == 0 else {
            throw EngineError.cacheNotEmpty
        }
        for layer in 0 ..< shape.layerCount {
            guard length(ofLayer: layer) == 0, evictedCount(ofLayer: layer) == 0 else {
                throw EngineError.cacheNotEmpty
            }
        }
    }

    /// Checks the whole forward before any earlier block can mutate. A sliding window can forget old positions,
    /// but cannot fit a single chunk larger than itself.
    func requireCapacity(for tokenCount: Int, layerCount: Int) throws(EngineError) {
        guard layerCount > 0 else { return }
        guard tokenCount <= shape.capacity else {
            throw EngineError.cacheCapacityExceeded(requested: tokenCount, capacity: shape.capacity)
        }
        guard shape.eviction == .refuse else { return }
        for layer in 0 ..< layerCount {
            let resident = length(ofLayer: layer)
            guard resident >= 0, resident <= shape.capacity else {
                throw EngineError.shapeMismatch(expected: [shape.capacity], actual: [resident])
            }
            let (requested, overflow) = resident.addingReportingOverflow(tokenCount)
            guard !overflow else {
                throw EngineError.invalidShape(dimensions: [resident, tokenCount])
            }
            guard requested <= shape.capacity else {
                throw EngineError.cacheCapacityExceeded(requested: requested, capacity: shape.capacity)
            }
        }
    }

    /// Drops the newest positions of every layer, keeping the oldest `length` — all-or-nothing (every layer checked before any layer changes), since layers left at different lengths would attend over different position counts.
    public func truncate(toLength length: Int) throws(EngineError) {
        let residents = (0 ..< shape.layerCount).map { self.length(ofLayer: $0) }
        for resident in residents {
            try KeyValueCacheTruncation.validate(
                keeping: length, resident: resident, evicted: 0, recurrentPosition: nil)
        }
        // Avoid even handing out mutable recurrent state for a no-op: device caches retain their batch snapshot.
        guard residents.contains(where: { $0 != length }) else { return }
        let position: Int?
        if shape.recurrent != nil, let rewinding = self as? any RecurrentStateRewinding {
            position = rewinding.statePosition
        } else {
            position = recurrentState?.consumedTokenCount
        }
        for layer in residents.indices {
            try KeyValueCacheTruncation.validate(
                keeping: length, resident: residents[layer],
                evicted: evictedCount(ofLayer: layer), recurrentPosition: position)
        }
        for layer in residents.indices {
            try truncate(toLength: length, layer: layer)
        }
    }

    /// Bytes this cache streams for one more token, at its current length (not the cache's total size).
    public var bytesReadPerToken: Int {
        shape.bytesRead(length: length(ofLayer: 0))
    }
}
