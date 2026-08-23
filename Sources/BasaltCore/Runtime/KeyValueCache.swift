/// Where a decoder keeps the keys and values it has already computed.
///
/// **Why this is a protocol.** The measurements say the cache's *residency*, not
/// its contents, decides what the machine can do with it. The fastest unit here
/// reached 9534 GFLOP/s when the computation was handed to it as one compiled
/// region with its operands resident, against 5115 through a general API that
/// streams them in — and ``ComputeGraph`` already lists the cache among the
/// values a region takes. A cache that lives in host memory and a cache that
/// lives on the far side of that boundary are the same abstraction and
/// completely different objects, so the runtime is written against the
/// abstraction and ``InMemoryKeyValueCache`` is only the first implementation.
///
/// **Why it is class-bound.** A cache has identity. It is one preallocated
/// buffer shared by every layer of a step, and it is measured in gigabytes: a
/// value type would copy on write the moment a second reference existed, which
/// is precisely the unbounded reallocation the whole design is meant to make
/// impossible.
///
/// ### Concurrency
/// `Sendable`. A cache belongs to one sequence, but a backend may drive it from
/// a thread of its own choosing, so an implementation synchronises internally.
/// The granularity that matters is per call, not per element — one lock
/// acquisition against a read that streams megabytes is not measurable.
public protocol KeyValueCache: AnyObject, Sendable {
    /// The geometry, fixed for the cache's life.
    var shape: KeyValueCacheShape { get }

    /// Positions currently resident for `layer`, which is what an attention
    /// reduction runs over.
    ///
    /// Per layer rather than per cache, because during a forward pass the
    /// layers genuinely disagree: the blocks already run hold one more position
    /// than the blocks still to run. That is an ordinary intermediate state, not
    /// an illegal one, and a single length would have to lie about it.
    ///
    /// - Returns: 0 for a layer this cache does not have.
    func length(ofLayer layer: Int) -> Int

    /// Positions dropped from `layer` by the eviction policy.
    ///
    /// The number that lets a caller name what it still holds: with `e` evicted
    /// and `n` resident, the cache holds absolute positions `e ..< e + n`.
    /// Always 0 under ``KeyValueCacheEviction/refuse``.
    func evictedCount(ofLayer layer: Int) -> Int

    /// Appends one step's keys and values to `layer`.
    ///
    /// - Parameters:
    ///   - keys: `tokenCount` rows of `keyValueHeadCount * headDimension`,
    ///     innermost element first — exactly what the key projection produces,
    ///     after the rotary embedding has been applied to it. Rotating before
    ///     caching is what makes eviction safe: a cached key already carries its
    ///     absolute position.
    ///   - values: the same shape, from the value projection.
    ///   - tokenCount: positions in this step. 1 for decode, the prompt length
    ///     for prefill.
    /// - Throws: ``EngineError/cacheCapacityExceeded(requested:capacity:)`` when
    ///   the step will not fit and the policy forbids evicting,
    ///   ``EngineError/shapeMismatch(expected:actual:)`` when an operand is not
    ///   the shape above, or ``EngineError/unsupportedQuantisation(_:)`` for an
    ///   element type this cache cannot convert from.
    /// - Complexity: O(*tokenCount* · *kvHeads* · *headDim*). Nothing is
    ///   allocated and nothing is moved: the storage was reserved at
    ///   construction.
    func append(
        keys: TensorView, values: TensorView, layer: Int, tokenCount: Int
    ) throws(EngineError)

    /// Reads one head's plane for `layer` into `destination`, oldest position
    /// first.
    ///
    /// Writes exactly `length(ofLayer:) * headDimension` elements and leaves the
    /// rest of `destination` alone, so one scratch tensor sized for the capacity
    /// serves every read of a generation without reallocating.
    ///
    /// The written layout is the plane's own, as documented on ``KeyValuePlane``:
    /// keys arrive as `length` rows of `headDimension`, values as `headDimension`
    /// rows of `length`. Both are then in the orientation
    /// ``MatrixMultiplyRequest`` documents for the whole engine, so neither
    /// reduction needs a transpose.
    ///
    /// - Parameter destination: `.float32` storage of at least
    ///   `length(ofLayer:) * headDimension` elements.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a
    ///   destination too small or an index outside the cache.
    /// - Complexity: O(*length* · *headDim*).
    func read(
        _ plane: KeyValuePlane, layer: Int, head: Int, into destination: inout MutableTensor
    ) throws(EngineError)

    /// Drops the newest positions of `layer`, keeping the oldest `length` of
    /// the ones currently resident.
    ///
    /// **Why the protocol needs this.** Speculation writes positions it may not
    /// keep. A draft model proposes *k* tokens, the target verifies all *k* in
    /// one pass — which means all *k* were appended to both caches before either
    /// model knew how many were correct — and a rejection at position *j* has to
    /// leave both caches holding exactly *j*. Without truncation the only way
    /// back is ``reset()`` and a re-prefill of the whole conversation, which
    /// costs more than speculation saves and makes the technique pointless.
    ///
    /// **The unit is resident positions, not absolute ones.** `length` is
    /// compared against ``length(ofLayer:)`` and nothing else. Under
    /// ``KeyValueCacheEviction/refuse`` the two numberings coincide because
    /// nothing was ever dropped; under ``KeyValueCacheEviction/slidingWindow``
    /// they do not, and the absolute position this keeps up to is
    /// `evictedCount(ofLayer:) + length`. Truncation removes from the *newest*
    /// end and eviction from the oldest, so they compose: the documented
    /// invariant that the cache holds absolute positions `e ..< e + n` survives
    /// both.
    ///
    /// Truncation never un-evicts. ``evictedCount(ofLayer:)`` is unchanged by
    /// this call, because the bytes behind an evicted position have already
    /// been overwritten by a newer one and no bookkeeping can bring them back.
    ///
    /// - Parameter length: positions to keep, `0 ... length(ofLayer:)`.
    ///   Truncating to the current length is a no-op; truncating to zero empties
    ///   the layer.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a `length`
    ///   that is negative or greater than what is resident — refused rather than
    ///   clamped, because a caller asking to keep more than exists has lost
    ///   track of its own accepted prefix, and silently keeping what happens to
    ///   be there would hand it positions from a rejected draft.
    /// - Complexity: O(1). Nothing is deallocated, nothing is moved, and nothing
    ///   is zeroed: the bytes past the new length simply stop being reachable
    ///   through ``read(_:layer:head:into:)``, exactly as they are after
    ///   ``reset()``.
    func truncate(toLength length: Int, layer: Int) throws(EngineError)

    /// Forgets everything, keeping the memory.
    ///
    /// A new conversation must not cost a reallocation of gigabytes, so this
    /// resets the bookkeeping and leaves the buffer alone. Stale bytes stay
    /// behind the length and are unreachable through ``read(_:layer:head:into:)``.
    func reset()
}

extension KeyValueCache {
    /// Drops the newest positions of *every* layer, keeping the oldest `length`.
    ///
    /// The form a speculative rollback actually wants: a rejected draft is
    /// rejected for the whole model, not for one block, and a cache left with
    /// layers of different lengths would attend over a different number of
    /// positions in each — which produces fluent output that is wrong, the
    /// failure mode nothing downstream can detect.
    ///
    /// **Every layer is checked before any layer is changed**, so a `length`
    /// that is too long for one of them leaves all of them alone. That check is
    /// not a transaction: this type synchronises per call, so the guarantee
    /// holds for the one sequence a cache belongs to and not against a second
    /// writer appending concurrently. The protocol already says a cache belongs
    /// to one sequence, and speculation is that sequence stepping twice.
    ///
    /// **This form assumes every layer of the cache is in use.** A cache
    /// allocated for a whole checkpoint but driven by a model that runs only
    /// some of its blocks — which is exactly how a draft model is built from a
    /// prefix — has permanently empty layers past that depth, and this refuses
    /// rather than skipping them, because it cannot tell an empty layer that is
    /// empty on purpose from one that a caller forgot to fill. Drive such a
    /// cache with ``truncate(toLength:layer:)`` over the range actually
    /// written.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` naming the
    ///   shortest layer against the requested length.
    /// - Complexity: O(*layers*).
    public func truncate(toLength length: Int) throws(EngineError) {
        for layer in 0..<shape.layerCount {
            let resident = self.length(ofLayer: layer)
            guard length >= 0, length <= resident else {
                throw EngineError.shapeMismatch(expected: [resident], actual: [length])
            }
        }
        for layer in 0..<shape.layerCount {
            try truncate(toLength: length, layer: layer)
        }
    }

    /// Bytes this cache streams for one more token, at its current length.
    ///
    /// The term the dispatcher's roofline needs. It is not a property of the
    /// cache's size but of how full it is: the same cache costs nothing on the
    /// first token and 4.29 GB on the thirty-two-thousandth, and since decode
    /// sits at 96-104% of the memory roof that difference *is* the difference in
    /// token rate. A runtime that cannot state this number cannot predict its
    /// own speed at the context lengths where the prediction matters.
    ///
    /// - Complexity: O(1).
    public var bytesReadPerToken: Int {
        shape.bytesRead(length: length(ofLayer: 0))
    }
}
