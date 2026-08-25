import BasaltCore
import Foundation
import Metal
import Synchronization

/// A key/value cache that lives in device memory, so a compiled region can
/// attend over it without it crossing the boundary.
///
/// **Why residency is the whole point.** ``KeyValueCache``'s own documentation
/// anticipates this: a compiled backend "takes the whole region… with the cache
/// among the values it holds resident rather than streams". The measurement that
/// makes it necessary is that a decode step's attention was 81.5% of the step
/// while the cache lived on the host — every token read every plane back into a
/// host tensor, scored it there, and the *reads alone* cost 2.4x the GPU's
/// matrix multiplies. A cache the kernel can address directly removes both the
/// copy and the round trip that framed it.
///
/// **The layout differs from ``InMemoryKeyValueCache`` on purpose, in exactly one
/// place.** Both store keys position-major, `[layer][head][position][element]`.
/// The host cache stores *values* element-major, because its weighted sum
/// contracts over positions and wants them contiguous. This one stores values
/// position-major too, because the GPU distributes that contraction the other way
/// round: a simdgroup owns one position and its 32 lanes own the elements, so
/// element-major values would put every lane of a warp-wide read `capacity`
/// elements from its neighbour. The public contract is unchanged —
/// ``read(_:layer:head:into:)`` still hands values back element-major — and the
/// transpose is paid there, on the path that only prefill and the oracle use.
///
/// ### Concurrency
/// One `Mutex` over the bookkeeping, and the two buffers held in a struct that
/// is `@unchecked Sendable` for the same audited reason ``WeightBufferCache``'s
/// is: the allocations never change after construction, only their contents, and
/// the contents are written either under this lock or by one command buffer at a
/// time.
public final class MetalKeyValueCache: KeyValueCache {
    public let shape: KeyValueCacheShape

    /// The two device planes, allocated once and never replaced.
    struct Planes: @unchecked Sendable {
        let keys: any MTLBuffer
        let values: any MTLBuffer
    }

    let planes: Planes

    /// fp16 or fp32; the packing the shape declared.
    let elementType: TensorDataType

    /// Ring bookkeeping, identical in meaning to ``InMemoryKeyValueCache``'s.
    private struct Bookkeeping {
        var nextSlot: [Int]
        var length: [Int]
        var evicted: [Int]
    }

    private let state: Mutex<Bookkeeping>

    /// Allocates the whole cache on `backend`'s device.
    ///
    /// - Throws: ``EngineError/unsupportedQuantisation(_:)`` for any packing but
    ///   fp16 and fp32 — an int8 cache is a real technique and its group
    ///   arithmetic is a different kernel, so it is refused by name rather than
    ///   silently stored as something else — or
    ///   ``EngineError/allocationTooLarge(requested:limit:)`` when a plane
    ///   exceeds what the device allocates in one piece.
    /// - Complexity: O(1); the allocation is zero-filled by the driver and never
    ///   grows.
    public init(shape: KeyValueCacheShape, on backend: MetalBackend) throws(EngineError) {
        let element: TensorDataType
        switch shape.storage {
        case .none(let type) where type == .float16 || type == .float32: element = type
        default:
            throw EngineError.unsupportedQuantisation(
                "a device-resident cache stores f16 or f32, not \(shape.storage)")
        }
        let elements = shape.layerCount * shape.keyValueHeadCount * shape.headDimension
            * shape.capacity
        let planeBytes = element.byteCount(forElements: elements + Self.slack(of: shape))
        let limit = backend.capabilities.maxAllocationBytes
        guard planeBytes <= limit else {
            throw EngineError.allocationTooLarge(requested: planeBytes, limit: limit)
        }
        guard let keys = backend.context.emptyBuffer(byteCount: planeBytes),
            let values = backend.context.emptyBuffer(byteCount: planeBytes)
        else {
            throw EngineError.allocationTooLarge(requested: planeBytes, limit: limit)
        }
        // **Zeroed, and not because a caller could read an unwritten slot.**
        // `Flash.metal` multiplies the value plane by a weight that is exactly
        // zero at every masked position, and zero times a NaN is a NaN — so what
        // a never-written slot happens to contain is the difference between an
        // attention output and a poisoned one. Metal does not document
        // `makeBuffer(length:)` as zero-filled, so it is done here, once, rather
        // than relied upon.
        unsafe memset(keys.contents(), 0, planeBytes)
        unsafe memset(values.contents(), 0, planeBytes)
        self.shape = shape
        self.elementType = element
        self.planes = Planes(keys: keys, values: values)
        let zeroes = [Int](repeating: 0, count: shape.layerCount)
        self.state = Mutex(Bookkeeping(nextSlot: zeroes, length: zeroes, evicted: zeroes))
    }

    /// Elements allocated past the last plane, so a fragment load may overrun.
    ///
    /// **`Flash.metal` reads a whole block of ``FlashAttentionLayout/keysPerBlock``
    /// positions whatever `count` says, and that is the number this has to be
    /// sized for.** The kernel clamps `count` at the ring's seam and at the
    /// causal bound, but `count` only reaches the *mask*: both fragment loops
    /// run all four `simdgroup_matrix` fragments unconditionally, because a
    /// runtime bound would spill the fragment arrays out of registers and undo
    /// the point of the specialisation. So a block starting at `slot` reads
    /// positions `slot ..< slot + keysPerBlock` regardless, and a block at the
    /// last slot of the ring reads `keysPerBlock - 1` positions past it.
    ///
    /// Inside the buffer that lands in the next head's plane, which is harmless
    /// — the score is masked and the weight is exactly zero. At the very last
    /// plane it would land outside the allocation, so the allocation is made
    /// longer instead of the kernel being made to check: a bounds test on every
    /// fragment load would cost more than these bytes across the whole model.
    ///
    /// **It was sized at seven positions and that was too few by twenty-three.**
    /// Seven is what a block that ends mid-*fragment* overruns; the loops run
    /// four fragments, not one. The shortfall only reads out of bounds when a
    /// block starts within `keysPerBlock` of the ring's end, which needs a
    /// wrapped ring — so it was invisible to every fixture that never evicted,
    /// and where it did fire it read whatever the allocator had left in the rest
    /// of the page. A zero page produces the right answer and a recycled one
    /// produces a NaN, which is a test that fails only sometimes.
    ///
    /// Derived rather than written down: the furthest element a block addresses
    /// is `(keysPerBlock - 1) · headDimension + width - 1` from its own base,
    /// the base of the last slot sits `headDimension` elements before the end of
    /// the addressed region, and the difference is what has to be there.
    ///
    /// - Complexity: O(1).
    static func slack(of shape: KeyValueCacheShape) -> Int {
        let width = (shape.headDimension + 7) & ~7
        return (FlashAttentionLayout.keysPerBlock - 2) * shape.headDimension + width
    }

    /// Bytes actually held, so "nothing reallocated" is assertable rather than
    /// asserted.
    public var residentByteCount: Int { planes.keys.length + planes.values.length }

    public func length(ofLayer layer: Int) -> Int {
        guard layer >= 0, layer < shape.layerCount else { return 0 }
        return state.withLock { $0.length[layer] }
    }

    public func evictedCount(ofLayer layer: Int) -> Int {
        guard layer >= 0, layer < shape.layerCount else { return 0 }
        return state.withLock { $0.evicted[layer] }
    }

    /// The ring slot the next position of `layer` will be written into.
    ///
    /// Internal because it is ring bookkeeping rather than cache state a caller
    /// can act on: with `e` evicted and `n` resident the cache holds absolute
    /// positions `e ..< e + n`, and where those bytes physically sit is this
    /// type's business.
    ///
    /// - Complexity: O(1).
    func nextSlot(ofLayer layer: Int) -> Int {
        guard layer >= 0, layer < shape.layerCount else { return 0 }
        return state.withLock { $0.nextSlot[layer] }
    }

    public func reset() {
        state.withLock { book in
            for layer in 0..<shape.layerCount {
                book.nextSlot[layer] = 0
                book.length[layer] = 0
                book.evicted[layer] = 0
            }
        }
    }

    public func truncate(toLength length: Int, layer: Int) throws(EngineError) {
        try validate(layer: layer, head: 0)
        let failure: EngineError? = state.withLock { book in
            let resident = book.length[layer]
            guard length >= 0, length <= resident else {
                return EngineError.shapeMismatch(expected: [resident], actual: [length])
            }
            let dropped = resident - length
            book.nextSlot[layer] = (book.nextSlot[layer] + shape.capacity - dropped)
                % shape.capacity
            book.length[layer] = length
            return nil
        }
        if let failure { throw failure }
    }

    // MARK: - The device path

    /// Where one step's positions go, and what the reduction after it sees.
    ///
    /// Computed without mutating, because a compiled region encodes every layer
    /// before any of them runs and each one's attention needs the length it will
    /// have *after* its own append. The bookkeeping only moves once the command
    /// buffer has completed; see ``commit(layer:tokenCount:)``.
    struct AppendPlan: Sendable {
        /// Ring slot this step's first position is written into.
        let slot: Int
        /// Ring slot of the oldest position resident after the append.
        let start: Int
        /// Positions resident after the append.
        let length: Int
    }

    /// - Parameter prior: positions this submission has already *planned* into
    ///   the ring but not yet committed, which is what a chained decode has: N
    ///   steps are encoded before any of them runs, so step *k*'s append lands
    ///   `k` positions past where the bookkeeping still says the ring is.
    /// - Throws: ``EngineError/cacheCapacityExceeded(requested:capacity:)`` when
    ///   the step will not fit and the policy forbids evicting.
    /// - Complexity: O(1).
    func plan(layer: Int, tokenCount: Int, after prior: Int = 0) throws(EngineError) -> AppendPlan {
        try validate(layer: layer, head: 0)
        guard tokenCount > 0, tokenCount <= shape.capacity, prior >= 0 else {
            throw EngineError.cacheCapacityExceeded(
                requested: tokenCount + Swift.max(prior, 0), capacity: shape.capacity)
        }
        let outcome: Result<AppendPlan, EngineError> = state.withLock { book in
            let written = book.length[layer] + prior
            if shape.eviction == .refuse, written + tokenCount > shape.capacity {
                return .failure(
                    .cacheCapacityExceeded(
                        requested: written + tokenCount, capacity: shape.capacity))
            }
            let resident = Swift.min(written, shape.capacity)
            let slot = (book.nextSlot[layer] + prior) % shape.capacity
            let after = (slot + tokenCount) % shape.capacity
            let length = Swift.min(resident + tokenCount, shape.capacity)
            return .success(
                AppendPlan(
                    slot: slot, start: (after + shape.capacity - length) % shape.capacity,
                    length: length))
        }
        return try outcome.get()
    }

    /// Moves the bookkeeping forward, after the submission that wrote the bytes
    /// has completed.
    ///
    /// - Complexity: O(1).
    func commit(layer: Int, tokenCount: Int) {
        state.withLock { book in
            let total = book.length[layer] + tokenCount
            book.nextSlot[layer] = (book.nextSlot[layer] + tokenCount) % shape.capacity
            book.length[layer] = Swift.min(total, shape.capacity)
            book.evicted[layer] += Swift.max(total - shape.capacity, 0)
        }
    }

    // MARK: - Bounds

    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` naming the
    ///   cache's extents against the ones asked for. Refused rather than
    ///   clamped: a layer index off by one would read another block's keys and
    ///   produce plausible output.
    func validate(layer: Int, head: Int) throws(EngineError) {
        guard layer >= 0, layer < shape.layerCount,
            head >= 0, head < shape.keyValueHeadCount
        else {
            throw EngineError.shapeMismatch(
                expected: [shape.layerCount, shape.keyValueHeadCount], actual: [layer, head])
        }
    }

    /// Element offset of `(layer, head, slot, 0)` in either plane.
    ///
    /// - Complexity: O(1).
    func offset(layer: Int, head: Int, slot: Int) -> Int {
        ((layer * shape.keyValueHeadCount + head) * shape.capacity + slot) * shape.headDimension
    }
}
