/// The fixed geometry of a key/value cache: what it holds, what it costs to
/// keep, and what it costs to read.
///
/// **Why the geometry is a type of its own.** Decode runs at 96-104% of the
/// memory roof, and the cache is the second of the two things a decode step
/// streams. For an 8B grouped-query model at 32K context the fp16 cache is
/// 4.29 GB against roughly 4.52 GB of 4-bit weights — so at that length the
/// cache very nearly doubles the bytes per token and, being on the memory roof,
/// very nearly halves the token rate. That makes its size a first-order input
/// to two decisions that happen before any of it is written: whether the
/// configuration fits at all, and what the dispatcher should believe a decode
/// step costs. Both need the arithmetic without the buffer, so the arithmetic
/// is separable.
///
/// **The footprint is a pure function of five numbers** — layers, key/value
/// heads, head width, capacity, and the packing — and of nothing else. Nothing
/// about what has been appended, nothing about the eviction policy, nothing
/// about the machine. That is what lets a caller ask "does 32K fit in what is
/// left of 13 GiB" and get an answer that is still true an hour into a
/// conversation.
///
/// **The packing is carried, not assumed.** fp16 is the baseline because it is
/// the precision the accelerator's region boundary accepts, and this engine has
/// no reason to store a cache more precisely than the unit that will consume it.
/// A quantised cache is a real technique and this type can already describe one;
/// no implementation here stores one, and ``InMemoryKeyValueCache`` says so
/// rather than quietly storing something else.
public struct KeyValueCacheShape: Sendable, Hashable {
    /// Transformer blocks the cache covers.
    public let layerCount: Int

    /// Key/value heads per block. Equal to the query head count for multi-head
    /// attention, one for multi-query, and typically an eighth of it for the
    /// grouped-query models this engine is aimed at — which is the whole reason
    /// a 32K cache is 4.29 GB and not 17.
    public let keyValueHeadCount: Int

    /// Width of one head.
    public let headDimension: Int

    /// Positions the cache is built to hold. Preallocated in full, so nothing
    /// reallocates part-way through a generation.
    public let capacity: Int

    /// How stored elements are packed. ``QuantisationScheme/none(_:)`` with
    /// ``TensorDataType/float16`` is the baseline.
    public let storage: QuantisationScheme

    /// What happens when a step would exceed ``capacity``.
    public let eviction: KeyValueCacheEviction

    /// Bytes the cache occupies, in full, for its whole life.
    ///
    /// `2 · layers · kvHeads · headDim · capacity` elements at the packing's
    /// size — two planes because keys and values are stored apart, which is what
    /// keeps each of the two reduction passes streaming contiguously.
    public let byteCount: Int

    /// Bytes one cached position costs across every layer, both planes.
    ///
    /// The per-token term of the roofline: a decode step reads this multiplied
    /// by the current length, on top of the weights it reads.
    public let bytesPerToken: Int

    /// - Parameter budgetBytes: the most the caller is willing to spend on this
    ///   cache. Required rather than defaulted, because the failure this exists
    ///   to prevent is discovering at generation time that a context length
    ///   wants 4.29 GB on a machine whose whole working set is 13.00 GiB and
    ///   already holds the weights.
    /// - Throws: ``EngineError/invalidShape(dimensions:)`` for a non-positive
    ///   extent, ``EngineError/misalignedTensor(elements:blockSize:)`` when the
    ///   packing's block does not divide a head's width — a position that
    ///   straddles a block cannot be written without decoding its neighbour —
    ///   or ``EngineError/allocationTooLarge(requested:limit:)`` when the
    ///   footprint exceeds `budgetBytes`.
    public init(
        layerCount: Int,
        keyValueHeadCount: Int,
        headDimension: Int,
        capacity: Int,
        storage: QuantisationScheme = .none(.float16),
        eviction: KeyValueCacheEviction = .refuse,
        budgetBytes: Int
    ) throws(EngineError) {
        let extents = [layerCount, keyValueHeadCount, headDimension, capacity]
        guard extents.allSatisfy({ $0 > 0 }) else {
            throw EngineError.invalidShape(dimensions: extents)
        }
        let block = Swift.max(storage.blockElementCount, 1)
        guard headDimension % block == 0 else {
            throw EngineError.misalignedTensor(elements: headDimension, blockSize: block)
        }
        // Both figures go through the packing rather than through a byte width,
        // so a quantised cache costs what its blocks cost including their
        // headers rather than what its nominal bit rate suggests.
        let perToken = try storage.byteCount(
            forElements: 2 * layerCount * keyValueHeadCount * headDimension)
        let total = perToken * capacity
        guard total <= budgetBytes else {
            throw EngineError.allocationTooLarge(requested: total, limit: budgetBytes)
        }
        self.layerCount = layerCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDimension = headDimension
        self.capacity = capacity
        self.storage = storage
        self.eviction = eviction
        self.byteCount = total
        self.bytesPerToken = perToken
    }

    /// The cache a model of this shape needs, at the given capacity.
    ///
    /// - Throws: whatever the designated initialiser throws — a non-positive
    ///   extent, a packing that cannot address one position, or a footprint over
    ///   the budget.
    public init(
        architecture: ArchitectureMetadata,
        capacity: Int,
        storage: QuantisationScheme = .none(.float16),
        eviction: KeyValueCacheEviction = .refuse,
        budgetBytes: Int
    ) throws(EngineError) {
        try self.init(
            layerCount: architecture.layerCount,
            keyValueHeadCount: architecture.keyValueHeadCount,
            headDimension: architecture.headDimension,
            capacity: capacity,
            storage: storage,
            eviction: eviction,
            budgetBytes: budgetBytes)
    }

    /// Stored elements, both planes, every layer, at full capacity.
    public var elementCount: Int {
        2 * layerCount * keyValueHeadCount * headDimension * capacity
    }

    /// Bytes one reduction streams: one head's keys, or one head's values, at
    /// `length` positions.
    ///
    /// - Complexity: O(1).
    public func planeByteCount(length: Int) -> Int {
        // The division is exact: a head's width is a whole number of blocks, so
        // one head of one plane at one position is a whole number of bytes.
        bytesPerToken / (2 * layerCount * keyValueHeadCount) * Swift.max(length, 0)
    }

    /// Bytes one block's attention reads at `length` positions — every key/value
    /// head, both planes.
    ///
    /// Counted once per *key/value* head, not once per query head. Grouped-query
    /// attention shares one plane across several query heads, so the bytes and
    /// the arithmetic scale differently, and conflating them overstates the read
    /// by the group factor at exactly the lengths where it dominates.
    ///
    /// - Complexity: O(1).
    public func bytesReadPerLayer(length: Int) -> Int {
        bytesPerToken / layerCount * Swift.max(length, 0)
    }

    /// Bytes a block's attention streams beyond the single plane that a
    /// reduction's own shape already accounts for.
    ///
    /// An attention reduction is *shaped* by one head's keys — `length` rows of
    /// `headDimension`, which is what fixes its arithmetic — so an
    /// ``OperationDescriptor`` describing it already counts one plane in its
    /// operand term. Everything else the block streams, the other key/value
    /// heads and all of the values, has no shape in that descriptor and belongs
    /// in ``OperationDescriptor/keyValueCacheByteCount``.
    ///
    /// The split is what keeps grouped-query attention priced correctly: FLOPs
    /// counted once per query head, bytes counted once per key/value head.
    ///
    /// - Complexity: O(1).
    public func bytesReadBesideOnePlane(length: Int) -> Int {
        bytesReadPerLayer(length: length) - planeByteCount(length: length)
    }

    /// Bytes a whole decode step reads from the cache at `length` positions.
    ///
    /// This is the term that adds to the weight bytes in the roofline. At 32K on
    /// an 8B grouped-query model it is 4.29 GB, which is the same order as the
    /// weights, which is why it cannot be left out of the cost model.
    ///
    /// - Complexity: O(1).
    public func bytesRead(length: Int) -> Int {
        bytesPerToken * Swift.max(length, 0)
    }
}

/// What a cache does when a step would take it past its capacity.
///
/// Stated rather than inferred. The two policies fail in opposite directions —
/// one refuses to continue, the other continues having silently forgotten the
/// beginning of the conversation — and which of those is correct is the
/// caller's decision, not the cache's.
public enum KeyValueCacheEviction: String, Sendable, Hashable, Codable, CaseIterable {
    /// Refuse the append. The right answer when the caller has bounded the
    /// prompt and would rather hear about it than lose the system message.
    case refuse

    /// Drop the oldest positions to make room, keeping the newest `capacity`.
    ///
    /// The right answer for an unbounded chat, which eventually exceeds any
    /// preallocation. What is lost is stated: the *oldest* positions, whole
    /// steps at a time, and ``KeyValueCache/evictedCount(ofLayer:)`` says how
    /// many, so a caller can still name the absolute positions it holds. The
    /// rotary embedding was applied before the position was cached, so eviction
    /// does not invalidate what remains.
    ///
    /// Deliberately without retained attention sinks. Keeping the first few
    /// positions alongside a sliding window measurably helps generation quality,
    /// but it splits every read into a third segment; it is a change to this
    /// enum and to one function, not to the protocol, so it can be added when
    /// there is a measurement to justify the cost.
    case slidingWindow
}

/// Which half of the cache a read wants.
///
/// The two planes are stored under different layouts because their reductions
/// contract over different axes, so an accessor that did not name the plane
/// could not describe what it returns.
public enum KeyValuePlane: String, Sendable, Hashable, Codable, CaseIterable {
    /// Keys, stored position-major within a head: `[position][element]`.
    /// The score reduction contracts over the head's elements, so those are the
    /// contiguous ones.
    case keys

    /// Values, stored element-major within a head: `[element][position]`.
    /// The weighted sum contracts over positions, so those are the contiguous
    /// ones. Storing values the same way as keys would put a transpose between
    /// the softmax and the output on every token.
    case values
}
