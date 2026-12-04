/// Fixed cache geometry: a pure function of layer/head/capacity/packing counts alone — independent of what's been appended or evicted — so cost can be computed before anything is allocated.
public struct KeyValueCacheShape: Sendable, Hashable {
    public let layerCount: Int

    public let keyValueHeadCount: Int

    public let headDimension: Int

    /// Preallocated in full so nothing reallocates mid-generation.
    public let capacity: Int

    public let storage: QuantisationScheme

    public let eviction: KeyValueCacheEviction

    /// Bytes the cache occupies for its whole life: `2 · layers · kvHeads · headDim · capacity` at the packing's size — separate key/value planes so each reduction streams contiguously.
    public let byteCount: Int

    public let bytesPerToken: Int

    /// What the linear-attention blocks carry beside the keys and values; `nil` for a model without any.
    public let recurrent: RecurrentStateShape?

    /// Throws `.misalignedTensor` when the packing's block doesn't divide the head width — a straddling position couldn't be written without decoding its neighbour.
    public init(
        layerCount: Int,
        keyValueHeadCount: Int,
        headDimension: Int,
        capacity: Int,
        storage: QuantisationScheme = .none(.float16),
        eviction: KeyValueCacheEviction = .refuse,
        recurrent: RecurrentStateShape? = nil,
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
        // Both figures go through the packing rather than a byte width, so a quantised cache costs what its blocks cost (headers included), not its nominal bit rate.
        let elements = try CacheSizeArithmetic.product([2, layerCount, keyValueHeadCount, headDimension])
        // The public logical count must fit even if a sub-byte packing's stored bytes would fit.
        _ = try CacheSizeArithmetic.product([elements, capacity])
        let perToken = try storage.byteCount(forElements: elements)
        let total = try CacheSizeArithmetic.product([perToken, capacity])
        let allocated = try CacheSizeArithmetic.sum(total, CacheSizeArithmetic.recurrentBytes(recurrent))
        try CacheSizeArithmetic.requireBudget(allocated, limit: budgetBytes)
        self.recurrent = recurrent
        self.layerCount = layerCount
        self.keyValueHeadCount = keyValueHeadCount
        self.headDimension = headDimension
        self.capacity = capacity
        self.storage = storage
        self.eviction = eviction
        self.byteCount = total
        self.bytesPerToken = perToken
    }

    public init(
        architecture: ArchitectureMetadata,
        capacity: Int,
        storage: QuantisationScheme = .none(.float16),
        eviction: KeyValueCacheEviction = .refuse,
        budgetBytes: Int,
        support: ArchitectureSupport? = nil
    ) throws(EngineError) {
        if support == nil {
            try architecture.requireUniformAttentionGeometry()
        }
        let kvLayers: Int
        let headDim: Int
        if let support {
            kvLayers = support.kvOwnerLayerCount
            var maxDim = architecture.headDimension
            for layer in 0 ..< architecture.layerCount {
                if let geom = try architecture.attentionGeometry(atLayer: layer) {
                    maxDim = Swift.max(maxDim, Swift.max(geom.keyDimension, geom.valueDimension))
                }
            }
            headDim = maxDim
        } else {
            kvLayers = architecture.attentionLayerCount()
            headDim = architecture.headDimension
        }
        // A hybrid model's cache holds only the blocks that attend; the others own recurrent state instead.
        let linearBlocks = architecture.layerCount - architecture.attentionLayerCount()
        let recurrent = try architecture.hybrid.map { (hybrid) throws(EngineError) in
            RecurrentStateShape(geometry: hybrid.linearAttention, layerCount: linearBlocks)
        }
        try self.init(
            layerCount: kvLayers,
            keyValueHeadCount: architecture.keyValueHeadCount,
            headDimension: headDim,
            capacity: capacity,
            storage: storage,
            eviction: eviction,
            recurrent: recurrent,
            budgetBytes: budgetBytes)
    }

    public var elementCount: Int {
        2 * layerCount * keyValueHeadCount * headDimension * capacity
    }

    public func planeByteCount(length: Int) -> Int {
        bytesPerToken / (2 * layerCount * keyValueHeadCount) * Swift.max(length, 0)
    }

    /// Bytes one block's attention reads at `length` positions (every kv head, both planes). Counted per key/value head, not per query head — conflating them overstates the read under grouped-query attention.
    public func bytesReadPerLayer(length: Int) -> Int {
        bytesPerToken / layerCount * Swift.max(length, 0)
    }

    /// Bytes streamed beyond what `OperationDescriptor`'s own operand-shape term already counts (one head's keys) — the rest of the kv heads and all the values, so FLOPs (per query head) and bytes (per key/value head) price grouped-query attention correctly without double-counting.
    public func bytesReadBesideOnePlane(length: Int) -> Int {
        bytesReadPerLayer(length: length) - planeByteCount(length: length)
    }

    public func bytesRead(length: Int) -> Int {
        bytesPerToken * Swift.max(length, 0)
    }
}

public enum KeyValueCacheEviction: String, Sendable, Hashable, Codable, CaseIterable {
    case refuse

    /// Drop the oldest positions (whole steps at a time) to make room for the newest `capacity`; safe because rotary embedding is applied before caching, so eviction doesn't invalidate what remains.
    case slidingWindow
}

/// Which half of the cache a read wants; the two are stored under different layouts since their reductions contract over different axes.
public enum KeyValuePlane: String, Sendable, Hashable, Codable, CaseIterable {
    /// Position-major within a head: `[position][element]` — the score reduction contracts over elements, so those are contiguous.
    case keys

    /// Element-major within a head: `[element][position]` — the weighted sum contracts over positions; storing values like keys would force a transpose between softmax and output every token.
    case values
}
