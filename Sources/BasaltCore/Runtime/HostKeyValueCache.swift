import AemiKernel

/// Caller-owned host sequence state with independent K/V widths, capacities and retention per slot.
/// This implements storage/lifecycle, not model attention masks. Host forward/reference generation
/// and streaming validate this contract; compiled providers still require the uniform specialization.
public final class HostKeyValueCache: DecoderCache {
    public let plan: KeyValueCachePlan
    public let recurrentShape: RecurrentStateShape?
    public let recurrentState: RecurrentStateStore?
    private let policies: [KeyValueCacheEviction]

    private struct Storage {
        var planes: HostKeyValueStorage
        var nextSlot: [Int]
        var length: [Int]
        var evicted: [Int]
        var intact = true
    }
    private let state: Lock<Storage>

    /// Defaults to refusing eviction in every slot. The recurrent shape must exactly fill the plan's
    /// reservation; byte equality is not a claim that a model's recurrent geometry has been validated.
    public convenience init(
        plan: KeyValueCachePlan, evictions: [KeyValueCacheEviction]? = nil,
        recurrent: RecurrentStateShape? = nil
    ) throws(EngineError) {
        let policies = evictions ?? Array(repeating: .refuse, count: plan.layers.count)
        guard policies.count == plan.layers.count else {
            throw EngineError.shapeMismatch(expected: [plan.layers.count], actual: [policies.count])
        }
        let bytes = try CacheSizeArithmetic.recurrentBytes(recurrent)
        guard bytes == plan.recurrentByteCount else {
            throw EngineError.shapeMismatch(expected: [plan.recurrentByteCount], actual: [bytes])
        }
        try self.init(plan: plan, policies: policies, recurrent: recurrent, planes: HostKeyValueStorage(plan: plan))
    }

    /// The compatibility facade alone uses the unchanged uniform Q8 codec path.
    convenience init(uniform shape: KeyValueCacheShape) throws(EngineError) {
        let planes = try HostKeyValueStorage(shape: shape)
        try self.init(
            plan: planes.plan, policies: Array(repeating: shape.eviction, count: shape.layerCount),
            recurrent: shape.recurrent, planes: planes)
    }

    private init(
        plan: KeyValueCachePlan, policies: [KeyValueCacheEviction],
        recurrent: RecurrentStateShape?, planes: HostKeyValueStorage
    ) throws(EngineError) {
        self.plan = plan
        self.policies = policies
        self.recurrentShape = recurrent
        self.recurrentState = try recurrent.map { (shape) throws(EngineError) in
            try RecurrentStateStore(shape: shape)
        }
        let zeroes = Array(repeating: 0, count: plan.layers.count)
        self.state = Lock(Storage(planes: planes, nextSlot: zeroes, length: zeroes, evicted: zeroes))
    }

    public var layerCount: Int { plan.layers.count }
    public var storage: QuantisationScheme { plan.storage }
    /// KV planes and Q8 scales only; recurrence is owned separately, as on the legacy cache.
    public var residentByteCount: Int { state.withLock { $0.planes.residentByteCount } }
    /// Reads each slot at its own resident count, excluding recurrence. Products/sum are bounded by
    /// the checked plan's allocated byte count, even while layers disagree during a forward.
    public var bytesReadPerToken: Int {
        state.withLock { storage in
            var total = 0
            for (index, layer) in plan.layers.enumerated() {
                let perPosition =
                    layer.keyByteCount / layer.shape.capacity + layer.valueByteCount / layer.shape.capacity
                total += perPosition * storage.length[index]
            }
            return total
        }
    }

    public func layerShape(at layer: Int) throws(EngineError) -> KeyValueLayerShape {
        guard layer >= 0, layer < layerCount else {
            throw EngineError.shapeMismatch(expected: [layerCount], actual: [layer])
        }
        return plan.layers[layer].shape
    }

    public func eviction(ofLayer layer: Int) throws(EngineError) -> KeyValueCacheEviction {
        _ = try layerShape(at: layer)
        return policies[layer]
    }

    public func length(ofLayer layer: Int) -> Int {
        guard layer >= 0, layer < layerCount else { return 0 }
        return state.withLock { $0.length[layer] }
    }

    public func evictedCount(ofLayer layer: Int) -> Int {
        guard layer >= 0, layer < layerCount else { return 0 }
        return state.withLock { $0.evicted[layer] }
    }

    public func append(keys: TensorView, values: TensorView, layer: Int, tokenCount: Int) throws(EngineError) {
        let shape = try layerShape(at: layer)
        guard tokenCount > 0 else {
            throw EngineError.shapeMismatch(expected: [1], actual: [tokenCount])
        }
        let keyCount = try CacheSizeArithmetic.product([tokenCount, shape.keyValueHeadCount, shape.keyDimension])
        let valueCount = try CacheSizeArithmetic.product([tokenCount, shape.keyValueHeadCount, shape.valueDimension])
        guard keys.elementCount == keyCount else {
            throw EngineError.shapeMismatch(expected: [keyCount], actual: [keys.elementCount])
        }
        guard values.elementCount == valueCount else {
            throw EngineError.shapeMismatch(expected: [valueCount], actual: [values.elementCount])
        }
        guard tokenCount <= shape.capacity else {
            throw EngineError.cacheCapacityExceeded(requested: tokenCount, capacity: shape.capacity)
        }
        let keyValues = try keys.materialisedFloat32()
        let valueValues = try values.materialisedFloat32()
        try state.withLock { (storage) throws(EngineError) in
            let resident = storage.length[layer]
            let total = try CacheSizeArithmetic.sum(resident, tokenCount)
            guard policies[layer] != .refuse || total <= shape.capacity else {
                throw EngineError.cacheCapacityExceeded(requested: total, capacity: shape.capacity)
            }
            let (_, overflow) = storage.evicted[layer].addingReportingOverflow(total)
            guard !overflow else {
                throw EngineError.invalidShape(dimensions: [storage.evicted[layer], total])
            }
            let start = storage.nextSlot[layer]
            try storage.planes.write(
                keys: keyValues, values: valueValues,
                span: KeyValueRingSpan(layer: layer, start: start, count: tokenCount))
            storage.nextSlot[layer] = (start + tokenCount) % shape.capacity
            storage.length[layer] = Swift.min(total, shape.capacity)
            storage.evicted[layer] += Swift.max(total - shape.capacity, 0)
        }
    }

    public func read(
        _ plane: KeyValuePlane, layer: Int, head: Int, into destination: inout MutableTensor
    ) throws(EngineError) {
        let shape = try layerShape(at: layer)
        try state.withLock { (storage) throws(EngineError) in
            let resident = storage.length[layer]
            let start = (storage.nextSlot[layer] + shape.capacity - resident) % shape.capacity
            try storage.planes.read(
                plane, window: KeyValueRingWindow(layer: layer, head: head, start: start, length: resident),
                into: &destination)
        }
    }

    public func truncate(toLength length: Int, layer: Int) throws(EngineError) {
        let shape = try layerShape(at: layer)
        let position = recurrentState?.consumedTokenCount
        try state.withLock { (storage) throws(EngineError) in
            try KeyValueCacheTruncation.validate(
                keeping: length, resident: storage.length[layer], evicted: storage.evicted[layer],
                recurrentPosition: position)
            Self.trim(&storage, keeping: length, layer: layer, capacity: shape.capacity)
        }
    }

    /// One KV lock spans all-slot validation and commit; no partial trim on a later slot's refusal.
    public func truncate(toPosition position: Int) throws(EngineError) {
        let current = recurrentState?.consumedTokenCount
        try state.withLock { (storage) throws(EngineError) in
            let keeping = try KeyValueCacheTruncation.validatePosition(
                position, residents: storage.length, evicted: storage.evicted, recurrentPosition: current)
            for layer in keeping.indices {
                Self.trim(&storage, keeping: keeping[layer], layer: layer, capacity: plan.layers[layer].shape.capacity)
            }
        }
    }

    private static func trim(_ storage: inout Storage, keeping: Int, layer: Int, capacity: Int) {
        let dropped = storage.length[layer] - keeping
        guard dropped > 0 else { return }
        storage.nextSlot[layer] = (storage.nextSlot[layer] + capacity - dropped) % capacity
        storage.length[layer] = keeping
    }

    public var isIntact: Bool {
        state.withLock { $0.intact } && (recurrentState?.isIntact ?? true)
    }

    public func invalidateAfterFailure() {
        recurrentState?.invalidateAfterFailure()
        state.withLock { $0.intact = false }
    }

    /// Builds a per-layer SWA ring cache where local sliding-window layers use `.ring` eviction capped at
    /// `min(capacity, slidingWindow)` and global layers use `.refuse` at full `capacity`.
    public static func makeSWA(
        architecture: ArchitectureMetadata,
        capacity: Int,
        storage: QuantisationScheme = .none(.float16),
        budgetBytes: Int,
        support: ArchitectureSupport
    ) throws(EngineError) -> HostKeyValueCache {
        let plan = try KeyValueCachePlan(
            architecture: architecture,
            capacities: Array(repeating: capacity, count: architecture.layerCount),
            storage: storage,
            budgetBytes: budgetBytes,
            support: support
        )
        var policies: [KeyValueCacheEviction] = []
        policies.reserveCapacity(plan.layers.count)
        for layer in 0 ..< architecture.layerCount {
            if architecture.isLinearAttention(layer: layer) || !support.ownsKV(atLayer: layer) { continue }
            let isLocal =
                support.slidingWindow != nil
                && support.localWindowLayers.indices.contains(layer)
                && support.localWindowLayers[layer]
            policies.append(isLocal ? .slidingWindow : .refuse)
        }
        let linearBlocks = architecture.layerCount - architecture.attentionLayerCount()
        let recurrent =
            linearBlocks > 0
            ? architecture.hybrid.map {
                RecurrentStateShape(geometry: $0.linearAttention, layerCount: linearBlocks)
            } : nil
        return try HostKeyValueCache(plan: plan, evictions: policies, recurrent: recurrent)
    }

    public func reset() {
        recurrentState?.reset()
        state.withLock { storage in
            storage.planes.reset()
            for layer in 0 ..< layerCount {
                storage.nextSlot[layer] = 0
                storage.length[layer] = 0
                storage.evicted[layer] = 0
            }
            storage.intact = true
        }
    }
}
