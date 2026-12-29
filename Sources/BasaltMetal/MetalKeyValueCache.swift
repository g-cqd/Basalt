import AemiKernel
public import BasaltCore
import Foundation
import Metal

/// A key/value cache resident in device memory so a compiled region can attend over it without crossing the host boundary. Both keys and values are stored position-major (unlike the host cache, which stores values element-major) to match how Flash.metal's simdgroups distribute the attention contraction — a mismatch would decode plausible-looking garbage rather than fail.
public final class MetalKeyValueCache: KeyValueCache, RecurrentStateRewinding {
    public let shape: KeyValueCacheShape

    /// The host copy of the linear-attention state, and the device mirror a compiled region rewrites in place.
    /// Which of the two is current is ``recurrentAuthority``; see `MetalKeyValueCache+Recurrent.swift`.
    let recurrentStore: RecurrentStateStore?
    let recurrentPlanes: RecurrentPlanes?
    let recurrentAuthority = Lock(RecurrentAuthority.coherent)
    let recurrentSnapshot = Lock(RecurrentSnapshot())
    let recurrentCheckpoint = Lock(RecurrentCheckpoint())
    let prefixCheckpoint = Lock(RecurrentCheckpoint())

    /// SAFETY: the two device planes are allocated once and never replaced; contents mutate only under this cache's lock or one command buffer at a time.
    struct Planes: @unchecked Sendable {
        let keys: any MTLBuffer
        let values: any MTLBuffer
    }

    let planes: Planes

    let elementType: TensorDataType
    let kiviOffsets: MetalKIVILayout.Offsets?
    let tqOffsets: MetalTurboQuantLayout.Offsets?

    private struct Bookkeeping {
        var nextSlot: [Int]
        var length: [Int]
        var evicted: [Int]
        var intact = true
    }

    private let state: Lock<Bookkeeping>

    /// Throws unsupportedQuantisation for anything other than fp16, fp32, kivi4, kivi2, tq4, or tq2.
    public init(shape: KeyValueCacheShape, on backend: MetalBackend) throws(EngineError) {
        let element: TensorDataType
        let kivi: MetalKIVILayout.Offsets?
        let tq: MetalTurboQuantLayout.Offsets?
        switch shape.storage {
            case .none(let type) where type == .float16 || type == .float32:
                element = type
                kivi = nil
                tq = nil
            case .kivi4:
                element = .uint8
                kivi = MetalKIVILayout.offsets(of: shape, bits: 4)
                tq = nil
            case .kivi2:
                element = .uint8
                kivi = MetalKIVILayout.offsets(of: shape, bits: 2)
                tq = nil
            case .tq4 where shape.headDimension == 64 || shape.headDimension == 128 || shape.headDimension == 256:
                element = .uint8
                kivi = nil
                tq = MetalTurboQuantLayout.offsets(of: shape, bits: 4)
            case .tq2 where shape.headDimension == 64 || shape.headDimension == 128 || shape.headDimension == 256:
                element = .uint8
                kivi = nil
                tq = MetalTurboQuantLayout.offsets(of: shape, bits: 2)
            default:
                throw EngineError.unsupportedQuantisation(
                    "a device-resident cache stores f16, f32, kivi4, kivi2, tq4 or tq2, not \(shape.storage)")
        }
        let elements =
            shape.totalLayerSlots * shape.keyValueHeadCount * shape.headDimension
        let keyBytes =
            kivi?.keyArenaBytes ?? tq?.arenaBytes
            ?? element.byteCount(forElements: elements + Self.slack(of: shape))
        let valBytes =
            kivi?.valArenaBytes ?? tq?.arenaBytes
            ?? element.byteCount(forElements: elements + Self.slack(of: shape))
        let limit = backend.capabilities.maxAllocationBytes
        guard keyBytes <= limit, valBytes <= limit else {
            throw EngineError.allocationTooLarge(
                requested: Swift.max(keyBytes, valBytes), limit: limit)
        }
        guard let keys = backend.context.emptyBuffer(byteCount: keyBytes),
            let values = backend.context.emptyBuffer(byteCount: valBytes)
        else {
            throw EngineError.allocationTooLarge(
                requested: Swift.max(keyBytes, valBytes), limit: limit)
        }
        // Zeroed explicitly: Metal doesn't document makeBuffer(length:) as zero-filled, and an unwritten slot times a masked weight (0 * NaN = NaN) would silently poison attention output.
        unsafe memset(keys.contents(), 0, keyBytes)
        unsafe memset(values.contents(), 0, valBytes)
        if let kivi { MetalKIVILayout.resetOwners(in: keys, offsets: kivi) }
        self.shape = shape
        self.recurrentStore = try shape.recurrent.map { (recurrent) throws(EngineError) in
            try RecurrentStateStore(shape: recurrent)
        }
        self.recurrentPlanes = try shape.recurrent.map { (recurrent) throws(EngineError) in
            try RecurrentPlanes(shape: recurrent, on: backend)
        }
        self.elementType = element
        self.kiviOffsets = kivi
        self.tqOffsets = tq
        self.planes = Planes(keys: keys, values: values)
        let zeroes = [Int](repeating: 0, count: shape.layerCount)
        self.state = Lock(Bookkeeping(nextSlot: zeroes, length: zeroes, evicted: zeroes))
    }

    /// Elements allocated past the last plane: Flash.metal always reads a full keysPerBlock-sized fragment block regardless of the causal count, so a block at the ring's last slot overruns by keysPerBlock - 1 positions unless the allocation covers it.
    static func slack(of shape: KeyValueCacheShape) -> Int {
        let width = (shape.headDimension + 7) & ~7
        return (FlashAttentionLayout.keysPerBlock - 2) * shape.headDimension + width
    }

    /// Every device byte this cache holds: the key and value planes, a hybrid model's recurrent state, and the copy of it a chained submission takes (allocated on first chain).
    public var residentByteCount: Int {
        planes.keys.length + planes.values.length + recurrentResidentByteCount
    }

    public func length(ofLayer layer: Int) -> Int {
        guard layer >= 0, layer < shape.layerCount else { return 0 }
        return state.withLock { $0.length[layer] }
    }

    public func evictedCount(ofLayer layer: Int) -> Int {
        guard layer >= 0, layer < shape.layerCount else { return 0 }
        return state.withLock { $0.evicted[layer] }
    }

    func nextSlot(ofLayer layer: Int) -> Int {
        guard layer >= 0, layer < shape.layerCount else { return 0 }
        return state.withLock { $0.nextSlot[layer] }
    }

    public var isIntact: Bool {
        state.withLock { $0.intact } && (recurrentStore?.isIntact ?? true)
    }

    public func invalidateAfterFailure() {
        recurrentStore?.invalidateAfterFailure()
        state.withLock { $0.intact = false }
    }

    public func reset() {
        resetRecurrentState()
        state.withLock { book in
            if let kiviOffsets {
                MetalKIVILayout.resetOwners(in: planes.keys, offsets: kiviOffsets)
            }
            for layer in 0 ..< shape.layerCount {
                book.nextSlot[layer] = 0
                book.length[layer] = 0
                book.evicted[layer] = 0
            }
            book.intact = true
        }
    }

    /// Builds a device-resident per-layer SWA ring cache matching `HostKeyValueCache.makeSWA` so local layers
    /// allocate only `slidingWindow` slots with ring eviction while global layers keep full `capacity`.
    public static func makeSWA(
        architecture: ArchitectureMetadata,
        capacity: Int,
        storage: QuantisationScheme = .none(.float16),
        budgetBytes: Int,
        support: ArchitectureSupport,
        on backend: MetalBackend
    ) throws(EngineError) -> MetalKeyValueCache {
        let shape = try KeyValueCacheShape.swa(
            architecture: architecture, capacity: capacity, storage: storage,
            budgetBytes: budgetBytes, support: support)
        return try MetalKeyValueCache(shape: shape, on: backend)
    }

    public func truncate(toLength length: Int, layer: Int) throws(EngineError) {
        try validate(layer: layer, head: 0)
        let cap = shape.capacity(ofLayer: layer)
        let position = recurrentStore?.consumedTokenCount
        try state.withLock { (book) throws(EngineError) in
            let resident = book.length[layer]
            try KeyValueCacheTruncation.validate(
                keeping: length, resident: resident, evicted: book.evicted[layer], recurrentPosition: position)
            guard length != resident else { return }
            let dropped = resident - length
            book.nextSlot[layer] =
                (book.nextSlot[layer] + cap - dropped)
                % cap
            book.length[layer] = length
        }
    }

    struct AppendPlan: Sendable {
        /// Ring slot this step's first position is written into.
        let slot: Int
        /// Ring slot of the oldest position resident after the append.
        let start: Int
        /// Positions resident after the append.
        let length: Int
        /// Ring capacity of this layer (`shape.capacity(ofLayer: layer)`).
        let layerCapacity: Int
        /// Cumulative slot base `sum_{j < layer} cap[j]` for this layer's plane.
        let layerSlotOffset: Int
    }

    /// prior: positions this submission already planned into the ring but not yet committed — a chained decode encodes N steps before any of them runs.
    func plan(layer: Int, tokenCount: Int, after prior: Int = 0) throws(EngineError) -> AppendPlan {
        try validate(layer: layer, head: 0)
        try requireRecurrentStateIntact()
        let cap = shape.capacity(ofLayer: layer)
        let evict = shape.eviction(ofLayer: layer)
        let slotOffset = shape.slotOffset(ofLayer: layer)
        guard tokenCount >= 0, tokenCount <= cap, prior >= 0 else {
            throw EngineError.cacheCapacityExceeded(
                requested: tokenCount + Swift.max(prior, 0), capacity: cap)
        }
        let outcome: Result<AppendPlan, EngineError> = state.withLock { book in
            let written = book.length[layer] + prior
            if evict == .refuse, written + tokenCount > cap {
                return .failure(
                    .cacheCapacityExceeded(
                        requested: written + tokenCount, capacity: cap))
            }
            let resident = Swift.min(written, cap)
            let slot = (book.nextSlot[layer] + prior) % cap
            let after = (slot + tokenCount) % cap
            let length = Swift.min(resident + tokenCount, cap)
            return .success(
                AppendPlan(
                    slot: slot, start: (after + cap - length) % cap,
                    length: length, layerCapacity: cap, layerSlotOffset: slotOffset))
        }
        return try outcome.get()
    }

    /// Call only after the submission that wrote the bytes has completed; plan() itself does not mutate.
    func commit(layer: Int, tokenCount: Int) {
        let cap = shape.capacity(ofLayer: layer)
        state.withLock { book in
            let total = book.length[layer] + tokenCount
            book.nextSlot[layer] = (book.nextSlot[layer] + tokenCount) % cap
            book.length[layer] = Swift.min(total, cap)
            book.evicted[layer] += Swift.max(total - cap, 0)
        }
    }

    /// Throws rather than clamps — a wrong layer/head index would silently read another block's keys and produce plausible output.
    func validate(layer: Int, head: Int) throws(EngineError) {
        guard layer >= 0, layer < shape.layerCount,
            head >= 0, head < shape.keyValueHeadCount
        else {
            throw EngineError.shapeMismatch(
                expected: [shape.layerCount, shape.keyValueHeadCount], actual: [layer, head])
        }
    }

    /// Element offset of `(layer, head, slot, 0)` in either plane.
    func offset(layer: Int, head: Int, slot: Int) -> Int {
        let cap = shape.capacity(ofLayer: layer)
        let base = shape.slotOffset(ofLayer: layer) * shape.keyValueHeadCount + head * cap
        return (base + slot) * shape.headDimension
    }
}
