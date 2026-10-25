import Synchronization

/// A key/value cache held in host memory, preallocated in full. Keys are `[layer][head][position][element]`, values `[layer][head][element][position]` — each puts its contraction axis innermost, matching `MatrixMultiplyRequest`'s convention — behind one coarse `Mutex`, since a finer scheme would buy contention a single-sequence decode never has.
public final class InMemoryKeyValueCache: KeyValueCache {
    public let shape: KeyValueCacheShape

    public let recurrentState: RecurrentStateStore?

    private struct Storage {
        var planes: HostKeyValueStorage
        var nextSlot: [Int]
        var length: [Int]
        var evicted: [Int]
    }

    private let state: Mutex<Storage>

    /// Unrecognised packings are refused by name rather than silently substituted.
    public init(shape: KeyValueCacheShape) throws(EngineError) {
        let planes = try HostKeyValueStorage(shape: shape)
        self.shape = shape
        self.recurrentState = try shape.recurrent.map { (recurrent) throws(EngineError) in
            try RecurrentStateStore(shape: recurrent)
        }
        let zeroes = [Int](repeating: 0, count: shape.layerCount)
        self.state = Mutex(Storage(planes: planes, nextSlot: zeroes, length: zeroes, evicted: zeroes))
    }

    /// Scale planes are counted too — omitting them would under-report a quantised cache's footprint by ~6%, defeating the point of measuring it.
    public var residentByteCount: Int {
        state.withLock {
            $0.planes.residentByteCount
        }
    }

    public func length(ofLayer layer: Int) -> Int {
        guard shape.layerCount > layer, layer >= 0 else { return 0 }
        return state.withLock { $0.length[layer] }
    }

    public func evictedCount(ofLayer layer: Int) -> Int {
        guard shape.layerCount > layer, layer >= 0 else { return 0 }
        return state.withLock { $0.evicted[layer] }
    }

    public func truncate(toLength length: Int, layer: Int) throws(EngineError) {
        try validate(layer: layer, head: 0)
        let position = recurrentState?.consumedTokenCount
        try state.withLock { (storage) throws(EngineError) in
            let resident = storage.length[layer]
            try KeyValueCacheTruncation.validate(
                keeping: length, resident: resident, evicted: storage.evicted[layer], recurrentPosition: position)
            guard length != resident else { return }
            // Rewinding `nextSlot`/`length` is the whole operation — dropped positions become unreachable and their slots get overwritten next, with no bytes moved (what lets a rejected draft be replaced without a copy).
            let dropped = resident - length
            storage.nextSlot[layer] =
                (storage.nextSlot[layer] + shape.capacity - dropped) % shape.capacity
            storage.length[layer] = length
            // `evicted` is untouched: those positions were already overwritten by newer ones, so dropping the newest doesn't change the oldest position held.
        }
    }

    public func reset() {
        recurrentState?.reset()
        state.withLock { storage in
            for layer in 0 ..< shape.layerCount {
                storage.nextSlot[layer] = 0
                storage.length[layer] = 0
                storage.evicted[layer] = 0
            }
        }
    }

    public func append(
        keys: TensorView, values: TensorView, layer: Int, tokenCount: Int
    ) throws(EngineError) {
        try validate(layer: layer, head: 0)
        guard tokenCount > 0 else {
            throw EngineError.shapeMismatch(expected: [1], actual: [tokenCount])
        }
        let expected = try CacheSizeArithmetic.product([
            tokenCount, shape.keyValueHeadCount, shape.headDimension
        ])
        guard keys.elementCount == expected, values.elementCount == expected else {
            throw EngineError.shapeMismatch(
                expected: [expected],
                actual: [keys.elementCount == expected ? values.elementCount : keys.elementCount])
        }
        guard tokenCount <= shape.capacity else {
            throw EngineError.cacheCapacityExceeded(requested: tokenCount, capacity: shape.capacity)
        }
        let keyValues = try keys.materialisedFloat32()
        let valueValues = try values.materialisedFloat32()

        try state.withLock { (storage) throws(EngineError) in
            let resident = storage.length[layer]
            let total = resident + tokenCount
            guard shape.eviction != .refuse || total <= shape.capacity else {
                throw EngineError.cacheCapacityExceeded(requested: total, capacity: shape.capacity)
            }
            let startSlot = storage.nextSlot[layer]
            try storage.planes.write(
                keys: keyValues, values: valueValues,
                span: KeyValueRingSpan(layer: layer, start: startSlot, count: tokenCount))
            storage.nextSlot[layer] = (startSlot + tokenCount) % shape.capacity
            storage.length[layer] = Swift.min(total, shape.capacity)
            storage.evicted[layer] += Swift.max(total - shape.capacity, 0)
        }
    }

    public func read(
        _ plane: KeyValuePlane, layer: Int, head: Int, into destination: inout MutableTensor
    ) throws(EngineError) {
        try validate(layer: layer, head: head)
        // Length, ring origin and the bytes come from the same lock acquisition.
        try state.withLock { (storage) throws(EngineError) in
            let resident = storage.length[layer]
            let start = (storage.nextSlot[layer] + shape.capacity - resident) % shape.capacity
            try storage.planes.read(
                plane, window: KeyValueRingWindow(layer: layer, head: head, start: start, length: resident),
                into: &destination)
        }
    }

    // Refused rather than clamped: an off-by-one layer index would otherwise read another block's keys and produce plausible-looking wrong output.
    private func validate(layer: Int, head: Int) throws(EngineError) {
        guard layer >= 0, layer < shape.layerCount,
            head >= 0, head < shape.keyValueHeadCount
        else {
            throw EngineError.shapeMismatch(
                expected: [shape.layerCount, shape.keyValueHeadCount], actual: [layer, head])
        }
    }
}
