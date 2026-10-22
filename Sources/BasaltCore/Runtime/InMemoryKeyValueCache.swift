import Synchronization

/// A key/value cache held in host memory, preallocated in full. Keys are `[layer][head][position][element]`, values `[layer][head][element][position]` — each puts its contraction axis innermost, matching `MatrixMultiplyRequest`'s convention — behind one coarse `Mutex`, since a finer scheme would buy contention a single-sequence decode never has.
public final class InMemoryKeyValueCache: KeyValueCache {
    public let shape: KeyValueCacheShape

    private struct Storage {
        var keys: MutableTensor
        var values: MutableTensor
        var keyScales: MutableTensor
        var valueScales: MutableTensor
        var nextSlot: [Int]
        var length: [Int]
        var evicted: [Int]
    }

    private let state: Mutex<Storage>

    private let quantised: QuantisedKeyValuePlane?

    /// Unrecognised packings are refused by name rather than silently substituted.
    public init(shape: KeyValueCacheShape) throws(EngineError) {
        let element: TensorDataType
        switch shape.storage {
            case .none(let type) where type == .float16 || type == .float32:
                element = type
                self.quantised = nil
            case .q8_0:
                element = .int8
                self.quantised = QuantisedKeyValuePlane(shape: shape)
            default:
                throw EngineError.unsupportedQuantisation(
                    "key/value cache storage \(shape.storage)")
        }
        self.shape = shape
        let keys = MutableTensor(
            dataType: element,
            shape: try TensorShape([
                shape.headDimension, shape.capacity, shape.keyValueHeadCount, shape.layerCount
            ]))
        let values = MutableTensor(
            dataType: element,
            shape: try TensorShape([
                shape.capacity, shape.headDimension, shape.keyValueHeadCount, shape.layerCount
            ]))
        // Empty (not absent) when unquantised, so `residentByteCount` stays accurate and every read path can treat the planes uniformly without a nil check.
        let empty = try TensorShape([0])
        let keyScales = MutableTensor(
            dataType: .float16, shape: try quantised?.scaleShape(.keys) ?? empty)
        let valueScales = MutableTensor(
            dataType: .float16, shape: try quantised?.scaleShape(.values) ?? empty)
        let zeroes = [Int](repeating: 0, count: shape.layerCount)
        self.state = Mutex(
            Storage(
                keys: keys, values: values, keyScales: keyScales, valueScales: valueScales,
                nextSlot: zeroes, length: zeroes, evicted: zeroes))
    }

    /// Scale planes are counted too — omitting them would under-report a quantised cache's footprint by ~6%, defeating the point of measuring it.
    public var residentByteCount: Int {
        state.withLock {
            $0.keys.bytes.count + $0.values.bytes.count
                + $0.keyScales.bytes.count + $0.valueScales.bytes.count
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
        let failure: EngineError? = state.withLock { storage in
            let resident = storage.length[layer]
            guard length >= 0, length <= resident else {
                return EngineError.shapeMismatch(expected: [resident], actual: [length])
            }
            // Rewinding `nextSlot`/`length` is the whole operation — dropped positions become unreachable and their slots get overwritten next, with no bytes moved (what lets a rejected draft be replaced without a copy).
            let dropped = resident - length
            storage.nextSlot[layer] =
                (storage.nextSlot[layer] + shape.capacity - dropped) % shape.capacity
            storage.length[layer] = length
            // `evicted` is untouched: those positions were already overwritten by newer ones, so dropping the newest doesn't change the oldest position held.
            return nil
        }
        if let failure { throw failure }
    }

    public func reset() {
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
        let width = shape.keyValueHeadCount * shape.headDimension
        let expected = tokenCount * width
        guard keys.elementCount == expected, values.elementCount == expected else {
            throw EngineError.shapeMismatch(
                expected: [expected],
                actual: [keys.elementCount == expected ? values.elementCount : keys.elementCount])
        }
        // Refused regardless of eviction policy: a rolling window can forget the past, not the present (unlike the policy-gated check below).
        guard tokenCount <= shape.capacity else {
            throw EngineError.cacheCapacityExceeded(
                requested: tokenCount, capacity: shape.capacity)
        }
        let keyValues = try keys.materialisedFloat32()
        let valueValues = try values.materialisedFloat32()

        let failure: EngineError? = state.withLock { storage in
            let resident = storage.length[layer]
            if shape.eviction == .refuse, resident + tokenCount > shape.capacity {
                return EngineError.cacheCapacityExceeded(
                    requested: resident + tokenCount, capacity: shape.capacity)
            }
            let startSlot = storage.nextSlot[layer]
            switch (storage.keys.dataType, quantised) {
                case (.int8, .some(let codec)):
                    codec.scatter(
                        keyValues, plane: .keys, into: &storage.keys,
                        scales: &storage.keyScales, layer: layer, tokenCount: tokenCount,
                        startSlot: startSlot)
                    codec.scatter(
                        valueValues, plane: .values, into: &storage.values,
                        scales: &storage.valueScales, layer: layer, tokenCount: tokenCount,
                        startSlot: startSlot)
                case (.float32, _):
                    scatter(
                        keyValues, as: Float.self, plane: .keys, into: &storage.keys,
                        layer: layer, tokenCount: tokenCount, startSlot: startSlot)
                    scatter(
                        valueValues, as: Float.self, plane: .values, into: &storage.values,
                        layer: layer, tokenCount: tokenCount, startSlot: startSlot)
                default:
                    scatter(
                        keyValues, as: Float16.self, plane: .keys, into: &storage.keys,
                        layer: layer, tokenCount: tokenCount, startSlot: startSlot)
                    scatter(
                        valueValues, as: Float16.self, plane: .values, into: &storage.values,
                        layer: layer, tokenCount: tokenCount, startSlot: startSlot)
            }
            storage.nextSlot[layer] = (startSlot + tokenCount) % shape.capacity
            let total = resident + tokenCount
            storage.length[layer] = Swift.min(total, shape.capacity)
            storage.evicted[layer] += Swift.max(total - shape.capacity, 0)
            return nil
        }
        if let failure { throw failure }
    }

    private func scatter<Element: BinaryFloatingPoint>(
        _ source: [Float], as: Element.Type, plane: KeyValuePlane,
        into tensor: inout MutableTensor, layer: Int, tokenCount: Int, startSlot: Int
    ) {
        let heads = shape.keyValueHeadCount
        let dimension = shape.headDimension
        let capacity = shape.capacity
        let width = heads * dimension
        tensor.withMutableSpan(of: Element.self) { destination in
            for token in 0 ..< tokenCount {
                let slot = (startSlot + token) % capacity
                for head in 0 ..< heads {
                    let base = (layer * heads + head)
                    for element in 0 ..< dimension {
                        let offset =
                            switch plane {
                                case .keys: (base * capacity + slot) * dimension + element
                                case .values: (base * dimension + element) * capacity + slot
                            }
                        destination[offset] = Element(
                            source[token * width + head * dimension + element])
                    }
                }
            }
        }
    }

    public func read(
        _ plane: KeyValuePlane, layer: Int, head: Int, into destination: inout MutableTensor
    ) throws(EngineError) {
        try validate(layer: layer, head: head)
        guard destination.dataType == .float32 else {
            throw EngineError.unsupportedQuantisation(
                "key/value cache reads into f32, not \(destination.dataType.rawValue)")
        }
        let resident = length(ofLayer: layer)
        let needed = resident * shape.headDimension
        guard destination.elementCount >= needed else {
            throw EngineError.shapeMismatch(
                expected: [needed], actual: [destination.elementCount])
        }
        guard resident > 0 else { return }
        state.withLock { storage in
            let start = (storage.nextSlot[layer] + shape.capacity - resident) % shape.capacity
            let source = plane == .keys ? storage.keys : storage.values
            switch (source.dataType, quantised) {
                case (.int8, .some(let codec)):
                    codec.gather(
                        source,
                        scales: plane == .keys ? storage.keyScales : storage.valueScales,
                        plane: plane, layer: layer, head: head, start: start, length: resident,
                        into: &destination)
                case (.float32, _):
                    gather(
                        source, as: Float.self, plane: plane, layer: layer, head: head,
                        start: start, length: resident, into: &destination)
                default:
                    gather(
                        source, as: Float16.self, plane: plane, layer: layer, head: head,
                        start: start, length: resident, into: &destination)
            }
        }
    }

    /// Two contiguous runs, not a per-element modulo+switch: the previous form did that 9.2 million times per token (795 positions × 3 kv heads), for addresses that were consecutive all along.
    private func gather<Element: BinaryFloatingPoint>(
        _ tensor: MutableTensor, as: Element.Type, plane: KeyValuePlane,
        layer: Int, head: Int, start: Int, length: Int, into destination: inout MutableTensor
    ) {
        let heads = shape.keyValueHeadCount
        let dimension = shape.headDimension
        let capacity = shape.capacity
        let base = layer * heads + head
        // `leading`: slots from `start` to the ring's end; `trailing`: the rest from slot zero. A read that doesn't wrap has an empty `trailing`.
        let leading = Swift.min(length, capacity - start)
        let trailing = length - leading
        tensor.withSpan(of: Element.self) { source in
            destination.withMutableSpan(of: Float.self) { out in
                switch plane {
                    case .keys:
                        let oldest = (base * capacity + start) * dimension
                        for index in 0 ..< (leading * dimension) {
                            out[index] = Float(source[oldest + index])
                        }
                        let wrapped = base * capacity * dimension
                        let seam = leading * dimension
                        for index in 0 ..< (trailing * dimension) {
                            out[seam + index] = Float(source[wrapped + index])
                        }
                    case .values:
                        for element in 0 ..< dimension {
                            let row = (base * dimension + element) * capacity
                            let column = element * length
                            for index in 0 ..< leading {
                                out[column + index] = Float(source[row + start + index])
                            }
                            for index in 0 ..< trailing {
                                out[column + leading + index] = Float(source[row + index])
                            }
                        }
                }
            }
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
