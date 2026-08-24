import Synchronization

/// A key/value cache held in host memory, preallocated in full.
///
/// **The layout is the design.** Decode is bandwidth-bound at 96-104% of the
/// memory roof, and this buffer is one of the two things it streams, so the only
/// question that matters is whether each reduction walks contiguous bytes. Two
/// choices follow, and they are not symmetric:
///
/// - Keys are stored `[layer][head][position][element]`. The score reduction
///   contracts over a head's elements, so the elements are the contiguous axis
///   and one head's whole key history is one run.
/// - Values are stored `[layer][head][element][position]`. The weighted sum
///   contracts over *positions*, so there the positions are contiguous. Storing
///   values the same way as keys would put a transpose between the softmax and
///   the output on every token of every layer.
///
/// Both orientations are then the one this engine already standardised on for
/// ``MatrixMultiplyRequest`` — `n` rows of `k`, reduction walking contiguous
/// bytes on both operands — which is why attention over this cache needs no
/// eighth primitive. Appending pays for it: a value append writes `headDimension`
/// elements at a stride. That is the right trade by a factor of the context
/// length, because a token appends one position and reads all of them.
///
/// **Keys and values are separate allocations** rather than one interleaved
/// buffer, because the two reductions are two passes: interleaving would put
/// half of every cache line beyond the reach of the pass that touched it.
///
/// ### Concurrency
/// One `Mutex` over the whole cache. Coarse on purpose — a read streams
/// megabytes, so an uncontended acquisition per call is unmeasurable, while a
/// finer scheme would buy contention that a single-sequence decode never has.
public final class InMemoryKeyValueCache: KeyValueCache {
    public let shape: KeyValueCacheShape

    /// Everything mutable, under one lock.
    private struct Storage {
        var keys: MutableTensor
        var values: MutableTensor
        /// fp16 group scales, one plane each, empty for an unquantised cache.
        var keyScales: MutableTensor
        var valueScales: MutableTensor
        /// Slot the next position of each layer goes into.
        var nextSlot: [Int]
        /// Positions resident per layer.
        var length: [Int]
        /// Positions the policy has dropped per layer.
        var evicted: [Int]
    }

    private let state: Mutex<Storage>

    /// The int8 codec, or `nil` when this cache stores floats directly.
    ///
    /// Held rather than derived per call because the group arithmetic is
    /// evaluated once per element of every read, and a read at long context is
    /// the largest thing a decode step does.
    private let quantised: QuantisedKeyValuePlane?

    /// Allocates the whole cache.
    ///
    /// Three packings are stored. fp16 is the baseline because it is the
    /// precision the accelerator's region boundary accepts; fp32 is offered for
    /// a caller checking arithmetic against an exact reference; and
    /// ``QuantisationScheme/q8_0`` stores int8 codes under one fp16 scale per
    /// 32 elements, at 1.0625 bytes per element against fp16's 2 — a 46.9% cut
    /// in the traffic that dominates long-context decode. What the third costs
    /// in output quality is measured, not assumed; see
    /// ``QuantisedKeyValuePlane`` for why its groups run along the element axis.
    ///
    /// - Throws: ``EngineError/unsupportedQuantisation(_:)`` naming any other
    ///   packing. Refusing by name is what keeps an unimplemented layout a
    ///   refusal rather than a silent substitution.
    /// - Complexity: O(*shape.byteCount*), once. The allocation is zero-filled
    ///   and never grows.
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
        // The shapes spell the layouts out: innermost dimension first, so the
        // contiguous axis of each plane is the one its reduction contracts over.
        let keys = MutableTensor(
            dataType: element,
            shape: try TensorShape([
                shape.headDimension, shape.capacity, shape.keyValueHeadCount, shape.layerCount,
            ]))
        let values = MutableTensor(
            dataType: element,
            shape: try TensorShape([
                shape.capacity, shape.headDimension, shape.keyValueHeadCount, shape.layerCount,
            ]))
        // Empty rather than absent when unquantised, so that `residentByteCount`
        // stays the whole footprint and every path below can read the planes
        // without asking whether they exist.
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

    /// Bytes actually held, as opposed to the bytes the shape says are needed.
    ///
    /// Exposed so that "nothing reallocated" is assertable rather than asserted:
    /// a reset or a wrap that grew the buffer would show here. The scale planes
    /// are counted, because a quantised cache whose scales were unaccounted for
    /// would report a footprint 6% below what it actually occupies — and the
    /// point of quantising the cache is the footprint.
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
            // Rewinding the write cursor is the whole operation. The ring is
            // addressed only through `nextSlot` and `length`, so moving the
            // cursor back by the number of dropped positions makes them
            // unreachable and makes their slots the next ones written — which is
            // what lets a rejected draft be overwritten by the corrected token
            // without a single byte moving.
            let dropped = resident - length
            storage.nextSlot[layer] =
                (storage.nextSlot[layer] + shape.capacity - dropped) % shape.capacity
            storage.length[layer] = length
            // `evicted` is deliberately untouched: those positions were
            // overwritten by newer ones long before this call, so the oldest
            // absolute position the cache holds is unchanged by dropping the
            // newest.
            return nil
        }
        if let failure { throw failure }
    }

    public func reset() {
        state.withLock { storage in
            for layer in 0..<shape.layerCount {
                storage.nextSlot[layer] = 0
                storage.length[layer] = 0
                storage.evicted[layer] = 0
            }
        }
    }

    // MARK: - Append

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
        // A step that would not fit even in an empty cache is refused whatever
        // the policy: a rolling window can forget the past, not the present.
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
                codec.scatter(keyValues, plane: .keys, into: &storage.keys,
                    scales: &storage.keyScales, layer: layer, tokenCount: tokenCount,
                    startSlot: startSlot)
                codec.scatter(valueValues, plane: .values, into: &storage.values,
                    scales: &storage.valueScales, layer: layer, tokenCount: tokenCount,
                    startSlot: startSlot)
            case (.float32, _):
                scatter(keyValues, as: Float.self, plane: .keys, into: &storage.keys,
                    layer: layer, tokenCount: tokenCount, startSlot: startSlot)
                scatter(valueValues, as: Float.self, plane: .values, into: &storage.values,
                    layer: layer, tokenCount: tokenCount, startSlot: startSlot)
            default:
                scatter(keyValues, as: Float16.self, plane: .keys, into: &storage.keys,
                    layer: layer, tokenCount: tokenCount, startSlot: startSlot)
                scatter(valueValues, as: Float16.self, plane: .values, into: &storage.values,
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

    /// Writes one step into a plane, wrapping at the end of the ring.
    ///
    /// - Complexity: O(*tokenCount* · *kvHeads* · *headDim*).
    private func scatter<Element: BinaryFloatingPoint>(
        _ source: [Float], as: Element.Type, plane: KeyValuePlane,
        into tensor: inout MutableTensor, layer: Int, tokenCount: Int, startSlot: Int
    ) {
        let heads = shape.keyValueHeadCount
        let dimension = shape.headDimension
        let capacity = shape.capacity
        let width = heads * dimension
        tensor.withMutableSpan(of: Element.self) { destination in
            for token in 0..<tokenCount {
                let slot = (startSlot + token) % capacity
                for head in 0..<heads {
                    let base = (layer * heads + head)
                    for element in 0..<dimension {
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

    // MARK: - Read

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
            // The oldest resident position, which is slot zero until a rolling
            // window has wrapped and the seam elsewhere afterwards.
            let start = (storage.nextSlot[layer] + shape.capacity - resident) % shape.capacity
            let source = plane == .keys ? storage.keys : storage.values
            switch (source.dataType, quantised) {
            case (.int8, .some(let codec)):
                codec.gather(source,
                    scales: plane == .keys ? storage.keyScales : storage.valueScales,
                    plane: plane, layer: layer, head: head, start: start, length: resident,
                    into: &destination)
            case (.float32, _):
                gather(source, as: Float.self, plane: plane, layer: layer, head: head,
                    start: start, length: resident, into: &destination)
            default:
                gather(source, as: Float16.self, plane: plane, layer: layer, head: head,
                    start: start, length: resident, into: &destination)
            }
        }
    }

    /// Copies one head's plane out in oldest-first order, unwrapping the ring.
    ///
    /// **A ring read is two contiguous runs, and that is the whole of this.**
    /// The `length` slots from `start` wrap at most once, and both layouts are
    /// documented above as putting the read's own contraction axis innermost —
    /// so every element this touches lies in one of two consecutive spans of the
    /// source and one of two consecutive spans of the destination. The form this
    /// replaced evaluated a modulo, a `switch` over the plane and two index
    /// expressions once per *element*: at 795 positions and three key/value
    /// heads that is 9.2 million times per token per model, for addresses that
    /// were consecutive all along.
    ///
    /// The bytes moved, their order, and the widening applied to each are
    /// unchanged, so every value produced is bit-for-bit what the element-wise
    /// form produced. Only the addressing is gone.
    ///
    /// - Complexity: O(*length* · *headDim*), as before; two runs for keys and
    ///   two per element for values, rather than one indexed access per element.
    private func gather<Element: BinaryFloatingPoint>(
        _ tensor: MutableTensor, as: Element.Type, plane: KeyValuePlane,
        layer: Int, head: Int, start: Int, length: Int, into destination: inout MutableTensor
    ) {
        let heads = shape.keyValueHeadCount
        let dimension = shape.headDimension
        let capacity = shape.capacity
        let base = layer * heads + head
        // Where the ring wraps: `leading` slots from `start`, then the rest from
        // slot zero. `start` is always inside the ring, so `leading` is at least
        // one and a read that does not wrap has an empty second run.
        let leading = Swift.min(length, capacity - start)
        let trailing = length - leading
        tensor.withSpan(of: Element.self) { source in
            destination.withMutableSpan(of: Float.self) { out in
                switch plane {
                case .keys:
                    // `[position][element]` on both sides: a run of positions is
                    // a run of `run * dimension` elements.
                    let oldest = (base * capacity + start) * dimension
                    for index in 0..<(leading * dimension) {
                        out[index] = Float(source[oldest + index])
                    }
                    let wrapped = base * capacity * dimension
                    let seam = leading * dimension
                    for index in 0..<(trailing * dimension) {
                        out[seam + index] = Float(source[wrapped + index])
                    }
                case .values:
                    // `[element][position]` on both sides: contiguous within one
                    // element, so the split is applied once per element.
                    for element in 0..<dimension {
                        let row = (base * dimension + element) * capacity
                        let column = element * length
                        for index in 0..<leading {
                            out[column + index] = Float(source[row + start + index])
                        }
                        for index in 0..<trailing {
                            out[column + leading + index] = Float(source[row + index])
                        }
                    }
                }
            }
        }
    }

    // MARK: - Bounds

    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` naming the
    ///   cache's extents against the ones asked for. Refused rather than
    ///   clamped: a layer index off by one would otherwise read another block's
    ///   keys and produce plausible output, which is the failure mode that takes
    ///   a day to find.
    private func validate(layer: Int, head: Int) throws(EngineError) {
        guard layer >= 0, layer < shape.layerCount,
            head >= 0, head < shape.keyValueHeadCount
        else {
            throw EngineError.shapeMismatch(
                expected: [shape.layerCount, shape.keyValueHeadCount], actual: [layer, head])
        }
    }
}
