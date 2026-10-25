/// Preallocated host KV planes. Floating-point arenas consume per-layer spans, independent K/V widths
/// and capacities. The public cache/decoder API remains uniform; this is storage, not attention semantics.
/// Q8 retains its existing uniform codec and split data/scale planes until that codec is migrated too.
struct HostKeyValueStorage: Sendable {
    private let plan: KeyValueCachePlan
    private let quantised: QuantisedKeyValuePlane?
    private var keys: MutableTensor
    private var values: MutableTensor
    private var keyScales: MutableTensor
    private var valueScales: MutableTensor

    init(plan: KeyValueCachePlan) throws(EngineError) {
        switch plan.storage {
            case .none(.float16), .none(.float32): break
            default:
                throw EngineError.unsupportedQuantisation("mixed host KV storage for \(plan.storage)")
        }
        try self.init(plan: plan, quantised: nil)
    }

    init(shape: KeyValueCacheShape) throws(EngineError) {
        let quantised: QuantisedKeyValuePlane?
        switch shape.storage {
            case .none(.float16), .none(.float32): quantised = nil
            case .q8_0: quantised = QuantisedKeyValuePlane(shape: shape)
            default:
                throw EngineError.unsupportedQuantisation("key/value cache storage \(shape.storage)")
        }
        try self.init(plan: KeyValueCachePlan(uniform: shape), quantised: quantised)
    }

    private init(plan: KeyValueCachePlan, quantised: QuantisedKeyValuePlane?) throws(EngineError) {
        self.plan = plan
        self.quantised = quantised
        let element: TensorDataType
        let block: Int
        let bytes: Int
        if quantised != nil {
            element = .int8
            block = plan.storage.blockElementCount
            bytes = try plan.storage.byteCount(forElements: block)
        } else if case .none(let type) = plan.storage {
            element = type
            block = 1
            bytes = type.byteCount(forElements: 1)
        } else {
            throw EngineError.unsupportedQuantisation("host KV storage for \(plan.storage)")
        }
        // The checked plan guarantees exact divisibility. Q8 headers live in the separate scale arenas;
        // floating-point offsets are byte spans divided by the element stride, with no per-layer padding.
        self.keys = MutableTensor(dataType: element, shape: try TensorShape([plan.keyByteCount / bytes * block]))
        self.values = MutableTensor(dataType: element, shape: try TensorShape([plan.valueByteCount / bytes * block]))
        let empty = try TensorShape([0])
        self.keyScales = MutableTensor(dataType: .float16, shape: try quantised?.scaleShape(.keys) ?? empty)
        self.valueScales = MutableTensor(dataType: .float16, shape: try quantised?.scaleShape(.values) ?? empty)
    }

    /// Plane allocation only; recurrent state is owned separately by the cache, not duplicated here.
    var residentByteCount: Int {
        keys.bytes.count + values.bytes.count + keyScales.bytes.count + valueScales.bytes.count
    }

    mutating func write(keys: [Float], values: [Float], span: KeyValueRingSpan) throws(EngineError) {
        let layer = try layer(at: span.layer)
        try validate(start: span.start, count: span.count, capacity: layer.shape.capacity)
        guard span.count > 0 else { throw EngineError.invalidShape(dimensions: [span.count]) }
        let keyCount = span.count * layer.shape.keyValueHeadCount * layer.shape.keyDimension
        let valueCount = span.count * layer.shape.keyValueHeadCount * layer.shape.valueDimension
        guard keys.count == keyCount, values.count == valueCount else {
            throw EngineError.shapeMismatch(expected: [keyCount, valueCount], actual: [keys.count, values.count])
        }
        // No throwing work follows validation: bad values' dimensions cannot leave the keys half-written.
        switch (self.keys.dataType, quantised) {
            case (.int8, .some(let codec)):
                codec.scatter(keys, plane: .keys, into: &self.keys, scales: &keyScales, span: span)
                codec.scatter(values, plane: .values, into: &self.values, scales: &valueScales, span: span)
            case (.float32, _):
                Self.scatter(keys, as: Float.self, plane: .keys, layer: layer, into: &self.keys, span: span)
                Self.scatter(values, as: Float.self, plane: .values, layer: layer, into: &self.values, span: span)
            default:
                Self.scatter(keys, as: Float16.self, plane: .keys, layer: layer, into: &self.keys, span: span)
                Self.scatter(values, as: Float16.self, plane: .values, layer: layer, into: &self.values, span: span)
        }
    }

    func read(
        _ plane: KeyValuePlane, window: KeyValueRingWindow, into destination: inout MutableTensor
    ) throws(EngineError) {
        let layer = try layer(at: window.layer)
        try validate(start: window.start, count: window.length, capacity: layer.shape.capacity)
        guard window.head >= 0, window.head < layer.shape.keyValueHeadCount else {
            throw EngineError.shapeMismatch(expected: [layer.shape.keyValueHeadCount], actual: [window.head])
        }
        guard destination.dataType == .float32 else {
            throw EngineError.unsupportedQuantisation(
                "key/value cache reads into f32, not \(destination.dataType.rawValue)")
        }
        let dimension = plane == .keys ? layer.shape.keyDimension : layer.shape.valueDimension
        let needed = window.length * dimension
        guard destination.elementCount >= needed else {
            throw EngineError.shapeMismatch(expected: [needed], actual: [destination.elementCount])
        }
        guard window.length > 0 else { return }
        let source = plane == .keys ? keys : values
        switch (source.dataType, quantised) {
            case (.int8, .some(let codec)):
                codec.gather(
                    source, scales: plane == .keys ? keyScales : valueScales,
                    plane: plane, window: window, into: &destination)
            case (.float32, _):
                Self.gather(source, as: Float.self, plane: plane, layer: layer, window: window, into: &destination)
            default:
                Self.gather(source, as: Float16.self, plane: plane, layer: layer, window: window, into: &destination)
        }
    }

    private func layer(at index: Int) throws(EngineError) -> KeyValueCachePlan.Layer {
        guard index >= 0, index < plan.layers.count else {
            throw EngineError.shapeMismatch(expected: [plan.layers.count], actual: [index])
        }
        return plan.layers[index]
    }

    private func validate(start: Int, count: Int, capacity: Int) throws(EngineError) {
        guard start >= 0, start < capacity, count >= 0 else {
            throw EngineError.invalidShape(dimensions: [start, count, capacity])
        }
        guard count <= capacity else {
            throw EngineError.cacheCapacityExceeded(requested: count, capacity: capacity)
        }
    }
}
