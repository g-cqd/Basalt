/// Preallocated host KV planes. Floating-point arenas consume per-layer spans, independent K/V widths
/// and capacities. Q8 and KIVI (4-bit / 2-bit asymmetric per-channel K + per-token V) use dedicated codecs.
struct HostKeyValueStorage: Sendable {
    let plan: KeyValueCachePlan
    private let quantised: QuantisedKeyValuePlane?
    private let kivi: KIVIKeyValueCodec?
    private var keys: MutableTensor
    private var values: MutableTensor
    private var keyScales: MutableTensor
    private var valueScales: MutableTensor
    private var keyResidual: MutableTensor
    private var keyOwners: MutableTensor

    init(plan: KeyValueCachePlan) throws(EngineError) {
        switch plan.storage {
            case .none(.float16), .none(.float32): break
            default:
                throw EngineError.unsupportedQuantisation("mixed host KV storage for \(plan.storage)")
        }
        try self.init(plan: plan, quantised: nil, kivi: nil)
    }

    init(shape: KeyValueCacheShape) throws(EngineError) {
        let quantised: QuantisedKeyValuePlane?
        let kivi: KIVIKeyValueCodec?
        switch shape.storage {
            case .none(.float16), .none(.float32):
                quantised = nil
                kivi = nil
            case .q8_0:
                quantised = QuantisedKeyValuePlane(shape: shape)
                kivi = nil
            case .kivi4:
                quantised = nil
                kivi = KIVIKeyValueCodec(shape: shape, bits: 4)
            case .kivi2:
                quantised = nil
                kivi = KIVIKeyValueCodec(shape: shape, bits: 2)
            default:
                throw EngineError.unsupportedQuantisation("key/value cache storage \(shape.storage)")
        }
        try self.init(plan: KeyValueCachePlan(uniform: shape), quantised: quantised, kivi: kivi)
    }

    private init(
        plan: KeyValueCachePlan, quantised: QuantisedKeyValuePlane?, kivi: KIVIKeyValueCodec?
    ) throws(EngineError) {
        self.plan = plan
        self.quantised = quantised
        self.kivi = kivi
        let empty = try TensorShape([0])
        if let kivi {
            self.keys = MutableTensor(
                dataType: .uint8, shape: try TensorShape([kivi.keyPackedByteCount]))
            self.values = MutableTensor(
                dataType: .uint8, shape: try TensorShape([kivi.valuePackedByteCount]))
            self.keyScales = MutableTensor(
                dataType: .float16, shape: try TensorShape([kivi.keyParamHalfCount]))
            self.valueScales = MutableTensor(
                dataType: .float16, shape: try TensorShape([kivi.valueParamHalfCount]))
            self.keyResidual = MutableTensor(
                dataType: .float16, shape: try TensorShape([kivi.keyResidualHalfCount]))
            var owners = MutableTensor(
                dataType: .int32, shape: try TensorShape([kivi.keyResidualOwnerCount]))
            owners.withMutableSpan(of: Int32.self) { span in
                for i in 0 ..< span.count { span[i] = -1 }
            }
            self.keyOwners = owners
            return
        }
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
        self.keys = MutableTensor(dataType: element, shape: try TensorShape([plan.keyByteCount / bytes * block]))
        self.values = MutableTensor(dataType: element, shape: try TensorShape([plan.valueByteCount / bytes * block]))
        self.keyScales = MutableTensor(dataType: .float16, shape: try quantised?.scaleShape(.keys) ?? empty)
        self.valueScales = MutableTensor(dataType: .float16, shape: try quantised?.scaleShape(.values) ?? empty)
        self.keyResidual = MutableTensor(dataType: .float16, shape: empty)
        self.keyOwners = MutableTensor(dataType: .int32, shape: empty)
    }

    var residentByteCount: Int {
        keys.bytes.count + values.bytes.count + keyScales.bytes.count + valueScales.bytes.count
            + keyResidual.bytes.count + keyOwners.bytes.count
    }

    mutating func reset() {
        guard kivi != nil else { return }
        keyOwners.withMutableSpan(of: Int32.self) { span in
            for i in 0 ..< span.count { span[i] = -1 }
        }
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
        if let kivi {
            kivi.scatterKeys(
                keys, into: &self.keys, params: &keyScales, residual: &keyResidual,
                owners: &keyOwners, span: span)
            kivi.scatterValues(values, into: &self.values, params: &valueScales, span: span)
            return
        }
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
        if let kivi {
            switch plane {
                case .keys:
                    kivi.gatherKeys(
                        keys, params: keyScales, residual: keyResidual, owners: keyOwners,
                        window: window, into: &destination)
                case .values:
                    kivi.gatherValues(values, params: valueScales, window: window, into: &destination)
            }
            return
        }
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
