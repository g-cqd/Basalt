public import BasaltCore
import Metal

/// The host-side append/read methods a caller that is not a compiled region uses; neither is on the decode path, so neither is optimised.
extension MetalKeyValueCache: ChannelMajorFP16KeyValueSink {
    public func append(
        keys: TensorView, values: TensorView, layer: Int, tokenCount: Int
    ) throws(EngineError) {
        try validate(layer: layer, head: 0)
        try requireRecurrentStateIntact()
        let heads = shape.keyValueHeadCount
        guard tokenCount > 0, keys.elementCount == values.elementCount,
            keys.elementCount % (tokenCount * heads) == 0
        else {
            let expected = tokenCount * heads * shape.headDimension
            throw EngineError.shapeMismatch(
                expected: [expected],
                actual: [keys.elementCount == values.elementCount ? keys.elementCount : values.elementCount])
        }
        let layerDim = keys.elementCount / (tokenCount * heads)
        guard layerDim > 0, layerDim <= shape.headDimension else {
            throw EngineError.shapeMismatch(
                expected: [tokenCount * heads * shape.headDimension],
                actual: [keys.elementCount])
        }
        if kiviOffsets != nil || tqOffsets != nil, layerDim != shape.headDimension {
            throw EngineError.shapeMismatch(
                expected: [tokenCount * heads * shape.headDimension],
                actual: [keys.elementCount])
        }
        let plan = try plan(layer: layer, tokenCount: tokenCount)
        let keyValues = try keys.materialisedFloat32()
        let valueValues = try values.materialisedFloat32()
        if let kiviOffsets {
            MetalKIVILayout.scatter(
                keys: keyValues, values: valueValues,
                into: MetalKIVILayout.Buffers(
                    shape: shape, offsets: kiviOffsets, keys: planes.keys, values: planes.values),
                span: KeyValueRingSpan(layer: layer, start: plan.slot, count: tokenCount))
        } else if let tqOffsets {
            MetalTurboQuantLayout.scatter(
                keys: keyValues, values: valueValues,
                into: MetalTurboQuantLayout.Buffers(
                    shape: shape, offsets: tqOffsets, keys: planes.keys, values: planes.values),
                span: KeyValueRingSpan(layer: layer, start: plan.slot, count: tokenCount))
        } else {
            let span = KeyValueRingSpan(layer: layer, start: plan.slot, count: tokenCount)
            switch elementType {
                case .float16:
                    scatter(
                        keyValues, valueValues, as: Float16.self, span: span,
                        layerDimension: layerDim)
                default:
                    scatter(
                        keyValues, valueValues, as: Float.self, span: span,
                        layerDimension: layerDim)
            }
        }
        commit(layer: layer, tokenCount: tokenCount)
    }

    /// Fast direct FP16 scatter from ANE channel-major `[kvDim, stride]` (`c * stride + t`) straight
    /// into `MetalKeyValueCache`'s shared unified-memory `MTLBuffer` planes (`Float16` or `Float32`)
    /// without intermediate FP32 conversion or `TensorView` materialization!
    public func appendFromChannelMajorFP16(
        keys: [Float16],
        values: [Float16],
        layer: Int,
        tokenCount: Int,
        channelStride: Int
    ) throws(EngineError) {
        try validate(layer: layer, head: 0)
        try requireRecurrentStateIntact()
        let heads = shape.keyValueHeadCount
        let dim = shape.headDimension
        let kvDim = heads * dim
        guard tokenCount >= 0, channelStride >= tokenCount,
            keys.count >= kvDim * channelStride, values.count >= kvDim * channelStride
        else {
            throw EngineError.shapeMismatch(
                expected: [kvDim * channelStride], actual: [Swift.min(keys.count, values.count)])
        }
        let plan = try plan(layer: layer, tokenCount: tokenCount)
        if let kiviOffsets {
            var kf = [Float](repeating: 0, count: tokenCount * kvDim)
            var vf = [Float](repeating: 0, count: tokenCount * kvDim)
            for t in 0 ..< tokenCount {
                let row = t * kvDim
                for c in 0 ..< kvDim {
                    kf[row + c] = Float(keys[c * channelStride + t])
                    vf[row + c] = Float(values[c * channelStride + t])
                }
            }
            MetalKIVILayout.scatter(
                keys: kf, values: vf,
                into: MetalKIVILayout.Buffers(
                    shape: shape, offsets: kiviOffsets, keys: planes.keys, values: planes.values),
                span: KeyValueRingSpan(layer: layer, start: plan.slot, count: tokenCount))
        } else if let tqOffsets {
            var kf = [Float](repeating: 0, count: tokenCount * kvDim)
            var vf = [Float](repeating: 0, count: tokenCount * kvDim)
            for t in 0 ..< tokenCount {
                let row = t * kvDim
                for c in 0 ..< kvDim {
                    kf[row + c] = Float(keys[c * channelStride + t])
                    vf[row + c] = Float(values[c * channelStride + t])
                }
            }
            MetalTurboQuantLayout.scatter(
                keys: kf, values: vf,
                into: MetalTurboQuantLayout.Buffers(
                    shape: shape, offsets: tqOffsets, keys: planes.keys, values: planes.values),
                span: KeyValueRingSpan(layer: layer, start: plan.slot, count: tokenCount))
        } else if elementType == .float16 {
            let cap = shape.capacity(ofLayer: layer)
            unsafe withPlanes(as: Float16.self) { keyStore, valueStore in
                for t in 0 ..< tokenCount {
                    let slot = (plan.slot + t) % cap
                    for h in 0 ..< heads {
                        let base = offset(layer: layer, head: h, slot: slot)
                        let cBase = h * dim
                        for e in 0 ..< dim {
                            let srcIdx = (cBase + e) * channelStride + t
                            unsafe keyStore[base + e] = keys[srcIdx]
                            unsafe valueStore[base + e] = values[srcIdx]
                        }
                    }
                }
            }
        } else {
            let cap = shape.capacity(ofLayer: layer)
            unsafe withPlanes(as: Float.self) { keyStore, valueStore in
                for t in 0 ..< tokenCount {
                    let slot = (plan.slot + t) % cap
                    for h in 0 ..< heads {
                        let base = offset(layer: layer, head: h, slot: slot)
                        let cBase = h * dim
                        for e in 0 ..< dim {
                            let srcIdx = (cBase + e) * channelStride + t
                            unsafe keyStore[base + e] = Float(keys[srcIdx])
                            unsafe valueStore[base + e] = Float(values[srcIdx])
                        }
                    }
                }
            }
        }
        commit(layer: layer, tokenCount: tokenCount)
    }

    /// Values are transposed here from the position-major storage layout into the element-major layout the protocol promises; keys come out as stored.
    public func read(
        _ plane: KeyValuePlane, layer: Int, head: Int, into destination: inout MutableTensor
    ) throws(EngineError) {
        try validate(layer: layer, head: head)
        guard destination.dataType == .float32 else {
            throw EngineError.unsupportedQuantisation(
                "key/value cache reads into f32, not \(destination.dataType.rawValue)")
        }
        let resident = length(ofLayer: layer)
        guard resident > 0 else { return }
        let destDim: Int
        if destination.elementCount >= resident * shape.headDimension {
            destDim = shape.headDimension
        } else if destination.elementCount % resident == 0 {
            let inferred = destination.elementCount / resident
            guard inferred > 0, inferred <= shape.headDimension, kiviOffsets == nil, tqOffsets == nil else {
                throw EngineError.shapeMismatch(
                    expected: [resident * shape.headDimension], actual: [destination.elementCount])
            }
            destDim = inferred
        } else {
            throw EngineError.shapeMismatch(
                expected: [resident * shape.headDimension], actual: [destination.elementCount])
        }
        let window = KeyValueRingWindow(
            layer: layer, head: head, start: oldestSlot(ofLayer: layer, resident: resident),
            length: resident)
        if let kiviOffsets {
            MetalKIVILayout.gather(
                plane,
                from: MetalKIVILayout.Buffers(
                    shape: shape, offsets: kiviOffsets, keys: planes.keys, values: planes.values),
                window: window, into: &destination)
        } else if let tqOffsets {
            MetalTurboQuantLayout.gather(
                plane,
                from: MetalTurboQuantLayout.Buffers(
                    shape: shape, offsets: tqOffsets, keys: planes.keys, values: planes.values),
                window: window, into: &destination)
        } else {
            switch elementType {
                case .float16:
                    gather(
                        plane, as: Float16.self, window: window, layerDimension: destDim,
                        into: &destination)
                default:
                    gather(
                        plane, as: Float.self, window: window, layerDimension: destDim,
                        into: &destination)
            }
        }
    }

    private func oldestSlot(ofLayer layer: Int, resident: Int) -> Int {
        let cap = shape.capacity(ofLayer: layer)
        return (nextSlot(ofLayer: layer) + cap - resident) % cap
    }

    /// Both planes share one offset — the benefit of storing values position-major: one index expression, two stores.
    private func scatter<Element: BinaryFloatingPoint>(
        _ keys: [Float], _ values: [Float], as: Element.Type, span: KeyValueRingSpan,
        layerDimension: Int
    ) {
        let heads = shape.keyValueHeadCount
        let width = heads * layerDimension
        let cap = shape.capacity(ofLayer: span.layer)
        unsafe withPlanes(as: Element.self) { keyStore, valueStore in
            for token in 0 ..< span.count {
                let slot = (span.start + token) % cap
                for head in 0 ..< heads {
                    let base = offset(layer: span.layer, head: head, slot: slot)
                    let source = token * width + head * layerDimension
                    for element in 0 ..< layerDimension {
                        unsafe keyStore[base + element] = Element(keys[source + element])
                        unsafe valueStore[base + element] = Element(values[source + element])
                    }
                }
            }
        }
    }

    private func gather<Element: BinaryFloatingPoint>(
        _ plane: KeyValuePlane, as: Element.Type, window: KeyValueRingWindow,
        layerDimension: Int, into destination: inout MutableTensor
    ) {
        let (layer, head, start, length) = (window.layer, window.head, window.start, window.length)
        let capacity = shape.capacity(ofLayer: layer)
        unsafe withPlanes(as: Element.self) { keyStore, valueStore in
            let source = unsafe plane == .keys ? keyStore : valueStore
            destination.withMutableSpan(of: Float.self) { out in
                for position in 0 ..< length {
                    let base = offset(
                        layer: layer, head: head, slot: (start + position) % capacity)
                    for element in 0 ..< layerDimension {
                        let value = Float(unsafe source[base + element])
                        switch plane {
                            // [position][element], as stored.
                            case .keys: out[position * layerDimension + element] = value
                            // [element][position], per the protocol.
                            case .values: out[element * length + position] = value
                        }
                    }
                }
            }
        }
    }

    /// The one unsafe seam in this file: storageModeShared aliases GPU memory directly, and every caller here runs under the cache's lock or after waitUntilCompleted, so nothing races a kernel.
    private func withPlanes<Element, R>(
        as: Element.Type,
        _ body: (
            UnsafeMutableBufferPointer<Element>,
            UnsafeMutableBufferPointer<Element>
        ) -> R
    ) -> R {
        let count = planes.keys.length / MemoryLayout<Element>.stride
        let keyStore = unsafe planes.keys.contents().bindMemory(to: Element.self, capacity: count)
        let valueStore = unsafe planes.values.contents()
            .bindMemory(to: Element.self, capacity: count)
        return unsafe body(
            UnsafeMutableBufferPointer(start: keyStore, count: count),
            UnsafeMutableBufferPointer(start: valueStore, count: count))
    }
}
