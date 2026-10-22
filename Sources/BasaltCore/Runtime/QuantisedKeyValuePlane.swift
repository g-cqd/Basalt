/// int8 storage for one key/value plane, grouped along the element axis (never across positions), so an append never re-rounds an already-written group.
struct QuantisedKeyValuePlane: Sendable {
    let groupSize: Int

    /// Exact: `KeyValueCacheShape` refuses a head width that isn't a whole number of blocks, so this division never truncates.
    let groupsPerHead: Int

    private let shape: KeyValueCacheShape

    /// 127, not 128: keeps the range symmetric so a masked/padded position dequantises to exactly zero; `Int8.min` is never produced.
    private static let maximumCode: Float = 127

    /// `shape` must carry `QuantisationScheme.q8_0`.
    init(shape: KeyValueCacheShape) {
        self.shape = shape
        self.groupSize = Swift.max(shape.storage.blockElementCount, 1)
        self.groupsPerHead = shape.headDimension / Swift.max(shape.storage.blockElementCount, 1)
    }

    var scaleElementCount: Int {
        groupsPerHead * shape.capacity * shape.keyValueHeadCount * shape.layerCount
    }

    /// Innermost first, mirroring `plane`'s own layout.
    func scaleShape(_ plane: KeyValuePlane) throws(EngineError) -> TensorShape {
        let outer = [shape.keyValueHeadCount, shape.layerCount]
        return switch plane {
            case .keys: try TensorShape([groupsPerHead, shape.capacity] + outer)
            case .values: try TensorShape([shape.capacity, groupsPerHead] + outer)
        }
    }

    /// Mirrors the unquantised layout's addressing exactly, so the ring arithmetic is shared rather than duplicated.
    private func dataIndex(
        _ plane: KeyValuePlane, base: Int, slot: Int, element: Int
    ) -> Int {
        switch plane {
            case .keys: (base * shape.capacity + slot) * shape.headDimension + element
            case .values: (base * shape.headDimension + element) * shape.capacity + slot
        }
    }

    private func scaleIndex(
        _ plane: KeyValuePlane, base: Int, slot: Int, group: Int
    ) -> Int {
        switch plane {
            case .keys: (base * shape.capacity + slot) * groupsPerHead + group
            case .values: (base * groupsPerHead + group) * shape.capacity + slot
        }
    }

    /// `source` is `tokenCount` rows of `kvHeads * headDim`, as the projections produce them.
    func scatter(
        _ source: [Float], plane: KeyValuePlane, into data: inout MutableTensor,
        scales: inout MutableTensor, span: KeyValueRingSpan
    ) {
        let (layer, tokenCount, startSlot) = (span.layer, span.count, span.start)
        let heads = shape.keyValueHeadCount
        let dimension = shape.headDimension
        let capacity = shape.capacity
        let width = heads * dimension
        data.withMutableSpan(of: Int8.self) { destination in
            scales.withMutableSpan(of: Float16.self) { scaleOut in
                for token in 0 ..< tokenCount {
                    let slot = (startSlot + token) % capacity
                    for head in 0 ..< heads {
                        let base = layer * heads + head
                        let row = token * width + head * dimension
                        for group in 0 ..< groupsPerHead {
                            let first = group * groupSize
                            var magnitude: Float = 0
                            for offset in 0 ..< groupSize {
                                magnitude = Swift.max(
                                    magnitude, Swift.abs(source[row + first + offset]))
                            }
                            // Rounded to fp16 before the reciprocal is taken, so the reciprocal matches the scale a read will actually apply.
                            let stored = Float16(magnitude / Self.maximumCode)
                            let scale = Float(stored)
                            // Zero scale (an all-zero group) maps to zero codes, so an unwritten/masked position reads back as exact zero.
                            let reciprocal = scale > 0 ? 1 / scale : 0
                            scaleOut[scaleIndex(plane, base: base, slot: slot, group: group)] =
                                stored
                            for offset in 0 ..< groupSize {
                                let element = first + offset
                                let code = (source[row + element] * reciprocal)
                                    .rounded(.toNearestOrAwayFromZero)
                                destination[
                                    dataIndex(plane, base: base, slot: slot, element: element)] =
                                    Int8(
                                        Swift.min(
                                            Swift.max(code, -Self.maximumCode), Self.maximumCode))
                            }
                        }
                    }
                }
            }
        }
    }

    /// Dequantises oldest-first, unwrapping the ring.
    func gather(
        _ data: MutableTensor, scales: MutableTensor, plane: KeyValuePlane,
        window: KeyValueRingWindow, into destination: inout MutableTensor
    ) {
        let (layer, head, start, length) = (window.layer, window.head, window.start, window.length)
        let dimension = shape.headDimension
        let capacity = shape.capacity
        let base = layer * shape.keyValueHeadCount + head
        data.withSpan(of: Int8.self) { source in
            scales.withSpan(of: Float16.self) { scaleIn in
                destination.withMutableSpan(of: Float.self) { out in
                    for position in 0 ..< length {
                        let slot = (start + position) % capacity
                        for element in 0 ..< dimension {
                            let scale = Float(
                                scaleIn[
                                    scaleIndex(
                                        plane, base: base, slot: slot,
                                        group: element / groupSize)])
                            let code = Float(
                                source[dataIndex(plane, base: base, slot: slot, element: element)])
                            let to =
                                switch plane {
                                    case .keys: position * dimension + element
                                    case .values: element * length + position
                                }
                            out[to] = code * scale
                        }
                    }
                }
            }
        }
    }
}
