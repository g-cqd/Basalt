extension HostKeyValueStorage {
    /// Validated spans bound every product and index by the plane's checked byte count. In-place fields,
    /// not enum-associated tensor copies, keep Data's copy-on-write from copying an arena on each append.
    static func scatter<Element: BinaryFloatingPoint>(
        _ source: [Float], as: Element.Type, plane: KeyValuePlane, layer: KeyValueCachePlan.Layer,
        into tensor: inout MutableTensor, span: KeyValueRingSpan
    ) {
        let shape = layer.shape
        let dimension = plane == .keys ? shape.keyDimension : shape.valueDimension
        let byteOffset = plane == .keys ? layer.keyByteOffset : layer.valueByteOffset
        let offset = byteOffset / MemoryLayout<Element>.stride
        let heads = shape.keyValueHeadCount
        let capacity = shape.capacity
        let width = heads * dimension
        tensor.withMutableSpan(of: Element.self) { destination in
            for token in 0 ..< span.count {
                let slot = (span.start + token) % capacity
                for head in 0 ..< heads {
                    let base = offset + head * capacity * dimension
                    for element in 0 ..< dimension {
                        let index =
                            switch plane {
                                case .keys: base + slot * dimension + element
                                case .values: base + element * capacity + slot
                            }
                        destination[index] = Element(source[token * width + head * dimension + element])
                    }
                }
            }
        }
    }

    /// Two contiguous runs preserve the existing unwrapping arithmetic. Values contract over positions,
    /// not key width; their own dimension and byte offset are independent of the keys'.
    static func gather<Element: BinaryFloatingPoint>(
        _ tensor: MutableTensor, as: Element.Type, plane: KeyValuePlane, layer: KeyValueCachePlan.Layer,
        window: KeyValueRingWindow, into destination: inout MutableTensor
    ) {
        let dimension = plane == .keys ? layer.shape.keyDimension : layer.shape.valueDimension
        let byteOffset = plane == .keys ? layer.keyByteOffset : layer.valueByteOffset
        let capacity = layer.shape.capacity
        let base = byteOffset / MemoryLayout<Element>.stride + window.head * capacity * dimension
        let leading = Swift.min(window.length, capacity - window.start)
        let trailing = window.length - leading
        tensor.withSpan(of: Element.self) { source in
            destination.withMutableSpan(of: Float.self) { out in
                switch plane {
                    case .keys:
                        let oldest = base + window.start * dimension
                        for index in 0 ..< leading * dimension {
                            out[index] = Float(source[oldest + index])
                        }
                        let seam = leading * dimension
                        for index in 0 ..< trailing * dimension {
                            out[seam + index] = Float(source[base + index])
                        }
                    case .values:
                        for element in 0 ..< dimension {
                            let row = base + element * capacity
                            let column = element * window.length
                            for index in 0 ..< leading {
                                out[column + index] = Float(source[row + window.start + index])
                            }
                            for index in 0 ..< trailing {
                                out[column + leading + index] = Float(source[row + index])
                            }
                        }
                }
            }
        }
    }
}
