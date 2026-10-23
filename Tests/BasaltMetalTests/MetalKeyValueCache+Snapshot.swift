import BasaltCore
import Testing

@testable import BasaltMetal

/// Everything a sequence leaves in a cache, as bit patterns: what two runs must agree on to have left the same state.
struct CacheSnapshot: Equatable {
    let lengths: [Int]
    let evicted: [Int]
    let consumed: Int?
    /// Every resident key and value plane, then every recurrent layer's convolution and delta state.
    let bits: [[UInt32]]
}

extension MetalKeyValueCache {
    func snapshot() throws -> CacheSnapshot {
        var bits: [[UInt32]] = []
        for layer in 0 ..< shape.layerCount {
            let length = length(ofLayer: layer)
            guard length > 0 else { continue }
            for head in 0 ..< shape.keyValueHeadCount {
                for plane in [KeyValuePlane.keys, .values] {
                    var tensor = MutableTensor(
                        dataType: .float32, shape: try TensorShape([shape.headDimension, length]))
                    try read(plane, layer: layer, head: head, into: &tensor)
                    bits.append(try tensor.toFloat32Array().map(\.bitPattern))
                }
            }
        }
        if let store = recurrentState {
            for slot in 0 ..< store.shape.layerCount {
                store.withState(ofRecurrentLayer: slot) { convolution, delta in
                    for tensor in [convolution, delta] {
                        bits.append(
                            tensor.withSpan(of: Float.self) { span in (0 ..< span.count).map { span[$0].bitPattern } })
                    }
                }
            }
        }
        return CacheSnapshot(
            lengths: (0 ..< shape.layerCount).map { length(ofLayer: $0) },
            evicted: (0 ..< shape.layerCount).map { evictedCount(ofLayer: $0) },
            consumed: recurrentState?.consumedTokenCount, bits: bits)
    }
}
