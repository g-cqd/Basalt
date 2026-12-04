/// The existing uniform cache contract, retained as a specialization of DecoderCache. Existing
/// conformers keep their shape and operations; defaults supply the per-slot geometry interface.
/// Compiled providers retain this contract; host forward and streaming validate per-slot geometry.
/// Optional fast-path protocol adopted by device caches (`MetalKeyValueCache`) so fused ANE prefill
/// can scatter channel-major FP16 K/V directly into unified-memory GPU buffers without FP32 round-trips.
public protocol ChannelMajorFP16KeyValueSink: KeyValueCache {
    func appendFromChannelMajorFP16(
        keys: [Float16],
        values: [Float16],
        layer: Int,
        tokenCount: Int,
        channelStride: Int
    ) throws(EngineError)
}

public protocol KeyValueCache: DecoderCache {
    var shape: KeyValueCacheShape { get }
}

extension KeyValueCache {
    public var layerCount: Int { shape.layerCount }
    public var storage: QuantisationScheme { shape.storage }
    public var recurrentShape: RecurrentStateShape? { shape.recurrent }

    public func layerShape(at layer: Int) throws(EngineError) -> KeyValueLayerShape {
        guard layer >= 0, layer < shape.layerCount else {
            throw EngineError.shapeMismatch(expected: [shape.layerCount], actual: [layer])
        }
        return KeyValueLayerShape(uniform: shape)
    }

    public func eviction(ofLayer layer: Int) throws(EngineError) -> KeyValueCacheEviction {
        _ = try layerShape(at: layer)
        return shape.eviction
    }

    /// Drops the newest positions of every layer, keeping the oldest `length` — all-or-nothing (every layer checked before any layer changes), since layers left at different lengths would attend over different position counts.
    public func truncate(toLength length: Int) throws(EngineError) {
        let residents = (0 ..< shape.layerCount).map { self.length(ofLayer: $0) }
        for resident in residents {
            try KeyValueCacheTruncation.validate(
                keeping: length, resident: resident, evicted: 0, recurrentPosition: nil)
        }
        // Avoid even handing out mutable recurrent state for a no-op: device caches retain their batch snapshot.
        guard residents.contains(where: { $0 != length }) else { return }
        let position: Int?
        if shape.recurrent != nil, let rewinding = self as? any RecurrentStateRewinding {
            position = rewinding.statePosition
        } else {
            position = recurrentState?.consumedTokenCount
        }
        for layer in residents.indices {
            try KeyValueCacheTruncation.validate(
                keeping: length, resident: residents[layer],
                evicted: evictedCount(ofLayer: layer), recurrentPosition: position)
        }
        for layer in residents.indices {
            try truncate(toLength: length, layer: layer)
        }
    }

    /// Bytes this cache streams for one more token, at its current length (not the cache's total size).
    public var bytesReadPerToken: Int {
        shape.bytesRead(length: length(ofLayer: 0))
    }
}
