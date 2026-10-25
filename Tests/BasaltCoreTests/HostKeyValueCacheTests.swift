import Testing

@testable import BasaltCore

@Suite("Mixed host cache lifecycle")
struct HostKeyValueCacheTests {
    private func plan(recurrentBytes: Int = 0) throws -> KeyValueCachePlan {
        try KeyValueCachePlan(
            layers: [
                KeyValueLayerShape(keyValueHeadCount: 1, keyDimension: 2, valueDimension: 3, capacity: 3),
                KeyValueLayerShape(keyValueHeadCount: 2, keyDimension: 4, valueDimension: 2, capacity: 2)
            ], storage: .none(.float32), recurrentByteCount: recurrentBytes, budgetBytes: 4096)
    }

    private func tensor(_ values: [Float]) throws -> MutableTensor {
        var result = MutableTensor(dataType: .float32, shape: try TensorShape([values.count]))
        result.withMutableSpan(of: Float.self) { span in
            for index in values.indices { span[index] = values[index] }
        }
        return result
    }

    private func append(_ cache: some DecoderCache, step: Int, layer: Int) throws {
        let keys: [Float]
        let values: [Float]
        if layer == 0 {
            keys = [Float(step * 10 + 1), Float(step * 10 + 2)]
            values = (1 ... 3).map { Float(step * 100 + $0) }
        } else {
            keys = (1 ... 8).map { Float(step * 20 + $0) }
            values = (1 ... 4).map { Float(step * 200 + $0) }
        }
        try cache.append(keys: tensor(keys).view(), values: tensor(values).view(), layer: layer, tokenCount: 1)
    }

    private func read(_ cache: some DecoderCache, plane: KeyValuePlane, layer: Int, head: Int) throws -> [Float] {
        let shape = try cache.layerShape(at: layer)
        let width = plane == .keys ? shape.keyDimension : shape.valueDimension
        var result = MutableTensor(dataType: .float32, shape: try TensorShape([width * cache.length(ofLayer: layer)]))
        try cache.read(plane, layer: layer, head: head, into: &result)
        return try result.toFloat32Array()
    }

    @Test func `each slot wraps by its own capacity and preserves independent geometry`() throws {
        let cache = try HostKeyValueCache(plan: plan(), evictions: [.slidingWindow, .slidingWindow])
        #expect(cache.layerCount == 2)
        #expect(cache.residentByteCount == 156)
        #expect(cache.bytesReadPerToken == 0)
        try cache.requireEmptyForGeneration()
        for step in 0 ..< 5 {
            try append(cache, step: step, layer: 0)
            try append(cache, step: step, layer: 1)
        }
        #expect(cache.length(ofLayer: 0) == 3)
        #expect(cache.length(ofLayer: 1) == 2)
        #expect(cache.evictedCount(ofLayer: 0) == 2)
        #expect(cache.evictedCount(ofLayer: 1) == 3)
        #expect(cache.bytesReadPerToken == 156)
        #expect(try read(cache, plane: .keys, layer: 0, head: 0) == [21, 22, 31, 32, 41, 42])
        #expect(try read(cache, plane: .values, layer: 0, head: 0) == [201, 301, 401, 202, 302, 402, 203, 303, 403])
        #expect(try read(cache, plane: .keys, layer: 1, head: 1) == [65, 66, 67, 68, 85, 86, 87, 88])
        #expect(try read(cache, plane: .values, layer: 1, head: 1) == [603, 803, 604, 804])
        #expect(throws: EngineError.cacheNotEmpty) { try cache.requireEmptyForGeneration() }
    }

    @Test func `an absolute trim keeps different resident lengths at the same sequence end`() throws {
        let cache = try HostKeyValueCache(plan: plan(), evictions: [.slidingWindow, .slidingWindow])
        for step in 0 ..< 5 {
            try append(cache, step: step, layer: 0)
            try append(cache, step: step, layer: 1)
        }
        let interface: any DecoderCache = cache
        try interface.truncate(toPosition: 4)
        #expect(cache.length(ofLayer: 0) == 2)
        #expect(cache.length(ofLayer: 1) == 1)
        #expect(cache.evictedCount(ofLayer: 0) == 2)
        #expect(cache.evictedCount(ofLayer: 1) == 3)
        #expect(cache.bytesReadPerToken == 88)
        #expect(try read(cache, plane: .keys, layer: 0, head: 0) == [21, 22, 31, 32])
        #expect(try read(cache, plane: .values, layer: 1, head: 1) == [603, 604])
        try append(cache, step: 9, layer: 0)
        try append(cache, step: 9, layer: 1)
        #expect(try read(cache, plane: .keys, layer: 1, head: 1) == [65, 66, 67, 68, 185, 186, 187, 188])
    }

    @Test func `a trim below any evicted prefix refuses before an earlier layer changes`() throws {
        let cache = try HostKeyValueCache(plan: plan(), evictions: [.slidingWindow, .slidingWindow])
        for step in 0 ..< 5 {
            try append(cache, step: step, layer: 0)
            try append(cache, step: step, layer: 1)
        }
        #expect(throws: EngineError.self) { try cache.truncate(toPosition: 2) }
        #expect(cache.length(ofLayer: 0) == 3)
        #expect(cache.length(ofLayer: 1) == 2)
        #expect(try read(cache, plane: .keys, layer: 0, head: 0) == [21, 22, 31, 32, 41, 42])
    }

    @Test func `whole-forward capacity preflight checks each retention policy without mutation`() throws {
        let cache = try HostKeyValueCache(plan: plan(), evictions: [.slidingWindow, .refuse])
        for step in 0 ..< 2 {
            try append(cache, step: step, layer: 0)
            try append(cache, step: step, layer: 1)
        }
        #expect(throws: EngineError.cacheCapacityExceeded(requested: 3, capacity: 2)) {
            try cache.requireCapacity(for: 1, layerCount: 2)
        }
        #expect(cache.length(ofLayer: 0) == 2)
        #expect(cache.length(ofLayer: 1) == 2)
        #expect(throws: EngineError.self) { try cache.requireCapacity(for: .max, layerCount: 2) }
        #expect(throws: EngineError.self) { try cache.requireCapacity(for: 1, layerCount: 3) }
    }

    @Test func `reset makes stale ring bytes unreachable and permits exact reuse`() throws {
        let cache = try HostKeyValueCache(plan: plan(), evictions: [.slidingWindow, .slidingWindow])
        for step in 0 ..< 5 { try append(cache, step: step, layer: 1) }
        cache.reset()
        try cache.requireEmptyForGeneration()
        #expect(cache.residentByteCount == 156)
        #expect(cache.bytesReadPerToken == 0)
        #expect(cache.evictedCount(ofLayer: 1) == 0)
        #expect(try read(cache, plane: .keys, layer: 1, head: 1).isEmpty)
        try append(cache, step: 0, layer: 1)
        #expect(try read(cache, plane: .keys, layer: 1, head: 1) == [5, 6, 7, 8])
    }

    @Test func `recurrent reservations and policy counts are checked before allocation`() throws {
        #expect(throws: EngineError.self) { try HostKeyValueCache(plan: plan(), evictions: [.refuse]) }
        #expect(throws: EngineError.self) { try HostKeyValueCache(plan: plan(recurrentBytes: 40)) }
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: 2, keyHeadCount: 1, valueHeadCount: 1,
            keyHeadDimension: 2, valueHeadDimension: 2, valueHeadOrder: .tiled)
        let recurrent = RecurrentStateShape(geometry: geometry, layerCount: 1)
        let cache = try HostKeyValueCache(plan: plan(recurrentBytes: 40), recurrent: recurrent)
        for step in 0 ..< 2 {
            try append(cache, step: step, layer: 0)
            try append(cache, step: step, layer: 1)
        }
        cache.recurrentState?.advance(by: 2)
        #expect(throws: EngineError.self) { try cache.truncate(toPosition: 1) }
        #expect(cache.length(ofLayer: 0) == 2)
        cache.reset()
        try cache.requireEmptyForGeneration()
        #expect(cache.recurrentState?.consumedTokenCount == 0)
    }

    @Test func `recurrent only storage cannot pretend that truncating KV rewinds its history`() throws {
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: 2, keyHeadCount: 1, valueHeadCount: 1,
            keyHeadDimension: 2, valueHeadDimension: 2, valueHeadOrder: .tiled)
        let shape = RecurrentStateShape(geometry: geometry, layerCount: 1)
        let plan = try KeyValueCachePlan(layers: [], recurrentByteCount: 40, budgetBytes: 40)
        let cache = try HostKeyValueCache(plan: plan, recurrent: shape)
        cache.recurrentState?.advance(by: 3)
        try cache.truncate(toPosition: 3)
        #expect(throws: EngineError.self) { try cache.truncate(toPosition: 0) }
        #expect(throws: EngineError.cacheNotEmpty) { try cache.requireEmptyForGeneration() }
        cache.reset()
        try cache.truncate(toPosition: 0)
        try cache.requireEmptyForGeneration()
    }

    @Test func `the uniform Q8 facade retains its scale bytes and recurrent reservation`() throws {
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: 2, keyHeadCount: 1, valueHeadCount: 1,
            keyHeadDimension: 2, valueHeadDimension: 2, valueHeadOrder: .tiled)
        let recurrent = RecurrentStateShape(geometry: geometry, layerCount: 1)
        let shape = try KeyValueCacheShape(
            layerCount: 2, keyValueHeadCount: 2, headDimension: 32,
            capacity: 4, storage: .q8_0, recurrent: recurrent, budgetBytes: 1128)
        let cache = try InMemoryKeyValueCache(shape: shape)
        let plan = try KeyValueCachePlan(uniform: shape)
        #expect(cache.residentByteCount == 1088)
        #expect(plan.byteCount == 1128)
        #expect(cache.residentByteCount + plan.recurrentByteCount == plan.byteCount)
        #expect(cache.recurrentState?.shape == recurrent)
    }

    @Test func `a planned mixed Q8 footprint is not accepted as an implemented codec`() throws {
        let layer = try KeyValueLayerShape(keyValueHeadCount: 1, keyDimension: 32, valueDimension: 64, capacity: 2)
        let plan = try KeyValueCachePlan(layers: [layer], storage: .q8_0, budgetBytes: 1024)
        #expect(throws: EngineError.self) { try HostKeyValueCache(plan: plan) }
    }

    @Test func `the existing uniform interface supplies the generalized geometry contract`() throws {
        let shape = try KeyValueCacheShape(
            layerCount: 2, keyValueHeadCount: 1, headDimension: 4,
            capacity: 3, eviction: .slidingWindow, budgetBytes: 1024)
        let legacy = try InMemoryKeyValueCache(shape: shape)
        let cache: any DecoderCache = legacy
        #expect(cache.layerCount == 2)
        #expect(cache.storage == .none(.float16))
        #expect(try cache.layerShape(at: 1).keyDimension == 4)
        #expect(try cache.eviction(ofLayer: 1) == .slidingWindow)
        #expect(legacy.shape == shape)
        try cache.truncate(toPosition: 0)
    }
}
