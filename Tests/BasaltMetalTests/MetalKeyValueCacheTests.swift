import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// The device-resident cache against ``InMemoryKeyValueCache``, which stays the
/// oracle.
///
/// **The two differ in layout on purpose and must not differ in anything else.**
/// The host cache stores values element-major so its weighted sum walks
/// positions contiguously; this one stores them position-major so a simdgroup
/// can own a position and its lanes the elements. Every observable — what
/// ``KeyValueCache/read(_:layer:head:into:)`` hands back, what
/// ``KeyValueCache/length(ofLayer:)`` reports, where a rolling window's seam
/// falls — has to be identical anyway, and this suite is what says so.
///
/// The geometry is deliberately awkward for the same reason
/// `AttentionReductionTests` chooses awkward widths: a head 6 wide and a
/// capacity of 7 straddle every four-element group a vectorised copy would split
/// into, and a ring that wraps mid-step is the case an off-by-one in the seam
/// survives everywhere else.
@Suite("Device key/value cache")
struct MetalKeyValueCacheTests {
    private func shape(
        capacity: Int, storage: QuantisationScheme, eviction: KeyValueCacheEviction = .refuse,
        layers: Int = 2, heads: Int = 3, headDimension: Int = 6
    ) throws -> KeyValueCacheShape {
        try KeyValueCacheShape(
            layerCount: layers, keyValueHeadCount: heads, headDimension: headDimension,
            capacity: capacity, storage: storage, eviction: eviction, budgetBytes: 1 << 20)
    }

    /// One step's worth of keys or values, as a projection produces them.
    private func step(tokens: Int, heads: Int, headDimension: Int, seed: UInt64) throws
        -> TensorView
    {
        let values = GraphFixtures.values(count: tokens * heads * headDimension, seed: seed, scale: 3)
        var tensor = MutableTensor(
            dataType: .float32, shape: try TensorShape([heads * headDimension, tokens]))
        tensor.withMutableSpan(of: Float.self) { destination in
            for index in 0 ..< values.count { destination[index] = values[index] }
        }
        return try tensor.view(named: "step")
    }

    private func planes(
        of cache: any KeyValueCache, layer: Int, head: Int
    ) throws -> (keys: [Float], values: [Float]) {
        let length = cache.length(ofLayer: layer)
        var keys = MutableTensor(
            dataType: .float32, shape: try TensorShape([cache.shape.headDimension, length]))
        var values = MutableTensor(
            dataType: .float32, shape: try TensorShape([length, cache.shape.headDimension]))
        try cache.read(.keys, layer: layer, head: head, into: &keys)
        try cache.read(.values, layer: layer, head: head, into: &values)
        return (try keys.toFloat32Array(), try values.toFloat32Array())
    }

    @Test(arguments: [QuantisationScheme.none(.float32), .none(.float16)])
    func `a device cache reads back exactly what the host cache does`(
        storage: QuantisationScheme
    ) async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let geometry = try shape(capacity: 11, storage: storage)
        let host = try InMemoryKeyValueCache(shape: geometry)
        let device = try MetalKeyValueCache(shape: geometry, on: backend)

        // A prefill, then three single-token steps: the lengths 4, 5, 6 and 7 are
        // none of them multiples of four.
        var seed: UInt64 = 3
        for tokens in [4, 1, 1, 1] {
            for layer in 0 ..< geometry.layerCount {
                let keys = try step(
                    tokens: tokens, heads: geometry.keyValueHeadCount,
                    headDimension: geometry.headDimension, seed: seed)
                let values = try step(
                    tokens: tokens, heads: geometry.keyValueHeadCount,
                    headDimension: geometry.headDimension, seed: seed &+ 1000)
                try host.append(keys: keys, values: values, layer: layer, tokenCount: tokens)
                try device.append(keys: keys, values: values, layer: layer, tokenCount: tokens)
                seed &+= 1
            }
        }

        for layer in 0 ..< geometry.layerCount {
            #expect(device.length(ofLayer: layer) == host.length(ofLayer: layer))
            for head in 0 ..< geometry.keyValueHeadCount {
                let expected = try planes(of: host, layer: layer, head: head)
                let produced = try planes(of: device, layer: layer, head: head)
                #expect(
                    produced.keys == expected.keys,
                    "keys differ at layer \(layer) head \(head) in \(storage)")
                #expect(
                    produced.values == expected.values,
                    "values differ at layer \(layer) head \(head) in \(storage)")
            }
        }
    }

    @Test
    func `a rolling window puts its seam in the same place as the host cache`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        // Capacity 7 with steps of 3: the third step wraps, and the fourth starts
        // mid-ring, so the oldest resident position is never slot zero again.
        let geometry = try shape(
            capacity: 7, storage: .none(.float32), eviction: .slidingWindow, layers: 1)
        let host = try InMemoryKeyValueCache(shape: geometry)
        let device = try MetalKeyValueCache(shape: geometry, on: backend)

        for round in 0 ..< 4 {
            let keys = try step(
                tokens: 3, heads: geometry.keyValueHeadCount,
                headDimension: geometry.headDimension, seed: UInt64(round) &+ 20)
            let values = try step(
                tokens: 3, heads: geometry.keyValueHeadCount,
                headDimension: geometry.headDimension, seed: UInt64(round) &+ 90)
            try host.append(keys: keys, values: values, layer: 0, tokenCount: 3)
            try device.append(keys: keys, values: values, layer: 0, tokenCount: 3)

            #expect(device.length(ofLayer: 0) == host.length(ofLayer: 0))
            #expect(device.evictedCount(ofLayer: 0) == host.evictedCount(ofLayer: 0))
            for head in 0 ..< geometry.keyValueHeadCount {
                let expected = try planes(of: host, layer: 0, head: head)
                let produced = try planes(of: device, layer: 0, head: head)
                #expect(produced.keys == expected.keys, "round \(round), head \(head)")
                #expect(produced.values == expected.values, "round \(round), head \(head)")
            }
        }
    }

    @Test
    func `truncation makes the same positions unreachable in both caches`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let geometry = try shape(capacity: 9, storage: .none(.float32), layers: 1)
        let host = try InMemoryKeyValueCache(shape: geometry)
        let device = try MetalKeyValueCache(shape: geometry, on: backend)
        for round in 0 ..< 2 {
            let keys = try step(
                tokens: 3, heads: geometry.keyValueHeadCount,
                headDimension: geometry.headDimension, seed: UInt64(round) &+ 5)
            let values = try step(
                tokens: 3, heads: geometry.keyValueHeadCount,
                headDimension: geometry.headDimension, seed: UInt64(round) &+ 55)
            try host.append(keys: keys, values: values, layer: 0, tokenCount: 3)
            try device.append(keys: keys, values: values, layer: 0, tokenCount: 3)
        }
        try host.truncate(toLength: 4, layer: 0)
        try device.truncate(toLength: 4, layer: 0)

        #expect(device.length(ofLayer: 0) == 4)
        for head in 0 ..< geometry.keyValueHeadCount {
            let expected = try planes(of: host, layer: 0, head: head)
            let produced = try planes(of: device, layer: 0, head: head)
            #expect(produced.keys == expected.keys)
            #expect(produced.values == expected.values)
        }
        // Refused rather than clamped: a caller asking to keep more than exists
        // has lost track of its own accepted prefix.
        #expect(throws: EngineError.self) { try device.truncate(toLength: 5, layer: 0) }
    }

    @Test
    func `a quantised cache is refused by name rather than stored as something else`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        let geometry = try KeyValueCacheShape(
            layerCount: 1, keyValueHeadCount: 1, headDimension: 32, capacity: 8,
            storage: .q8_0, budgetBytes: 1 << 20)
        #expect(throws: EngineError.self) {
            _ = try MetalKeyValueCache(shape: geometry, on: backend)
        }
    }

    @Test
    func `the cache never reallocates`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let geometry = try shape(capacity: 8, storage: .none(.float16), layers: 1)
        let device = try MetalKeyValueCache(shape: geometry, on: backend)
        let before = device.residentByteCount
        for _ in 0 ..< 3 {
            let keys = try step(
                tokens: 2, heads: geometry.keyValueHeadCount,
                headDimension: geometry.headDimension, seed: 11)
            try device.append(keys: keys, values: keys, layer: 0, tokenCount: 2)
        }
        device.reset()
        #expect(device.residentByteCount == before)
        #expect(device.length(ofLayer: 0) == 0)
    }
}
