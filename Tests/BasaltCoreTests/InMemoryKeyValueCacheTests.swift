import Testing

@testable import BasaltCore

/// The cache is the largest thing a decode step reads, so every one of these
/// tests is really about one of two properties: that a position written is the
/// position read back, and that the footprint never moves. The rest is
/// arithmetic on ring indices, which is exactly where an off-by-one hides.
@Suite("In-memory key/value cache")
struct InMemoryKeyValueCacheTests {
    // MARK: - Fixtures

    private func shape(
        layers: Int = 2, keyValueHeads: Int = 2, headDimension: Int = 4, capacity: Int = 8,
        eviction: KeyValueCacheEviction = .refuse
    ) throws -> KeyValueCacheShape {
        try KeyValueCacheShape(
            layerCount: layers, keyValueHeadCount: keyValueHeads,
            headDimension: headDimension, capacity: capacity, eviction: eviction,
            budgetBytes: .max)
    }

    /// One step's keys or values, laid out as the projections produce them:
    /// `tokenCount` rows of `keyValueHeads * headDimension`.
    ///
    /// Every element is distinct and derived from its coordinates, so a read
    /// that lands one slot or one head away is visible in the value rather than
    /// only in a norm. Every element is also a whole number below 2048, which
    /// fp16 stores exactly — so a round trip that comes back changed is a
    /// layout bug and not the storage precision.
    private func step(
        tokenCount: Int, shape: KeyValueCacheShape, base: Float
    ) throws -> TensorView {
        let width = shape.keyValueHeadCount * shape.headDimension
        var tensor = MutableTensor(
            dataType: .float32, shape: try TensorShape([width, tokenCount]))
        tensor.withMutableSpan(of: Float.self) { destination in
            for token in 0 ..< tokenCount {
                for head in 0 ..< shape.keyValueHeadCount {
                    for element in 0 ..< shape.headDimension {
                        destination[token * width + head * shape.headDimension + element] =
                            base + Float(token) * 100 + Float(head) * 10 + Float(element)
                    }
                }
            }
        }
        return try tensor.view()
    }

    private func readKeys(
        _ cache: some KeyValueCache, layer: Int, head: Int
    ) throws -> [Float] {
        var scratch = MutableTensor(
            dataType: .float32,
            shape: try TensorShape([cache.shape.headDimension, cache.shape.capacity]))
        try cache.read(.keys, layer: layer, head: head, into: &scratch)
        let length = cache.length(ofLayer: layer)
        return Array(try scratch.toFloat32Array().prefix(length * cache.shape.headDimension))
    }

    private func readValues(
        _ cache: some KeyValueCache, layer: Int, head: Int
    ) throws -> [Float] {
        var scratch = MutableTensor(
            dataType: .float32,
            shape: try TensorShape([cache.shape.capacity, cache.shape.headDimension]))
        try cache.read(.values, layer: layer, head: head, into: &scratch)
        let length = cache.length(ofLayer: layer)
        return Array(try scratch.toFloat32Array().prefix(length * cache.shape.headDimension))
    }

    // MARK: - Round trip

    @Test(arguments: [1, 2, 4]) func `what was appended is what is read, at every head count`(
        keyValueHeads: Int
    ) throws {
        // Multi-query (1), grouped (2 against 4 query heads), and multi-head
        // (4). The cache stores key/value heads and nothing else, so these are
        // the three shapes it has to be right for.
        let shape = try shape(keyValueHeads: keyValueHeads, headDimension: 3, capacity: 6)
        let sut = try InMemoryKeyValueCache(shape: shape)
        let keys = try step(tokenCount: 2, shape: shape, base: 100)
        let values = try step(tokenCount: 2, shape: shape, base: 1000)
        try sut.append(keys: keys, values: values, layer: 0, tokenCount: 2)

        #expect(sut.length(ofLayer: 0) == 2)
        for head in 0 ..< keyValueHeads {
            // Keys come back position-major: position 0's row, then position 1's.
            #expect(
                try readKeys(sut, layer: 0, head: head) == [
                    100 + Float(head) * 10 + 0, 100 + Float(head) * 10 + 1,
                    100 + Float(head) * 10 + 2,
                    200 + Float(head) * 10 + 0, 200 + Float(head) * 10 + 1,
                    200 + Float(head) * 10 + 2
                ])
            // Values come back dimension-major: element 0 across both
            // positions, then element 1. That is the layout the reduction
            // contracts over, and storing it any other way would put a
            // transpose in the hot path.
            #expect(
                try readValues(sut, layer: 0, head: head) == [
                    1000 + Float(head) * 10 + 0, 1100 + Float(head) * 10 + 0,
                    1000 + Float(head) * 10 + 1, 1100 + Float(head) * 10 + 1,
                    1000 + Float(head) * 10 + 2, 1100 + Float(head) * 10 + 2
                ])
        }
    }

    @Test func `layers do not see each other`() throws {
        let shape = try shape(layers: 3, keyValueHeads: 1, headDimension: 2, capacity: 4)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try sut.append(
            keys: try step(tokenCount: 1, shape: shape, base: 10),
            values: try step(tokenCount: 1, shape: shape, base: 20), layer: 1, tokenCount: 1)

        #expect(sut.length(ofLayer: 0) == 0)
        #expect(sut.length(ofLayer: 1) == 1)
        #expect(sut.length(ofLayer: 2) == 0)
        #expect(try readKeys(sut, layer: 1, head: 0) == [10, 11])
        #expect(try readKeys(sut, layer: 0, head: 0).isEmpty)
    }

    @Test func `a read before any append is empty rather than stale`() throws {
        // Zero length is a legal state — it is the state every generation
        // starts in — and it must produce no elements rather than whatever the
        // preallocation happens to hold.
        let sut = try InMemoryKeyValueCache(shape: try shape())
        #expect(sut.length(ofLayer: 0) == 0)
        #expect(try readKeys(sut, layer: 0, head: 0).isEmpty)
        #expect(try readValues(sut, layer: 0, head: 0).isEmpty)
        #expect(sut.bytesReadPerToken == 0)
    }

    // MARK: - Boundaries

    @Test func `the last slot is writable and readable`() throws {
        // The off-by-one that costs the final token of a context: a cache that
        // refuses at `capacity` instead of at `capacity + 1`, or that reads
        // `count - 1` rows.
        let shape = try shape(layers: 1, keyValueHeads: 1, headDimension: 1, capacity: 4)
        let sut = try InMemoryKeyValueCache(shape: shape)
        for token in 0 ..< 4 {
            try sut.append(
                keys: try step(tokenCount: 1, shape: shape, base: Float(token)),
                values: try step(tokenCount: 1, shape: shape, base: Float(token) + 50),
                layer: 0, tokenCount: 1)
        }
        #expect(sut.length(ofLayer: 0) == 4)
        #expect(try readKeys(sut, layer: 0, head: 0) == [0, 1, 2, 3])
        #expect(try readValues(sut, layer: 0, head: 0) == [50, 51, 52, 53])
    }

    @Test func `a step that exactly fills the cache is accepted, one more is not`() throws {
        let shape = try shape(layers: 1, keyValueHeads: 1, headDimension: 2, capacity: 4)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try sut.append(
            keys: try step(tokenCount: 4, shape: shape, base: 0),
            values: try step(tokenCount: 4, shape: shape, base: 0), layer: 0, tokenCount: 4)
        #expect(sut.length(ofLayer: 0) == 4)

        #expect(throws: EngineError.cacheCapacityExceeded(requested: 5, capacity: 4)) {
            try sut.append(
                keys: try step(tokenCount: 1, shape: shape, base: 0),
                values: try step(tokenCount: 1, shape: shape, base: 0), layer: 0, tokenCount: 1)
        }
        // A refusal leaves the cache exactly as it was; a partially applied
        // append would poison every later token.
        #expect(sut.length(ofLayer: 0) == 4)
    }

    @Test func `a step larger than capacity is refused whatever the policy`() throws {
        // A rolling window can drop old positions, but it cannot make room for
        // a step that would not fit even in an empty cache.
        let shape = try shape(
            layers: 1, keyValueHeads: 1, headDimension: 2, capacity: 4, eviction: .slidingWindow)
        let sut = try InMemoryKeyValueCache(shape: shape)
        #expect(throws: EngineError.cacheCapacityExceeded(requested: 5, capacity: 4)) {
            try sut.append(
                keys: try step(tokenCount: 5, shape: shape, base: 0),
                values: try step(tokenCount: 5, shape: shape, base: 0), layer: 0, tokenCount: 5)
        }
    }

    // MARK: - Eviction

    @Test func `a sliding window keeps the newest capacity positions, oldest first`() throws {
        // The policy stated as an assertion: after six tokens into a cache of
        // four, positions 0 and 1 are gone and the read starts at 2. The ring
        // has wrapped, so this is also the wraparound test — a read that
        // forgot to split at the seam would come back rotated.
        let shape = try shape(
            layers: 1, keyValueHeads: 1, headDimension: 1, capacity: 4, eviction: .slidingWindow)
        let sut = try InMemoryKeyValueCache(shape: shape)
        for token in 0 ..< 6 {
            try sut.append(
                keys: try step(tokenCount: 1, shape: shape, base: Float(token)),
                values: try step(tokenCount: 1, shape: shape, base: Float(token) + 50),
                layer: 0, tokenCount: 1)
        }
        #expect(sut.length(ofLayer: 0) == 4)
        #expect(sut.evictedCount(ofLayer: 0) == 2)
        #expect(try readKeys(sut, layer: 0, head: 0) == [2, 3, 4, 5])
        #expect(try readValues(sut, layer: 0, head: 0) == [52, 53, 54, 55])
    }

    @Test func `a multi-token step that straddles the wrap still reads in order`() throws {
        // The harder wraparound: the seam falls inside one append rather than
        // between two.
        let shape = try shape(
            layers: 1, keyValueHeads: 2, headDimension: 2, capacity: 4, eviction: .slidingWindow)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try sut.append(
            keys: try step(tokenCount: 3, shape: shape, base: 0),
            values: try step(tokenCount: 3, shape: shape, base: 0), layer: 0, tokenCount: 3)
        try sut.append(
            keys: try step(tokenCount: 3, shape: shape, base: 1),
            values: try step(tokenCount: 3, shape: shape, base: 1), layer: 0, tokenCount: 3)

        #expect(sut.length(ofLayer: 0) == 4)
        #expect(sut.evictedCount(ofLayer: 0) == 2)
        // Resident: the third token of the first step, then all three of the
        // second. Head 0, element 0 of each.
        #expect(try readKeys(sut, layer: 0, head: 0) == [200, 201, 1, 2, 101, 102, 201, 202])
    }

    @Test func `eviction does not renumber what is left`() throws {
        // Positions carry their rotary embedding from before they were cached,
        // so a window that slid must still report how many it dropped or the
        // caller cannot say which absolute positions it holds.
        let shape = try shape(
            layers: 1, keyValueHeads: 1, headDimension: 1, capacity: 2, eviction: .slidingWindow)
        let sut = try InMemoryKeyValueCache(shape: shape)
        for token in 0 ..< 5 {
            try sut.append(
                keys: try step(tokenCount: 1, shape: shape, base: Float(token)),
                values: try step(tokenCount: 1, shape: shape, base: Float(token)),
                layer: 0, tokenCount: 1)
        }
        #expect(sut.evictedCount(ofLayer: 0) == 3)
        #expect(sut.length(ofLayer: 0) == 2)
        #expect(try readKeys(sut, layer: 0, head: 0) == [3, 4])
    }

    @Test func `resetting empties the cache without giving the memory back`() throws {
        let shape = try shape(layers: 1, keyValueHeads: 1, headDimension: 1, capacity: 4)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try sut.append(
            keys: try step(tokenCount: 3, shape: shape, base: 7),
            values: try step(tokenCount: 3, shape: shape, base: 7), layer: 0, tokenCount: 3)
        sut.reset()
        #expect(sut.length(ofLayer: 0) == 0)
        #expect(sut.evictedCount(ofLayer: 0) == 0)
        #expect(try readKeys(sut, layer: 0, head: 0).isEmpty)
        // The whole point of preallocating: a new conversation must not
        // reallocate 4 GB, so the footprint after a reset is the footprint
        // before it.
        #expect(sut.residentByteCount == shape.byteCount)
    }

    // MARK: - Accounting

    @Test func `bytes per token is what a read actually moves`() throws {
        // The number the roofline consumes, checked against the number of
        // elements a read produces rather than against the formula that
        // produced it.
        let shape = try shape(layers: 4, keyValueHeads: 2, headDimension: 8, capacity: 16)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try sut.append(
            keys: try step(tokenCount: 5, shape: shape, base: 0),
            values: try step(tokenCount: 5, shape: shape, base: 0), layer: 0, tokenCount: 5)

        var elementsRead = 0
        for head in 0 ..< shape.keyValueHeadCount {
            elementsRead += try readKeys(sut, layer: 0, head: head).count
            elementsRead += try readValues(sut, layer: 0, head: head).count
        }
        #expect(elementsRead * 2 == shape.bytesReadPerLayer(length: 5))
        // Only layer 0 has anything in it, so the whole-cache figure is what a
        // decode step would read once every layer is filled.
        #expect(shape.bytesRead(length: 5) == 4 * shape.bytesReadPerLayer(length: 5))
    }

    @Test func `the same appends give the same reads`() throws {
        // Determinism, asserted across two independently constructed caches:
        // the storage is preallocated and reused, so a read that depended on
        // what a previous generation left behind would show up here.
        let shape = try shape(
            layers: 2, keyValueHeads: 2, headDimension: 4, capacity: 5, eviction: .slidingWindow)
        func run() throws -> [Float] {
            let cache = try InMemoryKeyValueCache(shape: shape)
            for token in 0 ..< 7 {
                try cache.append(
                    keys: try step(tokenCount: 1, shape: shape, base: Float(token) * 3),
                    values: try step(tokenCount: 1, shape: shape, base: Float(token) * 7),
                    layer: 1, tokenCount: 1)
            }
            var all: [Float] = []
            for head in 0 ..< shape.keyValueHeadCount {
                all += try readKeys(cache, layer: 1, head: head)
                all += try readValues(cache, layer: 1, head: head)
            }
            return all
        }
        #expect(try run() == (try run()))
    }

    @Test func `fp16 storage is the baseline, and it rounds`() throws {
        // Stated rather than left to be discovered. The cache stores what the
        // accelerator's region boundary accepts, which costs about three decimal
        // digits — irrelevant against the attention softmax that consumes it,
        // and not irrelevant to anyone comparing two runs element by element.
        let shape = try shape(layers: 1, keyValueHeads: 1, headDimension: 1, capacity: 2)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try sut.append(
            keys: try step(tokenCount: 1, shape: shape, base: 2101),
            values: try step(tokenCount: 1, shape: shape, base: 2101),
            layer: 0, tokenCount: 1)
        let read = try readKeys(sut, layer: 0, head: 0)
        #expect(read == [Float(Float16(2101))])
        #expect(read != [2101])

        // fp32 storage is offered for exactly the case where that matters.
        let exact = try InMemoryKeyValueCache(
            shape: try KeyValueCacheShape(
                layerCount: 1, keyValueHeadCount: 1, headDimension: 1, capacity: 2,
                storage: .none(.float32), budgetBytes: .max))
        try exact.append(
            keys: try step(tokenCount: 1, shape: shape, base: 2101),
            values: try step(tokenCount: 1, shape: shape, base: 2101),
            layer: 0, tokenCount: 1)
        #expect(try readKeys(exact, layer: 0, head: 0) == [2101])
    }

    // MARK: - Refusals

    @Test func `a step whose width is not the cache's is refused`() throws {
        let shape = try shape(layers: 1, keyValueHeads: 2, headDimension: 4, capacity: 4)
        let wider = try KeyValueCacheShape(
            layerCount: 1, keyValueHeadCount: 3, headDimension: 4, capacity: 4, budgetBytes: .max)
        let sut = try InMemoryKeyValueCache(shape: shape)
        #expect(throws: EngineError.shapeMismatch(expected: [8], actual: [12])) {
            try sut.append(
                keys: try step(tokenCount: 1, shape: wider, base: 0),
                values: try step(tokenCount: 1, shape: wider, base: 0), layer: 0, tokenCount: 1)
        }
    }

    @Test func `a layer or head outside the cache is refused, not clamped`() throws {
        let shape = try shape(layers: 2, keyValueHeads: 2, headDimension: 2, capacity: 4)
        let sut = try InMemoryKeyValueCache(shape: shape)
        var scratch = MutableTensor(dataType: .float32, shape: try TensorShape([2, 4]))
        #expect(throws: EngineError.shapeMismatch(expected: [2, 2], actual: [2, 0])) {
            try sut.read(.keys, layer: 2, head: 0, into: &scratch)
        }
        #expect(throws: EngineError.shapeMismatch(expected: [2, 2], actual: [1, 2])) {
            try sut.read(.keys, layer: 1, head: 2, into: &scratch)
        }
        #expect(throws: EngineError.shapeMismatch(expected: [2, 2], actual: [7, 0])) {
            try sut.append(
                keys: try step(tokenCount: 1, shape: shape, base: 0),
                values: try step(tokenCount: 1, shape: shape, base: 0), layer: 7, tokenCount: 1)
        }
    }

    @Test func `a destination too small for the read is refused rather than truncated`() throws {
        let shape = try shape(layers: 1, keyValueHeads: 1, headDimension: 4, capacity: 8)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try sut.append(
            keys: try step(tokenCount: 3, shape: shape, base: 0),
            values: try step(tokenCount: 3, shape: shape, base: 0), layer: 0, tokenCount: 3)
        var tooSmall = MutableTensor(dataType: .float32, shape: try TensorShape([4, 2]))
        #expect(throws: EngineError.shapeMismatch(expected: [12], actual: [8])) {
            try sut.read(.keys, layer: 0, head: 0, into: &tooSmall)
        }
    }

    @Test func `a packing this cache does not store is refused by name`() throws {
        // The packing abstraction carries the intent, so an unimplemented layout
        // is a refusal naming itself rather than a silent substitution. `q8_0`
        // is stored — see the int8 suite — and the block packings are not: a
        // super-block spanning 256 elements cannot address one position of one
        // head without decoding its neighbours.
        let unimplemented = try KeyValueCacheShape(
            layerCount: 1, keyValueHeadCount: 1, headDimension: 256, capacity: 8,
            storage: .q4_K, budgetBytes: .max)
        #expect(throws: EngineError.unsupportedQuantisation("key/value cache storage q4_K")) {
            try InMemoryKeyValueCache(shape: unimplemented)
        }
    }
}
