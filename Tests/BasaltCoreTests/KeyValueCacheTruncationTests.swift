import Testing

@testable import BasaltCore

/// Truncation is the operation speculation is built on, and it is one line of
/// modular arithmetic — which is exactly the kind of code that is wrong at
/// precisely one input. So every test here is a boundary: zero, full, one past
/// the end, and the seam of the ring.
///
/// The property under all of them: after truncating to `n`, the cache must be
/// indistinguishable from one that had only ever been given `n` positions.
/// Anything weaker and a rejected draft leaves a trace in the accepted prefix.
@Suite("Key/value cache truncation")
struct KeyValueCacheTruncationTests {
    // MARK: - Fixtures

    private func shape(
        layers: Int = 2, keyValueHeads: Int = 1, headDimension: Int = 2, capacity: Int = 8,
        eviction: KeyValueCacheEviction = .refuse
    ) throws -> KeyValueCacheShape {
        try KeyValueCacheShape(
            layerCount: layers, keyValueHeadCount: keyValueHeads,
            headDimension: headDimension, capacity: capacity, eviction: eviction,
            budgetBytes: .max)
    }

    /// One step whose every element is a whole number below 2048 — exact in
    /// fp16 — and derived from its coordinates, so a slot read one position away
    /// is visible in the value itself.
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
        _ cache: some KeyValueCache, layer: Int = 0, head: Int = 0
    ) throws -> [Float] {
        var scratch = MutableTensor(
            dataType: .float32,
            shape: try TensorShape([cache.shape.headDimension, cache.shape.capacity]))
        try cache.read(.keys, layer: layer, head: head, into: &scratch)
        let length = cache.length(ofLayer: layer)
        return Array(try scratch.toFloat32Array().prefix(length * cache.shape.headDimension))
    }

    private func readValues(
        _ cache: some KeyValueCache, layer: Int = 0, head: Int = 0
    ) throws -> [Float] {
        var scratch = MutableTensor(
            dataType: .float32,
            shape: try TensorShape([cache.shape.capacity, cache.shape.headDimension]))
        try cache.read(.values, layer: layer, head: head, into: &scratch)
        let length = cache.length(ofLayer: layer)
        return Array(try scratch.toFloat32Array().prefix(length * cache.shape.headDimension))
    }

    /// Appends `count` single-position steps, one per call, the way decode does.
    ///
    /// Position `t` is written as `10t`, so consecutive positions are ten apart
    /// and a read that lands one slot away is unmistakable rather than off by
    /// one in the last digit. Everything stays a whole number below 2048, which
    /// fp16 holds exactly, so a value that comes back changed is a layout bug.
    private func fill(
        _ cache: some KeyValueCache, shape: KeyValueCacheShape, count: Int, layer: Int = 0,
        from first: Int = 0
    ) throws {
        for token in first ..< (first + count) {
            try cache.append(
                keys: try step(tokenCount: 1, shape: shape, base: Float(token) * 10),
                values: try step(tokenCount: 1, shape: shape, base: Float(token) * 10 + 1000),
                layer: layer, tokenCount: 1)
        }
    }

    // MARK: - The four boundaries

    @Test func `truncating to zero empties the layer without touching the memory`() throws {
        // The rollback of a draft that was rejected at its first token, which is
        // the common case at a low acceptance rate. It must leave the layer
        // exactly as a fresh cache, not merely report a length of zero: a read
        // that still returned the rejected key would poison every later token.
        let shape = try shape(layers: 1, capacity: 8)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try fill(sut, shape: shape, count: 5)

        try sut.truncate(toLength: 0, layer: 0)

        #expect(sut.length(ofLayer: 0) == 0)
        #expect(try readKeys(sut).isEmpty)
        #expect(try readValues(sut).isEmpty)
        #expect(sut.bytesReadPerToken == 0)
        // Bounded allocation is the cache's whole contract, and a rollback
        // happens on most speculation rounds, so it is the one operation that
        // absolutely may not allocate.
        #expect(sut.residentByteCount == shape.byteCount)
    }

    @Test func `truncating to the full length changes nothing`() throws {
        // The rollback of a draft that was accepted in full — the case that
        // makes speculation worth doing, and the one where a cursor moved by
        // `resident` instead of by `resident - length` would silently discard
        // the whole context.
        let shape = try shape(layers: 1, capacity: 8)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try fill(sut, shape: shape, count: 5)
        let keysBefore = try readKeys(sut)
        let valuesBefore = try readValues(sut)

        try sut.truncate(toLength: 5, layer: 0)

        #expect(sut.length(ofLayer: 0) == 5)
        #expect(try readKeys(sut) == keysBefore)
        #expect(try readValues(sut) == valuesBefore)
        // And appending still lands after the kept prefix rather than on top of
        // it, which a no-op that moved the cursor anyway would break.
        try fill(sut, shape: shape, count: 1, from: 5)
        #expect(try readKeys(sut) == keysBefore + [50, 51])
    }

    @Test func `truncating past the end is refused and leaves the cache alone`() throws {
        // Refused rather than clamped. A caller asking to keep more than exists
        // has lost track of its own accepted prefix; handing it whatever the
        // preallocation holds would be a rejected draft presented as accepted.
        let shape = try shape(layers: 1, capacity: 8)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try fill(sut, shape: shape, count: 3)

        #expect(throws: EngineError.shapeMismatch(expected: [3], actual: [4])) {
            try sut.truncate(toLength: 4, layer: 0)
        }
        #expect(throws: EngineError.shapeMismatch(expected: [3], actual: [-1])) {
            try sut.truncate(toLength: -1, layer: 0)
        }
        #expect(sut.length(ofLayer: 0) == 3)
        #expect(try readKeys(sut) == [0, 1, 10, 11, 20, 21])
    }

    @Test func `truncating across a ring wraparound reads back in order`() throws {
        // The seam. After seven positions into a window of four the ring has
        // wrapped, so the resident block is split across the end of the buffer;
        // rewinding the cursor over that seam is where a modulo that forgot the
        // `+ capacity` term goes negative and where an unwrapped read comes back
        // rotated.
        let shape = try shape(
            layers: 1, headDimension: 1, capacity: 4, eviction: .slidingWindow)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try fill(sut, shape: shape, count: 7)
        // Resident: absolute 3, 4, 5, 6. Cursor sits at slot 3.
        #expect(try readKeys(sut) == [30, 40, 50, 60])
        #expect(sut.evictedCount(ofLayer: 0) == 3)

        // Drop the newest two, which rewinds the cursor back across slot 0.
        try sut.truncate(toLength: 2, layer: 0)

        #expect(sut.length(ofLayer: 0) == 2)
        #expect(try readKeys(sut) == [30, 40])
        #expect(try readValues(sut) == [1030, 1040])
        // Truncation removes from the newest end, eviction from the oldest, so
        // the documented invariant — the cache holds absolute positions
        // `e ..< e + n` — has to survive both at once.
        #expect(sut.evictedCount(ofLayer: 0) == 3)
    }

    // MARK: - Indistinguishability

    @Test func `a truncated cache is indistinguishable from one never overfilled`() throws {
        // The property the whole rollback rests on, asserted directly rather
        // than through its consequences: appending five and rolling back to two
        // must leave byte-for-byte what appending two would have left, including
        // what the next append does.
        let shape = try shape(layers: 1, keyValueHeads: 2, headDimension: 2, capacity: 6)
        let rolledBack = try InMemoryKeyValueCache(shape: shape)
        try fill(rolledBack, shape: shape, count: 5)
        try rolledBack.truncate(toLength: 2, layer: 0)
        try fill(rolledBack, shape: shape, count: 1, from: 90)

        let never = try InMemoryKeyValueCache(shape: shape)
        try fill(never, shape: shape, count: 2)
        try fill(never, shape: shape, count: 1, from: 90)

        #expect(rolledBack.length(ofLayer: 0) == never.length(ofLayer: 0))
        for head in 0 ..< shape.keyValueHeadCount {
            #expect(try readKeys(rolledBack, head: head) == (try readKeys(never, head: head)))
            #expect(try readValues(rolledBack, head: head) == (try readValues(never, head: head)))
        }
    }

    @Test func `truncating one layer leaves the others where they were`() throws {
        // Layers legitimately disagree on length mid-pass, so the per-layer form
        // has to be genuinely per-layer. A rollback that ran while a forward
        // pass was half-done would otherwise silently shorten the blocks that
        // had already run.
        let shape = try shape(layers: 3, capacity: 8)
        let sut = try InMemoryKeyValueCache(shape: shape)
        for layer in 0 ..< 3 { try fill(sut, shape: shape, count: 4, layer: layer) }

        try sut.truncate(toLength: 1, layer: 1)

        #expect(sut.length(ofLayer: 0) == 4)
        #expect(sut.length(ofLayer: 1) == 1)
        #expect(sut.length(ofLayer: 2) == 4)
        #expect(try readKeys(sut, layer: 0) == [0, 1, 10, 11, 20, 21, 30, 31])
        #expect(try readKeys(sut, layer: 1) == [0, 1])
    }

    @Test func `a layer outside the cache is refused rather than clamped`() throws {
        let shape = try shape(layers: 2, capacity: 4)
        let sut = try InMemoryKeyValueCache(shape: shape)
        #expect(throws: EngineError.shapeMismatch(expected: [2, 1], actual: [2, 0])) {
            try sut.truncate(toLength: 0, layer: 2)
        }
    }

    // MARK: - Every layer at once

    @Test func `the whole-cache form rolls every layer back together`() throws {
        // What a rejected draft actually needs. Layers left at different lengths
        // would attend over a different number of positions in each block, which
        // produces fluent output that is wrong — the failure nothing downstream
        // can detect.
        let shape = try shape(layers: 4, capacity: 8)
        let sut = try InMemoryKeyValueCache(shape: shape)
        for layer in 0 ..< 4 { try fill(sut, shape: shape, count: 6, layer: layer) }

        try sut.truncate(toLength: 3)

        for layer in 0 ..< 4 {
            #expect(sut.length(ofLayer: layer) == 3)
            #expect(try readKeys(sut, layer: layer) == [0, 1, 10, 11, 20, 21])
        }
    }

    @Test func `a length too long for any layer leaves every layer untouched`() throws {
        // Checked before anything is applied, so a caller that miscounted gets
        // its cache back rather than a cache truncated up to the layer that
        // refused — which would be the worst of both outcomes.
        let shape = try shape(layers: 3, capacity: 8)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try fill(sut, shape: shape, count: 5, layer: 0)
        try fill(sut, shape: shape, count: 2, layer: 1)
        try fill(sut, shape: shape, count: 5, layer: 2)

        #expect(throws: EngineError.shapeMismatch(expected: [2], actual: [4])) {
            try sut.truncate(toLength: 4)
        }
        #expect(sut.length(ofLayer: 0) == 5)
        #expect(sut.length(ofLayer: 1) == 2)
        #expect(sut.length(ofLayer: 2) == 5)
    }

    // MARK: - Composition with the append path

    @Test func `truncating then refilling respects the capacity wall`() throws {
        // Truncation makes room, and the room it makes must be real: a bounded
        // cache that refused at capacity has to accept again once a draft is
        // rolled back, or a rejection at the end of a context would end the
        // conversation.
        let shape = try shape(layers: 1, capacity: 4)
        let sut = try InMemoryKeyValueCache(shape: shape)
        try fill(sut, shape: shape, count: 4)
        #expect(throws: EngineError.cacheCapacityExceeded(requested: 5, capacity: 4)) {
            try fill(sut, shape: shape, count: 1, from: 4)
        }

        try sut.truncate(toLength: 2, layer: 0)
        try fill(sut, shape: shape, count: 2, from: 70)

        #expect(sut.length(ofLayer: 0) == 4)
        #expect(try readKeys(sut) == [0, 1, 10, 11, 700, 701, 710, 711])
    }

    @Test func `twenty rounds of append and rollback track a plain list exactly`() throws {
        // Speculation appends a draft and rolls most of it back on nearly every
        // round, so a cursor that drifted by one slot per round would take
        // thousands of tokens to become visible and would look like a bad
        // sampler when it did. Twenty rounds against an independent model makes
        // one slot of drift fail immediately.
        //
        // The model is the definition of the two policies with no ring in it at
        // all: appending past the capacity drops from the front, truncating
        // drops from the back. If the cache agrees with a plain array over
        // twenty interleaved rounds, its modular arithmetic is right.
        let shape = try shape(layers: 1, capacity: 5, eviction: .slidingWindow)
        let sut = try InMemoryKeyValueCache(shape: shape)
        var model: [Int] = []

        for round in 0 ..< 20 {
            for token in (round * 3) ..< (round * 3 + 3) {
                try fill(sut, shape: shape, count: 1, from: token)
                model.append(token)
                if model.count > shape.capacity {
                    model.removeFirst(model.count - shape.capacity)
                }
            }
            let kept = sut.length(ofLayer: 0) - 2
            try sut.truncate(toLength: kept, layer: 0)
            model = Array(model.prefix(kept))
            // A second truncation to the length already held must change
            // nothing, which is the idempotence a retry after a failed verify
            // relies on.
            try sut.truncate(toLength: sut.length(ofLayer: 0), layer: 0)

            #expect(sut.length(ofLayer: 0) == model.count)
            #expect(
                try readKeys(sut)
                    == model.flatMap {
                        [Float($0) * 10, Float($0) * 10 + 1]
                    }, "round \(round)")
        }
        #expect(sut.residentByteCount == shape.byteCount)
    }
}
