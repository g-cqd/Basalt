import Testing

@testable import BasaltCore

/// An int8 cache is a claim about two numbers at once: it must cost 46.9% less
/// to read, and it must not change what the model says. The first is arithmetic
/// and is asserted exactly. The second is a measurement, and it is reported here
/// as a number rather than asserted as a slogan — a quantised cache that quietly
/// degraded output would be worse than no quantised cache at all.
@Suite("Quantised key/value cache")
struct QuantisedKeyValueCacheTests {
    // MARK: - Fixtures

    private func shape(
        layers: Int = 2, keyValueHeads: Int = 2, headDimension: Int = 64, capacity: Int = 8,
        storage: QuantisationScheme = .q8_0, eviction: KeyValueCacheEviction = .refuse
    ) throws -> KeyValueCacheShape {
        try KeyValueCacheShape(
            layerCount: layers, keyValueHeadCount: keyValueHeads,
            headDimension: headDimension, capacity: capacity, storage: storage,
            eviction: eviction, budgetBytes: .max)
    }

    /// A step of arbitrary but reproducible activations, in the shape the
    /// projections produce: `tokenCount` rows of `kvHeads * headDim`.
    private func step(
        tokenCount: Int, shape: KeyValueCacheShape, seed: UInt64, scale: Float = 1
    ) throws -> (view: TensorView, values: [Float]) {
        let width = shape.keyValueHeadCount * shape.headDimension
        var state = seed &* 6_364_136_223_846_793_005 &+ 1
        var values: [Float] = []
        values.reserveCapacity(width * tokenCount)
        for _ in 0 ..< (width * tokenCount) {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let unit = Float(state >> 40) / Float(1 << 24) * 2 - 1
            values.append(unit * scale)
        }
        var tensor = MutableTensor(
            dataType: .float32, shape: try TensorShape([width, tokenCount]))
        tensor.withMutableSpan(of: Float.self) { destination in
            for index in 0 ..< destination.count { destination[index] = values[index] }
        }
        return (try tensor.view(), values)
    }

    private func read(
        _ plane: KeyValuePlane, _ cache: some KeyValueCache, layer: Int = 0, head: Int = 0
    ) throws -> [Float] {
        let dimensions =
            plane == .keys
            ? [cache.shape.headDimension, cache.shape.capacity]
            : [cache.shape.capacity, cache.shape.headDimension]
        var scratch = MutableTensor(dataType: .float32, shape: try TensorShape(dimensions))
        try cache.read(plane, layer: layer, head: head, into: &scratch)
        let length = cache.length(ofLayer: layer)
        return Array(try scratch.toFloat32Array().prefix(length * cache.shape.headDimension))
    }

    // MARK: - The footprint, exactly

    @Test func `int8 storage costs 1_0625 bytes an element, which is what the shape says`()
        throws
    {
        // The whole point, and the one number that must be exact rather than
        // approximate: the cache's own accounting already computes
        // `q8_0.byteCount(forElements:)`, and the storage this class allocates
        // has to be that and not a byte more. If the two ever disagreed, the
        // dispatcher's roofline would price a cache the engine does not have.
        let quantised = try shape(layers: 4, keyValueHeads: 8, headDimension: 128, capacity: 512)
        let sut = try InMemoryKeyValueCache(shape: quantised)
        #expect(sut.residentByteCount == quantised.byteCount)

        // 32 int8 under one fp16 scale is 34 bytes: 1.0625 per element.
        let elements = 2 * 4 * 8 * 128 * 512
        #expect(quantised.byteCount == elements * 34 / 32)
        #expect(quantised.storage.bitsPerWeight == 8.5)
    }

    @Test func `an int8 cache reads 46_9% fewer bytes per token than the fp16 one`() throws {
        // Stated as the ratio a roofline consumes, because on the memory roof a
        // bytes ratio is a token-rate ratio. Same geometry, same length, one
        // difference.
        let baseline = try shape(
            layers: 32, keyValueHeads: 8, headDimension: 128, capacity: 32768,
            storage: .none(.float16))
        let quantised = try shape(
            layers: 32, keyValueHeads: 8, headDimension: 128, capacity: 32768)

        #expect(baseline.bytesRead(length: 32768) == 4_294_967_296)
        #expect(quantised.bytesRead(length: 32768) == 2_281_701_376)
        let saved =
            1 - Double(quantised.bytesPerToken) / Double(baseline.bytesPerToken)
        #expect(saved > 0.468)
        #expect(saved < 0.470)
    }

    @Test func `the cheaper cache follows through to what the dispatcher prices`() throws {
        // The accounting is only useful if it reaches the cost model. An
        // attention step over an int8 cache must hand `OperationDescriptor` a
        // smaller `keyValueCacheByteCount`, or the engine keeps predicting the
        // fp16 token rate while running the int8 one.
        let baseline = try shape(
            layers: 32, keyValueHeads: 8, headDimension: 128, capacity: 4096,
            storage: .none(.float16))
        let quantised = try shape(
            layers: 32, keyValueHeads: 8, headDimension: 128, capacity: 4096)

        func attention(_ shape: KeyValueCacheShape) -> OperationDescriptor {
            OperationDescriptor(
                kind: .gemv, rows: 1, columns: 4096, inner: 128, batchCount: 32,
                weightQuantisation: shape.storage,
                keyValueCacheByteCount: shape.bytesReadBesideOnePlane(length: 4096))
        }
        #expect(attention(quantised).trafficByteCount < attention(baseline).trafficByteCount)
        // And the split between the descriptor's own shape and the cache term
        // still adds up to the whole read, which is what keeps grouped-query
        // attention from being priced by the group factor.
        #expect(
            quantised.bytesReadBesideOnePlane(length: 4096)
                + quantised.planeByteCount(length: 4096)
                == quantised.bytesReadPerLayer(length: 4096))
    }

    // MARK: - Round trip

    @Test func `what was appended comes back within one quantisation step`() throws {
        // The codec's own contract. A group's scale is its magnitude over 127,
        // so no element may be further from its original than half of that —
        // and anything laid out wrongly lands in another group and misses by
        // far more than a rounding step.
        let quantised = try shape(layers: 1, keyValueHeads: 2, headDimension: 64, capacity: 4)
        let sut = try InMemoryKeyValueCache(shape: quantised)
        let keys = try step(tokenCount: 3, shape: quantised, seed: 7, scale: 4)
        let values = try step(tokenCount: 3, shape: quantised, seed: 8, scale: 4)
        try sut.append(keys: keys.view, values: values.view, layer: 0, tokenCount: 3)

        let width = quantised.keyValueHeadCount * quantised.headDimension
        for head in 0 ..< quantised.keyValueHeadCount {
            let readKeys = try read(.keys, sut, head: head)
            let readValues = try read(.values, sut, head: head)
            for position in 0 ..< 3 {
                for element in 0 ..< quantised.headDimension {
                    let source = position * width + head * quantised.headDimension + element
                    // Keys come back position-major, values dimension-major.
                    let key = readKeys[position * quantised.headDimension + element]
                    let value = readValues[element * 3 + position]
                    // 4.0 is the fixture's amplitude, so the coarsest a group's
                    // scale can be is 4/127 and half a step is 4/254.
                    #expect(Swift.abs(key - keys.values[source]) <= 4.0 / 254 + 1e-6)
                    #expect(Swift.abs(value - values.values[source]) <= 4.0 / 254 + 1e-6)
                }
            }
        }
    }

    @Test func `an exact zero survives quantisation exactly`() throws {
        // A group of zeros has no scale, and the codec has to encode that as
        // zero codes rather than dividing by it. An unwritten or masked position
        // that came back as NaN would propagate through the softmax and destroy
        // the whole step rather than one element of it.
        let quantised = try shape(layers: 1, keyValueHeads: 1, headDimension: 32, capacity: 2)
        let sut = try InMemoryKeyValueCache(shape: quantised)
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape([32, 1]))
        try sut.append(
            keys: try tensor.view(), values: try tensor.view(), layer: 0, tokenCount: 1)
        #expect(try read(.keys, sut) == [Float](repeating: 0, count: 32))
        #expect(try read(.values, sut).allSatisfy { $0 == 0 })

        // And a group holding one non-zero keeps every zero *exactly* zero,
        // which is the property a symmetric quantiser has and an affine one with
        // a learned offset does not. It matters beyond tidiness: attention over
        // a padded or masked position must contribute nothing, and a zero that
        // dequantised to 0.01 would contribute something.
        tensor.withMutableSpan(of: Float.self) { $0[5] = 3 }
        try sut.append(
            keys: try tensor.view(), values: try tensor.view(), layer: 0, tokenCount: 1)
        let second = Array(try read(.keys, sut)[32 ..< 64])
        #expect(second.enumerated().allSatisfy { $0.offset == 5 || $0.element == 0 })
        // The peak itself does *not* come back exactly, and that is the fp16
        // scale rather than the int8 code: the code is 127 by construction, and
        // 127 · Float16(3/127) is 2.999817. Stated here so the half-ulp is a
        // known property of the packing rather than a surprise to whoever next
        // compares two runs element by element.
        #expect(second[5] != 3)
        #expect(Swift.abs(second[5] - 3) < 3 * 1e-3)
    }

    @Test func `the ring, the window and the rollback all work the same quantised`() throws {
        // The codec changes how an element is stored and nothing about which
        // slot it goes in, so every ring property already proved for fp16 has to
        // hold here unchanged. Asserted rather than assumed, because the value
        // plane's scale index is the one piece of arithmetic that is *not*
        // shared with the fp16 path.
        let quantised = try shape(
            layers: 1, keyValueHeads: 1, headDimension: 32, capacity: 4,
            eviction: .slidingWindow)
        let sut = try InMemoryKeyValueCache(shape: quantised)
        var sources: [[Float]] = []
        for token in 0 ..< 7 {
            let value = try step(tokenCount: 1, shape: quantised, seed: UInt64(token) + 1)
            sources.append(value.values)
            try sut.append(keys: value.view, values: value.view, layer: 0, tokenCount: 1)
        }
        #expect(sut.length(ofLayer: 0) == 4)
        #expect(sut.evictedCount(ofLayer: 0) == 3)

        // Resident is absolute 3, 4, 5, 6 — check position 0 of the read is
        // token 3's data and not token 0's.
        let keys = try read(.keys, sut)
        for element in 0 ..< 32 {
            #expect(Swift.abs(keys[element] - sources[3][element]) < 0.01)
        }
        // Rolling back over the seam leaves the oldest two, unchanged.
        try sut.truncate(toLength: 2, layer: 0)
        let afterRollback = try read(.keys, sut)
        #expect(afterRollback.count == 64)
        #expect(afterRollback == Array(keys.prefix(64)))
        #expect(sut.residentByteCount == quantised.byteCount)
    }

    // MARK: - The quality cost, measured

    @Test func `int8 divergence from fp16 is measured and reported, not assumed`() throws {
        // The honest number. Both caches are given identical activations at a
        // realistic amplitude, both are read back, and the difference is
        // reported as a relative error against the fp16 cache — which is itself
        // not exact, so this is int8-against-the-baseline rather than
        // int8-against-the-truth.
        //
        // What the bound asserts is only that the codec is doing what a
        // symmetric 8-bit group quantiser can do. The number that matters for
        // shipping is what this does to generated text, which needs a whole
        // model and is measured by the divergence suite in BasaltBackendsTests.
        let geometry = (layers: 1, heads: 4, dimension: 128, capacity: 64)
        let exact = try shape(
            layers: geometry.layers, keyValueHeads: geometry.heads,
            headDimension: geometry.dimension, capacity: geometry.capacity,
            storage: .none(.float16))
        let quantised = try shape(
            layers: geometry.layers, keyValueHeads: geometry.heads,
            headDimension: geometry.dimension, capacity: geometry.capacity)
        let baseline = try InMemoryKeyValueCache(shape: exact)
        let sut = try InMemoryKeyValueCache(shape: quantised)

        for token in 0 ..< geometry.capacity {
            let value = try step(
                tokenCount: 1, shape: quantised, seed: UInt64(token) + 100, scale: 6)
            try baseline.append(keys: value.view, values: value.view, layer: 0, tokenCount: 1)
            try sut.append(keys: value.view, values: value.view, layer: 0, tokenCount: 1)
        }

        var squaredError: Double = 0
        var squaredSignal: Double = 0
        var worst: Float = 0
        for head in 0 ..< geometry.heads {
            for plane in KeyValuePlane.allCases {
                let reference = try read(plane, baseline, head: head)
                let measured = try read(plane, sut, head: head)
                #expect(reference.count == measured.count)
                for index in 0 ..< reference.count {
                    let error = measured[index] - reference[index]
                    squaredError += Double(error) * Double(error)
                    squaredSignal += Double(reference[index]) * Double(reference[index])
                    worst = Swift.max(worst, Swift.abs(error))
                }
            }
        }
        let relative = (squaredError / squaredSignal).squareRoot()
        // A symmetric 8-bit quantiser over a group of 32 uniform samples has a
        // theoretical relative error near 1/(127·sqrt(3)) ≈ 0.45% against the
        // group's own peak; over a group whose peak exceeds its typical element
        // the figure is larger, and this fixture's is what it is.
        let percent = (relative * 100 * 10000).rounded() / 10000
        print(
            "[measured] int8 KV against fp16: relative error \(percent)%, "
                + "worst single element \(worst)")
        #expect(relative < 0.01, "int8 KV cache relative error is \(relative * 100)%")
        #expect(relative > 0, "an identical read means the codec is not quantising at all")
    }

    @Test func `a head width that is not a whole number of groups is refused at construction`()
        throws
    {
        // A position that straddled a group could not be written without
        // decoding its neighbour, which is exactly the read-modify-write the
        // element-axis grouping exists to avoid. Refused where the geometry is
        // decided rather than at the first append.
        #expect(throws: EngineError.misalignedTensor(elements: 48, blockSize: 32)) {
            try KeyValueCacheShape(
                layerCount: 1, keyValueHeadCount: 1, headDimension: 48, capacity: 4,
                storage: .q8_0, budgetBytes: .max)
        }
    }
}
