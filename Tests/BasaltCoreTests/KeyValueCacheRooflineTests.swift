import Testing

@testable import BasaltCore

/// Decode sits at 96-104% of the memory roof, so the bytes term of the cost
/// model *is* the prediction — and the cache is the half of that term which
/// grows. A dispatcher that prices a decode step on weights alone is right at
/// token one and wrong by a factor of two at token thirty thousand, which is
/// exactly the range in which a token rate stops being acceptable.
@Suite("Key/value cache roofline")
struct KeyValueCacheRooflineTests {
    /// An 8B-class grouped-query model: 32 blocks, 8 key/value heads against 32
    /// query heads, 128 wide per head, fp16 cache.
    private func eightBillionCache(capacity: Int = 32768) throws -> KeyValueCacheShape {
        try KeyValueCacheShape(
            layerCount: 32, keyValueHeadCount: 8, headDimension: 128,
            capacity: capacity, budgetBytes: .max)
    }

    /// One 4-bit projection of that model, one token.
    private func decodeStep(cacheBytes: Int = 0) -> OperationDescriptor {
        OperationDescriptor(
            kind: .gemv, rows: 1, columns: 4096, inner: 4096,
            activationType: .float16, weightQuantisation: .q4_K,
            keyValueCacheByteCount: cacheBytes)
    }

    // MARK: - The term

    @Test func `the cache adds to the bytes, exactly and only`() {
        let bare = decodeStep()
        let withCache = decodeStep(cacheBytes: 1_000_000)
        #expect(withCache.trafficByteCount == bare.trafficByteCount + 1_000_000)
    }

    @Test func `the cache adds no arithmetic`() {
        // Bytes and arithmetic scale differently, which is the whole reason this
        // is its own term rather than more weight elements. A grouped-query
        // model reads one key/value plane per *key/value* head and multiplies
        // once per *query* head; folding the two together would overstate the
        // read by the group factor — four, on the usual 32-against-8
        // arrangement — at precisely the lengths where the cache dominates.
        #expect(decodeStep(cacheBytes: 1 << 30).flopCount == decodeStep().flopCount)
    }

    @Test func `a longer context moves the operation further onto the memory roof`() {
        // Arithmetic intensity is the roofline's x-axis. Measured ridge points
        // on this machine run from 24 to 92; a decode GEMV starts far below them
        // and the cache can only push it lower, which is the formal statement of
        // "no compute unit can rescue decode".
        let short = decodeStep(cacheBytes: 0)
        let long = decodeStep(cacheBytes: 100 << 20)
        #expect(long.arithmeticIntensity < short.arithmeticIntensity)
        #expect(long.arithmeticIntensity < 1)
    }

    @Test func `a descriptor with no cache is unchanged, so nothing already written moves`() {
        let descriptor = OperationDescriptor(
            kind: .gemv, rows: 1, columns: 4096, inner: 4096,
            activationType: .float16, weightQuantisation: .none(.float16))
        #expect(descriptor.keyValueCacheByteCount == 0)
        #expect(descriptor.trafficByteCount == 2 * 4096 * 4096 + 2 * 2 * 4096)
        #expect(!descriptor.description.contains("kv="))
    }

    @Test func `the descriptor prints its cache term, so a plan is legible`() {
        #expect(decodeStep(cacheBytes: 4096).description.contains("kv=4096"))
    }

    @Test func `an empty cache costs nothing, so short context is not taxed`() throws {
        let cache = try InMemoryKeyValueCache(shape: try eightBillionCache())
        #expect(cache.bytesReadPerToken == 0)
        #expect(
            decodeStep(cacheBytes: cache.bytesReadPerToken).trafficByteCount
                == decodeStep().trafficByteCount)
    }

    // MARK: - The prediction

    @Test func `at 32K the cache roughly doubles the bytes and roughly halves the rate`() throws {
        // The headline. An 8B grouped-query model at 32K holds 4.29 GB of fp16
        // cache against about 4.5 GB of 4-bit weights, and decode reads both
        // every token. On the memory roof that is very nearly half the token
        // rate — a first-order effect, not a correction — and a cost model that
        // cannot see it keeps predicting the short-context number for the whole
        // conversation.
        let shape = try eightBillionCache()
        let profile = try #require(CalibrationProfile.appleM1["cpu.amx"])

        // One block's share of an 8B model at 4.5 bits per weight: 141.6 MB.
        func layerStep(cacheBytes: Int) -> OperationDescriptor {
            OperationDescriptor(
                kind: .gemv, rows: 1, columns: 4096, inner: 4096 * 15,
                activationType: .float16, weightQuantisation: .q4_K,
                keyValueCacheByteCount: cacheBytes)
        }
        let weightsOnly = layerStep(cacheBytes: 0)
        #expect(weightsOnly.trafficByteCount > 141_000_000)
        #expect(weightsOnly.trafficByteCount < 142_000_000)
        // And one block's share of the cache at 32K: 134.2 MB, the same order.
        #expect(shape.bytesReadPerLayer(length: 32768) == 134_217_728)

        let bare = try #require(profile.estimatedSeconds(for: weightsOnly))
        let full = try #require(
            profile.estimatedSeconds(
                for: layerStep(cacheBytes: shape.bytesReadPerLayer(length: 32768))))
        #expect(full / bare > 1.85)
        #expect(full / bare < 2.05)
    }

    @Test func `the cost grows with the length, not with the capacity`() throws {
        // A cache preallocated for 32K costs what it holds, not what it could
        // hold. Otherwise every conversation would pay the worst case from its
        // first token and there would be no reason to preallocate at all.
        let shape = try eightBillionCache()
        let profile = try #require(CalibrationProfile.appleM1["cpu.amx"])
        func seconds(length: Int) throws -> Double {
            try #require(
                profile.estimatedSeconds(
                    for: decodeStep(cacheBytes: shape.bytesReadPerLayer(length: length))))
        }
        let short = try seconds(length: 128)
        let long = try seconds(length: 4096)
        #expect(long > short)
        #expect(try seconds(length: 0) < short)
    }

    // MARK: - Selection

    @Test func `the accelerator loses the block it was winning once the cache is behind it`()
        throws
    {
        // Selection, not just prediction, and on measured numbers rather than
        // invented ones. The accelerator reaches 5115 GFLOP/s in fp16 but its
        // measured path to memory is 27.5 GB/s; the matrix coprocessor is 4.4x
        // slower at arithmetic and streams at 61.6. On a 128-token prefill the
        // accelerator wins comfortably — and the same block with one layer's
        // 32K cache attached is no longer an arithmetic problem, so it loses to
        // the unit with the bandwidth.
        //
        // This is the argument for a backend-resident cache stated as a test:
        // the accelerator's disadvantage here is entirely in *streaming* the
        // cache, which is a cost it would not pay if the cache lived on its side
        // of the boundary.
        let calibration = CalibrationProfile.appleM1
        let accelerator = StubBackend(
            identifier: "ane.mpsgraph", activationTypes: [.float16],
            execution: .perDevice, preferredThreadCount: 1, affinity: .computeBound,
            performance: try #require(calibration["ane.mpsgraph"]))
        let coprocessor = StubBackend(
            identifier: "cpu.amx", affinity: .computeBound,
            performance: try #require(calibration["cpu.amx"]))
        let sut = BackendDispatcher(backends: [accelerator, coprocessor])

        func block(cacheBytes: Int) -> OperationDescriptor {
            OperationDescriptor(
                kind: .gemm, rows: 128, columns: 4096, inner: 4096,
                activationType: .float16, weightQuantisation: .none(.float16),
                keyValueCacheByteCount: cacheBytes)
        }
        #expect(try sut.backend(for: block(cacheBytes: 0)).identifier == "ane.mpsgraph")

        let shape = try eightBillionCache()
        let withCache = block(cacheBytes: shape.bytesReadPerLayer(length: 32768))
        #expect(try sut.backend(for: withCache).identifier == "cpu.amx")
    }

    @Test func `a backend whose working set cannot hold the cache declines`() throws {
        // The refusal that matters on a 16 GiB machine: a backend accepts the
        // operation at short context and stops accepting it once the cache no
        // longer fits beside the weights. Declining is the right answer — the
        // dispatcher routes to something that can, or reports that nothing can,
        // rather than thrashing.
        let shape = try eightBillionCache()
        let bounded = StubBackend(
            identifier: "bounded", maxWorkingSetBytes: 1 << 30,
            performance: .measured(gflops: 1000, bandwidthGBs: 60))
        let sut = BackendDispatcher(backends: [bounded])

        let short = decodeStep(cacheBytes: shape.bytesReadPerLayer(length: 128))
        #expect(sut.quotes(for: short).map(\.backend) == ["bounded"])

        let long = decodeStep(cacheBytes: shape.bytesRead(length: 32768))
        #expect(sut.quotes(for: long).isEmpty)
        #expect(throws: EngineError.noBackendAvailable(operation: long.description)) {
            try sut.backend(for: long)
        }
    }
}
