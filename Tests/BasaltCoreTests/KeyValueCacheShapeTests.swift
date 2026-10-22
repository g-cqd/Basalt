import Testing

@testable import BasaltCore

/// The shape is pure arithmetic, and it is the arithmetic that decides whether a
/// context length is runnable on this machine. These tests pin the formula, pin
/// the numbers it has to produce for a model the engine is actually aimed at,
/// and pin the refusal.
@Suite("KeyValueCacheShape")
struct KeyValueCacheShapeTests {
    /// An 8B-class grouped-query model: 32 blocks, 8 key/value heads against 32
    /// query heads, 128 wide per head.
    private func eightBillion(
        capacity: Int, budget: Int = .max
    ) throws -> KeyValueCacheShape {
        try KeyValueCacheShape(
            layerCount: 32, keyValueHeadCount: 8, headDimension: 128,
            capacity: capacity, budgetBytes: budget)
    }

    @Test func `memory is a pure function of the five declared numbers`() throws {
        let shape = try eightBillion(capacity: 4096)
        // 2 planes x 32 layers x 8 heads x 128 wide x 4096 positions x 2 bytes.
        #expect(shape.byteCount == 2 * 32 * 8 * 128 * 4096 * 2)
        // Same inputs, same answer, and nothing about it depends on what has
        // been appended: the buffer is allocated once and never grows.
        let again = try eightBillion(capacity: 4096)
        #expect(again.byteCount == shape.byteCount)
        #expect(again == shape)
    }

    @Test func `fp32 storage costs exactly twice fp16`() throws {
        let half = try eightBillion(capacity: 1024)
        let single = try KeyValueCacheShape(
            layerCount: 32, keyValueHeadCount: 8, headDimension: 128,
            capacity: 1024, storage: .none(.float32), budgetBytes: .max)
        #expect(single.byteCount == 2 * half.byteCount)
        #expect(single.bytesPerToken == 2 * half.bytesPerToken)
    }

    @Test func `the cache outgrows the weights at long context`() throws {
        // The number that makes the cache a first-order design input rather
        // than a detail. An 8B model quantised to 4.5 bits per weight is about
        // 4.52 GB; its fp16 cache at 32K is 4.29 GB. Decode reads both every
        // token, so bytes per token roughly double and — being on the memory
        // roof — the token rate roughly halves.
        let shape = try eightBillion(capacity: 32768)
        #expect(shape.byteCount == 4_294_967_296)

        let weightBytes = 4_520_000_000.0
        let ratio = (weightBytes + Double(shape.bytesRead(length: 32768))) / weightBytes
        #expect(ratio > 1.9 && ratio < 2.0)
    }

    @Test func `the per-token read is the whole cache, every layer, both planes`() throws {
        let shape = try eightBillion(capacity: 8192)
        // 2 x 32 x 8 x 128 x 2 bytes = 128 KiB for one position, all layers.
        #expect(shape.bytesPerToken == 131_072)
        #expect(shape.bytesRead(length: 0) == 0)
        #expect(shape.bytesRead(length: 1) == shape.bytesPerToken)
        #expect(shape.bytesRead(length: 8192) == 8192 * shape.bytesPerToken)
        #expect(shape.bytesReadPerLayer(length: 8192) * 32 == shape.bytesRead(length: 8192))
        // One (head, plane) at that length, which is what one reduction streams.
        #expect(shape.planeByteCount(length: 8192) == 8192 * 128 * 2)
        #expect(shape.bytesReadPerLayer(length: 8192) == 2 * 8 * shape.planeByteCount(length: 8192))
    }

    @Test func `the shape and the architecture agree on bytes per token`() throws {
        // Two types compute this and they must not drift: the metadata answers
        // "will this context fit" before a cache exists, the shape answers it
        // after.
        let architecture = ArchitectureFixtures.metadata(
            layerCount: 32, headCount: 32, keyValueHeadCount: 8, headDimension: 128)
        let shape = try KeyValueCacheShape(
            architecture: architecture, capacity: 4096, budgetBytes: .max)
        #expect(shape.bytesPerToken == architecture.keyValueCacheBytesPerToken(dataType: .float16))
    }

    @Test func `a footprint over the budget is refused at construction, not at 13 GiB`() {
        // The failure this exists to prevent: discovering at generation time
        // that a 32K context wants 4.29 GB on a machine with a 13.00 GiB
        // working set already holding the weights.
        let budget = 1 << 30
        #expect(throws: EngineError.allocationTooLarge(requested: 4_294_967_296, limit: budget)) {
            try KeyValueCacheShape(
                layerCount: 32, keyValueHeadCount: 8, headDimension: 128,
                capacity: 32768, budgetBytes: budget)
        }
    }

    @Test func `a footprint exactly at the budget is accepted`() throws {
        let exact = try eightBillion(capacity: 1)
        let shape = try eightBillion(capacity: 1, budget: exact.byteCount)
        #expect(shape.byteCount == exact.byteCount)
    }

    @Test(arguments: [0, -1]) func `a non-positive extent is refused`(capacity: Int) {
        #expect(throws: EngineError.self) {
            try KeyValueCacheShape(
                layerCount: 32, keyValueHeadCount: 8, headDimension: 128,
                capacity: capacity, budgetBytes: .max)
        }
    }

    @Test func `a packing that cannot address one position is refused`() {
        // The seam a quantised cache arrives through: the shape carries a
        // packing, and a packing whose block does not divide a head's width
        // cannot store one position without decoding its neighbour. Refused
        // here rather than discovered inside a kernel.
        #expect(throws: EngineError.misalignedTensor(elements: 24, blockSize: 32)) {
            try KeyValueCacheShape(
                layerCount: 1, keyValueHeadCount: 1, headDimension: 24,
                capacity: 16, storage: .q8_0, budgetBytes: .max)
        }
    }

    @Test func `the eviction policy is part of the shape and is stated, never inferred`() throws {
        let bounded = try eightBillion(capacity: 512)
        #expect(bounded.eviction == .refuse)
        let rolling = try KeyValueCacheShape(
            layerCount: 1, keyValueHeadCount: 1, headDimension: 4, capacity: 8,
            eviction: .slidingWindow, budgetBytes: .max)
        #expect(rolling.eviction == .slidingWindow)
        // The policy does not change the footprint: a rolling window is bounded
        // by the same preallocation.
        let same = try KeyValueCacheShape(
            layerCount: 1, keyValueHeadCount: 1, headDimension: 4, capacity: 8,
            eviction: .refuse, budgetBytes: .max)
        #expect(rolling.byteCount == same.byteCount)
    }

    @Test func `head mapping is right at both boundaries and in between`() {
        // Grouped-query attention is the normal case, and the mapping is the
        // one piece of it that can be silently wrong: an off-by-one reads
        // another head's keys and produces fluent nonsense.
        func mapping(heads: Int, keyValueHeads: Int) -> [Int] {
            let architecture = ArchitectureFixtures.metadata(
                layerCount: 1, headCount: heads, keyValueHeadCount: keyValueHeads,
                headDimension: 8)
            return (0 ..< heads).map(architecture.keyValueHead(forQueryHead:))
        }
        // Multi-query: every query head reads the one key/value head.
        #expect(mapping(heads: 4, keyValueHeads: 1) == [0, 0, 0, 0])
        // Multi-head: one each.
        #expect(mapping(heads: 4, keyValueHeads: 4) == [0, 1, 2, 3])
        // Grouped: four query heads per key/value head, the routine case.
        #expect(mapping(heads: 8, keyValueHeads: 2) == [0, 0, 0, 0, 1, 1, 1, 1])
        // A ratio that does not divide still lands inside the cache. Real
        // checkpoints divide, but a mapping that indexes out of range on one
        // that does not is a crash rather than a refusal.
        #expect(mapping(heads: 6, keyValueHeads: 4).allSatisfy { (0 ..< 4).contains($0) })
        #expect(mapping(heads: 6, keyValueHeads: 4) == [0, 0, 1, 2, 2, 3])
    }
}
