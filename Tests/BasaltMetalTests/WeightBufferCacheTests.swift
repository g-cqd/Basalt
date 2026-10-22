import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// The cache that makes zero-copy worth having.
///
/// Wrapping mapped pages costs about 21 µs per MiB — nothing on a 5 MB
/// projection, and half the total time on a 256 MiB one. A decode step re-reads
/// the same weights every token, so the property under test is simply that it
/// wraps them once. The rest is the wired-memory bound: these pages cannot be
/// evicted by the kernel, so an unbounded cache is a way to exhaust a 16 GiB
/// machine that looks like somebody else's fault.
@Suite("Weight buffer cache")
struct WeightBufferCacheTests {
    /// A cache entry keyed on a page base, with a counter for how often the
    /// expensive path ran.
    private func makeCounted(
        _ cache: WeightBufferCache, base: UInt, length: Int, backing: Data,
        buffer: any MTLBuffer, calls: inout Int
    ) -> WeightBufferCache.Wrapped? {
        var made = 0
        let result = cache.buffer(base: base, length: length, backing: backing) {
            made += 1
            return WeightBufferCache.Wrapped(buffer: buffer)
        }
        calls += made
        return result
    }

    @Test func `the same pages are wrapped once, not once per call`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        let cache = WeightBufferCache(budgetBytes: 64 << 20)
        let backing = MetalFixtures.pattern(count: 4096, seed: 1)
        guard let buffer = context.emptyBuffer(byteCount: 4096) else { return }

        var calls = 0
        for _ in 0 ..< 5 {
            _ = makeCounted(
                cache, base: 0x1_0000, length: 8192, backing: backing, buffer: buffer,
                calls: &calls)
        }
        #expect(calls == 1, "wrapped \(calls) times for one region")
        #expect(cache.residentBytes == 8192)
    }

    @Test func `a different page range is a different entry`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        let cache = WeightBufferCache(budgetBytes: 64 << 20)
        let backing = MetalFixtures.pattern(count: 4096, seed: 2)
        guard let buffer = context.emptyBuffer(byteCount: 4096) else { return }

        var calls = 0
        _ = makeCounted(
            cache, base: 0x1_0000, length: 8192, backing: backing, buffer: buffer,
            calls: &calls)
        _ = makeCounted(
            cache, base: 0x2_0000, length: 8192, backing: backing, buffer: buffer,
            calls: &calls)
        #expect(calls == 2)
        #expect(cache.residentBytes == 16384)
    }

    /// Wired pages cannot be evicted, so the budget is the only thing standing
    /// between a long conversation and an out-of-memory kill.
    @Test func `the budget bounds what stays wired`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        let cache = WeightBufferCache(budgetBytes: 32768)
        let backing = MetalFixtures.pattern(count: 4096, seed: 3)
        guard let buffer = context.emptyBuffer(byteCount: 4096) else { return }

        var calls = 0
        for index in 0 ..< 10 {
            _ = makeCounted(
                cache, base: UInt(index + 1) << 16, length: 8192, backing: backing,
                buffer: buffer, calls: &calls)
        }
        #expect(calls == 10)
        #expect(cache.residentBytes <= 32768)
    }

    @Test func `a region larger than the whole budget is served, not refused`() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let context = backend.context
        let cache = WeightBufferCache(budgetBytes: 4096)
        let backing = MetalFixtures.pattern(count: 4096, seed: 4)
        guard let buffer = context.emptyBuffer(byteCount: 4096) else { return }

        var calls = 0
        let wrapped = makeCounted(
            cache, base: 0x1_0000, length: 1 << 20, backing: backing, buffer: buffer,
            calls: &calls)
        #expect(wrapped != nil, "an oversized tensor must still run, just uncached")
        #expect(cache.residentBytes == 0, "and must not stay wired past the call")
    }

    /// The real path, end to end: the same weight tensor used twice must produce
    /// the same answer, which is the check that the second call is reading the
    /// cached wrap of the right pages rather than a stale or shifted one.
    @Test func `a cached weight tensor gives the same answer on the second call`()
        throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        let weights = try MetalFixtures.tensor(shape: [512, 64], scheme: .q4_K, seed: 5)
        let input = try MetalFixtures.tensor(
            shape: [512, 1], scheme: .none(.float32), seed: 6)
        let request = try MatrixMultiplyRequest(input: input, weights: weights)

        var first = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &first)
        var second = MutableTensor(dataType: .float32, shape: request.outputShape)
        try backend.matrixMultiply(request, into: &second)
        #expect(try first.toFloat32Array() == (try second.toFloat32Array()))
    }
}
