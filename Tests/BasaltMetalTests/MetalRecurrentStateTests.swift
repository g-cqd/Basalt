import Foundation
import Metal
import Synchronization
import Testing

@testable import BasaltCore
@testable import BasaltMetal

/// The device mirror of a hybrid model's recurrent state against the host store, which stays the oracle.
///
/// The two are the same bytes in the same layout, so every comparison here is bit for bit and not within a
/// tolerance: a copy that rounds, reorders or drops a layer is a bug, not an approximation.
///
/// The geometry is deliberately awkward (three taps, five key columns, three value rows, six value heads over two
/// key heads) so that no state is a multiple of the four floats a vectorised copy would move.
@Suite("Device recurrent state")
struct MetalRecurrentStateTests {
    private func shape(linearLayers: Int = 3) throws -> KeyValueCacheShape {
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: 4, keyHeadCount: 2, valueHeadCount: 6, keyHeadDimension: 5,
            valueHeadDimension: 3, valueHeadOrder: .tiled)
        return try KeyValueCacheShape(
            layerCount: 2, keyValueHeadCount: 2, headDimension: 8, capacity: 16,
            recurrent: RecurrentStateShape(geometry: geometry, layerCount: linearLayers),
            budgetBytes: 1 << 24)
    }

    /// Distinct, finite, and including values no rounding would preserve: a denormal, a negative zero, a large value.
    private func pattern(count: Int, seed: UInt64) -> [Float] {
        var state = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return (0 ..< count)
            .map { index in
                state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                switch index % 29 {
                    case 0: return Float.leastNonzeroMagnitude
                    case 1: return -0.0
                    case 2: return 3.0e38
                    default: return Float(Int32(truncatingIfNeeded: state >> 33) % 100_000) / 977
                }
            }
    }

    private func fill(_ store: RecurrentStateStore, seed: UInt64) {
        for slot in 0 ..< store.shape.layerCount {
            store.withState(ofRecurrentLayer: slot) { convolution, delta in
                let taps = pattern(count: convolution.elementCount, seed: seed &+ UInt64(slot))
                let matrices = pattern(count: delta.elementCount, seed: seed &+ 100 &+ UInt64(slot))
                convolution.withMutableSpan(of: Float.self) { span in
                    for index in 0 ..< span.count { span[index] = taps[index] }
                }
                delta.withMutableSpan(of: Float.self) { span in
                    for index in 0 ..< span.count { span[index] = matrices[index] }
                }
            }
        }
    }

    private func bits(_ store: RecurrentStateStore) -> [[UInt32]] {
        (0 ..< store.shape.layerCount)
            .flatMap { slot in
                store.withState(ofRecurrentLayer: slot) { convolution, delta in
                    [convolution, delta]
                        .map { tensor in
                            tensor.withSpan(of: Float.self) { span in
                                (0 ..< span.count).map { span[$0].bitPattern }
                            }
                        }
                }
            }
    }

    @Test
    func `a host failure cannot be uploaded or checkpointed into a valid device state`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try MetalKeyValueCache(shape: try shape(), on: backend)
        let store = try #require(cache.recurrentStore)
        fill(store, seed: 19)
        try cache.saveCheckpoint()
        store.invalidateAfterFailure()
        let before = bits(store)
        #expect(!store.isIntact)
        #expect(throws: EngineError.cacheStateInvalid) { try cache.claimRecurrentStateForDevice() }
        #expect(throws: EngineError.cacheStateInvalid) { try cache.requireRecurrentStateIntact() }
        #expect(throws: EngineError.cacheStateInvalid) { try cache.saveCheckpoint() }
        #expect(throws: EngineError.cacheStateInvalid) { try cache.restoreCheckpoint() }
        cache.uploadRecurrentState()
        #expect(!store.isIntact)
        #expect(throws: EngineError.cacheStateInvalid) { try cache.claimRecurrentStateForDevice() }
        #expect(bits(store) == before)
        cache.reset()
        #expect(store.isIntact)
        try cache.claimRecurrentStateForDevice()
    }

    @Test
    func `a cache for a hybrid model has a device mirror, and one for a dense model has none`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let hybrid = try MetalKeyValueCache(shape: try shape(), on: backend)
        #expect(hybrid.recurrentPlanes != nil)
        #expect(hybrid.recurrentState != nil)
        let dense = try MetalKeyValueCache(
            shape: try KeyValueCacheShape(
                layerCount: 1, keyValueHeadCount: 2, headDimension: 8, capacity: 4,
                budgetBytes: 1 << 20),
            on: backend)
        #expect(dense.recurrentPlanes == nil)
        #expect(dense.recurrentState == nil)
    }

    @Test
    func `an upload then a read-back returns the host state bit for bit`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try MetalKeyValueCache(shape: try shape(), on: backend)
        let store = try #require(cache.recurrentStore)
        fill(store, seed: 7)
        let before = bits(store)
        cache.uploadRecurrentState()

        // Wipe the host copy so that a read-back that did nothing could not pass.
        for slot in 0 ..< store.shape.layerCount {
            store.withState(ofRecurrentLayer: slot) { convolution, delta in
                convolution.withMutableSpan(of: Float.self) { span in
                    for index in 0 ..< span.count { span[index] = 0 }
                }
                delta.withMutableSpan(of: Float.self) { span in
                    for index in 0 ..< span.count { span[index] = 0 }
                }
            }
        }
        #expect(bits(store) != before)

        cache.recurrentAuthority.withLock { $0 = .device }
        cache.readBackRecurrentState()
        #expect(bits(store) == before)
        #expect(cache.recurrentAuthority.withLock { $0 } == .coherent)
    }

    @Test
    func `the device layout is layer after layer in the host store's own order`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try MetalKeyValueCache(shape: try shape(), on: backend)
        let planes = try #require(cache.recurrentPlanes)
        let store = try #require(cache.recurrentStore)
        fill(store, seed: 11)
        cache.uploadRecurrentState()
        let convolution = unsafe planes.convolution.contents().assumingMemoryBound(to: UInt32.self)
        let delta = unsafe planes.delta.contents().assumingMemoryBound(to: UInt32.self)
        let expected = bits(store)
        for slot in 0 ..< planes.layerCount {
            let taps = (0 ..< planes.convolutionStride)
                .map { unsafe convolution[slot * planes.convolutionStride + $0] }
            let matrices = (0 ..< planes.deltaStride)
                .map { unsafe delta[slot * planes.deltaStride + $0] }
            #expect(taps == expected[2 * slot], "convolution history of block \(slot)")
            #expect(matrices == expected[2 * slot + 1], "delta state of block \(slot)")
        }
    }

    @Test
    func `asking for the host state after a region ran reads the device back first`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try MetalKeyValueCache(shape: try shape(), on: backend)
        let planes = try #require(cache.recurrentPlanes)
        // What a region would have written, written directly, then claimed as the device's.
        let written = pattern(count: planes.layerCount * planes.deltaStride, seed: 5)
        let delta = unsafe planes.delta.contents().assumingMemoryBound(to: Float.self)
        for index in written.indices { unsafe delta[index] = written[index] }
        try cache.claimRecurrentStateForDevice()
        #expect(cache.recurrentAuthority.withLock { $0 } == .device)

        let store = try #require(cache.recurrentState)
        #expect(cache.recurrentAuthority.withLock { $0 } == .host)
        let readBack = bits(store)
        for slot in 0 ..< planes.layerCount {
            let expected = written[(slot * planes.deltaStride) ..< ((slot + 1) * planes.deltaStride)]
                .map(\.bitPattern)
            #expect(readBack[2 * slot + 1] == expected, "delta state of block \(slot)")
        }
    }

    @Test
    func `a host rewrite reaches the device before the next region claims it`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try MetalKeyValueCache(shape: try shape(), on: backend)
        let planes = try #require(cache.recurrentPlanes)
        let store = try #require(cache.recurrentState)
        fill(store, seed: 19)
        // The device mirror is still zero; claiming it for a region must upload first.
        let stale = unsafe planes.delta.contents().assumingMemoryBound(to: UInt32.self)
        #expect(unsafe stale[2] == 0)
        try cache.claimRecurrentStateForDevice()
        let expected = bits(store)
        let convolution = unsafe planes.convolution.contents().assumingMemoryBound(to: UInt32.self)
        let slotTwo = (0 ..< planes.convolutionStride)
            .map { unsafe convolution[2 * planes.convolutionStride + $0] }
        #expect(slotTwo == expected[4])
    }

    @Test
    func `a reset clears both copies and leaves them coherent`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try MetalKeyValueCache(shape: try shape(), on: backend)
        let store = try #require(cache.recurrentState)
        fill(store, seed: 23)
        cache.uploadRecurrentState()
        store.advance(by: 9)
        cache.reset()
        #expect(store.consumedTokenCount == 0)
        #expect(bits(store).allSatisfy { $0.allSatisfy { $0 == 0 } })
        let planes = try #require(cache.recurrentPlanes)
        let raw = unsafe planes.delta.contents().assumingMemoryBound(to: UInt32.self)
        #expect((0 ..< planes.deltaStride).allSatisfy { unsafe raw[$0] == 0 })
        #expect(cache.recurrentAuthority.withLock { $0 } == .coherent)
    }

    /// A copy of the state taken for a chained batch, stood in for here by the two calls a submission makes.
    private func holdBatchStart(_ cache: MetalKeyValueCache) throws {
        _ = try #require(cache.recurrentSnapshotBuffers())
        cache.noteBatchStart(consumed: 3)
        #expect(cache.holdsBatchStartState)
    }

    @Test
    func `a reset, a host write and an upload each end the claim to a batch's start`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try MetalKeyValueCache(shape: try shape(), on: backend)
        try holdBatchStart(cache)
        cache.reset()
        #expect(!cache.holdsBatchStartState, "a reset must not leave the last sequence's state to return to")
        #expect(throws: EngineError.self) { try cache.rewindRecurrentStateToBatchStart() }

        try holdBatchStart(cache)
        _ = cache.recurrentState
        #expect(!cache.holdsBatchStartState, "a caller handed the host store may rewrite it")

        try holdBatchStart(cache)
        cache.uploadRecurrentState()
        #expect(!cache.holdsBatchStartState)

        try holdBatchStart(cache)
        try cache.claimRecurrentStateForDevice()
        #expect(!cache.holdsBatchStartState, "a region about to run moves the state on")
    }

    @Test
    func `the cache reports the recurrent state and its saved copy among its resident bytes`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try MetalKeyValueCache(shape: try shape(), on: backend)
        let planes = try #require(cache.recurrentPlanes)
        let live = planes.convolution.length + planes.delta.length
        let keysAndValues = cache.planes.keys.length + cache.planes.values.length
        #expect(cache.residentByteCount == keysAndValues + live)
        _ = try #require(cache.recurrentSnapshotBuffers())
        #expect(cache.residentByteCount == keysAndValues + 2 * live)
        _ = try cache.checkpointBuffers()
        #expect(cache.residentByteCount == keysAndValues + 3 * live, "the checkpoint's planes count too")
    }

    @Test
    func `a state a failed submission left is refused until a reset or an upload`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cache = try MetalKeyValueCache(shape: try shape(), on: backend)
        try holdBatchStart(cache)
        cache.markRecurrentStateLost()
        #expect(!cache.holdsBatchStartState)
        #expect(cache.recurrentState != nil, "the protocol's nil means a model without state, and nothing else")
        #expect(throws: EngineError.self) { try cache.claimRecurrentStateForDevice() }
        // The host path's first attention block appends, and is refused there.
        let width = cache.shape.keyValueHeadCount * cache.shape.headDimension
        let row = try MetalFixtures.tensor(shape: [width, 1], scheme: .none(.float32), seed: 1, name: "row")
        #expect(throws: EngineError.self) {
            try cache.append(keys: row, values: row, layer: 0, tokenCount: 1)
        }
        #expect(throws: EngineError.self) { _ = try cache.plan(layer: 0, tokenCount: 1) }
        cache.reset()
        #expect(cache.recurrentState != nil)
        try cache.claimRecurrentStateForDevice()

        cache.markRecurrentStateLost()
        cache.uploadRecurrentState()
        try cache.claimRecurrentStateForDevice()
    }
}
