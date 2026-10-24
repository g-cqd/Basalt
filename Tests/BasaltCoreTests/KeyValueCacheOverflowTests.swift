import Testing

@testable import BasaltCore

@Suite("Cache size overflow refusal")
struct KeyValueCacheOverflowTests {
    @Test(arguments: [
        (layers: Int.max, heads: 1, dimension: 2, capacity: 1),
        (layers: 1, heads: 1, dimension: 2, capacity: Int.max)
    ])
    func `unrepresentable cache footprints throw without allocating`(
        input: (layers: Int, heads: Int, dimension: Int, capacity: Int)
    ) {
        #expect(throws: EngineError.self) {
            try KeyValueCacheShape(
                layerCount: input.layers, keyValueHeadCount: input.heads,
                headDimension: input.dimension, capacity: input.capacity, budgetBytes: .max)
        }
    }

    @Test(arguments: [1, Int.max])
    func `recurrent reservations cannot overflow either their product or the combined budget`(layers: Int) throws {
        let geometry = try LinearAttentionGeometry(
            convolutionWidth: 2, keyHeadCount: 1, valueHeadCount: 1,
            keyHeadDimension: 2, valueHeadDimension: 2, valueHeadOrder: .tiled)
        let state = RecurrentStateShape(geometry: geometry, layerCount: layers)
        #expect(throws: EngineError.self) {
            try KeyValueCacheShape(
                layerCount: 1, keyValueHeadCount: 1, headDimension: 1,
                capacity: Int.max / 4, recurrent: state, budgetBytes: .max)
        }
    }

    @Test func `logical element overflow is refused even when packed bytes would fit`() {
        #expect(throws: EngineError.self) {
            try KeyValueCacheShape(
                layerCount: 1, keyValueHeadCount: 1, headDimension: 32,
                capacity: Int.max / 64 + 1, storage: .q4_0, budgetBytes: .max)
        }
    }
}
