import Testing

@testable import BasaltCore

@Suite("Mixed-layer KV planning")
struct KeyValueCachePlanTests {
    private func mixedLayers() throws -> [KeyValueLayerShape] {
        try [
            KeyValueLayerShape(keyValueHeadCount: 1, keyDimension: 4, valueDimension: 6, capacity: 3),
            KeyValueLayerShape(keyValueHeadCount: 2, keyDimension: 8, valueDimension: 4, capacity: 2)
        ]
    }

    @Test func `independent arenas use exact prefix spans rather than maximum-width padding`() throws {
        let plan = try KeyValueCachePlan(layers: mixedLayers(), recurrentByteCount: 17, budgetBytes: 173)
        #expect(plan.keyByteCount == 88)
        #expect(plan.valueByteCount == 68)
        #expect(plan.recurrentByteCount == 17)
        #expect(plan.byteCount == 173)
        #expect(plan.layers.map(\.keyByteOffset) == [0, 24])
        #expect(plan.layers.map(\.valueByteOffset) == [0, 36])
        #expect(plan.layers.map(\.keyByteCount) == [24, 64])
        #expect(plan.layers.map(\.valueByteCount) == [36, 32])
        #expect(plan.layers.map(\.shape.capacity) == [3, 2])
    }

    @Test func `the inclusive budget counts recurrent bytes too`() throws {
        #expect(throws: EngineError.allocationTooLarge(requested: 173, limit: 172)) {
            try KeyValueCachePlan(layers: mixedLayers(), recurrentByteCount: 17, budgetBytes: 172)
        }
        let recurrentOnly = try KeyValueCachePlan(layers: [], recurrentByteCount: 32, budgetBytes: 32)
        #expect(recurrentOnly.layers.isEmpty)
        #expect(recurrentOnly.keyByteCount == 0)
        #expect(recurrentOnly.valueByteCount == 0)
        #expect(recurrentOnly.byteCount == 32)
        #expect(throws: EngineError.self) {
            try KeyValueCachePlan(layers: [], recurrentByteCount: -1, budgetBytes: .max)
        }
    }

    @Test func `q8 headers are counted separately for each key and value head`() throws {
        let layer = try KeyValueLayerShape(
            keyValueHeadCount: 2, keyDimension: 32, valueDimension: 64, capacity: 3)
        let plan = try KeyValueCachePlan(layers: [layer], storage: .q8_0, budgetBytes: .max)
        #expect(plan.keyByteCount == 204)
        #expect(plan.valueByteCount == 408)
        #expect(plan.byteCount == 612)
    }

    @Test(arguments: [(key: 16, value: 64), (key: 32, value: 48)])
    func `a neighbouring plane cannot hide an incomplete packing block`(widths: (key: Int, value: Int)) throws {
        let layer = try KeyValueLayerShape(
            keyValueHeadCount: 2, keyDimension: widths.key, valueDimension: widths.value, capacity: 4)
        #expect(throws: EngineError.self) {
            try KeyValueCachePlan(layers: [layer], storage: .q8_0, budgetBytes: .max)
        }
    }

    @Test func `uniform plans reproduce the existing uniform footprint`() throws {
        let layer = try KeyValueLayerShape(
            keyValueHeadCount: 2, keyDimension: 8, valueDimension: 8, capacity: 5)
        let plan = try KeyValueCachePlan(layers: [layer, layer, layer], budgetBytes: .max)
        let uniform = try KeyValueCacheShape(
            layerCount: 3, keyValueHeadCount: 2, headDimension: 8, capacity: 5, budgetBytes: .max)
        #expect(plan.byteCount == 960)
        #expect(plan.byteCount == uniform.byteCount)
        #expect(plan.layers.map(\.keyByteOffset) == [0, 160, 320])
    }

    @Test func `oversized layers and recurrent reservations throw before tensor allocation`() throws {
        let huge = try KeyValueLayerShape(
            keyValueHeadCount: .max, keyDimension: 2, valueDimension: 2, capacity: 1)
        #expect(throws: EngineError.self) { try KeyValueCachePlan(layers: [huge], budgetBytes: .max) }
        let small = try KeyValueLayerShape(
            keyValueHeadCount: 1, keyDimension: 2, valueDimension: 2, capacity: 1)
        #expect(throws: EngineError.self) {
            try KeyValueCachePlan(layers: [small], recurrentByteCount: .max, budgetBytes: .max)
        }
        let nearLimit = try KeyValueLayerShape(
            keyValueHeadCount: 1, keyDimension: 2, valueDimension: 2, capacity: Int.max / 4)
        #expect(throws: EngineError.self) {
            try KeyValueCachePlan(layers: [nearLimit, small], budgetBytes: .max)
        }
    }

    @Test func `unsupported codecs are not described as executable cache storage`() throws {
        #expect(throws: EngineError.self) {
            try KeyValueCachePlan(layers: mixedLayers(), storage: .mlxAffine(bits: 4, groupSize: 32), budgetBytes: .max)
        }
    }

    @Test func `an empty capacity list cannot hide malformed geometry overrides`() throws {
        let geometry = try AttentionLayerGeometry(headCount: 1, keyValueHeadCount: 1, keyDimension: 2)
        let model = ArchitectureFixtures.metadata(layerCount: 0, layerAttention: [geometry])
        #expect(throws: EngineError.shapeMismatch(expected: [0], actual: [1])) {
            try KeyValueCachePlan(architecture: model, capacities: [], budgetBytes: .max)
        }
    }

    @Test func `architecture planning skips recurrent slots and preserves their reservation`() throws {
        let linear = try LinearAttentionGeometry(
            convolutionWidth: 2, keyHeadCount: 1, valueHeadCount: 1,
            keyHeadDimension: 2, valueHeadDimension: 2, valueHeadOrder: .tiled)
        let geometry = try AttentionLayerGeometry(
            headCount: 4, keyValueHeadCount: 1, keyDimension: 32, valueDimension: 16, ropeDimension: 8)
        let model = ArchitectureFixtures.metadata(
            layerCount: 2, hybrid: HybridLayout(linearAttention: linear, isLinear: [true, false]),
            layerAttention: [geometry, geometry])
        #expect(try model.attentionGeometry(atLayer: 0) == nil)
        let plan = try KeyValueCachePlan(architecture: model, capacities: [8, 4], budgetBytes: .max)
        #expect(plan.layers.count == 1)
        #expect(plan.layers.first?.shape.capacity == 4)
        #expect(plan.keyByteCount == 256)
        #expect(plan.valueByteCount == 128)
        #expect(plan.recurrentByteCount == 40)
        #expect(plan.byteCount == 424)
        #expect(throws: EngineError.shapeMismatch(expected: [2], actual: [0])) {
            try KeyValueCachePlan(architecture: model, capacities: [], budgetBytes: .max)
        }
    }
}
