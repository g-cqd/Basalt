import Testing

@testable import BasaltCore

@Suite("Layer attention geometry")
struct AttentionLayerGeometryTests {
    @Test func `key value and rotary widths are independent`() throws {
        let geometry = try AttentionLayerGeometry(
            headCount: 16, keyValueHeadCount: 4, keyDimension: 512,
            valueDimension: 256, ropeDimension: 128)
        #expect(geometry.headCount == 16)
        #expect(geometry.keyValueHeadCount == 4)
        #expect(geometry.keyDimension == 512)
        #expect(geometry.valueDimension == 256)
        #expect(geometry.ropeDimension == 128)
    }

    @Test(arguments: [
        (heads: 0, kv: 1, key: 8, value: 8, rope: 8),
        (heads: 1, kv: -1, key: 8, value: 8, rope: 8),
        (heads: 1, kv: 1, key: 0, value: 8, rope: 8),
        (heads: 1, kv: 1, key: 8, value: 0, rope: 8),
        (heads: 1, kv: 1, key: 8, value: 8, rope: 0),
        (heads: 1, kv: 1, key: 8, value: 8, rope: 3),
        (heads: 1, kv: 1, key: 8, value: 8, rope: 10)
    ])
    func `invalid declared geometry is refused`(
        input: (heads: Int, kv: Int, key: Int, value: Int, rope: Int)
    ) {
        #expect(throws: EngineError.self) {
            try AttentionLayerGeometry(
                headCount: input.heads, keyValueHeadCount: input.kv, keyDimension: input.key,
                valueDimension: input.value, ropeDimension: input.rope)
        }
    }

    @Test func `legacy metadata resolves its global geometry without overrides`() throws {
        let model = ArchitectureFixtures.metadata(layerCount: 2)
        let expected = try AttentionLayerGeometry(headCount: 4, keyValueHeadCount: 4, keyDimension: 16)
        #expect(try model.attentionGeometry(atLayer: 0) == expected)
        #expect(try model.attentionGeometry(atLayer: 1) == expected)
        for invalid in [-1, 2] {
            #expect(throws: EngineError.self) { try model.attentionGeometry(atLayer: invalid) }
        }
    }

    @Test func `explicit uniform declarations preserve the old cache and support checks`() throws {
        let geometry = try AttentionLayerGeometry(headCount: 4, keyValueHeadCount: 4, keyDimension: 16)
        let override = [geometry, geometry]
        let declared = ArchitectureFixtures.metadata(layerCount: 2, layerAttention: override)
        let legacy = ArchitectureFixtures.metadata(layerCount: 2)
        #expect(
            try KeyValueCacheShape(architecture: declared, capacity: 4, budgetBytes: .max)
                == KeyValueCacheShape(architecture: legacy, capacity: 4, budgetBytes: .max))
        _ = try ArchitectureSupport(of: SyntheticWeights.llama(layerAttention: override))
    }

    @Test func `nonuniform declarations are representable but cannot silently run uniformly`() throws {
        let local = try AttentionLayerGeometry(headCount: 4, keyValueHeadCount: 4, keyDimension: 16)
        let global = try AttentionLayerGeometry(
            headCount: 4, keyValueHeadCount: 2, keyDimension: 32, valueDimension: 24, ropeDimension: 8)
        let layers = [local, global]
        let model = ArchitectureFixtures.metadata(layerCount: 2, layerAttention: layers)
        #expect(try model.attentionGeometry(atLayer: 1) == global)
        #expect(throws: EngineError.self) {
            try KeyValueCacheShape(architecture: model, capacity: 4, budgetBytes: .max)
        }
        let weights = try SyntheticWeights.llama(layerAttention: layers)
        do {
            _ = try ArchitectureSupport(of: weights)
            Issue.record("uniform execution ignored a declared geometry override")
        } catch {
            if case .unsupportedArchitecture(let feature, _) = error {
                #expect(feature == "per-layer attention geometry")
            } else {
                Issue.record("unexpected refusal: \(error)")
            }
        }
    }

    @Test func `override counts are checked before indexing or allocating`() throws {
        let geometry = try AttentionLayerGeometry(headCount: 4, keyValueHeadCount: 4, keyDimension: 16)
        let model = ArchitectureFixtures.metadata(layerCount: 2, layerAttention: [geometry])
        #expect(throws: EngineError.shapeMismatch(expected: [2], actual: [1])) {
            try model.attentionGeometry(atLayer: 0)
        }
        #expect(throws: EngineError.self) {
            try KeyValueCacheShape(architecture: model, capacity: 1, budgetBytes: .max)
        }
    }
}
