import Testing

@testable import BasaltCore

@Suite("Per-slot KV read cost")
struct KeyValueLayerReadCostTests {
    @Test func `the values own width and packing headers determine bytes beside one key head`() throws {
        let shape = try KeyValueLayerShape(keyValueHeadCount: 2, keyDimension: 32, valueDimension: 64, capacity: 4)
        #expect(try shape.bytesReadBesideOneKeyPlane(length: 3, storage: .none(.float32)) == 1920)
        #expect(try shape.bytesReadBesideOneKeyPlane(length: 3, storage: .none(.float16)) == 960)
        #expect(try shape.bytesReadBesideOneKeyPlane(length: 3, storage: .q8_0) == 510)
        #expect(throws: EngineError.self) { try shape.bytesReadBesideOneKeyPlane(length: 5, storage: .q8_0) }
    }

    @Test(arguments: [QuantisationScheme.none(.float16), .none(.float32), .q8_0])
    func `uniform per-slot cost preserves the existing descriptor term exactly`(storage: QuantisationScheme) throws {
        let uniform = try KeyValueCacheShape(
            layerCount: 3, keyValueHeadCount: 2, headDimension: 32,
            capacity: 4, storage: storage, budgetBytes: 1 << 20)
        let layer = KeyValueLayerShape(uniform: uniform)
        #expect(
            try layer.bytesReadBesideOneKeyPlane(length: 3, storage: storage)
                == uniform.bytesReadBesideOnePlane(length: 3))
        #expect(try layer.bytesReadBesideOneKeyPlane(length: 0, storage: storage) == 0)
    }
}
