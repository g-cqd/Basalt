import Testing

@testable import BasaltCore

@Suite("Tensor storage byte counts")
struct TensorByteCountTests {
    @Test func representableBoundary() throws {
        let count = Int.max / 4
        #expect(try QuantisationScheme.none(.float32).byteCount(forElements: count) == count * 4)
        #expect(try QuantisationScheme.none(.float32).byteCount(forElements: 0) == 0)
    }

    @Test(arguments: [Int.max / 4 + 1, Int.max])
    func overflowingStorage(count: Int) {
        #expect(throws: EngineError.self) {
            try QuantisationScheme.none(.float32).byteCount(forElements: count)
        }
    }

    @Test(arguments: [
        QuantisationScheme.opaque(name: "zero", blockElementCount: 0, blockByteCount: 4),
        .opaque(name: "negative", blockElementCount: 1, blockByteCount: -1),
        .mlxAffine(bits: 4, groupSize: 1 << 62)
    ])
    func invalidPacking(scheme: QuantisationScheme) {
        #expect(throws: EngineError.self) { try scheme.byteCount(forElements: 0) }
    }

    @Test func negativeCount() {
        #expect(throws: EngineError.self) {
            try QuantisationScheme.none(.float32).byteCount(forElements: -1)
        }
    }
}
