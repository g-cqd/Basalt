import Testing

@testable import BasaltCore

@Suite("Host mixed-layer KV storage")
struct HostKeyValueStorageTests {
    private func plan(_ type: TensorDataType) throws -> KeyValueCachePlan {
        try KeyValueCachePlan(
            layers: [
                KeyValueLayerShape(keyValueHeadCount: 2, keyDimension: 2, valueDimension: 3, capacity: 3),
                KeyValueLayerShape(keyValueHeadCount: 1, keyDimension: 4, valueDimension: 2, capacity: 2)
            ], storage: .none(type), recurrentByteCount: 17, budgetBytes: 1024)
    }

    private func read(
        _ storage: HostKeyValueStorage, plane: KeyValuePlane,
        window: KeyValueRingWindow, elements: Int
    ) throws -> [Float] {
        var result = MutableTensor(dataType: .float32, shape: try TensorShape([elements + 2]))
        result.withMutableSpan(of: Float.self) { $0.update(repeating: -999) }
        try storage.read(plane, window: window, into: &result)
        return try result.toFloat32Array()
    }

    @Test(arguments: [TensorDataType.float16, .float32])
    func `unequal key and value widths occupy independent layer spans and unwrap both planes`(type: TensorDataType)
        throws
    {
        var storage = try HostKeyValueStorage(plan: plan(type))
        #expect(storage.residentByteCount == (type == .float16 ? 84 : 168))
        try storage.write(
            keys: [1, 2, 3, 4, 11, 12, 13, 14, 21, 22, 23, 24],
            values: [101, 102, 103, 104, 105, 106, 111, 112, 113, 114, 115, 116, 121, 122, 123, 124, 125, 126],
            span: KeyValueRingSpan(layer: 0, start: 2, count: 3))
        try storage.write(
            keys: [31, 32, 33, 34, 41, 42, 43, 44], values: [201, 202, 211, 212],
            span: KeyValueRingSpan(layer: 1, start: 1, count: 2))
        #expect(
            try read(
                storage, plane: .keys, window: KeyValueRingWindow(layer: 0, head: 0, start: 2, length: 3), elements: 6)
                == [1, 2, 11, 12, 21, 22, -999, -999])
        #expect(
            try read(
                storage, plane: .keys, window: KeyValueRingWindow(layer: 0, head: 1, start: 2, length: 3), elements: 6)
                == [3, 4, 13, 14, 23, 24, -999, -999])
        #expect(
            try read(
                storage, plane: .values, window: KeyValueRingWindow(layer: 0, head: 1, start: 2, length: 3), elements: 9
            )
                == [104, 114, 124, 105, 115, 125, 106, 116, 126, -999, -999])
        #expect(
            try read(
                storage, plane: .keys, window: KeyValueRingWindow(layer: 1, head: 0, start: 1, length: 2), elements: 8)
                == [31, 32, 33, 34, 41, 42, 43, 44, -999, -999])
        #expect(
            try read(
                storage, plane: .values, window: KeyValueRingWindow(layer: 1, head: 0, start: 1, length: 2), elements: 4
            )
                == [201, 211, 202, 212, -999, -999])
        // Reuse an already occupied slot without touching the other layer or the other head.
        try storage.write(
            keys: [51, 52, 53, 54], values: [301, 302, 303, 304, 305, 306],
            span: KeyValueRingSpan(layer: 0, start: 0, count: 1))
        #expect(
            try read(
                storage, plane: .keys, window: KeyValueRingWindow(layer: 0, head: 1, start: 1, length: 3), elements: 6)
                == [23, 24, 3, 4, 53, 54, -999, -999])
        #expect(
            try read(
                storage, plane: .values, window: KeyValueRingWindow(layer: 0, head: 0, start: 1, length: 3), elements: 9
            )
                == [121, 101, 301, 122, 102, 302, 123, 103, 303, -999, -999])
        #expect(
            try read(
                storage, plane: .values, window: KeyValueRingWindow(layer: 1, head: 0, start: 1, length: 2), elements: 4
            )
                == [201, 211, 202, 212, -999, -999])
    }

    @Test func `float32 storage preserves values that half precision would lose`() throws {
        var storage = try HostKeyValueStorage(plan: plan(.float32))
        let keys: [Float] = [70000, -70000, .leastNonzeroMagnitude, 0.1]
        let values: [Float] = [.greatestFiniteMagnitude, .leastNormalMagnitude]
        try storage.write(keys: keys, values: values, span: KeyValueRingSpan(layer: 1, start: 0, count: 1))
        #expect(
            try read(
                storage, plane: .keys, window: KeyValueRingWindow(layer: 1, head: 0, start: 0, length: 1), elements: 4
            )
            .map(\.bitPattern)
                == (keys + [-999, -999]).map(\.bitPattern))
        #expect(
            try read(
                storage, plane: .values, window: KeyValueRingWindow(layer: 1, head: 0, start: 0, length: 1), elements: 2
            )
            .map(\.bitPattern)
                == (values + [-999, -999]).map(\.bitPattern))
    }

    @Test func `both source widths are checked before either existing plane changes`() throws {
        var storage = try HostKeyValueStorage(plan: plan(.float32))
        try storage.write(
            keys: [1, 2, 3, 4], values: [5, 6, 7, 8, 9, 10],
            span: KeyValueRingSpan(layer: 0, start: 0, count: 1))
        #expect(throws: EngineError.self) {
            try storage.write(
                keys: [91, 92, 93, 94], values: [],
                span: KeyValueRingSpan(layer: 0, start: 0, count: 1))
        }
        #expect(
            try read(
                storage, plane: .keys, window: KeyValueRingWindow(layer: 0, head: 0, start: 0, length: 1), elements: 2)
                == [1, 2, -999, -999])
        #expect(
            try read(
                storage, plane: .values, window: KeyValueRingWindow(layer: 0, head: 1, start: 0, length: 1), elements: 3
            )
                == [8, 9, 10, -999, -999])
    }

    @Test(arguments: [
        KeyValueRingSpan(layer: -1, start: 0, count: 1),
        KeyValueRingSpan(layer: 2, start: 0, count: 1),
        KeyValueRingSpan(layer: 0, start: -1, count: 1),
        KeyValueRingSpan(layer: 0, start: 3, count: 1),
        KeyValueRingSpan(layer: 0, start: 0, count: 0),
        KeyValueRingSpan(layer: 0, start: 0, count: Int.max)
    ])
    func `invalid writes refuse before indexing sizing or changing buffers`(span: KeyValueRingSpan) throws {
        var storage = try HostKeyValueStorage(plan: plan(.float32))
        #expect(throws: EngineError.self) { try storage.write(keys: [], values: [], span: span) }
        #expect(
            try read(
                storage, plane: .keys, window: KeyValueRingWindow(layer: 1, head: 0, start: 0, length: 2), elements: 8)
                == [0, 0, 0, 0, 0, 0, 0, 0, -999, -999])
    }

    @Test func `read validation preserves the caller buffer and empty reads preserve its tail`() throws {
        let storage = try HostKeyValueStorage(plan: plan(.float16))
        #expect(throws: EngineError.self) {
            try read(
                storage, plane: .values, window: KeyValueRingWindow(layer: 0, head: 2, start: 0, length: 1), elements: 3
            )
        }
        #expect(throws: EngineError.self) {
            try read(
                storage, plane: .values, window: KeyValueRingWindow(layer: 0, head: 0, start: 0, length: Int.max),
                elements: 3)
        }
        var small = MutableTensor(dataType: .float32, shape: try TensorShape([1]))
        small.withMutableSpan(of: Float.self) { $0[0] = 77 }
        #expect(throws: EngineError.self) {
            try storage.read(.keys, window: KeyValueRingWindow(layer: 0, head: 0, start: 0, length: 1), into: &small)
        }
        #expect(try small.toFloat32Array() == [77])
        #expect(
            try read(
                storage, plane: .keys, window: KeyValueRingWindow(layer: 0, head: 0, start: 0, length: 0), elements: 0)
                == [-999, -999])
    }

    @Test func `q8 planning does not imply mixed q8 storage execution`() throws {
        let layers = try [KeyValueLayerShape(keyValueHeadCount: 1, keyDimension: 32, valueDimension: 64, capacity: 2)]
        let plan = try KeyValueCachePlan(layers: layers, storage: .q8_0, budgetBytes: 1024)
        #expect(throws: EngineError.self) { try HostKeyValueStorage(plan: plan) }
    }
}
