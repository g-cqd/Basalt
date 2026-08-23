import Foundation
import Testing

@testable import BasaltCore

@Suite("TensorShape and views")
struct TensorShapeTests {
    @Test func `element count is the product, and empty shapes are legal`() throws {
        #expect(try TensorShape([4096, 32]).elementCount == 131_072)
        #expect(try TensorShape([]).elementCount == 1)
        #expect(try TensorShape([0]).elementCount == 0)
        #expect(try TensorShape([1]).elementCount == 1)
    }

    @Test func `a negative extent is rejected, because a file can state one`() {
        #expect(throws: EngineError.invalidShape(dimensions: [4, -1])) {
            try TensorShape([4, -1])
        }
    }

    @Test func `a shape whose product overflows is rejected rather than wrapping`() {
        // A corrupt header can claim this. Wrapping would produce a small
        // positive element count and a confident, wrong byte range.
        #expect(throws: EngineError.self) {
            try TensorShape([Int.max, 2])
        }
    }

    @Test func `vectors are recognised however many degenerate axes they carry`() throws {
        #expect(try TensorShape([4096]).isVector)
        #expect(try TensorShape([4096, 1]).isVector)
        #expect(try TensorShape([4096, 1, 1]).isVector)
        #expect(try !TensorShape([4096, 2]).isVector)
        #expect(try TensorShape([4096, 2]).isMatrix)
    }

    @Test func `shapes print outermost-first, the way model cards do`() throws {
        #expect(try TensorShape([4096, 32]).description == "[32 x 4096]")
    }

    @Test func `a descriptor derives its byte count from shape and packing`() throws {
        let descriptor = try TensorDescriptor(
            name: "blk.0.attn_q.weight", shape: TensorShape([4096, 4096]),
            quantisation: .q4_K, dataOffset: 0)
        // 16 777 216 weights / 256 per block * 144 bytes.
        #expect(descriptor.byteCount == 9_437_184)
        #expect(descriptor.elementCount == 16_777_216)
    }

    @Test func `a tensor whose shape is not a whole number of blocks fails at load`() throws {
        #expect(throws: EngineError.misalignedTensor(elements: 100, blockSize: 256)) {
            try TensorDescriptor(
                name: "bad", shape: TensorShape([100]), quantisation: .q4_K, dataOffset: 0)
        }
    }

    @Test func `a view whose bytes do not match its descriptor is refused`() throws {
        let descriptor = try TensorDescriptor(
            name: "t", shape: TensorShape([32]), quantisation: .q4_0, dataOffset: 0)
        #expect(descriptor.byteCount == 18)
        #expect(throws: EngineError.self) {
            try TensorView(descriptor: descriptor, bytes: Data(count: 17))
        }
        #expect(throws: Never.self) {
            try TensorView(descriptor: descriptor, bytes: Data(count: 18))
        }
    }

    @Test func `a mutable tensor allocates exactly its shape and widens to f32`() throws {
        var tensor = MutableTensor(dataType: .float32, shape: try TensorShape([4]))
        #expect(tensor.elementCount == 4)
        unsafe tensor.withUnsafeMutableBytes { raw in
            unsafe raw.storeBytes(of: Float(1.5), toByteOffset: 0, as: Float.self)
        }
        #expect(try tensor.toFloat32Array() == [1.5, 0, 0, 0])

        var half = MutableTensor(dataType: .float16, shape: try TensorShape([2]))
        unsafe half.withUnsafeMutableBytes { raw in
            unsafe raw.storeBytes(of: Float16(-3), toByteOffset: 0, as: Float16.self)
        }
        #expect(try half.toFloat32Array() == [-3, 0])
    }

    @Test func `wrapping bytes of the wrong length is a shape mismatch`() throws {
        #expect(throws: EngineError.self) {
            try MutableTensor(
                dataType: .float32, shape: TensorShape([4]), bytes: Data(count: 12))
        }
    }
}
