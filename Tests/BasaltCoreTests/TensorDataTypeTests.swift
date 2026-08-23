import Testing

@testable import BasaltCore

@Suite("TensorDataType")
struct TensorDataTypeTests {
    @Test func `every element type reports the byte width the hardware actually reads`() {
        #expect(TensorDataType.float32.byteWidth == 4)
        #expect(TensorDataType.float16.byteWidth == 2)
        #expect(TensorDataType.bfloat16.byteWidth == 2)
        #expect(TensorDataType.int32.byteWidth == 4)
        #expect(TensorDataType.int8.byteWidth == 1)
        #expect(TensorDataType.uint8.byteWidth == 1)
    }

    @Test func `floating-point types are distinguishable from integer ones`() {
        #expect(TensorDataType.float32.isFloatingPoint)
        #expect(TensorDataType.float16.isFloatingPoint)
        #expect(TensorDataType.bfloat16.isFloatingPoint)
        #expect(!TensorDataType.int32.isFloatingPoint)
        #expect(!TensorDataType.int8.isFloatingPoint)
    }

    @Test func `byte counts multiply out without overflow at model scale`() {
        // A 128k-vocab embedding at 4096 wide in fp16 is 1 GiB; the arithmetic
        // must not be done in Int32.
        #expect(TensorDataType.float16.byteCount(forElements: 128_256 * 4096) == 1_050_673_152)
        #expect(TensorDataType.float32.byteCount(forElements: 0) == 0)
    }

    @Test func `the wire name round-trips so calibration files stay readable`() throws {
        for type in TensorDataType.allCases {
            #expect(TensorDataType(rawValue: type.rawValue) == type)
        }
        #expect(TensorDataType.float16.rawValue == "f16")
        #expect(TensorDataType.bfloat16.rawValue == "bf16")
    }
}
