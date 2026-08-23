import Foundation
import Testing

@testable import BasaltCore

/// The reader is the only thing standing between a corrupt download and an
/// out-of-bounds read, so its failure cases matter more than its happy path.
@Suite("ByteReader")
struct ByteReaderTests {
    private let sample = Data([
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
        0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
    ])

    @Test func `integers are read little-endian at every width`() throws {
        var reader = ByteReader(sample)
        #expect(try reader.readUInt8() == 0x01)
        #expect(try reader.readInteger(UInt16.self) == 0x0302)
        #expect(reader.offset == 3)
        try reader.seek(to: 0)
        #expect(try reader.readInteger(UInt32.self) == 0x0403_0201)
        #expect(try reader.readInteger(UInt32.self) == 0x0807_0605)
        #expect(try reader.readInteger(Int32.self) == -1)
    }

    @Test func `a read past the end throws rather than faulting`() {
        var reader = ByteReader(Data([0x01, 0x02]))
        #expect(throws: EngineError.truncatedFile(path: "<memory>", needed: 4, available: 2)) {
            try reader.readInteger(UInt32.self)
        }
    }

    @Test func `a slice with a non-zero start index is read from its own beginning`() throws {
        // Data slices keep the parent's indices. Reading one as if it started
        // at 0 is the classic Foundation bug, and it silently returns the wrong
        // bytes rather than crashing, so it gets its own test.
        let slice = sample[8...]
        var reader = ByteReader(slice)
        #expect(try reader.readInteger(UInt32.self) == 0xFFFF_FFFF)
        #expect(try reader.readInteger(UInt32.self) == 0)
        #expect(reader.isAtEnd)
    }

    @Test func `floats are read from their bit patterns`() throws {
        var bytes = littleEndian(Float(-2.5).bitPattern)
        bytes.append(littleEndian(Double(1e100).bitPattern))
        var reader = ByteReader(bytes)
        #expect(try reader.readFloat32() == -2.5)
        #expect(try reader.readFloat64() == 1e100)
    }

    @Test func `alignment advances to the next multiple and no further`() throws {
        var reader = ByteReader(Data(repeating: 0, count: 96))
        try reader.seek(to: 33)
        try reader.align(to: 32)
        #expect(reader.offset == 64)
        // Already aligned: stays put. Getting this wrong shifts every tensor.
        try reader.align(to: 32)
        #expect(reader.offset == 64)
        try reader.align(to: 1)
        #expect(reader.offset == 64)
    }

    @Test func `a length-prefixed string round-trips, including multi-byte UTF-8`() throws {
        let text = "blk.0.attn_q.weight — ünïcödé"
        let utf8 = Data(text.utf8)
        var bytes = littleEndian(UInt64(utf8.count))
        bytes.append(utf8)
        var reader = ByteReader(bytes)
        #expect(try reader.readLengthPrefixedString() == text)
    }

    @Test func `an absurd string length is refused before it is allocated`() {
        // A corrupt length field is otherwise a request to allocate 16 exabytes,
        // and the process dies before the error can be reported.
        let bytes = littleEndian(UInt64.max)
        var reader = ByteReader(bytes)
        #expect(throws: EngineError.self) { try reader.readLengthPrefixedString() }
    }

    @Test func `invalid UTF-8 is an error, not a replacement character`() {
        var bytes = littleEndian(UInt64(2))
        bytes.append(contentsOf: [0xC3, 0x28])
        var reader = ByteReader(bytes)
        #expect(throws: EngineError.self) { try reader.readLengthPrefixedString() }
    }

    @Test func `seeking outside the buffer throws in both directions`() {
        var reader = ByteReader(sample)
        #expect(throws: EngineError.self) { try reader.seek(to: -1) }
        #expect(throws: EngineError.self) { try reader.seek(to: 17) }
        // The end itself is a legal position.
        #expect(throws: Never.self) { try reader.seek(to: 16) }
    }
}


/// Little-endian bytes of a fixed-width integer, assembled without pointers so
/// the test fixtures stay inside the same memory-safety rules as the code they
/// exercise.
func littleEndian<T: FixedWidthInteger>(_ value: T) -> Data {
    var remaining = value.littleEndian
    var bytes = Data(capacity: MemoryLayout<T>.size)
    for _ in 0..<MemoryLayout<T>.size {
        bytes.append(UInt8(truncatingIfNeeded: remaining))
        remaining >>= 8
    }
    return bytes
}
