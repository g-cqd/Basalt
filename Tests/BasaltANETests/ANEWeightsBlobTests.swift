import BasaltCore
import Testing

import struct Foundation.Data

@testable import BasaltANE

/// The packed constant file, byte for byte.
///
/// Worth testing at this level because the one mistake this layout invites —
/// pointing `BLOBFILE` at the data rather than at the header — **compiles
/// cleanly and returns wrong numbers**. There is no diagnostic and no crash,
/// only a model that says nothing sensible, so the offsets are pinned here.
@Suite("ANE weights blob")
struct ANEWeightsBlobTests {
    /// Reads a little-endian integer out of the packed bytes by shifting, so the
    /// test does not share a reinterpretation bug with the code it checks.
    private func read<T: FixedWidthInteger & UnsignedInteger>(
        _ blob: ANEWeightsBlob, at offset: Int
    ) -> T {
        var value = T.zero
        for byte in 0 ..< MemoryLayout<T>.size {
            value |= T(blob.bytes[offset + byte]) << (8 * byte)
        }
        return value
    }

    @Test func `the head carries a version and the fp16 dtype tag`() throws {
        let blob = ANEWeightsBlob(constants: [("w", Data(repeating: 1, count: 16))])
        #expect(read(blob, at: 0) as UInt32 == 1)
        // 2 is fp16 and is the only tag that compiles, which is why a quantised
        // weight cannot reach this backend without being unpacked first.
        #expect(read(blob, at: 4) as UInt32 == 2)
    }

    @Test func `each tensor gets a 64-byte header carrying its size and absolute offset`() throws {
        let blob = ANEWeightsBlob(constants: [
            ("first", Data(repeating: 0xAA, count: 100)),
            ("second", Data(repeating: 0xBB, count: 200))
        ])
        #expect(read(blob, at: 64) as UInt32 == 0xDEAD_BEEF)
        #expect(read(blob, at: 68) as UInt32 == 1)
        #expect(read(blob, at: 72) as UInt64 == 100)
        #expect(read(blob, at: 128) as UInt32 == 0xDEAD_BEEF)
        #expect(read(blob, at: 136) as UInt64 == 200)

        // Data offsets are absolute into this file, and each tensor starts on a
        // 4 KiB boundary.
        let firstOffset: UInt64 = read(blob, at: 80)
        let secondOffset: UInt64 = read(blob, at: 144)
        #expect(firstOffset == 4096)
        #expect(secondOffset == 8192)
        #expect(blob.bytes[Int(firstOffset)] == 0xAA)
        #expect(blob.bytes[Int(secondOffset)] == 0xBB)
    }

    @Test func `the offset handed out is the header's, not the data's`() throws {
        // The whole point. An offset of 4096 here would compile and be wrong.
        let blob = ANEWeightsBlob(constants: [
            ("first", Data(count: 16)), ("second", Data(count: 16))
        ])
        #expect(blob.headerOffset(of: "first") == 64)
        #expect(blob.headerOffset(of: "second") == 128)
        #expect(blob.headerOffset(of: "absent") == nil)
    }

    @Test func `a region with no constants still produces a blob`() throws {
        // `modelWithMILText:weights:optionsPlist:` returns nil for a nil weights
        // dictionary even when the graph reads nothing from it, so an empty
        // region needs an empty file rather than no file.
        let blob = ANEWeightsBlob(constants: [])
        #expect(blob.byteCount >= 128)
        #expect(read(blob, at: 0) as UInt32 == 1)
        #expect(read(blob, at: 4) as UInt32 == 2)
    }

    @Test func `the lowering's offsets agree with the blob it packed`() throws {
        // The text and the blob are produced in one pass and the offsets in the
        // text are the only thing tying them together; a mismatch is silent.
        let program = try MILLowering.lower(try TransformerBlockFixture.graph())
        let offsets = program.text.split(separator: "\n")
            .compactMap { line -> Int? in
                guard let range = line.range(of: "offset=uint64(") else { return nil }
                let rest = line[range.upperBound...]
                guard let close = rest.firstIndex(of: ")") else { return nil }
                return Int(rest[rest.startIndex ..< close])
            }
        #expect(offsets == [64, 128, 192, 256])
        for offset in offsets {
            #expect(offset < program.weights.count)
            #expect(offset % ANEWeightsBlob.headerStride == 0)
        }
    }

    @Test func `packed bytes survive the round trip`() throws {
        let payload = Data((0 ..< 64).map { UInt8(truncatingIfNeeded: $0 &* 7) })
        let blob = ANEWeightsBlob(constants: [("only", payload)])
        let offset: UInt64 = read(blob, at: 80)
        let stored = blob.bytes[Int(offset) ..< (Int(offset) + payload.count)]
        #expect(Array(stored) == Array(payload))
    }
}
