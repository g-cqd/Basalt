import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

/// Tiny files exercise hostile lengths without allocating the memory they claim.
@Suite("File range overflow refusal")
struct FileRangeOverflowTests {
    @Test(arguments: [UInt64(Int.max), UInt64(Int.max - 1024)])
    func ggufOffset(offset: UInt64) throws {
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.descriptors[0].offset = offset
        _ = try writer.withTemporaryFile { url in
            #expect(throws: EngineError.self) { try GGUFFormat.load(at: url) }
        }
    }

    @Test(arguments: [UInt64(Int.max / 4 + 1), UInt64(Int.max)])
    func ggufStorageSize(extent: UInt64) throws {
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.descriptors[0].dimensions = [extent]
        _ = try writer.withTemporaryFile { url in
            #expect(throws: EngineError.self) { try GGUFFormat.load(at: url) }
        }
    }

    @Test(arguments: [Int.max, Int.max - 8])
    func safetensorsEnd(end: Int) throws {
        var header = Data("{\"t\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,\(end)]}}".utf8)
        if header.count % 2 != 0 { header.append(UInt8(ascii: " ")) }
        var bytes = GGUFHeaderWriter.littleEndian(UInt64(header.count))
        bytes.append(header)
        bytes.append(Data(count: 4))
        _ = try GGUFHeaderWriter.withTemporaryFile(bytes) { url in
            #expect(throws: EngineError.self) { try SafetensorsFile(contentsOf: url) }
        }
    }
}
