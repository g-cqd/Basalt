import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

/// A GGUF copy with tensors replaced: the header and metadata byte for byte, the rest rebuilt and readable.
@Suite("GGUF writer")
struct GGUFWriterTests {
    /// Three tensors of three types, metadata of types the reader widens, and a distinct byte pattern in every tensor.
    static func source() throws -> Data {
        var writer = GGUFHeaderWriter()
        writer.pairs = [
            GGUFHeaderWriter.string("general.name", "writer-fixture"),
            GGUFHeaderWriter.uint32("general.alignment", 32),
            GGUFHeaderWriter.int32("fixture.signed", -5),
            GGUFHeaderWriter.float32("fixture.scale", 1.5),
            GGUFHeaderWriter.bool("fixture.flag", true)
        ]
        writer.descriptors = [
            .init(name: "a", dimensions: [8, 2], type: 0, offset: 0, byteCount: 64),
            .init(name: "b", dimensions: [32, 1], type: 8, offset: 64, byteCount: 34),
            .init(name: "c", dimensions: [4], type: 1, offset: 128, byteCount: 8)
        ]
        var bytes = writer.data()
        let layout = try GGUFHeaderWriter.withTemporaryFile(bytes) { url in
            try GGUFFormat.layout(of: try MappedFile(contentsOf: url), path: url.path)
        }
        for index in layout.dataOffset ..< bytes.count {
            bytes[bytes.startIndex + index] = UInt8(truncatingIfNeeded: index &* 7 &+ 3)
        }
        return bytes
    }

    /// Each tensor's bytes in `file`, by name.
    static func tensors(in url: URL) throws -> (layout: GGUFFormat.Layout, bytes: [String: Data]) {
        let file = try MappedFile(contentsOf: url)
        let layout = try GGUFFormat.layout(of: file, path: url.path)
        var bytes: [String: Data] = [:]
        for descriptor in layout.descriptors {
            bytes[descriptor.name] = Data(
                try file.slice(offset: layout.dataOffset + descriptor.dataOffset, count: descriptor.byteCount))
        }
        return (layout, bytes)
    }

    private static func copy(
        _ source: Data, replacing replacements: [String: TensorView] = [:]
    ) throws -> (original: URL, copy: URL) {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(
            "gguf-writer-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let original = directory.appendingPathComponent("original.gguf")
        let copy = directory.appendingPathComponent("copy.gguf")
        try source.write(to: original)
        try GGUFWriter.write(copying: original, replacing: replacements, to: copy)
        return (original, copy)
    }

    @Test func `a copy without replacements reads back the same, header byte for byte`() throws {
        let (original, copy) = try Self.copy(try Self.source())
        defer { try? FileManager.default.removeItem(at: original.deletingLastPathComponent()) }
        let before = try Self.tensors(in: original)
        let after = try Self.tensors(in: copy)
        #expect(after.layout.metadata == before.layout.metadata)
        #expect(after.layout.descriptors.map(\.name) == ["a", "b", "c"])
        #expect(after.layout.descriptors.map(\.quantisation) == before.layout.descriptors.map(\.quantisation))
        #expect(after.bytes == before.bytes)
        let header = before.layout.tensorTableOffset
        #expect(try Data(contentsOf: copy).prefix(header) == (try Data(contentsOf: original)).prefix(header))
        #expect(after.layout.descriptors.allSatisfy { $0.dataOffset % 32 == 0 })
    }

    /// An edited `Q8_0` tensor written back as `F16`: its own type and bytes, its neighbours untouched.
    @Test func `a replaced tensor brings its own type and bytes`() throws {
        let replacement = Data((0 ..< 64).map { UInt8($0) })
        let view = try TensorView(
            descriptor: try TensorDescriptor(
                name: "b", shape: try TensorShape([32, 1]), quantisation: .none(.float16), dataOffset: 0),
            bytes: replacement)
        let (original, copy) = try Self.copy(try Self.source(), replacing: ["b": view])
        defer { try? FileManager.default.removeItem(at: original.deletingLastPathComponent()) }
        let before = try Self.tensors(in: original)
        let after = try Self.tensors(in: copy)
        #expect(after.layout.descriptors.first { $0.name == "b" }?.quantisation == .none(.float16))
        #expect(after.bytes["b"] == replacement)
        #expect(after.bytes["a"] == before.bytes["a"])
        #expect(after.bytes["c"] == before.bytes["c"])
        #expect(after.layout.metadata == before.layout.metadata)
    }

    @Test func `a replacement the source lacks, or of another shape, is refused`() throws {
        let source = try Self.source()
        let wrongShape = try TensorView(
            descriptor: try TensorDescriptor(
                name: "c", shape: try TensorShape([2, 2]), quantisation: .none(.float16), dataOffset: 0),
            bytes: Data(count: 8))
        #expect(throws: EngineError.shapeMismatch(expected: [4], actual: [2, 2])) {
            try Self.copy(source, replacing: ["c": wrongShape])
        }
        let unknown = try TensorView(
            descriptor: try TensorDescriptor(
                name: "z", shape: try TensorShape([4]), quantisation: .none(.float16), dataOffset: 0),
            bytes: Data(count: 8))
        #expect(throws: EngineError.missingTensor(name: "z")) { try Self.copy(source, replacing: ["z": unknown]) }
    }

    @Test func `every scheme the reader names has a tag the writer can write back`() throws {
        for raw: UInt32 in [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 18, 20, 21, 22, 23, 30] {
            let scheme = try GGMLType(raw: raw).quantisation()
            #expect(GGMLType(scheme: scheme)?.rawTag == raw, "\(scheme)")
        }
    }
}
