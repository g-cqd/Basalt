import BasaltCore
import Foundation
import Testing

@testable import BasaltFormats

/// Deciding whether a file is a GGUF at all, and which GGUF it is.
///
/// Split from ``GGUFHostileInputTests`` by subject: everything there corrupts a
/// field *inside* a file this loader has agreed to read, while everything here
/// happens before that agreement — the four-byte sniff a caller uses to pick a
/// loader, and the version gate that decides whether this parser's idea of the
/// layout applies.
///
/// The two answers have to agree. A caller that sniffs and a caller that does
/// not must reach the same outcome, or the sniff is a second, weaker parser
/// with its own opinions.
@Suite("GGUF identification")
struct GGUFIdentificationTests {
    private func load(_ bytes: Data) throws -> Result<ModelWeights, EngineError> {
        try GGUFHeaderWriter.withTemporaryFile(bytes) { url -> Result<ModelWeights, EngineError> in
            do {
                return .success(try GGUFFormat.load(at: url))
            } catch let error as EngineError {
                return .failure(error)
            }
        }
    }

    private func load(_ writer: GGUFHeaderWriter) throws -> Result<ModelWeights, EngineError> {
        try load(writer.data())
    }

    private func refusal(_ writer: GGUFHeaderWriter) throws -> EngineError? {
        if case .failure(let error) = try load(writer) { return error }
        return nil
    }

    @Test(
        arguments: [
            Data(), Data([0x47]), Data([0x47, 0x47, 0x55]),
            Data("\u{93}NUMPY".utf8), Data([0x50, 0x4B, 0x03, 0x04]),
            Data(repeating: 0, count: 4096)
        ])
    func `a file that is not GGUF is refused by the sniff and by the parser alike`(
        bytes: Data
    ) throws {
        // The sniff exists so a caller can pick a loader without parsing, so the
        // two answers have to agree: a file the sniff declines must also be one
        // the parser declines, or a caller that skipped the sniff gets a
        // different outcome from one that did not.
        try GGUFHeaderWriter.withTemporaryFile(bytes) { url in
            #expect(!GGUFFormat.canLoad(at: url))
        }
        guard case .failure = try load(bytes) else {
            Issue.record("\(bytes.count) bytes of non-GGUF loaded")
            return
        }
    }

    @Test func `a directory is unreadable rather than a crash`() throws {
        let directory = FileManager.default.temporaryDirectory
        #expect(!GGUFFormat.canLoad(at: directory))
        #expect(throws: EngineError.self) { try GGUFFormat.load(at: directory) }
    }

    @Test(arguments: [UInt64(0), 1, 4, 5, .max])
    func `a version outside the implemented range is named rather than misparsed`(
        version: UInt64
    ) throws {
        // v2 and v3 share a layout, so both are accepted; anything else is
        // refused *by version* rather than parsed as though it were v3. A
        // future v4 that moved one field would otherwise be read with every
        // later field shifted.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.version = UInt32(truncatingIfNeeded: version)
        guard
            case .unsupportedVersion(let found, let supported) =
                try #require(try refusal(writer))
        else {
            Issue.record("version \(version) was not refused by version")
            return
        }
        #expect(found == UInt64(UInt32(truncatingIfNeeded: version)))
        #expect(supported == 2 ... 3)
    }

    @Test(arguments: [UInt32(2), 3])
    func `both implemented versions are accepted`(version: UInt32) throws {
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.version = version
        #expect(try load(writer).get().architecture.layerCount == 2)
    }
}
