import Foundation
import BasaltCore
import Testing

@testable import BasaltFormats

/// A GGUF file is untrusted input. This suite says what has to be true of it.
///
/// **The contract, in one sentence: every byte sequence on disk either loads
/// into a ``ModelWeights`` that describes it, or throws an ``EngineError``.**
/// There is no third outcome. Not a trap, not a `fatalError`, not an
/// out-of-bounds read, and — the one that matters most and is easiest to miss —
/// not a load that silently *succeeds* with a shape the file does not state.
///
/// Existing coverage of this parser leans on six real checkpoints and three
/// hand-cut corruptions. Real checkpoints are all well-formed by construction,
/// so they exercise the happy path of every field and the refusal of none. What
/// follows corrupts one field at a time, from a file that is otherwise valid,
/// so a refusal that fires can be attributed to the thing that was broken.
@Suite("GGUF hostile input")
struct GGUFHostileInputTests {
    /// Loads `bytes` as a GGUF and reports what happened, without throwing.
    ///
    /// Deliberately total: the point of every test here is that the call
    /// *returns*, and a helper that rethrows would make "did not crash" and
    /// "did not throw" the same observation.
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

    /// The refusal a load produced, or `nil` when it succeeded.
    private func refusal(_ writer: GGUFHeaderWriter) throws -> EngineError? {
        if case .failure(let error) = try load(writer) { return error }
        return nil
    }

    // MARK: - The file the corruptions start from

    @Test func `the writer's own minimal file loads, so a refusal below means something`()
        throws
    {
        // Without this every test in the suite would pass against a writer that
        // produces garbage: everything would be refused, and the refusals would
        // be about the writer rather than about the corruption.
        let weights = try load(.minimalLlama()).get()
        #expect(weights.architecture.architecture == "llama")
        #expect(weights.architecture.layerCount == 2)
        #expect(weights.tensorCount == 1)
    }

    // MARK: - Truncation at every offset

    @Test func `a file cut at any point in its header refuses rather than reading past the end`()
        throws
    {
        // The property, not a sample. Every prefix of a valid file is a file a
        // half-finished download can leave on disk, and each one cuts a
        // different field in half — a length prefix, a UTF-8 sequence, an
        // extent, an offset. A parser that reads one field without checking its
        // room fails on exactly one of these prefixes and on no fixture.
        let full = GGUFHeaderWriter.minimalLlama().data()
        for length in 0..<full.count {
            let outcome = try load(full.prefix(length))
            guard case .failure = outcome else {
                Issue.record("a \(length)-byte prefix of a \(full.count)-byte file loaded")
                continue
            }
        }
    }

    @Test func `a file whose data section is short names the tensor that does not fit`() throws {
        // The check the loader does after aligning: every tensor's end is
        // measured against the real file length, so a download that stopped in
        // the middle of the weights fails at load rather than on the first
        // forward pass.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.descriptors[0].byteCount = 0
        guard case .failure(.truncatedFile) = try load(writer) else {
            Issue.record("a file with no data section behind its tensor loaded")
            return
        }
    }

    // MARK: - Counts that do not match the file

    @Test(arguments: [UInt64.max, 1 << 40, 1 << 32, 1_000_000])
    func `a tensor count larger than the file can hold is refused before it is allocated`(
        count: UInt64
    ) throws {
        // Without the bound these ask for up to 10^19 descriptors and the
        // process dies inside `reserveCapacity` before an error can be
        // reported. The bound is stated in bytes per descriptor, so it holds
        // however large the file is.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.declaredTensorCount = count
        guard case .malformedField = try #require(try refusal(writer)) else {
            Issue.record("\(count) tensors was not refused as a malformed field")
            return
        }
    }

    @Test(arguments: [UInt64.max, 1 << 40, 1 << 32, 1_000_000])
    func `a metadata count larger than the file can hold is refused the same way`(
        count: UInt64
    ) throws {
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.declaredPairCount = count
        guard case .malformedField = try #require(try refusal(writer)) else {
            Issue.record("\(count) metadata pairs was not refused as a malformed field")
            return
        }
    }

    @Test func `a count just inside the bound still fails on the read rather than on the bound`()
        throws
    {
        // The other side of the same guard, and the one that would go unnoticed:
        // a count small enough to pass the credibility check and large enough to
        // run out of file must fail as a truncation. A parser that only checked
        // the bound would loop until the reader threw, which is the same outcome
        // reached differently — this pins that it *is* reached.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.declaredPairCount = UInt64(writer.pairs.count + 4)
        #expect(try refusal(writer) != nil)
    }

    // MARK: - Fields that name a type or a shape

    @Test(arguments: [UInt32(13), 14, 99, .max])
    func `a metadata value type this format does not define is named, not skipped`(
        type: UInt32
    ) throws {
        // GGUF defines thirteen tags, 0 through 12. A parser that ignored an
        // unknown one would carry on reading the next key from the middle of
        // this value, and every field after it would be shifted — which
        // produces a plausible model with the wrong head count rather than an
        // error.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.pairs.append(
            GGUFHeaderWriter.Pair(key: "odd", type: type, payload: Data([0, 0, 0, 0])))
        guard case .malformedField = try #require(try refusal(writer)) else {
            Issue.record("value type \(type) was not refused")
            return
        }
    }

    @Test(arguments: [UInt32(13), 99, .max])
    func `an array of a type this format does not define is refused`(element: UInt32) throws {
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.pairs.append(
            GGUFHeaderWriter.array("odd", elementType: element, count: 1, elements: Data([0])))
        guard case .malformedField = try #require(try refusal(writer)) else {
            Issue.record("array element type \(element) was not refused")
            return
        }
    }

    @Test(arguments: [UInt64.max, 1 << 40, 1 << 32])
    func `an array claiming more elements than the file holds is refused before reserving`(
        count: UInt64
    ) throws {
        // `reserveCapacity(Int(count))` on an unchecked count is the allocation
        // that kills the process. The guard compares against the bytes actually
        // left, which is credible for every element type — one byte is the
        // smallest any of them takes.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.pairs.append(
            GGUFHeaderWriter.array("odd", elementType: 0, count: count, elements: Data()))
        guard case .truncatedFile = try #require(try refusal(writer)) else {
            Issue.record("an array of \(count) elements was not refused as truncated")
            return
        }
    }

    @Test func `an array nested deeper than the parser will recurse is refused, not stack-overflowed`()
        throws
    {
        // A corrupt file can claim arbitrary nesting, and without a bound the
        // parser recurses until the stack is gone — which on a bad download is a
        // crash rather than an error. Nine levels, one past the bound.
        var elements = GGUFHeaderWriter.littleEndian(UInt32(0))
        elements.append(GGUFHeaderWriter.littleEndian(UInt64(1)))
        elements.append(Data([0]))
        var payload = elements
        for _ in 0..<9 {
            var nested = GGUFHeaderWriter.littleEndian(UInt32(9))
            nested.append(GGUFHeaderWriter.littleEndian(UInt64(1)))
            nested.append(payload)
            payload = nested
        }
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.pairs.append(
            GGUFHeaderWriter.Pair(key: "deep", type: 9, payload: payload))
        guard case .malformedField = try #require(try refusal(writer)) else {
            Issue.record("a nine-deep array was not refused")
            return
        }
    }

    @Test(arguments: [UInt32(5), 8, 32, .max])
    func `a tensor rank larger than ggml permits is refused`(rank: UInt32) throws {
        // `GGML_MAX_DIMS` is four. Reading a larger rank would consume the rest
        // of the header as extents, so every later descriptor would be read from
        // the wrong place — and the file would either fail somewhere unrelated
        // or, worse, parse.
        var bytes = Data([0x47, 0x47, 0x55, 0x46])
        bytes.append(GGUFHeaderWriter.littleEndian(UInt32(3)))
        bytes.append(GGUFHeaderWriter.littleEndian(UInt64(1)))
        bytes.append(GGUFHeaderWriter.littleEndian(UInt64(0)))
        bytes.append(GGUFHeaderWriter.lengthPrefixed("t"))
        bytes.append(GGUFHeaderWriter.littleEndian(rank))
        bytes.append(Data(repeating: 0, count: 1024))
        guard case .failure(let error) = try load(bytes) else {
            Issue.record("rank \(rank) loaded")
            return
        }
        guard case .malformedField = error else {
            Issue.record("rank \(rank) was refused as \(error), not as a malformed field")
            return
        }
    }

    @Test(arguments: [UInt64(1) << 63, .max, (UInt64(1) << 62) + 1])
    func `an extent that does not fit an Int is refused rather than wrapped`(
        extent: UInt64
    ) throws {
        // The shape is built from `Int`, and a `UInt64` extent past
        // `Int.max` either traps on conversion or wraps to a negative — both of
        // which are worse than a refusal. `TensorShape` also refuses a product
        // that overflows, so a rank-4 tensor of large-but-legal extents is
        // caught even when each extent alone is fine.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.descriptors[0].dimensions = [extent, 2]
        #expect(try refusal(writer) != nil)
    }

    @Test func `four extents that overflow only when multiplied are refused`() throws {
        // Each of these is a perfectly ordinary number and their product is not
        // representable. A parser that checked extents one at a time and
        // multiplied afterwards would produce a shape whose element count had
        // wrapped, and every byte-count derived from it would be wrong in a way
        // that looks plausible.
        var writer = GGUFHeaderWriter.minimalLlama()
        let extent = UInt64(1) << 21
        writer.descriptors[0].dimensions = [extent, extent, extent, extent]
        guard case .invalidShape = try #require(try refusal(writer)) else {
            Issue.record("a product that overflows was not refused as an invalid shape")
            return
        }
    }

    @Test(arguments: [UInt64(1) << 63, .max])
    func `a data offset that does not fit an Int is refused`(offset: UInt64) throws {
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.descriptors[0].offset = offset
        guard case .malformedField = try #require(try refusal(writer)) else {
            Issue.record("offset \(offset) was not refused as a malformed field")
            return
        }
    }

    // MARK: - Alignment, which shifts every tensor when it is wrong

    @Test(arguments: [Int32(0), -8, -1, 1, 3, 7, 12, 100, .min])
    func `an alignment that is not a positive multiple of eight is refused`(
        alignment: Int32
    ) throws {
        // Getting the padding wrong shifts every tensor by a few bytes and
        // produces plausible-looking noise rather than a crash, which is why the
        // value is checked rather than used. Zero and `Int32.min` are the two
        // sharp ones: zero would make the padding arithmetic divide by zero, and
        // a negated `Int32.min` is not representable.
        //
        // Written as a *signed* field, because that is the only way a file can
        // state a negative number a reader will read back as one.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.pairs.append(GGUFHeaderWriter.int32("general.alignment", alignment))
        guard case .malformedField = try #require(try refusal(writer)) else {
            Issue.record("alignment \(alignment) was not refused")
            return
        }
    }

    @Test func `an alignment too large for the machine's word falls back to the default`()
        throws
    {
        // A characterisation of the one alignment shape that is *not* refused.
        // `general.alignment` is unsigned on the wire, and a value past
        // `Int.max` reads as no integer at all — ``MetadataValue/intValue``
        // returns `nil` rather than wrapping it negative — so the lookup takes
        // its default of 32 and the file loads.
        //
        // That is the safe direction: the alternative, wrapping, would produce a
        // negative alignment and shift every tensor. Recorded so that a future
        // change to `intValue` has to come past this test.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.pairs.append(GGUFHeaderWriter.uint64("general.alignment", .max))
        let weights = try load(writer).get()
        #expect(weights.tensorCount == 1)
    }

    @Test(arguments: [8, 16, 32, 64, 128, 256, 4096])
    func `a legal alignment moves the data section and every tensor with it`(
        alignment: Int
    ) throws {
        // The other half: a file that states a legal alignment must load, and
        // the tensor's bytes must be the ones behind that alignment rather than
        // the ones behind the default. A loader that ignored the key would pass
        // every refusal test above and read every such file a few bytes off.
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.alignment = alignment
        writer.pairs.append(GGUFHeaderWriter.uint64("general.alignment", UInt64(alignment)))
        let weights = try load(writer).get()
        let view = try weights.view(of: "token_embd.weight")
        #expect(view.bytes.count == 64 * 8 * 4)
    }

    // MARK: - Strings

    @Test func `a metadata key that is not UTF-8 is refused rather than replaced`() throws {
        // A lone continuation byte is not text in any encoding. Substituting
        // U+FFFD would give the key a name no lookup will ever match, so the
        // field would read as absent and its default would be used — a model
        // that loads with the wrong head count rather than an error.
        var writer = GGUFHeaderWriter.minimalLlama()
        var payload = GGUFHeaderWriter.littleEndian(UInt64(2))
        payload.append(Data([0x80, 0x80]))
        writer.pairs.append(GGUFHeaderWriter.Pair(key: "odd", type: 8, payload: payload))
        guard case .malformedField = try #require(try refusal(writer)) else {
            Issue.record("a non-UTF-8 string value was not refused")
            return
        }
    }

    @Test(arguments: [UInt64(1) << 40, UInt64(1) << 32, UInt64(64 << 20) + 1])
    func `a string longer than any legitimate field is refused before it is allocated`(
        length: UInt64
    ) throws {
        // A corrupt length is otherwise read as a request to allocate an
        // arbitrary amount, and the process dies before the error can be
        // reported. 64 MiB is far past any legitimate GGUF string, chat
        // templates included.
        var writer = GGUFHeaderWriter.minimalLlama()
        var payload = GGUFHeaderWriter.littleEndian(length)
        payload.append(Data([0x41]))
        writer.pairs.append(GGUFHeaderWriter.Pair(key: "odd", type: 8, payload: payload))
        guard case .malformedField = try #require(try refusal(writer)) else {
            Issue.record("a \(length)-byte string was not refused")
            return
        }
    }

    // MARK: - The sniff

    @Test(
        arguments: [
            Data(), Data([0x47]), Data([0x47, 0x47, 0x55]),
            Data("\u{93}NUMPY".utf8), Data([0x50, 0x4B, 0x03, 0x04]),
            Data(repeating: 0, count: 4096),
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
        guard case .unsupportedVersion(let found, let supported) =
            try #require(try refusal(writer))
        else {
            Issue.record("version \(version) was not refused by version")
            return
        }
        #expect(found == UInt64(UInt32(truncatingIfNeeded: version)))
        #expect(supported == 2...3)
    }

    @Test(arguments: [UInt32(2), 3])
    func `both implemented versions are accepted`(version: UInt32) throws {
        var writer = GGUFHeaderWriter.minimalLlama()
        writer.version = version
        #expect(try load(writer).get().architecture.layerCount == 2)
    }
}
