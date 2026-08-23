import Foundation

/// A bounds-checked little-endian cursor over mapped bytes.
///
/// Both file parsers read their headers through this and nothing else. That is
/// the whole point: header parsing is where a malformed file turns into an
/// out-of-bounds read, and it is *not* where the engine's time goes — a GGUF
/// header is a few hundred kilobytes against gigabytes of tensor data. So the
/// headers are parsed with no pointers at all, every read is range-checked, and
/// the unsafe pointer work is confined to the numeric kernels where it buys
/// something.
///
/// Little-endian throughout, because both GGUF and safetensors specify it and
/// every machine this package targets is little-endian anyway.
public struct ByteReader: Sendable {
    private let bytes: Data
    private let base: Data.Index

    /// Offset of the next byte to be read, relative to the start of the slice.
    public private(set) var offset: Int

    /// The path this data came from, so an error names the file.
    public let path: String

    public init(_ bytes: Data, path: String = "<memory>") {
        self.bytes = bytes
        self.base = bytes.startIndex
        self.offset = 0
        self.path = path
    }

    /// Bytes remaining after the cursor.
    public var remaining: Int { bytes.count - offset }

    /// Whether the cursor has reached the end.
    public var isAtEnd: Bool { remaining == 0 }

    /// Moves the cursor to an absolute offset.
    public mutating func seek(to newOffset: Int) throws(EngineError) {
        guard newOffset >= 0, newOffset <= bytes.count else {
            throw EngineError.truncatedFile(
                path: path, needed: newOffset, available: bytes.count)
        }
        offset = newOffset
    }

    /// Advances the cursor to the next multiple of `alignment`.
    ///
    /// GGUF pads between its header and its tensor data to
    /// `general.alignment`, defaulting to 32; getting this wrong shifts every
    /// tensor by a few bytes and produces plausible-looking noise rather than a
    /// crash, so it is worth a named operation with a test.
    public mutating func align(to alignment: Int) throws(EngineError) {
        guard alignment > 0 else { throw EngineError.malformedField("alignment \(alignment)") }
        let padding = (alignment - offset % alignment) % alignment
        try seek(to: offset + padding)
    }

    private mutating func take(_ count: Int) throws(EngineError) -> Range<Data.Index> {
        guard count >= 0, remaining >= count else {
            throw EngineError.truncatedFile(
                path: path, needed: offset + Swift.max(count, 0), available: bytes.count)
        }
        let start = base + offset
        offset += count
        return start..<(start + count)
    }

    /// Reads one byte.
    public mutating func readUInt8() throws(EngineError) -> UInt8 {
        bytes[try take(1).lowerBound]
    }

    /// Reads a little-endian fixed-width integer.
    ///
    /// Assembled byte by byte rather than loaded: mapped headers are not
    /// guaranteed to be naturally aligned for the type being read, and an
    /// unaligned typed load is undefined behaviour even where the hardware
    /// tolerates it. Eight shift-ors per field costs nothing at header scale.
    public mutating func readInteger<T: FixedWidthInteger>(_: T.Type = T.self) throws(EngineError)
        -> T
    {
        let width = MemoryLayout<T>.size
        let range = try take(width)
        var value: T = 0
        for index in 0..<width {
            value |= T(truncatingIfNeeded: UInt64(bytes[range.lowerBound + index])) &<< (8 * index)
        }
        return value
    }

    /// Reads a 32-bit float from its little-endian bit pattern.
    public mutating func readFloat32() throws(EngineError) -> Float {
        Float(bitPattern: try readInteger(UInt32.self))
    }

    /// Reads a 64-bit float from its little-endian bit pattern.
    public mutating func readFloat64() throws(EngineError) -> Double {
        Double(bitPattern: try readInteger(UInt64.self))
    }

    /// Reads `count` raw bytes as a zero-copy slice of the mapping.
    public mutating func readBytes(_ count: Int) throws(EngineError) -> Data {
        bytes[try take(count)]
    }

    /// Reads a length-prefixed UTF-8 string, the shape GGUF uses everywhere.
    ///
    /// - Parameter maximumLength: A sanity bound. A corrupt length field is
    ///   otherwise read as a request to allocate an arbitrary amount, and the
    ///   process dies before the error can be reported. 64 MiB is far past any
    ///   legitimate GGUF string, including a chat template.
    public mutating func readLengthPrefixedString(
        maximumLength: Int = 64 << 20
    ) throws(EngineError) -> String {
        let length = try readInteger(UInt64.self)
        guard length <= UInt64(maximumLength) else {
            throw EngineError.malformedField("string length \(length) exceeds \(maximumLength)")
        }
        let raw = try readBytes(Int(length))
        guard let string = String(data: raw, encoding: .utf8) else {
            throw EngineError.malformedField("string at offset \(offset) is not UTF-8")
        }
        return string
    }
}
