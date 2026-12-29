public import Foundation

/// A bounds-checked little-endian cursor over mapped bytes. Both file parsers read their headers through this and nothing else, so every read is range-checked and unsafe pointer work stays confined to the numeric kernels.
public struct ByteReader: Sendable {
    private let bytes: Data
    private let base: Data.Index

    public private(set) var offset: Int

    /// The path this data came from, so an error names the file.
    public let path: String

    public init(_ bytes: Data, path: String = "<memory>") {
        self.bytes = bytes
        self.base = bytes.startIndex
        self.offset = 0
        self.path = path
    }

    public var remaining: Int { bytes.count - offset }

    public var isAtEnd: Bool { remaining == 0 }

    /// Advances the cursor by `count` bytes without copying or allocating.
    public mutating func skip(_ count: Int) throws(EngineError) {
        guard count >= 0 else { throw EngineError.malformedField("negative skip \(count)") }
        let (target, overflow) = offset.addingReportingOverflow(count)
        guard !overflow, target <= bytes.count else {
            throw EngineError.truncatedFile(
                path: path, needed: overflow ? Int.max : target, available: bytes.count)
        }
        offset = target
    }

    /// Moves the cursor to an absolute offset.
    public mutating func seek(to newOffset: Int) throws(EngineError) {
        guard newOffset >= 0, newOffset <= bytes.count else {
            throw EngineError.truncatedFile(
                path: path, needed: newOffset, available: bytes.count)
        }
        offset = newOffset
    }

    /// GGUF pads between its header and its tensor data to `general.alignment` (default 32); getting this wrong shifts every tensor and produces plausible-looking noise rather than a crash.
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
        return start ..< (start + count)
    }

    /// Reads one byte.
    public mutating func readUInt8() throws(EngineError) -> UInt8 {
        bytes[try take(1).lowerBound]
    }

    /// Assembled byte by byte rather than loaded: mapped headers aren't guaranteed naturally aligned, and an unaligned typed load is undefined behaviour even where the hardware tolerates it.
    public mutating func readInteger<T: FixedWidthInteger>(_: T.Type = T.self) throws(EngineError)
        -> T
    {
        let width = MemoryLayout<T>.size
        let range = try take(width)
        var value: T = 0
        for index in 0 ..< width {
            value |= T(truncatingIfNeeded: UInt64(bytes[range.lowerBound + index])) &<< (8 * index)
        }
        return value
    }

    public mutating func readFloat32() throws(EngineError) -> Float {
        Float(bitPattern: try readInteger(UInt32.self))
    }

    public mutating func readFloat64() throws(EngineError) -> Double {
        Double(bitPattern: try readInteger(UInt64.self))
    }

    public mutating func readBytes(_ count: Int) throws(EngineError) -> Data {
        bytes[try take(count)]
    }

    /// `maximumLength` is a sanity bound: a corrupt length field otherwise reads as a request to allocate an arbitrary amount before the error can be reported.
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
