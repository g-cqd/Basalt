import BasaltCore

import struct Foundation.Data

/// The packed constant file a compiled region carries, in the layout the model
/// compiler expects.
///
/// ```text
/// +0                    u32 version = 1
/// +4                    u32 dtype   = 2 (fp16)
/// +64 + 64*i            per-tensor header
///     +0                u32 magic = 0xDEAD_BEEF
///     +4                u32 version = 1
///     +8                u64 byte count
///     +16               u64 ABSOLUTE offset of the data
/// (header table rounded up to 4 KiB)
///     tensor data, each padded to 4 KiB
/// ```
///
/// **The trap.** A `BLOBFILE(offset:)` in the MIL text points at the *header*,
/// not at the data. Pointing it at the data compiles cleanly and produces wrong
/// numbers — the worst of the three possible outcomes, and the reason
/// ``headerOffset(of:)`` is the only way this type hands an offset out.
///
/// Layout established on build 26A5388g. The single-tensor form in the published
/// examples writes a `u32` size at +72 and a `u32` data offset at +80; the
/// multi-tensor form here writes `u64` at +8 and +16, and both compile, so the
/// wider fields are used.
///
/// ### Memory safety
/// Built by appending bytes, with the integers spelled out by shifting rather
/// than by reinterpreting storage. There is no reason for a serialiser to need
/// a raw pointer, and writing it this way means the file's byte order is
/// little-endian *by construction* rather than by inheriting the host's.
public struct ANEWeightsBlob: Sendable {
    /// Bytes of the file, ready to be handed to the descriptor and written to
    /// disk.
    public let bytes: Data

    /// `BLOBFILE(offset:)` value per constant, keyed by the name the caller
    /// supplied.
    private let headerOffsets: [String: UInt64]

    /// Head of the file: a version and a dtype tag for the whole blob.
    static let versionTag: UInt32 = 1
    static let float16DataTypeTag: UInt32 = 2

    /// Offset of the first per-tensor header, and the stride between them.
    static let headerTableOffset = 64
    static let headerStride = 64

    /// Sentinel the compiler looks for at the start of each header.
    static let magic: UInt32 = 0xDEAD_BEEF

    /// Alignment of the data region and of each tensor within it.
    static let dataAlignment = 4096

    /// Packs constants in the order given.
    ///
    /// Order is the caller's, not sorted, because the MIL text is emitted in the
    /// same pass and a golden test that fixes the text also fixes the blob.
    ///
    /// - Parameter constants: name and fp16 bytes, in emission order.
    /// - Complexity: O(*total bytes*).
    public init(constants: [(name: String, bytes: Data)]) {
        let tableEnd = Self.headerTableOffset + Self.headerStride * max(constants.count, 1)
        let dataStart = Self.align(tableEnd)
        var total = dataStart
        for constant in constants { total += Self.align(constant.bytes.count) }

        var buffer = Data()
        buffer.reserveCapacity(max(total, dataStart))
        Self.append(Self.versionTag, to: &buffer)
        Self.append(Self.float16DataTypeTag, to: &buffer)
        Self.pad(&buffer, to: Self.headerTableOffset)

        var offsets: [String: UInt64] = [:]
        offsets.reserveCapacity(constants.count)
        var cursor = dataStart
        for (index, constant) in constants.enumerated() {
            let header = Self.headerTableOffset + Self.headerStride * index
            Self.pad(&buffer, to: header)
            Self.append(Self.magic, to: &buffer)
            Self.append(Self.versionTag, to: &buffer)
            Self.append(UInt64(constant.bytes.count), to: &buffer)
            Self.append(UInt64(cursor), to: &buffer)
            offsets[constant.name] = UInt64(header)
            cursor += Self.align(constant.bytes.count)
        }

        cursor = dataStart
        Self.pad(&buffer, to: dataStart)
        for constant in constants {
            Self.pad(&buffer, to: cursor)
            buffer.append(constant.bytes)
            cursor += Self.align(constant.bytes.count)
        }
        Self.pad(&buffer, to: max(total, dataStart))

        self.bytes = buffer
        self.headerOffsets = offsets
    }

    /// The value to put in this constant's `BLOBFILE(offset:)`.
    ///
    /// - Returns: `nil` for a name that was never packed, which the lowering
    ///   turns into a refusal rather than emitting an offset of zero — zero
    ///   points at the file header and compiles.
    /// - Complexity: O(1).
    public func headerOffset(of name: String) -> UInt64? { headerOffsets[name] }

    /// Total bytes of the packed file, padding included.
    public var byteCount: Int { bytes.count }

    /// Rounds `value` up to the data alignment.
    static func align(_ value: Int) -> Int {
        (value + dataAlignment - 1) & ~(dataAlignment - 1)
    }

    /// Appends a little-endian integer.
    ///
    /// - Complexity: O(*width*).
    private static func append<T: FixedWidthInteger & UnsignedInteger>(
        _ value: T, to data: inout Data
    ) {
        for byte in 0..<MemoryLayout<T>.size {
            data.append(UInt8(truncatingIfNeeded: value >> (8 * byte)))
        }
    }

    /// Zero-fills up to an absolute offset.
    private static func pad(_ data: inout Data, to offset: Int) {
        if data.count < offset {
            data.append(contentsOf: repeatElement(UInt8.zero, count: offset - data.count))
        }
    }
}
