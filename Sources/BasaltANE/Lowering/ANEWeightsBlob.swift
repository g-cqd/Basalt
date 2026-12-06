import BasaltCore

public import struct Foundation.Data

/// Layout: u32 version=1 at +0, u32 dtype=2 (fp16) at +4; per-tensor header at +64+64*i is u32 magic=0xDEAD_BEEF, u32 version=1, u64 byte count, u64 absolute data offset; header table and each tensor's data are padded to 4 KiB.
/// BLOBFILE(offset:) must point at the tensor's header, not its data — pointing at the data compiles cleanly and silently produces wrong numbers.
/// Verified on build 26A5388g: the single-tensor form's u32 size/offset at +72/+80 also compiles, but this multi-tensor form's wider u64 fields at +8/+16 are used instead.
public struct ANEWeightsBlob: Sendable {
    /// CoreML / Espresso `weight.bin` per-blob MIL dtype tag (storage version 2).
    public enum BlobDataType: UInt32, Sendable {
        case fp16 = 1
        case fp32 = 2
        case int8 = 4
        case int4 = 8
        case uint4 = 11
    }

    public let bytes: Data

    private let headerOffsets: [String: UInt64]

    static let versionTag: UInt32 = 1
    static let storageVersion2: UInt32 = 2
    static let float16DataTypeTag: UInt32 = 2

    static let headerTableOffset = 64
    static let headerStride = 64

    static let magic: UInt32 = 0xDEAD_BEEF

    static let dataAlignment = 4096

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

    /// Storage version 2 `weight.bin` carrying exact per-tensor MIL dtype tags (`fp16`, `int8`,
    /// `int4`) required by Espresso's `e5rt_e5_compiler_compile` validator.
    public init(typedConstants: [(name: String, dtype: BlobDataType, bytes: Data)]) {
        let tableEnd = Self.headerTableOffset + Self.headerStride * max(typedConstants.count, 1)
        let dataStart = Self.align(tableEnd)
        var total = dataStart
        for constant in typedConstants { total += Self.align(constant.bytes.count) }

        var buffer = Data()
        buffer.reserveCapacity(max(total, dataStart))
        Self.append(UInt32(typedConstants.count), to: &buffer)
        Self.append(Self.storageVersion2, to: &buffer)
        Self.pad(&buffer, to: Self.headerTableOffset)

        var offsets: [String: UInt64] = [:]
        offsets.reserveCapacity(typedConstants.count)
        var cursor = dataStart
        for (index, constant) in typedConstants.enumerated() {
            let header = Self.headerTableOffset + Self.headerStride * index
            Self.pad(&buffer, to: header)
            Self.append(Self.magic, to: &buffer)
            Self.append(constant.dtype.rawValue, to: &buffer)
            Self.append(UInt64(constant.bytes.count), to: &buffer)
            Self.append(UInt64(cursor), to: &buffer)
            offsets[constant.name] = UInt64(header)
            cursor += Self.align(constant.bytes.count)
        }

        cursor = dataStart
        Self.pad(&buffer, to: dataStart)
        for constant in typedConstants {
            Self.pad(&buffer, to: cursor)
            buffer.append(constant.bytes)
            cursor += Self.align(constant.bytes.count)
        }
        Self.pad(&buffer, to: max(total, dataStart))

        self.bytes = buffer
        self.headerOffsets = offsets
    }

    /// `nil` for a name never packed — the lowering refuses rather than defaulting to offset 0, because 0 points at the file header and compiles.
    public func headerOffset(of name: String) -> UInt64? { headerOffsets[name] }

    public var byteCount: Int { bytes.count }

    static func align(_ value: Int) -> Int {
        (value + dataAlignment - 1) & ~(dataAlignment - 1)
    }

    /// Little-endian by construction, rather than by inheriting the host's.
    private static func append<T: FixedWidthInteger & UnsignedInteger>(
        _ value: T, to data: inout Data
    ) {
        for byte in 0 ..< MemoryLayout<T>.size {
            data.append(UInt8(truncatingIfNeeded: value >> (8 * byte)))
        }
    }

    private static func pad(_ data: inout Data, to offset: Int) {
        if data.count < offset {
            data.append(contentsOf: repeatElement(UInt8.zero, count: offset - data.count))
        }
    }
}
