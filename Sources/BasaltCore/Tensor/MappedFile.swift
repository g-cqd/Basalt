public import AemiIO
import Darwin
public import Foundation

/// A model file mapped into the address space, never read into it: mapped pages stay clean and the kernel can drop and re-fault them for free, unlike anonymous memory, which is what keeps a partly-active model within a 16 GiB machine.
///
/// Exposes explicit `madvise` prefetching (`prefetch(offset:count:)`) and page release hints for MoE expert streaming and cold model loads.
public struct MappedFile: Sendable {
    public let bytes: Data

    public let path: String

    /// `.alwaysMapped` rather than `.mappedIfSafe` — "if safe" silently falls back to a full read on volumes it dislikes, defeating the reason this type exists.
    public init(contentsOf url: URL) throws(EngineError) {
        do {
            bytes = try Data(contentsOf: url, options: .alwaysMapped)
        } catch {
            let code = (error as NSError).userInfo[NSUnderlyingErrorKey] as? NSError
            throw EngineError.unreadableFile(
                path: url.path, errno: Int32(code?.code ?? (error as NSError).code))
        }
        path = url.path
    }

    public var byteCount: Int { bytes.count }

    public func reader() -> ByteReader { ByteReader(bytes, path: path) }

    /// Advises the VM subsystem (`MADV_WILLNEED`) to fault in `[offset ..< offset + count]` asynchronously
    /// ahead of compute (e.g., prefetching the next layer's MoE experts or weight slab).
    public func prefetch(offset: Int, count: Int) {
        guard offset >= 0, count > 0, offset < byteCount else { return }
        let clamped = Swift.min(count, byteCount - offset)
        unsafe bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let ptr = unsafe UnsafeMutableRawPointer(mutating: base.advanced(by: offset))
            _ = unsafe madvise(ptr, clamped, MADV_WILLNEED)
        }
    }

    /// Opens a direct `AemiIO.RawFileMap` over `path` for zero-Foundation `madvise`-backed reads.
    public func openRawMap() throws(EngineError) -> RawFileMap {
        let fd = unsafe open(path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else {
            throw EngineError.unreadableFile(path: path, errno: errno)
        }
        defer { close(fd) }
        do {
            return try RawFileMap(fileDescriptor: fd, capacity: byteCount)
        } catch {
            throw EngineError.unreadableFile(path: path, errno: EIO)
        }
    }

    /// `Data`'s slice shares storage, so this does not fault anything in — the pages are touched only when the slice is actually read.
    public func slice(offset: Int, count: Int) throws(EngineError) -> Data {
        guard offset >= 0, count >= 0, offset <= byteCount, byteCount - offset >= count else {
            throw EngineError.truncatedFile(
                path: path, needed: offset.addingReportingOverflow(count).partialValue,
                available: byteCount)
        }
        let start = bytes.startIndex + offset
        return bytes[start ..< (start + count)]
    }
}
