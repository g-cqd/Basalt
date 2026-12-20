public import AemiIO
public import Foundation

#if canImport(Darwin)
    import Darwin
#elseif canImport(Glibc)
    import Glibc
#elseif canImport(Musl)
    import Musl
#endif

/// A model file mapped into the address space, never read into it: mapped pages stay clean and the kernel can drop and re-fault them for free, unlike anonymous memory, which is what keeps a partly-active model within a 16 GiB machine.
///
/// **Shared and read-only, mapped here rather than by `Data(contentsOf:options: .alwaysMapped)`.** Foundation maps
/// copy-on-write (`MAP_PRIVATE`), and Metal wires a `bytesNoCopy` buffer for the GPU with write access, so the first
/// GPU read of a weight page copied it into a private anonymous page and wired the copy: measured on an M3, a 1.07 GB
/// file read once by a kernel left 1.07 GB of pages flagged copied, anonymous and modified (`mincore`), and Ornith-9B
/// held about 6.6 GB of such copies while the file's own pages were evicted. Mapped `MAP_SHARED` and `PROT_READ`, the
/// GPU wires the file's own page-cache pages instead — the same kernel reads the same bytes, no page is copied — so the
/// weights stay clean file pages the kernel can drop and re-read rather than swap, and ``lockResident()`` pins the pages
/// the GPU uses without a second copy. A kernel that wrote to a weight would now fault instead of writing to a copy.
///
/// Exposes explicit `madvise` prefetching (`prefetch(offset:count:)`) and page release hints for MoE expert streaming and cold model loads.
public struct MappedFile: Sendable {
    public let bytes: Data

    public let path: String

    /// Maps `url` shared and read-only; the mapping lives as long as ``bytes`` or any slice of it.
    public init(contentsOf url: URL) throws(EngineError) {
        path = url.path
        let fd = unsafe open(url.path, O_RDONLY | O_CLOEXEC)
        guard fd >= 0 else { throw EngineError.unreadableFile(path: url.path, errno: errno) }
        defer { close(fd) }
        var info = stat()
        guard unsafe fstat(fd, &info) == 0 else {
            throw EngineError.unreadableFile(path: url.path, errno: errno)
        }
        let size = Int(info.st_size)
        guard size > 0 else {
            bytes = Data()
            return
        }
        guard let base = unsafe mmap(nil, size, PROT_READ, MAP_SHARED, fd, 0), unsafe base != MAP_FAILED
        else {
            throw EngineError.unreadableFile(path: url.path, errno: errno)
        }
        // Unmapping also releases any lock taken with `lockResident()`.
        bytes = unsafe Data(
            bytesNoCopy: base, count: size,
            deallocator: .custom { pointer, count in _ = unsafe munmap(pointer, count) })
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

    /// Advises the VM subsystem (`MADV_DONTNEED`) that clean mapped pages in `[offset ..< offset + count]` can be
    /// reclaimed without paging (e.g., after reading cold MoE weight slabs).
    public func releasePages(offset: Int, count: Int) {
        guard offset >= 0, count > 0, offset < byteCount else { return }
        let clamped = Swift.min(count, byteCount - offset)
        unsafe bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let ptr = unsafe UnsafeMutableRawPointer(mutating: base.advanced(by: offset))
            _ = unsafe madvise(ptr, clamped, MADV_DONTNEED)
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
