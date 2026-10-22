public import Foundation

/// A model file mapped into the address space, never read into it: mapped pages stay clean and the kernel can drop and re-fault them for free, unlike anonymous memory, which is what keeps a partly-active model within a 16 GiB machine.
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
