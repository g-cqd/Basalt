import Foundation

/// A model file mapped into the address space, never read into it.
///
/// Weight files are the largest thing this engine touches — a 4 GiB GGUF is
/// ordinary — and the machine has 16 GiB total. What breaks a machine that size
/// is not file size but *residency*: pages read into anonymous memory are dirty
/// and can only leave through swap, while mapped file pages stay clean and the
/// kernel can drop and re-fault any of them for free. A model whose weights are
/// only partly active per token then costs what it actually reads rather than
/// what it stores.
///
/// The same argument decides how these pages reach the GPU. Apple silicon's
/// memory is unified, so a page-aligned mapping can be wrapped with
/// `makeBuffer(bytesNoCopy:)` and read by the GPU in place; copying instead
/// doubles the footprint and makes the copy dirty. Wiring is the sharper
/// hazard — `recommendedMaxWorkingSetSize` is 13.00 GiB on this machine and
/// wired pages cannot be evicted at all, so a path that wires every weight
/// exhausts a 16 GiB machine at a model size the mapped path handles
/// comfortably.
///
/// `.alwaysMapped` rather than `.mappedIfSafe` because the "if safe" variant
/// silently falls back to a full read on volumes it dislikes, which is exactly
/// the failure this type exists to prevent.
///
/// The mapping's lifetime is the `Data`'s: every ``TensorView`` handed out by a
/// loader keeps a copy of that `Data`, so a tensor cannot outlive its bytes.
public struct MappedFile: Sendable {
    /// The whole file, as mapped pages.
    public let bytes: Data

    /// Where the file came from, for error messages.
    public let path: String

    /// Maps the file at `url`.
    ///
    /// - Throws: ``EngineError/unreadableFile(path:errno:)`` when the file is
    ///   missing or cannot be mapped. The `errno` is best-effort: Foundation
    ///   reports a `CocoaError`, and the underlying code is carried through
    ///   when it exposes one.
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

    /// The mapped length in bytes.
    public var byteCount: Int { bytes.count }

    /// A reader positioned at the start of the file.
    public func reader() -> ByteReader { ByteReader(bytes, path: path) }

    /// A sub-range of the mapping, still zero-copy.
    ///
    /// `Data`'s slice shares storage, so this does not fault anything in; the
    /// pages are touched when the slice is actually read.
    ///
    /// - Throws: ``EngineError/truncatedFile(path:needed:available:)`` when the
    ///   range runs past the end of the file — the shape most corrupt or
    ///   half-downloaded model files take.
    public func slice(offset: Int, count: Int) throws(EngineError) -> Data {
        guard offset >= 0, count >= 0, offset <= byteCount, byteCount - offset >= count else {
            throw EngineError.truncatedFile(
                path: path, needed: offset.addingReportingOverflow(count).partialValue,
                available: byteCount)
        }
        let start = bytes.startIndex + offset
        return bytes[start..<(start + count)]
    }
}
