#if canImport(CoreML) && canImport(CoreVideo) && canImport(IOSurface) && canImport(Metal)
    public import CoreML
    public import CoreVideo
    internal import Foundation
    internal import IOSurface
    public import Metal

    /// Errors thrown by `BasaltCoreML` zero-copy surface allocation, compute-plan gating, or model caching.
    public enum CoreMLANEError: Error, Sendable, Equatable {
        case invalidShape(channels: Int, sequence: Int)
        case pixelBufferAllocationFailed(status: Int32)
        case iosurfaceUnavailable
        case metalBufferAliasingFailed
        case computePlanRejected(aneCoverage: Double, reason: String)
        case canaryFailed(relativeL2: Double, nonFiniteCount: Int, tolerance: Double)
        case cacheDirectoryUnavailable(String)
        case insufficientDiskSpace(availableBytes: Int64, requiredBytes: Int64)
        case compilationFailed(String)
    }

    /// 100% public, SIP-safe, App-Store-safe zero-copy surface bridging:
    /// `CVPixelBuffer` (`kCVPixelFormatType_OneComponent16Half`, 64-byte row-aligned `IOSurface`)
    /// `<->` `MLMultiArray(pixelBuffer:shape:)` (`[1, channels, 1, sequence]` FP16)
    /// `<->` `MTLBuffer` (`bytesNoCopy`, `.storageModeShared`).
    ///
    /// Metal shaders write/read directly into the exact physical unified-memory pages consumed by Core ML's
    /// Apple Neural Engine runtime with zero CPU `memcpy`.
    ///
    /// SAFETY: `pixelBuffer`, `multiArray`, `metalBuffer`, and `surface` are immutable after `init`; the
    /// `CVPixelBuffer` retains its underlying `IOSurface` and `IOSurfaceIncrementUseCount` is paired with
    /// `IOSurfaceDecrementUseCount` in `deinit`. Callers serialize concurrent Metal/Core ML access externally.
    @safe
    public final class CoreMLZeroCopySurface: @unchecked Sendable {
        /// Hardware ANE row alignment in bytes (64 bytes = 32 FP16 elements).
        public static let rowAlignmentBytes = 64

        /// Minimum decode width padded to avoid M5 / macOS 27 `0xe00002c2` faults.
        public static let minimumDecodeWidth = 4

        /// Logical channel count `C` (`height` of the backing `CVPixelBuffer`).
        public let channels: Int
        /// Logical sequence width `S` (`width` of the backing `CVPixelBuffer`).
        public let sequence: Int
        /// Physical row stride in bytes queried from `CVPixelBufferGetBytesPerRow` (`>= sequence * 2`, multiple of 64).
        public let rowStrideBytes: Int
        /// Physical row stride in FP16 elements (`rowStrideBytes / 2`).
        public var rowStrideElements: Int { rowStrideBytes / 2 }
        /// Total allocated bytes of the underlying `IOSurface`.
        public let allocatedByteCount: Int

        /// Public `IOSurface`-backed `CVPixelBuffer` (`kCVPixelFormatType_OneComponent16Half`).
        public let pixelBuffer: CVPixelBuffer
        /// Public zero-copy `MLMultiArray` aliasing `pixelBuffer` with shape `[1, channels, 1, sequence]`.
        public let multiArray: MLMultiArray
        /// Public zero-copy `MTLBuffer` (`.storageModeShared`) aliasing the exact same `IOSurface` pages.
        public let metalBuffer: any MTLBuffer

        private let surface: IOSurfaceRef

        /// Computes the 64-byte-aligned row stride in bytes for `sequence` FP16 elements.
        public static func alignedRowStrideBytes(forSequence sequence: Int) -> Int {
            let raw = Swift.max(1, sequence) * MemoryLayout<UInt16>.stride
            return (raw + rowAlignmentBytes - 1) & ~(rowAlignmentBytes - 1)
        }

        /// Allocates a 64-byte-aligned `CVPixelBuffer`, wraps it in `MLMultiArray(pixelBuffer:shape:)`,
        /// and aliases its backing `IOSurface` into a zero-copy `MTLBuffer` on `device`.
        public init(
            channels: Int,
            sequence: Int,
            device: any MTLDevice
        ) throws(CoreMLANEError) {
            guard channels >= 1, sequence >= 1 else {
                throw .invalidShape(channels: channels, sequence: sequence)
            }
            let attributes: [CFString: Any] = [
                kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
                kCVPixelBufferMetalCompatibilityKey: true,
                kCVPixelBufferBytesPerRowAlignmentKey: Self.rowAlignmentBytes
            ]
            var createdBuffer: CVPixelBuffer?
            let status = unsafe CVPixelBufferCreate(
                kCFAllocatorDefault,
                sequence,
                channels,
                kCVPixelFormatType_OneComponent16Half,
                attributes as CFDictionary,
                &createdBuffer)
            guard status == kCVReturnSuccess, let pb = createdBuffer else {
                throw .pixelBufferAllocationFailed(status: status)
            }
            guard let surf = unsafe CVPixelBufferGetIOSurface(pb)?.takeUnretainedValue() else {
                throw .iosurfaceUnavailable
            }

            let rowBytes = CVPixelBufferGetBytesPerRow(pb)
            let allocBytes = IOSurfaceGetAllocSize(surf)
            guard rowBytes >= sequence * 2, allocBytes >= channels * rowBytes else {
                throw .iosurfaceUnavailable
            }

            IOSurfaceIncrementUseCount(surf)
            let base = unsafe IOSurfaceGetBaseAddress(surf)
            guard
                let mtlBuf = unsafe device.makeBuffer(
                    bytesNoCopy: base,
                    length: allocBytes,
                    options: .storageModeShared,
                    deallocator: nil)
            else {
                IOSurfaceDecrementUseCount(surf)
                throw .metalBufferAliasingFailed
            }

            let shape: [NSNumber] = [
                NSNumber(value: 1),
                NSNumber(value: channels),
                NSNumber(value: 1),
                NSNumber(value: sequence)
            ]
            let array = MLMultiArray(pixelBuffer: pb, shape: shape)

            self.channels = channels
            self.sequence = sequence
            self.rowStrideBytes = rowBytes
            self.allocatedByteCount = allocBytes
            self.pixelBuffer = pb
            self.multiArray = array
            self.metalBuffer = mtlBuf
            self.surface = surf
        }

        deinit {
            IOSurfaceDecrementUseCount(surface)
        }

        /// Copies dense channel-major FP16 data (`channels × sequence`) into the 64-byte-strided `IOSurface`.
        public func writeChannelMajorFP16(_ values: [UInt16]) throws(CoreMLANEError) {
            guard values.count == channels * sequence else {
                throw .invalidShape(channels: channels, sequence: sequence)
            }
            let lockStatus = CVPixelBufferLockBaseAddress(pixelBuffer, [])
            guard lockStatus == kCVReturnSuccess else {
                throw .pixelBufferAllocationFailed(status: lockStatus)
            }
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
            guard let raw = unsafe CVPixelBufferGetBaseAddress(pixelBuffer) else {
                throw .iosurfaceUnavailable
            }
            let dst = unsafe raw.assumingMemoryBound(to: UInt16.self)
            let strideElems = rowStrideElements
            values.withUnsafeBufferPointer { src in
                guard let srcBase = src.baseAddress else { return }
                for c in 0 ..< channels {
                    let rowDst = unsafe dst.advanced(by: c * strideElems)
                    let rowSrc = unsafe srcBase.advanced(by: c * sequence)
                    unsafe rowDst.update(from: rowSrc, count: sequence)
                    if strideElems > sequence {
                        unsafe rowDst.advanced(by: sequence)
                            .initialize(
                                repeating: 0, count: strideElems - sequence)
                    }
                }
            }
        }

        /// Reads dense channel-major FP16 data (`channels × sequence`) from the 64-byte-strided `IOSurface`.
        public func readChannelMajorFP16() throws(CoreMLANEError) -> [UInt16] {
            let lockStatus = CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
            guard lockStatus == kCVReturnSuccess else {
                throw .pixelBufferAllocationFailed(status: lockStatus)
            }
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
            guard let raw = unsafe CVPixelBufferGetBaseAddress(pixelBuffer) else {
                throw .iosurfaceUnavailable
            }
            let src = unsafe raw.assumingMemoryBound(to: UInt16.self)
            let strideElems = rowStrideElements
            var out = [UInt16](repeating: 0, count: channels * sequence)
            out.withUnsafeMutableBufferPointer { dst in
                guard let dstBase = dst.baseAddress else { return }
                for c in 0 ..< channels {
                    let rowSrc = unsafe src.advanced(by: c * strideElems)
                    let rowDst = unsafe dstBase.advanced(by: c * sequence)
                    unsafe rowDst.update(from: rowSrc, count: sequence)
                }
            }
            return out
        }
    }
#endif
