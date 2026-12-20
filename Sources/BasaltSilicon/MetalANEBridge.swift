import CBasaltANE
public import Metal
import Synchronization

/// Errors thrown by `BasaltSilicon` compute, ANE, and shared-memory execution primitives.
public enum SiliconError: Error, Sendable, Equatable {
    case aneUnavailable
    case unsupportedANEArchitecture
    case invalidShape(String)
    case compilerFailed(status: Int32)
    case loadFailed(String)
    case executionFailed(String)
    case sharedBufferUnavailable
    case sharedEventsUnsupported
}

/// Zero-copy shared-memory surface bridging Metal (`MTLBuffer`) and the Apple Neural Engine
/// (`IOSurface`) with zero CPU copies between GPU shaders and ANE kernels.
/// SAFETY: `metalBuffer`, `baseAddress`, and `owner` are immutable value handles keeping the aliased `IOSurface` alive; GPU/ANE ordering is coordinated via `MetalANEEventBridge`.
@safe public struct SharedIOSurfaceBuffer: @unchecked Sendable {
    /// Zero-copy `MTLBuffer` (`.storageModeShared`) directly aliasing the ANE `IOSurface` pages.
    public let metalBuffer: any MTLBuffer

    /// Strong lifetime anchor keeping the owning `ANEShader` (and its `IOSurface`) alive at least
    /// as long as this buffer wrapper exists.
    private let owner: AnyObject

    /// Raw page-aligned base pointer to the shared memory (for CPU/NEON inspection or direct writes).
    let baseAddress: UnsafeMutableRawPointer

    /// Allocated byte capacity of the shared `IOSurface`.
    public let byteCount: Int

    init(
        metalBuffer: any MTLBuffer, owner: AnyObject,
        baseAddress: UnsafeMutableRawPointer, byteCount: Int
    ) {
        self.metalBuffer = metalBuffer
        self.owner = owner
        unsafe self.baseAddress = baseAddress
        self.byteCount = byteCount
    }

    /// Invokes `body` with a mutable raw buffer pointer to the shared `IOSurface` pages.
    public func withUnsafeMutableBytes<R>(
        _ body: (UnsafeMutableRawBufferPointer) throws -> R
    ) rethrows -> R {
        try unsafe body(UnsafeMutableRawBufferPointer(start: baseAddress, count: byteCount))
    }
}

/// Hardware-synchronized Metal ↔ ANE shared event pair (`MTLSharedEvent` ↔ `IOSurfaceSharedEvent`).
///
/// Enables true zero-CPU-stall pipelining between Metal GPU shaders and ANE kernels:
/// 1. Metal command buffer encodes GPU shader output into `ANEShader.inputBuffer(at:)`, then calls
///    `commandBuffer.encodeSignalEvent(bridge.gpuToANEEvent, value: step)`.
/// 2. Caller calls `shader.enqueueAsync(events: bridge, waitValue: step, signalValue: step)` —
///    ANE waits in hardware firmware for the GPU, executes directly on the shared `IOSurface`,
///    and signals `bridge.aneToGPUEvent = step` in firmware upon completion.
/// 3. Next Metal command buffer calls `commandBuffer.encodeWaitForEvent(bridge.aneToGPUEvent, value: step)`
///    before reading `ANEShader.outputBuffer(at:)` in a GPU shader — with zero CPU round-trips.
/// SAFETY: `handle` and `MTLSharedEvent` handles are immutable after `init`, ticket allocation uses `Atomic<UInt64>`, and teardown occurs only in `deinit`.
@safe public final class MetalANEEventBridge: @unchecked Sendable {
    let handle: OpaquePointer

    /// Event the GPU signals when ANE inputs are ready (`encodeSignalEvent(_:value:)`).
    public let gpuToANEEvent: any MTLSharedEvent

    /// Event the ANE signals in firmware when outputs are ready (`encodeWaitForEvent(_:value:)`).
    public let aneToGPUEvent: any MTLSharedEvent

    private let ticketCounter = Atomic<UInt64>(0)

    /// Returns a strictly monotonic non-zero event value safe to use with `encodeSignalEvent` /
    /// `enqueueAsync` / `encodeWaitForEvent` across concurrent threads.
    public func nextTicket() -> UInt64 {
        ticketCounter.wrappingAdd(1, ordering: .relaxed).newValue
    }

    public init(device: any MTLDevice) throws(SiliconError) {
        let rawDevice = unsafe Unmanaged.passUnretained(device as AnyObject).toOpaque()
        guard let created = unsafe basalt_ane_shared_event_pair_create(rawDevice) else {
            throw .sharedEventsUnsupported
        }
        guard let waitPtr = unsafe basalt_ane_shared_event_wait_metal(created),
            let sigPtr = unsafe basalt_ane_shared_event_signal_metal(created)
        else {
            unsafe basalt_ane_shared_event_pair_destroy(created)
            throw .sharedEventsUnsupported
        }
        guard
            let waitObj = unsafe Unmanaged<AnyObject>.fromOpaque(waitPtr).takeUnretainedValue()
                as? any MTLSharedEvent,
            let sigObj = unsafe Unmanaged<AnyObject>.fromOpaque(sigPtr).takeUnretainedValue()
                as? any MTLSharedEvent
        else {
            unsafe basalt_ane_shared_event_pair_destroy(created)
            throw .sharedEventsUnsupported
        }
        unsafe self.handle = created
        self.gpuToANEEvent = waitObj
        self.aneToGPUEvent = sigObj
    }

    /// Blocks up to `timeoutMilliseconds` for the last enqueued ANE async dispatch's completion callback.
    public func waitForCompletion(timeoutMilliseconds: UInt64 = 5_000) -> Bool {
        unsafe basalt_ane_shared_event_wait_completion(handle, timeoutMilliseconds) == 0
    }

    deinit {
        unsafe basalt_ane_shared_event_pair_destroy(handle)
    }
}
