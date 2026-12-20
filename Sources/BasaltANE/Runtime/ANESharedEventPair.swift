public import BasaltCore
import CBasaltANE
public import Metal
import Synchronization

/// Hardware-synchronized Metal↔ANE shared event pair (`IOSurfaceSharedEvent` bridged into `MTLSharedEvent`).
///
/// Enables true zero-CPU-wait GPU → ANE → GPU pipelines on unified memory:
/// 1. GPU command buffer on queue 1 writes into `ANECompiledGraph.makeZeroCopyMetalBuffer(forInput:)`
///    and calls `cb1.encodeSignalEvent(pair.waitEvent, value: k)`.
/// 2. Host submits `compiledGraph.submitWithSharedEvents(pair, waitValue: k, signalValue: k)`.
/// 3. GPU command buffer on queue 2 calls `cb2.encodeWaitForEvent(pair.signalEvent, value: k)` and
///    reads `ANECompiledGraph.makeZeroCopyMetalBuffer(forOutput:)` with zero CPU stalls or copies.
///
/// Important: GPU signal and wait command buffers must live on separate `MTLCommandQueue` instances
/// because Metal executes buffers within a single serial queue in FIFO order.
/// Verified on Apple M3 (`h15g`), macOS 27.2.1 (`26B131`).
/// SAFETY: `handle`, `waitEvent`, and `signalEvent` are immutable after `init`; hardware `MTLSharedEvent` values are monotonically signalled across GPU/ANE queues and destroyed only in `deinit`.
@safe
public final class ANESharedEventPair: @unchecked Sendable {
    private let handle: OpaquePointer
    public let waitEvent: any MTLSharedEvent
    public let signalEvent: any MTLSharedEvent

    public init?(device: any MTLDevice) {
        let rawDev = unsafe Unmanaged.passUnretained(device as AnyObject).toOpaque()
        guard let created = unsafe basalt_ane_shared_event_pair_create(rawDev),
            let rawWait = unsafe basalt_ane_shared_event_wait_metal(created),
            let rawSig = unsafe basalt_ane_shared_event_signal_metal(created)
        else { return nil }
        let waitObj = unsafe Unmanaged<AnyObject>.fromOpaque(rawWait).takeUnretainedValue()
        let sigObj = unsafe Unmanaged<AnyObject>.fromOpaque(rawSig).takeUnretainedValue()
        guard let wEv = waitObj as? any MTLSharedEvent, let sEv = sigObj as? any MTLSharedEvent else {
            unsafe basalt_ane_shared_event_pair_destroy(created)
            return nil
        }
        unsafe self.handle = created
        self.waitEvent = wEv
        self.signalEvent = sEv
    }

    deinit { unsafe basalt_ane_shared_event_pair_destroy(handle) }

    var rawHandle: OpaquePointer { unsafe handle }

    /// Waits up to `timeoutMilliseconds` for the last submitted async evaluation's completion handler.
    public func waitCompletion(timeoutMilliseconds: UInt64 = 500) -> Bool {
        unsafe basalt_ane_shared_event_wait_completion(handle, timeoutMilliseconds) == 0
    }
}

extension ANEModel {
    func submitAsync(
        // @dl:accept -- BasaltANE and standalone BasaltSilicon both bridge basalt_ane_model_evaluate_async_events
        events: ANESharedEventPair, waitValue: UInt64, signalValue: UInt64
    ) throws(EngineError) {
        var message = [CChar](repeating: 0, count: 512)
        let status = unsafe basalt_ane_model_evaluate_async_events(
            rawHandle, events.rawHandle, waitValue, signalValue, &message, message.count)
        guard status == 0 else {
            let text = String(
                decoding: message.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) },
                as: UTF8.self)
            throw refusal(text)
        }
    }
}

extension ANECompiledGraph {
    /// Submits an asynchronous hardware-ordered ANE evaluation synchronized via `events`.
    /// ANE blocks in firmware until `events.waitEvent >= waitValue`, runs on its mapped IOSurfaces,
    /// and signals `events.signalEvent = signalValue` upon completion.
    public func submitWithSharedEvents(
        _ events: ANESharedEventPair, waitValue: UInt64, signalValue: UInt64
    ) throws(EngineError) {
        let err = state.withLock { (state) -> EngineError? in
            do throws(EngineError) {
                try state.model.submitAsync(
                    events: events, waitValue: waitValue, signalValue: signalValue)
                return nil
            } catch {
                return error
            }
        }
        if let err { throw err }
    }
}
