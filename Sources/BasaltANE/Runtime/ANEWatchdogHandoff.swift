import BasaltCore
import Dispatch
import Foundation
public import Metal
import Synchronization

/// Fail-open hardware `MTLSharedEvent` handoff controller between the Metal GPU and the Apple Neural Engine
/// (inspired by `incoai/splash`'s `runtime/ane/Handoff.hpp`).
///
/// Why this exists:
/// When a GPU command buffer encodes `encodeWaitForEvent(signalEvent, value: done)` waiting for an ANE
/// evaluation, a stalled or failing ANE daemon would otherwise hang the Metal command queue until macOS's
/// 5-second IOAccelerator watchdog resets the GPU!
///
/// `ANEWatchdogHandoff` prevents GPU deadlocks deterministically:
/// - Every job allocates a monotonically increasing `(ready, done)` pair on `ANESharedEventPair`.
/// - A bounded deadline timer (`deadlineSeconds`, default `1.5s`) arms when the job is submitted.
/// - If ANE finishes in time, `complete(jobID:success:true)` cancels the timer cleanly.
/// - If ANE fails to start, reports an error, or misses the deadline, `retire()` raises `signalEvent`
///   immediately to the highest allocated watermark (`>= every in-flight GPU wait`) and permanently marks
///   the handoff retired so every pending GPU command buffer unblocks cleanly and callers fall back to GPU.
public final class ANEWatchdogHandoff: Sendable {
    public struct JobTicket: Sendable, Equatable {
        public let readyValue: UInt64
        public let doneValue: UInt64
    }

    private struct State: Sendable {
        var nextValue: UInt64 = 0
        var highestAllocated: UInt64 = 0
        var retired = false
        var activeDeadlines: [UInt64: any DispatchSourceTimer] = [:]
    }

    public let pair: ANESharedEventPair
    public let deadlineSeconds: Double
    private let state = Mutex(State())
    private let timerQueue = DispatchQueue(label: "basalt.ane.watchdog", qos: .userInitiated)

    public init?(device: any MTLDevice, deadlineSeconds: Double = 1.5) {
        guard let pair = ANESharedEventPair(device: device) else { return nil }
        self.pair = pair
        self.deadlineSeconds = Swift.max(deadlineSeconds, 0.05)
    }

    public var isRetired: Bool {
        state.withLock(\.retired)
    }

    /// Reserves a fresh `(ready, done)` event pair and arms its fail-open deadline timer.
    /// Returns `nil` if the handoff has already been retired due to an earlier ANE failure/timeout.
    public func allocateJob() -> JobTicket? {
        let result: (ticket: JobTicket, timer: any DispatchSourceTimer)? = state.withLock { s in
            guard !s.retired else { return nil }
            s.nextValue += 1
            let ready = s.nextValue
            s.nextValue += 1
            let done = s.nextValue
            s.highestAllocated = done

            let timer = DispatchSource.makeTimerSource(queue: timerQueue)
            timer.schedule(deadline: .now() + deadlineSeconds)
            s.activeDeadlines[done] = timer
            return (JobTicket(readyValue: ready, doneValue: done), timer)
        }
        guard let (ticket, timer) = result else { return nil }
        timer.setEventHandler { [weak self] in
            self?.retire()
        }
        timer.resume()
        return ticket
    }

    /// Marks `ticket` finished. On `success == true`, disarms its deadline timer; on `success == false`,
    /// immediately retires the handoff and raises the shared event so no GPU waiter can deadlock.
    public func complete(_ ticket: JobTicket, success: Bool) {
        if !success {
            retire()
            return
        }
        let timer = state.withLock { s in
            s.activeDeadlines.removeValue(forKey: ticket.doneValue)
        }
        timer?.cancel()
    }

    /// Permanently retires the handoff, cancels all pending watchdog timers, and raises both `waitEvent`
    /// and `signalEvent` to the highest allocated value so every queued GPU/ANE waiter unblocks immediately.
    public func retire() {
        let (watermark, timers) = state.withLock { s -> (UInt64, [any DispatchSourceTimer]) in
            s.retired = true
            let all = Array(s.activeDeadlines.values)
            s.activeDeadlines.removeAll()
            return (s.highestAllocated, all)
        }
        for timer in timers { timer.cancel() }
        if watermark > 0 {
            pair.waitEvent.signaledValue = Swift.max(pair.waitEvent.signaledValue, watermark)
            pair.signalEvent.signaledValue = Swift.max(pair.signalEvent.signaledValue, watermark)
        }
    }
}
