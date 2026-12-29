import AemiKernel
import BasaltCore
import Dispatch
import Foundation
public import Metal

/// Fail-open hardware `MTLSharedEvent` handoff controller between the Metal GPU and the Apple Neural Engine
/// with a 3-flight slot ring and an **inverted-polarity `abortFlag` shared buffer** so a watchdog timeout
/// never lets a woken GPU consumer read unwritten or stale `IOSurface` activations.
///
/// Polarity protocol per flight slot (`0 ..< flightCount`, default `3`):
/// - `allocateJob()` initializes `abortFlag[slot] = 1` (`aborted` by default — fail-closed for data validity!)
///   and arms a bounded deadline timer (`deadlineSeconds`, default `1.5 s`, well below macOS's 5 s IOAccelerator reset).
/// - On clean ANE completion, `complete(ticket, success: true)` clears `abortFlag[slot] = 0` (`valid`)
///   with a release fence and disarms the deadline timer.
/// - On ANE failure or deadline expiry, `retire()` leaves `abortFlag[slot] == 1` (`aborted`), marks every
///   in-flight slot aborted, and raises `signalEvent` / `waitEvent` to `highestAllocated` so every queued GPU
///   waiter unblocks immediately and checks `abortFlag[slot] == 0` before merging ANE output.
///
/// SAFETY: `abortFlagsBuffer` is a fixed-size `.storageModeShared` `MTLBuffer` allocated once in `init`
/// with lifetime bound to `self`; slot words are written through bounded `UInt32` offsets under `state` lock.
@safe
public final class ANEWatchdogHandoff: @unchecked Sendable {
    /// Default 3-flight ring depth (Slot 0: GPU producer, Slot 1: ANE firmware, Slot 2: GPU consumer).
    public static let defaultFlightCount = 3

    /// Flag value indicating the slot's ANE output is NOT valid (default before completion, or after timeout/error).
    public static let flagAborted: UInt32 = 1
    /// Flag value indicating the slot's ANE output completed cleanly and is safe for GPU consumption.
    public static let flagValid: UInt32 = 0

    public struct JobTicket: Sendable, Equatable {
        public let readyValue: UInt64
        public let doneValue: UInt64
        public let slotIndex: Int

        public init(readyValue: UInt64, doneValue: UInt64, slotIndex: Int = 0) {
            self.readyValue = readyValue
            self.doneValue = doneValue
            self.slotIndex = slotIndex
        }
    }

    private struct State: Sendable {
        var nextValue: UInt64 = 0
        var nextSlot: Int = 0
        var highestAllocated: UInt64 = 0
        var retired = false
        var activeDeadlines: [UInt64: any DispatchSourceTimer] = [:]
    }

    public let pair: ANESharedEventPair
    public let deadlineSeconds: Double
    public let flightCount: Int
    /// GPU-visible `.storageModeShared` buffer holding `flightCount` inverted-polarity `UInt32` flags
    /// (`1 = aborted/pending`, `0 = valid`). GPU consumers read `abortFlagsBuffer[ticket.slotIndex]` after
    /// `encodeWaitForEvent(pair.signalEvent, value: ticket.doneValue)` before trusting ANE output.
    public let abortFlagsBuffer: any MTLBuffer

    private let state = Lock(State())
    private let timerQueue = DispatchQueue(label: "basalt.ane.watchdog", qos: .userInitiated)

    public init?(
        device: any MTLDevice,
        deadlineSeconds: Double = 1.5,
        flightCount: Int = ANEWatchdogHandoff.defaultFlightCount
    ) {
        let clampedFlights = Swift.max(1, flightCount)
        guard let pair = ANESharedEventPair(device: device),
            let flagsBuf = device.makeBuffer(
                length: clampedFlights * MemoryLayout<UInt32>.stride,
                options: .storageModeShared)
        else { return nil }
        // Initialize every slot to `flagAborted` (1): fail-closed until explicitly cleared on clean completion.
        let ptr = unsafe flagsBuf.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0 ..< clampedFlights { unsafe ptr[i] = Self.flagAborted }
        self.pair = pair
        self.deadlineSeconds = Swift.max(deadlineSeconds, 0.05)
        self.flightCount = clampedFlights
        self.abortFlagsBuffer = flagsBuf
    }

    public var isRetired: Bool {
        state.withLock(\.retired)
    }

    /// Reads the current inverted-polarity flag for `slotIndex` (`1 = aborted/pending`, `0 = valid`).
    public func abortFlag(forSlot slotIndex: Int) -> UInt32 {
        guard slotIndex >= 0, slotIndex < flightCount else { return Self.flagAborted }
        return state.withLock { _ in
            let ptr = unsafe abortFlagsBuffer.contents().assumingMemoryBound(to: UInt32.self)
            return unsafe ptr[slotIndex]
        }
    }

    /// Convenience check: `true` iff `ticket`'s slot completed cleanly (`abortFlag == 0`) and handoff is valid.
    public func isSlotOutputValid(_ ticket: JobTicket) -> Bool {
        abortFlag(forSlot: ticket.slotIndex) == Self.flagValid
    }

    /// Byte offset of `slotIndex`'s `UInt32` abort flag inside `abortFlagsBuffer`.
    public func abortFlagByteOffset(forSlot slotIndex: Int) -> Int {
        Swift.max(0, Swift.min(slotIndex, flightCount - 1)) * MemoryLayout<UInt32>.stride
    }

    /// Reserves a fresh `(ready, done, slotIndex)` ticket, sets `abortFlag[slotIndex] = 1` (aborted-by-default),
    /// and arms its fail-open deadline timer. Returns `nil` if the handoff has already been retired.
    public func allocateJob() -> JobTicket? {
        let result: (ticket: JobTicket, timer: any DispatchSourceTimer)? = state.withLock { s in
            guard !s.retired else { return nil }
            s.nextValue += 1
            let ready = s.nextValue
            s.nextValue += 1
            let done = s.nextValue
            s.highestAllocated = done
            let slot = s.nextSlot % flightCount
            s.nextSlot += 1

            let ptr = unsafe abortFlagsBuffer.contents().assumingMemoryBound(to: UInt32.self)
            unsafe ptr[slot] = Self.flagAborted

            let timer = DispatchSource.makeTimerSource(queue: timerQueue)
            timer.schedule(deadline: .now() + deadlineSeconds)
            s.activeDeadlines[done] = timer
            return (JobTicket(readyValue: ready, doneValue: done, slotIndex: slot), timer)
        }
        guard let (ticket, timer) = result else { return nil }
        timer.setEventHandler { [weak self] in
            self?.retire()
        }
        timer.resume()
        return ticket
    }

    /// Marks `ticket` finished.
    /// - On `success == true`: clears `abortFlag[slotIndex] = 0` (`valid`) if not retired, and cancels the timer.
    /// - On `success == false`: leaves `abortFlag[slotIndex] = 1` (`aborted`), retires the handoff, and raises
    ///   shared events so every queued GPU waiter unblocks cleanly and observes `abortFlag == 1`.
    public func complete(_ ticket: JobTicket, success: Bool) {
        if !success {
            retire()
            return
        }
        let timer: (any DispatchSourceTimer)? = state.withLock { s in
            if !s.retired, ticket.slotIndex >= 0, ticket.slotIndex < flightCount {
                let ptr = unsafe abortFlagsBuffer.contents().assumingMemoryBound(to: UInt32.self)
                unsafe ptr[ticket.slotIndex] = Self.flagValid
            }
            return s.activeDeadlines.removeValue(forKey: ticket.doneValue)
        }
        timer?.cancel()
    }

    /// Permanently retires the handoff, marks every flight slot `flagAborted` (1), cancels all pending watchdog
    /// timers, and raises both `waitEvent` and `signalEvent` to the highest allocated watermark so every queued
    /// GPU/ANE waiter unblocks immediately without ever reading corrupted activations.
    public func retire() {
        let (watermark, timers) = state.withLock { s -> (UInt64, [any DispatchSourceTimer]) in
            s.retired = true
            let ptr = unsafe abortFlagsBuffer.contents().assumingMemoryBound(to: UInt32.self)
            for i in 0 ..< flightCount { unsafe ptr[i] = Self.flagAborted }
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
