import AemiKernel
import BasaltCore
import Dispatch
import Foundation
public import Metal
import Synchronization

/// Fail-open hardware `MTLSharedEvent` handoff controller between the Metal GPU and the Apple Neural Engine
/// with a 3-flight slot ring and an **inverted-polarity `abortFlag` shared buffer** so a watchdog timeout
/// never lets a woken GPU consumer read unwritten or stale `IOSurface` activations.
///
/// Polarity protocol per flight slot (`0 ..< flightCount`, default `3`):
/// - `allocateJob()` initializes `abortFlag[slot] = 1` (`aborted` by default — fail-closed for data validity!)
///   with release-atomic `Synchronization.Atomic<UInt32>` ordering and arms a bounded deadline timer
///   (`deadlineSeconds`, default `1.5 s`, well below macOS's 5 s IOAccelerator reset).
/// - On clean ANE completion, `complete(ticket, success: true)` clears `abortFlag[slot] = 0` (`valid`)
///   via an atomic store-release + `atomicMemoryFence(ordering: .releasing)` and disarms the deadline timer.
/// - On ANE failure or deadline expiry, `retire()` writes `abortFlag[slot] = 1` (`aborted`) with release
///   semantics for every flight slot, issues a release memory fence, and only then raises `waitEvent` /
///   `signalEvent` to `highestAllocated` so every queued GPU waiter unblocks and observes `abortFlag == 1`.
///
/// SAFETY: `abortFlagsBuffer` is a fixed-size `.storageModeShared` `MTLBuffer` allocated once in `init`
/// with lifetime bound to `self` (`length >= flightCount * MemoryLayout<Atomic<UInt32>>.stride`, 4-byte aligned).
/// Every slot word is initialized once to `Atomic<UInt32>(flagAborted)` in `init` and accessed solely via
/// `atomicStoreRelease` / `atomicLoadAcquire`.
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
        let byteLength = clampedFlights * MemoryLayout<Atomic<UInt32>>.stride
        guard let pair = ANESharedEventPair(device: device),
            let flagsBuf = device.makeBuffer(length: byteLength, options: .storageModeShared)
        else { return nil }
        // SAFETY: `flagsBuf` is newly allocated with `clampedFlights * 4` bytes (page-aligned by Metal),
        // initialized once to `Atomic<UInt32>(flagAborted)` before `self` escapes.
        let atomicBase = unsafe flagsBuf.contents()
            .bindMemory(to: Atomic<UInt32>.self, capacity: clampedFlights)
        for i in 0 ..< clampedFlights {
            unsafe (atomicBase + i).initialize(to: Atomic<UInt32>(Self.flagAborted))
        }
        atomicMemoryFence(ordering: .releasing)
        self.pair = pair
        self.deadlineSeconds = Swift.max(deadlineSeconds, 0.05)
        self.flightCount = clampedFlights
        self.abortFlagsBuffer = flagsBuf
    }

    public var isRetired: Bool {
        state.withLock(\.retired)
    }

    /// Reads the current inverted-polarity flag for `slotIndex` (`1 = aborted/pending`, `0 = valid`)
    /// with acquire semantics so subsequent reads of slot activations observe all prior ANE writes.
    public func abortFlag(forSlot slotIndex: Int) -> UInt32 {
        guard slotIndex >= 0, slotIndex < flightCount else { return Self.flagAborted }
        return atomicLoadAcquire(slot: slotIndex)
    }

    /// Convenience check: `true` iff `ticket`'s slot completed cleanly (`abortFlag == 0`) with acquire ordering.
    public func isSlotOutputValid(_ ticket: JobTicket) -> Bool {
        abortFlag(forSlot: ticket.slotIndex) == Self.flagValid
    }

    /// Byte offset of `slotIndex`'s `UInt32` abort flag inside `abortFlagsBuffer`.
    public func abortFlagByteOffset(forSlot slotIndex: Int) -> Int {
        Swift.max(0, Swift.min(slotIndex, flightCount - 1)) * MemoryLayout<UInt32>.stride
    }

    /// Reserves a fresh `(ready, done, slotIndex)` ticket, sets `abortFlag[slotIndex] = 1` (aborted-by-default)
    /// with release ordering, and arms its fail-open deadline timer. Returns `nil` if already retired.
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

            atomicStoreRelease(Self.flagAborted, slot: slot)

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
    /// - On `success == true`: clears `abortFlag[slotIndex] = 0` (`valid`) with release ordering if not retired,
    ///   then cancels the watchdog timer.
    /// - On `success == false`: leaves `abortFlag[slotIndex] = 1` (`aborted`), retires the handoff, and raises
    ///   shared events after a release fence so every queued GPU waiter unblocks and observes `abortFlag == 1`.
    public func complete(_ ticket: JobTicket, success: Bool) {
        if !success {
            retire()
            return
        }
        let timer: (any DispatchSourceTimer)? = state.withLock { s in
            if !s.retired, ticket.slotIndex >= 0, ticket.slotIndex < flightCount {
                atomicStoreRelease(Self.flagValid, slot: ticket.slotIndex)
            }
            return s.activeDeadlines.removeValue(forKey: ticket.doneValue)
        }
        timer?.cancel()
    }

    /// Permanently retires the handoff, marks every flight slot `flagAborted` (1) with release ordering,
    /// issues a release memory fence, cancels all pending watchdog timers, and raises both `waitEvent` and
    /// `signalEvent` to the highest allocated watermark so every queued GPU/ANE waiter unblocks cleanly.
    public func retire() {
        let (watermark, timers) = state.withLock { s -> (UInt64, [any DispatchSourceTimer]) in
            s.retired = true
            for i in 0 ..< flightCount {
                atomicStoreRelease(Self.flagAborted, slot: i)
            }
            let all = Array(s.activeDeadlines.values)
            s.activeDeadlines.removeAll()
            return (s.highestAllocated, all)
        }
        // Release fence guarantees every `flagAborted` store is globally visible to GPU/ANE before raising events.
        atomicMemoryFence(ordering: .releasing)
        for timer in timers { timer.cancel() }
        if watermark > 0 {
            pair.waitEvent.signaledValue = Swift.max(pair.waitEvent.signaledValue, watermark)
            pair.signalEvent.signaledValue = Swift.max(pair.signalEvent.signaledValue, watermark)
        }
    }

    /// Hardware store-release (`STLR`) to `abortFlagsBuffer[slot]`.
    private func atomicStoreRelease(_ value: UInt32, slot: Int) {
        // SAFETY: `slot` is bounds-checked (`0 <= slot < flightCount`); `abortFlagsBuffer` was bound to
        // `Atomic<UInt32>` in `init` and lives for the entire lifetime of `self`.
        let ptr = unsafe abortFlagsBuffer.contents()
            .assumingMemoryBound(to: Atomic<UInt32>.self)
        unsafe ptr[slot].store(value, ordering: .releasing)
    }

    /// Hardware load-acquire (`LDAR`) from `abortFlagsBuffer[slot]`.
    private func atomicLoadAcquire(slot: Int) -> UInt32 {
        // SAFETY: `slot` is bounds-checked (`0 <= slot < flightCount`); `abortFlagsBuffer` was bound to
        // `Atomic<UInt32>` in `init` and lives for the entire lifetime of `self`.
        let ptr = unsafe abortFlagsBuffer.contents()
            .assumingMemoryBound(to: Atomic<UInt32>.self)
        return unsafe ptr[slot].load(ordering: .acquiring)
    }
}
