import AemiKernel
import Dispatch
public import Metal
import Synchronization

/// N-buffered (default **3-flight**) hardware-synchronized Metal <-> ANE async coprocessor
/// pipeline built on `ANEShader`, `SharedIOSurfaceBuffer`, `MetalANEEventBridge`, dual
/// `MTLCommandQueue`s (separate producer & consumer queues to avoid FIFO head-of-line blocking),
/// and an inverted-polarity `abortFlag` watchdog buffer.
///
/// Thread-safety & kernel-lifetime invariants:
/// - Every flight slot owns a dedicated `ANEShader`, zero-copy `SharedIOSurfaceBuffer` pair,
///   `MetalANEEventBridge`, and its own slot inside `abortFlagsBuffer` (`1 = aborted/pending`,
///   `0 = valid`).
/// - Producer command buffers (`encodeSignalEvent`) and consumer command buffers (`encodeWaitForEvent`)
///   commit to **separate** `MTLCommandQueue`s so GPU frame `t+1` never stalls behind GPU frame `t`
///   waiting on ANE firmware.
/// - Reusing a ring slot drains both the previous Metal consumer command buffer and the ANE
///   firmware completion callback before re-writing its shared `IOSurface`.
/// - `waitUntilIdle()` and `deinit` drain every ring slot before releasing Metal buffers or
///   unmapping ANE `IOSurface`s, preventing IOGPU/ANE use-after-free teardown races.
///
/// SAFETY: `abortFlagsBuffer` and `slots` are immutable after `init`; per-slot mutable state is
/// guarded by `Slot.submitGate` and all in-flight GPU/ANE work is drained before `deinit`.
@safe
public final class MetalANEPipeline: @unchecked Sendable {
    /// Default 3-flight ring depth (GPU producer / ANE firmware / GPU consumer in parallel).
    public static let defaultFlightCount = 3

    /// Inverted-polarity flag values stored in `abortFlagsBuffer`.
    public static let flagAborted: UInt32 = 1
    public static let flagValid: UInt32 = 0

    /// SAFETY: all mutable slot state is guarded by `submitGate` `Lock`, and slot teardown drains in-flight work before deallocation.
    private final class Slot: @unchecked Sendable {
        let index: Int
        let shader: ANEShader
        let input: SharedIOSurfaceBuffer
        let output: SharedIOSurfaceBuffer
        let bridge: MetalANEEventBridge
        let submitGate = Lock<SlotState>(SlotState())

        /// SAFETY: accessed solely while holding `Slot.submitGate`.
        struct SlotState: @unchecked Sendable {
            var ticket: UInt64 = 0
            var lastConsumer: (any MTLCommandBuffer)?
            var hasInFlightANE = false
        }

        init(
            index: Int,
            shader: ANEShader, input: SharedIOSurfaceBuffer, output: SharedIOSurfaceBuffer,
            bridge: MetalANEEventBridge
        ) {
            self.index = index
            self.shader = shader
            self.input = input
            self.output = output
            self.bridge = bridge
        }

        func drain() {
            submitGate.withLock { s in
                drainLocked(&s)
            }
        }

        func drainLocked(_ s: inout SlotState) {
            let consumer = s.lastConsumer
            let pendingANE = s.hasInFlightANE
            s.lastConsumer = nil
            s.hasInFlightANE = false
            consumer?.waitUntilCompleted()
            if pendingANE {
                _ = shader.waitUntilIdle(timeoutMilliseconds: 10_000)
            }
        }
    }

    public let depth: Int
    /// Alias for `depth` reflecting the 3-flight ring geometry.
    public var flightCount: Int { depth }
    /// Dedicated GPU producer queue (encodes input preparation + `encodeSignalEvent(gpuToANEEvent)`).
    public let producerQueue: any MTLCommandQueue
    /// Dedicated GPU consumer queue (encodes `encodeWaitForEvent(aneToGPUEvent)` + output merge).
    public let consumerQueue: any MTLCommandQueue
    /// Shared GPU-visible inverted-polarity `abortFlag` buffer (`depth` × `UInt32`: `1 = aborted`, `0 = valid`).
    public let abortFlagsBuffer: any MTLBuffer

    private let slots: [Slot]
    private let cursor = Atomic<Int>(0)
    private let deadlineSeconds: Double
    private let retired = Atomic<Bool>(false)
    private let watchdogQueue = DispatchQueue(label: "basalt.silicon.ane.watchdog", qos: .userInitiated)

    /// Allocates `depth` (default `3`) independent resident ANE shader instances + shared IOSurface/event slots
    /// backed by two independent `MTLCommandQueue`s (`producerQueue`, `consumerQueue`).
    public init(
        device: any MTLDevice,
        depth: Int = MetalANEPipeline.defaultFlightCount,
        deadlineSeconds: Double = 1.5,
        makeShader: () throws -> ANEShader
    ) throws {
        guard depth >= 1 else {
            throw SiliconError.invalidShape("MetalANEPipeline depth must be >= 1")
        }
        guard let prodQ = device.makeCommandQueue(),
            let consQ = device.makeCommandQueue(),
            let flagsBuf = device.makeBuffer(
                length: depth * MemoryLayout<UInt32>.stride,
                options: .storageModeShared)
        else {
            throw SiliconError.executionFailed("failed to allocate dual Metal command queues or abortFlags buffer")
        }
        let flagPtr = unsafe flagsBuf.contents().assumingMemoryBound(to: UInt32.self)
        for i in 0 ..< depth { unsafe flagPtr[i] = Self.flagAborted }

        var built: [Slot] = []
        built.reserveCapacity(depth)
        for idx in 0 ..< depth {
            let shader = try makeShader()
            let input = try shader.sharedInputBuffer(at: 0, device: device)
            let output = try shader.sharedOutputBuffer(at: 0, device: device)
            let bridge = try MetalANEEventBridge(device: device)
            built.append(Slot(index: idx, shader: shader, input: input, output: output, bridge: bridge))
        }
        self.depth = depth
        self.producerQueue = prodQ
        self.consumerQueue = consQ
        self.abortFlagsBuffer = flagsBuf
        self.deadlineSeconds = Swift.max(0.05, deadlineSeconds)
        self.slots = built
    }

    deinit {
        waitUntilIdle()
    }

    /// True once the watchdog retired this pipeline due to an ANE failure or timeout.
    public var isRetired: Bool { retired.load(ordering: .acquiring) }

    /// Reads the inverted-polarity abort flag for `slotIndex` (`1 = aborted`, `0 = valid`).
    public func abortFlag(forSlot slotIndex: Int) -> UInt32 {
        guard slotIndex >= 0, slotIndex < depth else { return Self.flagAborted }
        let ptr = unsafe abortFlagsBuffer.contents().assumingMemoryBound(to: UInt32.self)
        return unsafe ptr[slotIndex]
    }

    /// Permanently retires the pipeline, marks every slot `flagAborted` (1), and raises every slot's
    /// shared events so no queued GPU command buffer can hang past macOS's 5 s IOAccelerator watchdog.
    public func retireAllSlots() {
        retired.store(true, ordering: .releasing)
        let ptr = unsafe abortFlagsBuffer.contents().assumingMemoryBound(to: UInt32.self)
        for slot in slots {
            unsafe ptr[slot.index] = Self.flagAborted
            let watermark = slot.submitGate.withLock(\.ticket)
            if watermark > 0 {
                slot.bridge.gpuToANEEvent.signaledValue = Swift.max(
                    slot.bridge.gpuToANEEvent.signaledValue, watermark)
                slot.bridge.aneToGPUEvent.signaledValue = Swift.max(
                    slot.bridge.aneToGPUEvent.signaledValue, watermark)
            }
        }
    }

    /// Blocks until every in-flight Metal command buffer and ANE firmware execution across all ring
    /// slots has completed.
    public func waitUntilIdle() {
        for slot in slots { slot.drain() }
    }

    /// Submits one GPU producer -> ANE firmware execute -> GPU consumer frame on the next ring slot
    /// using the pipeline's dedicated dual `MTLCommandQueue`s (`producerQueue` & `consumerQueue`).
    /// If `queue` is passed by legacy callers, `producerQueue` and `consumerQueue` are still used to
    /// guarantee dual-queue overlap without FIFO head-of-line blocking.
    @discardableResult
    public func submitFrame(
        queue: (any MTLCommandQueue)? = nil,
        encodeProducer: (any MTLComputeCommandEncoder, SharedIOSurfaceBuffer) -> Void,
        encodeConsumer: (any MTLComputeCommandEncoder, SharedIOSurfaceBuffer) -> Void
    ) throws(SiliconError) -> any MTLCommandBuffer {
        _ = queue
        return try submitFrame(
            producerQueue: producerQueue,
            consumerQueue: consumerQueue,
            encodeProducer: encodeProducer,
            encodeConsumer: encodeConsumer)
    }

    /// Submits one frame across explicit separate producer and consumer `MTLCommandQueue`s, guarded
    /// by the inverted-polarity `abortFlag` buffer and bounded fail-open watchdog.
    @discardableResult
    public func submitFrame(
        producerQueue prodQ: any MTLCommandQueue,
        consumerQueue consQ: any MTLCommandQueue,
        encodeProducer: (any MTLComputeCommandEncoder, SharedIOSurfaceBuffer) -> Void,
        encodeConsumer: (any MTLComputeCommandEncoder, SharedIOSurfaceBuffer) -> Void
    ) throws(SiliconError) -> any MTLCommandBuffer {
        guard !isRetired else {
            throw .executionFailed("MetalANEPipeline retired by watchdog")
        }
        let idx = cursor.wrappingAdd(1, ordering: .relaxed).oldValue % depth
        let slot = slots[idx]
        let flagPtr = unsafe abortFlagsBuffer.contents().assumingMemoryBound(to: UInt32.self)

        return try slot.submitGate.withLock { s throws(SiliconError) in
            slot.drainLocked(&s)
            guard !isRetired else {
                throw .executionFailed("MetalANEPipeline retired by watchdog")
            }
            s.ticket &+= 1
            let nextTicket = s.ticket
            // Fail-closed default: slot stays `flagAborted` until ANE enqueue + completion succeed.
            unsafe flagPtr[slot.index] = Self.flagAborted

            guard let cbIn = prodQ.makeCommandBuffer(),
                let encIn = cbIn.makeComputeCommandEncoder()
            else {
                throw .executionFailed("failed to allocate producer Metal command buffer")
            }
            encodeProducer(encIn, slot.input)
            encIn.endEncoding()
            cbIn.encodeSignalEvent(slot.bridge.gpuToANEEvent, value: nextTicket)
            cbIn.commit()

            do {
                try slot.shader.enqueueAsync(
                    events: slot.bridge, waitValue: nextTicket, signalValue: nextTicket)
            } catch let error as SiliconError {
                retireAllSlots()
                throw error
            } catch {
                retireAllSlots()
                throw .executionFailed("\(error)")
            }

            // Arm bounded fail-open watchdog so an ANE stall never triggers a 5 s GPU reset.
            let rawMs = deadlineSeconds * 1_000.0
            let deadlineMs: UInt64 =
                rawMs.isFinite && rawMs >= 0.0
                ? UInt64(Swift.min(rawMs, Double(UInt64(60_000))))
                : 0
            watchdogQueue.async { [weak self] in
                guard let self else { return }
                let completed = slot.bridge.waitForCompletion(timeoutMilliseconds: deadlineMs)
                if completed, !self.isRetired {
                    let p = unsafe self.abortFlagsBuffer.contents().assumingMemoryBound(to: UInt32.self)
                    unsafe p[slot.index] = Self.flagValid
                } else if !completed {
                    self.retireAllSlots()
                }
            }

            guard let cbOut = consQ.makeCommandBuffer() else {
                _ = slot.bridge.waitForCompletion(timeoutMilliseconds: 10_000)
                throw .executionFailed("failed to allocate consumer Metal command buffer")
            }
            cbOut.encodeWaitForEvent(slot.bridge.aneToGPUEvent, value: nextTicket)
            guard let encOut = cbOut.makeComputeCommandEncoder() else {
                _ = slot.bridge.waitForCompletion(timeoutMilliseconds: 10_000)
                throw .executionFailed("failed to allocate consumer Metal compute encoder")
            }
            encodeConsumer(encOut, slot.output)
            encOut.endEncoding()
            cbOut.commit()

            s.lastConsumer = cbOut
            s.hasInFlightANE = true
            return cbOut
        }
    }
}
