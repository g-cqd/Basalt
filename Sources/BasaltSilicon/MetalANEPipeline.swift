import AemiKernel
public import Metal
import Synchronization

/// N-buffered (default double-buffered) hardware-synchronized Metal <-> ANE async coprocessor
/// pipeline built on `ANEShader`, `SharedIOSurfaceBuffer`, and `MetalANEEventBridge`.
///
/// Thread-safety & kernel-lifetime invariants:
/// - Every ring slot owns a dedicated `ANEShader`, zero-copy `SharedIOSurfaceBuffer` pair, and
///   `MetalANEEventBridge`.
/// - Reusing a ring slot drains both the previous Metal consumer command buffer and the ANE
///   firmware completion callback before re-writing its shared `IOSurface`.
/// - `waitUntilIdle()` and `deinit` drain every ring slot before releasing Metal buffers or
///   unmapping ANE `IOSurface`s, preventing IOGPU/ANE use-after-free teardown races.
public final class MetalANEPipeline: Sendable {
    /// SAFETY: all mutable slot state is guarded by `submitGate` `Mutex`, and slot teardown drains in-flight work before deallocation.
    private final class Slot: @unchecked Sendable {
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
            shader: ANEShader, input: SharedIOSurfaceBuffer, output: SharedIOSurfaceBuffer,
            bridge: MetalANEEventBridge
        ) {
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
                _ = bridge.waitForCompletion(timeoutMilliseconds: 10_000)
            }
            _ = shader.waitUntilIdle(timeoutMilliseconds: 10_000)
        }
    }

    public let depth: Int
    private let slots: [Slot]
    private let cursor = Atomic<Int>(0)

    /// Allocates `depth` independent resident ANE shader instances + shared IOSurface/event slots.
    public init(
        device: any MTLDevice,
        depth: Int = 2,
        makeShader: () throws -> ANEShader
    ) throws {
        guard depth >= 1 else {
            throw SiliconError.invalidShape("MetalANEPipeline depth must be >= 1")
        }
        var built: [Slot] = []
        built.reserveCapacity(depth)
        for _ in 0 ..< depth {
            let shader = try makeShader()
            let input = try shader.sharedInputBuffer(at: 0, device: device)
            let output = try shader.sharedOutputBuffer(at: 0, device: device)
            let bridge = try MetalANEEventBridge(device: device)
            built.append(Slot(shader: shader, input: input, output: output, bridge: bridge))
        }
        self.depth = depth
        self.slots = built
    }

    deinit {
        waitUntilIdle()
    }

    /// Blocks until every in-flight Metal command buffer and ANE firmware execution across all ring
    /// slots has completed.
    public func waitUntilIdle() {
        for slot in slots { slot.drain() }
    }

    /// Submits one GPU producer -> ANE firmware execute -> GPU consumer frame on the next ring slot.
    /// Returns the consumer `MTLCommandBuffer` (already committed, waiting on `aneToGPUEvent`).
    @discardableResult
    public func submitFrame(
        queue: any MTLCommandQueue,
        encodeProducer: (any MTLComputeCommandEncoder, SharedIOSurfaceBuffer) -> Void,
        encodeConsumer: (any MTLComputeCommandEncoder, SharedIOSurfaceBuffer) -> Void
    ) throws(SiliconError) -> any MTLCommandBuffer {
        let idx = cursor.wrappingAdd(1, ordering: .relaxed).oldValue % depth
        let slot = slots[idx]

        // Hold this slot's mutex across drain + encode + ANE enqueue + record so two threads
        // mapping to the same ring slot can never race on its IOSurfaces or MTLSharedEvent, while
        // different ring slots still overlap in Metal/ANE hardware firmware.
        return try slot.submitGate.withLock { s throws(SiliconError) in
            slot.drainLocked(&s)
            s.ticket &+= 1
            let nextTicket = s.ticket

            guard let cbIn = queue.makeCommandBuffer(),
                let encIn = cbIn.makeComputeCommandEncoder()
            else {
                throw .executionFailed("failed to allocate producer Metal command buffer")
            }
            encodeProducer(encIn, slot.input)
            encIn.endEncoding()
            cbIn.encodeSignalEvent(slot.bridge.gpuToANEEvent, value: nextTicket)
            cbIn.commit()

            try slot.shader.enqueueAsync(
                events: slot.bridge, waitValue: nextTicket, signalValue: nextTicket)

            guard let cbOut = queue.makeCommandBuffer() else {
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
