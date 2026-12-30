import AemiKernel
import BasaltCore
import Darwin
import Foundation
import Metal

/// Reference-type execution gate serialising regions that share `MetalScratchBox`'s activation pool.
final class MetalExecutionGate: Sendable {
    private let lock = Lock(())

    func withLock<R>(_ body: () throws -> R) rethrows -> R {
        try lock.withLock { _ in try body() }
    }
}

/// Reference-type holder for a single lazily-allocated device-private FP16 weight scratch buffer shared across
/// all MPS prefill projections on one `MetalContext`, plus a shared pool of activation scratch buffers reused
/// across sequentially compiled prefill widths (e.g. `w = 8, 32, 128, 512`) so intermediate activations are
/// allocated once at the largest width rather than once per width.
final class MetalScratchBox: Sendable {
    private struct PoolState {
        var mpsWeightScratch: MetalBufferBox?
        var activationPool: [MetalBufferBox] = []
    }

    private let state = Lock(PoolState())

    func acquire(device: any MTLDevice, byteCount: Int) -> MetalBufferBox? {
        state.withLock { pool in
            if let existing = pool.mpsWeightScratch, existing.buffer.length >= byteCount {
                return existing
            }
            guard let buf = device.makeBuffer(length: byteCount, options: .storageModePrivate) else {
                return nil
            }
            let box = MetalBufferBox(buf)
            pool.mpsWeightScratch = box
            return box
        }
    }

    /// Acquires a shared activation buffer of at least `byteCount` bytes not already in `claimed` (object ids)
    /// for the current region, growing the shared pool only when no existing buffer fits.
    func acquireActivation(
        device: any MTLDevice, byteCount: Int, excluding claimed: inout Set<ObjectIdentifier>
    ) -> MetalBufferBox? {
        state.withLock { pool in
            var bestIdx: Int?
            for (idx, box) in pool.activationPool.enumerated() {
                let id = ObjectIdentifier(box.buffer as AnyObject)
                guard !claimed.contains(id), box.buffer.length >= byteCount else { continue }
                if let cur = bestIdx {
                    if box.buffer.length < pool.activationPool[cur].buffer.length {
                        bestIdx = idx
                    }
                } else {
                    bestIdx = idx
                }
            }
            if let bestIdx {
                let box = pool.activationPool[bestIdx]
                claimed.insert(ObjectIdentifier(box.buffer as AnyObject))
                return box
            }
            guard let buf = device.makeBuffer(length: byteCount, options: .storageModeShared) else {
                return nil
            }
            let box = MetalBufferBox(buf)
            pool.activationPool.append(box)
            claimed.insert(ObjectIdentifier(buf as AnyObject))
            return box
        }
    }
}

/// Sendable because the SDK annotates MTLDevice/MTLCommandQueue/MTLLibrary/MTLComputePipelineState as such; MTLBuffer is not, so buffers held between calls live only in WeightBufferCache behind a lock.
struct MetalContext: Sendable {
    let device: any MTLDevice
    let queue: any MTLCommandQueue

    /// Detected Apple Silicon Metal tier (`metal30` / `metal31BFloat` / `metal40NAX`).
    let hardwareTier: MetalHardwareTier

    /// Kept after make() so a kernel's declared arguments stay checkable against what dispatch actually binds — an unbound declared argument fails Metal's validation layer.
    let library: any MTLLibrary

    /// Weight tensors already wrapped for the GPU.
    let weightBuffers: WeightBufferCache

    /// Device-wide execution gate shared across regions that reuse pooled activation scratch buffers.
    let sharedExecutionLock = MetalExecutionGate()

    /// Single lazily-allocated device-private FP16 weight scratch buffer and cross-region activation pool.
    let mpsWeightScratch = MetalScratchBox()

    private let pipelines: [MetalKernel: any MTLComputePipelineState]

    let flashPipelines: FlashPipelineCache

    let workingSetBytes: Int

    let allocationBytes: Int

    static func make() -> Outcome {
        guard let device = MTLCreateSystemDefaultDevice() else {
            return .failure(
                "MTLCreateSystemDefaultDevice returned nil: this host has no Metal device")
        }
        guard let queue = device.makeCommandQueue() else {
            return .failure("\(device.name) refused makeCommandQueue()")
        }
        let library: any MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle.module)
        } catch {
            return .failure(
                "no default.metallib in \(Bundle.module.bundlePath): "
                    + "\(error.localizedDescription)")
        }
        let hardwareTier = MetalHardwareTier.detect(for: device)
        let flashPipelines = FlashPipelineCache(library: library, device: device)
        var pipelines: [MetalKernel: any MTLComputePipelineState] = [:]
        pipelines.reserveCapacity(MetalKernel.allCases.count)
        for kernel in MetalKernel.allCases {
            if kernel.isOptionalMetal4NAX {
                if hardwareTier.supportsMetal4TensorOps,
                    let function = library.makeFunction(name: kernel.rawValue),
                    let pso = try? device.makeComputePipelineState(function: function),
                    pso.maxTotalThreadsPerThreadgroup >= kernel.threadsPerThreadgroup
                {
                    pipelines[kernel] = pso
                }
                continue
            }
            guard let function = library.makeFunction(name: kernel.rawValue) else {
                return .failure("default.metallib has no kernel named \(kernel.rawValue)")
            }
            // A kernel with a function constant is refused a pipeline until the constant has a value, so the eager entry here is built at head dimension 0 ("unspecialised").
            guard !kernel.specialisesOnHeadDimension else {
                guard let generic = flashPipelines.pipeline(kernel, headDimension: 0) else {
                    return .failure("pipeline for \(kernel.rawValue) failed to specialise")
                }
                pipelines[kernel] = generic
                continue
            }
            do {
                pipelines[kernel] = try device.makeComputePipelineState(function: function)
            } catch {
                return .failure(
                    "pipeline for \(kernel.rawValue) failed: \(error.localizedDescription)")
            }
        }
        // A kernel whose register pressure forces the driver below one simdgroup's width would silently produce wrong reductions rather than fail, so the floor is checked here.
        for (kernel, pipeline) in pipelines
        where pipeline.maxTotalThreadsPerThreadgroup < kernel.threadsPerThreadgroup {
            return .failure(
                "\(kernel.rawValue) admits only \(pipeline.maxTotalThreadsPerThreadgroup) "
                    + "threads per threadgroup, below the \(kernel.threadsPerThreadgroup) "
                    + "its dispatch geometry requires")
        }
        let workingSet = Int(device.recommendedMaxWorkingSetSize)
        return .success(
            MetalContext(
                device: device, queue: queue, hardwareTier: hardwareTier, library: library,
                // 85% of recommendedMaxWorkingSetSize (already ~2/3 of physical RAM): allows 5.4-8.5 GiB models
                // (9B Q4/Q5, 3B BF16) to stay wired zero-copy on 16 GiB Macs without LRU thrashing, while leaving
                // 15% of the GPU working set for activations/KV and 1/3 of physical RAM for macOS.
                weightBuffers: WeightBufferCache(budgetBytes: (workingSet * 85) / 100),
                pipelines: pipelines,
                flashPipelines: flashPipelines,
                workingSetBytes: workingSet,
                allocationBytes: device.maxBufferLength))
    }

    enum Outcome: Sendable {
        case success(MetalContext)
        case failure(String)
    }

    func pipeline(_ kernel: MetalKernel) -> any MTLComputePipelineState {
        guard let pipeline = pipelines[kernel] else {
            return pipelines.values.first ?? unreachablePipeline()
        }
        return pipeline
    }

    private func unreachablePipeline() -> any MTLComputePipelineState {
        preconditionFailure("MetalContext built with no pipelines")
    }
}

extension MetalContext {
    static let pageSize = Int(getpagesize())

    /// makeBuffer(bytesNoCopy:) demands a page-aligned pointer and a page-rounded length, so the base is rounded down to its page and the remainder handed to body as an offset.
    func withDeviceBuffer<R>(
        _ data: Data, _ body: (any MTLBuffer, Int) throws -> R
    ) rethrows -> R? {
        // The buffer deliberately outlives this borrow; WeightBufferCache retains data so the pages stay mapped and the address stays valid, which bytesNoCopy requires.
        let region: (base: UInt, offset: Int, length: Int)? = unsafe data.withUnsafeBytes {
            raw in
            guard let base = raw.baseAddress, raw.count >= Self.pageSize else { return nil }
            let address = UInt(bitPattern: base)
            let pageStart = address & ~UInt(Self.pageSize - 1)
            let offset = Int(address - pageStart)
            let length = (offset + raw.count + Self.pageSize - 1) & ~(Self.pageSize - 1)
            return (pageStart, offset, length)
        }
        guard let region else {
            guard let buffer = copiedBuffer(data) else { return nil }
            return try body(buffer, 0)
        }
        let wrapped = weightBuffers.buffer(
            base: region.base, length: region.length, backing: data
        ) {
            guard let start = unsafe UnsafeMutableRawPointer(bitPattern: region.base),
                let buffer = unsafe device.makeBuffer(
                    bytesNoCopy: start, length: region.length,
                    options: .storageModeShared, deallocator: nil)
            else { return nil }
            return WeightBufferCache.Wrapped(buffer: buffer)
        }
        guard let wrapped else { return nil }
        return try body(wrapped.buffer, region.offset)
    }

    /// Copies (activations only) to guarantee 16-byte alignment, which the dense kernels rely on for float4/half4 loads.
    func copiedBuffer(_ data: Data) -> (any MTLBuffer)? {
        unsafe data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, raw.count > 0 else { return nil }
            return unsafe device.makeBuffer(
                bytes: base, length: raw.count, options: .storageModeShared)
        }
    }

    func sharedMPSWeightScratch(byteCount: Int) -> MetalBufferBox? {
        mpsWeightScratch.acquire(device: device, byteCount: byteCount)
    }

    func sharedActivationBuffer(
        byteCount: Int, excluding claimed: inout Set<ObjectIdentifier>
    ) -> MetalBufferBox? {
        mpsWeightScratch.acquireActivation(device: device, byteCount: byteCount, excluding: &claimed)
    }

    func emptyBuffer(byteCount: Int) -> (any MTLBuffer)? {
        device.makeBuffer(length: byteCount, options: .storageModeShared)
    }
}

extension MetalContext {
    /// Synchronous (waits for completion) because the zero-copy borrow set up by withDeviceBuffer is only valid for the duration of this call.
    func dispatch(
        _ kernel: MetalKernel, threadgroups: Int,
        _ bind: (any MTLComputeCommandEncoder) -> Void
    ) -> EngineError? {
        guard threadgroups > 0 else { return nil }
        guard let commands = queue.makeCommandBuffer(),
            let encoder = commands.makeComputeCommandEncoder()
        else {
            return .unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue,
                operation: "\(kernel.rawValue): the queue refused a command encoder")
        }
        encoder.setComputePipelineState(pipeline(kernel))
        bind(encoder)
        encoder.dispatchThreadgroups(
            MTLSize(width: threadgroups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: kernel.threadsPerThreadgroup, height: 1, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error {
            return .unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue,
                operation: "\(kernel.rawValue) failed: \(error.localizedDescription)")
        }
        return nil
    }

    func dispatch(
        _ kernel: MetalKernel, tilesWide: Int, tilesHigh: Int,
        _ bind: (any MTLComputeCommandEncoder) -> Void
    ) -> EngineError? {
        guard tilesWide > 0, tilesHigh > 0 else { return nil }
        guard let commands = queue.makeCommandBuffer(),
            let encoder = commands.makeComputeCommandEncoder()
        else {
            return .unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue,
                operation: "\(kernel.rawValue): the queue refused a command encoder")
        }
        encoder.setComputePipelineState(pipeline(kernel))
        bind(encoder)
        encoder.dispatchThreadgroups(
            MTLSize(width: tilesWide, height: tilesHigh, depth: 1),
            threadsPerThreadgroup: MTLSize(
                width: kernel.threadsPerThreadgroup, height: 1, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        if let error = commands.error {
            return .unsupportedOperation(
                backend: MetalBackend.backendIdentifier.rawValue,
                operation: "\(kernel.rawValue) failed: \(error.localizedDescription)")
        }
        return nil
    }
}
