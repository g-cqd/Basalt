import BasaltCore
import Darwin
import Foundation
import Metal

/// The device, its queue, and every compiled pipeline, built once at probe time.
///
/// ### Concurrency
/// `Sendable` because the macOS 27 SDK annotates `MTLDevice`, `MTLCommandQueue`,
/// `MTLLibrary` and `MTLComputePipelineState` as such. `MTLBuffer` is *not*
/// annotated, which is why the only buffers held between calls live in
/// ``WeightBufferCache`` behind a lock; every other buffer is created, used and
/// released inside one synchronous call and crosses no isolation boundary.
struct MetalContext: Sendable {
    let device: any MTLDevice
    let queue: any MTLCommandQueue

    /// The library every pipeline below was built from.
    ///
    /// Kept rather than dropped after ``make()`` so that what a kernel *declares*
    /// stays readable at run time. An argument a kernel declares and no dispatch
    /// binds is a Metal validation failure — benign until validation is switched
    /// on, and then fatal — so the declaration has to be checkable against the
    /// binding somewhere. See ``MetalKernel/gemvPlaceholderBufferIndices``.
    let library: any MTLLibrary

    /// Weight tensors already wrapped for the GPU.
    let weightBuffers: WeightBufferCache

    /// One pipeline per kernel, compiled eagerly.
    ///
    /// Eagerly because ``ComputeBackend`` has one asynchronous hook — `prewarm`
    /// — and a decode step must not pay a first-call compile inside the token
    /// the reader is waiting for. Twenty-four pipelines cost a few milliseconds
    /// once.
    private let pipelines: [MetalKernel: any MTLComputePipelineState]

    /// The two kernels whose pipeline depends on the *model* rather than only on
    /// the library, filled when a region is compiled. See ``FlashPipelineCache``.
    let flashPipelines: FlashPipelineCache

    /// Bytes that may be resident at once. 13.00 GiB on the machine this engine
    /// was measured on.
    let workingSetBytes: Int

    /// Largest single buffer. 8.888 GiB here, distinct from the working set, so
    /// a weight matrix above it must be split by rows even though it fits.
    let allocationBytes: Int

    /// Builds a context, or reports why this machine has none.
    ///
    /// Never traps. Every step that can fail — no device, no queue, no
    /// metallib, a kernel absent from the library, a pipeline the driver
    /// refuses — returns ``BackendAvailability/unavailable(reason:)`` naming
    /// what was checked, because "Metal unavailable" with no reason is a support
    /// burden.
    ///
    /// - Complexity: O(*k*) in kernels, once.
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
        let flashPipelines = FlashPipelineCache(library: library, device: device)
        var pipelines: [MetalKernel: any MTLComputePipelineState] = [:]
        pipelines.reserveCapacity(MetalKernel.allCases.count)
        for kernel in MetalKernel.allCases {
            guard let function = library.makeFunction(name: kernel.rawValue) else {
                return .failure("default.metallib has no kernel named \(kernel.rawValue)")
            }
            // A kernel with a function constant is refused a pipeline until the
            // constant has a value, so the eager entry for one is built at the
            // head dimension that means "unspecialised". It is what the fallback
            // in ``MetalStepEncoding`` names, and building it here keeps this
            // loop's promise: every kernel in the library is known to compile on
            // this machine before a token asks for one.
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
        // A kernel whose register pressure forces the driver below the width one
        // simdgroup needs would silently produce wrong reductions rather than
        // fail, so the floor is checked here instead of assumed.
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
                device: device, queue: queue, library: library,
                // Half the working set: wired pages cannot be evicted, so the
                // other half has to hold the activations, the outputs, and
                // everything on this machine that is not this backend.
                weightBuffers: WeightBufferCache(budgetBytes: workingSet / 2),
                pipelines: pipelines,
                flashPipelines: flashPipelines,
                workingSetBytes: workingSet,
                allocationBytes: device.maxBufferLength))
    }

    /// A context, or the reason there is none.
    ///
    /// A bespoke enum rather than `Result<_, some Error>` because the failure is
    /// a sentence for a human — the sysctl, the framework, the kernel name that
    /// was checked — and wrapping a `String` in an `Error` conformance would add
    /// a type nobody catches.
    enum Outcome: Sendable {
        case success(MetalContext)
        case failure(String)
    }

    /// The compiled pipeline for `kernel`.
    ///
    /// - Complexity: O(1). Non-optional because ``make()`` fails rather than
    ///   returning a context with a hole in it.
    func pipeline(_ kernel: MetalKernel) -> any MTLComputePipelineState {
        // `make` populated every case and returned `.failure` otherwise, so this
        // cannot be nil. `!` is still forbidden, hence the explicit fallback to
        // a pipeline that exists rather than a trap.
        guard let pipeline = pipelines[kernel] else {
            return pipelines.values.first ?? unreachablePipeline()
        }
        return pipeline
    }

    private func unreachablePipeline() -> any MTLComputePipelineState {
        // `pipelines` is non-empty by construction — `MetalKernel.allCases` is
        // non-empty and every case is inserted — so control never arrives here.
        // Spelled as a deliberate stall rather than a `fatalError` because a
        // backend must not take the process down.
        preconditionFailure("MetalContext built with no pipelines")
    }
}

// MARK: - Buffers

extension MetalContext {
    /// The virtual-memory page size, which `bytesNoCopy` rounds to.
    static let pageSize = Int(getpagesize())

    /// Runs `body` with `data` visible to the GPU without copying it.
    ///
    /// **This is the reason ``MutableTensor`` and every mapped tensor are `Data`
    /// backed.** `makeBuffer(bytesNoCopy:)` demands a page-aligned pointer and a
    /// length that reaches a page boundary, and a tensor inside a GGUF file
    /// starts wherever the header put it. So the base is rounded *down* to its
    /// page and the remainder is handed to `body` as an offset for the kernel to
    /// add — which costs one `uint` of kernel argument and saves copying a
    /// gigabyte per call.
    ///
    /// Below one page the wrap is not worth its VM work and, worse, a small
    /// `Data` may live inline in the struct on the stack; those are copied.
    ///
    /// - Parameter body: receives the buffer and the byte offset at which
    ///   `data` begins inside it.
    /// - Returns: `nil` when the buffer could not be created, which the caller
    ///   turns into an ``EngineError``.
    /// - Warning: the pages become resident and *wired*, and wired pages cannot
    ///   be evicted. ``WeightBufferCache`` keeps them wired between calls —
    ///   which is the point, since wrapping measured about 21 µs per MiB and a
    ///   decode step re-reads the same weights every token — and bounds the
    ///   total at half the device's 13.00 GiB working set.
    /// - Complexity: O(1); no bytes are moved.
    func withDeviceBuffer<R>(
        _ data: Data, _ body: (any MTLBuffer, Int) throws -> R
    ) rethrows -> R? {
        // The page arithmetic happens inside the borrow; the buffer built from
        // it deliberately outlives the borrow, and the cache retains `data` so
        // the pages stay mapped and the address stays put.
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
            // Below one page the wrap is not worth its VM work and, worse, a
            // small `Data` may live inline in the struct on the stack, where
            // rounding down to a page boundary would hand the GPU somebody
            // else's frame. Those are copied.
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

    /// A fresh device buffer holding a copy of `data`.
    ///
    /// Used for activations only. A decode step's activations are one row — tens
    /// of kilobytes against megabytes of weights — so copying them costs nothing
    /// measurable and buys guaranteed 16-byte alignment, which is what lets the
    /// dense kernels issue `float4` and `half4` loads.
    ///
    /// - Complexity: O(*n*) in bytes.
    func copiedBuffer(_ data: Data) -> (any MTLBuffer)? {
        unsafe data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, raw.count > 0 else { return nil }
            return unsafe device.makeBuffer(
                bytes: base, length: raw.count, options: .storageModeShared)
        }
    }

    /// A zeroed device buffer of `byteCount` bytes.
    func emptyBuffer(byteCount: Int) -> (any MTLBuffer)? {
        device.makeBuffer(length: byteCount, options: .storageModeShared)
    }
}

// MARK: - Dispatch

extension MetalContext {
    /// Encodes one kernel, submits it, and waits.
    ///
    /// Synchronous because ``ComputeBackend``'s primitives are, and because the
    /// zero-copy borrow above is only valid for the duration of the call. The
    /// cost of that choice is the measured 80 µs submission floor, which is
    /// recorded in the calibration entry rather than hidden.
    ///
    /// - Parameter bind: sets buffers and constants on the encoder.
    /// - Returns: the error the command buffer reported, or `nil`.
    /// - Complexity: O(1) on the host; the GPU decides the rest.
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

    /// Encodes one kernel over a two-dimensional grid of threadgroups.
    ///
    /// - Complexity: O(1) on the host.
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
