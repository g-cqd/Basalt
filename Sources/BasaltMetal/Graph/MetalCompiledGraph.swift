import AemiKernel
public import BasaltCore
import Foundation
import Metal

#if canImport(MetalPerformanceShaders)
    import MetalPerformanceShaders
#endif

/// Encoded onto one concurrent `MTLComputeCommandEncoder` rather than one per step: the default dispatch type serialises with an implicit barrier between every dispatch, so barriers are reinserted only per ``MetalGraphProgram/groups`` entry.
/// `Sendable` via a `Mutex` held across the whole submission: the region's intermediate buffers and key/value cache appends are shared, so concurrent executions would race.
public final class MetalCompiledGraph: CompiledGraph {
    public let backend: BackendIdentifier
    public let coveredNodes: Range<Int>

    public let dispatchOverheadSeconds: Double

    public var residentByteCount: Int { program.residentByteCount }

    public var activationByteCount: Int { program.activationByteCount }

    public var stepCount: Int { program.steps.count }

    public var barrierCount: Int { Swift.max(program.groups.count - 1, 0) }

    let program: MetalGraphProgram
    let context: MetalContext

    let submissions = Lock(Accounting())

    let chained = Lock<MetalDecodeChain?>(nil)

    /// The cache is held `weak`: an unretained command buffer does not retain the resources it binds, so a buffer stashed against a since-deallocated cache would otherwise hold dangling references.
    /// SAFETY: `MTLCommandBuffer` lacks a `Sendable` annotation, but `PendingChain` is only encoded, stashed, taken, and committed under `pendingChain`/`submissions` locks.
    struct PendingChain: @unchecked Sendable {
        let commands: any MTLCommandBuffer
        let steps: Int
        /// `nil` here is ambiguous between "no device cache" and "cache since deallocated"; `cacheless` disambiguates.
        weak var cache: MetalKeyValueCache?
        let cacheless: Bool
    }

    /// Guarded by its own lock rather than folded into ``submissions``: ``prepareChain(steps:residualInput:embedding:embeddingScale:)`` must discard this while holding ``chained`` instead of the accounting lock.
    let pendingChain = Lock<PendingChain?>(nil)

    struct Accounting {
        var count = 0
        var gpuSeconds = 0.0
        var wallSeconds = 0.0
        var encodeSeconds = 0.0
    }

    public var submissionCount: Int { submissions.withLock(\.count) }

    public var averageDeviceSeconds: Double {
        submissions.withLock { $0.count > 0 ? $0.gpuSeconds / Double($0.count) : 0 }
    }

    /// Mean wall time per submission — encode, execution and the round trip.
    public var averageSubmissionSeconds: Double {
        submissions.withLock { $0.count > 0 ? $0.wallSeconds / Double($0.count) : 0 }
    }

    public var averageEncodeSeconds: Double {
        submissions.withLock { $0.count > 0 ? $0.encodeSeconds / Double($0.count) : 0 }
    }

    init(
        program: MetalGraphProgram, context: MetalContext, coveredNodes: Range<Int>,
        dispatchOverheadSeconds: Double
    ) {
        self.program = program
        self.context = context
        self.backend = MetalBackend.backendIdentifier
        self.coveredNodes = coveredNodes
        self.dispatchOverheadSeconds = dispatchOverheadSeconds
        // No residency set. Every buffer a step uses is bound with `setBuffer`, which makes it resident for that
        // submission; a set added to the queue is wired for every command buffer instead. Each compiled region (the
        // decode graph and one prefill region per chunk width) held one over the same mapped weights, so the driver
        // counted a 5.8 GB model once per region: Ornith-9B asked to wire 35-40 GB against a 12.7 GB limit, the driver
        // refused ~330 times a minute, and a scoring request stalled with the GPU idle. Without the sets: no refusals,
        // identical logits, decode speed within the run-to-run noise (2026-12-08, diary 2026-12-08-01).
    }

    public func accepts(_ cache: any KeyValueCache) -> Bool {
        guard let requirement = program.cacheRequirement else { return true }
        guard let device = cache as? MetalKeyValueCache else { return false }
        if let recurrent = requirement.recurrent {
            guard let shape = device.shape.recurrent, device.recurrentPlanes != nil,
                shape.geometry == recurrent.geometry, shape.layerCount >= recurrent.layerCount
            else { return false }
        }
        // A region of linear-attention blocks alone attends over nothing, and asks nothing of the keys and values.
        guard requirement.layerCount > 0 else { return true }
        let disallowsKIVI = program.steps.contains {
            switch $0.kernel {
                case .attentionFlash, .attentionFusedDecode, .attentionFusedDecodeSplit: true
                default: false
            }
        }
        if disallowsKIVI, device.kiviOffsets != nil || device.tqOffsets != nil { return false }
        let requiresTQ = program.steps.contains {
            if case .attentionFlashTQ = $0.kernel { return true }
            return false
        }
        if requiresTQ, device.tqOffsets == nil { return false }
        let requiresKIVI = program.steps.contains {
            if case .attentionFlashKIVI = $0.kernel { return true }
            return false
        }
        if requiresKIVI, device.kiviOffsets == nil { return false }
        let headMatch =
            requirement.allowsMixedHeadDimension
            ? device.shape.headDimension >= requirement.headDimension
            : device.shape.headDimension == requirement.headDimension
        return device.shape.layerCount >= requirement.layerCount
            && device.shape.keyValueHeadCount == requirement.keyValueHeadCount
            && headMatch
    }

    public func execute(
        inputs: [String: TensorView], outputs: inout [String: MutableTensor],
        cache: (any KeyValueCache)?
    ) throws(EngineError) {
        var resident: MetalKeyValueCache?
        if program.cacheRequirement != nil {
            guard let device = cache as? MetalKeyValueCache, accepts(device) else {
                throw refusal(
                    "this region attends over a device-resident cache and was handed "
                        + "\(cache.map { "\(type(of: $0))" } ?? "none")")
            }
            resident = device
        }

        var targets: [MutableTensor] = []
        targets.reserveCapacity(program.outputs.count)
        for output in program.outputs {
            guard let tensor = outputs.removeValue(forKey: output.name) else {
                throw refusal("no storage supplied for output \(output.name)")
            }
            guard tensor.bytes.count == output.byteCount else {
                throw EngineError.shapeMismatch(
                    expected: [output.byteCount], actual: [tensor.bytes.count])
            }
            targets.append(tensor)
        }

        let runSubmission: () -> EngineError? = {
            self.submissions.withLock { accounting -> EngineError? in
                accounting.count += 1
                let started = ContinuousClock.now
                do throws(EngineError) {
                    try self.stage(inputs)
                    let plans = try self.plan(over: resident)
                    var baseline: RecurrentCheckpoint.Saved?
                    if self.program.savesCheckpoint, let resident {
                        _ = try resident.checkpointBuffers()
                        baseline = resident.checkpointBaseline()
                    }
                    if self.program.cacheRequirement?.recurrent != nil {
                        try resident?.claimRecurrentStateForDevice()
                    }
                    let cost = try self.submit(plans: plans, cache: resident)
                    accounting.gpuSeconds += cost.device
                    accounting.encodeSeconds += cost.encode
                    let elapsed = ContinuousClock.now - started
                    accounting.wallSeconds +=
                        Double(elapsed.components.seconds)
                        + Double(elapsed.components.attoseconds) * 1e-18
                    for index in targets.indices {
                        self.read(self.program.outputs[index].buffer, into: &targets[index])
                    }
                    if let resident {
                        for block in self.program.attentionLayers {
                            resident.commit(layer: block.layer, tokenCount: block.tokenCount)
                        }
                        if let recurrent = self.program.cacheRequirement?.recurrent {
                            resident.advanceRecurrentState(by: recurrent.tokenCount)
                        }
                        if let baseline {
                            resident.noteCheckpointAfterFirstToken(
                                from: baseline, layers: Set(self.program.attentionLayers.map(\.layer)))
                        }
                    }
                    return nil
                } catch {
                    return error
                }
            }
        }
        let failure =
            program.sharesActivationPool
            ? context.sharedExecutionLock.withLock { runSubmission() }
            : runSubmission()
        // Tensors go back into the dictionary before a failure is reported, so a retrying caller isn't handed a dictionary with holes in it.
        for (index, output) in program.outputs.enumerated() {
            outputs[output.name] = targets[index]
        }
        if let failure { throw failure }
    }

    private func submit(
        plans: [MetalKeyValueCache.AppendPlan?], cache: MetalKeyValueCache?
    ) throws(EngineError) -> (device: Double, encode: Double) {
        let encodeStart = ContinuousClock.now
        // Must run before commit: the constant table is a single bound buffer the whole region reads, so a write after commit would race the GPU's read.
        patch(
            plans: plans, capacity: UInt32(cache?.shape.capacity ?? 0),
            layerCount: UInt32(cache?.shape.layerCount ?? 0),
            headStride: UInt32(cache?.shape.headDimension ?? 0))
        // Unretained is safe only because this function blocks until the GPU is done and everything it names (buffers owned by `program`, cache planes owned by the caller) outlives the call by construction.
        guard let commands = context.queue.makeCommandBufferWithUnretainedReferences() else {
            throw refusal("the queue refused a command buffer")
        }
        let residency = Residency(cache)
        var encoder: (any MTLComputeCommandEncoder)?
        for (position, group) in program.groups.enumerated() {
            for index in group {
                #if canImport(MetalPerformanceShaders)
                    if let mps = program.encodings[index].mpsDispatch {
                        encoder?.endEncoding()
                        encoder = nil
                        mps.kernel.encode(
                            commandBuffer: commands, leftMatrix: mps.left, rightMatrix: mps.right,
                            resultMatrix: mps.result)
                        continue
                    }
                #endif
                if encoder == nil {
                    guard let fresh = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
                    else {
                        throw refusal("the queue refused a command encoder")
                    }
                    encoder = fresh
                }
                if let active = encoder {
                    encode(index, on: active, residency: residency)
                }
            }
            if position + 1 < program.groups.count, let active = encoder {
                // If the next group starts with an MPS step, MPS will end and recreate the encoder (implicit barrier).
                let nextIsMPS: Bool
                #if canImport(MetalPerformanceShaders)
                    nextIsMPS =
                        program.groups[position + 1].first
                        .map {
                            program.encodings[$0].mpsDispatch != nil
                        } ?? false
                #else
                    nextIsMPS = false
                #endif
                if !nextIsMPS {
                    active.memoryBarrier(scope: .buffers)
                }
            }
        }
        encoder?.endEncoding()
        commands.commit()
        let encoded = ContinuousClock.now - encodeStart
        return try finish(commands, encoded: encoded, cache: cache, what: "the region")
    }

    /// Waits for a submission and prices it; on a device error, marks a recurrent state the submission may have half
    /// rewritten as lost (`MetalKeyValueCache.markRecurrentStateLost()`). The keys and values have not moved and a retry
    /// finds them where they were; a recurrent state rewritten in place may have taken the token already, and a retry
    /// would fold it in twice.
    func finish(
        _ commands: any MTLCommandBuffer, encoded: Duration, cache: MetalKeyValueCache?, what: String
    ) throws(EngineError) -> (device: Double, encode: Double) {
        commands.waitUntilCompleted()
        if let error = commands.error {
            if program.cacheRequirement?.recurrent != nil { cache?.markRecurrentStateLost() }
            throw refusal("\(what) failed: \(error.localizedDescription)")
        }
        return (
            device: Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0),
            encode: Double(encoded.components.seconds)
                + Double(encoded.components.attoseconds) * 1e-18
        )
    }

    /// Computed before anything is encoded: every block's reduction needs the cache length it will have *after* its own append, so all plans must be known upfront rather than discovered mid-encode.
    func plan(
        over cache: MetalKeyValueCache?
    ) throws(EngineError) -> [MetalKeyValueCache.AppendPlan?] {
        try plan(over: cache, steps: 1)[0]
    }

    func refusal(_ what: String) -> EngineError {
        .unsupportedOperation(backend: MetalBackend.backendIdentifier.rawValue, operation: what)
    }
}
