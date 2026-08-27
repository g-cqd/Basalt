import BasaltCore
import Foundation
import Metal
import Synchronization

/// A region compiled onto the GPU, submitted **once** per execution.
///
/// **This type is the whole point of the exercise, and it is one line of it.**
/// `MetalContext.dispatch` does `commit(); waitUntilCompleted()` per operation,
/// measured at 145–193 µs per round trip against 2–6 µs for the buffer work the
/// same call performs. A decode step issues 211 matmuls, so that contract spends
/// 25.9 ms per token on submission for arithmetic whose memory roof is 1.55 ms.
/// Here every step of the region is encoded onto one `MTLComputeCommandEncoder`,
/// committed once and waited on once — the arrangement the same probe measured
/// at 0.47 ms for the same 211 kernels.
///
/// **One encoder, not one per step, and a concurrent one.** A compute encoder
/// created with the default dispatch type serialises its dispatches with an
/// implicit barrier between each — which is a dependency an SSA list is entitled
/// to and far more of one than the graph needs. A block's query, key and value
/// projections read one normalisation and write three different buffers; so do
/// its gate and up projections. This encoder is concurrent, and the real
/// dependencies are put back as one `memoryBarrier` per
/// ``MetalGraphProgram/groups`` entry.
///
/// ### Concurrency
/// `Sendable` by way of a `Mutex`, held across the whole submission. That is not
/// defensive: the region's intermediate buffers are shared, so two concurrent
/// executions would overwrite each other's activations, and the key/value cache
/// would receive two appends racing for one slot.
public final class MetalCompiledGraph: CompiledGraph {
    public let backend: BackendIdentifier
    public let coveredNodes: Range<Int>

    /// Measured cost of the one submission this makes.
    ///
    /// The number that decides whether compiling was worth it, and here it is
    /// the thing being removed rather than a property of the hardware: 145–193 µs
    /// paid once per token instead of once per operation.
    public let dispatchOverheadSeconds: Double

    /// Bytes of weight held resident, for a caller sizing a budget.
    public var residentByteCount: Int { program.residentByteCount }

    /// Bytes of activation buffer this region allocated.
    ///
    /// Reported apart from the weights because it is the term that grows with
    /// the batch: at one position a whole model's intermediates are under two
    /// megabytes and at five hundred they are hundreds, which is why the buffers
    /// are pooled at all.
    public var activationByteCount: Int { program.activationByteCount }

    /// Kernel launches encoded per execution.
    public var stepCount: Int { program.steps.count }

    /// Barriers encoded per execution — one fewer than the number of groups.
    ///
    /// Readable because it is what the concurrent encoder buys: a serial encoder
    /// would insert ``stepCount`` of them.
    public var barrierCount: Int { Swift.max(program.groups.count - 1, 0) }

    let program: MetalGraphProgram
    let context: MetalContext


    /// Submissions made, what the GPU spent on them, and the lock that
    /// serialises them.
    ///
    /// **Kept because the difference between these two numbers is the only
    /// honest way to say what is left to win.** A token's wall time is host
    /// encode plus GPU execution plus the round trip that joins them, and those
    /// three are optimised by completely different means — an indirect command
    /// buffer removes the first, a better kernel the second. Reading the command
    /// buffer's own `gpuStartTime` and `gpuEndTime` separates them at a cost of
    /// two property loads per submission, and it is load-independent in the way
    /// a wall clock on a busy machine is not: both terms are measured in the same
    /// process over the same work.
    let submissions = Mutex(Accounting())

    /// N decode steps wired end to end on the device, once a caller has asked
    /// for them. `nil` until then, and on every backend that cannot.
    ///
    /// Held apart from ``program`` because it is not a property of the region:
    /// the same compiled region serves a chained greedy generation and an
    /// unchained penalised one, and only the first has this. See
    /// ``MetalDecodeChain``.
    let chained = Mutex<MetalDecodeChain?>(nil)

    /// The next chained submission's command buffer, encoded while the previous
    /// one ran on the device.
    ///
    /// **What makes holding one sound is that encoding is a pure function of the
    /// step count and the buffer identities.** Every byte a chained region
    /// actually reads — ring constants, rotation tables, the residual stream,
    /// the forbidden set — is patched or staged at the *next* call's entry,
    /// after this device work has completed; the encoder only records which
    /// buffer at which index. So a buffer encoded early is not speculative about
    /// content, only about shape: it is taken when the next call asks for the
    /// same step count over the same cache, and dropped otherwise.
    ///
    /// The cache is held `weak`, and that is the correctness of the drop, not a
    /// nicety: the encoder binds the cache's planes without retaining them —
    /// ``MTLDevice/makeCommandBufferWithUnretainedReferences()`` — so a buffer
    /// stashed against a cache that has since died holds dangling references.
    /// It is never committed in that state; comparing object identity against a
    /// live cache cannot alias a dead one, which an `ObjectIdentifier` could.
    /// `@unchecked` because `MTLCommandBuffer` carries no `Sendable` annotation,
    /// and the invariant is held by serialisation rather than by type: the
    /// buffer is only ever encoded, stashed, taken and committed under
    /// ``submissions``' lock, and the one access outside it —
    /// ``prepareChain(steps:residualInput:embedding:embeddingScale:)`` dropping
    /// a stale stash — releases the reference without touching the object.
    struct PendingChain: @unchecked Sendable {
        let commands: any MTLCommandBuffer
        let steps: Int
        /// The cache whose planes the encoder bound, or `nil` for a region that
        /// attends over no device cache. `cacheless` tells those two apart from
        /// a cache that has been deallocated since.
        weak var cache: MetalKeyValueCache?
        let cacheless: Bool
    }

    /// Guarded by its own lock rather than folded into ``submissions`` because
    /// ``prepareChain(steps:residualInput:embedding:embeddingScale:)`` must
    /// discard it too, and that path holds ``chained`` rather than the
    /// accounting.
    let pendingChain = Mutex<PendingChain?>(nil)

    /// What every submission so far cost.
    struct Accounting {
        var count = 0
        var gpuSeconds = 0.0
        var wallSeconds = 0.0
        /// Host time from the first encoder call to `commit()` returning.
        ///
        /// Split out from ``wallSeconds`` because the remainder — the gap
        /// between committing and the GPU starting, and between the GPU
        /// finishing and this thread waking — is not encoding and is not
        /// removed by encoding less. Confusing the two is how a round trip gets
        /// mistaken for a binding count.
        var encodeSeconds = 0.0
    }

    /// Submissions this region has made.
    public var submissionCount: Int { submissions.withLock(\.count) }

    /// Mean GPU time per submission, in seconds, or zero before the first one.
    ///
    ///
    /// The device's own clock, not the host's: what the command buffer reports
    /// between the moment the GPU started it and the moment it finished, which
    /// excludes both the host encode before it and the wait after it.
    public var averageDeviceSeconds: Double {
        submissions.withLock { $0.count > 0 ? $0.gpuSeconds / Double($0.count) : 0 }
    }

    /// Mean wall time per submission — encode, execution and the round trip.
    public var averageSubmissionSeconds: Double {
        submissions.withLock { $0.count > 0 ? $0.wallSeconds / Double($0.count) : 0 }
    }

    /// Mean host time spent *describing* one submission: every encoder call
    /// this region makes, plus the commit.
    ///
    /// The term a cheaper binding or an indirect command buffer competes for.
    /// What ``averageSubmissionSeconds`` holds beyond this and
    /// ``averageDeviceSeconds`` is the round trip — commit to GPU start, GPU end
    /// to this thread waking — which neither of those touches.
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
    }

    /// Whether this region can run over `cache`.
    ///
    /// A region with no attention node takes any cache, because it never looks
    /// at one. A region with attention nodes takes only a
    /// ``MetalKeyValueCache`` of the right geometry: its kernels address the
    /// planes directly, which is the residency the whole design turns on, and a
    /// host cache would have to be copied across per token — the arrangement
    /// being removed.
    ///
    /// - Complexity: O(1).
    public func accepts(_ cache: any KeyValueCache) -> Bool {
        guard let requirement = program.cacheRequirement else { return true }
        guard let device = cache as? MetalKeyValueCache else { return false }
        return device.shape.layerCount >= requirement.layerCount
            && device.shape.keyValueHeadCount == requirement.keyValueHeadCount
            && device.shape.headDimension == requirement.headDimension
    }

    /// Runs the region: one command buffer, one commit, one wait.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a missing or
    ///   mis-sized value, ``EngineError/unsupportedOperation(backend:operation:)``
    ///   when the queue refuses an encoder or the command buffer reports a
    ///   failure, or whatever the cache throws when a step will not fit.
    /// - Complexity: one submission; O(*steps*) host work to encode, and the
    ///   region's own arithmetic on the device.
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

        // The tensors are *moved* out of the dictionary rather than copied out.
        // `MutableTensor` is copy-on-write, so leaving the dictionary holding a
        // second reference would make the read-back allocate the logit row once
        // per token — 196 KB against a budget of half a millisecond.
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

        let failure = submissions.withLock { accounting -> EngineError? in
            accounting.count += 1
            let started = ContinuousClock.now
            do throws(EngineError) {
                try stage(inputs)
                let plans = try plan(over: resident)
                let cost = try submit(plans: plans, cache: resident)
                accounting.gpuSeconds += cost.device
                accounting.encodeSeconds += cost.encode
                let elapsed = ContinuousClock.now - started
                accounting.wallSeconds +=
                    Double(elapsed.components.seconds)
                    + Double(elapsed.components.attoseconds) * 1e-18
                for index in targets.indices {
                    read(program.outputs[index].buffer, into: &targets[index])
                }
                // Only now: the bytes are written and the submission succeeded,
                // so the cache's own bookkeeping can move. A failure above
                // leaves it exactly where it was, which is what lets a caller
                // retry rather than reset.
                if let resident {
                    for block in program.attentionLayers {
                        resident.commit(layer: block.layer, tokenCount: block.tokenCount)
                    }
                }
                return nil
            } catch {
                return error
            }
        }
        // Put the tensors back before reporting a failure, so a caller that
        // retries is not handed a dictionary with holes in it.
        for (index, output) in program.outputs.enumerated() {
            outputs[output.name] = targets[index]
        }
        if let failure { throw failure }
    }

    // MARK: - The submission

    /// Encodes every step onto one buffer and waits for it.
    ///
    /// ### The indirect command buffer, built twice and reverted twice
    ///
    /// **The blocker that was reported for years is not one.** An indirect
    /// compute command *can* be given dynamic threadgroup memory on macOS 27:
    /// `setThreadgroupMemoryLength(_:at:)` is marked unavailable by the Swift
    /// overlay, which reads like a missing feature and is a *rename* —
    /// `setThreadgroupMemoryLength(_:index:)` is there and works. A whole decode
    /// region was written into an ICB on that basis, byte-identical to llama.cpp
    /// on all six quantisations, and it removes what it promises: host time per
    /// token 1.301 ms to 0.567.
    ///
    /// **It costs more than that on the device, and the reason is the barrier.**
    /// Alternating the two builds put a decode step's GPU time at 3.738 ms
    /// against 5.038. The pipeline flag every ICB kernel needs accounts for
    /// almost none of it — `supportIndirectCommandBuffers` alone, with no ICB
    /// anywhere, measured 3.716 ms against 3.761, about 1.2%. Running the *same*
    /// indirect build with its barriers omitted — wrong, and run only to price
    /// them — measured 2.923 ms against 4.794. So the dispatches themselves are
    /// cheaper through an ICB than through this encoder; it is stating the
    /// graph's ordering that is dear.
    ///
    /// **And there is no cheap way to state it.** An indirect command's
    /// `setBarrier` waits for every prior command to *complete*, where
    /// `memoryBarrier(scope:)` only orders memory — about 5.2 µs against 2.3.
    /// Moving the ordering back onto the encoder, one `executeCommandsInBuffer`
    /// per group with a `memoryBarrier` between, costs the same again: an
    /// execution range has its own fixed cost, about 5.8 µs. Either way this
    /// region pays it once per group boundary, and when that was measured a
    /// decode step's 452 launches fell into 362 groups — the graph is four
    /// fifths serial, and what the concurrent encoder buys is removed barriers
    /// rather than a flat command stream.
    ///
    /// ### Where that number stands now, and why "254 groups" was the wrong shape
    ///
    /// The census has reached **361 launches in 241 groups**, from 452 in 362
    /// when the ICB was last measured. Three folds took it there: the
    /// residual-and-normalisation pair, ``MetalGraphFusion/Fold/Kind/rotatedAppend``,
    /// and ``MetalGraphFusion/Fold/Kind/normalisedProjection``. 241 is under the
    /// 254 this file has been quoting — **and the ICB still does not pay, because
    /// 254 was an absolute threshold derived from a saving that is not absolute.**
    ///
    /// The threshold came from dividing a measured 734 µs of host saving by
    /// ~2.9 µs of extra barrier per group. But that 734 µs is not a property of
    /// the ICB; it is what the ICB saved *on 452 launches*. Host encode scales
    /// with launches and the barrier penalty with groups, so the break-even is a
    /// **ratio**, and every term of it is in the numbers already measured here:
    ///
    ///     encoder host   1.301 ms / 452 launches   = 2.88 µs a launch
    ///     ICB host       0.567 ms                  = what is left after
    ///     extra device   5.2 - 2.3 µs a boundary   = 2.9 µs a group
    ///
    /// Net = 2.88·launches − 2.9·groups − (whatever of the 0.567 ms is fixed
    /// rather than per-group). Both readings of that residual reproduce the
    /// −316 µs actually measured at 452/362, and they bracket today:
    ///
    ///     all of it per-group   net = 2.88·L − 4.47·G   →  −37 µs at 361/241
    ///     all of it fixed       net = 2.88·L − 2.9·G − 568 µs  →  −227 µs
    ///
    /// So the ICB is somewhere between a wash and a clear loss, and it was not
    /// rebuilt on the strength of that. As a ratio the break-even is
    /// `launches / groups ≥ 1.55` at best; the region is at 1.50.
    ///
    /// **The direction of travel is right, which is why this is a near miss
    /// rather than a dead end.** Removing `k` launches together with their `k`
    /// barriers *raises* `L/G` whenever `L > G`, so each fold has helped:
    /// 1.249 at 452/362, 1.271 at 422/332, 1.397 at 422/302, 1.498 now. What
    /// would finish it is a fold that removes a barrier without removing a
    /// launch, and there is no such thing here — a barrier exists because of a
    /// launch's dependencies — or a cheaper way to state the ordering than
    /// either `setBarrier` or one execution range per group, which is the thing
    /// two attempts already failed to find.
    ///
    /// **The query rotation would move it backwards, and that is worth recording
    /// because it looks as though it should help.** Folding it into the reduction
    /// removes thirty launches and no barriers at all: it and the key rotation
    /// are independent, so they share a group, and emptying one half leaves the
    /// other holding it. Only the key half empties the group, and it does so by
    /// changing what the *append* waits for: the append followed that group
    /// because the key rotation was in it, and once the rotation is folded away
    /// the append depends on the key projection two groups earlier — so it is
    /// free to go out alongside the query rotation that remains.
    ///
    /// The query rotation is therefore the one fold left, and it is the wrong
    /// one to take: thirty fewer launches at the same group count is `L/G`
    /// **1.373**, further from break-even than today. The last fold on the
    /// table is a host-encode win that costs the ICB its case.
    ///
    /// Nothing else
    /// about it needs solving: the constants are already in a buffer, residency
    /// is one `MTLResidencySet` handed to the command buffer, and an argument a
    /// kernel declares but a step does not bind — a GEMV's absent residual at
    /// index 6, or a normalising twin's absent gain at index 7 — only needs a
    /// placeholder buffer, since an index no step names is an index no kernel
    /// reads.
    ///
    /// ### One kernel a block, priced against the schedule rather than a guess
    ///
    /// **A block megakernel was once ranked last on an estimated 8% ceiling, and
    /// the estimate was taken on the wrong row. It has been re-priced and it
    /// still loses — by more, now that both sides are measured.**
    ///
    /// *The ceiling.* Thinning `mlx-qwen`'s 241 boundaries and keeping one in
    /// ten — which is one per block, and is a fused block given credit for
    /// perfect overlap inside itself and charged nothing at all for existing —
    /// measures **13.3%** of the region. Keeping none of them, which no legal
    /// schedule may do, is 19.7%. So more than a third of the schedule term is
    /// overlap between dispatches in *different* blocks, which one kernel a
    /// block cannot reach either. 13.3% is the number to beat, not 19.7%, and
    /// certainly not the 8% the old estimate gave. See
    /// ``MetalDecodeScheduleTests``.
    ///
    /// *The price.* Metal has no grid-wide barrier. A block has three genuine
    /// cross-threadgroup edges — the cache append before the attention split,
    /// the split's per-chunk partials before the combine, and every gated
    /// element before the down projection reduces over it — so a kernel spanning
    /// them can synchronise only with `threadgroup_barrier`, and that means one
    /// threadgroup. `GPURoof`'s `roof` mode sweeps exactly this: a cold 64 MB
    /// read reaches **14.8 GB/s at one threadgroup**, 50.4 at four, 61.5 at
    /// eight and 62.4 at sixteen. One core is a quarter of this part.
    ///
    /// A block of `mlx-qwen` streams about 8.0 MB of weights — 2.45 MB for each
    /// of gate, up and down, 251 KB for each of q and o, 64 KB each for k and v.
    /// At 14.8 GB/s that is 539 µs a block and **12.9 ms for twenty-four**,
    /// against the 7.1 ms the whole region takes today. The fusion would have to
    /// find 13.3% while giving up 4.2× on the term that dominates a decode step.
    ///
    /// *And that is the optimistic form.* The kernel's live state at one
    /// position is the residual row, the normalised row, and the gated
    /// activation — 3.6 + 3.6 + 19.5 KB — against the 32 KB a threadgroup gets,
    /// so it fits and leaves one resident threadgroup per core with nothing to
    /// hide latency behind. That effect is already measured from the other
    /// direction in ``MetalKernel/stagedNormalisingByteLimit``: 0.85× at 3072
    /// floats of threadgroup memory and 0.76× at 4864, on a kernel doing nothing
    /// else. The 14.8 GB/s above was measured with no threadgroup memory at all,
    /// so it is an upper bound on what the fused form would reach.
    ///
    /// The alternative — persistent threadgroups spinning on device atomics for
    /// a software global barrier — is refused for a reason that is not
    /// performance: Metal gives no forward-progress guarantee between
    /// threadgroups, so a spin barrier is a deadlock the specification permits.
    /// And it would not help if it worked, because a barrier that waits for
    /// every threadgroup drains the machine exactly as a dispatch boundary does;
    /// what it saves is the encode, which is the term the ICB already showed is
    /// not the expensive one.
    ///
    /// **What the re-pricing did establish** is where the 13.3% actually lives,
    /// and it is not spread evenly: two of a block's boundaries cost nothing
    /// measurable, three are structural, and the two normalisations are the only
    /// levels a fold could still take. See ``MetalDecodeScheduleTests`` for the
    /// table.
    ///
    /// - Returns: what the GPU's own clock says the submission took, and what
    ///   the host spent describing it, so a caller can tell the three terms of a
    ///   token apart without a profiler.
    /// - Complexity: O(*steps*) on the host.
    private func submit(
        plans: [MetalKeyValueCache.AppendPlan?], cache: MetalKeyValueCache?
    ) throws(EngineError) -> (device: Double, encode: Double) {
        let encodeStart = ContinuousClock.now
        // Before the encoder exists, because the constants a token decides live
        // in a buffer the whole region reads rather than in a call each step
        // makes. See ``MetalConstantTable``.
        patch(plans: plans, capacity: UInt32(cache?.shape.capacity ?? 0))
        // **Unretained, and the region is exactly the case that is safe.** An
        // ordinary command buffer retains every resource an encoder names, so a
        // token that binds a buffer fifteen hundred times pays fifteen hundred
        // retain/release pairs inside Metal for objects that cannot go anywhere:
        // every activation and weight buffer is owned by `program` for the life
        // of the region, and the cache's two planes are owned by the caller
        // across the whole call. The contract this opts out of is "Metal will
        // keep your resources alive until the GPU is done"; the reason it can be
        // opted out of here is that this function does not return until the GPU
        // is done, and everything it named outlives the function by construction.
        guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
            let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
        else {
            throw refusal("the queue refused a command encoder")
        }
        // One barrier per group instead of one between every pair of
        // dispatches. The groups were computed from what each step reads and
        // writes, over buffer slots rather than value names, so a recycled
        // buffer is a dependency here exactly as a shared value is. See
        // ``MetalGraphProgram/groups``.
        let residency = Residency(cache)
        for (position, group) in program.groups.enumerated() {
            for index in group {
                encode(index, on: encoder, residency: residency)
            }
            if position + 1 < program.groups.count {
                encoder.memoryBarrier(scope: .buffers)
            }
        }
        encoder.endEncoding()
        commands.commit()
        let encoded = ContinuousClock.now - encodeStart
        commands.waitUntilCompleted()
        if let error = commands.error {
            throw refusal("the region failed: \(error.localizedDescription)")
        }
        return (
            device: Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0),
            encode: Double(encoded.components.seconds)
                + Double(encoded.components.attoseconds) * 1e-18
        )
    }

    /// The ring parameters every attention node in this region needs, indexed by
    /// block.
    ///
    /// Computed before anything is encoded, because a region encodes all thirty
    /// blocks before any of them runs and each one's reduction needs the length
    /// it will have *after* its own append. An array rather than a dictionary
    /// because it is built and read once per token and the keys are a dense
    /// range: a hash per block per token is a measurable share of half a
    /// millisecond.
    ///
    /// - Complexity: O(*layers*).
    func plan(
        over cache: MetalKeyValueCache?
    ) throws(EngineError) -> [MetalKeyValueCache.AppendPlan?] {
        guard let cache, let requirement = program.cacheRequirement else { return [] }
        var plans = [MetalKeyValueCache.AppendPlan?](
            repeating: nil, count: requirement.layerCount)
        for block in program.attentionLayers where plans[block.layer] == nil {
            plans[block.layer] = try cache.plan(
                layer: block.layer, tokenCount: block.tokenCount)
        }
        return plans
    }

    /// - Complexity: O(1).
    func refusal(_ what: String) -> EngineError {
        .unsupportedOperation(backend: MetalBackend.backendIdentifier.rawValue, operation: what)
    }
}
