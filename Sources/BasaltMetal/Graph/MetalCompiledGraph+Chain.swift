import BasaltCore
import Foundation
import Metal

/// Running several decode steps in one submission.
///
/// The contract and the reasoning are on ``ChainedDecodeGraph``. What is here is
/// the arrangement: N sets of ring constants patched before the commit, N
/// repeats of the region encoded back to back with the argmax and the gather
/// between them, one commit, one wait, and `N` identifiers read back instead of
/// `N` logit rows.
extension MetalCompiledGraph: ChainedDecodeGraph {
    public var chainedSteps: Int { chained.withLock { $0?.steps ?? 0 } }

    public var chainedForbiddenCapacity: Int { MetalDecodeChain.forbiddenCapacity }

    /// - Complexity: O(`steps` · *region steps*), once per model.
    public func prepareChain(
        steps: Int, residualInput: String, embedding: TensorView, embeddingScale: Float
    ) -> String? {
        do {
            let built = try MetalDecodeChain.build(
                program: program, context: context, steps: steps, residualInput: residualInput,
                embedding: embedding, embeddingScale: embeddingScale)
            chained.withLock { $0 = built }
            // A buffer encoded ahead binds the *old* chain's buffers, and the
            // rebuild just released them.
            pendingChain.withLock { $0 = nil }
            return nil
        } catch {
            return "\(error)"
        }
    }

    /// - Complexity: one submission of `steps` forward passes; O(`steps` ·
    ///   *region steps*) host work to encode it.
    public func executeChain(
        inputs: [String: TensorView], steps: Int, forbidding forbidden: [Int],
        cache: (any KeyValueCache)?
    ) throws(EngineError) -> [Int] {
        guard let chain = chained.withLock({ $0 }) else {
            throw refusal("this region was never prepared for chained decoding")
        }
        guard steps >= 1, steps <= chain.steps else {
            throw EngineError.shapeMismatch(expected: [chain.steps], actual: [steps])
        }
        guard forbidden.count <= chain.forbidden.capacity else {
            throw refusal(
                "a chained submission suppresses at most \(chain.forbidden.capacity) "
                    + "identifiers and this run suppresses \(forbidden.count)")
        }
        var resident: MetalKeyValueCache?
        if program.cacheRequirement != nil {
            guard let device = cache as? MetalKeyValueCache, accepts(device) else {
                throw refusal(
                    "this region attends over a device-resident cache and was handed "
                        + "\(cache.map { "\(type(of: $0))" } ?? "none")")
            }
            resident = device
        }

        let outcome: Result<[Int], EngineError> = submissions.withLock { accounting in
            do throws(EngineError) {
                let started = ContinuousClock.now
                try stage(inputs, into: chain, steps: steps)
                suppress(forbidden, in: chain, steps: steps)
                let plans = try plan(over: resident, steps: steps)
                let cost = try submit(chain, steps: steps, plans: plans, cache: resident)
                // Counted per *token*, not per submission, which is what makes
                // ``averageDeviceSeconds`` and ``averageSubmissionSeconds``
                // still mean what they meant: what one token costs the device
                // and what it costs the host. The whole point of chaining is
                // that the second falls while the first does not, and a mean
                // over submissions would hide exactly that.
                accounting.count += steps
                accounting.gpuSeconds += cost.device
                accounting.encodeSeconds += cost.encode
                let elapsed = ContinuousClock.now - started
                accounting.wallSeconds +=
                    Double(elapsed.components.seconds)
                    + Double(elapsed.components.attoseconds) * 1e-18
                let produced = Self.identifiers(in: chain.tokens.buffer, count: steps)
                // Only now, and for all `steps` at once: the bytes are written
                // and the submission succeeded. A failure above leaves the ring
                // exactly where it was, so a caller may retry rather than reset.
                if let resident {
                    for block in program.attentionLayers {
                        resident.commit(layer: block.layer, tokenCount: block.tokenCount * steps)
                    }
                }
                return .success(produced)
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }

    // MARK: - The submission

    /// Encodes `steps` repeats of the region, joined, and waits once.
    ///
    /// **The encode is off the critical path when the shape repeats, which for a
    /// generation is every batch but the first and the last.** Building the
    /// command buffer is the largest host term the chain has left — measured at
    /// 0.88 ms a token on Qwen2.5 against 0.45 for everything else — and none of
    /// it depends on anything this submission produced: the dispatch list is a
    /// pure function of the step count, and every value the region *reads* is
    /// patched or staged at the next call's entry. So this waits with the *next*
    /// buffer already encoded, stashed on ``MetalCompiledGraph/pendingChain``,
    /// and a call whose shape matches commits host work measured in microseconds
    /// instead. llama.cpp reaches the same overlap by encoding on a
    /// `dispatch_apply` inside the wait; this reaches it without a thread.
    ///
    /// - Complexity: O(`steps` · *region steps*) on the host, off the critical
    ///   path on a stash hit.
    private func submit(
        _ chain: MetalDecodeChain, steps: Int,
        plans: [[MetalKeyValueCache.AppendPlan?]], cache: MetalKeyValueCache?
    ) throws(EngineError) -> (device: Double, encode: Double) {
        let encodeStart = ContinuousClock.now
        let capacity = UInt32(cache?.shape.capacity ?? 0)
        // Every step's ring state, before any of it is committed. Safe against
        // the GPU for the reason one step's patch already was: nothing is in
        // flight here — the previous submission was waited on before its call
        // returned — and nothing of this one is submitted until the patch is
        // done. This is also what keeps the stashed encode sound: the ring
        // state a stashed buffer reads is written *here*, at its own call.
        for step in 0..<steps {
            patch(
                chain.dynamicPayloads[step], into: chain.constants.buffer,
                plans: plans[step], capacity: capacity)
        }
        let commands: any MTLCommandBuffer
        if let stashed = take(steps: steps, cache: cache) {
            commands = stashed
        } else {
            commands = try encode(chain, steps: steps, cache: cache)
        }
        commands.commit()
        let encoded = ContinuousClock.now - encodeStart
        // The next submission's dispatches, encoded while this one runs. A
        // failure here is not this submission's failure: the stash stays empty
        // and the next call encodes inline, where the error can surface against
        // the work it belongs to.
        if let ahead = try? encode(chain, steps: steps, cache: cache) {
            let pending = PendingChain(
                commands: ahead, steps: steps, cache: cache, cacheless: cache == nil)
            pendingChain.withLock { $0 = pending }
        }
        commands.waitUntilCompleted()
        if let error = commands.error {
            throw refusal("the chained region failed: \(error.localizedDescription)")
        }
        return (
            device: Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0),
            encode: Double(encoded.components.seconds)
                + Double(encoded.components.attoseconds) * 1e-18
        )
    }

    /// The stashed command buffer, when its shape and cache are this call's.
    ///
    /// Taken destructively whatever the answer: a stash that did not match will
    /// not match the call after this one either — same steps, same cache — and
    /// holding a buffer that will never be committed pins whatever it bound.
    ///
    /// - Complexity: O(1).
    private func take(
        steps: Int, cache: MetalKeyValueCache?
    ) -> (any MTLCommandBuffer)? {
        let candidate: PendingChain? = pendingChain.withLock { held in
            defer { held = nil }
            return held
        }
        guard let candidate, candidate.steps == steps else { return nil }
        if candidate.cacheless { return cache == nil ? candidate.commands : nil }
        // Identity against a *live* reference: the stash's weak cache going nil
        // is exactly the dangling-bindings case the stash must not survive, and
        // it cannot alias a fresh cache at the same address the way a stored
        // `ObjectIdentifier` could.
        guard let stashed = candidate.cache, let cache, stashed === cache else { return nil }
        return candidate.commands
    }

    /// `steps` repeats of the region and its chaining tail, encoded and ended,
    /// not committed.
    ///
    /// - Complexity: O(`steps` · *region steps*).
    private func encode(
        _ chain: MetalDecodeChain, steps: Int, cache: MetalKeyValueCache?
    ) throws(EngineError) -> any MTLCommandBuffer {
        guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
            let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
        else {
            throw refusal("the queue refused a command encoder for a chained decode")
        }
        let residency = Residency(cache)
        let perStep = program.groups.count + 2
        let groups = steps * perStep
        for position in 0..<groups {
            for index in chain.groups[position] {
                encode(
                    index, on: encoder, residency: residency, using: chain.encodings,
                    constants: chain.constants.buffer)
            }
            if position + 1 < groups { encoder.memoryBarrier(scope: .buffers) }
        }
        encoder.endEncoding()
        return commands
    }

    /// Where each of `steps` appends lands, for every block that appends.
    ///
    /// The ring is not moved while this runs — the bookkeeping only advances
    /// once the command buffer has completed — so step *k*'s plan is taken as of
    /// *k* appends already having happened.
    ///
    /// - Complexity: O(`steps` · *layers*).
    func plan(
        over cache: MetalKeyValueCache?, steps: Int
    ) throws(EngineError) -> [[MetalKeyValueCache.AppendPlan?]] {
        guard let cache, let requirement = program.cacheRequirement else {
            return [[MetalKeyValueCache.AppendPlan?]](repeating: [], count: steps)
        }
        var all: [[MetalKeyValueCache.AppendPlan?]] = []
        all.reserveCapacity(steps)
        for step in 0..<steps {
            var plans = [MetalKeyValueCache.AppendPlan?](
                repeating: nil, count: requirement.layerCount)
            for block in program.attentionLayers where plans[block.layer] == nil {
                plans[block.layer] = try cache.plan(
                    layer: block.layer, tokenCount: block.tokenCount,
                    after: block.tokenCount * step)
            }
            all.append(plans)
        }
        return all
    }

    // MARK: - The boundary

    /// Copies the first step's residual stream and every step's tables in.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a missing or
    ///   mis-sized value.
    /// - Complexity: O(*bytes*), which is a few kilobytes per step.
    private func stage(
        _ inputs: [String: TensorView], into chain: MetalDecodeChain, steps: Int
    ) throws(EngineError) {
        // At least, not exactly: a chain prepared for eight steps and run for
        // three is handed tables sized for eight, because the caller allocated
        // them once at the width it prepared. Only the first `steps` sets are
        // copied and only the first `steps` sets are encoded, so what is beyond
        // them is never read.
        func copy(
            _ name: String, _ destination: any MTLBuffer, _ byteCount: Int
        ) throws(EngineError) {
            guard let view = inputs[name] else {
                throw refusal("no value supplied for chained input \(name)")
            }
            guard view.bytes.count >= byteCount else {
                throw EngineError.shapeMismatch(
                    expected: [byteCount], actual: [view.bytes.count])
            }
            unsafe view.bytes.withUnsafeBytes { raw in
                guard let source = raw.baseAddress else { return }
                unsafe destination.contents().copyMemory(from: source, byteCount: byteCount)
            }
        }
        try copy(chain.residual.name, chain.residual.buffer, chain.residual.byteCount)
        for table in chain.staged {
            try copy(table.name, table.buffer, table.byteCount * steps)
        }
    }

    /// Writes what this generation suppresses, and restates how many that is.
    ///
    /// Both halves are needed: the kernel skips an identifier by comparing
    /// against the buffer, and it knows how far to compare from its constant.
    /// A stale count with a fresh buffer suppresses the wrong set, which is a
    /// terminator that stops being suppressed — a run that was asked to keep
    /// going ending early, which nothing downstream can detect.
    ///
    /// - Complexity: O(`forbidden` + `steps`).
    private func suppress(_ forbidden: [Int], in chain: MetalDecodeChain, steps: Int) {
        let table = unsafe chain.constants.buffer.contents()
        for step in 0..<steps where step < chain.argmaxPayloads.count {
            unsafe write(
                ArgmaxParams(
                    count: UInt32(chain.vocabulary), slot: UInt32(step),
                    forbiddenCount: UInt32(forbidden.count)),
                to: table, at: chain.argmaxPayloads[step])
        }
        guard !forbidden.isEmpty else { return }
        let base = unsafe chain.forbidden.buffer.contents()
        for (slot, identifier) in forbidden.enumerated() {
            unsafe write(
                UInt32(truncatingIfNeeded: identifier), to: base,
                at: slot * MemoryLayout<UInt32>.stride)
        }
    }

    /// The identifiers the argmax wrote, oldest first.
    ///
    /// - Complexity: O(`count`), which is at most the chain's width.
    private static func identifiers(in buffer: any MTLBuffer, count: Int) -> [Int] {
        unsafe buffer.contents().withMemoryRebound(to: UInt32.self, capacity: count) { raw in
            (0..<count).map { Int(unsafe raw[$0]) }
        }
    }
}
