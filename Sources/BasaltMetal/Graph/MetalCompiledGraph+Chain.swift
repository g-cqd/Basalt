public import BasaltCore
import Foundation
import Metal
import Synchronization

/// Running several decode steps in one submission: N sets of ring constants patched, N repeats of the region encoded back to back with the argmax and gather between them, one commit, one wait, and `N` identifiers read back instead of `N` logit rows.
extension MetalCompiledGraph: ChainedDecodeGraph {
    public var chainedSteps: Int { chained.withLock { $0?.steps ?? 0 } }

    public var chainedForbiddenCapacity: Int { MetalDecodeChain.forbiddenCapacity }

    public func prepareChain(
        steps: Int, residualInput: String, embedding: TensorView, embeddingScale: Float
    ) -> String? {
        do {
            let built = try MetalDecodeChain.build(
                program: program, context: context, steps: steps, residualInput: residualInput,
                embedding: embedding, embeddingScale: embeddingScale)
            chained.withLock { $0 = built }
            // A stale pending buffer would bind the old chain's now-released buffers.
            pendingChain.withLock { $0 = nil }
            return nil
        } catch {
            return "\(error)"
        }
    }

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
                if program.cacheRequirement?.recurrent != nil {
                    try resident?.claimRecurrentStateForDevice()
                }
                let cost = try submit(chain, steps: steps, plans: plans, cache: resident)
                // Counted per token, not per submission — that keeps the averaged timings meaningful as chaining changes the per-submission mix.
                accounting.count += steps
                accounting.gpuSeconds += cost.device
                accounting.encodeSeconds += cost.encode
                let elapsed = ContinuousClock.now - started
                accounting.wallSeconds +=
                    Double(elapsed.components.seconds)
                    + Double(elapsed.components.attoseconds) * 1e-18
                let produced = Self.identifiers(in: chain.tokens.buffer, count: steps)
                // The copy this submission took holds the state after as many tokens as the store had consumed before it ran.
                if program.cacheRequirement?.recurrent != nil, let resident {
                    resident.noteBatchStart(
                        consumed: (resident.recurrentStore?.consumedTokenCount ?? 0))
                }
                // Only after success: committing the cache advance before the submission is known to have landed would silently desync it from what the GPU actually wrote.
                if let resident {
                    for block in program.attentionLayers {
                        resident.commit(layer: block.layer, tokenCount: block.tokenCount * steps)
                    }
                    if let recurrent = program.cacheRequirement?.recurrent {
                        resident.advanceRecurrentState(by: recurrent.tokenCount * steps)
                    }
                }
                return .success(produced)
            } catch {
                return .failure(error)
            }
        }
        return try outcome.get()
    }

    /// Encodes `steps` repeats of the region, joined, and waits once.
    private func submit(
        _ chain: MetalDecodeChain, steps: Int,
        plans: [[MetalKeyValueCache.AppendPlan?]], cache: MetalKeyValueCache?
    ) throws(EngineError) -> (device: Double, encode: Double) {
        let encodeStart = ContinuousClock.now
        let capacity = UInt32(cache?.shape.capacity ?? 0)
        let layerCount = UInt32(cache?.shape.layerCount ?? 0)
        let headStride = UInt32(cache?.shape.headDimension ?? 0)
        // Safe to patch here: nothing is in flight (previous submission was already waited on) and nothing of this one is submitted until the patch is done — including a stashed encode, whose ring state is written here too.
        for step in 0 ..< steps {
            patch(
                chain.dynamicPayloads[step], into: chain.constants.buffer,
                plans: plans[step], capacity: capacity, layerCount: layerCount,
                headStride: headStride)
        }
        let commands: any MTLCommandBuffer
        if let stashed = take(steps: steps, cache: cache) {
            commands = stashed
        } else {
            commands = try encode(chain, steps: steps, cache: cache)
        }
        commands.commit()
        let encoded = ContinuousClock.now - encodeStart
        if let ahead = try? encode(chain, steps: steps, cache: cache) {
            let pending = PendingChain(
                commands: ahead, steps: steps, cache: cache, cacheless: cache == nil)
            pendingChain.withLock { $0 = pending }
        }
        return try finish(commands, encoded: encoded, cache: cache, what: "the chained region")
    }

    /// The stashed command buffer, when its shape and cache are this call's.
    // Taken destructively regardless of match — a non-matching stash won't match next time either, and holding it pins whatever it bound.
    private func take(
        steps: Int, cache: MetalKeyValueCache?
    ) -> (any MTLCommandBuffer)? {
        let candidate: PendingChain? = pendingChain.withLock { held in
            defer { held = nil }
            return held
        }
        guard let candidate, candidate.steps == steps else { return nil }
        if candidate.cacheless { return cache == nil ? candidate.commands : nil }
        // Compared against a live reference, not a stored ObjectIdentifier, so a freed cache can't silently alias a fresh one reallocated at the same address.
        guard let stashed = candidate.cache, let cache, stashed === cache else { return nil }
        return candidate.commands
    }

    /// `steps` repeats of the region and its chaining tail, encoded and ended, not committed.
    private func encode(
        _ chain: MetalDecodeChain, steps: Int, cache: MetalKeyValueCache?
    ) throws(EngineError) -> any MTLCommandBuffer {
        guard let commands = context.queue.makeCommandBufferWithUnretainedReferences() else {
            throw refusal("the queue refused a command buffer for a chained decode")
        }
        try copyRecurrentState(for: cache, on: commands)
        guard
            let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
        else {
            throw refusal("the queue refused a command encoder for a chained decode")
        }
        let residency = Residency(cache)
        let perStep = program.groups.count + 2
        let groups = steps * perStep
        for position in 0 ..< groups {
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

    /// The first thing a chained submission does for a hybrid model: copy every block's state aside, so that a stop token in the middle of the batch can return to it. A device copy of a few tens of megabytes, once per batch.
    private func copyRecurrentState(
        for cache: MetalKeyValueCache?, on commands: any MTLCommandBuffer
    ) throws(EngineError) {
        guard program.cacheRequirement?.recurrent != nil, let cache else { return }
        // Refused before anything is submitted: a chain that advanced the state with nowhere to return it to would
        // answer a stop token inside its batch by failing after the state had moved.
        guard let planes = cache.recurrentPlanes, let snapshot = cache.recurrentSnapshotBuffers() else {
            throw EngineError.allocationTooLarge(
                requested: (cache.recurrentPlanes?.convolution.length ?? 0)
                    + (cache.recurrentPlanes?.delta.length ?? 0),
                limit: context.allocationBytes)
        }
        guard let blit = commands.makeBlitCommandEncoder() else {
            throw refusal("the queue refused a blit encoder to copy the recurrent state aside")
        }
        blit.copy(
            from: planes.convolution, sourceOffset: 0, to: snapshot.convolution,
            destinationOffset: 0, size: planes.convolution.length)
        blit.copy(
            from: planes.delta, sourceOffset: 0, to: snapshot.delta, destinationOffset: 0,
            size: planes.delta.length)
        blit.endEncoding()
    }

    /// Where each of `steps` appends lands, for every block that appends.
    // The ring only advances once the command buffer completes, so step k's plan is computed as of k appends already having happened.
    func plan(
        over cache: MetalKeyValueCache?, steps: Int
    ) throws(EngineError) -> [[MetalKeyValueCache.AppendPlan?]] {
        guard let cache, let requirement = program.cacheRequirement else {
            return [[MetalKeyValueCache.AppendPlan?]](repeating: [], count: steps)
        }
        var all: [[MetalKeyValueCache.AppendPlan?]] = []
        all.reserveCapacity(steps)
        for step in 0 ..< steps {
            var plans = [MetalKeyValueCache.AppendPlan?](
                repeating: nil, count: requirement.layerCount)
            for block in program.attentionLayers where plans[block.layer] == nil {
                plans[block.layer] = try cache.plan(
                    layer: block.layer, tokenCount: block.tokenCount,
                    after: block.tokenCount * step)
            }
            // Shared-KV tail regions read an earlier layer's already-populated cache without appending;
            // provide a 0-token read plan so `length` and `start` reflect the resident KV state.
            for layer in 0 ..< requirement.layerCount where plans[layer] == nil {
                plans[layer] = try cache.plan(layer: layer, tokenCount: 0, after: 0)
            }
            all.append(plans)
        }
        return all
    }

    /// Copies the first step's residual stream and every step's tables in.
    private func stage(
        _ inputs: [String: TensorView], into chain: MetalDecodeChain, steps: Int
    ) throws(EngineError) {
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

    /// Writes what this generation suppresses, and restates how many. Both halves must stay in sync — a stale count with a fresh buffer would silently suppress the wrong set, with nothing downstream to catch it.
    private func suppress(_ forbidden: [Int], in chain: MetalDecodeChain, steps: Int) {
        let table = unsafe chain.constants.buffer.contents()
        for step in 0 ..< steps where step < chain.argmaxPayloads.count {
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
    private static func identifiers(in buffer: any MTLBuffer, count: Int) -> [Int] {
        unsafe buffer.contents()
            .withMemoryRebound(to: UInt32.self, capacity: count) { raw in
                (0 ..< count).map { Int(unsafe raw[$0]) }
            }
    }
}
