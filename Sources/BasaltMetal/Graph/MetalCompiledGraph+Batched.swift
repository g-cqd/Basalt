import AemiKernel
public import BasaltCore
import Foundation
import Metal

/// Multi-sequence weight-sharing decode execution (`BatchedCompiledGraph`): binds `B` independent
/// `MetalKeyValueCache`s into one compiled region, patching each sequence's KV/recurrent offsets and committing all
/// `B` caches once the single command buffer completes.
extension MetalCompiledGraph: BatchedCompiledGraph {
    public var batchSize: Int { program.batchSequences }

    public func acceptsBatched(_ caches: [any KeyValueCache]) -> Bool {
        guard program.batchSequences > 1, caches.count == program.batchSequences else { return false }
        return caches.allSatisfy { accepts($0) }
    }

    public func executeBatched(
        inputs: [String: TensorView],
        outputs: inout [String: MutableTensor],
        caches: [any KeyValueCache]
    ) throws(EngineError) {
        guard program.batchSequences > 1, caches.count == program.batchSequences else {
            throw EngineError.shapeMismatch(expected: [program.batchSequences], actual: [caches.count])
        }
        var residents: [MetalKeyValueCache] = []
        residents.reserveCapacity(caches.count)
        for cache in caches {
            guard let device = cache as? MetalKeyValueCache, accepts(device) else {
                throw refusal("batched region requires a compatible MetalKeyValueCache per sequence")
            }
            residents.append(device)
        }

        var targets: [MutableTensor] = []
        targets.reserveCapacity(program.outputs.count)
        for output in program.outputs {
            guard let tensor = outputs.removeValue(forKey: output.name) else {
                throw refusal("no storage supplied for output \(output.name)")
            }
            guard tensor.bytes.count == output.byteCount else {
                throw EngineError.shapeMismatch(expected: [output.byteCount], actual: [tensor.bytes.count])
            }
            targets.append(tensor)
        }

        let failure = submissions.withLock { accounting -> EngineError? in
            accounting.count += 1
            let started = ContinuousClock.now
            do throws(EngineError) {
                try stage(inputs)
                var plansBySequence: [[MetalKeyValueCache.AppendPlan?]] = []
                plansBySequence.reserveCapacity(residents.count)
                for resident in residents {
                    plansBySequence.append(try plan(over: resident))
                    if program.cacheRequirement?.recurrent != nil {
                        try resident.claimRecurrentStateForDevice()
                    }
                }
                let cost = try submitBatched(plansBySequence: plansBySequence, caches: residents)
                accounting.gpuSeconds += cost.device
                accounting.encodeSeconds += cost.encode
                let elapsed = ContinuousClock.now - started
                accounting.wallSeconds +=
                    Double(elapsed.components.seconds)
                    + Double(elapsed.components.attoseconds) * 1e-18
                for index in targets.indices {
                    read(program.outputs[index].buffer, into: &targets[index])
                }
                for resident in residents {
                    for block in program.attentionLayers {
                        resident.commit(layer: block.layer, tokenCount: block.tokenCount)
                    }
                    if let recurrent = program.cacheRequirement?.recurrent {
                        resident.advanceRecurrentState(by: recurrent.tokenCount)
                    }
                }
                return nil
            } catch {
                return error
            }
        }
        for (index, output) in program.outputs.enumerated() {
            outputs[output.name] = targets[index]
        }
        if let failure { throw failure }
    }

    private func submitBatched(
        plansBySequence: [[MetalKeyValueCache.AppendPlan?]],
        caches: [MetalKeyValueCache]
    ) throws(EngineError) -> (device: Double, encode: Double) {
        let encodeStart = ContinuousClock.now
        patchBatched(plansBySequence: plansBySequence, caches: caches)
        guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
            let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
        else {
            throw refusal("the queue refused a command encoder")
        }
        let residencies = caches.map(Residency.init)
        for (position, group) in program.groups.enumerated() {
            for index in group {
                encode(index, on: encoder, residencies: residencies)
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
            if program.cacheRequirement?.recurrent != nil {
                for cache in caches { cache.markRecurrentStateLost() }
            }
            throw refusal("batched region failed: \(error.localizedDescription)")
        }
        return (
            device: Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0),
            encode: Double(encoded.components.seconds)
                + Double(encoded.components.attoseconds) * 1e-18
        )
    }

    func patchBatched(
        plansBySequence: [[MetalKeyValueCache.AppendPlan?]],
        caches: [MetalKeyValueCache]
    ) {
        guard !program.dynamicPayloads.isEmpty else { return }
        let table = unsafe program.constants.buffer.contents()
        for dynamic in program.dynamicPayloads {
            let seq = dynamic.sequenceIndex
            let cache = caches[seq]
            let plans = plansBySequence[seq]
            let plan = dynamic.layer < plans.count ? plans[dynamic.layer] : nil
            let capacity = UInt32(plan?.layerCapacity ?? cache.shape.capacity(ofLayer: dynamic.layer))
            let layerSlotOffset = UInt32(plan?.layerSlotOffset ?? cache.shape.slotOffset(ofLayer: dynamic.layer))
            let layerCount = UInt32(cache.shape.layerCount)
            let headStride = UInt32(cache.shape.headDimension)
            switch dynamic.payload {
                case .append(var parameters):
                    parameters.capacity = capacity
                    parameters.slot = UInt32(plan?.slot ?? 0)
                    parameters.layerCount = layerCount
                    parameters.cacheHeadStride = headStride
                    parameters.layerSlotOffset = layerSlotOffset
                    unsafe write(parameters, to: table, at: dynamic.offset)
                case .attention(var parameters):
                    parameters.capacity = capacity
                    parameters.length = UInt32(plan?.length ?? 0)
                    parameters.start = UInt32(plan?.start ?? 0)
                    parameters.layerCount = layerCount
                    parameters.cacheHeadStride = headStride
                    parameters.layerSlotOffset = layerSlotOffset
                    unsafe write(parameters, to: table, at: dynamic.offset)
                default: continue
            }
        }
    }
}
