import AemiKernel
public import BasaltCore
import Foundation
import Metal

extension MetalCompiledGraph: GreedyLogitGraph {
    private struct ExtraOutputEntry {
        let buffer: Int
        let name: String
        var tensor: MutableTensor
    }

    private struct ArgmaxDispatch {
        let logitsMTL: any MTLBuffer
        let tokenBuffer: any MTLBuffer
        let emptyForbidden: any MTLBuffer
        let rows: Int
        let vocabulary: Int
    }

    public func executeArgmax(
        inputs: [String: TensorView],
        logitsOutput: String,
        rows: Int,
        vocabulary: Int,
        extraOutputs: inout [String: MutableTensor],
        cache: (any KeyValueCache)?
    ) throws(EngineError) -> [Int] {
        let logitsDesc = try validateArgmaxDescriptor(
            logitsOutput: logitsOutput, rows: rows, vocabulary: vocabulary)
        let resident = try resolveArgmaxResident(cache)
        var extras = try extractExtraOutputs(excluding: logitsOutput, from: &extraOutputs)
        guard let tokenBuffer = context.emptyBuffer(byteCount: rows * MemoryLayout<UInt32>.stride),
            let emptyForbidden = context.copiedBuffer(Data(count: MemoryLayout<UInt32>.stride))
        else {
            throw refusal("executeArgmax: could not allocate device token buffer")
        }

        let dispatch = ArgmaxDispatch(
            logitsMTL: program.buffers[logitsDesc.buffer].buffer,
            tokenBuffer: tokenBuffer,
            emptyForbidden: emptyForbidden,
            rows: rows,
            vocabulary: vocabulary)
        let outcome: Result<[Int], EngineError> = submissions.withLock { accounting in
            runLockedArgmax(
                accounting: &accounting, inputs: inputs, resident: resident,
                dispatch: dispatch, extras: &extras)
        }
        for entry in extras {
            extraOutputs[entry.name] = entry.tensor
        }
        return try outcome.get()
    }

    private func validateArgmaxDescriptor(
        logitsOutput: String, rows: Int, vocabulary: Int
    ) throws(EngineError) -> (name: String, buffer: Int, byteCount: Int) {
        guard rows >= 1, vocabulary >= 1 else {
            throw EngineError.shapeMismatch(expected: [1, 1], actual: [rows, vocabulary])
        }
        guard let desc = program.outputs.first(where: { $0.name == logitsOutput }) else {
            throw refusal("executeArgmax: output \(logitsOutput) is not declared by this region")
        }
        let expectedBytes = rows * vocabulary * TensorDataType.float32.byteWidth
        guard desc.byteCount == expectedBytes else {
            throw EngineError.shapeMismatch(expected: [expectedBytes], actual: [desc.byteCount])
        }
        return desc
    }

    private func resolveArgmaxResident(
        _ cache: (any KeyValueCache)?
    ) throws(EngineError) -> MetalKeyValueCache? {
        guard program.cacheRequirement != nil else { return nil }
        guard let device = cache as? MetalKeyValueCache, accepts(device) else {
            throw refusal(
                "this region attends over a device-resident cache and was handed "
                    + "\(cache.map { "\(type(of: $0))" } ?? "none")")
        }
        return device
    }

    private func extractExtraOutputs(
        excluding logitsOutput: String,
        from extraOutputs: inout [String: MutableTensor]
    ) throws(EngineError) -> [ExtraOutputEntry] {
        var entries: [ExtraOutputEntry] = []
        for output in program.outputs where output.name != logitsOutput {
            guard let tensor = extraOutputs.removeValue(forKey: output.name) else {
                throw refusal("no storage supplied for output \(output.name)")
            }
            guard tensor.bytes.count == output.byteCount else {
                throw EngineError.shapeMismatch(
                    expected: [output.byteCount], actual: [tensor.bytes.count])
            }
            entries.append(ExtraOutputEntry(buffer: output.buffer, name: output.name, tensor: tensor))
        }
        return entries
    }

    private func runLockedArgmax(
        accounting: inout Accounting,
        inputs: [String: TensorView],
        resident: MetalKeyValueCache?,
        dispatch: ArgmaxDispatch,
        extras: inout [ExtraOutputEntry]
    ) -> Result<[Int], EngineError> {
        accounting.count += 1
        let started = ContinuousClock.now
        do throws(EngineError) {
            try stage(inputs)
            let plans = try plan(over: resident)
            let baseline = try prepareArgmaxState(for: resident)
            let cost = try encodeAndSubmitArgmax(
                plans: plans, resident: resident, dispatch: dispatch)
            recordArgmaxTiming(&accounting, cost: cost, started: started)
            for idx in extras.indices {
                read(extras[idx].buffer, into: &extras[idx].tensor)
            }
            let chosen = unsafe dispatch.tokenBuffer.contents()
                .withMemoryRebound(to: UInt32.self, capacity: dispatch.rows) { ptr in
                    (0 ..< dispatch.rows).map { Int(unsafe ptr[$0]) }
                }
            commitArgmaxCache(resident, baseline: baseline)
            return .success(chosen)
        } catch {
            return .failure(error)
        }
    }

    private func prepareArgmaxState(
        for resident: MetalKeyValueCache?
    ) throws(EngineError) -> RecurrentCheckpoint.Saved? {
        var baseline: RecurrentCheckpoint.Saved?
        if program.savesCheckpoint, let resident {
            _ = try resident.checkpointBuffers()
            baseline = resident.checkpointBaseline()
        }
        if program.cacheRequirement?.recurrent != nil {
            try resident?.claimRecurrentStateForDevice()
        }
        return baseline
    }

    private func encodeAndSubmitArgmax(
        plans: [MetalKeyValueCache.AppendPlan?],
        resident: MetalKeyValueCache?,
        dispatch: ArgmaxDispatch
    ) throws(EngineError) -> (device: Double, encode: Double) {
        let encodeStart = ContinuousClock.now
        patch(
            plans: plans, capacity: UInt32(resident?.shape.capacity ?? 0),
            layerCount: UInt32(resident?.shape.layerCount ?? 0),
            headStride: UInt32(resident?.shape.headDimension ?? 0))
        guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
            let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
        else {
            throw refusal("the queue refused a command encoder")
        }
        let residency = Residency(resident)
        for (position, group) in program.groups.enumerated() {
            for index in group {
                encode(index, on: encoder, residency: residency)
            }
            if position + 1 < program.groups.count {
                encoder.memoryBarrier(scope: .buffers)
            }
        }
        encodeArgmaxTail(on: encoder, dispatch: dispatch)
        encoder.endEncoding()
        commands.commit()
        let encoded = ContinuousClock.now - encodeStart
        return try finish(commands, encoded: encoded, cache: resident, what: "the argmax region")
    }

    private func encodeArgmaxTail(
        on encoder: any MTLComputeCommandEncoder,
        dispatch: ArgmaxDispatch
    ) {
        encoder.memoryBarrier(scope: .buffers)
        encoder.setComputePipelineState(context.pipeline(.argmax))
        encoder.setBuffer(dispatch.tokenBuffer, offset: 0, index: 1)
        encoder.setBuffer(dispatch.emptyForbidden, offset: 0, index: 3)
        let rowBytes = dispatch.vocabulary * TensorDataType.float32.byteWidth
        let tgThreads = MTLSize(
            width: MetalKernel.argmax.threadsPerThreadgroup, height: 1, depth: 1)
        let oneTG = MTLSize(width: 1, height: 1, depth: 1)
        for row in 0 ..< dispatch.rows {
            var params = ArgmaxParams(
                count: UInt32(dispatch.vocabulary), slot: UInt32(row), forbiddenCount: 0)
            encoder.setBuffer(dispatch.logitsMTL, offset: row * rowBytes, index: 0)
            unsafe encoder.setBytes(
                &params, length: MemoryLayout<ArgmaxParams>.stride, index: 2)
            encoder.dispatchThreadgroups(oneTG, threadsPerThreadgroup: tgThreads)
        }
    }

    private func recordArgmaxTiming(
        _ accounting: inout Accounting,
        cost: (device: Double, encode: Double),
        started: ContinuousClock.Instant
    ) {
        accounting.gpuSeconds += cost.device
        accounting.encodeSeconds += cost.encode
        let elapsed = ContinuousClock.now - started
        accounting.wallSeconds +=
            Double(elapsed.components.seconds)
            + Double(elapsed.components.attoseconds) * 1e-18
    }

    private func commitArgmaxCache(
        _ resident: MetalKeyValueCache?,
        baseline: RecurrentCheckpoint.Saved?
    ) {
        guard let resident else { return }
        for block in program.attentionLayers {
            resident.commit(layer: block.layer, tokenCount: block.tokenCount)
        }
        if let recurrent = program.cacheRequirement?.recurrent {
            resident.advanceRecurrentState(by: recurrent.tokenCount)
        }
        if let baseline {
            resident.noteCheckpointAfterFirstToken(
                from: baseline, layers: Set(program.attentionLayers.map(\.layer)))
        }
    }
}
