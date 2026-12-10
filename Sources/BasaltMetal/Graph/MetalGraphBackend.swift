public import BasaltCore

import class Foundation.Thread

extension MetalBackend: BatchedGraphBackend {
    public func compileBatched(
        _ graph: ComputeGraph, batchSize: Int
    ) async throws(EngineError) -> any BatchedCompiledGraph {
        guard batchSize >= 2, batchSize <= 8 else {
            throw EngineError.shapeMismatch(expected: [2], actual: [batchSize])
        }
        guard graph.constantByteCount <= maximumCompiledConstantBytes else {
            throw EngineError.allocationTooLarge(
                requested: graph.constantByteCount, limit: maximumCompiledConstantBytes)
        }
        let context = self.context
        let limit = capabilities.maxAllocationBytes
        let resident = (context.workingSetBytes * 90) / 100
        let coveredNodes = 0 ..< graph.nodes.count
        let knobs = MetalPlanKnobs.current
        let outcome: Result<MetalGraphProgram, EngineError> = await withCheckedContinuation { continuation in
            let thread = Thread {
                continuation.resume(
                    returning: knobs.apply {
                        Result { () throws(EngineError) in
                            try MetalGraphProgram.build(
                                graph, context: context, allocationLimit: limit,
                                residentLimit: resident, batchSequences: batchSize)
                        }
                    })
            }
            thread.name = "basalt.metal.compile.batched"
            thread.qualityOfService = .userInitiated
            thread.start()
        }
        return MetalCompiledGraph(
            program: try outcome.get(), context: context, coveredNodes: coveredNodes,
            dispatchOverheadSeconds: Self.submissionSeconds)
    }
    public var supportedOperations: Set<GraphOperation> {
        [
            .matmul, .rmsNorm, .rope, .attention, .add, .subtract, .multiply, .silu, .gelu,
            .geluTanh, .identity, .sigmoid, .convolution, .l2Norm, .deltaRule, .querySplit,
            .moeRouter, .moeGatherMatmul, .moeCombine
        ]
    }

    /// 85% of the device's recommended GPU working set (already ~2/3 of physical RAM on Apple Silicon),
    /// allowing 5.4–8.5 GiB checkpoints (9B Q4/Q5, 3B BF16) to compile on 16 GiB Macs while leaving room
    /// for KV caches, activations, and macOS.
    public var maximumCompiledConstantBytes: Int { (context.workingSetBytes * 85) / 100 }

    /// Measured per-submission cost on this machine (145–193 µs isolated); the midpoint, since the dispatcher prices with it and a floor would flatter the compiled path.
    public static let submissionSeconds = 0.000_169

    /// Overrides the protocol's default because ``GraphOperation/matmul`` covers both a compiled-weight projection (has a kernel) and an activation-activation contraction (does not).
    public func longestRegion(in graph: ComputeGraph, from start: Int) -> Range<Int> {
        var end = start
        while end < graph.nodes.count {
            let node = graph.nodes[end]
            guard supportedOperations.contains(node.operation) else { break }
            if node.operation == .matmul {
                guard node.inputs.count == 2, graph.constants[node.inputs[1]] != nil else { break }
            }
            end += 1
        }
        return start ..< end
    }

    /// Runs on its own `Thread`, not the cooperative pool: occupying a pool thread for seconds would starve every other task in the process.
    public func compile(_ graph: ComputeGraph) async throws(EngineError) -> any CompiledGraph {
        guard graph.constantByteCount <= maximumCompiledConstantBytes else {
            throw EngineError.allocationTooLarge(
                requested: graph.constantByteCount, limit: maximumCompiledConstantBytes)
        }
        let context = self.context
        let limit = capabilities.maxAllocationBytes
        let resident = (context.workingSetBytes * 90) / 100
        let coveredNodes = 0 ..< graph.nodes.count
        // Read here, on the caller's task: the thread below inherits no task-local value, and a plan knob a caller set
        // would otherwise reach nothing, so that an A/B race compiled one plan twice.
        let knobs = MetalPlanKnobs.current
        let outcome: Result<MetalGraphProgram, EngineError> = await withCheckedContinuation {
            continuation in
            let thread = Thread {
                continuation.resume(
                    returning: knobs.apply {
                        Result { () throws(EngineError) in
                            try MetalGraphProgram.build(
                                graph, context: context, allocationLimit: limit,
                                residentLimit: resident)
                        }
                    })
            }
            thread.name = "basalt.metal.compile"
            thread.qualityOfService = .userInitiated
            thread.start()
        }
        return MetalCompiledGraph(
            program: try outcome.get(), context: context, coveredNodes: coveredNodes,
            dispatchOverheadSeconds: Self.submissionSeconds)
    }
}

/// The task-local knobs that shape a compiled plan, read on one task and re-established on another.
struct MetalPlanKnobs: Sendable {
    let replicatesNormalisation: Bool
    let foldsProjectionBias: Bool
    let fusesDecodeAttention: Bool
    let fusesSwiGLUProjection: Bool
    let fusesGatedNorm: Bool
    let fusesPostNormAdd: Bool
    let q4KBlockFoldPays: Bool
    let q6KBlockFoldPays: Bool
    let mlxFourBitRowsPerSimdgroup: Int
    let readsPackedWeights: Bool?
    let packedTileRows: Int?
    let projectsTwoPositionsByGEMV: Bool
    let savesStateAfterFirstToken: Bool

    static var current: MetalPlanKnobs {
        MetalPlanKnobs(
            replicatesNormalisation: MetalGraphFusion.replicatesNormalisation,
            foldsProjectionBias: MetalGraphFusion.foldsProjectionBias,
            fusesDecodeAttention: MetalGraphFusion.fusesDecodeAttention,
            fusesSwiGLUProjection: MetalGraphFusion.fusesSwiGLUProjection,
            fusesGatedNorm: MetalGraphFusion.fusesGatedNorm,
            fusesPostNormAdd: MetalGraphFusion.fusesPostNormAdd,
            q4KBlockFoldPays: MetalKernel.q4KBlockFoldPays,
            q6KBlockFoldPays: MetalKernel.q6KBlockFoldPays,
            mlxFourBitRowsPerSimdgroup: MetalKernel.mlxFourBitRowsPerSimdgroup,
            readsPackedWeights: MetalKernel.readsPackedWeights,
            packedTileRows: MetalKernel.packedTileRows,
            projectsTwoPositionsByGEMV: MetalKernel.projectsTwoPositionsByGEMV,
            savesStateAfterFirstToken: MetalKernel.savesStateAfterFirstToken)
    }

    /// Runs `body` with every knob bound as it was where `current` was read.
    func apply<Result>(_ body: () -> Result) -> Result {
        applyFusion { applyKernels(body) }
    }

    /// The ``MetalGraphFusion`` half: which folds the plan takes.
    private func applyFusion<Result>(_ body: () -> Result) -> Result {
        MetalGraphFusion.$replicatesNormalisation.withValue(replicatesNormalisation) {
            MetalGraphFusion.$foldsProjectionBias.withValue(foldsProjectionBias) {
                MetalGraphFusion.$fusesDecodeAttention.withValue(fusesDecodeAttention) {
                    MetalGraphFusion.$fusesSwiGLUProjection.withValue(fusesSwiGLUProjection) {
                        MetalGraphFusion.$fusesGatedNorm.withValue(fusesGatedNorm) {
                            MetalGraphFusion.$fusesPostNormAdd.withValue(fusesPostNormAdd, operation: body)
                        }
                    }
                }
            }
        }
    }

    /// The ``MetalKernel`` half: which kernel and geometry each launch takes.
    private func applyKernels<Result>(_ body: () -> Result) -> Result {
        MetalKernel.$q4KBlockFoldPays.withValue(q4KBlockFoldPays) {
            MetalKernel.$q6KBlockFoldPays.withValue(q6KBlockFoldPays) {
                MetalKernel.$mlxFourBitRowsPerSimdgroup.withValue(mlxFourBitRowsPerSimdgroup) {
                    MetalKernel.$readsPackedWeights.withValue(readsPackedWeights) {
                        MetalKernel.$packedTileRows.withValue(packedTileRows) {
                            MetalKernel.$projectsTwoPositionsByGEMV.withValue(projectsTwoPositionsByGEMV) {
                                MetalKernel.$savesStateAfterFirstToken.withValue(
                                    savesStateAfterFirstToken, operation: body)
                            }
                        }
                    }
                }
            }
        }
    }
}
