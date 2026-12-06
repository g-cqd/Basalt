import BasaltBackends
import BasaltCore
import Foundation
import Testing

@testable import BasaltMetal

/// A plan knob flipped by a task-local must reach the compile, which runs on a `Thread` of its own.
///
/// A `Thread` does not inherit task-local values. Unless `compile` carries them across, every A/B race that flips
/// one around a compile (the bias fold, the normalisation fold, the MLX row count, the `q4_K` and `q6_K` folds)
/// compiles the same plan twice and reports two measurements of one thing. Each knob is checked by the step
/// count of a region compiled through the backend, with the knob each way.
@Suite("Plan knobs reach the compile thread")
struct MetalCompileKnobTests {
    /// A decode step of a small dense model whose query, key and value projections carry biases, so that the bias fold
    /// and the normalisation fold each change how many launches the region has.
    private func graph() throws -> ComputeGraph {
        var fixture = GraphFixtures(
            width: 24, heads: 4, keyValueHeads: 2, headDimension: 6, feedForward: 14, layers: 2)
        fixture.fill(attentionBiases: true)
        let weights = try fixture.build(storage: .float16)
        return try DecodeGraph.lower(
            of: weights, support: try ArchitectureSupport(of: weights), layerCount: 2,
            outputNorm: "output_norm.weight", head: "output.weight")
    }

    private func steps(_ backend: MetalBackend, _ graph: ComputeGraph) async throws -> Int {
        let compiled = try await backend.compile(graph)
        return try #require(compiled as? MetalCompiledGraph).stepCount
    }

    @Test
    func `the bias fold, switched off by a task-local, is off in the compiled region`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let graph = try graph()
        let folded = try await MetalGraphFusion.$foldsProjectionBias.withValue(true) {
            try await steps(backend, graph)
        }
        let apart = try await MetalGraphFusion.$foldsProjectionBias.withValue(false) {
            try await steps(backend, graph)
        }
        #expect(apart > folded, "folded \(folded) launches, unfolded \(apart)")
    }

    @Test
    func `the normalisation fold, switched off by a task-local, is off in the compiled region`()
        async throws
    {
        guard let backend = MetalFixtures.backend() else { return }
        let graph = try graph()
        let folded = try await MetalGraphFusion.$replicatesNormalisation.withValue(true) {
            try await steps(backend, graph)
        }
        let apart = try await MetalGraphFusion.$replicatesNormalisation.withValue(false) {
            try await steps(backend, graph)
        }
        #expect(apart != folded, "both arms compiled \(folded) launches")
    }

    /// Two launches a block: the fixture's fp16 gate and up projections have a SwiGLU twin.
    @Test
    func `the SwiGLU fold, switched off by a task-local, is off in the compiled region`() async throws {
        guard let backend = MetalFixtures.backend() else { return }
        let graph = try graph()
        let folded = try await MetalGraphFusion.$fusesSwiGLUProjection.withValue(true) {
            try await steps(backend, graph)
        }
        let apart = try await MetalGraphFusion.$fusesSwiGLUProjection.withValue(false) {
            try await steps(backend, graph)
        }
        #expect(apart == folded + 2 * 2, "folded \(folded) launches, unfolded \(apart)")
    }
}

extension MetalCompileKnobTests {
    /// The knobs bound here, carried to a plain `Thread` by `MetalPlanKnobs` and read back there.
    private func readBackOnAThread() async -> MetalPlanKnobs {
        let knobs = MetalPlanKnobs.current
        return await withCheckedContinuation { continuation in
            Thread {
                continuation.resume(returning: knobs.apply { MetalPlanKnobs.current })
            }
            .start()
        }
    }

    /// Every knob `MetalPlanKnobs` carries, read back on a plain `Thread` after `apply`, as the compile reads them.
    @Test
    func `every knob is re-established on another thread`() async throws {
        let read = await MetalGraphFusion.$foldsProjectionBias.withValue(false) {
            await MetalGraphFusion.$replicatesNormalisation.withValue(false) {
                await MetalGraphFusion.$fusesDecodeAttention.withValue(false) {
                    await MetalGraphFusion.$fusesSwiGLUProjection.withValue(false) {
                        await MetalKernel.$q4KBlockFoldPays.withValue(true) {
                            await MetalKernel.$q6KBlockFoldPays.withValue(false) {
                                await MetalKernel.$mlxFourBitRowsPerSimdgroup.withValue(4) {
                                    await MetalKernel.$readsPackedWeights.withValue(true) {
                                        await MetalKernel.$packedTileRows.withValue(128) {
                                            await readBackOnAThread()
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        #expect(!read.foldsProjectionBias)
        #expect(!read.replicatesNormalisation)
        #expect(!read.fusesDecodeAttention)
        #expect(!read.fusesSwiGLUProjection)
        #expect(read.q4KBlockFoldPays)
        #expect(!read.q6KBlockFoldPays)
        #expect(read.mlxFourBitRowsPerSimdgroup == 4)
        #expect(read.readsPackedWeights == true)
        #expect(read.packedTileRows == 128)
    }
}
