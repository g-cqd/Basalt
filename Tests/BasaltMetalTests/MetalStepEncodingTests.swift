import BasaltBackends
import BasaltCore
import Testing

@testable import BasaltMetal

/// What a compiled region actually says to the encoder, against what it would
/// say if it repeated itself.
///
/// **The invariant is not "fewer calls"; it is that the state machine ends up in
/// the same place.** A compute encoder keeps a pipeline selected and a buffer
/// bound until something replaces it, so a step may skip a call *only* when the
/// state it wants is already the state it would set. Getting that wrong does not
/// throw — it runs a kernel against the buffer another kernel left behind, which
/// produces fluent output. So the check here replays the reduced encoding and
/// asserts it reaches the same bindings and the same pipeline at every step as
/// the full one would.
///
/// **The replay models `setBytes` as a binding, and that is the whole reason it
/// is written out rather than asserted at a summary level.** A constant does not
/// go to a table of its own: it puts a scratch allocation in the buffer table at
/// the index it is given. The first version of ``MetalStepEncoding`` did not
/// model that, and the indices genuinely collide — a projection's constant goes
/// to index 3 and the attention reduction's partials buffer is bound at index 3
/// — so from the second block onwards a reduction read whatever the projection
/// before it had left behind. Every full-model output stayed byte-identical to
/// llama.cpp; it was the fixtures with an awkward geometry that caught it.
@Suite("Incremental encoding")
struct MetalStepEncodingTests {
    /// A decode step and a prompt chunk, because they lower to different
    /// kernels at different indices and only one of the two collides.
    private static let widths = [1, 24]

    /// The program of a whole step for a llama-shaped model at `tokenCount`.
    private func steps(layers: Int, tokenCount: Int = 1) async throws -> MetalGraphProgram? {
        guard let backend = MetalFixtures.backend() else { return nil }
        var fixture = GraphFixtures(
            width: 32, heads: 4, keyValueHeads: 2, headDimension: 8, feedForward: 12,
            layers: layers)
        fixture.fill()
        let weights = try fixture.build()
        let support = try ArchitectureSupport(of: weights)
        let graph = try DecodeGraph.lower(
            of: weights, support: support, layerCount: layers,
            outputNorm: "output_norm.weight",
            head: tokenCount == 1 ? "output.weight" : nil, tokenCount: tokenCount)
        return (try await backend.compile(graph) as? MetalCompiledGraph)?.program
    }

    /// The bindings step `index` issues.
    private func encodingBindings(
        _ program: MetalGraphProgram, _ index: Int
    ) -> [MetalGraphStep.Binding] {
        program.encodings[index].bindings
    }

    @Test(arguments: widths)
    func `replaying the reduced encoding reaches the state the full one would`(
        tokenCount: Int
    ) async throws {
        guard let program = try await steps(layers: 4, tokenCount: tokenCount) else { return }
        var reduced: [Int: MetalGraphStep.Source] = [:]
        var full: [Int: MetalGraphStep.Source] = [:]
        var selected: MetalGraphStep.Kernel?
        var scratch: MetalGraphStep.Scratch = .none
        for (index, step) in program.steps.enumerated() {
            for binding in encodingBindings(program, index) { reduced[binding.index] = binding.source }
            for binding in step.bindings { full[binding.index] = binding.source }
            if program.encodings[index].selectsPipeline { selected = step.kernel }
            if program.encodings[index].setsScratch { scratch = step.scratch }
            // Every buffer this step reads must be bound to what it named, and
            // the pipeline in force must be the one it asked for.
            for binding in step.bindings {
                #expect(
                    reduced[binding.index] == binding.source,
                    "step \(index) reads a stale binding at index \(binding.index)")
            }
            #expect(selected == step.kernel, "step \(index) runs under another kernel")
            if step.scratch != .none {
                #expect(scratch == step.scratch, "step \(index) runs on another scratch length")
            }
            // And then the constant lands, in the same table, evicting whatever
            // was at its index — on both sides, because both sides set it.
            for at in step.constantIndices {
                reduced[at] = nil
                full[at] = nil
            }
            #expect(reduced == full, "step \(index) leaves the encoder in another state")
        }
    }

    @Test(arguments: widths)
    func `a region repeats itself, and the repetition is what is removed`(
        tokenCount: Int
    ) async throws {
        guard let program = try await steps(layers: 4, tokenCount: tokenCount) else { return }
        let stated = program.steps.reduce(0) { $0 + $1.bindings.count }
        let issued = program.encodings.reduce(0) { $0 + $1.bindings.count }
        let pipelines = program.encodings.filter(\.selectsPipeline).count
        // Worth doing at all: a region that never repeated itself would gain
        // nothing here, and this one does. Measured on the 30-block model this
        // engine is benchmarked against, the reduction is 1657 bindings to 1447
        // and 452 pipeline selections to 332 — 0.95 ms of host encode a token
        // to 0.89.
        #expect(issued < stated)
        #expect(pipelines < program.steps.count)
        // And the first step can skip nothing, because nothing precedes it.
        #expect(program.encodings.first?.bindings.count == program.steps.first?.bindings.count)
        #expect(program.encodings.first?.selectsPipeline == true)
    }
}
