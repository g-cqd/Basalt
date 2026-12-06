import BasaltBackends
import BasaltCore
import Foundation
import Metal
import Testing

@testable import BasaltMetal

/// What a fold would be worth, priced before anybody writes a kernel for it.
///
/// **A fold costs a kernel and buys a number, and the number is knowable
/// first.** ``MetalGraphProgram/groups`` is a pure function of what each step
/// reads and writes, so the group count a fold would produce can be had by
/// transforming this region's own step list — deleting the launch, moving its
/// reads onto whatever absorbs it — and re-running the *real*
/// ``MetalGraphBuilder/groups(of:)`` over the result. No shader, no dispatch, no
/// clock.
///
/// **It is not a model of the grouping; it is the grouping.** What is modelled
/// is only the transform, and the check that the model is right is that a fold
/// built afterwards lands on the figure predicted here. The key rotation folding
/// into the cache append was priced at 422 launches in 302 groups by this suite
/// before ``MetalGraphFusion/Fold/Kind/rotatedAppend`` existed, and
/// ``MetalDispatchCensusTests`` now measures exactly that.
///
/// ### Why it earns a place rather than being deleted with the spike
///
/// It caught an inversion that would have cost a whole pass. The two rotations
/// in a block were priced in the plan this work started from at "query into the
/// reduction: −30 groups; key into the append: 0, take it only if it is nearly
/// free". The truth is the other way round and this suite is what showed it:
/// the query fold removes a launch and **no** barrier, and the key fold removes
/// thirty. Building to the plan as written would have reached 271 groups against
/// a break-even near 254, and the indirect command buffer would have lost a
/// third time.
///
/// It then decided a second question the same way. A normalisation folded into
/// the projections that read it can be *moved* into the first of them, which
/// needs one new kernel, or *copied* into all of them, which needs twelve — one
/// per GEMV, each reproducing a 256-lane reduction exactly. Priced here before
/// either existed: 361 launches in **301** groups moved, 361 in **241** copied.
/// The barrier is the whole point of the fold, so twelve kernels it was.
///
/// The remaining candidates are priced here as assertions so that the next fold
/// starts from an integer rather than a hypothesis.
@Suite("What each remaining fold is worth")
struct MetalFoldPricingTests {
    /// The same step with new reads and writes.
    ///
    /// The kernel and payload are *kept*, so that one transform's output is
    /// still recognisable to the next — which is what lets the folds compose.
    private static func synthetic(
        from step: MetalGraphStep, reads: [MetalGraphStep.Source],
        writes: [MetalGraphStep.Source]
    ) -> MetalGraphStep {
        MetalGraphStep(
            kernel: step.kernel,
            bindings: (reads + writes).enumerated().map { MetalGraphStep.Binding($1, at: $0) },
            payload: step.payload,
            payloadIndex: step.payloadIndex,
            threadgroups: step.threadgroups,
            writes: writes)
    }

    /// Readers of `slot` between `producer` and whatever next overwrites it.
    ///
    /// Scoped that way because the grouping works over buffer *slots*, which the
    /// builder recycles: the same slot carries a different value later in the
    /// region, and every one of those readers would otherwise look like a reader
    /// of this one.
    private static func consumers(
        of slot: MetalGraphStep.Source, producedAt producer: Int, in steps: [MetalGraphStep]
    ) -> [Int] {
        var found: [Int] = []
        for index in (producer + 1) ..< steps.count {
            if steps[index].reads.contains(slot) { found.append(index) }
            if steps[index].writes.contains(slot) { break }
        }
        return found
    }

    /// Folds every rope step into the single step that consumes its output,
    /// when that consumer is the cache append or the attention reduction.
    private static func foldRopes(
        _ steps: [MetalGraphStep], into kinds: Set<String>
    ) -> [MetalGraphStep] {
        var reads = steps.map(\.reads)
        var writes = steps.map(\.writes)
        var dropped = Set<Int>()
        for (index, step) in steps.enumerated() {
            guard case .rope = step.payload, let produced = step.writes.first else { continue }
            let found = consumers(of: produced, producedAt: index, in: steps)
            guard found.count == 1, let consumer = found.first else { continue }
            let kind: String
            switch steps[consumer].kernel {
                case .cacheAppend: kind = "append"
                case .attentionSplit, .attentionFusedDecode, .attentionFusedDecodeSplit:
                    kind = "attention"
                default: kind = "other"
            }
            guard kinds.contains(kind) else { continue }
            dropped.insert(index)
            reads[consumer] = reads[consumer].filter { $0 != produced } + step.reads
            writes[consumer] = writes[consumer].filter { $0 != produced }
        }
        return steps.indices.filter { !dropped.contains($0) }
            .map { synthetic(from: steps[$0], reads: reads[$0], writes: writes[$0]) }
    }

    /// Folds each elementwise step fed by exactly two GEMVs it alone reads into one launch reading what both read.
    private static func foldSwiGLUPairs(_ steps: [MetalGraphStep]) -> [MetalGraphStep] {
        var reads = steps.map(\.reads)
        var dropped = Set<Int>()
        for (index, step) in steps.enumerated() {
            guard case .fixed(.elementwise) = step.kernel, step.reads.count == 2 else { continue }
            let producers = step.reads.compactMap { slot in
                steps[..<index].lastIndex { $0.writes.contains(slot) }
            }
            guard producers.count == 2,
                producers.allSatisfy({ producer in
                    guard case .fixed(let kernel) = steps[producer].kernel,
                        kernel.rawValue.hasPrefix("gemv"),
                        let slot = steps[producer].writes.first
                    else { return false }
                    return consumers(of: slot, producedAt: producer, in: steps) == [index]
                })
            else { continue }
            dropped.formUnion(producers)
            var merged: [MetalGraphStep.Source] = []
            for slot in producers.flatMap({ steps[$0].reads }) where !merged.contains(slot) {
                merged.append(slot)
            }
            reads[index] = merged
        }
        return steps.indices.filter { !dropped.contains($0) }
            .map { synthetic(from: steps[$0], reads: reads[$0], writes: steps[$0].writes) }
    }

    private func program(
        backend: MetalBackend, layers: Int, tokenCount: Int
    ) throws -> MetalGraphProgram {
        var fixture = GraphFixtures(
            width: 576, heads: 9, keyValueHeads: 3, headDimension: 64, feedForward: 1536,
            layers: layers, pairing: .interleaved)
        fixture.fill()
        let weights = try fixture.build()
        let model = try LanguageModel(
            weights: weights,
            dispatcher: BackendDispatcher(backends: [ReferenceBackend(), backend]))
        let graph = try DecodeGraph.lower(
            of: weights, support: model.support, layerCount: layers,
            outputNorm: "output_norm.weight", head: "output.weight", tokenCount: tokenCount)
        return try MetalGraphProgram.build(
            graph, context: backend.context, allocationLimit: Int.max, residentLimit: Int.max)
    }

    /// Derives the 30-layer figure for a transform from depths three and four.
    private func derive(
        backend: MetalBackend, tokenCount: Int,
        _ transform: ([MetalGraphStep]) -> [MetalGraphStep]
    ) throws -> (steps: Int, groups: Int) {
        var counts: [(steps: Int, groups: Int)] = []
        for layers in [3, 4] {
            let steps = transform(try program(backend: backend, layers: layers, tokenCount: tokenCount).steps)
            counts.append((steps.count, MetalGraphBuilder.groups(of: steps).count))
        }
        let perBlock = (counts[1].steps - counts[0].steps, counts[1].groups - counts[0].groups)
        let head = (counts[0].steps - 3 * perBlock.0, counts[0].groups - 3 * perBlock.1)
        return (30 * perBlock.0 + head.0, 30 * perBlock.1 + head.1)
    }

    /// What a decode step would cost under each fold still on the table.
    ///
    /// The baseline is what ``MetalDispatchCensusTests`` pins, so a change there
    /// that this suite does not see is a transform that has stopped matching —
    /// which is the failure worth catching, because a stale price is worse than
    /// no price.
    ///
    /// **The break-even is ~254 groups**, from the indirect command buffer's
    /// measured 734 µs of host saving against ~2.9 µs of extra barrier per
    /// group. The baseline is now *under* it, and the one candidate left does
    /// not move it at all — thirty launches of host encode and not one barrier.
    ///
    /// ### What was priced here and has since been built
    ///
    /// Two rows have graduated off this table, and both landed on the figure it
    /// predicted, which is the check that the transforms above are the grouping
    /// rather than a model of it.
    ///
    /// - The key rotation into the cache append: priced at 422 in 302 against a
    ///   baseline of 452 in 332, and ``MetalDispatchCensusTests`` measured
    ///   exactly that.
    /// - The normalisation replicated into its projections: priced at 361 in 241
    ///   against 422 in 302, likewise measured. Its *cheap* spelling — one launch
    ///   normalising and storing the row for its siblings to read — was priced in
    ///   the same suite at 361 in **301**, sixty barriers worse, which is what
    ///   decided twelve kernels were worth writing. See
    ///   ``MetalGraphFusion/Fold/Kind/normalisedProjection``. Neither transform
    ///   survives here, because neither matches a step list that already
    ///   contains the fold: the launches they looked for are gone.
    /// - The SwiGLU pair: the gate and up GEMVs and the elementwise product
    ///   that reads both, as one launch. Priced at 211 in 151 against 271 in 181
    ///   before ``MetalGraphFusion/Fold/Kind/swiGLUProjection`` existed, and
    ///   measured at exactly that. Its transform survives here, run against the
    ///   plan with the fold switched off, so the price and the measurement are
    ///   compared on every run rather than once.
    @Test("what a decode step would cost under each remaining fold")
    func decodePricing() throws {
        guard let backend = MetalFixtures.backend() else { return }
        struct PricingCase {
            let name: String
            let steps: Int
            let groups: Int
            let transform: ([MetalGraphStep]) -> [MetalGraphStep]
        }
        // Fused decode attention absorbs Q RoPE + K RoPE + KV append into attention_fused_decode
        // (271/181 across 30 layers, down from 331/211), and the SwiGLU fold the gate and up
        // GEMVs with their elementwise product (211/151, down from 271/181).
        let fusedBaseline = try derive(backend: backend, tokenCount: 1) { $0 }
        #expect(fusedBaseline.steps == MetalDispatchCensusTests.decodeSteps)
        #expect(fusedBaseline.groups == MetalDispatchCensusTests.decodeGroups)

        let cases = [
            PricingCase(
                name: "unfused baseline (key rotation, normalisation and combine folded)",
                steps: 331, groups: 211, transform: { $0 }),
            PricingCase(
                name: "+ query rotation into the reduction",
                steps: 301, groups: 211, transform: { Self.foldRopes($0, into: ["attention"]) })
        ]
        // Graduated: priced from the plan without the fold, then measured with it.
        let swiGLU = try MetalGraphFusion.$fusesSwiGLUProjection.withValue(false) {
            try derive(backend: backend, tokenCount: 1) { Self.foldSwiGLUPairs($0) }
        }
        print("[pricing] decode  \(swiGLU.steps) steps in \(swiGLU.groups) groups  — SwiGLU pair")
        #expect(swiGLU.steps == fusedBaseline.steps)
        #expect(swiGLU.groups == fusedBaseline.groups)
        try MetalGraphFusion.$fusesSwiGLUProjection.withValue(false) {
            try MetalGraphFusion.$fusesDecodeAttention.withValue(false) {
                for item in cases {
                    let derived = try derive(backend: backend, tokenCount: 1, item.transform)
                    print(
                        "[pricing] decode  \(derived.steps) steps in \(derived.groups) groups  — \(item.name)"
                    )
                    #expect(derived.steps == item.steps, "launches under \(item.name)")
                    #expect(derived.groups == item.groups, "groups under \(item.name)")
                }
            }
        }
    }

    /// *Which* launches share a group once the key rotation is folded away.
    ///
    /// **The count is the evidence and the mechanism is the explanation, and an
    /// explanation that is never checked is how a wrong one survives.** The
    /// obvious reading of "folding the key rotation removes a barrier" is that
    /// the append and the reduction it feeds have merged. They have not, and
    /// they cannot: the append writes the cache planes and the reduction reads
    /// them, so ``MetalGraphBuilder/groups(of:)`` will always cut between them.
    ///
    /// What actually happens is one step to the left. The append used to follow
    /// the group holding both rotations, because the key rotation was in it.
    /// With that rotation folded into the append itself, the append's operands
    /// are the key projection's output and the rotation tables — all written
    /// two groups earlier — so it is free to be dispatched beside the *query*
    /// rotation, which was never anything to do with it.
    @Test("the append joins the query rotation's group when fused decode is off, and collapses to 1 launch when on")
    func appendJoinsTheQueryRotation() throws {
        guard let backend = MetalFixtures.backend() else { return }
        // Default (fusesDecodeAttention == true): both rotations + append + reduction collapse into ONE launch.
        let fusedProgram = try program(backend: backend, layers: 1, tokenCount: 1)
        let fusedSteps = fusedProgram.steps.filter {
            guard case .fusedDecodeAttention = $0.payload else { return false }
            return true
        }
        #expect(fusedSteps.count == 1)

        // With fused decode disabled: exactly one rotation survives beside the append before the reduction.
        let program = try MetalGraphFusion.$fusesDecodeAttention.withValue(false) {
            try self.program(backend: backend, layers: 1, tokenCount: 1)
        }
        func group(containing predicate: (MetalGraphStep) -> Bool) -> Int? {
            program.groups.firstIndex { range in
                range.contains { predicate(program.steps[$0]) }
            }
        }
        let append = group {
            guard case .append = $0.payload else { return false }
            return true
        }
        let rotation = group {
            guard case .rope = $0.payload else { return false }
            return true
        }
        let reduction = group {
            guard case .attention = $0.payload else { return false }
            return true
        }
        let rotations = program.steps.filter {
            guard case .rope = $0.payload else { return false }
            return true
        }
        #expect(rotations.count == 1)
        #expect(append != nil)
        #expect(append == rotation)
        #expect(reduction != nil)
        #expect(append != reduction)
    }

    /// The same for a prompt chunk, where the normalisation fold does not apply.
    ///
    /// The query rotation is inert here: a chunk runs the flash kernel, which is
    /// one launch where the split form is three, so there is no reduction for a
    /// rotation to fold into. Recorded rather than left to be rediscovered.
    @Test("a prompt chunk is unmoved by the remaining fold")
    func prefillPricing() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let baseline = try derive(backend: backend, tokenCount: 8) { $0 }
        #expect(baseline.steps == MetalDispatchCensusTests.prefillSteps)
        #expect(baseline.groups == MetalDispatchCensusTests.prefillGroups)
        let folded = try derive(backend: backend, tokenCount: 8) {
            Self.foldRopes($0, into: ["attention"])
        }
        print(
            "[pricing] prefill \(folded.steps) steps in \(folded.groups) groups — query rotation")
        #expect(folded.steps == baseline.steps)
        #expect(folded.groups == baseline.groups)
    }
}
