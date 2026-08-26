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
        for index in (producer + 1)..<steps.count {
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
            case .attention: kind = "attention"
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

    /// Whether `step` is a plain `rms_norm` whose every consumer is a GEMV, and
    /// who those consumers are.
    ///
    /// The shape both normalisation transforms below recognise, factored out so
    /// that the two differ only in what they then do with it — which is the
    /// comparison the suite is making.
    private static func normalisedProjections(
        at index: Int, of steps: [MetalGraphStep]
    ) -> (produced: MetalGraphStep.Source, consumers: [Int])? {
        let step = steps[index]
        guard case .norm = step.payload, step.kernel == .fixed(.rmsNorm),
            let produced = step.writes.first, step.writes.count == 1
        else { return nil }
        let found = consumers(of: produced, producedAt: index, in: steps)
        guard !found.isEmpty,
            found.allSatisfy({
                if case .gemv = steps[$0].payload { return true } else { return false }
            })
        else { return nil }
        return (produced, found)
    }

    /// Replicates every plain `rms_norm` into the projections that read it.
    private static func foldNorms(_ steps: [MetalGraphStep]) -> [MetalGraphStep] {
        var reads = steps.map(\.reads)
        var dropped = Set<Int>()
        for index in steps.indices {
            guard let (produced, found) = normalisedProjections(at: index, of: steps) else {
                continue
            }
            dropped.insert(index)
            for consumer in found {
                reads[consumer] = reads[consumer].filter { $0 != produced } + steps[index].reads
            }
        }
        return steps.indices.filter { !dropped.contains($0) }
            .map { synthetic(from: steps[$0], reads: reads[$0], writes: steps[$0].writes) }
    }

    /// Moves every plain `rms_norm` into the *first* projection that reads it,
    /// which stores the normalised row for the others to read unchanged.
    ///
    /// **The alternative to twelve kernels, priced rather than argued.** A
    /// normalising variant of a GEMV has to reproduce `rms_norm`'s 256-lane
    /// reduction exactly, and there are twelve GEMVs; one launch that normalises
    /// once and hands the row to its siblings needs a single reduction and a
    /// single new kernel. What it does not do is remove the barrier, and this is
    /// where that is measured instead of asserted.
    private static func foldNormsIntoFirstReader(
        _ steps: [MetalGraphStep]
    ) -> [MetalGraphStep] {
        var reads = steps.map(\.reads)
        var writes = steps.map(\.writes)
        var dropped = Set<Int>()
        for index in steps.indices {
            guard let (produced, found) = normalisedProjections(at: index, of: steps),
                let first = found.first
            else { continue }
            dropped.insert(index)
            // The first reader gains the normalisation's operands and its
            // destination. Every other reader is untouched: it reads the same
            // slot it always read, from a launch that now stands where the
            // normalisation used to.
            reads[first] = reads[first].filter { $0 != produced } + steps[index].reads
            writes[first] = writes[first] + [produced]
        }
        return steps.indices.filter { !dropped.contains($0) }
            .map { synthetic(from: steps[$0], reads: reads[$0], writes: writes[$0]) }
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
    /// group. Only the last row reaches it, and it reaches it without the query
    /// rotation — which is why that fold is not in the tree: thirty launches,
    /// two kernels, and not one barrier.
    @Test("what a decode step would cost under each remaining fold")
    func decodePricing() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let cases: [(name: String, steps: Int, groups: Int, transform: ([MetalGraphStep]) -> [MetalGraphStep])] = [
            ("baseline (key rotation already folded)", 422, 302, { $0 }),
            ("+ query rotation into the reduction", 392, 302,
                { Self.foldRopes($0, into: ["attention"]) }),
            ("+ normalisation into its projections", 361, 241, { Self.foldNorms($0) }),
            ("+ both", 331, 241,
                { Self.foldNorms(Self.foldRopes($0, into: ["attention"])) }),
        ]
        for (name, steps, groups, transform) in cases {
            let derived = try derive(backend: backend, tokenCount: 1, transform)
            print("[pricing] decode  \(derived.steps) steps in \(derived.groups) groups  — \(name)")
            #expect(derived.steps == steps, "launches under \(name)")
            #expect(derived.groups == groups, "groups under \(name)")
        }
    }

    /// What the cheap spelling of the normalisation fold is worth, which is the
    /// launches and none of the barriers.
    ///
    /// **The whole reason twelve kernels get written.** A normalising GEMV must
    /// reproduce `rms_norm`'s 256-lane, 8-simdgroup reduction exactly, and there
    /// are twelve GEMVs to give one to — ten packings and two dense. The obvious
    /// way out is to keep one reduction: let the *first* projection normalise and
    /// store the row, and let its siblings read it as they always did. One new
    /// kernel instead of twelve.
    ///
    /// It removes the same 61 launches and **one** barrier of the 61, and the
    /// reason is visible in ``MetalGraphBuilder/groups(of:)``: a value one launch
    /// writes and two others read is a read-against-write, so the siblings are cut
    /// into the next group exactly as they were cut off from the normalisation
    /// before. The group that used to hold `rms_norm` alone now holds the query
    /// projection alone. Nothing moved but a name.
    ///
    /// The single barrier it does win is the region's *tail* normalisation, which
    /// has one reader — the head projection — so "the first reader" and "every
    /// reader" are the same launch there and the two spellings agree. Sixty
    /// block normalisations have two or three readers and keep their barrier.
    ///
    /// **302 → 301 against a break-even of ~254.** Only replicating the reduction
    /// into every reader — so that no launch in the trio writes anything another
    /// reads — empties the boundary, and that is the row above.
    @Test("normalising in the first projection saves the launches and one barrier")
    func sharedNormalisationPricing() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let shared = try derive(backend: backend, tokenCount: 1, Self.foldNormsIntoFirstReader)
        let replicated = try derive(backend: backend, tokenCount: 1, Self.foldNorms)
        print(
            "[pricing] decode  \(shared.steps) steps in \(shared.groups) groups"
                + "  — normalisation into its first reader only")
        #expect(shared.steps == replicated.steps, "both spellings remove the same launches")
        #expect(shared.steps == 361)
        #expect(shared.groups == 301)
        // The whole difference, stated as the difference: sixty block
        // normalisations' worth of barrier, which is what reaches the break-even.
        #expect(shared.groups - replicated.groups == 60)
    }

    /// The same for a prompt chunk, where the normalisation fold does not apply.
    ///
    /// A chunk's projections are tiled GEMMs, and the fold that replicates a
    /// normalisation into its readers is a GEMV epilogue — so it matches
    /// nothing here, and this records that rather than leaving it to be
    /// rediscovered. The query rotation is likewise inert: a chunk runs the
    /// flash kernel, which is one launch where the split form is three.
    @Test("a prompt chunk is unmoved by both remaining folds")
    func prefillPricing() throws {
        guard let backend = MetalFixtures.backend() else { return }
        let baseline = try derive(backend: backend, tokenCount: 8) { $0 }
        #expect(baseline.steps == 362)
        #expect(baseline.groups == 272)
        let folded = try derive(backend: backend, tokenCount: 8) {
            Self.foldNorms(Self.foldRopes($0, into: ["attention"]))
        }
        print("[pricing] prefill \(folded.steps) steps in \(folded.groups) groups — both folds")
        #expect(folded.steps == baseline.steps)
        #expect(folded.groups == baseline.groups)
    }
}
