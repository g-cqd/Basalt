import BasaltCore
import Foundation
import Metal

/// Attributing a region's device time to the kinds of work it does.
///
/// **The instrument is dispatch removal, not body removal, and the difference
/// is the whole reason this file exists.** The obvious way to price a kernel is
/// to empty it and re-measure. It does not work: a kernel whose stores are
/// deleted is a kernel whose loads are dead, and the shader compiler is entitled
/// to hoist them out of the loop, sink them, or drop them entirely — so the
/// difference that comes back is the cost of a kernel nobody wrote. Removing the
/// *dispatch* has no such freedom. The kernel is unchanged, the pipeline is
/// unchanged, and the thing that stops happening is exactly the thing that was
/// counted.
///
/// **The barriers, and why they stay by default.** A step that is gone does not
/// force a barrier either, so the fusion-shaped question — "what does this region
/// cost if this work is not in it" — wants the survivors re-cut into runs. That
/// is available and it is not the default, because dropping a whole category can
/// leave a run of hundreds of mutually independent kernels and the number that
/// comes back is then a measurement of an arrangement no region would ever
/// encode. The default keeps the region's own boundaries, which prices the
/// dispatches and understates the fusion by the barriers alone — a term worth
/// microseconds against a prompt chunk's milliseconds, and worth having
/// separately at a decode step, where it is the whole argument.
///
/// **What comes back is wrong on purpose.** A region missing its rotations
/// computes nonsense, and nothing here writes an output or moves the cache's
/// ring on. This is an instrument; ``MetalCompiledGraph/execute(inputs:outputs:cache:)``
/// is the contract.
extension MetalCompiledGraph {
    /// Mean device seconds for a submission of this region with `omitted` left
    /// out, over `iterations` submissions.
    ///
    /// The buffers are left holding whatever the last real execution wrote, so
    /// a caller that runs ``execute(inputs:outputs:cache:)`` once first is
    /// timing this arithmetic over realistic magnitudes rather than over the
    /// zeroes a fresh allocation carries — which matters wherever a denormal
    /// would be produced.
    ///
    /// - Parameters:
    ///   - omitted: categories whose dispatches are not encoded.
    ///   - cache: the same cache the region was last executed against. Its ring
    ///     is read and not advanced, so every iteration attends over the same
    ///     positions.
    ///   - regrouping: whether the surviving steps are re-cut into runs. `false`
    ///     keeps the region's own boundaries and prices the dispatches alone;
    ///     `true` also credits the barriers the removed steps were forcing,
    ///     which is what a fusion actually removes — and which can put hundreds
    ///     of kernels into one concurrent group, so it is not the default.
    /// - Returns: the GPU's own clock, `gpuEndTime - gpuStartTime`, averaged.
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` when
    ///   the queue refuses an encoder or a submission reports a failure.
    /// - Complexity: `iterations` submissions of O(*steps*) host work each.
    func probeDeviceSeconds(
        omitting omitted: Set<MetalGraphStep.Category>, cache: MetalKeyValueCache?,
        iterations: Int = 8, regrouping: Bool = false
    ) throws(EngineError) -> Double {
        let steps = program.steps
        let keep = { (index: Int) in !omitted.contains(steps[index].category) }
        let kept = program.steps.indices.filter(keep)
        guard !kept.isEmpty, iterations > 0 else { return 0 }
        let runs =
            regrouping
            ? Self.runs(of: kept, in: program)
            : program.groups.map { Array($0.filter(keep)) }.filter { !$0.isEmpty }
        let plans = try plan(over: cache)
        patch(plans: plans, capacity: UInt32(cache?.shape.capacity ?? 0))
        // **Every step states everything.** The region's own plan is
        // incremental — a step omits what the step before it left bound — and
        // that reduction is sound only because the step before really ran. Encode
        // a subset against it and a surviving kernel inherits bindings from a
        // dispatch that never happened; what was measured then was a region
        // reading a projection's weights as its attention partials, which is how
        // dropping the projections came back as a submission the driver aborted
        // rather than as a number.
        let complete = MetalStepEncoding.plan(
            steps, context: context, buffers: program.buffers,
            constants: program.constantOffsets, eliding: false)

        var total = 0.0
        let residency = Residency(cache)
        for _ in 0..<iterations {
            guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
                let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
            else {
                throw refusal("the queue refused a command encoder for a probe")
            }
            for (position, run) in runs.enumerated() {
                for index in run { encode(index, on: encoder, residency: residency, using: complete) }
                if position + 1 < runs.count { encoder.memoryBarrier(scope: .buffers) }
            }
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            if let error = commands.error {
                throw refusal("a probe submission failed: \(error.localizedDescription)")
            }
            total += Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0)
        }
        return total / Double(iterations)
    }

    /// Groups this region *would* have if it held only `kept`.
    ///
    /// The same greedy cut ``MetalGraphBuilder/groups(of:)`` makes, over a
    /// subsequence. Written out again rather than reached through that function
    /// because it works over the region's own step indices: the encoder needs
    /// them to find each step's resolved bindings, and re-indexing a filtered
    /// copy would lose the correspondence.
    ///
    /// - Complexity: O(*kept* · *bindings*).
    private static func runs(of kept: [Int], in program: MetalGraphProgram) -> [[Int]] {
        var runs: [[Int]] = []
        var current: [Int] = []
        var reads: Set<MetalGraphStep.Source> = []
        var writes: Set<MetalGraphStep.Source> = []
        for index in kept {
            let step = program.steps[index]
            let stepWrites = Set(step.writes)
            let stepReads = Set(step.reads)
            let conflicts =
                !stepWrites.isDisjoint(with: reads) || !stepWrites.isDisjoint(with: writes)
                || !stepReads.isDisjoint(with: writes)
            if conflicts, !current.isEmpty {
                runs.append(current)
                current = []
                reads = []
                writes = []
            }
            current.append(index)
            reads.formUnion(stepReads)
            writes.formUnion(stepWrites)
        }
        if !current.isEmpty { runs.append(current) }
        return runs
    }
}
