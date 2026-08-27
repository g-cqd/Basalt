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
    /// How a probe states the ordering between two groups.
    ///
    /// **The shipping choice is `.scoped`, and this exists to say what the other
    /// two are worth.** `.none` computes nonsense and prices the whole schedule;
    /// `.resources` is the one alternative Metal offers that nobody here had
    /// measured — a barrier naming only the buffers the ending group wrote,
    /// rather than every buffer the encoder has ever seen.
    enum Ordering: String, Sendable, CaseIterable {
        /// `memoryBarrier(scope: .buffers)`, which is what ``submit`` encodes.
        case scoped
        /// `memoryBarrier(resources:)` over exactly what the ending group wrote.
        case resources
        /// Nothing at all. Wrong on purpose: the perfect-overlap floor.
        case none
        /// The same steps in the order the lowering emitted them, cut greedily —
        /// this region's own predecessor, before ``MetalGraphSchedule``. Sound,
        /// and encoded here so the schedule is raced rather than asserted.
        case emitted
    }

    /// Minimum device seconds for this region under each of `orderings`, raced
    /// pass by pass, and the group count each one encodes.
    ///
    /// **Interleaved and reported as minima**, for the reason `GPURoof` states:
    /// two consecutive windows of this machine differ by more than the effects
    /// being looked for, and every source of contamination is one-sided.
    ///
    /// **Every arm encodes the complete plan, including the one that ships with
    /// the elided one.** The elision is a host-side saving and the arms here
    /// differ only in their grouping and their barrier; giving one of them fewer
    /// encoder calls than the others would put a second variable in the race.
    ///
    /// - Returns: one minimum and one group count per entry of `orderings`.
    /// - Complexity: `passes` submissions per ordering.
    func raceOrderings(
        _ orderings: [Ordering], cache: MetalKeyValueCache?, passes: Int = 9, warm: Int = 2
    ) throws(EngineError) -> [(seconds: Double, groups: Int)] {
        let plans = try plan(over: cache)
        patch(plans: plans, capacity: UInt32(cache?.shape.capacity ?? 0))
        let complete = MetalStepEncoding.plan(
            program.steps, context: context, buffers: program.buffers,
            constants: program.constantOffsets, eliding: false)
        let residency = Residency(cache)
        let scheduled = program.groups.map(Array.init)
        // The lowering's own order, recovered by undoing the schedule, cut by
        // the same greedy rule ``MetalGraphBuilder/groups(of:)`` applies.
        let emitted = Self.runs(
            of: program.steps.indices.sorted {
                program.emissionOrder[$0] < program.emissionOrder[$1]
            }, in: program)
        func runs(_ ordering: Ordering) -> [[Int]] {
            ordering == .emitted ? emitted : scheduled
        }
        let written = scheduled.map { group in
            Self.resources(writtenBy: group, in: program, residency: residency)
        }
        var best = [Double](repeating: .infinity, count: orderings.count)
        for pass in 0..<(passes + warm) {
            for (arm, ordering) in orderings.enumerated() {
                guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
                    let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
                else {
                    throw refusal("the queue refused a command encoder for a probe")
                }
                let cut = runs(ordering)
                for (position, group) in cut.enumerated() {
                    for index in group {
                        encode(index, on: encoder, residency: residency, using: complete)
                    }
                    guard position + 1 < cut.count else { continue }
                    switch ordering {
                    case .scoped, .emitted: encoder.memoryBarrier(scope: .buffers)
                    case .resources:
                        if !written[position].isEmpty {
                            encoder.memoryBarrier(resources: written[position])
                        }
                    case .none: break
                    }
                }
                encoder.endEncoding()
                commands.commit()
                commands.waitUntilCompleted()
                if let error = commands.error {
                    throw refusal("a probe submission failed: \(error.localizedDescription)")
                }
                if pass >= warm {
                    best[arm] = Swift.min(
                        best[arm], Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0))
                }
            }
        }
        return orderings.enumerated().map { (best[$0.offset], runs($0.element).count) }
    }

    /// Minimum device seconds for this region with each of `dropping`'s barrier
    /// sets left out, raced pass by pass.
    ///
    /// **The schedule term is not spread evenly over the boundaries, and this is
    /// what says where it is.** ``raceOrderings(_:cache:passes:warm:)`` prices
    /// every barrier against none of them and divides, which gives a *mean* —
    /// 6.2 µs on `mlx-qwen`. That mean is the wrong number to plan with: a
    /// barrier drains whatever is in flight, so one standing after a group of
    /// six threadgroups cannot cost what one standing after a hundred and fifty
    /// does, and a fold aimed at the cheap one buys a fraction of what the
    /// arithmetic promised. Folding the three bias adds away removed 24 of 265
    /// boundaries — 9% of them — and moved the region by about 1%.
    ///
    /// So a caller names a *class* of boundary, gets every instance of it
    /// dropped at once, and reads the difference. A region is twenty-four
    /// identical blocks, so one boundary per block is twenty-four of them
    /// together, which is the smallest quantity this machine will resolve.
    ///
    /// **What comes back is the barrier and the overlap together, on purpose.**
    /// A dropped barrier does not merely stop costing; it also lets the two
    /// groups it separated run at once. That sum is what merging the two levels
    /// would actually be worth, which is the question a fold is asking, and it
    /// is why this is the right instrument for it rather than an overstatement.
    ///
    /// Wrong on purpose in the same way ``Ordering/none`` is: a region missing a
    /// barrier reads buffers before the launches that fill them.
    ///
    /// **The region is encoded `repeats` times into one submission, and that is
    /// the difference between this reading something and reading noise.** A
    /// class of boundary is twenty-four instances of about six microseconds
    /// against a seven-millisecond region — two parts in a thousand, where two
    /// consecutive minima of this machine differ by ten. More passes do not fix
    /// that: a minimum converges on the floor slowly and both arms have their
    /// own. Encoding the whole group list eight times multiplies the *effect* by
    /// eight while the submission's own overhead stays where it was, and at
    /// twenty-one passes that is enough to put every class above zero.
    ///
    /// The repeats compute nonsense on top of nonsense — the ring does not
    /// advance and each pass overwrites the last — which this probe was already
    /// doing, and every arm is repeated identically.
    ///
    /// - Parameter dropping: one set of group indices per arm; the barrier that
    ///   would follow each named group is not encoded. An empty set is the
    ///   control, and callers should include one.
    /// - Returns: seconds for the whole submission, `repeats` regions and all.
    /// - Complexity: `passes` submissions of `repeats` regions per arm.
    func raceBoundaries(
        dropping: [Set<Int>], cache: MetalKeyValueCache?, passes: Int = 21, warm: Int = 2,
        repeats: Int = 8
    ) throws(EngineError) -> [Double] {
        let plans = try plan(over: cache)
        patch(plans: plans, capacity: UInt32(cache?.shape.capacity ?? 0))
        let complete = MetalStepEncoding.plan(
            program.steps, context: context, buffers: program.buffers,
            constants: program.constantOffsets, eliding: false)
        let residency = Residency(cache)
        let groups = program.groups
        var best = [Double](repeating: .infinity, count: dropping.count)
        for pass in 0..<(passes + warm) {
            for (arm, omitted) in dropping.enumerated() {
                guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
                    let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
                else {
                    throw refusal("the queue refused a command encoder for a probe")
                }
                for repetition in 0..<Swift.max(repeats, 1) {
                    for (position, group) in groups.enumerated() {
                        for index in group {
                            encode(index, on: encoder, residency: residency, using: complete)
                        }
                        // The join between two repetitions keeps its barrier
                        // whatever the arm says, so an arm that drops the last
                        // group's boundary is not also dropping a barrier the
                        // control has.
                        guard position + 1 < groups.count else { continue }
                        guard !omitted.contains(position) else { continue }
                        encoder.memoryBarrier(scope: .buffers)
                    }
                    if repetition + 1 < Swift.max(repeats, 1) {
                        encoder.memoryBarrier(scope: .buffers)
                    }
                }
                encoder.endEncoding()
                commands.commit()
                commands.waitUntilCompleted()
                if let error = commands.error {
                    throw refusal("a probe submission failed: \(error.localizedDescription)")
                }
                if pass >= warm {
                    best[arm] = Swift.min(
                        best[arm], Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0))
                }
            }
        }
        return best
    }

    /// Device seconds for each of `iterations` submissions, every one of them
    /// holding `repeats` copies of this region with `omitted`'s dispatches left
    /// out.
    ///
    /// **This exists to be metered, and the replication is the whole method.**
    /// The only instrument on this machine that counts *bytes* is IOReport's
    /// `PMP` / `DRAM Bandwidth` group, and it is whole-SoC over a window: what
    /// comes back is this region's traffic plus the host's plus every other
    /// process's, with no way to separate them inside one reading. Sweeping the
    /// replication separates them arithmetically instead. Bytes over a
    /// submission are `constant + repeats · region`, where the constant absorbs
    /// the host encode, the command buffer, the sampler and the ambient load;
    /// the *slope* against `repeats` is the region alone, and it is what a
    /// caller reads. One window is not a measurement — but the difference
    /// between two windows that differ only in how many times the same work was
    /// encoded is one, and it is immune to everything that made the single
    /// reading a lead rather than a finding.
    ///
    /// Wrong on purpose in the same way every probe in this file is: the ring
    /// does not advance, each repetition overwrites the last, and a region
    /// missing a category reads buffers nothing filled. Bytes moved is what is
    /// being counted, and a load whose result is discarded still moves them.
    ///
    /// - Parameters:
    ///   - omitted: categories whose dispatches are not encoded. Empty is the
    ///     control.
    ///   - repeats: copies of the whole group list per submission, each
    ///     separated from the next by the same barrier the region's own
    ///     boundaries carry.
    /// - Returns: one entry per submission, in order, so a caller can take a
    ///   minimum over seconds while summing bytes over all of them.
    /// - Complexity: `iterations` submissions of `repeats` regions each.
    func probeRepeatedSeconds(
        omitting omitted: Set<MetalGraphStep.Category>, cache: MetalKeyValueCache?,
        repeats: Int, iterations: Int
    ) throws(EngineError) -> [Double] {
        let steps = program.steps
        let keep = { (index: Int) in !omitted.contains(steps[index].category) }
        let runs = program.groups.map { Array($0.filter(keep)) }.filter { !$0.isEmpty }
        guard !runs.isEmpty, iterations > 0, repeats > 0 else { return [] }
        let plans = try plan(over: cache)
        patch(plans: plans, capacity: UInt32(cache?.shape.capacity ?? 0))
        // Every step states everything, for the reason
        // ``probeDeviceSeconds(omitting:cache:iterations:regrouping:barriers:)``
        // gives: a subset encoded against the region's own incremental plan
        // inherits bindings from dispatches that never ran.
        let complete = MetalStepEncoding.plan(
            steps, context: context, buffers: program.buffers,
            constants: program.constantOffsets, eliding: false)
        let residency = Residency(cache)
        var seconds: [Double] = []
        seconds.reserveCapacity(iterations)
        for _ in 0..<iterations {
            guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
                let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
            else {
                throw refusal("the queue refused a command encoder for a probe")
            }
            for repetition in 0..<repeats {
                for (position, run) in runs.enumerated() {
                    for index in run {
                        encode(index, on: encoder, residency: residency, using: complete)
                    }
                    if position + 1 < runs.count { encoder.memoryBarrier(scope: .buffers) }
                }
                if repetition + 1 < repeats { encoder.memoryBarrier(scope: .buffers) }
            }
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            if let error = commands.error {
                throw refusal("a probe submission failed: \(error.localizedDescription)")
            }
            seconds.append(Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0))
        }
        return seconds
    }

    /// Minimum device seconds for each of `arms`, submitted pass by pass.
    ///
    /// **Two whole regions, alternated in one window.** A build decision — a
    /// fold taken or declined, a kernel chosen — cannot be raced by
    /// ``raceOrderings(_:cache:passes:warm:)``, because it is settled before the
    /// region exists. The only honest comparison is then two compiled regions
    /// submitted alternately, which is what this does and what the indirect
    /// command buffer was judged by when it was judged properly.
    ///
    /// - Parameter arms: a region and the cache it was warmed against. Each
    ///   region is submitted with its own groups and its own barriers, exactly
    ///   as ``submit(plans:cache:)`` would.
    /// - Complexity: `passes` submissions per arm.
    static func race(
        _ arms: [(region: MetalCompiledGraph, cache: MetalKeyValueCache?)],
        passes: Int = 9, warm: Int = 2
    ) throws(EngineError) -> [Double] {
        var best = [Double](repeating: .infinity, count: arms.count)
        for pass in 0..<(passes + warm) {
            for (index, arm) in arms.enumerated() {
                let seconds = try arm.region.probeStepsSeconds(
                    arm.region.program.steps.indices, cache: arm.cache, iterations: 1,
                    grouped: true)
                if pass >= warm { best[index] = Swift.min(best[index], seconds) }
            }
        }
        return best
    }

    /// The device resources a group writes, for a barrier that names them.
    ///
    /// - Complexity: O(*steps in the group* · *writes*).
    private static func resources(
        writtenBy group: some Sequence<Int>, in program: MetalGraphProgram, residency: Residency
    ) -> [any MTLResource] {
        var seen: Set<MetalGraphStep.Source> = []
        var found: [any MTLResource] = []
        for index in group {
            for source in program.steps[index].writes where seen.insert(source).inserted {
                switch source {
                case .buffer(let slot): found.append(program.buffers[slot].buffer)
                case .cacheKeys: if let keys = residency.keys { found.append(keys) }
                case .cacheValues: if let values = residency.values { found.append(values) }
                }
            }
        }
        return found
    }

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
    ///   - barriers: whether the runs are separated at all. `false` encodes
    ///     every surviving dispatch onto one concurrent encoder with no ordering
    ///     between any of them, which computes nonsense — and which is the point:
    ///     it is the only way on this part to measure **what this region's work
    ///     would cost if every dispatch overlapped perfectly**, the floor a
    ///     scheduler is trying to reach. Nothing else here can produce that
    ///     number, because `MTLCounterSampleBuffer` is unavailable on this M1 and
    ///     a schedule cannot be simulated without per-dispatch device times.
    /// - Returns: the GPU's own clock, `gpuEndTime - gpuStartTime`, averaged.
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` when
    ///   the queue refuses an encoder or a submission reports a failure.
    /// - Complexity: `iterations` submissions of O(*steps*) host work each.
    func probeDeviceSeconds(
        omitting omitted: Set<MetalGraphStep.Category>, cache: MetalKeyValueCache?,
        iterations: Int = 8, regrouping: Bool = false, barriers: Bool = true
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
                if barriers, position + 1 < runs.count { encoder.memoryBarrier(scope: .buffers) }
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

    /// Minimum device seconds for a submission holding only `indices`, over
    /// `iterations` submissions.
    ///
    /// **The unit of the schedule question, priced one at a time.** Removing a
    /// category says what a category costs; it cannot say what *one group* costs,
    /// and a group is what a barrier separates. Encoding a single group alone
    /// gives the cost the machine pays for it starting from empty — dispatch
    /// ramp included, which is exactly the term under investigation — and the sum
    /// of those against the whole region's own time says how much the barriers
    /// between them are worth.
    ///
    /// Minima rather than a mean because the contamination is one-sided: nothing
    /// finishes faster than the hardware allows. A group is microseconds, so a
    /// single scheduling hiccup dominates a mean of eight.
    ///
    /// - Parameters:
    ///   - indices: steps to encode, in this order. Callers pass one of
    ///     ``MetalGraphProgram/groups``.
    ///   - grouped: whether the region's own barriers are put back between the
    ///     groups the indices fall in. `false` — the default, and what a group
    ///     census wants — encodes them all concurrently.
    /// - Complexity: `iterations` submissions of O(*indices*) host work each.
    func probeStepsSeconds(
        _ indices: some Sequence<Int>, cache: MetalKeyValueCache?, iterations: Int = 8,
        grouped: Bool = false
    ) throws(EngineError) -> Double {
        let kept = Array(indices)
        guard !kept.isEmpty, iterations > 0 else { return 0 }
        let plans = try plan(over: cache)
        patch(plans: plans, capacity: UInt32(cache?.shape.capacity ?? 0))
        let complete = MetalStepEncoding.plan(
            program.steps, context: context, buffers: program.buffers,
            constants: program.constantOffsets, eliding: false)
        let residency = Residency(cache)
        let held = Set(kept)
        let runs =
            grouped
            ? program.groups.map { $0.filter(held.contains) }.filter { !$0.isEmpty } : [kept]
        var best = Double.infinity
        for _ in 0..<iterations {
            guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
                let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
            else {
                throw refusal("the queue refused a command encoder for a probe")
            }
            for (position, run) in runs.enumerated() {
                for index in run {
                    encode(index, on: encoder, residency: residency, using: complete)
                }
                if position + 1 < runs.count { encoder.memoryBarrier(scope: .buffers) }
            }
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            if let error = commands.error {
                throw refusal("a probe submission failed: \(error.localizedDescription)")
            }
            best = Swift.min(best, Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0))
        }
        return best
    }

    /// Minimum device seconds for a submission that encodes nothing.
    ///
    /// Every ``probeStepsSeconds(_:cache:iterations:)`` reading carries this,
    /// because `gpuEndTime - gpuStartTime` is not zero for an empty command
    /// buffer and a group costs microseconds. Subtracting it is what makes a sum
    /// over 265 groups comparable with the region's own single submission.
    ///
    /// - Complexity: `iterations` submissions.
    func probeEmptySeconds(iterations: Int = 32) throws(EngineError) -> Double {
        var best = Double.infinity
        for _ in 0..<iterations {
            guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
                let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
            else {
                throw refusal("the queue refused a command encoder for a probe")
            }
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            best = Swift.min(best, Swift.max(commands.gpuEndTime - commands.gpuStartTime, 0))
        }
        return best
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
