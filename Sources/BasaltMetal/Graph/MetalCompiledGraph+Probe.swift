import BasaltCore
import Foundation
import Metal

/// Every probe in this file computes wrong results on purpose — outputs are never written and the cache ring never advances — so only the timing is meaningful.
extension MetalCompiledGraph {
    /// How a probe states the ordering between two groups.
    enum Ordering: String, Sendable, CaseIterable {
        case scoped
        case resources
        case none
        case emitted
    }

    /// Minimum device seconds for this region under each of `orderings`, raced pass by pass.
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
        for pass in 0 ..< (passes + warm) {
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

    /// Minimum device seconds for this region with each arm's named group-boundary barriers in `dropping` left out, raced pass by pass.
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
        for pass in 0 ..< (passes + warm) {
            for (arm, omitted) in dropping.enumerated() {
                guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
                    let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
                else {
                    throw refusal("the queue refused a command encoder for a probe")
                }
                for repetition in 0 ..< Swift.max(repeats, 1) {
                    for (position, group) in groups.enumerated() {
                        for index in group {
                            encode(index, on: encoder, residency: residency, using: complete)
                        }
                        // Kept regardless of `omitted`: dropping it too would also drop the inter-repeat barrier, silently changing what's measured.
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

    /// Device seconds for each of `iterations` submissions, each holding `repeats` copies of this region with `omitted`'s dispatches left out.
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
        // Must use the complete (non-incremental) plan: encoding a subset against the incremental plan inherits bindings from dispatches that never ran.
        let complete = MetalStepEncoding.plan(
            steps, context: context, buffers: program.buffers,
            constants: program.constantOffsets, eliding: false)
        let residency = Residency(cache)
        var seconds: [Double] = []
        seconds.reserveCapacity(iterations)
        for _ in 0 ..< iterations {
            guard let commands = context.queue.makeCommandBufferWithUnretainedReferences(),
                let encoder = commands.makeComputeCommandEncoder(dispatchType: .concurrent)
            else {
                throw refusal("the queue refused a command encoder for a probe")
            }
            for repetition in 0 ..< repeats {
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
    static func race(
        _ arms: [(region: MetalCompiledGraph, cache: MetalKeyValueCache?)],
        passes: Int = 9, warm: Int = 2
    ) throws(EngineError) -> [Double] {
        var best = [Double](repeating: .infinity, count: arms.count)
        for pass in 0 ..< (passes + warm) {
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
                    case .recurrentConvolution:
                        if let history = residency.convolution { found.append(history) }
                    case .recurrentDelta: if let matrices = residency.delta { found.append(matrices) }
                    case .checkpointConvolution:
                        if let history = residency.savedConvolution { found.append(history) }
                    case .checkpointDelta:
                        if let matrices = residency.savedDelta { found.append(matrices) }
                }
            }
        }
        return found
    }

    /// Mean device seconds for a submission of this region with `omitted` left out, over `iterations` submissions.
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
        let complete = MetalStepEncoding.plan(
            steps, context: context, buffers: program.buffers,
            constants: program.constantOffsets, eliding: false)

        var total = 0.0
        let residency = Residency(cache)
        for _ in 0 ..< iterations {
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

    /// Minimum device seconds for a submission holding only `indices`, over `iterations` submissions.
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
        for _ in 0 ..< iterations {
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

    /// Minimum device seconds for an empty submission; `gpuEndTime - gpuStartTime` is nonzero even for an empty command buffer, so callers subtract this floor.
    func probeEmptySeconds(iterations: Int = 32) throws(EngineError) -> Double {
        var best = Double.infinity
        for _ in 0 ..< iterations {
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
