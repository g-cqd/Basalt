import BasaltCore

/// The order a region's launches are encoded in, and the proof that it is one.
///
/// Sound iff every conflicting pair (one writes what the other reads or writes) keeps emission order, and no group holds a conflicting pair — checked rather than argued, since a wrong order does not crash, it produces fluent, wrong text.
enum MetalGraphSchedule {
    /// One reason an order or a grouping cannot be honoured.
    enum Objection: Sendable, Equatable, CustomStringConvertible {
        case notAPermutation(order: Int, steps: Int)
        case conflictReordered(emitted: Int, then: Int)
        /// Two conflicting steps share a group, so they may run at once.
        case conflictInsideGroup(Int, Int)
        case groupsDoNotTile(covered: Int, steps: Int)

        var description: String {
            switch self {
                case .notAPermutation(let order, let steps):
                    "the schedule has \(order) entries for \(steps) steps"
                case .conflictReordered(let emitted, let then):
                    "step \(emitted) was emitted before step \(then) and they conflict, and the "
                        + "schedule runs them the other way round — the later one would read a "
                        + "buffer before the launch that fills it"
                case .conflictInsideGroup(let first, let second):
                    "steps \(first) and \(second) conflict and share a group, so they would race"
                case .groupsDoNotTile(let covered, let steps):
                    "the groups cover \(covered) of \(steps) steps"
            }
        }
    }

    /// `steps` reordered so mutually independent launches meet; a step's level is one past the last writer of anything it reads, and one past every reader since that write for anything it writes (a step that both reads and writes a slot appears only in `MetalGraphStep/writes`, so the two passes don't double-count).
    private struct SlotKey: Hashable {
        let source: MetalGraphStep.Source
        /// Sequence index for cache planes; slice index (`-1` for whole buffer) for `.buffer`.
        let lane: Int
    }

    private static func key(for source: MetalGraphStep.Source, step: MetalGraphStep) -> SlotKey {
        switch source {
            case .buffer: SlotKey(source: source, lane: step.slice ?? -1)
            default: SlotKey(source: source, lane: step.sequenceIndex)
        }
    }

    static func levelled(_ steps: [MetalGraphStep]) -> [Int] {
        var afterWrite: [SlotKey: Int] = [:]
        var afterRead: [SlotKey: Int] = [:]
        // Also track the latest writer/reader across ANY slice of a `.buffer`, so whole-buffer accesses wait for all
        // slices and sliced accesses wait for whole-buffer accesses.
        var anyWrite: [MetalGraphStep.Source: Int] = [:]
        var anyRead: [MetalGraphStep.Source: Int] = [:]
        var level = [Int](repeating: 0, count: steps.count)
        for (index, step) in steps.enumerated() {
            var at = 0
            for source in step.reads {
                let k = key(for: source, step: step)
                at = Swift.max(at, afterWrite[k] ?? 0)
                if case .buffer = source {
                    if step.slice == nil {
                        at = Swift.max(at, anyWrite[source] ?? 0)
                    } else {
                        at = Swift.max(at, afterWrite[SlotKey(source: source, lane: -1)] ?? 0)
                    }
                }
            }
            for source in step.writes {
                let k = key(for: source, step: step)
                at = Swift.max(at, afterWrite[k] ?? 0, afterRead[k] ?? 0)
                if case .buffer = source {
                    if step.slice == nil {
                        at = Swift.max(at, anyWrite[source] ?? 0, anyRead[source] ?? 0)
                    } else {
                        let whole = SlotKey(source: source, lane: -1)
                        at = Swift.max(at, afterWrite[whole] ?? 0, afterRead[whole] ?? 0)
                    }
                }
            }
            level[index] = at
            for source in step.reads {
                let k = key(for: source, step: step)
                afterRead[k] = Swift.max(afterRead[k] ?? 0, at + 1)
                if case .buffer = source { anyRead[source] = Swift.max(anyRead[source] ?? 0, at + 1) }
            }
            for source in step.writes {
                let k = key(for: source, step: step)
                afterWrite[k] = at + 1
                afterRead[k] = 0
                if case .buffer = source {
                    anyWrite[source] = Swift.max(anyWrite[source] ?? 0, at + 1)
                    if step.slice == nil { anyRead[source] = 0 }
                }
            }
        }
        return steps.indices.sorted {
            level[$0] == level[$1] ? $0 < $1 : level[$0] < level[$1]
        }
    }

    static func objections(
        to order: [Int], of steps: [MetalGraphStep], cut groups: [Range<Int>]
    ) -> [Objection] {
        guard order.count == steps.count, Set(order) == Set(steps.indices) else {
            return [.notAPermutation(order: order.count, steps: steps.count)]
        }
        var found: [Objection] = []
        let covered = groups.reduce(0) { $0 + $1.count }
        if covered != order.count || groups.first?.lowerBound != 0
            || groups.last?.upperBound != order.count
        {
            found.append(.groupsDoNotTile(covered: covered, steps: order.count))
        }
        for (index, group) in groups.enumerated()
        where index > 0 && group.lowerBound != groups[index - 1].upperBound {
            found.append(.groupsDoNotTile(covered: covered, steps: order.count))
        }

        var position = [Int](repeating: 0, count: order.count)
        for (slot, step) in order.enumerated() { position[step] = slot }
        func conflict(_ first: Int, _ second: Int) -> Bool {
            steps[first].conflicts(with: steps[second])
        }
        for first in steps.indices {
            for second in (first + 1) ..< steps.count where conflict(first, second) {
                if position[first] > position[second] {
                    found.append(.conflictReordered(emitted: first, then: second))
                }
            }
        }
        for group in groups {
            for first in group {
                for second in group where second > first {
                    if conflict(order[first], order[second]) {
                        found.append(.conflictInsideGroup(order[first], order[second]))
                    }
                }
            }
        }
        return found
    }
}
