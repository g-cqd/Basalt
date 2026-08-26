import BasaltCore

/// The order a region's launches are encoded in, and the proof that it is one.
///
/// **The steps arrive in dependency order and that is not the same as a good
/// one.** ``MetalGraphBuilder/groups(of:)`` cuts the list greedily wherever two
/// adjacent steps conflict, which removes the ~450 implicit barriers a serial
/// encoder would insert and leaves the ones the graph really needs — but only
/// the ones a *left-to-right* pass can see. A block emits its query projection,
/// then the bias that reads it, then the key projection, then the bias that
/// reads *that*: three mutually independent projections separated by three
/// dependent adds, and greedy makes five groups of it where four suffice and,
/// worse, dispatches the three projections in three different groups. Measured
/// on `mlx-qwen`, those three groups move 0.58 MB between them and cost 73 µs
/// of a 353 µs block, because a projection of 28 threadgroups reaches 19 GB/s
/// against a roof of 62.
///
/// So the steps are sorted by **as-soon-as-possible level** instead: a step's
/// level is one more than the deepest level of anything it conflicts with, and
/// steps sharing a level share a group. That is the classic list schedule and it
/// is optimal for the thing being minimised — the number of levels is exactly
/// the length of the longest chain of conflicts, which is the fewest groups any
/// order of these steps can have.
///
/// ### The case above no longer arises, and this stays anyway
///
/// **Those three bias adds are now folded into the projections that produce
/// them**, so the emission order they interleaved is `q`, `k`, `v` with nothing
/// between — which greedy cuts into one group without help. See
/// ``MetalGraphFusion/Fold/Kind/biasedProjection``. Measured on every checkpoint
/// of the comparison set at 800 cached positions, the lowering's own order cut
/// greedily and this schedule now reach the *same* group count:
///
///     mlx-qwen               314 groups greedy before the fold, 242 after, 242 here
///     Qwen2.5-0.5B Q8_0      265 before, 193 after, 193 here
///     SmolLM2 Q4_0/Q5_K_M    301 either way, before and after
///
/// So this pass currently buys nothing on any model this engine is measured on,
/// and it is kept for two reasons that are not sentiment. It is a *proof* rather
/// than a heuristic — the objections below are checked on every compilation, so
/// it cannot be the thing that breaks — and the property it guarantees is about
/// the graph rather than about the lowering: a shape whose emission order does
/// interleave conflicting steps gets the minimum here without anyone noticing
/// that it needed to. What changed is that the *known* such shape was removed
/// one level up, which is the better place to remove it: a fold takes the launch
/// as well as the group, and this could only ever take the group.
///
/// ### Why this is checked rather than argued
///
/// A reordering that gets a dependency wrong does not crash and does not fail a
/// shape check. It produces fluent text, which is the failure this codebase is
/// organised against — see ``MetalGraphFusion/Objection``, whose reasoning this
/// follows deliberately. The rules below are not trusted to be right; the result
/// is checked against the four things any sound schedule satisfies, and
/// ``MetalGraphProgram`` refuses one that does not.
///
/// **What makes an order sound, stated once.** Two steps commute exactly when
/// they do not conflict — neither writes what the other reads or writes. So an
/// order is sound if and only if every *conflicting* pair keeps the relative
/// order it was emitted in, and a grouping is sound if and only if no group
/// holds a conflicting pair. Nothing else about the emission order is load
/// bearing, and nothing here relies on anything else.
enum MetalGraphSchedule {
    /// One reason an order or a grouping cannot be honoured.
    enum Objection: Sendable, Equatable, CustomStringConvertible {
        /// The order is not a permutation of the region's steps.
        case notAPermutation(order: Int, steps: Int)
        /// Two conflicting steps swapped places. **The one that produces fluent
        /// text**, and the reason this list exists.
        case conflictReordered(emitted: Int, then: Int)
        /// Two conflicting steps share a group, so they may run at once.
        case conflictInsideGroup(Int, Int)
        /// The groups do not tile the step list in order.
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

    /// `steps` reordered so that mutually independent launches meet.
    ///
    /// The level walk is one pass and keeps, per buffer slot, the level a step
    /// touching it may first take: one past the last writer for anything that
    /// reads it, and one past every reader since that write for anything that
    /// writes it. A step that reads *and* writes a slot appears only in
    /// ``MetalGraphStep/writes``, which is why the two cases are not exclusive.
    ///
    /// Ties are broken by emission index, so the result is deterministic and a
    /// region that had nothing to gain is returned unchanged.
    ///
    /// - Returns: emission indices, in the order they should be encoded.
    /// - Complexity: O(*steps* · *bindings*).
    static func levelled(_ steps: [MetalGraphStep]) -> [Int] {
        var afterWrite: [MetalGraphStep.Source: Int] = [:]
        var afterRead: [MetalGraphStep.Source: Int] = [:]
        var level = [Int](repeating: 0, count: steps.count)
        for (index, step) in steps.enumerated() {
            var at = 0
            for source in step.reads { at = Swift.max(at, afterWrite[source] ?? 0) }
            for source in step.writes {
                at = Swift.max(at, afterWrite[source] ?? 0, afterRead[source] ?? 0)
            }
            level[index] = at
            for source in step.reads {
                afterRead[source] = Swift.max(afterRead[source] ?? 0, at + 1)
            }
            for source in step.writes {
                afterWrite[source] = at + 1
                afterRead[source] = 0
            }
        }
        return steps.indices.sorted {
            level[$0] == level[$1] ? $0 < $1 : level[$0] < level[$1]
        }
    }

    /// Everything wrong with running `steps` in `order`, cut into `groups`, or
    /// an empty array.
    ///
    /// Every objection is returned rather than the first, for the reason
    /// ``MetalGraphFusion/objections(against:readers:)`` gives: the useful
    /// diagnostic is which pairs disagreed, not which one the walk reached.
    ///
    /// - Parameters:
    ///   - order: emission indices in encode order.
    ///   - groups: ranges into `order`, taken in order.
    /// - Complexity: O(*steps*²) in the worst case, once per compilation. The
    ///   comparison itself is over at most six bindings a side.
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
        let reads = steps.map { Set($0.reads) }
        let writes = steps.map { Set($0.writes) }
        func conflict(_ first: Int, _ second: Int) -> Bool {
            !writes[first].isDisjoint(with: reads[second])
                || !writes[first].isDisjoint(with: writes[second])
                || !reads[first].isDisjoint(with: writes[second])
        }
        for first in steps.indices {
            for second in (first + 1)..<steps.count where conflict(first, second) {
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
