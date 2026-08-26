import BasaltCore

/// What makes a fusion plan unsafe, stated once, checked before anything is
/// emitted.
///
/// **This is the price of dropping adjacency, and it is why the price is worth
/// paying.** While a fold could only join `nodes[i]` to `nodes[i+1]`, its safety
/// was an argument you could hold in your head: the second node's operands were
/// the first node's output and things older than it, so nothing could be read
/// before it was written. A fold that names arbitrary indices has no such
/// argument, and the failure it can produce is the worst kind this backend has —
/// a launch that reads a buffer before the launch that fills it, which does not
/// crash and does not fail a shape check. It produces fluent text.
///
/// So the argument is written down as four things a plan must satisfy, and
/// ``MetalGraphProgram`` refuses a plan that does not. The rules in
/// `MetalGraphFusion+Rules.swift` are not trusted to be right; they are checked.
/// A test can therefore hand this a plan no recogniser would build and see it
/// rejected by name, which is how the mechanism is tested without going through
/// any of the wins it was built for.
extension MetalGraphFusion {
    /// One reason a plan cannot be honoured.
    enum Objection: Sendable, Equatable, CustomStringConvertible {
        /// The plan has an action for a node the graph does not have, or is
        /// missing one.
        case wrongLength(actions: Int, nodes: Int)
        /// A fold at `index` claims a different node as its host.
        case hostIsElsewhere(index: Int, host: Int)
        /// A fold names a node outside the graph.
        case absorbedOutOfRange(host: Int, node: Int)
        /// A fold absorbs itself.
        case absorbedItsHost(host: Int)
        /// A fold's absorbed nodes are not in graph order, or repeat.
        case absorbedOutOfOrder(host: Int)
        /// Two folds claim the same node, and at least one of them claims it
        /// exclusively.
        ///
        /// **Relaxed for ``Fold/replicates``, and only for it.** Two launches
        /// that each *recompute* a node are fine — that is the whole shape of
        /// ``Fold/Kind/normalisedProjection`` — while two launches that each
        /// claim to have *moved* it means one of them is not computing what it
        /// says it is.
        case absorbedTwice(node: Int, by: Int, and: Int)
        /// A fold absorbs a node the plan did not mark as folded.
        case absorbedButNotFolded(node: Int, host: Int)
        /// A node is marked folded and no fold claims it, so nothing emits it.
        case foldedByNobody(node: Int)
        /// An absorbed node reads a value that is not written where the fold
        /// stands. **The one that produces fluent text**, and the reason this
        /// list exists.
        case operandNotYetWritten(host: Int, node: Int, operand: String)
        /// A fold drops a value that is not written inside it.
        case droppedFromOutside(host: Int, value: String)
        /// A fold drops a value something outside the fold reads, or that the
        /// region hands back.
        case droppedButStillRead(host: Int, value: String)

        var description: String {
            switch self {
            case .wrongLength(let actions, let nodes):
                "the plan has \(actions) actions for \(nodes) nodes"
            case .hostIsElsewhere(let index, let host):
                "the fold at node \(index) names node \(host) as its host"
            case .absorbedOutOfRange(let host, let node):
                "the fold at node \(host) absorbs node \(node), which the graph does not have"
            case .absorbedItsHost(let host):
                "the fold at node \(host) absorbs itself"
            case .absorbedOutOfOrder(let host):
                "the fold at node \(host) does not name what it absorbs in graph order"
            case .absorbedTwice(let node, let first, let second):
                "node \(node) is absorbed by both node \(first) and node \(second)"
            case .absorbedButNotFolded(let node, let host):
                "node \(host) absorbs node \(node), which the plan still emits on its own"
            case .foldedByNobody(let node):
                "node \(node) is marked folded and no fold computes it"
            case .operandNotYetWritten(let host, let node, let operand):
                "node \(host) computes node \(node), which reads \(operand) — written after "
                    + "node \(host), so the fused launch would read it before it exists"
            case .droppedFromOutside(let host, let value):
                "the fold at node \(host) drops \(value), which it does not write"
            case .droppedButStillRead(let host, let value):
                "the fold at node \(host) drops \(value), which is read outside the fold"
            }
        }
    }

    /// Everything wrong with this plan, or an empty array.
    ///
    /// Every objection is returned rather than the first, because a plan is
    /// built by a set of independent recognisers and the useful diagnostic is
    /// which of them disagreed — not which one the walk happened to reach.
    ///
    /// - Complexity: O(*nodes* · *operands*).
    func objections(against graph: ComputeGraph, readers: MetalValueReaders) -> [Objection] {
        guard actions.count == graph.nodes.count else {
            return [.wrongLength(actions: actions.count, nodes: graph.nodes.count)]
        }
        var found: [Objection] = []
        var claimedBy: [Int: (host: Int, replicated: Bool)] = [:]
        // Which hosts share each node, needed before any drop can be judged: a
        // replicating fold's dropped value is private to *all* of them together
        // and to none of them alone.
        let replicatedBy = replication()
        for (index, action) in actions.enumerated() {
            guard case .fused(let fold) = action else { continue }
            found += structure(of: fold, at: index, in: graph, claimedBy: &claimedBy)
            found += availability(of: fold, in: graph, readers: readers)
            found += drops(of: fold, in: graph, readers: readers, replicatedBy: replicatedBy)
        }
        for (index, action) in actions.enumerated()
        where action == .folded && claimedBy[index] == nil {
            found.append(.foldedByNobody(node: index))
        }
        return found
    }

    /// The hosts of every replicating fold, by the node they share.
    ///
    /// - Complexity: O(*nodes* · *absorbed*).
    private func replication() -> [Int: Set<Int>] {
        var shared: [Int: Set<Int>] = [:]
        for action in actions {
            guard case .fused(let fold) = action, fold.replicates else { continue }
            for node in fold.absorbed { shared[node, default: []].insert(fold.host) }
        }
        return shared
    }

    /// That the fold names nodes this graph has, exactly once each, and that the
    /// plan agrees they are folded.
    ///
    /// - Complexity: O(*absorbed*).
    private func structure(
        of fold: Fold, at index: Int, in graph: ComputeGraph,
        claimedBy: inout [Int: (host: Int, replicated: Bool)]
    ) -> [Objection] {
        var found: [Objection] = []
        if fold.host != index { found.append(.hostIsElsewhere(index: index, host: fold.host)) }
        var previous = -1
        for node in fold.absorbed {
            guard graph.nodes.indices.contains(node) else {
                found.append(.absorbedOutOfRange(host: index, node: node))
                continue
            }
            if node == fold.host { found.append(.absorbedItsHost(host: index)) }
            if node <= previous { found.append(.absorbedOutOfOrder(host: index)) }
            previous = node
            if let earlier = claimedBy[node] {
                // Two launches that each *recompute* a node are what a
                // replicating fold is; two that each claim to have moved it are
                // a plan where one of them is wrong. Either claim being
                // exclusive is enough to object.
                if !earlier.replicated || !fold.replicates {
                    found.append(.absorbedTwice(node: node, by: earlier.host, and: index))
                }
            } else {
                claimedBy[node] = (index, fold.replicates)
            }
            if actions[node] != .folded {
                found.append(.absorbedButNotFolded(node: node, host: index))
            }
        }
        return found
    }

    /// That every operand of every node in the fold is written before the fold
    /// runs, or by the fold itself, earlier in its own order.
    ///
    /// - Complexity: O(*absorbed* · *operands*).
    private func availability(
        of fold: Fold, in graph: ComputeGraph, readers: MetalValueReaders
    ) -> [Objection] {
        var found: [Objection] = []
        var written: Set<String> = []
        for node in fold.covered {
            guard graph.nodes.indices.contains(node) else { continue }
            for operand in graph.nodes[node].inputs {
                // A constant or a region input exists before any node runs, and
                // has no producer to compare against.
                guard let producer = readers.producer(of: operand) else { continue }
                guard producer >= fold.host, !written.contains(operand) else { continue }
                found.append(
                    .operandNotYetWritten(host: fold.host, node: node, operand: operand))
            }
            written.insert(graph.nodes[node].output.name)
        }
        return found
    }

    /// That every value the fold stops writing belongs to it and is wanted by
    /// nobody else.
    ///
    /// - Parameter replicatedBy: the hosts sharing each replicated node. A
    ///   replicating fold's dropped value is read by *every* launch that
    ///   recomputes it, so "inside" is the union of them — a normalisation folded
    ///   into two of its three projections would leave the third reading a value
    ///   nothing writes, and that is what this catches.
    /// - Complexity: O(*dropped* · *readers*).
    private func drops(
        of fold: Fold, in graph: ComputeGraph, readers: MetalValueReaders,
        replicatedBy: [Int: Set<Int>]
    ) -> [Objection] {
        var found: [Objection] = []
        var inside = Set(fold.covered)
        for node in fold.absorbed { inside.formUnion(replicatedBy[node] ?? []) }
        let produced = Set(
            fold.covered.compactMap { graph.nodes.indices.contains($0) ? $0 : nil }
                .map { graph.nodes[$0].output.name })
        for value in fold.dropped {
            if !produced.contains(value) {
                found.append(.droppedFromOutside(host: fold.host, value: value))
            }
            if !readers.isPrivate(value, to: inside) {
                found.append(.droppedButStillRead(host: fold.host, value: value))
            }
        }
        return found
    }
}
