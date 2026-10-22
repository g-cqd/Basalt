import BasaltCore

/// What makes a fusion plan unsafe, checked before anything is emitted — an unchecked fold that reads a buffer before it's filled won't crash or fail a shape check, it just produces silently wrong output.
extension MetalGraphFusion {
    /// One reason a plan cannot be honoured.
    enum Objection: Sendable, Equatable, CustomStringConvertible {
        case wrongLength(actions: Int, nodes: Int)
        case hostIsElsewhere(index: Int, host: Int)
        case absorbedOutOfRange(host: Int, node: Int)
        case absorbedItsHost(host: Int)
        case absorbedOutOfOrder(host: Int)
        /// Relaxed only for a node both folds name in `Fold/replicated` — two launches recomputing it are fine, two claiming to have moved it are not.
        case absorbedTwice(node: Int, by: Int, and: Int)
        /// Nothing downstream would otherwise notice — this is the one direction that turns a real objection into silence.
        case replicatedButNotAbsorbed(host: Int, node: Int)
        case absorbedButNotFolded(node: Int, host: Int)
        case foldedByNobody(node: Int)
        case operandNotYetWritten(host: Int, node: Int, operand: String)
        case droppedFromOutside(host: Int, value: String)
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
                case .replicatedButNotAbsorbed(let host, let node):
                    "the fold at node \(host) says it shares node \(node) with other launches, and "
                        + "does not absorb it"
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
    func objections(against graph: ComputeGraph, readers: MetalValueReaders) -> [Objection] {
        guard actions.count == graph.nodes.count else {
            return [.wrongLength(actions: actions.count, nodes: graph.nodes.count)]
        }
        var found: [Objection] = []
        var claimedBy: [Int: (host: Int, replicated: Bool)] = [:]
        // Computed before any drop is judged: a replicating fold's dropped value is private to all its hosts together, not to any one alone.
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

    /// The hosts sharing each replicated node.
    private func replication() -> [Int: Set<Int>] {
        var shared: [Int: Set<Int>] = [:]
        for action in actions {
            guard case .fused(let fold) = action else { continue }
            for node in fold.replicated { shared[node, default: []].insert(fold.host) }
        }
        return shared
    }

    /// That the fold names nodes this graph has, exactly once each, and that the plan agrees they are folded.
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
            let shares = fold.replicated.contains(node)
            if let earlier = claimedBy[node] {
                if !earlier.replicated || !shares {
                    found.append(.absorbedTwice(node: node, by: earlier.host, and: index))
                }
            } else {
                claimedBy[node] = (index, shares)
            }
            if actions[node] != .folded {
                found.append(.absorbedButNotFolded(node: node, host: index))
            }
        }
        for node in fold.replicated.sorted() where !fold.absorbed.contains(node) {
            found.append(.replicatedButNotAbsorbed(host: index, node: node))
        }
        return found
    }

    /// That every operand of every node in the fold is written before the fold runs, or by the fold itself, earlier in its own order.
    private func availability(
        of fold: Fold, in graph: ComputeGraph, readers: MetalValueReaders
    ) -> [Objection] {
        var found: [Objection] = []
        var written: Set<String> = []
        for node in fold.covered where graph.nodes.indices.contains(node) {
            for operand in graph.nodes[node].inputs {
                // A constant or region input exists before any node runs — no producer to compare against.
                guard let producer = readers.producer(of: operand) else { continue }
                guard producer >= fold.host, !written.contains(operand) else { continue }
                found.append(
                    .operandNotYetWritten(host: fold.host, node: node, operand: operand))
            }
            written.insert(graph.nodes[node].output.name)
        }
        return found
    }

    /// That every value the fold stops writing belongs to it and is wanted by nobody else.
    // replicatedBy's hosts are unioned into "inside" — otherwise a normalisation folded into two of three projections would silently miss the third still reading the dropped value.
    private func drops(
        of fold: Fold, in graph: ComputeGraph, readers: MetalValueReaders,
        replicatedBy: [Int: Set<Int>]
    ) -> [Objection] {
        var found: [Objection] = []
        var inside = Set(fold.covered)
        for node in fold.replicated { inside.formUnion(replicatedBy[node] ?? []) }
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
