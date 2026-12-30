import BasaltCore
import Metal

/// Buffer pool for activations: a slot returns to the pool only after the node that reads it is emitted, and this assumes dispatches run in emitted order — `MetalGraphProgram/groups` barriers over buffer slots, not value names, because that's the real dependency once buffers are shared.
extension MetalGraphBuilder {
    /// Where each node's work is actually encoded: its own position, or the position of the fold that computes it.
    // A folded node's operands must be charged to its host's position — a backward fold (rotatedAppend) would otherwise free a buffer still in use, with no crash to catch it.
    // Takes the maximum host, not the last one seen, since a replicated normalisation is read by the last projection sharing it.
    private static func emissionIndices(of fusion: MetalGraphFusion, count: Int) -> [Int] {
        var emitter = Array(0 ..< count)
        var claimed = [Bool](repeating: false, count: count)
        for (index, action) in fusion.actions.enumerated() {
            guard case .fused(let fold) = action else { continue }
            for absorbed in fold.absorbed where absorbed < count {
                emitter[absorbed] = claimed[absorbed] ? Swift.max(emitter[absorbed], index) : index
                claimed[absorbed] = true
            }
        }
        return emitter
    }

    /// The level each emitted node sits at, and the level each value stops being read at.
    // A value a fold drops must stay invisible here — treating a replicated fold's output as real once made this walk compute levels backwards from the truth.
    private static func levels(
        of graph: ComputeGraph, fusion: MetalGraphFusion
    ) -> (node: [Int], release: [String: Int]) {
        var available: [String: Int] = [:]
        var node = [Int](repeating: 0, count: graph.nodes.count)
        var release: [String: Int] = [:]
        for index in graph.nodes.indices {
            let covered: [Int]
            var hidden: Set<String> = []
            switch fusion.actions[index] {
                case .folded: continue
                case .emit: covered = [index]
                case .fused(let fold):
                    covered = fold.covered
                    hidden = Set(fold.dropped)
            }
            let members = covered.filter { graph.nodes.indices.contains($0) }
            var at = 0
            for member in members {
                for operand in graph.nodes[member].inputs where !hidden.contains(operand) {
                    at = Swift.max(at, available[operand] ?? 0)
                }
            }
            node[index] = at
            for member in members {
                let name = graph.nodes[member].output.name
                guard !hidden.contains(name) else { continue }
                available[name] = Swift.max(available[name] ?? 0, at + 1)
            }
            for member in members {
                for operand in graph.nodes[member].inputs where !hidden.contains(operand) {
                    release[operand] = Swift.max(release[operand] ?? 0, at)
                }
            }
        }
        return (node, release)
    }

    mutating func planLifetimes(of graph: ComputeGraph, fusion: MetalGraphFusion) {
        let levelling = Self.levels(of: graph, fusion: fusion)
        nodeLevels = levelling.node
        releaseLevels = levelling.release
        let emitter = Self.emissionIndices(of: fusion, count: graph.nodes.count)
        var last: [String: Int] = [:]
        for (index, node) in graph.nodes.enumerated() {
            // Largest, not last seen: a backward-folded node's operand is read where its host stands.
            for operand in node.inputs {
                last[operand] = Swift.max(last[operand] ?? -1, emitter[index])
            }
        }
        for value in graph.inputs { last.removeValue(forKey: value.name) }
        for value in graph.outputs { last.removeValue(forKey: value.name) }

        let runEnd = Self.runEnds(of: graph, fusion: fusion)
        var dead = [[String]](repeating: [], count: graph.nodes.count)
        for name in last.keys.sorted() {
            guard let index = last[name] else { continue }
            dead[runEnd[index]].append(name)
        }
        deadAfter = dead
    }

    /// For each node, the last node of the run it belongs to.
    private static func runEnds(of graph: ComputeGraph, fusion: MetalGraphFusion) -> [Int] {
        var ends = [Int](repeating: 0, count: graph.nodes.count)
        var start = 0
        var written: Set<String> = []
        for (index, node) in graph.nodes.enumerated() {
            let folded = fusion.actions[index] == .folded
            if !folded, index > start, node.inputs.contains(where: written.contains) {
                for earlier in start ..< index { ends[earlier] = index - 1 }
                start = index
                written = []
            }
            written.insert(node.output.name)
        }
        for earlier in start ..< graph.nodes.count { ends[earlier] = graph.nodes.count - 1 }
        return ends
    }

    /// A buffer of at least `byteCount`, recycled where one is free (smallest-fit, not first-fit).
    mutating func take(byteCount: Int) throws(EngineError) -> Int {
        let bytes = Swift.max(byteCount, 1)
        var best: (position: Int, slot: Int, length: Int)?
        for (position, entry) in free.enumerated() where entry.level < level {
            let length = buffers[entry.slot].buffer.length
            guard length >= bytes else { continue }
            if best == nil || length < (best?.length ?? .max) {
                best = (position, entry.slot, length)
            }
        }
        if let best {
            free.remove(at: best.position)
            return best.slot
        }
        guard bytes <= allocationLimit else {
            throw EngineError.allocationTooLarge(requested: bytes, limit: allocationLimit)
        }
        let box: MetalBufferBox
        if sharesActivationPool {
            guard
                let pooled = context.sharedActivationBuffer(
                    byteCount: bytes, excluding: &claimedSharedActivations)
            else {
                throw EngineError.allocationTooLarge(requested: bytes, limit: allocationLimit)
            }
            box = pooled
        } else {
            guard let buffer = context.emptyBuffer(byteCount: bytes) else {
                throw EngineError.allocationTooLarge(requested: bytes, limit: allocationLimit)
            }
            box = MetalBufferBox(buffer)
        }
        activationByteCount += bytes
        guard activationByteCount + residentByteCount <= residentLimit else {
            throw EngineError.allocationTooLarge(
                requested: activationByteCount + residentByteCount, limit: residentLimit)
        }
        buffers.append(box)
        return buffers.count - 1
    }

    /// Returns `slot` to the pool, tagged with the level its last reader ran at.
    mutating func give(_ slot: Int, releasedAt level: Int) {
        // Double-freeing a slot would silently alias two live values — the one failure this file can't detect downstream.
        guard !free.contains(where: { $0.slot == slot }) else { return }
        free.append((slot: slot, level: level))
    }

    /// Returns the buffers of every value node `index` was the last to read.
    // Called after the node emits — calling before would let its own output alias an operand it still needs.
    mutating func recycle(after index: Int) {
        guard index < deadAfter.count else { return }
        for name in deadAfter[index] {
            guard let slot = slots[name] else { continue }
            give(slot, releasedAt: releaseLevels[name] ?? 0)
        }
    }
}
