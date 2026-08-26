import BasaltCore
import Metal

/// Which activation buffer each value gets, and when one may be handed to the
/// next value that needs it.
///
/// **This used to be a deliberate non-optimisation, and the measurement that
/// justified it was about a decode step.** A whole 30-layer 576-wide model's
/// intermediates are 1.9 MB at one token, against 105 MB of weights — so giving
/// every value its own buffer cost nothing and bought immunity from a class of
/// aliasing bug that produces fluent output rather than a crash.
///
/// A region over a prompt is the same graph at five hundred times the width. The
/// same 482 values are 704 MB at 512 positions, which is no longer a rounding
/// error against anything, and it grows with the batch while the weights do not.
/// So the buffers are pooled, and the aliasing bug is kept out by construction
/// rather than by abundance:
///
/// - A buffer is returned to the pool only **after** the node whose inputs
///   include the value it holds has been emitted, so a node's output can never
///   land on top of a value that node still reads.
/// - The graph's own inputs and outputs never enter the pool at all. They are
///   written and read at the region's boundary, outside any node's lifetime.
/// - Every recycle is driven by ``lastReader``, which is computed from the graph
///   before anything is allocated. A value is recycled after the last node that
///   names it, so "recycled while still live" is not a state this can reach.
///
/// **It assumes the dispatches run in order.** That is true of the serial
/// compute encoder this backend uses, and it is why ``MetalGraphProgram/groups``
/// computes its concurrent barrier groups over *buffer slots* rather than over
/// value names: two steps that share a recycled buffer have a real dependency
/// that no value name records.
extension MetalGraphBuilder {
    /// Records, for every value, the node after which its buffer may be reused.
    ///
    /// Graph inputs and outputs are deliberately absent: an input is written by
    /// ``MetalCompiledGraph/stage(_:)`` before the first node runs and an output
    /// is read after the last one, so neither has a lifetime a node bounds.
    ///
    /// ### Not the last reader: the end of the last reader's *run*
    ///
    /// **Freeing on the last reader is correct and costs a barrier.** The
    /// dispatches do not run in order — the encoder is concurrent, and
    /// ``MetalGraphProgram/groups`` restores only the ordering the graph
    /// actually needs. So a buffer handed back the instant its last reader is
    /// emitted can be taken by the very next node, and that node then *writes*
    /// what its neighbour *reads*. That is a genuine write-after-read, the
    /// grouping is right to see it, and the barrier it inserts is one the graph
    /// never asked for.
    ///
    /// It is not hypothetical. A block's two rotations are independent — one
    /// turns the queries, the other the keys — and they were being separated by
    /// exactly this: the key rotation's destination was the buffer the query
    /// rotation was reading, freed one node earlier.
    ///
    /// So a value's buffer is released at the end of the *run* its last reader
    /// belongs to, where a run is cut the way `groups` cuts one but over value
    /// names, which no recycling can perturb. Within a run every step is then
    /// free to be co-dispatched, and across runs there is a barrier anyway, so
    /// the buffer costs nothing to hold that long.
    ///
    /// The cost is bounded and small: a run is a handful of nodes, so this
    /// holds at most a few more buffers live at once than the last-reader rule
    /// did — against a pool whose reason for existing is the 704 MB a 512-wide
    /// prompt reaches.
    ///
    /// - Parameter fusion: which nodes will be emitted as one kernel, so that a
    ///   folded pair is not cut apart by a dependency that never reaches a
    ///   dispatch. Over-cutting here is safe — it only frees a buffer sooner
    ///   than it had to — but it is also the whole point being given away.
    /// - Complexity: O(*nodes* · *operands*).
    /// Where each node's work is actually encoded: its own position, or the
    /// position of the fold that computes it.
    ///
    /// **A folded node does not read anything where it stands, because nothing
    /// happens where it stands.** Its operands are read by the launch that
    /// absorbed it, and that launch is emitted at its host. While every fold was
    /// an epilogue the distinction was harmless — the host stood *before* what it
    /// absorbed, so charging the read to the absorbed node held the buffer
    /// longer than it had to and no more.
    ///
    /// ``MetalGraphFusion/Fold/Kind/rotatedAppend`` reaches backwards, and there
    /// the distinction is the whole difference between a correct region and a
    /// fluent one: the rotation is folded into an attention node two positions
    /// later, so charging its read of the key projection to the rotation's own
    /// index frees that projection's buffer *before* the launch that rotates it
    /// has been encoded — and the pool then hands the same buffer to the
    /// attention node's own output. Nothing crashes and no shape check fails.
    ///
    /// - Complexity: O(*nodes* · *absorbed*).
    /// **The largest host, for a node several launches compute.** A replicating
    /// fold — see ``MetalGraphFusion/Fold/replicates`` — puts the same
    /// normalisation inside two or three projections, so its operand is read by
    /// the last of them and the buffer holding it cannot be recycled before
    /// that. Taking the maximum rather than the last one seen also stops the
    /// answer depending on the order the folds happen to be walked in.
    private static func emissionIndices(of fusion: MetalGraphFusion, count: Int) -> [Int] {
        var emitter = Array(0..<count)
        var claimed = [Bool](repeating: false, count: count)
        for (index, action) in fusion.actions.enumerated() {
            guard case .fused(let fold) = action else { continue }
            for absorbed in fold.absorbed where absorbed < count {
                // The maximum over *hosts*, never over the node's own index: a
                // fold whose host stands before what it absorbs — every
                // epilogue here — must move the read backwards to the host, and
                // maximising against the identity would leave it where it was.
                emitter[absorbed] = claimed[absorbed] ? Swift.max(emitter[absorbed], index) : index
                claimed[absorbed] = true
            }
        }
        return emitter
    }

    mutating func planLifetimes(of graph: ComputeGraph, fusion: MetalGraphFusion) {
        let emitter = Self.emissionIndices(of: fusion, count: graph.nodes.count)
        var last: [String: Int] = [:]
        for (index, node) in graph.nodes.enumerated() {
            // The largest of them, not the last one seen: an operand read by a
            // node that was folded backwards is read where its host stands,
            // which can be later than any reader that follows it in the graph.
            for operand in node.inputs {
                last[operand] = Swift.max(last[operand] ?? -1, emitter[index])
            }
        }
        for value in graph.inputs { last.removeValue(forKey: value.name) }
        for value in graph.outputs { last.removeValue(forKey: value.name) }

        let runEnd = Self.runEnds(of: graph, fusion: fusion)
        // Held as one array per node rather than as the dictionary, so the order
        // buffers return to the pool is the order the nodes run in. A dictionary
        // walk would make the assignment depend on hash order, and a region that
        // allocates differently between two runs of the same compiler is a
        // region whose memory figure cannot be reproduced.
        var dead = [[String]](repeating: [], count: graph.nodes.count)
        for name in last.keys.sorted() {
            guard let index = last[name] else { continue }
            dead[runEnd[index]].append(name)
        }
        deadAfter = dead
    }

    /// For each node, the last node of the run it belongs to.
    ///
    /// The same greedy cut ``MetalGraphBuilder/groups(of:)`` makes, one level
    /// up: over the graph's value names rather than over the buffer slots they
    /// land in. At this level a conflict can only be read-after-write — the
    /// graph is in SSA form, so no two nodes write the same name and no node
    /// writes a name an earlier one read — which is exactly the ordering the
    /// region genuinely requires.
    ///
    /// A node the fusion folds into its predecessor is not a cut: the two become
    /// one dispatch, and the value passing between them never reaches a buffer.
    ///
    /// - Complexity: O(*nodes* · *operands*).
    private static func runEnds(of graph: ComputeGraph, fusion: MetalGraphFusion) -> [Int] {
        var ends = [Int](repeating: 0, count: graph.nodes.count)
        var start = 0
        var written: Set<String> = []
        for (index, node) in graph.nodes.enumerated() {
            let folded = fusion.actions[index] == .folded
            if !folded, index > start, node.inputs.contains(where: written.contains) {
                for earlier in start..<index { ends[earlier] = index - 1 }
                start = index
                written = []
            }
            written.insert(node.output.name)
        }
        for earlier in start..<graph.nodes.count { ends[earlier] = graph.nodes.count - 1 }
        return ends
    }

    /// A buffer of at least `byteCount`, recycled where one is free.
    ///
    /// Smallest-fit rather than first-fit: the widths in a transformer block
    /// differ by more than four times — `embeddingDimension` against
    /// `feedForwardDimension`, and the key width again below both — so first-fit
    /// would park a feed-forward buffer under a key projection and allocate a
    /// second feed-forward buffer next time one was asked for.
    ///
    /// - Throws: ``EngineError/allocationTooLarge(requested:limit:)`` for a
    ///   buffer past the device's single-allocation ceiling, or past what this
    ///   region is allowed to hold.
    /// - Complexity: O(*free*), which is a handful.
    mutating func take(byteCount: Int) throws(EngineError) -> Int {
        let bytes = Swift.max(byteCount, 1)
        var best: (position: Int, slot: Int, length: Int)?
        for (position, slot) in free.enumerated() {
            let length = buffers[slot].buffer.length
            guard length >= bytes else { continue }
            if best == nil || length < (best?.length ?? .max) {
                best = (position, slot, length)
            }
        }
        if let best {
            free.remove(at: best.position)
            return best.slot
        }
        guard bytes <= allocationLimit, let buffer = context.emptyBuffer(byteCount: bytes) else {
            throw EngineError.allocationTooLarge(requested: bytes, limit: allocationLimit)
        }
        activationByteCount += bytes
        guard activationByteCount + residentByteCount <= residentLimit else {
            throw EngineError.allocationTooLarge(
                requested: activationByteCount + residentByteCount, limit: residentLimit)
        }
        buffers.append(MetalBufferBox(buffer))
        return buffers.count - 1
    }

    /// Returns `slot` to the pool.
    ///
    /// - Complexity: O(1).
    mutating func give(_ slot: Int) {
        // Guarded rather than trusted: handing the same slot back twice would
        // put one buffer under two live values, which is the failure this whole
        // file is organised against and the only one it cannot detect later.
        guard !free.contains(slot) else { return }
        free.append(slot)
    }

    /// Returns the buffers of every value node `index` was the last to read.
    ///
    /// Called *after* the node is emitted, which is what keeps a node's output
    /// off its own operands.
    ///
    /// - Complexity: O(*dead values at this node*).
    mutating func recycle(after index: Int) {
        guard index < deadAfter.count else { return }
        for name in deadAfter[index] {
            guard let slot = slots[name] else { continue }
            give(slot)
        }
    }
}
