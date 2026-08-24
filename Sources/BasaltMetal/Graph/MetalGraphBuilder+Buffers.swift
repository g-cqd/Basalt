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
    /// Records, for every value, the index of the last node that reads it.
    ///
    /// Graph inputs and outputs are deliberately absent: an input is written by
    /// ``MetalCompiledGraph/stage(_:)`` before the first node runs and an output
    /// is read after the last one, so neither has a lifetime a node bounds.
    ///
    /// - Complexity: O(*nodes* · *operands*).
    mutating func planLifetimes(of graph: ComputeGraph) {
        var last: [String: Int] = [:]
        for (index, node) in graph.nodes.enumerated() {
            for operand in node.inputs { last[operand] = index }
        }
        for value in graph.inputs { last.removeValue(forKey: value.name) }
        for value in graph.outputs { last.removeValue(forKey: value.name) }

        // Held as one array per node rather than as the dictionary, so the order
        // buffers return to the pool is the order the nodes run in. A dictionary
        // walk would make the assignment depend on hash order, and a region that
        // allocates differently between two runs of the same compiler is a
        // region whose memory figure cannot be reproduced.
        var dead = [[String]](repeating: [], count: graph.nodes.count)
        for name in last.keys.sorted() {
            guard let index = last[name] else { continue }
            dead[index].append(name)
        }
        deadAfter = dead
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
