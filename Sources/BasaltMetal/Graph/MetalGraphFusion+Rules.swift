import BasaltCore

/// Which node shapes become which ``MetalGraphFusion/Fold``.
///
/// Split from ``MetalGraphFusion``, which owns the plan and its invariants, so
/// that adding a fold is adding one function here and one line to the ordered
/// list there — and so that the invariants are checked in a file that knows
/// nothing about the shapes being recognised.
///
/// **Every recogniser returns a whole fold or nothing.** None of them may return
/// a fold that ``MetalGraphFusion/objections(against:readers:)`` would reject:
/// that check is a net under a lowering bug, not a filter these rules are
/// allowed to lean on.
extension MetalGraphFusion {
    /// A residual add whose sum the next node normalises.
    ///
    /// **This is prefill's fold**, and it is the counterpart of
    /// ``residualFold(at:of:readers:spoken:)`` rather than a competitor: at one
    /// position a residual is folded backwards into the projection that produced
    /// it, and above one position that projection is a tiled GEMM whose store
    /// goes through threadgroup memory at the edges. So the add stays, and it is
    /// folded *forwards* into the normalisation instead — which is a flat kernel
    /// at every width and does not care.
    ///
    /// A bias add is excluded by ``GraphAttributes/rowLength``, as everywhere
    /// else here: its right operand is one row broadcast over the batch, and this
    /// kernel adds two values of the same extent.
    ///
    /// - Complexity: O(1).
    static func residualNormFold(
        at index: Int, of graph: ComputeGraph, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard node.operation == .add, node.inputs.count == 2, node.attributes.rowLength == nil
        else { return nil }
        for operand in node.inputs where graph.constants[operand] != nil { return nil }
        let next = index + 1
        guard next < graph.nodes.count, !spoken[next] else { return nil }
        let norm = graph.nodes[next]
        guard norm.operation == .rmsNorm, norm.inputs.first == node.output.name,
            norm.attributes.epsilon != nil
        else { return nil }
        // One kernel, one geometry: the sum it stores and the row it normalises
        // are the same elements walked the same way, so the two shapes have to
        // agree in both extents and not merely in their product.
        guard norm.output.shape.elementCount == node.output.shape.elementCount,
            norm.output.shape.leadingDimension == node.output.shape.leadingDimension
        else { return nil }
        // Nothing is dropped. The sum is stored, because the region reads it
        // again at the end of the sub-block.
        return Fold(kind: .residualNorm, host: index, absorbed: [next], dropped: [])
    }

    /// An activation whose only consumer is a multiply — the shape every gated
    /// feed-forward has, when the projection feeding it cannot take the multiply
    /// itself.
    ///
    /// - Complexity: O(1).
    static func gateFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard node.operation == .silu || node.operation == .gelu else { return nil }
        guard readers.useCount(of: node.output.name) == 1 else { return nil }
        let next = index + 1
        guard next < graph.nodes.count, !spoken[next] else { return nil }
        let multiply = graph.nodes[next]
        guard multiply.operation == .multiply, multiply.inputs.count == 2,
            multiply.inputs.contains(node.output.name)
        else { return nil }
        // The other operand must be a value rather than a constant: this folds
        // into the elementwise kernel's binary form, which reads the right
        // operand from a device buffer the region wrote.
        let other = multiply.inputs.first { $0 != node.output.name }
        guard let other, graph.constants[other] == nil else { return nil }
        guard multiply.output.shape.elementCount == node.output.shape.elementCount else {
            return nil
        }
        return Fold(
            kind: .gate, host: index, absorbed: [next], dropped: [node.output.name])
    }

    /// A projection whose only consumer adds a residual to it.
    ///
    /// - Complexity: O(1).
    static func residualFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard isProjection(node, of: graph) else { return nil }
        guard readers.useCount(of: node.output.name) == 1 else { return nil }
        let next = index + 1
        guard next < graph.nodes.count, !spoken[next] else { return nil }
        let add = graph.nodes[next]
        guard add.operation == .add, add.inputs.count == 2,
            add.inputs.contains(node.output.name)
        else { return nil }
        // A bias add is excluded here rather than in the kernel: its right
        // operand is a constant, and a constant is what the elementwise path
        // materialises and broadcasts.
        let other = add.inputs.first { $0 != node.output.name }
        guard let other, graph.constants[other] == nil else { return nil }
        // A broadcast add over a batch is not this shape. `rowLength` is only set
        // on a bias, which is already excluded, but the check is written out so
        // that adding a second broadcasting producer cannot reach the GEMV.
        guard add.attributes.rowLength == nil else { return nil }
        guard isOnePosition(node), add.output.shape.elementCount == node.output.shape.elementCount
        else { return nil }
        return Fold(
            kind: .residual, host: index, absorbed: [next], dropped: [node.output.name])
    }

    /// A projection whose only consumer adds its compiled-in bias to it.
    ///
    /// - Complexity: O(1).
    static func biasFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        guard let bias = biasAdd(after: index, of: graph, readers: readers, spoken: spoken)
        else { return nil }
        return Fold(
            kind: .biasedProjection, host: index, absorbed: [bias],
            dropped: [graph.nodes[index].output.name])
    }

    /// The node after `index` that adds a compiled-in bias row to the projection
    /// standing there, or `nil`.
    ///
    /// **The whole of the bias fold's safety argument is here**, because two
    /// rules take it — a projection folds its bias on its own, and a projection
    /// that also evaluates its operand's normalisation folds both — and a second
    /// spelling of these guards is a second chance to get one of them wrong.
    ///
    /// What the GEMV will do with the answer is read one float per output row
    /// out of buffer 6 and add it to the accumulator before storing. That is
    /// right exactly when:
    ///
    /// - the addend is a **constant**, so the region never writes it and the
    ///   fold introduces no dependency the grouping would have to express. A
    ///   value operand is ``residualFold(at:of:readers:spoken:)``'s shape, not
    ///   this one, and the two are kept apart because the *other* rule that
    ///   consults this one — ``normalisedProjectionFolds(at:of:readers:spoken:)``
    ///   — may merge a bias and must decline a residual;
    /// - the broadcast is **degenerate**: `rowLength` equals the whole output,
    ///   which at one position it does and above one position it does not.
    ///   ``GraphAttributes/rowLength`` is stated by the lowering at every width,
    ///   so this is read rather than inferred from two extents that coincide;
    /// - the bias has one element per output row, so `residual[row]` is in
    ///   bounds for every row the kernel writes;
    /// - the product has exactly **one** reader, this add, because the fold is
    ///   what stops it being written at all.
    ///
    /// - Complexity: O(1).
    static func biasAdd(
        after index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Int? {
        guard foldsProjectionBias.withLock({ $0 }) else { return nil }
        let node = graph.nodes[index]
        guard isProjection(node, of: graph), isOnePosition(node) else { return nil }
        guard readers.useCount(of: node.output.name) == 1 else { return nil }
        let next = index + 1
        guard next < graph.nodes.count, !spoken[next] else { return nil }
        let add = graph.nodes[next]
        guard add.operation == .add, add.inputs.count == 2,
            add.inputs.contains(node.output.name)
        else { return nil }
        guard let other = add.inputs.first(where: { $0 != node.output.name }),
            let bias = graph.constants[other]
        else { return nil }
        let width = node.output.shape.elementCount
        // One row of `width`, added to a product of `width`. Above one position
        // the sum is `width · tokens` and `rowLength` is `width`, so this is the
        // check that keeps the fold at the width the GEMV serves.
        guard add.output.shape.elementCount == width, bias.elementCount == width,
            (add.attributes.rowLength ?? width) == width
        else { return nil }
        return next
    }

    /// A projection whose product an activation of an earlier value gates.
    ///
    /// **The fold the pairwise machinery could not spell.** A gated feed-forward
    /// lowers to four nodes — `g = Wg · x`, `u = Wu · x`, `a = act(g)`,
    /// `y = a · u` — and the launch worth removing is the last one, whose result
    /// is the *up* projection's own output multiplied by something computed two
    /// nodes later. So the host is the middle node, it absorbs two nodes that do
    /// not touch it, and one of those reads a value from outside the fold. None
    /// of that is a pair.
    ///
    /// What it buys is a launch and a value: `u` stops being written and stops
    /// being read, which at a prompt chunk is two passes over
    /// `feedForwardDimension · positions` floats per block. Measured on the
    /// benchmark's 512-row chunk of SmolLM2-135M Q4_K_M, on AC power: the
    /// feed-forward's projections and the multiply together take 83.6 ms
    /// unfolded and 79.2 ms folded, and the 795-token prefill 164.2 ms against
    /// 154.7 — with the narrowing below, which is worth about a fifth of that.
    ///
    /// **Exact.** The projection already accumulates in fp32 and already stored
    /// `u` from that accumulator without rounding, so `act(g) · acc` multiplies
    /// the same two fp32 numbers the elementwise kernel multiplied.
    ///
    /// **Declined at one position, which is the opposite of every other fold
    /// here and is a measurement rather than a preference.** The gate and the up
    /// projection read the same normalisation and write different buffers, so
    /// they are independent and ``MetalGraphProgram/groups`` dispatches them
    /// together. This fold makes the second read the first, which cuts a barrier
    /// between two launches that were running side by side. At a prompt chunk
    /// that costs nothing — each GEMM already fills the machine — and buys two
    /// passes over `feedForwardDimension · positions`. At a decode step it buys
    /// a launch and pays a barrier, which is a wash on the counts and a loss on
    /// the overlap. ``gateFold(at:of:readers:spoken:)`` covers that width.
    ///
    /// - Complexity: O(1).
    static func gatedProjectionFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard isProjection(node, of: graph), !isOnePosition(node) else { return nil }
        // The product must go nowhere but the multiply, because the fold is what
        // stops it being written at all.
        guard readers.useCount(of: node.output.name) == 1,
            let multiplyIndex = readers.readers(of: node.output.name).first,
            !spoken[multiplyIndex]
        else { return nil }
        let multiply = graph.nodes[multiplyIndex]
        guard multiply.operation == .multiply, multiply.inputs.count == 2,
            multiply.attributes.rowLength == nil,
            let activatedName = multiply.inputs.first(where: { $0 != node.output.name }),
            readers.useCount(of: activatedName) == 1,
            let activatedIndex = readers.producer(of: activatedName), !spoken[activatedIndex]
        else { return nil }
        let activation = graph.nodes[activatedIndex]
        // **silu only, and that is a bit-exactness argument rather than a gap in
        // the kernels.** The epilogue's activation is compiled in: selecting
        // between two of them on a uniform costs a last-place difference against
        // the elementwise kernel's constant-folded form, measured at 2324 of
        // 16384 elements in ``MetalGatedGEMMTests``, and a last-place difference
        // in a feed-forward is a token. Shipping the second activation is
        // therefore a second family of six kernels for a checkpoint shape the
        // comparison set does not contain — every model it runs is silu-gated,
        // and the exact-gelu ones that exist take the pairwise
        // ``gateFold(at:of:readers:spoken:)``, which removes the same launch it
        // always did.
        guard activation.operation == .silu, activation.inputs.count == 1 else { return nil }
        // Both absorbed nodes are computed where the host stands, so what the
        // activation reads has to already exist there. Everything else in the
        // fold is produced by the fold.
        guard let gateIndex = readers.producer(of: activation.inputs[0]), gateIndex < index
        else { return nil }
        // Emitted in the host's launch, so both must come after it in the graph
        // and the multiply must come after the activation it reads.
        guard index < activatedIndex, activatedIndex < multiplyIndex else { return nil }
        // One epilogue, one geometry: the accumulator this scales, the activation
        // it scales it by and the row it writes are the same elements.
        guard multiply.output.shape.elementCount == node.output.shape.elementCount,
            activation.output.shape.elementCount == node.output.shape.elementCount,
            multiply.output.shape.leadingDimension == node.output.shape.leadingDimension
        else { return nil }
        return Fold(
            kind: .gatedProjection, host: index, absorbed: [activatedIndex, multiplyIndex],
            dropped: [node.output.name, activatedName])
    }

    /// An attention node whose keys are rotated by the node in front of it.
    ///
    /// **The one fold here that reaches backwards.** Everything else absorbs a
    /// consumer; this absorbs a *producer*, because the launch worth removing
    /// stands before the launch that survives. An attention node lowers to three
    /// dispatches and the first of them writes this step's keys into the ring —
    /// so the rotation that produced those keys can be evaluated inside it, and
    /// the rotation's own launch stops existing.
    ///
    /// **Only the keys.** The rotated *queries* are read by the reduction, which
    /// is the second of the three dispatches, and folding them there removes a
    /// launch and no barrier — the two rotations were co-dispatched, so emptying
    /// one of them leaves the other holding the group. Emptying *both* would do
    /// it, but the query half buys nothing on its own and costs a second kernel;
    /// see ``MetalGraphFusion/Fold/Kind/rotatedAppend`` for the measured counts.
    ///
    /// The rotation must have exactly one reader — this attention node — because
    /// the fold is what stops its output being written at all, and it must be
    /// the *keys* operand rather than the queries, which is what
    /// ``GraphOperation/attention`` puts at index one.
    ///
    /// - Complexity: O(1).
    static func rotatedAppendFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        let node = graph.nodes[index]
        guard node.operation == .attention, node.inputs.count == 3 else { return nil }
        let keys = node.inputs[1]
        guard readers.useCount(of: keys) == 1, !readers.escaping.contains(keys),
            let rotation = readers.producer(of: keys), !spoken[rotation], rotation < index
        else { return nil }
        let rope = graph.nodes[rotation]
        guard rope.operation == .rope, rope.inputs.count == 3 else { return nil }
        // The append addresses its keys as `[token][head][element]` and the
        // rotation addresses its activation the same way, so the two agree only
        // if they describe the same elements at the same head width. Checked
        // against the attention node's own geometry rather than against the
        // rope's declared shape alone, because it is the append that will read
        // these bytes and its stride comes from there.
        guard let headDimension = rope.attributes.headDimension,
            headDimension == node.attributes.headDimension, headDimension > 0,
            rope.attributes.pairing != nil,
            let heads = node.attributes.headCount,
            let keyValueHeads = node.attributes.keyValueHeadCount,
            heads > 0, keyValueHeads > 0
        else { return nil }
        let queryWidth = heads * headDimension
        guard queryWidth > 0, node.output.shape.elementCount % queryWidth == 0 else { return nil }
        let tokens = node.output.shape.elementCount / queryWidth
        guard rope.output.shape.elementCount == keyValueHeads * headDimension * tokens,
            rope.output.shape.leadingDimension == keyValueHeads * headDimension
        else { return nil }
        // What the rotation reads has to exist where the attention node stands.
        // Its activation is produced earlier by construction — a rope reads a
        // projection — and its two tables are region inputs, which have no
        // producer at all; this states it rather than assuming it.
        for operand in rope.inputs {
            guard let producer = readers.producer(of: operand) else { continue }
            guard producer < index else { return nil }
        }
        return Fold(
            kind: .rotatedAppend, host: index, absorbed: [rotation], dropped: [keys])
    }

    /// A normalisation every one of whose readers is a projection that can
    /// evaluate it.
    ///
    /// **The one rule keyed on the node being absorbed rather than on a host**,
    /// because it has no single host: it returns one fold per reader, each
    /// recomputing the same normalisation, and the launch it removes is the
    /// normalisation's own. Returning fewer than all the readers would be worse
    /// than returning none — a value one reader still wants has to be written,
    /// and then nothing was saved — so every guard below bails out of the whole
    /// set rather than skipping a reader.
    ///
    /// **Sixty-one of them in a decode step, and none in a prompt chunk.** At one
    /// position a block's residual folds *backwards* into the projection that
    /// produced it, so the normalisation after it stands alone as a plain
    /// `rms_norm` — two per block, plus the region's tail. Above one position
    /// that fold is declined, ``residualNormFold(at:of:spoken:)`` takes the
    /// normalisation instead, and the projections are tiled GEMMs besides; both
    /// halves of the guard below therefore refuse a chunk, which is what
    /// ``MetalFoldPricingTests`` records.
    ///
    /// - Complexity: O(*readers*).
    static func normalisedProjectionFolds(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> [Fold] {
        let node = graph.nodes[index]
        guard node.operation == .rmsNorm, node.attributes.epsilon != nil,
            node.inputs.count == 1 || node.inputs.count == 2
        else { return [] }
        // The activation is read by the GEMV and must be a value this region
        // wrote; the gain is read as one device row and must be a constant, the
        // same rule ``MetalGraphBuilder/emitNorm(_:)`` enforces.
        guard graph.constants[node.inputs[0]] == nil else { return [] }
        if node.inputs.count == 2, graph.constants[node.inputs[1]] == nil { return [] }
        // One row. A GEMV normalises the whole of the activation it is handed —
        // it has no row index, because at one position there is one row — so a
        // normalisation over several would be a different kernel.
        guard isOnePosition(node) else { return [] }
        let name = node.output.name
        let consumers = readers.readers(of: name)
        // The value stops being written altogether, so the region must not hand
        // it back and somebody must actually read it.
        guard !consumers.isEmpty, !readers.escaping.contains(name) else { return [] }

        var folds: [Fold] = []
        for consumer in consumers {
            guard consumer > index, !spoken[consumer] else { return [] }
            let projection = graph.nodes[consumer]
            // Its *left* operand, not its weights: a normalisation that reached
            // a matmul as the right operand would be an activation being used as
            // a weight matrix, which `emitMatmul` refuses anyway.
            guard isProjection(projection, of: graph), isOnePosition(projection),
                projection.inputs[0] == name
            else { return [] }
            // Never plan what the emitter would have to refuse: a packing with
            // no GEMV at all, or one whose GEMV has no normalising twin. And
            // never plan what the region would rather not have: a twin whose
            // prologue costs more than the launch this removes. See
            // ``MetalKernel/normalisingFoldPays``, which is a measured table and
            // the reason this fold is no longer taken on four of the packings it
            // used to be taken on.
            guard let weights = graph.constants[projection.inputs[1]],
                let gemv = MetalGraphBuilder.gemvKernel(for: weights.quantisation),
                gemv.normalising != nil, gemv.normalisingFoldPays
            else { return [] }
            // Declined rather than taken where the projection has a *residual*
            // fold of its own. A projection whose product the next node adds a
            // value to absorbs that add — one launch, exactly what this would
            // save — and claiming it here would trade one for the other while
            // costing a barrier, because the addend is something another launch
            // wrote. It does not arise in any architecture this engine runs,
            // where the projection that ends a sub-block reads the attention
            // output or the gated activation rather than a normalisation; it is
            // checked so that one which did would decline rather than regress.
            guard residualFold(at: consumer, of: graph, readers: readers, spoken: spoken) == nil
            else { return [] }
            // A *bias* is the opposite case and is merged rather than declined.
            // Its addend is compiled in, so absorbing it introduces no
            // dependency and costs no barrier — and the two folds want the same
            // host, the same launch and two different fields of the same
            // parameter block. Declining here would leave the three bias adds of
            // a Qwen block standing as a level of their own; taking only one of
            // the pair would leave the same level with one launch removed.
            if let bias = biasAdd(after: consumer, of: graph, readers: readers, spoken: spoken) {
                folds.append(
                    Fold(
                        kind: .normalisedBiasedProjection, host: consumer,
                        absorbed: [index, bias],
                        dropped: [name, projection.output.name], replicated: [index]))
            } else {
                folds.append(
                    Fold(
                        kind: .normalisedProjection, host: consumer, absorbed: [index],
                        dropped: [name], replicated: [index]))
            }
        }
        return folds
    }

    /// Whether `node` is a linear projection against compiled-in weights.
    ///
    /// - Complexity: O(1).
    private static func isProjection(_ node: GraphNode, of graph: ComputeGraph) -> Bool {
        node.operation == .matmul && node.inputs.count == 2
            && graph.constants[node.inputs[1]] != nil
    }

    /// Whether `node` writes exactly one position.
    ///
    /// Above one position a projection is a tiled GEMM whose store goes through
    /// threadgroup memory at the edges, and the launch a backwards fold would
    /// save is not what prefill spends its time on.
    ///
    /// - Complexity: O(1).
    private static func isOnePosition(_ node: GraphNode) -> Bool {
        node.output.shape.elementCount == node.output.shape.leadingDimension
    }
}
