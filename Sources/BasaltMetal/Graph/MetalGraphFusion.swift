import BasaltCore

/// Which nodes this backend can emit as one kernel launch instead of two.
///
/// **A launch is the unit being saved, not arithmetic.** Both pairs folded here
/// are already trivial: a residual add is one pass over `embeddingDimension`
/// floats and a gate multiply one pass over `feedForwardDimension`, against
/// projections of `n · k`. What they cost is a *dispatch* — a pipeline switch,
/// three `setBuffer`s, a `setBytes` and a `dispatchThreadgroups`, measured at
/// ~3.1 µs of host encode each, and a decode step encodes about 540 of them
/// inside a budget of roughly six milliseconds. Ninety of those 540 are these
/// two pairs.
///
/// **Neither fold changes a bit of the result**, and that is the property that
/// makes them safe to take without a numerical argument:
///
/// - The residual fold turns `y = W · x` followed by `z = r + y` into
///   `z = W · x + r`. The GEMV already reduces in fp32 and already writes one
///   float per row; the fold adds `r[row]` to that float before storing it,
///   which is the same two fp32 numbers added in the same order.
/// - The gate fold turns `a = silu(g)` followed by `y = a · u` into
///   `y = silu(g) · u`, evaluated by the same expression in the same kernel.
///
/// **What is deliberately not folded.** A bias add, because its right operand is
/// a compiled-in constant rather than a value the region computed, and folding a
/// broadcast row into the GEMV would make every packing's hot loop carry a
/// second addressing mode to save a pass over less than a thousandth of the
/// bytes it streams. And a projection over more than one position: a batched
/// GEMM's store already goes through the edge-tile path, and prefill's cost is
/// its arithmetic rather than its launch count — the measurement that motivates
/// this file is a decode measurement.
struct MetalGraphFusion {
    /// What to do with the node at each index.
    enum Action: Sendable, Equatable {
        /// Emit it on its own.
        case emit
        /// Emit it as a gated activation producing the *next* node's output.
        case gate
        /// Emit it as a projection that adds the residual the *next* node adds,
        /// producing that node's output.
        case residual
        /// Emit it as a residual add whose sum the *next* node normalises,
        /// producing both that sum and the normalised row.
        ///
        /// The one fold here whose intermediate survives. A block's residual
        /// stream has two readers — the normalisation in front of the next
        /// sub-block and the addition at the end of it — so unlike a gate or a
        /// projection's residual, the value between the pair is one the region
        /// genuinely needs. The kernel writes it. What is removed is the launch
        /// and two of the five passes over the row, not a value.
        case residualNorm
        /// Already emitted, as the second half of the node before it.
        case folded
    }

    /// One action per node, in the graph's own order.
    let actions: [Action]

    /// Plans `graph`.
    ///
    /// - Complexity: O(*nodes* · *operands*).
    init(of graph: ComputeGraph) {
        var readers: [String: Int] = [:]
        for node in graph.nodes {
            for operand in node.inputs { readers[operand, default: 0] += 1 }
        }
        for value in graph.outputs { readers[value.name, default: 0] += 1 }

        var actions = [Action](repeating: .emit, count: graph.nodes.count)
        var index = 0
        while index + 1 < graph.nodes.count {
            let node = graph.nodes[index]
            let next = graph.nodes[index + 1]
            guard next.inputs.contains(node.output.name) else {
                index += 1
                continue
            }
            // Checked before the single-reader rule below, because it is the one
            // fold that does not need it: this pair's intermediate is stored, so
            // a second reader is served exactly as it was.
            if Self.isResidualNorm(node, next, graph: graph) {
                actions[index] = .residualNorm
                actions[index + 1] = .folded
                index += 2
                continue
            }
            // The produced value must be read exactly once, by the node being
            // folded into it. Anything else — a second reader, a value the
            // region hands back — and the intermediate has to exist.
            guard readers[node.output.name] == 1 else {
                index += 1
                continue
            }
            if Self.isGate(node, next, graph: graph) || Self.isResidual(node, next, graph: graph) {
                actions[index] = Self.isGate(node, next, graph: graph) ? .gate : .residual
                actions[index + 1] = .folded
                index += 2
                continue
            }
            index += 1
        }
        self.actions = actions
    }

    /// Whether `node` is an activation whose only consumer is a multiply — the
    /// shape every gated feed-forward has.
    ///
    /// - Complexity: O(1).
    private static func isGate(
        _ node: GraphNode, _ next: GraphNode, graph: ComputeGraph
    ) -> Bool {
        guard node.operation == .silu || node.operation == .gelu else { return false }
        guard next.operation == .multiply, next.inputs.count == 2 else { return false }
        // The other operand must be a value rather than a constant: this folds
        // into the elementwise kernel's binary form, which reads the right
        // operand from a device buffer the region wrote.
        let other = next.inputs.first { $0 != node.output.name }
        guard let other, graph.constants[other] == nil else { return false }
        return next.output.shape.elementCount == node.output.shape.elementCount
    }

    /// Whether `node` is a residual add whose sum the next node normalises.
    ///
    /// **This is prefill's fold**, and it is the counterpart of
    /// ``isResidual(_:_:graph:)`` rather than a competitor: at one position a
    /// residual is folded backwards into the projection that produced it, and
    /// above one position that projection is a tiled GEMM whose store goes
    /// through threadgroup memory at the edges. So the add stays, and it is
    /// folded *forwards* into the normalisation instead — which is a flat
    /// kernel at every width and does not care.
    ///
    /// A bias add is excluded by ``GraphAttributes/rowLength``, as everywhere
    /// else here: its right operand is one row broadcast over the batch, and
    /// this kernel adds two values of the same extent.
    ///
    /// - Complexity: O(1).
    private static func isResidualNorm(
        _ node: GraphNode, _ next: GraphNode, graph: ComputeGraph
    ) -> Bool {
        guard node.operation == .add, node.inputs.count == 2,
            node.attributes.rowLength == nil
        else { return false }
        for operand in node.inputs where graph.constants[operand] != nil { return false }
        guard next.operation == .rmsNorm, next.inputs.first == node.output.name,
            next.attributes.epsilon != nil
        else { return false }
        // One kernel, one geometry: the sum it stores and the row it normalises
        // are the same elements walked the same way, so the two shapes have to
        // agree in both extents and not merely in their product.
        return next.output.shape.elementCount == node.output.shape.elementCount
            && next.output.shape.leadingDimension == node.output.shape.leadingDimension
    }

    /// Whether `node` is a projection whose only consumer adds a residual to it.
    ///
    /// - Complexity: O(1).
    private static func isResidual(
        _ node: GraphNode, _ next: GraphNode, graph: ComputeGraph
    ) -> Bool {
        guard node.operation == .matmul, node.inputs.count == 2,
            graph.constants[node.inputs[1]] != nil
        else { return false }
        guard next.operation == .add, next.inputs.count == 2 else { return false }
        // A bias add is excluded here rather than in the kernel: its right
        // operand is a constant, and a constant is what the elementwise path
        // materialises and broadcasts.
        let other = next.inputs.first { $0 != node.output.name }
        guard let other, graph.constants[other] == nil else { return false }
        // A broadcast add over a batch is not this shape. `rowLength` is only
        // set on a bias, which is already excluded, but the check is written out
        // so that adding a second broadcasting producer cannot reach the GEMV.
        guard next.attributes.rowLength == nil else { return false }
        // One row only. Above one position the projection is a tiled GEMM whose
        // store goes through threadgroup memory at the edges, and the launch
        // this would save is not what prefill spends its time on.
        guard node.output.shape.elementCount == node.output.shape.leadingDimension else {
            return false
        }
        return next.output.shape.elementCount == node.output.shape.elementCount
    }
}
