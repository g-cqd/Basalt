import BasaltCore

/// The decode step's gated feed-forward as one launch.
///
/// At one position a gated feed-forward was three launches in two barrier groups: the gate and up GEMVs side by side, then
/// the elementwise `silu(g) · u` that reads both. ``Fold/Kind/gatedProjection`` folds the multiply into the up projection's
/// tiled-GEMM epilogue above one position and declines here, because a GEMV has no tile to hold the gate in. This fold takes
/// the other route: one GEMV walks the gate row and the up row of each output together, so both totals are in registers when
/// the epilogue runs. Priced at 271/181 → 211/151 launches/groups for the thirty-layer census before it was built
/// (``MetalFoldPricingTests``), and measured there since.
extension MetalGraphFusion {
    /// The nodes a SwiGLU fold hosted at an up projection absorbs.
    struct SwiGLUPair: Sendable, Equatable {
        let gate: Int
        let activation: Int
        let multiply: Int

        /// Values that stop being written: the gate's product, its activation, and the up projection's product.
        func dropped(in graph: ComputeGraph, up: Int) -> [String] {
            [graph.nodes[gate].output.name, graph.nodes[activation].output.name, graph.nodes[up].output.name]
        }
    }

    /// The gate, activation and multiply that make the projection at `index` the up half of `silu(Wg·x) · (Wu·x)`, or `nil`.
    ///
    /// Every value between the two projections and the multiply must be private to the pair — read once, not returned —
    /// because the fused launch writes none of them. Both projections must read the same activation against weights of
    /// one packing and one shape, since one kernel decodes both with one row stride.
    static func swiGLUPair(
        up index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> SwiGLUPair? {
        guard fusesSwiGLUProjection else { return nil }
        let up = graph.nodes[index]
        guard isProjection(up, of: graph), up.attributes.transposeRight != false,
            let upWeightsCheck = graph.constants[up.inputs[1]]
        else { return nil }
        let twoPos =
            MetalKernel.projectsByTwoPositionGEMV(up, weights: upWeightsCheck)
            && MetalKernel.twoPositionGEMV(for: upWeightsCheck.quantisation)?.swiGLU != nil
        guard isOnePosition(up) || twoPos,
            let multiplyIndex = soleReader(of: up.output.name, readers: readers, spoken: spoken),
            multiplyIndex > index
        else { return nil }
        let multiply = graph.nodes[multiplyIndex]
        guard multiply.operation == .multiply, multiply.inputs.count == 2,
            multiply.inputs[0] != multiply.inputs[1], multiply.attributes.rowLength == nil,
            let activated = multiply.inputs.first(where: { $0 != up.output.name }),
            soleReader(of: activated, readers: readers, spoken: spoken) == multiplyIndex,
            let activationIndex = readers.producer(of: activated), !spoken[activationIndex]
        else { return nil }
        // `silu`, `geluTanh` (Gemma 2/3/4 GeGLU) and `gelu`: each evaluates `Activation.h`'s exact inline helper.
        let activation = graph.nodes[activationIndex]
        guard
            activation.operation == .silu || activation.operation == .geluTanh
                || activation.operation == .gelu,
            activation.inputs.count == 1,
            soleReader(of: activation.inputs[0], readers: readers, spoken: spoken) == activationIndex,
            let gateIndex = readers.producer(of: activation.inputs[0]), gateIndex != index,
            !spoken[gateIndex]
        else { return nil }
        let gate = graph.nodes[gateIndex]
        guard isProjection(gate, of: graph), gate.attributes.transposeRight != false,
            twoPos ? !isOnePosition(gate) : isOnePosition(gate),
            gate.inputs[0] == up.inputs[0],
            let gateWeights = graph.constants[gate.inputs[1]],
            let upWeights = graph.constants[up.inputs[1]],
            gateWeights.quantisation == upWeights.quantisation,
            gateWeights.shape.dimensions == upWeights.shape.dimensions
        else { return nil }
        let width = up.output.shape.elementCount
        guard gate.output.shape.elementCount == width, activation.output.shape.elementCount == width,
            multiply.output.shape.elementCount == width,
            multiply.output.shape.leadingDimension == up.output.shape.leadingDimension
        else { return nil }
        return SwiGLUPair(gate: gateIndex, activation: activationIndex, multiply: multiplyIndex)
    }

    /// The plain form: the projections read an activation no fold normalises.
    static func swiGLUProjectionFold(
        at index: Int, of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        guard let pair = swiGLUPair(up: index, of: graph, readers: readers, spoken: spoken),
            let weights = graph.constants[graph.nodes[index].inputs[1]]
        else { return nil }
        let hasTwin: Bool =
            if isOnePosition(graph.nodes[index]) {
                MetalGraphBuilder.gemvKernel(for: weights.quantisation)?.swiGLU != nil
            } else {
                MetalKernel.twoPositionGEMV(for: weights.quantisation)?.swiGLU != nil
            }
        guard hasTwin else { return nil }
        return Fold(
            kind: .swiGLUProjection, host: index,
            absorbed: [pair.gate, pair.activation, pair.multiply].sorted(),
            dropped: pair.dropped(in: graph, up: index))
    }

    /// The normalised form, planned from the normalisation's own visit: the pair's up projection hosts a fold that also
    /// absorbs the normalisation (replicated, as every normalised projection's is), and the gate stops being a host.
    ///
    /// `nil` when `consumer` is not the up half of a pair whose gate also reads `normalisation`, or when the packing's
    /// normalising twin has no SwiGLU form.
    static func normalisedSwiGLUFold(
        normalisation index: Int, consumer: Int, consumers: [Int],
        of graph: ComputeGraph, readers: MetalValueReaders, spoken: [Bool]
    ) -> Fold? {
        guard let weights = graph.constants[graph.nodes[consumer].inputs[1]],
            MetalGraphBuilder.gemvKernel(for: weights.quantisation)?.normalising?.swiGLU != nil,
            let pair = swiGLUPair(up: consumer, of: graph, readers: readers, spoken: spoken),
            consumers.contains(pair.gate)
        else { return nil }
        return Fold(
            kind: .swiGLUProjection, host: consumer,
            absorbed: [index, pair.gate, pair.activation, pair.multiply].sorted(),
            dropped: [graph.nodes[index].output.name] + pair.dropped(in: graph, up: consumer),
            replicated: [index])
    }

    /// The one node reading `value`, if it is read exactly once, does not escape, and is not yet claimed.
    private static func soleReader(
        of value: String, readers: MetalValueReaders, spoken: [Bool]
    ) -> Int? {
        guard readers.useCount(of: value) == 1, !readers.escaping.contains(value),
            let reader = readers.readers(of: value).first, !spoken[reader]
        else { return nil }
        return reader
    }
}
