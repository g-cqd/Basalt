import BasaltCore
import Foundation
import Metal

/// Split from ``MetalGraphProgram`` so a compiled region's steps can never point at a buffer that was reallocated after resolution.
struct MetalGraphBuilder {
    let context: MetalContext

    /// The device's per-buffer allocation ceiling, distinct from `residentLimit` (the whole region's budget).
    let allocationLimit: Int

    /// Everything one region may hold at once (weights plus activations); distinct from `allocationLimit`, the per-buffer ceiling.
    let residentLimit: Int

    /// Number of independent decode sequences stepped together (`1` for single-sequence decode/prefill).
    let batchSequences: Int

    var narrowing = MetalNarrowing(narrowed: [])

    /// Single lazily-allocated buffer slot holding the shared device-private FP16 weight scratch for MPS prefill.
    var mpsWeightScratchSlot: Int?

    /// Shared-pool activation buffer identities already claimed by this region (prevents intra-region aliasing).
    var claimedSharedActivations: Set<ObjectIdentifier> = []

    /// Whether this region's activation buffers may be drawn from `context`'s cross-region shared pool (used for
    /// multi-token prefill graphs, which execute serially and never hold a pending chained command buffer).
    var sharesActivationPool = false

    /// Whether a projection over a chunk reads a packing's own blocks when it has a kernel that can (see `PackedGEMM.metal`).
    var readsPackedWeights = false

    /// Whether some recurrent step of this region writes the state after the chunk's first token into the cache's checkpoint.
    var savesCheckpoint = false

    var buffers: [MetalBufferBox] = []
    var steps: [MetalGraphStep] = []
    var slots: [String: Int] = [:]
    var shapes: [String: TensorShape] = [:]
    var constants: [String: TensorView] = [:]

    var materialisedConstants: [String: Int] = [:]
    var wrappedWeights: [String: MetalGraphStep.WrappedWeight] = [:]
    var inputs: [(name: String, buffer: Int, byteCount: Int)] = []
    var attentionLayers: [(layer: Int, tokenCount: Int)] = []
    var requirement: MetalCacheRequirement?
    var recurrent: MetalRecurrentRequirement?

    var residentByteCount = 0

    var activationByteCount = 0

    /// Tagged with the level its last reader ran at, so recycling can't reuse a slot across levels without the barrier the concurrent encoder needs between them.
    var free: [(slot: Int, level: Int)] = []

    var deadAfter: [[String]] = []

    var nodeLevels: [Int] = []
    var releaseLevels: [String: Int] = [:]

    var level = 0

    @discardableResult
    mutating func activation(_ value: GraphValue, padded: Bool = true) throws(EngineError) -> Int {
        let byteCount =
            padded
            ? Self.activationBytes(of: value.shape, elementBytes: elementBytes(of: value.name))
            : Swift.max(value.shape.elementCount, 1) * elementBytes(of: value.name)
        let slot = try take(byteCount: byteCount)
        slots[value.name] = slot
        shapes[value.name] = value.shape
        return slot
    }

    func elementBytes(of name: String) -> Int {
        narrowing.element(of: name).byteWidth
    }

    /// Rounded up to a whole GEMM tile so the tiled GEMM can skip bounds-checking; every other kernel is dispatched over the value's own element count, so the padded tail is never read.
    static func activationBytes(
        of shape: TensorShape, elementBytes: Int = TensorDataType.float32.byteWidth
    ) -> Int {
        let elements = Swift.max(shape.elementCount, 1)
        let lead = Swift.max(shape.leadingDimension, 1)
        let positions = elements / lead
        guard positions > 1, elements % lead == 0 else { return elements * elementBytes }
        return lead * paddedPositions(positions) * elementBytes
    }

    static func paddedPositions(_ positions: Int) -> Int {
        positions > 1
            ? positions.dividedRoundingUp(by: MetalKernel.tileEdge) * MetalKernel.tileEdge
            : positions
    }

    mutating func scratch(elements: Int) throws(EngineError) -> Int {
        try take(byteCount: Swift.max(elements, 1) * TensorDataType.float32.byteWidth)
    }

    /// `bytesNoCopy` requires a page-aligned buffer, so the binding carries the byte offset the tensor starts at within it.
    /// Deduplicated by tensor name so looped transformers (e.g. Nanbeige4.3 `num_loops = 2`) share one `MTLBuffer` across loops.
    mutating func wrap(_ view: TensorView) throws(EngineError) -> MetalGraphStep.WrappedWeight {
        let name = view.descriptor.name
        if let existing = wrappedWeights[name] { return existing }
        var found: MetalGraphStep.WrappedWeight?
        let wrapped: Void? = context.withDeviceBuffer(view.bytes) { buffer, offset in
            buffers.append(MetalBufferBox(buffer, backing: view))
            found = MetalGraphStep.WrappedWeight(buffer: buffers.count - 1, offset: offset)
        }
        guard wrapped != nil, let found else {
            throw refusal("could not wrap \(name) as an MTLBuffer")
        }
        residentByteCount += view.bytes.count
        wrappedWeights[name] = found
        return found
    }

    mutating func materialise(
        _ view: TensorView, named name: String? = nil
    ) throws(EngineError) -> Int {
        if let name, let existing = materialisedConstants[name] { return existing }
        var widened = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &widened)
        guard let buffer = context.copiedBuffer(widened.bytes) else {
            throw refusal("could not upload \(view.descriptor.name)")
        }
        buffers.append(MetalBufferBox(buffer))
        residentByteCount += widened.bytes.count
        if let name { materialisedConstants[name] = buffers.count - 1 }
        return buffers.count - 1
    }

    func binding(of name: String) throws(EngineError) -> MetalGraphStep.Binding {
        guard let slot = slots[name] else { throw refusal("\(name) is read before it is written") }
        return MetalGraphStep.Binding(.buffer(slot))
    }

    func shape(of name: String) throws(EngineError) -> TensorShape {
        guard let shape = shapes[name] else {
            throw refusal("\(name) has no shape; a constant cannot be an activation operand")
        }
        return shape
    }

    func elementCount(of name: String) throws(EngineError) -> Int {
        if let shape = shapes[name] { return shape.elementCount }
        guard let constant = constants[name] else { throw refusal("\(name) is undefined") }
        return constant.elementCount
    }

    mutating func resolveInputs(of graph: ComputeGraph) throws(EngineError) {
        constants = graph.constants
        for value in graph.inputs {
            let slot = try activation(value)
            inputs.append(
                (
                    name: value.name, buffer: slot,
                    byteCount: value.shape.elementCount * TensorDataType.float32.byteWidth
                ))
        }
    }

    consuming func finish(_ graph: ComputeGraph) throws(EngineError) -> MetalGraphProgram {
        var outputs: [(name: String, buffer: Int, byteCount: Int)] = []
        for value in graph.outputs {
            guard let slot = slots[value.name] else {
                throw refusal("output \(value.name) is never written")
            }
            outputs.append(
                (
                    name: value.name, buffer: slot,
                    byteCount: value.shape.elementCount * TensorDataType.float32.byteWidth
                ))
        }
        // Must run before the constants, encodings or groups are built: all three depend on the post-schedule step order, not the lowering order.
        let order = MetalGraphSchedule.levelled(steps)
        let scheduled = order.map { steps[$0] }
        let groups = Self.groups(of: scheduled)
        let objections = MetalGraphSchedule.objections(to: order, of: steps, cut: groups)
        guard objections.isEmpty else {
            throw refusal(
                "graph \(graph.name): the schedule is unsound and was refused rather than "
                    + "encoded — \(objections.prefix(8).map(\.description).joined(separator: "; "))")
        }
        steps = scheduled
        var table = MetalConstantTable()
        var dynamic: [MetalCompiledGraph.DynamicPayload] = []
        for step in steps {
            switch step.payload {
                case .append, .attention, .fusedDecodeAttention:
                    // Dynamic payloads are patched per sequence at execute time and must never be interned together.
                    let offset = batchSequences > 1 ? table.appendUnique(step.payload) : table.append(step.payload)
                    guard let layer = step.layer else { continue }
                    dynamic.append(
                        MetalCompiledGraph.DynamicPayload(
                            offset: offset, payload: step.payload, layer: layer,
                            sequenceIndex: step.sequenceIndex))
                default:
                    table.append(step.payload)
            }
        }
        guard let constants = context.copiedBuffer(Data(table.bytes)) else {
            throw refusal("could not upload this region's \(table.bytes.count) bytes of constants")
        }
        let activationByteCount = activationByteCount + table.bytes.count
        return MetalGraphProgram(
            steps: steps,
            encodings: MetalStepEncoding.plan(
                steps, context: context, buffers: buffers, constants: table.offsets),
            buffers: buffers,
            constants: MetalBufferBox(constants),
            constantOffsets: table.offsets,
            dynamicPayloads: dynamic,
            inputs: inputs, outputs: outputs,
            attentionLayers: attentionLayers, cacheRequirement: combinedRequirement(),
            residentByteCount: residentByteCount, activationByteCount: activationByteCount,
            groups: groups, emissionOrder: order,
            sharesActivationPool: sharesActivationPool, savesCheckpoint: savesCheckpoint,
            batchSequences: batchSequences)
    }

    /// The attention node's requirement and the recurrent one, as one: either alone, or both when a hybrid region has both kinds of block.
    private func combinedRequirement() -> MetalCacheRequirement? {
        guard let recurrent else { return requirement }
        guard var combined = requirement else {
            return MetalCacheRequirement(
                layerCount: 0, keyValueHeadCount: 0, headDimension: 0, recurrent: recurrent)
        }
        combined.recurrent = recurrent
        return combined
    }

    static func groups(of steps: [MetalGraphStep]) -> [Range<Int>] {
        var groups: [Range<Int>] = []
        var start = 0
        for index in steps.indices {
            var conflicts = false
            for prev in start ..< index where steps[prev].conflicts(with: steps[index]) {
                conflicts = true
                break
            }
            if conflicts, index > start {
                groups.append(start ..< index)
                start = index
            }
        }
        if start < steps.count { groups.append(start ..< steps.count) }
        return groups
    }

    func refusal(_ what: String) -> EngineError { Self.refusal(what) }

    static func refusal(_ what: String) -> EngineError {
        .unsupportedOperation(backend: MetalBackend.backendIdentifier.rawValue, operation: what)
    }
}
