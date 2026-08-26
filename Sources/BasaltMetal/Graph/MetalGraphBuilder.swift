import BasaltCore
import Foundation
import Metal

/// Resolves a graph's values into device buffers, one node at a time.
///
/// Split from ``MetalGraphProgram`` so the result of a compilation has no
/// mutable surface: a region that could still grow a buffer after it was handed
/// out would be a region whose steps could stop pointing at what they were
/// resolved against.
struct MetalGraphBuilder {
    let context: MetalContext

    /// The device's single-allocation ceiling — 8.888 GiB here against a
    /// 13.00 GiB working set, so the two genuinely differ and a value between
    /// them fits in memory and still cannot be one buffer.
    let allocationLimit: Int

    /// Everything one region may hold at once — weights it wrapped, weights it
    /// unpacked, and activations. Half the device's working set, which is
    /// ``WeightBufferCache``'s own budget and for the same reason: the other
    /// half has to hold the key/value cache and everything on the machine that
    /// is not this backend.
    ///
    /// Checked because a batched region's activations scale with the prompt and
    /// its unpacked weights do not, so the first shape that will not fit is
    /// found by arithmetic rather than by the allocator returning nil half way
    /// through a compile.
    let residentLimit: Int

    /// Which values this region keeps in fp16, decided before anything is
    /// allocated. See ``MetalNarrowing``.
    var narrowing = MetalNarrowing(narrowed: [])

    var buffers: [MetalBufferBox] = []
    var steps: [MetalGraphStep] = []
    var slots: [String: Int] = [:]
    var shapes: [String: TensorShape] = [:]
    var constants: [String: TensorView] = [:]

    /// Buffer slots for constants already widened and uploaded, by graph name.
    /// See ``materialise(_:named:)``.
    var materialisedConstants: [String: Int] = [:]
    var inputs: [(name: String, buffer: Int, byteCount: Int)] = []
    var attentionLayers: [(layer: Int, tokenCount: Int)] = []
    var requirement: MetalCacheRequirement?

    /// Bytes of weight held resident — wrapped in place, or unpacked for a
    /// batched projection.
    var residentByteCount = 0

    /// Bytes of activation allocated, which the pool below keeps well under the
    /// sum of the values' own sizes.
    var activationByteCount = 0

    /// Buffers whose value is dead, each with the level its last reader ran at.
    ///
    /// The level is what stops a recycle from serialising two launches that had
    /// no reason to be serial. See ``take(byteCount:)``.
    var free: [(slot: Int, level: Int)] = []

    /// Values each node is the last to read, filled by ``planLifetimes(of:)``.
    var deadAfter: [[String]] = []

    /// The as-soon-as-possible level of each emitted node, and the level each
    /// value stops being read at. Both filled by ``planLifetimes(of:fusion:)``.
    var nodeLevels: [Int] = []
    var releaseLevels: [String: Int] = [:]

    /// The level of the node being emitted, which is what ``take(byteCount:)``
    /// compares a pooled buffer's release against.
    var level = 0

    // MARK: - Buffers

    /// Allocates or recycles an activation buffer for `value`, with room for the
    /// positions a tiled GEMM rounds up to.
    ///
    /// Two bytes an element for a value ``MetalNarrowing`` cleared, four for
    /// everything else — and the pool does not care which, because it hands out
    /// byte counts and smallest-fit already covers a region whose widths differ
    /// by more than four times.
    ///
    /// - Complexity: O(*free buffers*); the driver zero-fills a new one.
    @discardableResult
    mutating func activation(_ value: GraphValue) throws(EngineError) -> Int {
        let slot = try take(
            byteCount: Self.activationBytes(
                of: value.shape, elementBytes: elementBytes(of: value.name)))
        slots[value.name] = slot
        shapes[value.name] = value.shape
        return slot
    }

    /// Bytes one element of `name` occupies in its activation buffer.
    ///
    /// - Complexity: O(1).
    func elementBytes(of name: String) -> Int {
        narrowing.element(of: name).byteWidth
    }

    /// Bytes an activation of `shape` is given.
    ///
    /// **A batched value is allocated for its padded position count, and that is
    /// what lets a prefill's GEMMs stop bounds-checking their staging.** The tiled
    /// GEMM covers 64 positions per threadgroup whatever the chunk is, so a
    /// 283-row chunk already *computes* 320 rows and throws 37 of them away. What
    /// it cannot do without room for them is read and write them, and testing
    /// every staged load for the edge instead costs a ninth of the projections'
    /// device time — see `Tiled.metal`. So the room is made here, once, and the
    /// tail rows become arithmetic on whatever the pool last left in them.
    ///
    /// **Nothing reads that arithmetic and nothing can.** Every kernel in a region
    /// but the GEMM is dispatched over the value's own element count, so the tail
    /// is never normalised, rotated, appended to the cache, attended over or
    /// returned; the only thing that touches it is the next GEMM, which writes its
    /// product back into another tail. The region's inputs and outputs carry their
    /// own byte counts — see ``resolveInputs(of:)`` and ``finish(_:)`` — so the
    /// boundary stages and reads exactly the positions the caller asked for. The
    /// check that this holds is not an assertion here but `bench.py verify`, whose
    /// 795-token prompt is chunked 512 and 283 and so runs the padded tail on
    /// every architecture it covers, byte for byte against llama.cpp.
    ///
    /// **A value of one position is left alone**, which is every decode region:
    /// rounding one row to 64 would multiply a decode step's activations by 64 to
    /// buy a GEMM that decode does not run.
    ///
    /// - Complexity: O(1).
    static func activationBytes(
        of shape: TensorShape, elementBytes: Int = TensorDataType.float32.byteWidth
    ) -> Int {
        let elements = Swift.max(shape.elementCount, 1)
        let lead = Swift.max(shape.leadingDimension, 1)
        let positions = elements / lead
        guard positions > 1, elements % lead == 0 else { return elements * elementBytes }
        return lead * paddedPositions(positions) * elementBytes
    }

    /// `positions` rounded up to a whole number of GEMM output tiles.
    ///
    /// - Complexity: O(1).
    static func paddedPositions(_ positions: Int) -> Int {
        positions > 1
            ? positions.dividedRoundingUp(by: MetalKernel.tileEdge) * MetalKernel.tileEdge
            : positions
    }

    /// A buffer that no graph value names, for a partial result.
    ///
    /// The attention split writes one record per chunk, which the combine then
    /// reads; that has no ``GraphValue`` to be the output of, so it has no
    /// lifetime the graph records either and the caller returns it explicitly.
    ///
    /// - Complexity: O(*free buffers*).
    mutating func scratch(elements: Int) throws(EngineError) -> Int {
        try take(byteCount: Swift.max(elements, 1) * TensorDataType.float32.byteWidth)
    }

    /// Wraps a weight tensor in place, keeping its pages mapped and wired.
    ///
    /// - Returns: the binding, carrying the byte offset the tensor starts at
    ///   inside its page-aligned buffer — what `bytesNoCopy` costs, and what
    ///   every kernel here takes as a parameter rather than paying a copy to
    ///   avoid.
    /// - Complexity: O(1); no bytes are moved.
    mutating func wrap(_ view: TensorView) throws(EngineError) -> MetalGraphStep.WrappedWeight {
        var found: MetalGraphStep.WrappedWeight?
        let wrapped: Void? = context.withDeviceBuffer(view.bytes) { buffer, offset in
            buffers.append(MetalBufferBox(buffer, backing: view))
            found = MetalGraphStep.WrappedWeight(buffer: buffers.count - 1, offset: offset)
        }
        guard wrapped != nil, let found else {
            throw refusal("could not wrap \(view.descriptor.name) as an MTLBuffer")
        }
        residentByteCount += view.bytes.count
        return found
    }

    /// Copies a small constant to the device, widened to fp32.
    ///
    /// Gains and biases only. They are hundreds of values against a projection's
    /// millions, and widening them here means every fused kernel reads one
    /// element type whatever the checkpoint stored — one fewer variant of every
    /// kernel, and one fewer thing to get wrong for a checkpoint that keeps its
    /// normalisation gains in fp16.
    ///
    /// - Parameter named: the graph's name for the constant, which makes the
    ///   upload shared rather than repeated. It became worth having when a
    ///   normalisation started being folded into every projection that reads it:
    ///   one gain then reaches three call sites, and without this a region would
    ///   dequantise and upload the same row three times per block and hold three
    ///   copies of it. Unnamed callers get a fresh buffer, which is what a
    ///   caller with no graph value to key on needs.
    /// - Complexity: O(*n*) in the constant's elements, or O(1) on a repeat.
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

    /// The binding for a value this region already wrote.
    ///
    /// - Complexity: O(1).
    func binding(of name: String) throws(EngineError) -> MetalGraphStep.Binding {
        guard let slot = slots[name] else { throw refusal("\(name) is read before it is written") }
        return MetalGraphStep.Binding(.buffer(slot))
    }

    /// - Complexity: O(1).
    func shape(of name: String) throws(EngineError) -> TensorShape {
        guard let shape = shapes[name] else {
            throw refusal("\(name) has no shape; a constant cannot be an activation operand")
        }
        return shape
    }

    /// Elements in a value, whether it is an activation or a constant.
    ///
    /// - Complexity: O(1).
    func elementCount(of name: String) throws(EngineError) -> Int {
        if let shape = shapes[name] { return shape.elementCount }
        guard let constant = constants[name] else { throw refusal("\(name) is undefined") }
        return constant.elementCount
    }

    // MARK: - Boundary

    /// Allocates a buffer for every value supplied per token.
    ///
    /// - Complexity: O(*inputs*).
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

    /// Seals the resolution.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` when a
    ///   declared output was never written, which is a lowering bug this catches
    ///   before a token does.
    /// - Complexity: O(*outputs*).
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
        // **Before the constants, the encodings or the groups, because all three
        // are properties of the encode order.** See ``MetalGraphSchedule``: the
        // steps arrive in the order they were lowered, which is a sound order and
        // not the one that puts the most independent launches in a group.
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
            let offset = table.append(step.payload)
            switch step.payload {
            case .append, .attention:
                guard let layer = step.layer else { continue }
                dynamic.append(
                    MetalCompiledGraph.DynamicPayload(
                        offset: offset, payload: step.payload, layer: layer))
            default: continue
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
            attentionLayers: attentionLayers, cacheRequirement: requirement,
            residentByteCount: residentByteCount, activationByteCount: activationByteCount,
            groups: groups, emissionOrder: order)
    }

    /// Cuts `steps` into runs that may be dispatched concurrently.
    ///
    /// Greedy and in order: a step joins the run being built unless it conflicts
    /// with something already in it, and a conflict is the ordinary one — a write
    /// against a read, a read against a write, or two writes. What this removes
    /// is the ~450 implicit barriers a serial encoder inserts, not the handful
    /// the graph genuinely needs.
    ///
    /// **Greedy is enough because the order it walks is no longer the lowering's.**
    /// ``MetalGraphSchedule/levelled(_:)`` has already sorted the steps so that
    /// everything at one level is mutually independent, and a step at level `L`
    /// conflicts with something at `L - 1` by construction — so this cut lands on
    /// the level boundaries and cannot land anywhere else, except to *merge* two
    /// levels it finds nothing between, which is a saving and not a hazard. Run
    /// over an unscheduled list it still returns a sound grouping; it just
    /// returns more of them.
    ///
    /// - Complexity: O(*steps* · *bindings*).
    static func groups(of steps: [MetalGraphStep]) -> [Range<Int>] {
        var groups: [Range<Int>] = []
        var start = 0
        var reads: Set<MetalGraphStep.Source> = []
        var writes: Set<MetalGraphStep.Source> = []
        for (index, step) in steps.enumerated() {
            let stepWrites = Set(step.writes)
            let stepReads = Set(step.reads)
            let conflicts =
                !stepWrites.isDisjoint(with: reads) || !stepWrites.isDisjoint(with: writes)
                || !stepReads.isDisjoint(with: writes)
            if conflicts, index > start {
                groups.append(start..<index)
                start = index
                reads = []
                writes = []
            }
            reads.formUnion(stepReads)
            writes.formUnion(stepWrites)
        }
        if start < steps.count { groups.append(start..<steps.count) }
        return groups
    }

    /// - Complexity: O(1).
    func refusal(_ what: String) -> EngineError {
        .unsupportedOperation(backend: MetalBackend.backendIdentifier.rawValue, operation: what)
    }
}
