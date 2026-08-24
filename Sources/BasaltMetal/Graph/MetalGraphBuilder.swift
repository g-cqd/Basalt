import BasaltCore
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

    var buffers: [MetalBufferBox] = []
    var steps: [MetalGraphStep] = []
    var slots: [String: Int] = [:]
    var shapes: [String: TensorShape] = [:]
    var constants: [String: TensorView] = [:]
    var inputs: [(name: String, buffer: Int, byteCount: Int)] = []
    var attentionLayers: [(layer: Int, tokenCount: Int)] = []
    var requirement: MetalCacheRequirement?
    var residentByteCount = 0

    // MARK: - Buffers

    /// Allocates an fp32 activation buffer for `value` and records its shape.
    ///
    /// - Complexity: O(1); the driver zero-fills.
    @discardableResult
    mutating func activation(_ value: GraphValue) throws(EngineError) -> Int {
        let bytes = Swift.max(value.shape.elementCount, 1) * TensorDataType.float32.byteWidth
        guard bytes <= allocationLimit, let buffer = context.emptyBuffer(byteCount: bytes) else {
            throw EngineError.allocationTooLarge(requested: bytes, limit: allocationLimit)
        }
        buffers.append(MetalBufferBox(buffer))
        slots[value.name] = buffers.count - 1
        shapes[value.name] = value.shape
        return buffers.count - 1
    }

    /// Allocates an fp32 buffer that no graph value names.
    ///
    /// For a lowering that needs somewhere to put a partial result — the
    /// attention split writes one record per chunk, which the combine then reads
    /// — and which therefore has no ``GraphValue`` to be the output of.
    ///
    /// - Complexity: O(1).
    mutating func scratch(elements: Int) throws(EngineError) -> Int {
        let bytes = Swift.max(elements, 1) * TensorDataType.float32.byteWidth
        guard bytes <= allocationLimit, let buffer = context.emptyBuffer(byteCount: bytes) else {
            throw EngineError.allocationTooLarge(requested: bytes, limit: allocationLimit)
        }
        buffers.append(MetalBufferBox(buffer))
        return buffers.count - 1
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
    /// - Complexity: O(*n*) in the constant's elements.
    mutating func materialise(_ view: TensorView) throws(EngineError) -> Int {
        var widened = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &widened)
        guard let buffer = context.copiedBuffer(widened.bytes) else {
            throw refusal("could not upload \(view.descriptor.name)")
        }
        buffers.append(MetalBufferBox(buffer))
        residentByteCount += widened.bytes.count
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
        return MetalGraphProgram(
            steps: steps, buffers: buffers, inputs: inputs, outputs: outputs,
            attentionLayers: attentionLayers, cacheRequirement: requirement,
            residentByteCount: residentByteCount)
    }

    /// - Complexity: O(1).
    func refusal(_ what: String) -> EngineError {
        .unsupportedOperation(backend: MetalBackend.backendIdentifier.rawValue, operation: what)
    }
}
