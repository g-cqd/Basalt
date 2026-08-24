import BasaltCore
import Foundation
import Metal

/// The per-step encoding, and the two copies at the region's boundary.
///
/// Everything here runs about 540 times per token inside one command buffer, so
/// it is written to do the least a dispatch can be given: a pipeline, the
/// buffers the kernel declares, one small constant, and a threadgroup count that
/// was computed at compile time.
extension MetalCompiledGraph {
    /// The two cache planes and the element type that selects a kernel,
    /// resolved once for a whole submission.
    ///
    /// A cache is a per-call argument, so these are the only three things a step
    /// cannot have resolved at compile time — and they are the same three for
    /// every step of one submission. Reading them once turns what was a branch
    /// and two optional-chained property loads per binding into a register.
    struct Residency {
        let keys: (any MTLBuffer)?
        let values: (any MTLBuffer)?
        let element: TensorDataType
        let capacity: UInt32

        init(_ cache: MetalKeyValueCache?) {
            keys = cache?.planes.keys
            values = cache?.planes.values
            element = cache?.elementType ?? .float32
            capacity = UInt32(cache?.shape.capacity ?? 0)
        }
    }

    /// Encodes one step.
    ///
    /// Reads exactly one array element. Everything it needs — the pipeline
    /// object, each binding's buffer, the scratch length, the threadgroup
    /// geometry — was resolved when the region was compiled; see
    /// ``MetalStepEncoding``.
    ///
    /// - Complexity: O(*bindings*), which is at most six.
    func encode(
        _ index: Int, on encoder: any MTLComputeCommandEncoder,
        plans: [MetalKeyValueCache.AppendPlan?], residency: Residency
    ) {
        let encoding = program.encodings[index]
        if let pipeline = encoding.pipeline {
            encoder.setComputePipelineState(pipeline.of(residency.element))
        }
        for binding in encoding.bindings {
            let buffer: (any MTLBuffer)?
            switch binding.plane {
            case .none: buffer = binding.buffer
            case .keys: buffer = residency.keys
            case .values: buffer = residency.values
            }
            guard let buffer else { continue }
            encoder.setBuffer(buffer, offset: 0, index: binding.index)
        }
        if let scratch = encoding.scratch {
            encoder.setThreadgroupMemoryLength(
                residency.element == .float32 ? scratch.float32 : scratch.float16, index: 0)
        }
        let plan = encoding.layer.flatMap { $0 < plans.count ? plans[$0] : nil }
        setPayload(encoding, on: encoder, plan: plan, capacity: residency.capacity)
        encoder.dispatchThreadgroups(
            encoding.threadgroups, threadsPerThreadgroup: encoding.threadsPerThreadgroup)
    }

    /// Sets the step's constant, filling in the ring state a token decides.
    ///
    /// The two cache-touching forms are the only ones that are not fully
    /// resolved at compile: `capacity` is the cache's, and `slot`, `length` and
    /// `start` are where this token's position lands in the ring and what the
    /// reduction after it can see.
    ///
    /// - Complexity: O(1).
    private func setPayload(
        _ step: MetalStepEncoding, on encoder: any MTLComputeCommandEncoder,
        plan: MetalKeyValueCache.AppendPlan?, capacity: UInt32
    ) {
        switch step.payload {
        case .gemv(var parameters):
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<GEMVParams>.stride, index: step.payloadIndex)
        case .gemm(var parameters, var offset):
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<GEMMParams>.stride, index: step.payloadIndex)
            unsafe encoder.setBytes(
                &offset, length: MemoryLayout<UInt32>.stride, index: step.payloadIndex + 1)
        case .norm(var parameters):
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<NormParams>.stride, index: step.payloadIndex)
        case .rope(var parameters):
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<RopeParams>.stride, index: step.payloadIndex)
        case .elementwise(var parameters):
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<ElementwiseParams>.stride,
                index: step.payloadIndex)
        case .append(var parameters):
            parameters.capacity = capacity
            parameters.slot = UInt32(plan?.slot ?? 0)
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<CacheParams>.stride, index: step.payloadIndex)
        case .attention(var parameters):
            parameters.capacity = capacity
            parameters.length = UInt32(plan?.length ?? 0)
            parameters.start = UInt32(plan?.start ?? 0)
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<AttentionParams>.stride,
                index: step.payloadIndex)
        }
    }

    // MARK: - The boundary

    /// Copies every per-token input into its device buffer.
    ///
    /// Copied rather than wrapped, and the asymmetry with the weights is the
    /// same one the per-operation path already makes: weights are megabytes read
    /// every token and are wrapped once, while these five values are a few
    /// kilobytes whose copy is unmeasurable and which arrive in whatever
    /// `MutableTensor` the caller happens to hold.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a missing or
    ///   mis-sized value.
    /// - Complexity: O(*bytes*), a few kilobytes per token.
    func stage(_ inputs: [String: TensorView]) throws(EngineError) {
        for input in program.inputs {
            guard let view = inputs[input.name] else {
                throw refusal("no value supplied for input \(input.name)")
            }
            guard view.bytes.count == input.byteCount else {
                throw EngineError.shapeMismatch(
                    expected: [input.byteCount], actual: [view.bytes.count])
            }
            let destination = program.buffers[input.buffer].buffer
            let byteCount = input.byteCount
            unsafe view.bytes.withUnsafeBytes { raw in
                guard let source = raw.baseAddress else { return }
                unsafe destination.contents().copyMemory(from: source, byteCount: byteCount)
            }
        }
    }

    /// Copies one output buffer back into the caller's storage.
    ///
    /// - Complexity: O(*bytes*) — 196 KB for a logit row, measured under a
    ///   microsecond.
    func read(_ index: Int, into tensor: inout MutableTensor) {
        let source = program.buffers[index].buffer
        let byteCount = tensor.bytes.count
        unsafe tensor.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            unsafe base.copyMemory(from: source.contents(), byteCount: byteCount)
        }
    }
}
