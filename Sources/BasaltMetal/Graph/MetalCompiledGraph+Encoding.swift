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
    /// object, each binding's buffer, the scratch length, where its constant
    /// lives, the threadgroup geometry — was resolved when the region was
    /// compiled; see ``MetalStepEncoding``. The ring state a token decides was
    /// written into the constant table by ``patch(plans:capacity:)`` before any
    /// of this ran.
    ///
    /// - Parameter constants: the table this step's payload lives in, or `nil`
    ///   for the region's own. A chained submission has its own, holding N sets
    ///   of every constant a step differs on between one chained step and the
    ///   next.
    /// - Complexity: O(*bindings*), which is at most six.
    func encode(
        _ index: Int, on encoder: any MTLComputeCommandEncoder, residency: Residency,
        using plan: [MetalStepEncoding]? = nil, constants table: (any MTLBuffer)? = nil
    ) {
        let payloads = table ?? program.constants.buffer
        let encoding = (plan ?? program.encodings)[index]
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
        for constant in encoding.constants {
            if constant.rebind {
                encoder.setBuffer(payloads, offset: constant.offset, index: constant.index)
            } else {
                encoder.setBufferOffset(constant.offset, index: constant.index)
            }
        }
        encoder.dispatchThreadgroups(
            encoding.threadgroups, threadsPerThreadgroup: encoding.threadsPerThreadgroup)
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
