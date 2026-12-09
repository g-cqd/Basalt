import BasaltCore
import Foundation
import Metal
import Synchronization

/// The per-step encoding, and the two copies at the region's boundary.
extension MetalCompiledGraph {
    /// The two cache planes and element type that select a kernel, resolved once per submission since a cache is a per-call argument.
    struct Residency {
        let keys: (any MTLBuffer)?
        let values: (any MTLBuffer)?
        let convolution: (any MTLBuffer)?
        let delta: (any MTLBuffer)?
        let savedConvolution: (any MTLBuffer)?
        let savedDelta: (any MTLBuffer)?
        let element: TensorDataType
        let storage: QuantisationScheme
        let capacity: UInt32

        init(_ cache: MetalKeyValueCache?) {
            keys = cache?.planes.keys
            values = cache?.planes.values
            convolution = cache?.recurrentPlanes?.convolution
            delta = cache?.recurrentPlanes?.delta
            let saved = cache?.recurrentCheckpoint.withLock { ($0.convolution, $0.delta) }
            savedConvolution = saved?.0
            savedDelta = saved?.1
            element = cache?.elementType ?? .float32
            storage = cache?.shape.storage ?? .none(.float32)
            capacity = UInt32(cache?.shape.capacity ?? 0)
        }
    }

    /// Encodes one step from state already resolved at compile time; the ring state a token decides must already be written into the constant table by `patch(plans:capacity:)` before this runs, or it reads stale state.
    ///
    /// `constants`: nil for the region's own table, or a chained submission's table holding N sets of every constant that differs per chained step.
    func encode(
        _ index: Int, on encoder: any MTLComputeCommandEncoder, residency: Residency,
        using plan: [MetalStepEncoding]? = nil, constants table: (any MTLBuffer)? = nil
    ) {
        let payloads = table ?? program.constants.buffer
        let encoding = (plan ?? program.encodings)[index]
        if let pipeline = encoding.pipeline {
            encoder.setComputePipelineState(pipeline.of(residency.storage))
        }
        for binding in encoding.bindings {
            let buffer: (any MTLBuffer)?
            switch binding.plane {
                case .none: buffer = binding.buffer
                case .keys: buffer = residency.keys
                case .values: buffer = residency.values
                case .convolution: buffer = residency.convolution
                case .delta: buffer = residency.delta
                case .savedConvolution: buffer = residency.savedConvolution
                case .savedDelta: buffer = residency.savedDelta
            }
            guard let buffer else { continue }
            encoder.setBuffer(buffer, offset: binding.offset, index: binding.index)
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

    /// Multi-sequence batched encode: each cache-plane binding selects `residencies[binding.sequenceIndex]`.
    func encode(
        _ index: Int, on encoder: any MTLComputeCommandEncoder, residencies: [Residency]
    ) {
        let payloads = program.constants.buffer
        let encoding = program.encodings[index]
        let stepResidency = residencies[program.steps[index].sequenceIndex]
        if let pipeline = encoding.pipeline {
            encoder.setComputePipelineState(pipeline.of(stepResidency.storage))
        }
        for binding in encoding.bindings {
            let residency = residencies[binding.sequenceIndex]
            let buffer: (any MTLBuffer)? =
                switch binding.plane {
                    case .none: binding.buffer
                    case .keys: residency.keys
                    case .values: residency.values
                    case .convolution: residency.convolution
                    case .delta: residency.delta
                    case .savedConvolution: residency.savedConvolution
                    case .savedDelta: residency.savedDelta
                }
            guard let buffer else { continue }
            encoder.setBuffer(buffer, offset: binding.offset, index: binding.index)
        }
        if let scratch = encoding.scratch {
            encoder.setThreadgroupMemoryLength(
                stepResidency.element == .float32 ? scratch.float32 : scratch.float16, index: 0)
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

    func read(_ index: Int, into tensor: inout MutableTensor) {
        let source = program.buffers[index].buffer
        let byteCount = tensor.bytes.count
        unsafe tensor.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            unsafe base.copyMemory(from: source.contents(), byteCount: byteCount)
        }
    }
}
