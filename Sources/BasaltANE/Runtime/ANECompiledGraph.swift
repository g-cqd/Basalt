public import BasaltCore
public import Metal
import Synchronization

import struct Foundation.Data

/// `Sendable` via a `Mutex`, not an actor: `evaluate` is a synchronous daemon call with nothing to `await`, and an actor's hop would cost more than the 89 µs budget; the mutex is also required, not defensive — one `_ANERequest` holds one set of surfaces, so concurrent executions would overwrite each other's inputs.
public final class ANECompiledGraph: CompiledGraph {
    public let backend: BackendIdentifier
    public let coveredNodes: Range<Int>

    /// 89 µs, independent of shape — what the dispatcher prices fusion against; it is why a region, not an operation, is this backend's unit of work.
    public let dispatchOverheadSeconds: Double

    public let program: MILProgram

    let state: Mutex<State>

    struct State: ~Copyable {
        var model: ANEModel
        var inputStaging: [MutableTensor]
        var outputStaging: [MutableTensor]
    }

    init(
        program: MILProgram, backend: BackendIdentifier, coveredNodes: Range<Int>,
        dispatchOverheadSeconds: Double
    ) throws(EngineError) {
        self.program = program
        self.backend = backend
        self.coveredNodes = coveredNodes
        self.dispatchOverheadSeconds = dispatchOverheadSeconds
        // On architectures where live precompiled HWX loading is verified (M2 Pro `h14s`, M3 `h15g`),
        // try the on-disk HWX cache first (eliminating repeat Apple MIL compilation); otherwise fall
        // straight through to `_ANEInMemoryModel` (e.g. M1 `h13g`).
        let model: ANEModel
        if let cached = ANEHWXCache.loadOrCompile(program: program) {
            model = cached
        } else {
            model = try ANEModel(program: program)
        }
        state = Mutex(
            State(
                model: consume model,
                inputStaging: try Self.makeStaging(program.inputs),
                outputStaging: try Self.makeStaging(program.outputs)))
    }

    init(
        precompiledHWX hwx: Data,
        program: MILProgram,
        backend: BackendIdentifier,
        coveredNodes: Range<Int>,
        dispatchOverheadSeconds: Double
    ) throws(EngineError) {
        self.program = program
        self.backend = backend
        self.coveredNodes = coveredNodes
        self.dispatchOverheadSeconds = dispatchOverheadSeconds
        let model = try ANEModel(
            precompiledHWX: hwx, inputs: program.inputs, outputs: program.outputs)
        state = Mutex(
            State(
                model: consume model,
                inputStaging: try Self.makeStaging(program.inputs),
                outputStaging: try Self.makeStaging(program.outputs)))
    }

    private static func makeStaging(_ bindings: [MILBinding]) throws(EngineError) -> [MutableTensor] {
        var buffers: [MutableTensor] = []
        buffers.reserveCapacity(bindings.count)
        for binding in bindings {
            buffers.append(
                MutableTensor(
                    dataType: .float16,
                    shape: try TensorShape([binding.layout.elementCount])))
        }
        return buffers
    }

    /// Surfaces are matched by name, never position — but `program.inputs` is already in surface (mangled-identifier) order, so the loop index below happens to equal the surface index.
    public func execute(
        inputs: [String: TensorView], outputs: inout [String: MutableTensor],
        cache: (any KeyValueCache)?
    ) throws(EngineError) {
        var targets: [MutableTensor] = []
        targets.reserveCapacity(program.outputs.count)
        for binding in program.outputs {
            guard let tensor = outputs.removeValue(forKey: binding.name) else {
                throw refusal("no storage supplied for output \(binding.name)")
            }
            targets.append(tensor)
        }

        // One lock for the whole dispatch: splitting it would let another caller's evaluate interleave between this one's write and read, reading back the wrong token's activations.
        let result = state.withLock { (state) -> EngineError? in
            do throws(EngineError) {
                for (index, binding) in program.inputs.enumerated() {
                    guard let view = inputs[binding.name] else {
                        throw refusal("no value supplied for input \(binding.name)")
                    }
                    let staged = try ANEBoundary.load(view, into: &state.inputStaging[index])
                    try state.model.write(staged ?? view.bytes, toInput: index)
                }
                try state.model.evaluate()
                for index in targets.indices {
                    if ANEBoundary.readsDirectly(into: targets[index]) {
                        try state.model.read(output: index, into: &targets[index])
                    } else {
                        try state.model.read(output: index, into: &state.outputStaging[index])
                        try ANEBoundary.store(state.outputStaging[index], into: &targets[index])
                    }
                }
                return nil
            } catch {
                return error
            }
        }

        for (index, binding) in program.outputs.enumerated() {
            outputs[binding.name] = targets[index]
        }
        if let result { throw result }
    }

    /// Whether the underlying ANE model mapped its IOSurfaces for `_ANEClient` direct evaluation (`doEvaluateDirectWithModel:`).
    public var usesDirectEvaluate: Bool {
        state.withLock { $0.model.usesDirectEvaluate }
    }

    /// Creates a zero-copy `MTLBuffer` (`MTLResourceStorageModeShared`) backed directly by the unified-memory
    /// pages of the named input (`isOutput == false`) or output (`isOutput == true`) `IOSurface`.
    public func makeZeroCopyMetalBuffer(
        forInput name: String, device: any MTLDevice
    ) -> (buffer: any MTLBuffer, layout: ANETensorLayout)? {
        zeroCopyBuffer(named: name, isOutput: false, bindings: program.inputs, device: device)
    }

    public func makeZeroCopyMetalBuffer(
        forOutput name: String, device: any MTLDevice
    ) -> (buffer: any MTLBuffer, layout: ANETensorLayout)? {
        zeroCopyBuffer(named: name, isOutput: true, bindings: program.outputs, device: device)
    }

    private func zeroCopyBuffer(
        named name: String, isOutput: Bool, bindings: [MILBinding], device: any MTLDevice
    ) -> (buffer: any MTLBuffer, layout: ANETensorLayout)? {
        guard let idx = bindings.firstIndex(where: { $0.name == name }) else { return nil }
        let layout = bindings[idx].layout
        return state.withLock { state in
            guard let region = unsafe state.model.surfaceRegion(isOutput: isOutput, index: idx),
                let buf = unsafe device.makeBuffer(
                    bytesNoCopy: region.base, length: region.allocBytes,
                    options: .storageModeShared, deallocator: nil)
            else { return nil }
            return (buf, layout)
        }
    }

    /// Executes the compiled ANE region assuming its `IOSurface`-backed `MTLBuffer` inputs have already
    /// been populated in place by a completed GPU command buffer (zero CPU staging or `memcpy`!).
    public func evaluateInPlace() throws(EngineError) {
        let err = state.withLock { (state) -> EngineError? in
            do throws(EngineError) {
                try state.model.evaluate()
                return nil
            } catch {
                return error
            }
        }
        if let err { throw err }
    }
}
