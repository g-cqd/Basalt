public import BasaltCore
import Synchronization

import struct Foundation.Data

/// `Sendable` via a `Mutex`, not an actor: `evaluate` is a synchronous daemon call with nothing to `await`, and an actor's hop would cost more than the 89 µs budget; the mutex is also required, not defensive — one `_ANERequest` holds one set of surfaces, so concurrent executions would overwrite each other's inputs.
public final class ANECompiledGraph: CompiledGraph {
    public let backend: BackendIdentifier
    public let coveredNodes: Range<Int>

    /// 89 µs, independent of shape — what the dispatcher prices fusion against; it is why a region, not an operation, is this backend's unit of work.
    public let dispatchOverheadSeconds: Double

    public let program: MILProgram

    private let state: Mutex<State>

    private struct State: ~Copyable {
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
        let model = try ANEModel(program: program)
        func staging(_ bindings: [MILBinding]) throws(EngineError) -> [MutableTensor] {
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
        state = Mutex(
            State(
                model: consume model,
                inputStaging: try staging(program.inputs),
                outputStaging: try staging(program.outputs)))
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
}
