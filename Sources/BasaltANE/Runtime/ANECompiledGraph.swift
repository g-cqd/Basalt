import BasaltCore
import Synchronization

import struct Foundation.Data

/// A region compiled onto the accelerator, with its weights resident.
///
/// Holding one keeps the loaded model and its constants alive on the device.
/// That residency is the whole point: the same silicon reached through a
/// general graph API, streaming the same weights as inputs, measured 5115
/// GFLOP/s against 9534 here.
///
/// ### Concurrency
/// `Sendable` by way of a `Mutex`, not an actor. Deliberate: `evaluate` is a
/// synchronous call into a daemon and there is nothing to `await`, so an actor
/// would add a hop and a suspension point to a path whose entire budget is
/// 89 µs. The mutex is also genuinely required rather than defensive — one
/// `_ANERequest` holds one set of surfaces, so two concurrent executions would
/// overwrite each other's inputs whatever the daemon did.
public final class ANECompiledGraph: CompiledGraph {
    public let backend: BackendIdentifier
    public let coveredNodes: Range<Int>

    /// Measured cost of one dispatch, independent of shape.
    ///
    /// 89 µs. The dispatcher prices fusion against this number, and it is the
    /// reason a region rather than an operation is the unit here: at one
    /// dispatch per layer, 32 layers is 3.7 ms of floor per token before any
    /// arithmetic, capping the machine near 270 tokens per second.
    public let dispatchOverheadSeconds: Double

    /// The lowered text and blob, kept so a caller can see what was compiled and
    /// so bindings can be resolved by name.
    public let program: MILProgram

    /// The loaded model plus the fp16 staging buffers, behind one lock.
    private let state: Mutex<State>

    /// Everything that must not be touched by two callers at once.
    private struct State: ~Copyable {
        var model: ANEModel
        /// One fp16 buffer per input, allocated at compile so a token never
        /// allocates. Unused for a caller that already holds fp16.
        var inputStaging: [MutableTensor]
        /// One fp16 buffer per output, same reason.
        var outputStaging: [MutableTensor]
    }

    /// Compiles `program` and allocates its staging buffers.
    ///
    /// - Complexity: hundreds of milliseconds, and one allocation per edge.
    ///   Never called inside a token.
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

    /// Runs the region.
    ///
    /// Values are matched to surfaces **by name**, never by position: the
    /// compiler assigns surface indices in ASCII byte order of the mangled
    /// identifier, so a region declaring `(sum, difference)` binds `difference`
    /// to surface 0. ``MILProgram/inputs`` is already in surface order, so the
    /// loop index below *is* the surface index.
    ///
    /// - Parameter cache: ignored, and always nil in practice. No region this
    ///   backend compiles contains an ``GraphOperation/attention`` node — the
    ///   operation is absent from ``ANEGraphConstraints/supportedOperations`` —
    ///   so nothing here reads a cache.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` for a missing
    ///   or mis-sized value.
    /// - Complexity: one dispatch, plus a conversion pass per edge that is not
    ///   already fp16.
    public func execute(
        inputs: [String: TensorView], outputs: inout [String: MutableTensor],
        cache: (any KeyValueCache)?
    ) throws(EngineError) {
        // The caller's tensors are *moved* out of the dictionary rather than
        // copied out of it. `MutableTensor` is copy-on-write, so leaving the
        // dictionary holding a second reference would make the first write into
        // each output allocate — once per token, which is the cost this
        // protocol's preallocated-output design exists to avoid.
        var targets: [MutableTensor] = []
        targets.reserveCapacity(program.outputs.count)
        for binding in program.outputs {
            guard let tensor = outputs.removeValue(forKey: binding.name) else {
                throw refusal("no storage supplied for output \(binding.name)")
            }
            targets.append(tensor)
        }

        // One lock for the whole dispatch. Splitting it would let another caller
        // evaluate between this one's write and its read, and read the wrong
        // token's activations back out of the shared output surfaces.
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

        // Put the tensors back before reporting a failure, so a caller that
        // retries is not handed a dictionary with holes in it.
        for (index, binding) in program.outputs.enumerated() {
            outputs[binding.name] = targets[index]
        }
        if let result { throw result }
    }
}
