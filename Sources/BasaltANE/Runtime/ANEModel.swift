import BasaltCore
import CBasaltANE

import struct Foundation.Data

/// One compiled, loaded region and the surfaces it reads and writes.
///
/// ### Ownership
/// Noncopyable, with a `deinit` that unloads the model and removes its bundle
/// directory. That is the whole lifetime contract: there is no close, no
/// invalidate, and no way to hold a handle to a destroyed model, because the
/// only handle is inside this value and the value cannot be copied. A compiled
/// region costs hundreds of milliseconds to build and holds its weights
/// resident on the device, so leaking one is not a small mistake.
///
/// ### Concurrency
/// Not thread-safe and not `Sendable`. `evaluateWithQoS:options:request:error:`
/// is called against one `_ANERequest` holding one set of surfaces, so two
/// concurrent evaluations would race on the input buffers whatever the daemon
/// does. ``ANECompiledGraph`` wraps this in a `Mutex`, which is also why this
/// type does not try to be safe on its own: one lock in one place beats a lock
/// per method and a false sense of it.
///
/// ### Memory safety
/// `@safe` is an assertion, and this is what it rests on: the pointer is
/// obtained from one function, released by `deinit` and by nothing else, and
/// cannot be copied out because the type is noncopyable. Every method that
/// dereferences it goes through the C bridge, which bounds-checks the index and
/// the length against the surface's own allocated size before it copies a byte
/// — so a wrong index or a wrong length is a returned status, not a fault.
@safe struct ANEModel: ~Copyable {
    private let handle: OpaquePointer

    /// Row geometry of each edge, so a mismatched tensor is refused here rather
    /// than truncated, and so the padded surface layout is applied on every
    /// copy rather than remembered by the caller.
    let inputs: [MILBinding]
    let outputs: [MILBinding]

    /// Compiles and loads `program`, allocating its surfaces.
    ///
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)``
    ///   carrying the phase that failed and the framework's own message.
    ///   Compilation failing here means the emitted MIL is wrong, which is a
    ///   lowering bug; loading failing means the machine would not take it.
    /// - Complexity: hundreds of milliseconds. Callers do this once, at load.
    init(program: MILProgram) throws(EngineError) {
        // Surface sizes, not tensor sizes: the hardware pads every row to 64
        // bytes and a surface allocated to the dense size fails at evaluate.
        let inputs = program.inputs.map(\.surfaceByteCount)
        let outputs = program.outputs.map(\.surfaceByteCount)
        var message = [CChar](repeating: 0, count: 512)
        let created: OpaquePointer? = program.text.withCString { text in
            unsafe program.weights.withUnsafeBytes { weights in
                inputs.withUnsafeBufferPointer { inputSizes in
                    outputs.withUnsafeBufferPointer { outputSizes in
                        unsafe basalt_ane_model_create(
                            text, unsafe strlen(text),
                            weights.baseAddress, weights.count,
                            inputSizes.baseAddress, Int32(inputs.count),
                            outputSizes.baseAddress, Int32(outputs.count),
                            &message, message.count)
                    }
                }
            }
        }
        guard let created = unsafe created else {
            throw refusal("compiling \(program.inputs.count)-input region: \(Self.text(message))")
        }
        unsafe self.handle = created
        self.inputs = program.inputs
        self.outputs = program.outputs
    }

    deinit { unsafe basalt_ane_model_destroy(handle) }

    /// The surface index a named graph input was bound to.
    ///
    /// Callers bind by name because the index is not theirs to predict: the
    /// compiler orders surfaces by the mangled identifier's bytes, so a region
    /// whose inputs are `q`, `k`, `v` binds them `k`, `q`, `v`.
    ///
    /// - Complexity: O(*inputs*), on a list that is at most a handful long.
    func inputIndex(named name: String) -> Int? { inputs.firstIndex { $0.name == name } }

    /// The surface index a named graph output was bound to.
    ///
    /// - Complexity: O(*outputs*).
    func outputIndex(named name: String) -> Int? { outputs.firstIndex { $0.name == name } }

    /// Copies an input tensor into its surface.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when the tensor
    ///   is not exactly the size the region was compiled for. Not a warning: a
    ///   short write leaves the tail of the surface holding the previous token's
    ///   activations, which produces output that looks almost right.
    /// - Complexity: O(*bytes*).
    func write(_ bytes: Data, toInput index: Int) throws(EngineError) {
        guard index >= 0, index < inputs.count else {
            throw EngineError.shapeMismatch(expected: [inputs.count], actual: [index])
        }
        let binding = inputs[index]
        guard bytes.count == binding.byteCount else {
            throw EngineError.shapeMismatch(expected: [binding.byteCount], actual: [bytes.count])
        }
        let layout = binding.layout
        let status = unsafe bytes.withUnsafeBytes { source in
            unsafe basalt_ane_model_write_input(
                handle, Int32(index), source.baseAddress,
                layout.rowByteCount, layout.rowStrideByteCount, layout.rowCount)
        }
        guard status == 0 else {
            throw refusal("writing input \(index): surface status \(status)")
        }
    }

    /// Copies an output surface into a tensor.
    ///
    /// - Complexity: O(*bytes*).
    func read(output index: Int, into tensor: inout MutableTensor) throws(EngineError) {
        guard index >= 0, index < outputs.count else {
            throw EngineError.shapeMismatch(expected: [outputs.count], actual: [index])
        }
        let binding = outputs[index]
        guard tensor.bytes.count == binding.byteCount else {
            throw EngineError.shapeMismatch(
                expected: [binding.byteCount], actual: [tensor.bytes.count])
        }
        let layout = binding.layout
        let status = unsafe tensor.withUnsafeMutableBytes { destination in
            unsafe basalt_ane_model_read_output(
                handle, Int32(index), destination.baseAddress,
                layout.rowByteCount, layout.rowStrideByteCount, layout.rowCount)
        }
        guard status == 0 else {
            throw refusal("reading output \(index): surface status \(status)")
        }
    }

    /// Runs one inference.
    ///
    /// - Complexity: one dispatch. 89–116 µs of floor whatever the shape, plus
    ///   the region's arithmetic.
    func evaluate() throws(EngineError) {
        var message = [CChar](repeating: 0, count: 512)
        let status = unsafe basalt_ane_model_evaluate(handle, &message, message.count)
        guard status == 0 else { throw refusal(Self.text(message)) }
    }

    /// Turns the C bridge's error buffer into a Swift string.
    private static func text(_ buffer: [CChar]) -> String {
        String(
            decoding: buffer.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) },
            as: UTF8.self)
    }
}

import func Darwin.strlen
