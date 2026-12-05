import BasaltCore
import CBasaltANE

import func Darwin.strlen
import struct Foundation.Data

/// One compiled, loaded region and the surfaces it reads and writes.
///
/// Noncopyable; `deinit` unloads the model and removes its bundle directory — the only handle lives in this value, so there is no way to reference a destroyed model.
/// Not thread-safe and not `Sendable`: one `_ANERequest` holds one set of surfaces, so two concurrent evaluations would race on the input buffers; `ANECompiledGraph` serializes access with a `Mutex` instead.
/// `@safe` rests on every dereferencing method going through the C bridge, which bounds-checks index and length against the surface's own allocated size before copying — a wrong one is a returned status, not a fault.
@safe struct ANEModel: ~Copyable {
    private let handle: OpaquePointer

    /// Row geometry per edge: refuses a mismatched tensor here rather than truncating it, and applies the padded surface layout on every copy.
    let inputs: [MILBinding]
    let outputs: [MILBinding]

    init(program: MILProgram) throws(EngineError) {
        // Surface sizes, not tensor sizes: the hardware pads every row to 64 bytes; a surface sized to the dense tensor fails at evaluate.
        let inputs = program.inputs.map(\.surfaceByteCount)
        let outputs = program.outputs.map(\.surfaceByteCount)
        var message = [CChar](repeating: 0, count: 512)
        let created: OpaquePointer? = program.text.withCString { text in
            // @dl:accept -- BasaltANE and standalone BasaltSilicon both wrap CBasaltANE without coupling modules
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

    init(
        precompiledHWX hwx: Data,
        inputs: [MILBinding],
        outputs: [MILBinding]
    ) throws(EngineError) {
        let inputSizes = inputs.map(\.surfaceByteCount)
        let outputSizes = outputs.map(\.surfaceByteCount)
        // @dl:accept -- BasaltANE and standalone BasaltSilicon both call basalt_ane_model_create_hwx without coupling modules
        var message = [CChar](repeating: 0, count: 512)
        let created: OpaquePointer? = unsafe hwx.withUnsafeBytes { hwxBuf in
            inputSizes.withUnsafeBufferPointer { inBuf in
                outputSizes.withUnsafeBufferPointer { outBuf in
                    unsafe basalt_ane_model_create_hwx(
                        hwxBuf.baseAddress?.assumingMemoryBound(to: UInt8.self), hwx.count,
                        inBuf.baseAddress, Int32(inputSizes.count),
                        outBuf.baseAddress, Int32(outputSizes.count),
                        &message, message.count)
                }
            }
        }
        guard let created = unsafe created else {
            throw refusal("loading precompiled HWX: \(Self.text(message))")
        }
        unsafe self.handle = created
        self.inputs = inputs
        self.outputs = outputs
    }

    deinit { unsafe basalt_ane_model_destroy(handle) }

    /// Callers bind by name, not position: the compiler orders surfaces by the mangled identifier's bytes (`q,k,v` binds as `k,q,v`), not declaration order.
    func inputIndex(named name: String) -> Int? { inputs.firstIndex { $0.name == name } }

    func outputIndex(named name: String) -> Int? { outputs.firstIndex { $0.name == name } }

    /// A short write is refused, not truncated: it would leave the surface's tail holding the previous token's activations, producing output that looks almost right.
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

    func evaluate() throws(EngineError) {
        var message = [CChar](repeating: 0, count: 512)
        let status = unsafe basalt_ane_model_evaluate(handle, &message, message.count)
        guard status == 0 else { throw refusal(Self.text(message)) }
    }

    /// Internal access for `ANESharedEventPair` hardware-event submission.
    var rawHandle: OpaquePointer { unsafe handle }

    var usesDirectEvaluate: Bool {
        unsafe basalt_ane_model_uses_direct_evaluate(handle) != 0
    }

    func surfaceRegion(isOutput: Bool, index: Int) -> (base: UnsafeMutableRawPointer, allocBytes: Int)? {
        var allocSize: Int = 0
        guard
            let base = unsafe basalt_ane_model_surface_base(
                handle, isOutput ? 1 : 0, Int32(index), &allocSize),
            allocSize > 0
        else { return nil }
        return unsafe (base, allocSize)
    }

    private static func text(_ buffer: [CChar]) -> String {
        String(
            decoding: buffer.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) },
            as: UTF8.self)
    }
}
