import BasaltCore

import struct Foundation.Data

/// Conversion at the edge of a compiled region: regions are fp16-only (nothing else compiles), the rest of the engine is fp32.
enum ANEBoundary {
    /// Returns `nil` when `view` is already fp16 of the right size, so the caller can pass its bytes straight through without touching `scratch`.
    static func load(
        _ view: TensorView, into scratch: inout MutableTensor
    ) throws(EngineError) -> Data? {
        if view.quantisation == .none(.float16) {
            guard view.bytes.count == scratch.bytes.count else {
                throw EngineError.shapeMismatch(
                    expected: [scratch.bytes.count], actual: [view.bytes.count])
            }
            return nil
        }
        guard view.elementCount == scratch.elementCount else {
            throw EngineError.shapeMismatch(
                expected: [scratch.elementCount], actual: [view.elementCount])
        }
        // Goes through the shared dequantiser, not a private fp32 reader, so a quantised activation cannot disagree with the oracle about a packing.
        var widened = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &widened)
        let values = try widened.toFloat32Array()
        scratch.withMutableSpan(of: Float16.self) { destination in
            for index in 0 ..< destination.count {
                destination[index] = Float16(values[index])
            }
        }
        return scratch.bytes
    }

    static func readsDirectly(into tensor: borrowing MutableTensor) -> Bool {
        tensor.dataType == .float16
    }

    /// Refuses any output type but fp32: an integer output from a region whose every edge is fp16 is a caller mistake, not a conversion this can perform.
    static func store(
        _ scratch: borrowing MutableTensor, into tensor: inout MutableTensor
    ) throws(EngineError) {
        guard tensor.dataType == .float32 else {
            throw EngineError.unsupportedQuantisation(
                "a compiled region writes f16; \(tensor.dataType.rawValue) is not a widening of it")
        }
        guard scratch.elementCount == tensor.elementCount else {
            throw EngineError.shapeMismatch(
                expected: [scratch.elementCount], actual: [tensor.elementCount])
        }
        let values = try scratch.toFloat32Array()
        tensor.withMutableSpan(of: Float.self) { destination in
            for index in 0 ..< destination.count { destination[index] = values[index] }
        }
    }
}
