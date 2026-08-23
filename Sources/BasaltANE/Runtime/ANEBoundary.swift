import BasaltCore

import struct Foundation.Data

/// Conversion at the edge of a compiled region.
///
/// A region's inputs and outputs are fp16 because nothing else compiles, and
/// the rest of the engine works in fp32 because that is what the correctness
/// oracle produces. Something has to narrow and widen, and doing it here means
/// it is done once, in a place with a test, rather than at every call site.
///
/// The cost is real and is the reason this is documented rather than hidden: a
/// 4096-wide decode activation is 8 KiB and converting it is a pass over 4096
/// elements, against a dispatch floor of 89 µs. Handing this backend fp16
/// activations skips it entirely, which is what a caller in a hot loop should
/// do — and is why ``load(_:into:)`` checks for that case first.
enum ANEBoundary {
    /// Narrows a view into an fp16 scratch tensor, or reports that no
    /// conversion is needed.
    ///
    /// - Returns: `nil` when `view` is already fp16 of the right size, so the
    ///   caller can pass its bytes straight through without touching `scratch`.
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` on a size
    ///   disagreement, which at a region boundary means the graph and the
    ///   caller disagree about the shape.
    /// - Complexity: O(*elements*), or O(1) when no conversion is needed.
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
        // Goes through the shared dequantiser rather than a private fp32 reader,
        // so a quantised activation — unusual, but expressible — works for free
        // and cannot disagree with the oracle about a packing.
        var widened = MutableTensor(dataType: .float32, shape: view.shape)
        try BlockDequantiser.dequantise(view, into: &widened)
        let values = try widened.toFloat32Array()
        scratch.withMutableSpan(of: Float16.self) { destination in
            for index in 0..<destination.count {
                destination[index] = Float16(values[index])
            }
        }
        return scratch.bytes
    }

    /// Widens fp16 scratch into the caller's tensor, or reports that the read
    /// can land in the caller's storage directly.
    ///
    /// - Returns: `true` when `tensor` is fp16 and the region's bytes can be
    ///   read straight into it.
    /// - Complexity: O(1).
    static func readsDirectly(into tensor: borrowing MutableTensor) -> Bool {
        tensor.dataType == .float16
    }

    /// Widens an fp16 scratch tensor into an fp32 one.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` on a count
    ///   disagreement, and ``EngineError/unsupportedQuantisation(_:)`` for an
    ///   output element type that is neither fp16 nor fp32 — an integer output
    ///   from a region whose every edge is fp16 is a caller mistake, not a
    ///   conversion.
    /// - Complexity: O(*elements*).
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
            for index in 0..<destination.count { destination[index] = values[index] }
        }
    }
}
