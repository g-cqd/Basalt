import BasaltCore
import Foundation
import Metal

extension MetalBackend {
    /// Unpacks quantised weights into fp32 on the GPU.
    ///
    /// This primitive earns its place twice. It is what lets the dispatcher run
    /// a packing some *other* backend cannot read, and it is the harness that
    /// makes the GEMV kernels checkable: a dot product can hide a decoder bug by
    /// summing it away, while this writes every weight where a test can compare
    /// it element for element against ``BlockDequantiser``. Both kernels call
    /// the same shader-side decoder, so the check covers the code the GEMV runs.
    ///
    /// - Throws: ``EngineError/shapeMismatch(expected:actual:)`` when the output
    ///   is not the tensor's element count,
    ///   ``EngineError/unsupportedQuantisation(_:)`` for a packing no kernel here
    ///   reads or an output that is not fp32, or
    ///   ``EngineError/allocationTooLarge(requested:limit:)`` when the fp32
    ///   result exceeds what the device allocates in one piece.
    /// - Complexity: O(*n*) in weights, one pass, no host-side unpacking.
    public func dequantise(
        _ view: TensorView, into output: inout MutableTensor
    ) throws(EngineError) {
        guard output.elementCount == view.elementCount else {
            throw EngineError.shapeMismatch(
                expected: [view.elementCount], actual: [output.elementCount])
        }
        guard output.dataType == .float32 else {
            throw EngineError.unsupportedQuantisation(
                "dequantise target must be f32, got \(output.dataType.rawValue)")
        }
        guard MetalPacking.of(view.quantisation) != nil else {
            // `.none(f16)` and `.none(f32)` are in `supportedQuantisations`
            // because the dense kernels read them, so they can arrive here. A
            // widening copy is not worth a kernel: at the measured 80 µs
            // submission floor the round trip costs more than the copy, and
            // there is one obviously-right implementation already.
            if case .none = view.quantisation {
                return try BlockDequantiser.dequantise(view, into: &output)
            }
            throw EngineError.unsupportedQuantisation(
                "no Metal kernel reads \(view.quantisation)")
        }
        guard view.elementCount > 0 else { return }
        let unpacked = try dequantisedBuffer(view)
        output = try MutableTensor(
            dataType: .float32, shape: output.shape,
            bytes: unsafe Data(bytes: unpacked.contents(), count: unpacked.length))
    }

    /// Unpacks `view` into a device buffer of fp32 weights and returns it.
    ///
    /// Kept separate from ``dequantise(_:into:)`` so the quantised prefill path
    /// can consume the result where it already is. Copying it to the host only
    /// to wrap it again would move the whole matrix across the bus twice for no
    /// reason — 75 MB of pointless traffic on a 3072x3072 projection.
    ///
    /// - Throws: ``EngineError/allocationTooLarge(requested:limit:)`` when the
    ///   fp32 result exceeds the device's single-allocation ceiling — 8.888 GiB
    ///   here, below the 13.00 GiB working set, so this fires on matrices that
    ///   would otherwise fit and the caller must split by rows.
    /// - Complexity: O(*n*) in weights.
    func dequantisedBuffer(_ view: TensorView) throws(EngineError) -> any MTLBuffer {
        guard let packing = MetalPacking.of(view.quantisation) else {
            throw EngineError.unsupportedQuantisation(
                "no Metal kernel reads \(view.quantisation)")
        }
        let units = packing.unitCount(forElements: view.elementCount)
        let outputBytes = view.elementCount * TensorDataType.float32.byteWidth
        try checkAllocation(outputBytes)

        var parameters = DequantiseParams(
            unitCount: UInt32(units), weightOffset: 0,
            groupSize: UInt32(view.quantisation.blockElementCount), groupsPerRow: 0)
        let planes = try siblingPlanes(of: view, needed: packing.hasSiblingPlanes)
        var failure: EngineError?
        var produced: (any MTLBuffer)?
        // The closure yields `Void` and reports through the two captured
        // variables. Returning the buffer out of it instead would make the wrap
        // helper's generic result an `Optional` of an `Optional`, where "the
        // wrap failed" and "the dispatch failed" become indistinguishable.
        let wrapped: Void? = context.withDeviceBuffer(view.bytes) { weights, offset in
            guard let result = context.emptyBuffer(byteCount: outputBytes) else {
                failure = .allocationTooLarge(
                    requested: outputBytes, limit: capabilities.maxAllocationBytes)
                return
            }
            parameters.weightOffset = UInt32(offset)
            failure = context.dispatch(
                packing.dequantise,
                threadgroups: units.dividedRoundingUp(
                    by: packing.dequantise.threadsPerThreadgroup)
            ) { encoder in
                encoder.setBuffer(weights, offset: 0, index: 0)
                encoder.setBuffer(result, offset: 0, index: 1)
                unsafe encoder.setBytes(
                    &parameters, length: MemoryLayout<DequantiseParams>.stride, index: 2)
                if let planes {
                    encoder.setBuffer(planes.scales, offset: 0, index: 3)
                    encoder.setBuffer(planes.biases, offset: 0, index: 4)
                }
            }
            if failure == nil { produced = result }
        }
        if let failure { throw failure }
        guard wrapped != nil, let produced else {
            throw EngineError.unsupportedOperation(
                backend: Self.backendIdentifier.rawValue,
                operation: "could not wrap \(view.descriptor.name) as an MTLBuffer")
        }
        return produced
    }

    /// The scale and bias planes MLX stores beside the weights.
    ///
    /// Copied rather than wrapped, unlike the weights, because at four bits and
    /// group 64 the two planes together are one thirty-second of the weight
    /// bytes and copying them keeps the borrow nesting shallow enough to read.
    ///
    /// **Known cost, measured.** Unlike the weights, this copy happens on every
    /// call: ``WeightBufferCache`` keys on a page range and these go through
    /// ``MetalContext/copiedBuffer(_:)``, which does not consult it. It shows up
    /// as MLX being the slowest packing at 3072x3072 decode — 878 µs against 614
    /// for Q4_K, which moves *more* bytes. Fixing it means giving the kernel a
    /// byte offset for each plane the way the weights already have one, and is
    /// left undone rather than half-done.
    ///
    /// - Returns: `nil` when this packing has no sibling planes.
    /// - Throws: ``EngineError/unsupportedQuantisation(_:)`` when a packing that
    ///   needs them arrived without them, which is a loader bug rather than a
    ///   user error and must not decode as zeros.
    /// - Complexity: O(*n*) in group count.
    func siblingPlanes(
        of view: TensorView, needed: Bool
    ) throws(EngineError) -> (scales: any MTLBuffer, biases: any MTLBuffer)? {
        guard needed else { return nil }
        guard let scaleBytes = view.scales, let biasBytes = view.biases,
            let scales = context.copiedBuffer(scaleBytes),
            let biases = context.copiedBuffer(biasBytes)
        else {
            throw EngineError.unsupportedQuantisation(
                "\(view.descriptor.name) is \(view.quantisation) but has no scale or bias plane")
        }
        return (scales, biases)
    }
}

extension Int {
    /// Ceiling division, for turning an element count into a threadgroup count.
    ///
    /// - Complexity: O(1).
    func dividedRoundingUp(by divisor: Int) -> Int {
        divisor > 0 ? (self + divisor - 1) / divisor : 0
    }
}
