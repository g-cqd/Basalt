public import BasaltCore
import Foundation
import Metal

extension MetalBackend {
    /// Unpacks weights element-for-element — unlike a GEMV dot product, which can hide a decoder bug by summing it away — so output is directly comparable against BlockDequantiser.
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
            // .none(f16)/.none(f32) fall back to BlockDequantiser directly — a widening copy isn't worth a kernel launch at this size.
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
        // Reports through two captured vars rather than returning the buffer from the closure, so "wrap failed" and "dispatch failed" don't collapse into one Optional-of-Optional.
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

    /// Throws (rather than decoding as zeros) when a packing needing sibling planes arrived without them — a loader bug, not a user error.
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
    func dividedRoundingUp(by divisor: Int) -> Int {
        divisor > 0 ? (self + divisor - 1) / divisor : 0
    }
}
