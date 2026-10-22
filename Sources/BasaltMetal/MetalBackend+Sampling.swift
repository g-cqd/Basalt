public import BasaltCore
import Foundation
import Metal

/// Driven standalone (never on the hot path — a chained decode encodes these into its own command buffer) so argmax/gather can each be checked in isolation, since a wrong node inside a chain only surfaces as "the model is different now."
extension MetalBackend {
    /// Bit-identical to SamplingPolicy/argmax(_:) by construction, not tolerance — both compare with > and break ties by the lower identifier, so there's no arithmetic to round differently.
    public func argmax(
        of logits: [Float], forbidding forbidden: [Int] = []
    ) throws(EngineError) -> Int {
        guard !logits.isEmpty else { return 0 }
        let banned = forbidden.map { UInt32(truncatingIfNeeded: $0) }
        guard
            let row = logits.withUnsafeBytes({ raw in
                unsafe context.copiedBuffer(Data(raw))
            }),
            let chosen = context.emptyBuffer(byteCount: MemoryLayout<UInt32>.stride),
            // Never left unbound even when nothing is forbidden — an unbound declared argument fails Metal's validation layer.
            let suppressed = context.copiedBuffer(
                banned.isEmpty
                    ? Data(count: MemoryLayout<UInt32>.stride)
                    : banned.withUnsafeBytes { unsafe Data($0) })
        else {
            throw refusal("could not allocate the buffers an argmax needs")
        }
        var parameters = ArgmaxParams(
            count: UInt32(logits.count), slot: 0, forbiddenCount: UInt32(banned.count))
        if let failure = context.dispatch(
            .argmax, threadgroups: 1,
            { encoder in
                encoder.setBuffer(row, offset: 0, index: 0)
                encoder.setBuffer(chosen, offset: 0, index: 1)
                unsafe encoder.setBytes(
                    &parameters, length: MemoryLayout<ArgmaxParams>.stride, index: 2)
                encoder.setBuffer(suppressed, offset: 0, index: 3)
            })
        {
            throw failure
        }
        return unsafe chosen.contents()
            .withMemoryRebound(to: UInt32.self, capacity: 1) {
                Int(unsafe $0.pointee)
            }
    }

    /// Must agree exactly with LanguageModel.gather(...) — except subnormals, which the GPU flushes to zero and the host doesn't; invisible in practice since the following normalisation divides by the row's own magnitude.
    public func gather(
        row token: Int, from table: TensorView, scale: Float = 1
    ) throws(EngineError) -> [Float] {
        let described = try MetalDecodeChain.RowTable(of: table, refusing: refusal)
        var produced: [Float] = []
        var failure: EngineError?
        let wrapped: Void? = context.withDeviceBuffer(table.bytes) { buffer, offset in
            do throws(EngineError) {
                let chosen = try described.kernel(atOffset: offset, refusing: refusal)
                let bytes = described.rowElements * TensorDataType.float32.byteWidth
                guard let out = context.emptyBuffer(byteCount: bytes),
                    let identifier = context.copiedBuffer(
                        withUnsafeBytes(of: UInt32(truncatingIfNeeded: token)) {
                            unsafe Data($0)
                        })
                else {
                    throw refusal("could not allocate the buffers a gather needs")
                }
                let siblings = MetalPacking.of(table.quantisation)?.hasSiblingPlanes == true
                var planes: (scales: any MTLBuffer, biases: any MTLBuffer)?
                if siblings {
                    guard let scaleBytes = table.scales, let biasBytes = table.biases,
                        let scalePlane = context.copiedBuffer(scaleBytes),
                        let biasPlane = context.copiedBuffer(biasBytes)
                    else {
                        throw refusal(
                            "\(table.descriptor.name) is \(table.quantisation) and its scale and "
                                + "bias planes could not be made into buffers")
                    }
                    planes = (scalePlane, biasPlane)
                }
                var parameters = GatherParams(
                    unitCount: UInt32(chosen.unitCount), weightOffset: UInt32(offset),
                    rowStride: UInt32(described.rowBytes), slot: 0, scale: scale,
                    groupsPerRow: UInt32(siblings ? described.groupsPerRow : 0),
                    groupSize: UInt32(siblings ? described.groupSize : 0))
                let refused = context.dispatch(
                    chosen.kernel,
                    threadgroups: chosen.unitCount.dividedRoundingUp(
                        by: chosen.kernel.threadsPerThreadgroup),
                    { encoder in
                        encoder.setBuffer(buffer, offset: 0, index: 0)
                        encoder.setBuffer(out, offset: 0, index: 1)
                        unsafe encoder.setBytes(
                            &parameters, length: MemoryLayout<GatherParams>.stride, index: 2)
                        encoder.setBuffer(identifier, offset: 0, index: 3)
                        if let planes {
                            encoder.setBuffer(planes.scales, offset: 0, index: 4)
                            encoder.setBuffer(planes.biases, offset: 0, index: 5)
                        }
                    })
                if let refused { throw refused }
                produced = unsafe out.contents()
                    .withMemoryRebound(
                        to: Float.self, capacity: described.rowElements
                    ) { values in
                        (0 ..< described.rowElements).map { unsafe values[$0] }
                    }
            } catch {
                failure = error
            }
        }
        if let failure { throw failure }
        guard wrapped != nil else {
            throw refusal("could not wrap \(table.descriptor.name) as an MTLBuffer")
        }
        return produced
    }

    private func refusal(_ what: String) -> EngineError {
        .unsupportedOperation(backend: Self.backendIdentifier.rawValue, operation: what)
    }
}
