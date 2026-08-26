import BasaltCore
import Foundation
import Metal

/// The two chaining kernels, driven one at a time.
///
/// **This exists for the same reason ``MetalBackend/dequantise(_:into:)``
/// does.** Inside a chained decode these kernels are two dispatches among three
/// and a half thousand, and what they produced is only visible as the tokens a
/// generation emitted — which is a test that says "the model is different now"
/// without saying which of four hundred and eighty-two nodes made it so. Driven
/// alone, the argmax can be compared against ``SamplingPolicy/argmax(_:)`` row
/// for row and the gather against ``BlockDequantiser`` element for element,
/// which is the claim the chained path actually rests on.
///
/// Neither is on a hot path: a chained decode never calls these, it encodes the
/// same kernels into its own command buffer.
extension MetalBackend {
    /// The identifier of the largest logit, chosen on the GPU.
    ///
    /// Bit-identical to ``SamplingPolicy/argmax(_:)`` by construction and not by
    /// tolerance: both compare the same fp32 values with `>` and both break a
    /// tie by the lower identifier, so there is no arithmetic between them to
    /// round differently.
    ///
    /// - Parameter forbidden: identifiers the reduction skips, which is what the
    ///   host's `-infinity` mask amounts to.
    /// - Throws: ``EngineError/unsupportedOperation(backend:operation:)`` when a
    ///   buffer or the submission is refused.
    /// - Complexity: one submission over O(*n*).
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
            // Never left unbound even when nothing is forbidden: an argument a
            // kernel declares and a dispatch does not bind fails Metal's
            // validation layer.
            let suppressed = context.copiedBuffer(
                banned.isEmpty
                    ? Data(count: MemoryLayout<UInt32>.stride)
                    : banned.withUnsafeBytes { unsafe Data($0) })
        else {
            throw refusal("could not allocate the buffers an argmax needs")
        }
        var parameters = ArgmaxParams(
            count: UInt32(logits.count), slot: 0, forbiddenCount: UInt32(banned.count))
        if let failure = context.dispatch(.argmax, threadgroups: 1, { encoder in
            encoder.setBuffer(row, offset: 0, index: 0)
            encoder.setBuffer(chosen, offset: 0, index: 1)
            unsafe encoder.setBytes(
                &parameters, length: MemoryLayout<ArgmaxParams>.stride, index: 2)
            encoder.setBuffer(suppressed, offset: 0, index: 3)
        }) {
            throw failure
        }
        return unsafe chosen.contents().withMemoryRebound(to: UInt32.self, capacity: 1) {
            Int(unsafe $0.pointee)
        }
    }

    /// One row of `table`, unpacked on the GPU and scaled.
    ///
    /// The device-side twin of
    /// ``LanguageModel/gather(token:from:width:scale:index:into:row:)``, and it
    /// has to agree with it exactly: a chained decode step's input is this row,
    /// and an unchained one's is that one.
    ///
    /// **One departure, measured and stated.** An Apple GPU flushes subnormal
    /// floats to zero and the host does not, so a *dense* table holding a
    /// subnormal — magnitude below 1.2e-38 — gathers as zero here and as itself
    /// there. No packed form can reach that: a block decoder reconstructs a
    /// value as a scale times a small integer. It is invisible in a model, since
    /// the normalisation in front of the first block divides the row by its own
    /// magnitude, but it is why this is agreement "on the values a checkpoint
    /// holds" rather than on every bit pattern an fp32 can take.
    ///
    /// - Throws: ``EngineError/unsupportedQuantisation(_:)`` for a packing no
    ///   gather kernel reads, or whatever the dispatch refuses.
    /// - Complexity: one submission over one row.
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
                // The sibling planes, for a packing that keeps its scale and bias
                // outside the block. Copied rather than wrapped: this path is
                // one row for a test, and a copy is one buffer either way.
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
                produced = unsafe out.contents().withMemoryRebound(
                    to: Float.self, capacity: described.rowElements
                ) { values in
                    (0..<described.rowElements).map { unsafe values[$0] }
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

    /// - Complexity: O(1).
    private func refusal(_ what: String) -> EngineError {
        .unsupportedOperation(backend: Self.backendIdentifier.rawValue, operation: what)
    }
}
