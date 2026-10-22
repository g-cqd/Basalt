import BasaltCore
import Foundation
import Metal

extension MetalDecodeChain {
    /// The chain's buffer table as it grows past the region's own: staged inputs, the wrapped embedding, and the two
    /// chaining buffers. `held` keeps every wrapped page mapped for the chain's life.
    struct ChainBuffers {
        var buffers: [MetalBufferBox]
        var held: [MetalBufferBox] = []
        /// Region buffer index to the widened buffer that replaces it in a chained step.
        var substitution: [Int: Int] = [:]

        init(buffers: [MetalBufferBox]) {
            self.buffers = buffers
        }

        /// One buffer per input, `steps` times as wide, so each step reads its own slice.
        mutating func stage(
            _ inputs: [(name: String, buffer: Int, byteCount: Int)], steps: Int, context: MetalContext
        ) throws(EngineError) -> [(name: String, buffer: any MTLBuffer, byteCount: Int)] {
            var staged: [(name: String, buffer: any MTLBuffer, byteCount: Int)] = []
            for input in inputs {
                let bytes = input.byteCount * steps
                guard let wide = context.emptyBuffer(byteCount: bytes) else {
                    throw EngineError.allocationTooLarge(
                        requested: bytes, limit: context.allocationBytes)
                }
                substitution[input.buffer] = buffers.count
                buffers.append(MetalBufferBox(wide))
                staged.append((input.name, wide, input.byteCount))
            }
            return staged
        }

        /// Wraps the embedding table, and its sibling planes when it has them, then appends the chaining buffers.
        mutating func tail(
            _ ends: Tail.Ends, embedding: TensorView, table: RowTable, scale: Float,
            buffers chaining: (tokens: any MTLBuffer, forbidden: any MTLBuffer), context: MetalContext
        ) throws(EngineError) -> Tail {
            guard let wrapped = wrap(embedding.bytes, of: embedding, context: context) else {
                throw MetalDecodeChain.refuse("could not wrap \(embedding.descriptor.name) as an MTLBuffer")
            }
            let gatherKernel = try table.kernel(atOffset: wrapped.offset, refusing: MetalDecodeChain.refuse)
            // nil here means the wrap failed, not that this table lacks planes — `kernel` above already refused tables that need planes but have none.
            var planes: (scales: MetalGraphStep.WrappedWeight, biases: MetalGraphStep.WrappedWeight)?
            if MetalPacking.of(embedding.quantisation)?.hasSiblingPlanes == true {
                guard let scaleBytes = embedding.scales, let biasBytes = embedding.biases,
                    let scalePlane = wrap(scaleBytes, of: embedding, context: context),
                    let biasPlane = wrap(biasBytes, of: embedding, context: context)
                else {
                    throw MetalDecodeChain.refuse(
                        "could not wrap \(embedding.descriptor.name)'s scale and bias planes as "
                            + "MTLBuffers")
                }
                planes = (scalePlane, biasPlane)
            }
            let tokensSlot = buffers.count
            buffers.append(MetalBufferBox(chaining.tokens))
            let forbiddenSlot = buffers.count
            buffers.append(MetalBufferBox(chaining.forbidden))
            held.append(MetalBufferBox(chaining.tokens))
            held.append(MetalBufferBox(chaining.forbidden))
            return Tail(
                logits: ends.logits, residual: ends.residual, table: wrapped, tokens: tokensSlot,
                forbidden: forbiddenSlot, kernel: gatherKernel.kernel,
                unitCount: gatherKernel.unitCount, rowBytes: table.rowBytes, scale: scale,
                vocabulary: ends.vocabulary, planes: planes, groupsPerRow: table.groupsPerRow,
                groupSize: table.groupSize)
        }

        /// Maps `plane` to a device buffer and slot, holding it alive; called separately per plane because each starts at its own offset within its own page, and pages need not share alignment.
        private mutating func wrap(
            _ plane: Data, of embedding: TensorView, context: MetalContext
        ) -> MetalGraphStep.WrappedWeight? {
            var slot: MetalGraphStep.WrappedWeight?
            let ok: Void? = context.withDeviceBuffer(plane) { buffer, offset in
                held.append(MetalBufferBox(buffer, backing: embedding))
                slot = MetalGraphStep.WrappedWeight(buffer: buffers.count, offset: offset)
                buffers.append(MetalBufferBox(buffer, backing: embedding))
            }
            return ok == nil ? nil : slot
        }
    }
}

extension MetalDecodeChain.Tail {
    /// The region's two ends the chaining kernels join: the logits the argmax reads and the residual the gather
    /// writes.
    struct Ends {
        let logits: Int
        let residual: Int
        let vocabulary: Int
    }
}
