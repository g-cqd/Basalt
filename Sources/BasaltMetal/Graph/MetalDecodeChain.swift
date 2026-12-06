import BasaltCore
import Foundation
import Metal

/// N decode steps encoded into one command buffer, joined on the device.
/// @unchecked Sendable: buffer/pipeline references are written once when the chain is prepared and only read after, and buffer contents are written under `MetalCompiledGraph`'s submission lock.
struct MetalDecodeChain: @unchecked Sendable {
    /// Max steps a submission may chain; running fewer is sound because the encoding is a prefix.
    let steps: Int

    /// Entries of `encodings` per chained step: the region's own steps, plus the argmax and gather that join it to the next.
    let stride: Int

    let encodings: [MetalStepEncoding]

    /// Barrier-separated run ranges over `encodings`; a boundary also falls across each step join, since the gather writes the residual the next step's first block reads.
    let groups: [Range<Int>]

    let constants: MetalBufferBox

    let dynamicPayloads: [[MetalCompiledGraph.DynamicPayload]]

    /// Where each step's ArgmaxParams lives; kept dynamic per submission because different streams forbid different identifiers.
    let argmaxPayloads: [Int]

    let vocabulary: Int

    let tokens: MetalBufferBox

    let forbidden: (buffer: any MTLBuffer, capacity: Int)

    /// Residual entering the first block: host-staged for step zero, gather-written for every step after.
    let residual: (name: String, buffer: any MTLBuffer, byteCount: Int)

    let staged: [(name: String, buffer: any MTLBuffer, byteCount: Int)]

    /// Keeps a wrapped table's pages mapped for the chain's life — without this they could unmap while the GPU still reads them.
    let held: [MetalBufferBox]
}

extension MetalDecodeChain {
    /// `step` with its rotation told where its own tables begin; query and key rotations have different widths, so a shared offset would rotate the keys by the wrong angle.
    static func turning(_ step: MetalGraphStep, at index: Int) -> MetalGraphStep.Payload {
        switch step.payload {
            case .rope(var parameters):
                parameters.tableOffset =
                    UInt32(index) * parameters.headCount * parameters.headDimension
                    * parameters.tokenCount
                return .rope(parameters)
            case .partialRope(var parameters):
                parameters.tableOffset =
                    UInt32(index) * parameters.headCount * parameters.headDimension
                    * parameters.tokenCount
                return .partialRope(parameters)
            // Separate case, not merged with `.rope`: both payloads name a `headCount` field, but append's means the key/value head count, not the same thing `.rope`'s does.
            case .append(var parameters) where parameters.hasRope != 0:
                parameters.tableOffset =
                    UInt32(index) * parameters.headCount * parameters.headDimension
                    * parameters.tokenCount
                return .append(parameters)
            case .fusedDecodeAttention(var parameters):
                if parameters.hasQueryRope != 0 {
                    parameters.queryTableOffset =
                        UInt32(index) * parameters.headCount * parameters.headDimension
                }
                if parameters.hasKeyRope != 0 {
                    parameters.keyTableOffset =
                        UInt32(index) * parameters.keyValueHeadCount * parameters.headDimension
                }
                return .fusedDecodeAttention(parameters)
            default:
                return step.payload
        }
    }
}
