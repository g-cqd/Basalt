import BasaltANE
import BasaltBackends
import BasaltCore
import Benchmark
import Foundation

/// A complete transformer block, and the same block split where a rotary
/// embedding used to force it apart.
///
/// **What the comparison is.** Before rope had a MIL spelling, a block from any
/// model using rotary embedding could not be handed over whole: the planner cut
/// it into the projections, two rope nodes on the per-operation path, and
/// everything after — four dispatches instead of one, plus a round trip through
/// fp32 on the CPU for each rope. At a dispatch floor of 89 µs that is 267 µs of
/// pure floor per block per token, before the CPU work.
///
/// Single-head, because the attention core contracts over the whole channel axis
/// and the graph IR has no node for the per-head slice multi-head would need.
/// Every weight-bearing operation of a real block is here regardless, and they
/// are what the arithmetic is.
enum WholeTransformerBlock {
    /// Multiply-accumulates counted as two FLOPs each, the same accounting as
    /// every other number in this package.
    ///
    /// Four square attention projections, three feed-forward projections, and
    /// the two attention contractions, which are the only terms that grow with
    /// the square of the sequence.
    static func flops(channels: Int, hidden: Int, sequence: Int) -> Double {
        let projections = 4 * Double(channels) * Double(channels)
        let feedForward = 3 * Double(channels) * Double(hidden)
        let attention = 2 * Double(channels) * Double(sequence)
        return 2 * Double(sequence) * (projections + feedForward + attention)
    }

    /// Resident constant bytes, the quantity the fusion ceiling is measured in.
    static func constantBytes(channels: Int, hidden: Int) -> Int {
        (4 * channels * channels + 3 * channels * hidden + 2 * channels) * 2
    }

    static func weight(_ name: String, _ count: Int, seed: Int) throws -> TensorView {
        var bytes = Data(capacity: count * 2)
        for index in 0 ..< count {
            let value = Float16(Double((index &* 7 &+ seed &* 13) % 9 - 4) / 8)
            bytes.append(UInt8(truncatingIfNeeded: value.bitPattern))
            bytes.append(UInt8(truncatingIfNeeded: value.bitPattern >> 8))
        }
        let descriptor = try TensorDescriptor(
            name: name, shape: try TensorShape([count]), quantisation: .none(.float16),
            dataOffset: 0)
        return try TensorView(descriptor: descriptor, bytes: bytes)
    }

    static func constants(channels: Int, hidden: Int) throws -> [String: TensorView] {
        var constants: [String: TensorView] = [
            "attn_norm.weight": try weight("attn_norm.weight", channels, seed: 5),
            "ffn_norm.weight": try weight("ffn_norm.weight", channels, seed: 1),
            "ffn_gate.weight": try weight("ffn_gate.weight", hidden * channels, seed: 2),
            "ffn_up.weight": try weight("ffn_up.weight", hidden * channels, seed: 3),
            "ffn_down.weight": try weight("ffn_down.weight", channels * hidden, seed: 4)
        ]
        for (offset, projection) in ["q", "k", "v", "output"].enumerated() {
            constants["attn_\(projection).weight"] = try weight(
                "attn_\(projection).weight", channels * channels, seed: 6 + offset)
        }
        return constants
    }

    static func value(_ name: String, _ shape: TensorShape) -> GraphValue {
        GraphValue(name: name, shape: shape, dataType: .float16)
    }

    /// The nodes before the rotary embeddings: normalise, then q, k and v.
    static func projectionNodes(channels: Int, sequence: Int) throws -> [GraphNode] {
        let wide = try TensorShape([sequence, 1, channels, 1])
        var nodes = [
            GraphNode(
                operation: .rmsNorm, inputs: ["x", "attn_norm.weight"], output: value("n", wide),
                attributes: GraphAttributes(epsilon: 1e-5))
        ]
        for projection in ["q", "k", "v"] {
            nodes.append(
                GraphNode(
                    operation: .matmul, inputs: ["n", "attn_\(projection).weight"],
                    output: value(projection, wide)))
        }
        return nodes
    }

    /// The two rotary embeddings.
    static func rotaryNodes(channels: Int, sequence: Int) throws -> [GraphNode] {
        let wide = try TensorShape([sequence, 1, channels, 1])
        return ["q", "k"]
            .map { projection in
                GraphNode(
                    operation: .rope, inputs: [projection, "rcos", "rsin"],
                    output: value("\(projection)r", wide),
                    attributes: GraphAttributes(
                        theta: 10000, pairing: .halved, headDimension: channels))
            }
    }

    /// Everything after the rotary embeddings: the attention core, the output
    /// projection, both residuals and the gated feed-forward.
    static func remainingNodes(channels: Int, hidden: Int, sequence: Int) throws -> [GraphNode] {
        let wide = try TensorShape([sequence, 1, channels, 1])
        let inner = try TensorShape([sequence, 1, hidden, 1])
        let square = try TensorShape([sequence, sequence])
        return [
            GraphNode(operation: .matmul, inputs: ["qr", "kr"], output: value("scores", square)),
            GraphNode(
                operation: .softmax, inputs: ["scores"], output: value("attn", square),
                attributes: GraphAttributes(scale: 1 / Float(channels).squareRoot())),
            GraphNode(
                operation: .matmul, inputs: ["attn", "v"], output: value("ctx", wide),
                attributes: GraphAttributes(transposeRight: false)),
            GraphNode(
                operation: .matmul, inputs: ["ctx", "attn_output.weight"],
                output: value("projected", wide)),
            GraphNode(operation: .add, inputs: ["x", "projected"], output: value("h", wide)),
            GraphNode(
                operation: .rmsNorm, inputs: ["h", "ffn_norm.weight"], output: value("fn", wide),
                attributes: GraphAttributes(epsilon: 1e-5)),
            GraphNode(
                operation: .matmul, inputs: ["fn", "ffn_gate.weight"], output: value("gate", inner)),
            GraphNode(
                operation: .matmul, inputs: ["fn", "ffn_up.weight"], output: value("up", inner)),
            GraphNode(operation: .silu, inputs: ["gate"], output: value("activated", inner)),
            GraphNode(
                operation: .multiply, inputs: ["activated", "up"], output: value("gated", inner)),
            GraphNode(
                operation: .matmul, inputs: ["gated", "ffn_down.weight"], output: value("down", wide)),
            GraphNode(operation: .add, inputs: ["h", "down"], output: value("block_out", wide))
        ]
    }

    /// The whole block as one region.
    static func graph(channels: Int, hidden: Int, sequence: Int) throws -> ComputeGraph {
        let wide = try TensorShape([sequence, 1, channels, 1])
        return ComputeGraph(
            name: "block",
            inputs: [value("x", wide), value("rcos", wide), value("rsin", wide)],
            outputs: [value("block_out", wide)],
            constants: try constants(channels: channels, hidden: hidden),
            nodes: try projectionNodes(channels: channels, sequence: sequence)
                + rotaryNodes(channels: channels, sequence: sequence)
                + remainingNodes(channels: channels, hidden: hidden, sequence: sequence))
    }

    /// The large side of the old split: everything up to the rotary embedding.
    static func beforeRotary(channels: Int, sequence: Int) throws -> ComputeGraph {
        let wide = try TensorShape([sequence, 1, channels, 1])
        var constants = try Self.constants(channels: channels, hidden: 1)
        constants["ffn_gate.weight"] = nil
        constants["ffn_up.weight"] = nil
        constants["ffn_down.weight"] = nil
        return ComputeGraph(
            name: "block.pre", inputs: [value("x", wide)],
            outputs: [value("q", wide), value("k", wide), value("v", wide)],
            constants: constants,
            nodes: try projectionNodes(channels: channels, sequence: sequence))
    }

    /// The other side, which has to take the rotated q and k back in as liveins.
    static func afterRotary(channels: Int, hidden: Int, sequence: Int) throws -> ComputeGraph {
        let wide = try TensorShape([sequence, 1, channels, 1])
        var constants = try Self.constants(channels: channels, hidden: hidden)
        constants["attn_q.weight"] = nil
        constants["attn_k.weight"] = nil
        constants["attn_v.weight"] = nil
        constants["attn_norm.weight"] = nil
        return ComputeGraph(
            name: "block.post",
            inputs: [
                value("x", wide), value("qr", wide), value("kr", wide), value("v", wide)
            ],
            outputs: [value("block_out", wide)],
            constants: constants,
            nodes: try remainingNodes(channels: channels, hidden: hidden, sequence: sequence))
    }
}
