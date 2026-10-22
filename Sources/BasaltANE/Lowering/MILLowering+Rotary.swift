import BasaltCore

import struct Foundation.Data

/// Grouped as conv(groups: heads) with a [C, headDimension, 1, 1] kernel: at 4096 channels/32 heads that is 1 MiB resident instead of 32 MiB dense, and 4 statements instead of 97 for the slice-based alternative.
extension MILLowering {
    struct RotaryPlan {
        let heads: Int
        let kernelDimensions: [Int]
        let kernelName: String
        let kernel: Data
    }

    /// A missing pairing is never defaulted — guessing wrong produces fluent output that silently ignores word order.
    func rotaryPlan(
        _ node: GraphNode, output: ANETensorLayout
    ) throws(EngineError) -> RotaryPlan {
        guard node.inputs.count == 3 else {
            throw refusal(
                "rope \(node.output.name) takes three operands — the activation and the cos and "
                    + "sin tables for the positions being computed. Positions are values here, "
                    + "not attributes: the same compiled region runs at every position")
        }
        guard case .channelSequence(let channels, _) = output else {
            throw refusal(
                "rope \(node.output.name) lowers to a grouped 1x1 convolution over [1, C, 1, S]; "
                    + "\(ANETensorLayout.milShape(output.milDimensions)) is not that layout")
        }
        guard let pairing = node.attributes.pairing else {
            throw refusal(
                "rope \(node.output.name) has no pairing. Interleaved (i, i+1) and halved "
                    + "(i, i + headDim/2) are both in the wild at identical shapes, and choosing "
                    + "wrongly gives fluent output that ignores word order, so it is never guessed")
        }
        guard let headDimension = node.attributes.headDimension else {
            throw refusal(
                "rope \(node.output.name) has no headDimension. A [1, C, 1, S] activation carries "
                    + "every head on the channel axis, so the head width cannot be inferred from "
                    + "the shape and the rotation is per head")
        }
        guard headDimension > 0, headDimension % 2 == 0 else {
            throw refusal(
                "rope \(node.output.name): headDimension \(headDimension) must be positive and "
                    + "even, because the rotation acts on pairs")
        }
        guard channels % headDimension == 0 else {
            throw refusal(
                "rope \(node.output.name): \(channels) channels is not a whole number of "
                    + "\(headDimension)-wide heads")
        }
        // Tables must match the activation's own shape — a broadcasting table would not depend on position, and would not be a rope.
        for name in node.inputs.dropFirst() where constant(name) == nil {
            guard try layout(of: name) == output else {
                throw refusal(
                    "rope \(node.output.name): \(name) is "
                        + "\(ANETensorLayout.milShape(try layout(of: name).milDimensions)) but the "
                        + "cos and sin tables must match the activation, "
                        + "\(ANETensorLayout.milShape(output.milDimensions))")
            }
        }
        let heads = channels / headDimension
        return RotaryPlan(
            heads: heads,
            kernelDimensions: [channels, headDimension, 1, 1],
            kernelName: Self.rotationKernelName(
                headDimension: headDimension, heads: heads, pairing: pairing),
            kernel: Self.rotationKernel(
                headDimension: headDimension, heads: heads, pairing: pairing))
    }

    func rotaryConstants(of node: GraphNode) throws(EngineError) -> [ConstantUse] {
        let output = try layout(of: node.output.name)
        let plan = try rotaryPlan(node, output: output)
        var uses = [
            ConstantUse(
                name: plan.kernelName, dimensions: plan.kernelDimensions, generated: plan.kernel)
        ]
        for name in node.inputs.dropFirst() where constant(name) != nil {
            uses.append(ConstantUse(name: name, dimensions: output.milDimensions))
        }
        return uses
    }

    mutating func emitRope(
        _ node: GraphNode, _ result: String, _ output: ANETensorLayout
    ) throws(EngineError) {
        let plan = try rotaryPlan(node, output: output)
        let x = try operand(node.inputs[0])
        let cosine = try operand(node.inputs[1])
        let sine = try operand(node.inputs[2])
        let kernel = try operand(plan.kernelName)

        let padType = emitter.stringConstant("valid", stem: "conv_pad_type")
        let strides = emitter.int32VectorConstant([1, 1], stem: "conv_strides")
        let padding = emitter.int32VectorConstant([0, 0, 0, 0], stem: "conv_pad")
        let dilations = emitter.int32VectorConstant([1, 1], stem: "conv_dilations")
        let groups = emitter.int32Constant(plan.heads, stem: "rope_groups")
        let rotated = emitter.symbols.temporary("\(node.output.name)_rotated")
        emitter.operation(
            "conv", result: rotated, dimensions: output.milDimensions,
            arguments: [
                ("dilations", dilations), ("groups", groups), ("pad", padding),
                ("pad_type", padType), ("strides", strides), ("weight", kernel), ("x", x)
            ])
        let direct = emitter.symbols.temporary("\(node.output.name)_direct")
        emitter.operation(
            "mul", result: direct, dimensions: output.milDimensions,
            arguments: [("x", x), ("y", cosine)])
        let turned = emitter.symbols.temporary("\(node.output.name)_turned")
        emitter.operation(
            "mul", result: turned, dimensions: output.milDimensions,
            arguments: [("x", rotated), ("y", sine)])
        emitter.operation(
            "add", result: result, dimensions: output.milDimensions,
            arguments: [("x", direct), ("y", turned)])
    }

    /// Derived from geometry, not the node, so every rope node with the same head width shares one packed copy — a 32-block model would otherwise carry 64 identical megabytes.
    static func rotationKernelName(
        headDimension: Int, heads: Int, pairing: RotaryPairing
    ) -> String {
        "rope.rotation.\(pairing.rawValue).\(headDimension)x\(heads)"
    }

    /// Every kernel entry is 0 or ±1, exact in fp16 — the rotation contributes no error; the 1e-3 a rope measures is the two multiplies and the add.
    static func rotationKernel(
        headDimension: Int, heads: Int, pairing: RotaryPairing
    ) -> Data {
        let block = headDimension * headDimension
        var bytes = Data(count: heads * block * 2)
        let positive = Float16(1).bitPattern
        let negative = Float16(-1).bitPattern
        func write(_ pattern: UInt16, at element: Int) {
            bytes[element * 2] = UInt8(truncatingIfNeeded: pattern)
            bytes[element * 2 + 1] = UInt8(truncatingIfNeeded: pattern >> 8)
        }
        let half = headDimension / 2
        for head in 0 ..< heads {
            let base = head * block
            for index in 0 ..< half {
                let (first, second) =
                    switch pairing {
                        case .halved: (index, index + half)
                        case .interleaved: (2 * index, 2 * index + 1)
                    }
                write(negative, at: base + first * headDimension + second)
                write(positive, at: base + second * headDimension + first)
            }
        }
        return bytes
    }
}
