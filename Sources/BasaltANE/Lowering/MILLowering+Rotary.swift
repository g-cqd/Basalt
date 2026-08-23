import BasaltCore

import struct Foundation.Data

/// Rotary embedding, which is the operation that decides whether a transformer
/// block fuses.
///
/// **The trick, and why it was missed.** RoPE is
/// `out = x·cos(θ) + rotate_half(x)·sin(θ)`. The multiplies and the add are
/// ordinary elementwise ops; the only awkward piece is `rotate_half`, which
/// negates one element of each rotated pair and swaps them. Written as data
/// movement that needs slicing, and the prior notes concluded — wrongly, twice
/// over — first that `slice_by_index` was rejected and then that rope therefore
/// had no spelling.
///
/// But `rotate_half` is a **fixed linear map**: a permutation with signs, which
/// is a matrix of ±1 and 0. Over the `[1, C, 1, S]` layout, a matrix applied
/// along the channel axis is a 1x1 convolution — the exact form every projection
/// in this backend already uses, and the one that measured 9534 GFLOP/s. Nothing
/// new had to be accepted by the compiler at all.
///
/// **And it is grouped.** Every head rotates the same way, so the map is block
/// diagonal: `conv(groups: heads)` with a `[C, headDimension, 1, 1]` kernel
/// rather than a dense `[C, C, 1, 1]` one. At 4096 channels and 32 heads that is
/// 1 MiB of resident constant instead of 32 MiB — the difference between rope
/// being free against the fusion ceiling and rope dominating it.
///
/// The constant-free alternative — slice the halves, negate one with a multiply,
/// concatenate back — also compiles and is also correct
/// (``MILOperationSurfaceTests``). It is not used because it costs two slices, a
/// multiply and a concat operand *per head*, which at 32 heads is 97 statements
/// against this one, for a constant small enough not to matter.
extension MILLowering {
    /// How a rope node has to be spelled for the geometry it connects.
    struct RotaryPlan {
        /// Heads on the channel axis, and therefore the convolution's groups.
        let heads: Int
        /// Declared shape of the rotation kernel, `[C, headDimension, 1, 1]`.
        let kernelDimensions: [Int]
        /// Name the kernel is packed under. A function of the geometry and
        /// nothing else, so every rope node in a stacked graph with the same
        /// head width shares one copy.
        let kernelName: String
        /// Bytes of the kernel.
        let kernel: Data
    }

    /// Validates a rope node and works out its rotation.
    ///
    /// Every failure here is a refusal rather than a guess. A rope whose pairing
    /// is missing is the one mistake in this file that produces *plausible*
    /// output — fluent text that ignores word order — so it is never defaulted.
    ///
    /// - Complexity: O(*heads* · *headDimension*²) for the kernel's zero fill,
    ///   O(*heads* · *headDimension*) for its non-zero entries. Once per region.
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
        // The tables are the rotation, so they are the activation's own shape.
        // A table that broadcast — one value per channel, say — would be a
        // rotation that does not depend on position, which is not a rope.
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

    /// The constants a rope reads: the rotation kernel this lowering generates,
    /// plus any table the caller chose to compile in rather than supply.
    ///
    /// - Complexity: as ``rotaryPlan(_:output:)``.
    func rotaryConstants(of node: GraphNode) throws(EngineError) -> [ConstantUse] {
        let output = try layout(of: node.output.name)
        let plan = try rotaryPlan(node, output: output)
        var uses = [
            ConstantUse(
                name: plan.kernelName, dimensions: plan.kernelDimensions, generated: plan.kernel)
        ]
        // A region whose positions never change — a fixed-length prefill — may
        // pass its tables as constants instead of liveins. The declared shape is
        // the activation's, and a table of any other size is refused by the
        // element count check in `planConstants`.
        for name in node.inputs.dropFirst() where constant(name) != nil {
            uses.append(ConstantUse(name: name, dimensions: output.milDimensions))
        }
        return uses
    }

    /// `x·cos + (P·x)·sin`, in four statements.
    ///
    /// - Complexity: O(1) statements, whatever the head count. That is the
    ///   entire argument for the kernel form.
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
                ("pad_type", padType), ("strides", strides), ("weight", kernel), ("x", x),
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

    // MARK: - The rotation

    /// The name a rotation kernel is packed under.
    ///
    /// Derived from the geometry rather than from the node, so the two rope
    /// nodes of a block — and every block of a stack — share one packed copy.
    /// A 32-block model would otherwise carry 64 identical megabytes into a
    /// budget the whole point of this work is to spend on weights.
    ///
    /// - Complexity: O(1).
    static func rotationKernelName(
        headDimension: Int, heads: Int, pairing: RotaryPairing
    ) -> String {
        "rope.rotation.\(pairing.rawValue).\(headDimension)x\(heads)"
    }

    /// `rotate_half` as a grouped 1x1 convolution kernel, `[C, headDimension, 1, 1]`
    /// in fp16.
    ///
    /// Block `h` of the kernel is the same head-sized map: within a pair
    /// `(first, second)`, output `first` takes `-second` and output `second`
    /// takes `+first`. Every entry is 0 or ±1 and is therefore exact in fp16, so
    /// the rotation contributes no error of its own — the 1e-3 a rope measures
    /// is the two multiplies and the add.
    ///
    /// - Complexity: O(*heads* · *headDimension*²) to zero, O(*heads* ·
    ///   *headDimension*) to fill; only the non-zero entries are written.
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
        for head in 0..<heads {
            let base = head * block
            for index in 0..<half {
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
