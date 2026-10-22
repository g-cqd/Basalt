import BasaltCore
import Foundation
import Testing

@testable import BasaltANE

/// Golden-text tests for the rotary embedding: the exact MIL it lowers to, and
/// the exact bytes of the rotation it generates.
///
/// Kept apart from the other spellings because this one has an argument behind
/// it rather than just a form. `rotate_half` looks like data movement and was
/// twice concluded to be unlowerable on that basis; it is a fixed linear map,
/// and a fixed linear map over `[1, C, 1, S]` is the convolution every
/// projection here already is.
@Suite("MIL rotary lowering")
struct MILRotaryLoweringTests {
    @Test func `rope lowers to a grouped convolution and two multiplies`() throws {
        // `rotate_half` is a permutation with signs, so it is a constant matrix,
        // so over [1, C, 1, S] it is a 1x1 convolution — the form the
        // projections already use. Nothing here needs an op the compiler had not
        // already accepted, which is what makes the prior "no MIL spelling" note
        // wrong rather than merely pessimistic.
        let graph = try RotaryFixture.graph(
            headDimension: 32, heads: 2, sequence: 32, pairing: .halved)
        let body = GraphFixtures.body(of: try MILLowering.lower(graph).text)
        #expect(
            body == [
                // [C, headDimension, 1, 1] rather than [C, C, 1, 1]: every head
                // rotates the same way, and `groups` says so.
                "tensor<fp16, [64, 32, 1, 1]> rope_rotation_halved_32x2 = "
                    + "const()[name=string(\"rope_rotation_halved_32x2\"), "
                    + "val=tensor<fp16, [64, 32, 1, 1]>(BLOBFILE("
                    + "path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];",
                "string conv_pad_type = const()[name=string(\"conv_pad_type\"), "
                    + "val=string(\"valid\")];",
                "tensor<int32, [2]> conv_strides = const()[name=string(\"conv_strides\"), "
                    + "val=tensor<int32, [2]>([1, 1])];",
                "tensor<int32, [4]> conv_pad = const()[name=string(\"conv_pad\"), "
                    + "val=tensor<int32, [4]>([0, 0, 0, 0])];",
                "int32 rope_groups = const()[name=string(\"rope_groups\"), val=int32(2)];",
                "tensor<fp16, [1, 64, 1, 32]> y_rotated = conv(dilations=conv_strides,"
                    + "groups=rope_groups,pad=conv_pad,pad_type=conv_pad_type,"
                    + "strides=conv_strides,weight=rope_rotation_halved_32x2,x=x)"
                    + "[name=string(\"y_rotated\")];",
                "tensor<fp16, [1, 64, 1, 32]> y_direct = mul(x=x,y=rcos)"
                    + "[name=string(\"y_direct\")];",
                "tensor<fp16, [1, 64, 1, 32]> y_turned = mul(x=y_rotated,y=rsin)"
                    + "[name=string(\"y_turned\")];",
                "tensor<fp16, [1, 64, 1, 32]> y = add(x=y_direct,y=y_turned)"
                    + "[name=string(\"y\")];"
            ])
    }

    @Test(arguments: [RotaryPairing.halved, RotaryPairing.interleaved])
    func `the generated rotation is exact and holds only the pairs it should`(
        pairing: RotaryPairing
    ) throws {
        // Every entry is 0 or ±1, so fp16 holds it exactly and the rotation
        // contributes no error of its own.
        let headDimension = 8
        let kernel = MILLowering.rotationKernel(
            headDimension: headDimension, heads: 2, pairing: pairing)
        #expect(kernel.count == 2 * headDimension * headDimension * 2)
        var values: [Float] = []
        for element in 0 ..< (kernel.count / 2) {
            let pattern = UInt16(kernel[element * 2]) | UInt16(kernel[element * 2 + 1]) << 8
            values.append(Float(Float16(bitPattern: pattern)))
        }
        #expect(values.allSatisfy { $0 == 0 || $0 == 1 || $0 == -1 })
        // Exactly two non-zero entries per rotated pair, per head.
        #expect(values.count { $0 != 0 } == 2 * headDimension)
        #expect(
            values == RotaryFixture.rotation(headDimension: headDimension, pairing: pairing)
                + RotaryFixture.rotation(headDimension: headDimension, pairing: pairing))
    }

    @Test func `two rope nodes of the same geometry share one packed rotation`() throws {
        // A 32-block model has 64 rope nodes. Packing a copy each would spend
        // tens of megabytes of the resident budget on the same matrix, which is
        // the budget this whole exercise exists to leave free for weights.
        let shape = try GraphFixtures.channelSequence(channels: 64, sequence: 8)
        func rope(_ input: String, _ output: String) -> GraphNode {
            GraphNode(
                operation: .rope, inputs: [input, "rcos", "rsin"],
                output: GraphFixtures.value(output, shape),
                attributes: GraphAttributes(pairing: .halved, headDimension: 32))
        }
        let graph = ComputeGraph(
            name: "two",
            inputs: [
                GraphFixtures.value("x", shape), GraphFixtures.value("rcos", shape),
                GraphFixtures.value("rsin", shape)
            ],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [rope("x", "h"), rope("h", "y")])
        let program = try MILLowering.lower(graph)
        let body = GraphFixtures.body(of: program.text)
        #expect(body.count { $0.contains("rope_rotation_halved_32x2 = const()") } == 1)
        #expect(body.count { $0.contains("conv(") } == 2)
        // One 64x32 fp16 matrix, padded to the blob's 4 KiB data alignment.
        #expect(program.constantByteCount == 8192)
    }
}
