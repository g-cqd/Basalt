import BasaltCore
import BasaltSilicon
import Testing

@testable import BasaltANE

/// Golden-text tests: the exact MIL each operation lowers to.
///
/// Golden strings rather than a parse-and-inspect, because the thing under test
/// *is* the spelling. The compiler this text goes to rejects
/// `layer_norm(gamma=…)`, rejects a `[C]` constant, and rejects `rsqrt` without
/// an epsilon, and gives the same six-word diagnostic for all three. A test that
/// asserted "a layer_norm was emitted" would pass for text that cannot compile.
///
/// Every expected string below is a form that was accepted by the on-device
/// compiler on build 26A5388g.
@Suite("MIL lowering")
struct MILLoweringTests {
    @Test func `an identity region emits a program the compiler accepts`() throws {
        let program = try MILLowering.lower(try GraphFixtures.singleNode(.identity))
        #expect(
            program.text == """
                program(1.3)
                [buildInfo = dict<string, string>({{"coremltools-version", "9.0"}})]
                {
                  func main<ios18>(tensor<fp16, [1, 64, 1, 32]> x) {
                    tensor<fp16, [1, 64, 1, 32]> y = identity(x=x)[name=string("y")];
                  } -> (y);
                }

                """)
    }

    @Test(arguments: [
        (GraphOperation.relu, "relu(x=x)"),
        (.sigmoid, "sigmoid(x=x)"),
        (.tanh, "tanh(x=x)"),
        (.exponential, "exp(x=x)"),
        (.absolute, "abs(x=x)")
    ])
    func `each unary lowers to its one accepted spelling`(
        operation: GraphOperation, call: String
    ) throws {
        let program = try MILLowering.lower(try GraphFixtures.singleNode(operation))
        #expect(
            GraphFixtures.body(of: program.text) == [
                "tensor<fp16, [1, 64, 1, 32]> y = \(call)[name=string(\"y\")];"
            ])
    }

    @Test func `silu becomes a sigmoid and a multiply, because there is no silu op`() throws {
        let program = try MILLowering.lower(try GraphFixtures.singleNode(.silu))
        #expect(
            GraphFixtures.body(of: program.text) == [
                "tensor<fp16, [1, 64, 1, 32]> y_gate = sigmoid(x=x)[name=string(\"y_gate\")];",
                "tensor<fp16, [1, 64, 1, 32]> y = mul(x=x,y=y_gate)[name=string(\"y\")];"
            ])
    }

    @Test func `gelu carries the tanh approximation the fused block measured`() throws {
        let program = try MILLowering.lower(try GraphFixtures.singleNode(.gelu))
        #expect(
            GraphFixtures.body(of: program.text) == [
                "string gelu_mode = const()[name=string(\"gelu_mode\"), "
                    + "val=string(\"TANH_APPROXIMATION\")];",
                "tensor<fp16, [1, 64, 1, 32]> y = gelu(mode=gelu_mode,x=x)[name=string(\"y\")];"
            ])
    }

    @Test(arguments: [
        (GraphOperation.add, "add"), (.subtract, "sub"), (.multiply, "mul")
    ])
    func `each binary lowers to its MIL name`(operation: GraphOperation, name: String) throws {
        let shape = try GraphFixtures.channelSequence(channels: 64, sequence: 32)
        let graph = ComputeGraph(
            name: "binary",
            inputs: [GraphFixtures.value("x", shape), GraphFixtures.value("z", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(
                    operation: operation, inputs: ["x", "z"],
                    output: GraphFixtures.value("y", shape))
            ])
        let program = try MILLowering.lower(graph)
        #expect(
            GraphFixtures.body(of: program.text) == [
                "tensor<fp16, [1, 64, 1, 32]> y = \(name)(x=x,y=z)[name=string(\"y\")];"
            ])
        // Three liveins were verified to compile, so the signature is a list.
        #expect(program.text.contains("func main<ios18>(tensor<fp16, [1, 64, 1, 32]> x, "))
        #expect(program.inputs.map(\.name) == ["x", "z"])
    }

    // MARK: - Projection

    @Test func `a projection over the sequence layout becomes a 1x1 convolution`() throws {
        // The form that measured 9534 GFLOP/s. `matmul` is not an option here:
        // it rejects a rank-4 operand outright.
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "w"],
            constants: ["w": try GraphFixtures.constant("w", elementCount: 128 * 64)],
            channels: 64, outputChannels: 128)
        let program = try MILLowering.lower(graph)
        #expect(
            GraphFixtures.body(of: program.text) == [
                "tensor<fp16, [128, 64, 1, 1]> w = const()[name=string(\"w\"), "
                    + "val=tensor<fp16, [128, 64, 1, 1]>(BLOBFILE("
                    + "path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];",
                "string conv_pad_type = const()[name=string(\"conv_pad_type\"), "
                    + "val=string(\"valid\")];",
                "tensor<int32, [2]> conv_strides = const()[name=string(\"conv_strides\"), "
                    + "val=tensor<int32, [2]>([1, 1])];",
                "tensor<int32, [4]> conv_pad = const()[name=string(\"conv_pad\"), "
                    + "val=tensor<int32, [4]>([0, 0, 0, 0])];",
                "int32 conv_groups = const()[name=string(\"conv_groups\"), val=int32(1)];",
                // Unit strides and unit dilations are the same constant, so one
                // declaration serves both. Deduplicating by value rather than by
                // role is what keeps a 32-projection region's preamble to five
                // lines instead of a hundred and sixty.
                "tensor<fp16, [1, 128, 1, 32]> y = conv(dilations=conv_strides,"
                    + "groups=conv_groups,pad=conv_pad,pad_type=conv_pad_type,"
                    + "strides=conv_strides,weight=w,x=x)[name=string(\"y\")];"
            ])
    }

    @Test func `a second projection reuses the first one's convolution preamble`() throws {
        // Five literal constants for the whole region, however many projections
        // it holds.
        let program = try MILLowering.lower(try TransformerBlockFixture.graph())
        let body = GraphFixtures.body(of: program.text)
        #expect(body.filter { $0.contains("conv(") }.count == 3)
        #expect(body.filter { $0.hasPrefix("string conv_pad_type") }.count == 1)
        #expect(body.filter { $0.hasPrefix("tensor<int32, [2]> conv_strides") }.count == 1)
    }

    @Test func `a two-dimensional projection uses matmul with a transposed weight`() throws {
        // The engine stores weights as n rows of k, so a linear layer is A·Bᵀ
        // and the same bytes serve both this and the convolution form.
        let input = try GraphFixtures.matrix(rows: 32, columns: 64)
        let output = try GraphFixtures.matrix(rows: 32, columns: 128)
        let graph = ComputeGraph(
            name: "gemm", inputs: [GraphFixtures.value("x", input)],
            outputs: [GraphFixtures.value("y", output)],
            constants: ["w": try GraphFixtures.constant("w", elementCount: 128 * 64)],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w"],
                    output: GraphFixtures.value("y", output))
            ])
        let body = GraphFixtures.body(of: try MILLowering.lower(graph).text)
        #expect(
            body.first == "tensor<fp16, [128, 64]> w = const()[name=string(\"w\"), "
                + "val=tensor<fp16, [128, 64]>(BLOBFILE("
                + "path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];")
        #expect(
            body.last == "tensor<fp16, [32, 128]> y = matmul(transpose_x=matmul_transpose_x,"
                + "transpose_y=matmul_transpose_y,x=x,y=w)[name=string(\"y\")];")
        #expect(
            body.contains(
                "bool matmul_transpose_y = const()"
                    + "[name=string(\"matmul_transpose_y\"), val=bool(true)];"))
    }

    @Test func `an untransposed weight is declared the other way round`() throws {
        let input = try GraphFixtures.matrix(rows: 32, columns: 64)
        let output = try GraphFixtures.matrix(rows: 32, columns: 128)
        let graph = ComputeGraph(
            name: "gemm", inputs: [GraphFixtures.value("x", input)],
            outputs: [GraphFixtures.value("y", output)],
            constants: ["w": try GraphFixtures.constant("w", elementCount: 64 * 128)],
            nodes: [
                GraphNode(
                    operation: .matmul, inputs: ["x", "w"],
                    output: GraphFixtures.value("y", output),
                    attributes: GraphAttributes(transposeRight: false))
            ])
        let body = GraphFixtures.body(of: try MILLowering.lower(graph).text)
        #expect(body.first?.hasPrefix("tensor<fp16, [64, 128]> w = const()") == true)
    }

    // MARK: - Normalisation

    @Test func `rmsNorm lowers with rsqrt's epsilon form, which is what compiles`() throws {
        // `rsqrt(x=…)` is rejected; `rsqrt(epsilon=…, x=…)` is accepted and
        // correct to 8.8e-4 against a double-precision reference. That single
        // parameter is the difference between this backend existing and not.
        let graph = try GraphFixtures.singleNode(
            .rmsNorm, inputs: ["x", "g"],
            attributes: GraphAttributes(epsilon: 1e-5),
            constants: ["g": try GraphFixtures.constant("g", elementCount: 64)])
        let body = GraphFixtures.body(of: try MILLowering.lower(graph).text)
        #expect(
            body == [
                // A per-channel gain must be [1, C, 1, 1]; [C] is rejected.
                "tensor<fp16, [1, 64, 1, 1]> g = const()[name=string(\"g\"), "
                    + "val=tensor<fp16, [1, 64, 1, 1]>(BLOBFILE("
                    + "path=string(\"@model_path/weights/weight.bin\"), offset=uint64(64)))];",
                "tensor<fp16, [1, 64, 1, 32]> y_squared = mul(x=x,y=x)"
                    + "[name=string(\"y_squared\")];",
                "tensor<int32, [1]> norm_axes = const()[name=string(\"norm_axes\"), "
                    + "val=tensor<int32, [1]>([1])];",
                "bool keep_dims = const()[name=string(\"keep_dims\"), val=bool(true)];",
                "tensor<fp16, [1, 1, 1, 32]> y_meanSquare = reduce_mean(axes=norm_axes,"
                    + "keep_dims=keep_dims,x=y_squared)[name=string(\"y_meanSquare\")];",
                "fp32 y_epsilon = const()[name=string(\"y_epsilon\"), val=fp32(0.00001)];",
                "tensor<fp16, [1, 1, 1, 32]> y_inverseRoot = rsqrt(epsilon=y_epsilon,"
                    + "x=y_meanSquare)[name=string(\"y_inverseRoot\")];",
                "tensor<fp16, [1, 64, 1, 32]> y_norm = mul(x=x,y=y_inverseRoot)"
                    + "[name=string(\"y_norm\")];",
                "tensor<fp16, [1, 64, 1, 32]> y = mul(x=y_norm,y=g)[name=string(\"y\")];"
            ])
    }

    @Test func `rmsNorm without a gain stops after the normalisation`() throws {
        let graph = try GraphFixtures.singleNode(.rmsNorm)
        let body = GraphFixtures.body(of: try MILLowering.lower(graph).text)
        // square, axes, keep_dims, mean, epsilon, rsqrt, multiply.
        #expect(body.count == 7)
        #expect(
            body.last == "tensor<fp16, [1, 64, 1, 32]> y = mul(x=x,y=y_inverseRoot)"
                + "[name=string(\"y\")];")
    }

    @Test func `layerNorm applies its gain as a separate multiply`() throws {
        // `layer_norm(gamma=…)` is rejected at every shape tried, so the affine
        // terms cannot ride along inside the op.
        let graph = try GraphFixtures.singleNode(
            .layerNorm, inputs: ["x", "g", "b"],
            constants: [
                "g": try GraphFixtures.constant("g", elementCount: 64),
                "b": try GraphFixtures.constant("b", elementCount: 64)
            ])
        let body = GraphFixtures.body(of: try MILLowering.lower(graph).text)
        #expect(
            body.contains(
                "tensor<fp16, [1, 64, 1, 32]> y_norm = layer_norm(axes=norm_axes,"
                    + "epsilon=y_epsilon,x=x)[name=string(\"y_norm\")];"))
        #expect(
            body.contains(
                "tensor<fp16, [1, 64, 1, 32]> y_scaled = mul(x=y_norm,y=g)"
                    + "[name=string(\"y_scaled\")];"))
        #expect(
            body.last == "tensor<fp16, [1, 64, 1, 32]> y = add(x=y_scaled,y=b)"
                + "[name=string(\"y\")];")
    }

    @Test func `a normalisation with no axis stated normalises the channels`() throws {
        // Not the innermost axis. In [1, C, 1, S] the width is on the channel
        // axis and the token index is innermost, so defaulting to the innermost
        // would normalise across tokens and produce fluent nonsense.
        let graph = try GraphFixtures.singleNode(.rmsNorm)
        #expect(
            try MILLowering.lower(graph).text
                .contains(
                    "val=tensor<int32, [1]>([1])"))
    }

    @Test func `axis zero and axis minus one both name the innermost axis`() throws {
        func axesConstant(_ axis: Int) throws -> Bool {
            let shape = try GraphFixtures.matrix(rows: 32, columns: 64)
            let graph = ComputeGraph(
                name: "n", inputs: [GraphFixtures.value("x", shape)],
                outputs: [GraphFixtures.value("y", shape)],
                nodes: [
                    GraphNode(
                        operation: .rmsNorm, inputs: ["x"],
                        output: GraphFixtures.value("y", shape),
                        attributes: GraphAttributes(axis: axis))
                ])
            return try MILLowering.lower(graph).text.contains("val=tensor<int32, [1]>([1])")
        }
        #expect(try axesConstant(0))
        #expect(try axesConstant(-1))
    }

    // MARK: - Reductions

    @Test func `softmax carries its axis and folds a scale into a multiply`() throws {
        let graph = try GraphFixtures.singleNode(
            .softmax, attributes: GraphAttributes(scale: 0.125))
        let body = GraphFixtures.body(of: try MILLowering.lower(graph).text)
        #expect(
            body == [
                "fp16 y_scale = const()[name=string(\"y_scale\"), val=fp16(0.125)];",
                "tensor<fp16, [1, 64, 1, 32]> y_scaled = mul(x=x,y=y_scale)"
                    + "[name=string(\"y_scaled\")];",
                "int32 softmax_axis = const()[name=string(\"softmax_axis\"), val=int32(1)];",
                "tensor<fp16, [1, 64, 1, 32]> y = softmax(axis=softmax_axis,x=y_scaled)"
                    + "[name=string(\"y\")];"
            ])
    }

    @Test func `reduceMean always keeps its dimensions`() throws {
        let input = try GraphFixtures.channelSequence(channels: 64, sequence: 32)
        let output = try GraphFixtures.channelSequence(channels: 1, sequence: 32)
        let graph = ComputeGraph(
            name: "mean", inputs: [GraphFixtures.value("x", input)],
            outputs: [GraphFixtures.value("y", output)],
            nodes: [
                GraphNode(
                    operation: .reduceMean, inputs: ["x"],
                    output: GraphFixtures.value("y", output))
            ])
        let body = GraphFixtures.body(of: try MILLowering.lower(graph).text)
        #expect(
            body.last == "tensor<fp16, [1, 1, 1, 32]> y = reduce_mean(axes=reduce_axes,"
                + "keep_dims=keep_dims,x=x)[name=string(\"y\")];")
    }

    // MARK: - Whole regions

    @Test func `a fused block emits one procedure with its weights resident`() throws {
        let program = try MILLowering.lower(try TransformerBlockFixture.graph())
        // One procedure, one dispatch. Thirteen nodes at an 89 µs floor would be
        // 1.2 ms per block before any arithmetic.
        #expect(program.text.split(separator: "func main").count == 2)
        #expect(program.inputs.map(\.name) == ["x"])
        #expect(program.outputs.map(\.name) == ["block_out"])
        // Every weight compiled in rather than streamed: that residency is the
        // 1.9x over the general graph API.
        #expect(program.constantByteCount > 0)
        #expect(program.text.contains("BLOBFILE"))
        #expect(!program.text.contains("rsqrt(x="))
    }

    @Test func `the same graph lowers to the same text every time`() throws {
        // Determinism is what makes the text usable as a compilation cache key,
        // and compiling is a ~400 ms operation.
        let first = try MILLowering.lower(try TransformerBlockFixture.graph())
        let second = try MILLowering.lower(try TransformerBlockFixture.graph())
        #expect(first.text == second.text)
        #expect(first.weights == second.weights)
    }

    @Test func `a tensor name with dots becomes a legal MIL identifier`() throws {
        let graph = try GraphFixtures.singleNode(
            .matmul, inputs: ["x", "blk.0.attn_q.weight"],
            constants: [
                "blk.0.attn_q.weight": try GraphFixtures.constant(
                    "blk.0.attn_q.weight", elementCount: 64 * 64)
            ])
        let text = try MILLowering.lower(graph).text
        #expect(text.contains("blk_0_attn_q_weight"))
        #expect(!text.contains("blk.0"))
    }

    @Test func `a region that passes an input through gets an explicit identity`() throws {
        // Returning a livein directly was never verified against this compiler.
        let shape = try GraphFixtures.channelSequence(channels: 8, sequence: 4)
        let graph = ComputeGraph(
            name: "passthrough", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("x", shape)],
            nodes: [
                GraphNode(
                    operation: .relu, inputs: ["x"], output: GraphFixtures.value("h", shape))
            ])
        let program = try MILLowering.lower(graph)
        #expect(program.text.contains("x_out = identity(x=x)"))
        #expect(program.text.hasSuffix("} -> (x_out);\n}\n"))
    }

    @Test func `target architecture selects MIL opset from legacy A11 ios15 through M6 ios19`() throws {
        let shape = try GraphFixtures.channelSequence(channels: 8, sequence: 4)
        let graph = ComputeGraph(
            name: "silu_target", inputs: [GraphFixtures.value("x", shape)],
            outputs: [GraphFixtures.value("y", shape)],
            nodes: [
                GraphNode(operation: .silu, inputs: ["x"], output: GraphFixtures.value("y", shape))
            ])
        let a11 = try MILLowering.lower(graph, target: BasaltSilicon.ANEArchitecture.named("h10"))
        #expect(a11.text.contains("func main<ios15>("))
        let m3 = try MILLowering.lower(graph, target: BasaltSilicon.ANEArchitecture.named("h15g"))
        #expect(m3.text.contains("func main<ios18>("))
        let m6 = try MILLowering.lower(graph, target: BasaltSilicon.ANEArchitecture.named("h18g"))
        #expect(m6.text.contains("func main<ios19>("))
    }
}
